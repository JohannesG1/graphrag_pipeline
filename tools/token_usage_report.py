"""Wertet die Tokenprotokolle der Indexierung aus.

Der Core schreibt je Prozessstart eine JSONL-Datei nach
`graphRagPipeline/core/output/token_usage/`, eine Zeile je LLM-Aufruf
innerhalb eines Indexierungsvorgangs. Dieses Skript summiert sie: gesamt,
je Scope (welcher Indexierer), je Label (welche Extraktionsstufe) und je
Dokument. Ohne Pfadangabe werden alle Dateien des Standardordners gelesen.

    python tools/token_usage_report.py
    python tools/token_usage_report.py --scope indexingTypedTwoStep
    python tools/token_usage_report.py --json bericht.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Iterator

DEFAULT_LOG_DIRECTORY = (
    Path(__file__).resolve().parents[1]
    / "graphRagPipeline"
    / "core"
    / "output"
    / "token_usage"
)


@dataclass
class Totals:
    """Summen einer Gruppe von Aufrufen."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    without_usage: int = 0
    documents: set[str] = field(default_factory=set)

    def add(self, row: dict[str, Any]) -> None:
        self.calls += 1
        self.input_tokens += row.get("input_tokens") or 0
        self.output_tokens += row.get("output_tokens") or 0
        self.total_tokens += row.get("total_tokens") or 0
        if not row.get("usage_reported", True):
            self.without_usage += 1
        document_id = row.get("document_id")
        if document_id:
            self.documents.add(document_id)

    def as_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "calls_without_usage": self.without_usage,
            "documents": len(self.documents),
        }


@dataclass
class ReadResult:
    rows: list[dict[str, Any]]
    files: list[Path]
    broken_lines: int


def read_rows(paths: Iterable[Path]) -> ReadResult:
    """Kaputte Zeilen werden gezaehlt, nicht geworfen.

    Ein hart abgebrochener Prozess kann eine halbe letzte Zeile hinterlassen;
    der Bericht soll darauf hinweisen, statt an ihr zu scheitern."""
    rows: list[dict[str, Any]] = []
    files: list[Path] = []
    broken = 0
    for path in paths:
        files.append(path)
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    broken += 1
                    continue
                if isinstance(row, dict):
                    rows.append(row)
                else:
                    broken += 1
    return ReadResult(rows=rows, files=files, broken_lines=broken)


def collect_files(paths: list[Path]) -> list[Path]:
    found: list[Path] = []
    for path in paths:
        if path.is_dir():
            found.extend(sorted(path.glob("*.jsonl")))
        elif path.exists():
            found.append(path)
    return found


def group(rows: Iterable[dict[str, Any]], key: str) -> dict[str, Totals]:
    grouped: dict[str, Totals] = defaultdict(Totals)
    for row in rows:
        grouped[str(row.get(key) or "-")].add(row)
    return dict(grouped)


def _timestamps(rows: Iterable[dict[str, Any]]) -> tuple[str | None, str | None]:
    stamps = sorted(str(row["ts"]) for row in rows if row.get("ts"))
    return (stamps[0], stamps[-1]) if stamps else (None, None)


def _duration_hours(first: str | None, last: str | None) -> float | None:
    if not first or not last:
        return None
    try:
        start = datetime.fromisoformat(first)
        end = datetime.fromisoformat(last)
    except ValueError:
        return None
    return (end - start).total_seconds() / 3600.0


def _table(title: str, totals: dict[str, Totals], name_header: str) -> Iterator[str]:
    if not totals:
        return
    ordered = sorted(totals.items(), key=lambda item: -item[1].total_tokens)
    width = max(len(name_header), max(len(name) for name, _ in ordered))
    yield ""
    yield title
    yield (
        f"{name_header:<{width}}  {'Aufrufe':>9}  {'Input':>13}  "
        f"{'Output':>12}  {'Gesamt':>13}  {'Anteil':>7}"
    )
    overall = sum(item.total_tokens for _, item in ordered) or 1
    for name, item in ordered:
        share = 100.0 * item.total_tokens / overall
        yield (
            f"{name:<{width}}  {item.calls:>9,}  {item.input_tokens:>13,}  "
            f"{item.output_tokens:>12,}  {item.total_tokens:>13,}  {share:>6.1f}%"
        )


def build_report(result: ReadResult) -> dict[str, Any]:
    overall = Totals()
    for row in result.rows:
        overall.add(row)
    first, last = _timestamps(result.rows)
    return {
        "files": [str(path) for path in result.files],
        "broken_lines": result.broken_lines,
        "first_call": first,
        "last_call": last,
        "duration_hours": _duration_hours(first, last),
        "overall": overall.as_dict(),
        "by_scope": {
            name: totals.as_dict() for name, totals in group(result.rows, "scope").items()
        },
        "by_label": {
            name: totals.as_dict() for name, totals in group(result.rows, "label").items()
        },
        "by_model": {
            name: totals.as_dict() for name, totals in group(result.rows, "model").items()
        },
    }


def render(result: ReadResult) -> str:
    overall = Totals()
    for row in result.rows:
        overall.add(row)
    first, last = _timestamps(result.rows)
    hours = _duration_hours(first, last)
    lines = [
        f"Dateien: {len(result.files)}",
        f"Aufrufe: {overall.calls:,}",
        f"Dokumente: {len(overall.documents):,}",
        f"Input-Tokens: {overall.input_tokens:,}",
        f"Output-Tokens: {overall.output_tokens:,}",
        f"Gesamt-Tokens: {overall.total_tokens:,}",
    ]
    if overall.documents:
        per_document = overall.total_tokens / len(overall.documents)
        lines.append(f"Tokens je Dokument: {per_document:,.0f}")
        lines.append(f"Aufrufe je Dokument: {overall.calls / len(overall.documents):.2f}")
    if first and last:
        lines.append(f"Zeitraum: {first} bis {last}")
    if hours is not None:
        lines.append(f"Dauer: {hours:.2f} h")
    if overall.without_usage:
        lines.append(
            f"Ohne gemeldeten usage-Block: {overall.without_usage:,} Aufrufe "
            "- deren Tokenzahlen fehlen in den Summen"
        )
    if result.broken_lines:
        lines.append(f"Unlesbare Zeilen: {result.broken_lines}")
    lines.extend(_table("Nach Indexierer", group(result.rows, "scope"), "Scope"))
    lines.extend(_table("Nach Stufe", group(result.rows, "label"), "Label"))
    lines.extend(_table("Nach Modell", group(result.rows, "model"), "Modell"))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        default=None,
        help="JSONL-Dateien oder Ordner; Standard ist der Protokollordner des Core",
    )
    parser.add_argument("--scope", help="nur Zeilen dieses Indexierers auswerten")
    parser.add_argument("--json", type=Path, help="Bericht zusaetzlich als JSON ablegen")
    arguments = parser.parse_args()

    files = collect_files(arguments.paths or [DEFAULT_LOG_DIRECTORY])
    if not files:
        parser.error(f"keine Protokolldateien gefunden in {DEFAULT_LOG_DIRECTORY}")
    result = read_rows(files)
    if arguments.scope:
        result = ReadResult(
            rows=[row for row in result.rows if row.get("scope") == arguments.scope],
            files=result.files,
            broken_lines=result.broken_lines,
        )
    print(render(result))
    if arguments.json:
        arguments.json.write_text(
            json.dumps(build_report(result), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"\nJSON geschrieben: {arguments.json}")


if __name__ == "__main__":
    main()
