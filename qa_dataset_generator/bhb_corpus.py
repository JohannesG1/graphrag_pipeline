"""Structure-preserving corpus units for the BHB AsciiDoc source tree."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

try:
    from .benchmark_dataset import split_sentences
except ImportError:  # Direct execution: python qa_dataset_generator/generate_qa_dataset.py
    from benchmark_dataset import split_sentences


BHB_SUFFIXES = {".adoc", ".asciidoc", ".asc"}
_HEADING = re.compile(r"^(={1,6})\s+(.+?)\s*$")
_TABLE_BOUNDARY = re.compile(r"^\s*[|,:!]===+\s*$")
_CELL = re.compile(r"^\s*(?:[A-Za-z0-9^+*._-]*\.)?\|")
_COLS = re.compile(r"\bcols\s*=\s*[\"']([^\"']+)[\"']", re.IGNORECASE)


def is_bhb_document(document: Any) -> bool:
    """Return whether a loaded source document is an AsciiDoc BHB file."""
    return str(document.metadata.get("file_type") or "").casefold() in {
        suffix.removeprefix(".") for suffix in BHB_SUFFIXES
    }


def build_bhb_evidence_units(
    documents: Iterable[Any],
    *,
    max_words: int,
) -> list[dict[str, Any]]:
    """Return provenance-rich narrative and table-row units for BHB documents."""
    if max_words < 1:
        raise ValueError("max_words muss mindestens 1 sein")

    units: list[dict[str, Any]] = []
    for document in documents:
        metadata = dict(document.metadata)
        relative_source = str(metadata.get("relative_source") or metadata.get("filename"))
        source_title = str(metadata.get("filename") or relative_source)
        source = str(metadata.get("source") or relative_source)
        heading_stack: list[str] = []
        position = 0
        narrative: list[str] = []
        lines = document.text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

        def append_narrative() -> None:
            nonlocal position
            text = _clean_narrative(narrative)
            narrative.clear()
            if not text:
                return
            heading = " / ".join(heading_stack) or source_title
            for evidence_units in _narrative_chunks(text, max_words=max_words):
                rendered = f"Quelle: {relative_source}\nAbschnitt: {heading}\n\n" + "\n".join(evidence_units)
                units.append(
                    _unit(
                        text=rendered,
                        evidence_units=evidence_units,
                        source=source,
                        relative_source=relative_source,
                        source_title=source_title,
                        position=position,
                        provenance={
                            "kind": "narrative",
                            "source_file": relative_source,
                            "heading_path": heading_stack.copy(),
                        },
                    )
                )
                position += 1

        index = 0
        while index < len(lines):
            heading_match = _HEADING.match(lines[index])
            if heading_match:
                append_narrative()
                level = len(heading_match.group(1))
                heading_stack[level - 1 :] = [heading_match.group(2).strip()]
                index += 1
                continue
            if _TABLE_BOUNDARY.match(lines[index]):
                append_narrative()
                end = _find_table_end(lines, index)
                if end is None:
                    narrative.append(lines[index])
                    index += 1
                    continue
                caption = _table_caption(lines, index)
                attributes = _table_attributes(lines, index)
                table_units = _table_units(
                    lines[index + 1 : end],
                    attributes=attributes,
                    caption=caption,
                    heading_path=heading_stack,
                    relative_source=relative_source,
                    max_words=max_words,
                )
                for table_unit in table_units:
                    units.append(
                        _unit(
                            text=table_unit["text"],
                            evidence_units=table_unit["evidence_units"],
                            source=source,
                            relative_source=relative_source,
                            source_title=source_title,
                            position=position,
                            provenance={
                                "kind": table_unit["kind"],
                                "source_file": relative_source,
                                "heading_path": heading_stack.copy(),
                                "table_caption": caption,
                                "table_start_line": index + 1,
                                "table_end_line": end + 1,
                                **table_unit["provenance"],
                            },
                        )
                    )
                    position += 1
                index = end + 1
                continue
            narrative.append(lines[index])
            index += 1
        append_narrative()
    return units


def _unit(**values: Any) -> dict[str, Any]:
    return values


def _clean_narrative(lines: list[str]) -> str:
    kept = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith(":"):
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            continue
        if stripped.startswith(".") and not stripped.startswith(".."):
            continue
        if stripped.startswith(("link:", "include::", "image::")):
            continue
        kept.append(stripped)
    return "\n".join(kept).strip()


def _narrative_chunks(text: str, *, max_words: int) -> list[tuple[str, ...]]:
    sentences = split_sentences(text)
    if not sentences:
        return []
    chunks: list[tuple[str, ...]] = []
    current: list[str] = []
    current_words = 0
    for sentence in sentences:
        words = len(sentence.split())
        if current and current_words + words > max_words:
            chunks.append(tuple(current))
            current, current_words = [], 0
        current.append(sentence)
        current_words += words
    if current:
        chunks.append(tuple(current))
    return chunks


def _find_table_end(lines: list[str], start: int) -> int | None:
    delimiter = lines[start].strip()
    for index in range(start + 1, len(lines)):
        if lines[index].strip() == delimiter:
            return index
    return None


def _table_caption(lines: list[str], start: int) -> str:
    for index in range(start - 1, max(-1, start - 5), -1):
        candidate = lines[index].strip()
        if not candidate:
            continue
        if candidate.startswith(".") and not candidate.startswith(".."):
            return candidate[1:].strip() or "Unbenannte Tabelle"
        if candidate.startswith("["):
            continue
        break
    return "Unbenannte Tabelle"


def _table_attributes(lines: list[str], start: int) -> str:
    attributes = []
    for index in range(max(0, start - 4), start):
        candidate = lines[index].strip()
        if candidate.startswith("[") and candidate.endswith("]"):
            attributes.append(candidate)
    return " ".join(attributes)


def _column_count(attributes: str) -> int:
    match = _COLS.search(attributes)
    if not match:
        return 0
    columns = [item.strip() for item in match.group(1).split(",") if item.strip()]
    return len(columns)


def _table_units(
    lines: list[str],
    *,
    attributes: str,
    caption: str,
    heading_path: list[str],
    relative_source: str,
    max_words: int,
) -> list[dict[str, Any]]:
    columns = _column_count(attributes)
    rows = _table_rows(lines, columns)
    if not rows:
        return _table_block_units(
            lines,
            caption=caption,
            heading_path=heading_path,
            relative_source=relative_source,
            max_words=max_words,
        )
    has_header = "options=\"header\"" in attributes.casefold() or "options='header'" in attributes.casefold()
    headers = rows.pop(0) if has_header else [f"Spalte {index + 1}" for index in range(columns)]
    if not headers or not rows:
        return _table_block_units(
            lines,
            caption=caption,
            heading_path=heading_path,
            relative_source=relative_source,
            max_words=max_words,
        )
    heading = " / ".join(heading_path) or relative_source
    units: list[dict[str, Any]] = []
    for row_number, row in enumerate(rows, start=1):
        fields = [
            f"{header}: {value}"
            for header, value in zip(headers, row)
            if value.strip()
        ]
        if not fields:
            continue
        row_key = row[0].strip() or f"Zeile {row_number}"
        evidence = (
            f"Quelle: {relative_source}. Abschnitt: {heading}. Tabelle: {caption}. "
            f"Zeile {row_number} ({row_key}). " + " ".join(fields)
        )
        for part_number, part in enumerate(_split_long_unit(evidence, max_words), start=1):
            units.append(
                {
                    "text": part,
                    "evidence_units": (part,),
                    "kind": "table_row" if part_number == 1 else "table_row_fragment",
                    "provenance": {
                        "table_row": row_number,
                        "row_key": row_key,
                        "table_headers": headers,
                        "part": part_number,
                    },
                }
            )
    return units


def _table_rows(lines: list[str], columns: int) -> list[list[str]]:
    if columns < 1:
        return []
    cells: list[str] = []
    rows: list[list[str]] = []
    for line in lines:
        match = _CELL.match(line)
        if match:
            if len(cells) == columns:
                rows.append(cells)
                cells = []
            cells.append(line[match.end() :].strip())
        elif cells and line.strip():
            cells[-1] = f"{cells[-1]} {line.strip()}".strip()
    if len(cells) == columns:
        rows.append(cells)
    return rows


def _table_block_units(
    lines: list[str],
    *,
    caption: str,
    heading_path: list[str],
    relative_source: str,
    max_words: int,
) -> list[dict[str, Any]]:
    heading = " / ".join(heading_path) or relative_source
    text = _clean_narrative(lines)
    chunks = _narrative_chunks(text, max_words=max_words)
    return [
        {
            "text": f"Quelle: {relative_source}\nAbschnitt: {heading}\nTabelle: {caption}\n\n" + "\n".join(chunk),
            "evidence_units": tuple(chunk),
            "kind": "table_block",
            "provenance": {},
        }
        for chunk in chunks
    ]


def _split_long_unit(text: str, max_words: int) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text]
    prefix = " ".join(words[: min(24, max_words // 2)])
    budget = max(1, max_words - len(prefix.split()))
    return [
        prefix + " " + " ".join(words[index : index + budget])
        for index in range(0, len(words), budget)
    ]
