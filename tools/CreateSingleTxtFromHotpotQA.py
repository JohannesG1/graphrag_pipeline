#!/usr/bin/env python3
"""Schreibt die Kontextabsaetze aller HotpotQA-Fragen dedupliziert in Textdateien.

Quelle ist derselbe Datensatz, den Seeder und Benchmark laden
(`hotpotqa/hotpot_qa`, Konfiguration `distractor`), also greift der vorhandene
HuggingFace-Cache. Im Distractor-Split teilen sich viele Fragen dieselben
Absaetze -- ohne Deduplizierung stuende derselbe Wikipedia-Absatz hundertfach im
Korpus und jede darauf gebaute Ontologie haette verzerrte Belegzahlen.

Aufruf (vom Projekt-Root aus):
    python tools/CreateSingleTxtFromHotpotQA.py --out-dir tmp/hotpot_corpus --max-size 10MB

Die Absaetze werden als Markdown-Ueberschrift plus Text geschrieben, damit die
Ingestion in `ontologyLearning/` den Titel als Ueberschriftenpfad uebernimmt.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

REPO_ROOT = Path(__file__).resolve().parent.parent

DATASET_NAME = "hotpotqa/hotpot_qa"
DATASET_CONFIG = "distractor"

_SIZE = re.compile(r"^\s*(\d+(?:[.,]\d+)?)\s*(b|kb|mb|gb)?\s*$", re.IGNORECASE)
_UNITS = {"b": 1, "kb": 1024, "mb": 1024**2, "gb": 1024**3}


@dataclass(frozen=True)
class Paragraph:
    title: str
    text: str

    @property
    def fingerprint(self) -> str:
        return hashlib.sha1(self.text.encode("utf-8")).hexdigest()


@dataclass
class Stats:
    seen: int = 0
    written: int = 0
    duplicates: int = 0
    empty: int = 0
    title_conflicts: int = 0


def parse_size(value: str) -> int:
    """'10MB', '10 mb', '10485760' -- alles dasselbe."""
    match = _SIZE.match(value)
    if not match:
        raise argparse.ArgumentTypeError(f"Groesse nicht lesbar: {value!r}")
    amount = float(match.group(1).replace(",", "."))
    unit = (match.group(2) or "b").lower()
    size = int(amount * _UNITS[unit])
    if size <= 0:
        raise argparse.ArgumentTypeError("Groesse muss positiv sein")
    return size


def iter_paragraphs(rows: Iterable[dict]) -> Iterator[Paragraph]:
    """Kontextabsaetze einer HotpotQA-Zeile; beide Kontextformate werden erkannt."""
    for row in rows:
        context = row.get("context")
        if isinstance(context, dict):
            # HuggingFace liefert Spaltenform: {"title": [...], "sentences": [[...], ...]}
            pairs = zip(context.get("title", []), context.get("sentences", []))
        else:
            pairs = ((item[0], item[1]) for item in context or [])
        for title, sentences in pairs:
            text = " ".join(part.strip() for part in sentences).strip()
            text = re.sub(r"\s+", " ", text)
            yield Paragraph(title=str(title).strip(), text=text)


def deduplicate(paragraphs: Iterable[Paragraph], stats: Stats) -> Iterator[Paragraph]:
    """Nach Inhalt deduplizieren; ein Titel mit abweichendem Inhalt bleibt erhalten."""
    seen_fingerprints: set[str] = set()
    titles: dict[str, str] = {}
    for paragraph in paragraphs:
        stats.seen += 1
        if not paragraph.text or not paragraph.title:
            stats.empty += 1
            continue
        fingerprint = paragraph.fingerprint
        if fingerprint in seen_fingerprints:
            stats.duplicates += 1
            continue
        seen_fingerprints.add(fingerprint)
        known = titles.get(paragraph.title)
        if known is not None and known != fingerprint:
            stats.title_conflicts += 1
        titles.setdefault(paragraph.title, fingerprint)
        stats.written += 1
        yield paragraph


def render(paragraph: Paragraph) -> str:
    """Ein Block je Absatz; die Ueberschrift wird von der Ingestion als Pfad gelesen."""
    return f"# {paragraph.title}\n\n{paragraph.text}\n\n"


class ShardWriter:
    """Schreibt Bloecke in durchnummerierte Dateien und rollt bei Ueberschreitung um.

    Ein Block wird nie ueber zwei Dateien verteilt: ein halber Absatz waere in
    jedem nachgelagerten Schritt ein stiller Datenfehler.
    """

    def __init__(self, out_dir: Path, prefix: str, max_bytes: int, encoding: str = "utf-8") -> None:
        self.out_dir = out_dir
        self.prefix = prefix
        self.max_bytes = max_bytes
        self.encoding = encoding
        self.files: list[tuple[Path, int]] = []
        self._handle = None
        self._path: Path | None = None
        self._written = 0
        self._index = 0
        self.oversized = 0

    @property
    def current_name(self) -> str:
        return self._path.name if self._path is not None else ""

    def __enter__(self) -> "ShardWriter":
        self.out_dir.mkdir(parents=True, exist_ok=True)
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def write(self, block: str) -> None:
        payload = block.encode(self.encoding)
        if self._handle is None:
            self._open_next()
        if self._written and self._written + len(payload) > self.max_bytes:
            self._open_next()
        if len(payload) > self.max_bytes:
            # Ein einzelner Absatz ueber der Grenze bekommt seine eigene Datei statt eines Schnitts.
            self.oversized += 1
        self._handle.write(block)
        self._written += len(payload)

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self.files.append((self._path, self._written))
            self._handle = None

    def _open_next(self) -> None:
        self.close()
        self._index += 1
        self._path = self.out_dir / f"{self.prefix}_{self._index:03d}.txt"
        self._handle = self._path.open("w", encoding=self.encoding, newline="\n")
        self._written = 0


def write_corpus(
    paragraphs: Iterable[Paragraph],
    out_dir: Path,
    *,
    prefix: str,
    max_bytes: int,
    stats: Stats,
) -> ShardWriter:
    with ShardWriter(out_dir, prefix, max_bytes) as writer:
        index_path = out_dir / f"{prefix}_index.tsv"
        with index_path.open("w", encoding="utf-8", newline="\n") as index:
            index.write("title\tfile\tbytes\n")
            for paragraph in deduplicate(paragraphs, stats):
                block = render(paragraph)
                writer.write(block)
                index.write(
                    f"{paragraph.title}\t{writer.current_name}\t{len(block.encode('utf-8'))}\n"
                )
    return writer


def load_rows(split: str, config: str, limit: int | None) -> Iterable[dict]:
    """Datensatz ueber HuggingFace laden; 'all' haengt Train und Validation aneinander."""
    from datasets import load_dataset

    splits = ["train", "validation"] if split == "all" else [split]
    for name in splits:
        dataset = load_dataset(DATASET_NAME, config, split=name)
        if limit:
            dataset = dataset.select(range(min(limit, len(dataset))))
        print(f"{name}: {len(dataset)} Fragen", flush=True)
        for row in dataset:
            yield row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "tmp" / "hotpot_corpus")
    parser.add_argument("--prefix", default="hotpotqa_corpus")
    parser.add_argument("--max-size", type=parse_size, default=parse_size("10MB"),
                        help="Maximale Groesse je Textdatei, z. B. 10MB oder 52428800")
    parser.add_argument("--split", default="validation", choices=["validation", "train", "all"])
    parser.add_argument("--config", default=DATASET_CONFIG, choices=["distractor", "fullwiki"])
    parser.add_argument("--limit", type=int, default=None, help="Nur die ersten n Fragen je Split")
    args = parser.parse_args(argv)

    stats = Stats()
    rows = load_rows(args.split, args.config, args.limit)
    writer = write_corpus(
        iter_paragraphs(rows),
        args.out_dir,
        prefix=args.prefix,
        max_bytes=args.max_size,
        stats=stats,
    )

    total = sum(size for _, size in writer.files)
    print(
        f"{stats.written} Absaetze aus {stats.seen} Vorkommen "
        f"({stats.duplicates} Duplikate, {stats.empty} leer) "
        f"in {len(writer.files)} Dateien, {total / 1024**2:.1f} MB",
        flush=True,
    )
    for path, size in writer.files:
        print(f"  {path}  {size / 1024**2:.1f} MB")
    if stats.title_conflicts:
        print(f"Hinweis: {stats.title_conflicts} Titel kommen mit abweichendem Text vor", file=sys.stderr)
    if writer.oversized:
        print(f"Hinweis: {writer.oversized} Absaetze sind groesser als das Limit", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
