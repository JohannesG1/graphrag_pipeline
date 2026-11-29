from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

try:
    from .mach_vector_folder_seeder import MachDoclingChunker, _flatten_asciidoc_tables, iter_files, read_document, SeederConfig
except ImportError:
    from mach_vector_folder_seeder import MachDoclingChunker, _flatten_asciidoc_tables, iter_files, read_document, SeederConfig


DEFAULT_SOURCE_ROOT = Path(r"E:\Studium\master\Master Thesis\prototype\database\graphdb\seeder\mach_bhb_seeder\docs")
TABLE_DELIMITER = re.compile(r"^\s*\|===\s*$")
WORD = re.compile(r"\w{4,}", re.UNICODE)
MAX_TABLES_TO_SHOW = 10
MAX_CHUNKS_PER_TABLE = 8
MAX_CHUNK_CHARS = 5000
TABLE_END_THRESHOLD = 4000


@dataclass(frozen=True)
class AsciiDocTable:
    source_path: str
    position: int
    raw_text: str
    normalized_text: str
    characters_after_table: int


def extract_tables(source_path: str, text: str) -> list[AsciiDocTable]:
    """Extrahiere komplette AsciiDoc-Tabellen und ihren Abstand zum Dokumentende."""
    lines = text.splitlines(keepends=True)
    tables: list[AsciiDocTable] = []
    start: int | None = None
    table_position = 0
    for index, line in enumerate(lines):
        if not TABLE_DELIMITER.match(line):
            continue
        if start is None:
            start = index
            continue
        table_position += 1
        raw_text = "".join(lines[start:index + 1])
        normalized_text = _flatten_asciidoc_tables(raw_text).strip()
        characters_after_table = len("".join(lines[index + 1:]).strip())
        tables.append(AsciiDocTable(source_path, table_position, raw_text, normalized_text, characters_after_table))
        start = None
    return tables


def chunk_scores(table: AsciiDocTable, chunks: list[str]) -> list[tuple[int, int]]:
    """Bewerte Chunks nach der Anzahl gemeinsamer aussagekraeftiger Tabellenwoerter."""
    table_words = set(WORD.findall(table.normalized_text.casefold()))
    scores = [
        (index, len(table_words.intersection(WORD.findall(chunk.casefold()))))
        for index, chunk in enumerate(chunks)
    ]
    return sorted((item for item in scores if item[1]), key=lambda item: (-item[1], item[0]))


def shorten(text: str, limit: int) -> str:
    """Begrenze Konsolenausgaben, ohne den Anfang des Chunks zu verlieren."""
    return text if len(text) <= limit else f"{text[:limit]}\n… [gekürzt bei {limit} Zeichen]"


def print_table_report(table: AsciiDocTable, chunks: list[str]) -> None:
    """Zeige die normalisierte Tabelle und die aus ihr abgeleiteten Chunks."""
    print("=" * 100)
    print(f"{table.source_path} | Tabelle {table.position} | Zeichen bis Dokumentende: {table.characters_after_table}")
    print("--- Normalisierte Tabellenform vor Docling ---")
    print(shorten(table.normalized_text, MAX_CHUNK_CHARS))
    scores = chunk_scores(table, chunks)[:MAX_CHUNKS_PER_TABLE]
    if not scores:
        print("--- Keine Tabellenwoerter in den Chunks gefunden ---")
        return
    for chunk_position, score in scores:
        print(f"--- Chunk {chunk_position} | gemeinsame Tabellenwoerter: {score} ---")
        print(shorten(chunks[chunk_position], MAX_CHUNK_CHARS))


def table_source_files(source_root: Path, config: SeederConfig) -> list[Path]:
    """Lese nur Dateien mit einem Tabellenmarker; nutze Ripgrep, wenn verfuegbar."""
    if shutil.which("rg"):
        result = subprocess.run(
            [
                "rg",
                "--files-with-matches",
                "--glob",
                "*.adoc",
                "--glob",
                "*.asciidoc",
                "--glob",
                "*.asc",
                r"^\s*\|===\s*$",
                str(source_root),
            ],
            check=False,
            capture_output=True,
            encoding="utf-8",
        )
        if result.returncode in (0, 1):
            return [Path(line) for line in result.stdout.splitlines() if line]
    return [
        path
        for path in iter_files(source_root)
        if (text := read_document(path, config)) and TABLE_DELIMITER.search(text)
    ]


def build_report(source_root: Path, limit: int) -> None:
    """Chunk den gesamten Quellordner und zeige die relevantesten Tabellenproben."""
    config = SeederConfig("localhost", 7000, "mach_bhb_reference", 10 * 1024 * 1024, 64)
    chunker = MachDoclingChunker()
    tables: list[AsciiDocTable] = []
    skipped: list[str] = []
    files = table_source_files(source_root, config)
    for path in files:
        source_path = path.relative_to(source_root).as_posix()
        text = read_document(path, config)
        if not text:
            skipped.append(source_path)
            continue
        tables.extend(extract_tables(source_path, text))
    tables.sort(
        key=lambda table: (
            table.characters_after_table > TABLE_END_THRESHOLD,
            -len(table.normalized_text),
            table.characters_after_table,
            table.source_path,
            table.position,
        )
    )
    print(f"Geprueft: {len(tables)} Tabellen in {len(files)} Tabellendateien; übersprungen: {len(skipped)} Dateien.", flush=True)
    for table in tables[:limit]:
        text = read_document(source_root / table.source_path, config)
        if not text:
            raise RuntimeError(f"selected table source cannot be read: {table.source_path}")
        chunks = chunker.split(text)
        print_table_report(table, chunks)


def inspect_file(source_file: Path) -> None:
    """Pruefe alle Tabellen einer einzelnen Datei ohne den restlichen Korpus zu lesen."""
    config = SeederConfig("localhost", 7000, "mach_bhb_reference", 10 * 1024 * 1024, 64)
    text = read_document(source_file, config)
    if not text:
        raise ValueError(f"source file is empty, binary, or unreadable: {source_file}")
    chunks = MachDoclingChunker().split(text)
    tables = extract_tables(source_file.name, text)
    print(f"Geprueft: {len(tables)} Tabellen in {source_file.name}; erzeugte Chunks: {len(chunks)}.", flush=True)
    for table in tables:
        print_table_report(table, chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prueft die Docling-Chunks grosser MACH-AsciiDoc-Tabellen ohne Chroma-Zugriff.")
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--source-file", type=Path)
    parser.add_argument("--limit", type=int, default=MAX_TABLES_TO_SHOW)
    arguments = parser.parse_args()
    if arguments.source_file:
        source_file = arguments.source_file.resolve()
        if not source_file.is_file():
            raise ValueError(f"source file does not exist or is not a regular file: {source_file}")
        inspect_file(source_file)
        return
    source_root = arguments.source_root.resolve()
    if not source_root.is_dir():
        raise ValueError(f"source root does not exist or is not a directory: {source_root}")
    if arguments.limit < 1:
        raise ValueError("limit must be positive")
    build_report(source_root, arguments.limit)


if __name__ == "__main__":
    main()
