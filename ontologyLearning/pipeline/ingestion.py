"""Dokumenteinlesen und strukturbewusstes Chunking.

Das Inhaltsverzeichnis eines Handbuchs ist bereits ein Taxonomieskelett. Diese
Stufe wirft es nicht weg, sondern haengt jedem Chunk seinen Ueberschriftenpfad an;
spaetere Stufen nutzen ihn als Kontext und als Kandidat fuer subClassOf-Kanten.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Iterable, Iterator

from .models import Chunk

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_NUMBERED_HEADING = re.compile(r"^(\d+(?:\.\d+){0,4})\.?\s+(\S.{0,110})$")
_UPPER_HEADING = re.compile(r"^([A-ZÄÖÜ][^a-z\n]{3,80})$")
_WORD = re.compile(r"\S+")

SUPPORTED_SUFFIXES = {".txt", ".md", ".markdown", ".pdf", ".json", ".jsonl"}


class Section:
    """Ein Textabschnitt unterhalb eines Ueberschriftenpfads."""

    def __init__(self, heading_path: list[str]) -> None:
        self.heading_path = heading_path
        self.lines: list[str] = []

    @property
    def text(self) -> str:
        return "\n".join(self.lines).strip()


def read_document(path: Path) -> str:
    """Rohtext eines Dokuments; PDF nur, wenn pypdf verfuegbar ist."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _read_pdf(path)
    return path.read_text(encoding="utf-8", errors="replace")


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as error:
        raise RuntimeError("pypdf ist nicht installiert; PDF kann nicht gelesen werden") from error
    reader = PdfReader(str(path))
    # Seitenumbrueche bleiben als Marker erhalten, damit Belegstellen auffindbar sind.
    pages = [(page.extract_text() or "") for page in reader.pages]
    return "\n\n".join(f"[Seite {number}]\n{text}" for number, text in enumerate(pages, start=1))


def split_sections(text: str, *, detect_numbered: bool = True) -> list[Section]:
    """Text an Ueberschriften zerlegen und den Pfad mitfuehren."""
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    current = Section([])

    for line in text.splitlines():
        level, title = _heading_of(line, detect_numbered=detect_numbered)
        if level is None:
            current.lines.append(line)
            continue
        if current.text:
            sections.append(current)
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        current = Section([item[1] for item in stack])

    if current.text:
        sections.append(current)
    return sections or [Section([])]


def _heading_of(line: str, *, detect_numbered: bool) -> tuple[int | None, str]:
    stripped = line.strip()
    if not stripped:
        return None, ""
    md = _MD_HEADING.match(stripped)
    if md:
        return len(md.group(1)), md.group(2).strip()
    if detect_numbered:
        numbered = _NUMBERED_HEADING.match(stripped)
        if numbered and not stripped.endswith(('.', ':', ',', ';')):
            return numbered.group(1).count(".") + 1, stripped
        if _UPPER_HEADING.match(stripped) and len(stripped.split()) <= 10:
            return 1, stripped
    return None, ""


def chunk_sections(
    sections: Iterable[Section],
    document: str,
    *,
    size: int = 700,
    overlap: int = 80,
) -> list[Chunk]:
    """Abschnitte in Chunks fester Wortlaenge schneiden, Ueberschriftenpfad erhalten."""
    chunks: list[Chunk] = []
    for section in sections:
        words = _WORD.findall(section.text)
        if not words:
            continue
        step = max(1, size - overlap)
        for start in range(0, len(words), step):
            window = words[start : start + size]
            if not window:
                continue
            body = " ".join(window)
            chunks.append(
                Chunk(
                    id=_chunk_id(document, section.heading_path, start, body),
                    document=document,
                    heading_path=list(section.heading_path),
                    text=body,
                    token_count=len(window),
                )
            )
            if start + size >= len(words):
                break
    return chunks


def _chunk_id(document: str, heading_path: list[str], start: int, body: str) -> str:
    """Stabile ID: gleicher Text ergibt dieselbe ID, damit Resume trennscharf ist."""
    digest = hashlib.sha1(
        "|".join([document, ">".join(heading_path), str(start), body[:200]]).encode("utf-8")
    ).hexdigest()
    return digest[:16]


def load_path(path: Path, *, size: int = 700, overlap: int = 80) -> list[Chunk]:
    """Ein Dokument oder ein Verzeichnis einlesen und chunken."""
    if path.is_dir():
        chunks: list[Chunk] = []
        for child in sorted(path.rglob("*")):
            if child.is_file() and child.suffix.lower() in SUPPORTED_SUFFIXES:
                chunks.extend(load_path(child, size=size, overlap=overlap))
        return chunks

    suffix = path.suffix.lower()
    if suffix in {".json", ".jsonl"} and _looks_like_hotpotqa(path):
        return list(load_hotpotqa(path, size=size, overlap=overlap))

    text = read_document(path)
    sections = split_sections(text, detect_numbered=suffix != ".md")
    return chunk_sections(sections, path.name, size=size, overlap=overlap)


def _looks_like_hotpotqa(path: Path) -> bool:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        head = handle.read(4000)
    return '"context"' in head and '"supporting_facts"' in head


def load_hotpotqa(
    path: Path,
    *,
    limit: int | None = None,
    size: int = 700,
    overlap: int = 80,
) -> Iterator[Chunk]:
    """HotpotQA-Kontextabsaetze als Dokumente; jeder Titel wird zum Ueberschriftenpfad."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    seen: set[str] = set()
    emitted = 0
    for item in payload:
        for title, sentences in item.get("context", []):
            if title in seen:
                continue
            seen.add(title)
            body = " ".join(sentence.strip() for sentence in sentences).strip()
            if not body:
                continue
            section = Section([title])
            section.lines = [body]
            yield from chunk_sections([section], title, size=size, overlap=overlap)
            emitted += 1
            if limit is not None and emitted >= limit:
                return
