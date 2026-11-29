"""ERP-only AsciiDoc table parsing and provenance-preserving retrieval units."""
from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable


TABLE_INDEX_VERSION = "erp-tables-v1"
TOKENIZER_MODEL = "Qwen/Qwen3-Embedding-4B"


class TableParseError(ValueError):
    """The source cannot be indexed without losing table structure."""


@dataclass
class Cell:
    text: str
    rowspan: int = 1
    colspan: int = 1
    anchors: list[str] = field(default_factory=list)


@dataclass
class TableRow:
    number: int
    values: list[str]
    cells: list[Cell]
    role: str = "body"

    @property
    def key(self) -> str:
        return self.values[0].strip() or f"Zeile {self.number}"


@dataclass
class SourceTable:
    number: int
    caption: str
    headings: list[str]
    start_line: int
    end_line: int
    source: str
    headers: list[str]
    rows: list[TableRow]


@dataclass
class TableUnit:
    text: str
    table: SourceTable
    row_numbers: list[int]
    kind: str = "table_row"


class _TableHTML(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows: list[tuple[str, list[Cell]]] = []
        self.role = "body"
        self.current_row: list[Cell] | None = None
        self.current_cell: Cell | None = None
        self.depth = 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "table":
            self.depth += 1
            return
        if self.depth > 1:
            if self.current_cell is not None and tag in ("tr", "td", "p", "div", "li", "br"):
                self.current_cell.text += "\n"
            return
        if tag in ("thead", "tbody", "tfoot"):
            self.role = {"thead": "head", "tbody": "body", "tfoot": "foot"}[tag]
        elif tag == "tr":
            self.current_row = []
        elif tag in ("td", "th"):
            self.current_cell = Cell("", int(attrs.get("rowspan", 1)), int(attrs.get("colspan", 1)))
            if self.current_row is None:
                raise TableParseError("Cell outside a table row")
            self.current_row.append(self.current_cell)
        if self.current_cell is not None:
            if attrs.get("id"):
                self.current_cell.anchors.append(attrs["id"])
            if tag in ("p", "div", "li", "br", "pre"):
                self.current_cell.text += "\n"

    def handle_endtag(self, tag):
        if tag == "table":
            self.depth -= 1
            return
        if self.depth > 1:
            if self.current_cell is not None and tag in ("p", "div", "tr", "td", "li"):
                self.current_cell.text += "\n"
            return
        if tag in ("td", "th") and self.current_cell is not None:
            self.current_cell.text = self.current_cell.text.strip()
            self.current_cell = None
        elif tag == "tr" and self.current_row is not None:
            self.rows.append((self.role, self.current_row))
            self.current_row = None
        elif tag in ("p", "div", "li", "pre") and self.current_cell is not None:
            self.current_cell.text += "\n"

    def handle_data(self, data):
        if self.current_cell is not None:
            self.current_cell.text += data


def _grid(rows: list[tuple[str, list[Cell]]]) -> tuple[list[str], list[TableRow]]:
    occupied: dict[tuple[int, int], str] = {}
    width = 0
    for r, (_, cells) in enumerate(rows):
        col = 0
        for cell in cells:
            while (r, col) in occupied:
                col += 1
            if cell.rowspan < 1 or cell.colspan < 1 or r + cell.rowspan > len(rows):
                raise TableParseError("Invalid table cell span")
            for rr in range(r, r + cell.rowspan):
                for cc in range(col, col + cell.colspan):
                    if (rr, cc) in occupied:
                        raise TableParseError("Overlapping table cell spans")
                    occupied[rr, cc] = cell.text
            col += cell.colspan
            width = max(width, col)
    heads = [r for r, (role, _) in enumerate(rows) if role == "head"]
    headers = []
    for col in range(width):
        parts = list(dict.fromkeys(occupied.get((r, col), "") for r in heads))
        headers.append(" / ".join(p for p in parts if p) or f"Spalte {col + 1}")
    body = []
    for r, (role, cells) in enumerate(rows):
        if role != "head":
            values = [occupied.get((r, col), "") for col in range(width)]
            body.append(TableRow(len(body) + 1, values, cells, role))
    return headers, body


def _delimiter_line(lines: list[str], start: int) -> int:
    """Liefert die Zeile des Tabellen-Delimiters ab der von asciidoctor.js gemeldeten Zeile.

    In Beschreibungslisten (`Begriff::` mit `+`) meldet asciidoctor.js nach einer
    doppelten Leerzeile die Attributzeile statt des Delimiters. Vorgelaufen wird
    nur ueber Attribut-, Anker-, Titel- und Leerzeilen, damit kein fremder
    Delimiter weiter unten getroffen wird.
    """
    for index in range(start, len(lines)):
        stripped = lines[index].strip()
        if re.fullmatch(r"[|,:!]===+", stripped):
            return index
        if stripped and not re.fullmatch(r"\[.*\]|\.[^.\s].*", stripped):
            break
    raise TableParseError(f"Unsupported table source boundary at line {start + 1}")


def parse_tables(text: str) -> list[SourceTable]:
    """Parse locally with includes disabled; never fetch files or link targets."""
    runner = Path(__file__).with_name("asciidoc") / "tables.cjs"
    try:
        result = subprocess.run(
            ["node", str(runner)], input=json.dumps({"text": text}),
            text=True, encoding="utf-8", capture_output=True, timeout=60,
            check=False, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise TableParseError("ERP table parser unavailable; install Node and run npm ci in mach/asciidoc") from error
    if result.returncode:
        raise TableParseError(f"ERP AsciiDoc parsing failed: {result.stderr[-2000:]}")
    payload = json.loads(result.stdout)
    lines = text.splitlines(keepends=True)
    tables = []
    for number, entry in enumerate(payload["tables"], 1):
        start = entry["line"] - 1
        if start < 0 or start >= len(lines):
            raise TableParseError("Table source position is missing")
        start = _delimiter_line(lines, start)
        delimiter = lines[start].strip()
        end = next((i for i in range(start + 1, len(lines)) if lines[i].strip() == delimiter), None)
        if end is None:
            raise TableParseError(f"Unclosed table at line {start + 1}")
        parser = _TableHTML()
        parser.feed(entry["html"])
        headers, rows = _grid(parser.rows)
        if headers and not rows:
            continue
        if not headers:
            raise TableParseError(f"Empty or incomplete table at line {start + 1}")
        tables.append(SourceTable(number, entry["title"] or f"Tabelle {number}", entry["headings"], start + 1, end + 1, "".join(lines[start:end + 1]), headers, rows))
    return tables


def table_units(table: SourceTable, document_name: str, count: Callable[[str], int], budget: int = 1000) -> list[TableUnit]:
    """Keep complete rows when possible and repeat identity on every cell fragment."""
    context = " / ".join(table.headings)
    prefix = f"Abschnitt: {context}\nTabelle: {table.caption}\nTabellen-ID: {table.number}\n"
    source = f"Quellzeilen der Tabelle: {table.start_line}-{table.end_line}\n"

    def fits(value: str) -> bool:
        return count(f"{document_name}\n{value}") <= budget

    units = []
    for row in table.rows:
        identity = f"Zeile {row.number} ({row.role}): {row.key}\n"
        fields = [f"{header}: {value}" for header, value in zip(table.headers, row.values)]
        full = prefix + source + identity + "\n".join(fields)
        if fits(full):
            units.append(TableUnit(full, table, [row.number]))
            continue
        for header, value in zip(table.headers, row.values):
            conditions = "\n".join(
                f"{label}: {content}" for label, content in zip(table.headers, row.values)
                if label != header and re.search(r"pflicht|bedingung|^typ$", label, re.I)
            )
            cell_prefix = prefix + source + identity + conditions + f"\nSpalte: {header}\nZellinhalt (ggf. Fortsetzung):\n"
            if not fits(cell_prefix + "Text"):
                raise TableParseError(f"Table {table.number}, row {row.number}: identity/header exceeds token budget")
            remaining = value
            while remaining:
                if fits(cell_prefix + remaining):
                    part, remaining = remaining, ""
                else:
                    boundaries = [m.end() for m in re.finditer(r"\s+", remaining)]
                    low, high, best = 0, len(boundaries) - 1, 0
                    while low <= high:
                        mid = (low + high) // 2
                        if fits(cell_prefix + remaining[:boundaries[mid]]):
                            best, low = boundaries[mid], mid + 1
                        else:
                            high = mid - 1
                    if not best:
                        raise TableParseError(f"Table {table.number}, row {row.number}: unbreakable value exceeds budget")
                    preferred = [m.end() for m in re.finditer(r"\n\s*\n|[.!?]\s+", remaining[:best])]
                    cut = preferred[-1] if preferred and preferred[-1] >= best // 2 else best
                    part, remaining = remaining[:cut], remaining[cut:]
                units.append(TableUnit(cell_prefix + part, table, [row.number], "table_cell_fragment"))
            if not value:
                units.append(TableUnit(cell_prefix, table, [row.number], "table_cell_fragment"))
    return units
