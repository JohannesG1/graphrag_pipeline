from __future__ import annotations

import base64
import hashlib
import io
import re

from .models import Finding, SourceBlock, SourceRequest, SourceRevision, stable_id


HEADING = re.compile(r"^\s*(#{1,6}|={1,6})\s+(.+?)\s*#*\s*$")
NUMBER = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+\S")
TECHNICAL = re.compile(r"(?<![\w.-])(?:[A-Za-z][\w]*(?:[_./-][\w]+)+|[A-Z][a-z]+(?:[A-Z][A-Za-z0-9]*)+)(?![\w.-])")
HEADER_WORDS = {"name", "feld", "feldname", "bezeichnung", "attribut", "attribute", "spalte", "parameter", "beschreibung", "datentyp", "typ", "laenge", "länge"}


def create_source(request: SourceRequest) -> SourceRevision:
    raw = base64.b64decode(request.content, validate=True) if request.format == "pdf_base64" else request.content.encode("utf-8")
    if len(raw) > 48_000_000:
        raise ValueError("Source exceeds 48 MB")
    content_hash = hashlib.sha256(raw).hexdigest()
    id_ = stable_id("source", request.corpus_id, request.source_key, request.name, request.format, request.release, content_hash, [item.model_dump() for item in request.assertions])
    return SourceRevision(**request.model_dump(), id=id_, content_hash=content_hash)


def split_cells(text: str) -> list[str]:
    return [part.strip().replace(r"\|", "|") for part in re.split(r"(?<!\\)\|", text.strip().strip("|"))]


def parse_source(source: SourceRevision, max_characters: int = 3000) -> tuple[list[SourceBlock], list[Finding]]:
    findings = []
    if source.format == "pdf_base64":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(base64.b64decode(source.content, validate=True)))
        if reader.is_encrypted:
            raise ValueError("Encrypted PDFs must be decrypted before import")
        blocks = []
        for index, page in enumerate(reader.pages, 1):
            text = page.extract_text(extraction_mode="layout") or ""
            parsed, local = parse_text(source.id, text, max_characters, page=index)
            for block in parsed:
                block.quality = "uncertain"
            blocks.extend(parsed)
            findings.extend(local)
            if not text.strip():
                findings.append(Finding(code="empty_pdf_page", message=f"Page {index} has no extracted text"))
        findings.append(Finding(code="pdf_layout_unverified", message="PDF text and page locations retained; table layout requires source verification"))
        return blocks, findings
    return parse_text(source.id, source.content, max_characters, markdown=source.format == "markdown")


def parse_text(source_id: str, text: str, max_characters: int, *, page=None, markdown=True):
    lines = text.splitlines(keepends=True)
    offsets, cursor = [], 0
    for line in lines:
        offsets.append(cursor)
        cursor += len(line)
    headings = [HEADING.match(line) for line in lines] if markdown else []
    flattened = sum(bool(match and len(match[1]) == 2) for match in headings) > 5 and any(match and NUMBER.match(match[2]) for match in headings)
    stack, blocks, findings = [], [], []
    table_id, headers, header_id = None, [], None
    paragraph_start = None
    numeric_depth = 0
    uncertain_header = False

    def emit(kind, start, end, line, **extra):
        body = text[start:end]
        if not body.strip():
            return None
        block = SourceBlock(id=stable_id("block", source_id, page, start, end, body), source_id=source_id, text=body, kind=kind, parent_id=stack[-1][1].id if stack else None, heading_path=[item[1].text.strip().lstrip("#= ") for item in stack], start=start, end=end, line=line, page=page, terms=list(dict.fromkeys(TECHNICAL.findall(body))), **extra)
        blocks.append(block)
        return block

    def flush(end_line):
        nonlocal paragraph_start
        if paragraph_start is None:
            return
        start = offsets[paragraph_start]
        end = offsets[end_line] if end_line < len(lines) else len(text)
        while start < end:
            stop = min(end, start + max_characters)
            if stop < end:
                boundary = text.rfind(" ", start + max_characters // 2, stop)
                if boundary > start:
                    stop = boundary
            content = text[start:stop].lstrip()
            kind = "notice" if re.match(r"(?:>|Hinweis\b|Achtung\b|Warnung\b|NOTE:|TIP:)", content, re.I) else "step" if re.match(r"(?:\d+[.)]|[-*])\s", content) else "paragraph"
            emit(kind, start, stop, paragraph_start + 1)
            start = stop
        paragraph_start = None

    for i, line in enumerate(lines):
        match = HEADING.match(line) if markdown else None
        if match:
            flush(i)
            numeric = NUMBER.match(match[2])
            if numeric:
                numeric_depth = len(numeric[1].split("."))
                depth = numeric_depth
            else:
                depth = numeric_depth + 1 if flattened and numeric_depth else len(match[1])
            while stack and stack[-1][0] >= depth:
                stack.pop()
            block = emit("heading", offsets[i], offsets[i] + len(line), i + 1)
            stack.append((depth, block))
            table_id, headers, header_id = None, [], None
        elif markdown and line.strip().startswith("|") and line.count("|") >= 2:
            flush(i)
            values = split_cells(line)
            if all(re.fullmatch(r":?-+:?", value) for value in values if value):
                continue
            if table_id is None:
                table_id = stable_id("table", source_id, page, offsets[i])
                headers = values
                uncertain_header = not any(value.casefold() in HEADER_WORDS for value in headers)
                header = emit("paragraph", offsets[i], offsets[i] + len(line), i + 1, table_id=table_id)
                header_id = header.id
                if uncertain_header:
                    header.quality = "uncertain"
                    findings.append(Finding(code="unknown_table_header", subjects=[header.id], message="Table header could not be identified reliably"))
            elif values != headers:
                uncertain = uncertain_header or len(values) != len(headers) or len(set(headers)) != len(headers)
                block = emit("table_row", offsets[i], offsets[i] + len(line), i + 1, table_id=table_id, cells=dict(zip(headers, values)) if not uncertain else {}, context_ids=[header_id] if header_id else [], quality="uncertain" if uncertain else "structured")
                if uncertain:
                    findings.append(Finding(code="table_shape", subjects=[block.id], message="Ambiguous table columns retained as original text"))
        elif not line.strip():
            flush(i)
            table_id, headers, header_id = None, [], None
        else:
            if re.match(r"\s*(?:\d+[.)]|[-*])\s", line) or re.match(r"\s*(?:>|Hinweis\b|Achtung\b|Warnung\b|NOTE:|TIP:)", line, re.I):
                flush(i)
            if table_id:
                findings.append(Finding(code="table_continuation", message=f"Unresolved text after table at line {i+1}"))
                table_id, headers, header_id = None, [], None
            if paragraph_start is None:
                paragraph_start = i
    flush(len(lines))
    notices = {}
    for block in blocks:
        if block.kind == "notice":
            notices.setdefault(block.parent_id, []).append(block.id)
    for block in blocks:
        if block.kind in {"table_row", "step"}:
            block.context_ids = list(dict.fromkeys([*block.context_ids, *notices.get(block.parent_id, [])]))
    return blocks, findings
