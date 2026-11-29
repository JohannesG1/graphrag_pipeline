"""Structured ERP tables attached to retrieved source chunks."""

import json

from pydantic import BaseModel, Field

from hippoRag2Retrieval.models import HippoRag2Retrieval
from indexingTyped.HippoRag2TypedRetriever import HippoRag2PriorRetrieval
from indexingTyped.LightRagUnifiedRetriever import LightRagUnifiedRetrieval
from indexingTyped.UnifiedOntologyRetriever import HippoRag2UnifiedRetrieval
from indexingTyped.SignatureWeightRetriever import HippoRag2SignatureWeightRetrieval
from indexingTyped.models import HippoRag2AnswerTypeRetrieval, LightRagAnswerTypeRetrieval
from lightRag.models import LightRagRetrieval, RankedChunk
from lightRagOgrRetrieval.models import LightRagOgrRetrieval
from mach.tables import Cell
from qasaRetrieval.models import QasaRetrieval


class ErpTableRowView(BaseModel):
    number: int
    key: str
    role: str
    values: list[str]
    cells: list[Cell]


class ErpTableView(BaseModel):
    id: str
    document_id: str
    document_name: str
    url: str | None = None
    number: int
    caption: str
    headings: list[str]
    headers: list[str]
    start_line: int
    end_line: int
    source: str
    matched_row_numbers: list[int]
    matching_chunk_ids: list[str]
    rows: list[ErpTableRowView]


class ErpHippoRag2Retrieval(HippoRag2Retrieval):
    table_chunks: list[RankedChunk] = Field(default_factory=list)
    tables: list[ErpTableView] = Field(default_factory=list)


class ErpHippoRag2PriorRetrieval(HippoRag2PriorRetrieval):
    table_chunks: list[RankedChunk] = Field(default_factory=list)
    tables: list[ErpTableView] = Field(default_factory=list)


class ErpHippoRag2UnifiedRetrieval(HippoRag2UnifiedRetrieval):
    table_chunks: list[RankedChunk] = Field(default_factory=list)
    tables: list[ErpTableView] = Field(default_factory=list)


class ErpHippoRag2SignatureWeightRetrieval(HippoRag2SignatureWeightRetrieval):
    table_chunks: list[RankedChunk] = Field(default_factory=list)
    tables: list[ErpTableView] = Field(default_factory=list)


class ErpHippoRag2AnswerTypeRetrieval(HippoRag2AnswerTypeRetrieval):
    table_chunks: list[RankedChunk] = Field(default_factory=list)
    tables: list[ErpTableView] = Field(default_factory=list)


class ErpLightRagRetrieval(LightRagRetrieval):
    table_chunks: list[RankedChunk] = Field(default_factory=list)
    tables: list[ErpTableView] = Field(default_factory=list)


class ErpLightRagAnswerTypeRetrieval(LightRagAnswerTypeRetrieval):
    table_chunks: list[RankedChunk] = Field(default_factory=list)
    tables: list[ErpTableView] = Field(default_factory=list)


class ErpLightRagEvidenceFusionRetrieval(LightRagOgrRetrieval):
    table_chunks: list[RankedChunk] = Field(default_factory=list)
    tables: list[ErpTableView] = Field(default_factory=list)


class ErpLightRagUnifiedRetrieval(LightRagUnifiedRetrieval):
    table_chunks: list[RankedChunk] = Field(default_factory=list)
    tables: list[ErpTableView] = Field(default_factory=list)


class ErpQasaRetrieval(QasaRetrieval):
    table_chunks: list[RankedChunk] = Field(default_factory=list)
    tables: list[ErpTableView] = Field(default_factory=list)


def attach_tables(result, response_type, table_store, storage, embedder, table_limit, context_limit):
    native_chunk_ids = [item.chunk.id for item in result.chunks]
    native_ids = set(native_chunk_ids)
    table_chunks = []
    if table_limit:
        embedding = embedder.batch_encode_queries([result.question])[0]
        hits = table_store.search_table_chunks(embedding, table_limit)
        chunks = {chunk.id: chunk for chunk in storage.get_chunk_texts(
            hit["id"] for hit in hits
        )}
        table_chunks = [
            RankedChunk(chunk=chunks[hit["id"]], score=hit["score"], source="vector")
            for hit in hits if hit["id"] in chunks
        ]
    selected_ids = list(dict.fromkeys([
        *native_chunk_ids, *(item.chunk.id for item in table_chunks),
    ]))
    tables = table_store.get_tables_for_chunks(selected_ids)
    extra = [item for item in table_chunks if item.chunk.id not in native_ids]
    context = result.context
    if extra:
        table_context = "\n".join(
            f"[{item.chunk.document_name}#{item.chunk.position}; table-vector={item.score:.4f}]\n"
            f"{item.chunk.text}" for item in extra
        )
        context = ("-----ERP Table Rows-----\n" + table_context + "\n" + context)[:context_limit]
    return response_type.model_validate({
        **result.model_dump(), "table_chunks": table_chunks,
        "tables": tables, "context": context,
    })


def tables_from_rows(bindings, rows):
    by_id = {}
    for item in bindings:
        table_id = item["table_id"]
        entry = by_id.get(table_id)
        if entry is None:
            entry = {
                "id": table_id,
                "document_id": item["document_id"],
                "document_name": item["document_name"],
                "url": item.get("url"),
                "number": item["number"],
                "caption": item["caption"],
                "headings": item["headings"],
                "headers": item["headers"],
                "start_line": item["start_line"],
                "end_line": item["end_line"],
                "source": item["source"],
                "matched_row_numbers": set(),
                "matching_chunk_ids": set(),
                "rows": [],
            }
            by_id[table_id] = entry
        entry["matched_row_numbers"].add(item["matched_row_number"])
        entry["matching_chunk_ids"].add(item["chunk_id"])
    for item in rows:
        entry = by_id.get(item["table_id"])
        if entry is None:
            continue
        entry["rows"].append(ErpTableRowView(
            number=item["number"],
            key=item["key"],
            role=item["role"],
            values=item["values"],
            cells=[Cell(**cell) for cell in json.loads(item["cells_json"])],
        ))
    return [ErpTableView.model_validate({
        **entry,
        "matched_row_numbers": sorted(entry["matched_row_numbers"]),
        "matching_chunk_ids": sorted(entry["matching_chunk_ids"]),
        "rows": sorted(entry["rows"], key=lambda row: row.number),
    }) for entry in by_id.values()]
