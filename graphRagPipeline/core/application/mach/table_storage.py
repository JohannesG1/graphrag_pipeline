"""Source tables are stored separately from the shared semantic Entity graph."""
from dataclasses import asdict
import json
import threading

from lightRag.LightRagDocumentProcessor import stable_id
from mach.tables import TABLE_INDEX_VERSION
from mach.table_retrieval import tables_from_rows

_SCHEMA_CONNECTIONS = set()
_SCHEMA_LOCK = threading.Lock()


def _compatible(row):
    """Ohne Version ist nur ein gescheiterter oder abgebrochener Versuch vor `save` wiederholbar, kein fertiges Altdokument."""
    version = row["version"]
    if version is None:
        return row.get("status") in ("failed", "pending", "processing")
    return version == TABLE_INDEX_VERSION


class ErpTableStore:
    def __init__(self, connection):
        self.connection = connection

    def assert_compatible(self, document_id):
        rows = self.connection.execute_query(
            "MATCH (d:Document {lightRagId:$id}) "
            "RETURN d.erpTableVersion AS version, d.lightRagStatus AS status",
            {"id": document_id},
        )
        if any(not _compatible(row) for row in rows):
            raise ValueError("Document ID belongs to a different indexing version; use a new document_id or omit it")

    def ensure_schema(self):
        key = id(self.connection)
        if key in _SCHEMA_CONNECTIONS:
            return
        with _SCHEMA_LOCK:
            if key not in _SCHEMA_CONNECTIONS:
                self.connection._ensureVectorIndex(
                    "erp_table_chunk_embedding_index", "ERPTableChunk", "embedding",
                )
                self.connection.execute_query(
                    """MATCH (d:Document)-[:HAS_TABLE]->(:ERPTable)-[:HAS_ROW]->(:ERPTableRow)
                         <-[:SOURCE_ROW]-(c:Chunk)
                       WHERE d.erpTableVersion=$version
                       SET c:ERPTableChunk""",
                    {"version": TABLE_INDEX_VERSION},
                )
                _SCHEMA_CONNECTIONS.add(key)

    def get_tables_for_chunks(self, chunk_ids):
        ids = list(dict.fromkeys(chunk_ids))
        if not ids:
            return []
        bindings = self.connection.execute_query(
            """UNWIND $chunk_ids AS chunk_id
               MATCH (c:Chunk {lightRagId:chunk_id})-[:SOURCE_ROW]->(matched:ERPTableRow)
                     <-[:HAS_ROW]-(t:ERPTable)<-[:HAS_TABLE]-(d:Document)
               WHERE d.erpTableVersion=$version
               RETURN chunk_id, matched.number AS matched_row_number,
                      t.id AS table_id, t.documentId AS document_id,
                      coalesce(d.lightRagName,d.document,'') AS document_name,
                      d.lightRagUrl AS url, t.number AS number,
                      t.caption AS caption, t.headings AS headings,
                      t.headers AS headers, t.startLine AS start_line,
                      t.endLine AS end_line, t.source AS source""",
            {"chunk_ids": ids, "version": TABLE_INDEX_VERSION},
        )
        table_ids = list(dict.fromkeys(item["table_id"] for item in bindings))
        if not table_ids:
            return []
        rows = self.connection.execute_query(
            """MATCH (t:ERPTable)-[:HAS_ROW]->(r:ERPTableRow)
               WHERE t.id IN $table_ids
               RETURN t.id AS table_id, r.number AS number, r.key AS key,
                      r.role AS role, r.cellValues AS values,
                      r.cellsJson AS cells_json
               ORDER BY table_id, number""",
            {"table_ids": table_ids},
        )
        return tables_from_rows(bindings, rows)

    def search_table_chunks(self, embedding, top_k):
        if not embedding or top_k < 1:
            return []
        self.ensure_schema()
        rows = self.connection.execute_query(
            """CALL db.index.vector.queryNodes('erp_table_chunk_embedding_index',$top_k,$embedding)
               YIELD node, score
               MATCH (node)-[:SOURCE_ROW]->(:ERPTableRow)<-[:HAS_ROW]-(:ERPTable)
                     <-[:HAS_TABLE]-(d:Document)
               WHERE d.erpTableVersion=$version
               RETURN DISTINCT node.lightRagId AS id, score
               ORDER BY score DESC LIMIT $top_k""",
            {"embedding": embedding, "top_k": top_k, "version": TABLE_INDEX_VERSION},
        )
        return [{"id": row["id"], "score": float(row["score"])} for row in rows if row.get("id")]
    def save(self, document, tables, chunks):
        table_records, row_records, evidence = [], [], []
        for table in tables:
            table_id = stable_id("erp-table", document.id, str(table.number))
            table_records.append({"id": table_id, "number": table.number, "caption": table.caption, "headings": table.headings, "headers": table.headers, "source": table.source, "start": table.start_line, "end": table.end_line})
            for row in table.rows:
                row_records.append({"id": stable_id("erp-row", table_id, str(row.number)), "table_id": table_id, "number": row.number, "key": row.key, "role": row.role, "values": row.values, "cells_json": json.dumps([asdict(cell) for cell in row.cells], ensure_ascii=False)})
        for chunk in chunks:
            if not getattr(chunk, "table_number", None):
                continue
            table_id = stable_id("erp-table", document.id, str(chunk.table_number))
            for number in chunk.row_numbers:
                evidence.append({"chunk_id": chunk.id, "row_id": stable_id("erp-row", table_id, str(number)), "kind": chunk.table_kind})
        self.connection.execute_query(
            """MATCH (d:Document {lightRagId:$document_id})
               SET d.erpTableVersion=$version
               WITH d UNWIND $tables AS item
               MERGE (t:ERPTable {id:item.id})
               SET t.documentId=$document_id, t.number=item.number,
                   t.caption=item.caption, t.headings=item.headings, t.headers=item.headers,
                   t.source=item.source, t.startLine=item.start, t.endLine=item.end
               MERGE (d)-[:HAS_TABLE]->(t)
               WITH DISTINCT d
               UNWIND $rows AS item
               MATCH (t:ERPTable {id:item.table_id})
               MERGE (r:ERPTableRow {id:item.id})
               SET r.documentId=$document_id, r.number=item.number, r.key=item.key,
                   r.role=item.role, r.cellValues=item.values, r.cellsJson=item.cells_json
               MERGE (t)-[:HAS_ROW]->(r)
               WITH DISTINCT d
               UNWIND $evidence AS item
               MATCH (c:Chunk {lightRagId:item.chunk_id}), (r:ERPTableRow {id:item.row_id})
               SET c:ERPTableChunk, c.erpTableKind=item.kind
               MERGE (c)-[:SOURCE_ROW]->(r)""",
            {"document_id": document.id, "version": TABLE_INDEX_VERSION, "tables": table_records, "rows": row_records, "evidence": evidence},
        )


def get_erp_table_store():
    from db.DbConnection import getDbConnection
    return ErpTableStore(getDbConnection())
