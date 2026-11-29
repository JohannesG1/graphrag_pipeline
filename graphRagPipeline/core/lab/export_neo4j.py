from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

from lightRag.models import (
    LIGHTRAG_INDEX_VERSION,
    LightRagChunk,
    LightRagDocument,
    LightRagEntity,
    LightRagRelation,
)

from .similarity import DEFAULT_SCORE_CONVENTION, validate_score_convention
from .snapshot import SNAPSHOT_FORMAT_VERSION, VECTOR_KINDS, SnapshotManifest


DEFAULT_PAGE_SIZE = 500

# Dieselben Property-Namen wie `lightRag/storage.py::_migration_read_params`.
# Weichen sie ab, exportiert der Snapshot leere Felder statt zu scheitern -
# deshalb stehen sie hier einmal und werden in jede Query eingesetzt.
_PROPERTIES = {
    "description_property": "lightRagDescription",
    "description_fragments_property": "lightRagDescriptionFragments",
    "all_source_chunk_ids_property": "lightRagAllSourceChunkIds",
    "source_chunk_ids_property": "lightRagSourceChunkIds",
    "index_version_property": "lightRagIndexVersion",
    "keywords_property": "keywords",
    "mention_count_property": "mentionCount",
    "typed_primary_type_property": "typedPrimaryType",
    "ontology_primary_type_property": "indexingOntologyPrimaryType",
    "entity_type_property": "lightRagEntityType",
}

_COUNT_QUERIES = {
    "documents": "MATCH (d:Document) WHERE d.lightRagId IS NOT NULL "
                 "RETURN count(d) AS total",
    "chunks": "MATCH (c:Chunk) WHERE c.lightRagId IS NOT NULL "
              "RETURN count(c) AS total",
    "entities": "MATCH (e:Entity) RETURN count(e) AS total",
    "relations": "MATCH (:Entity)-[r:RELATED]->(:Entity) RETURN count(r) AS total",
}

_DOCUMENT_QUERY = """MATCH (d:Document) WHERE d.lightRagId IS NOT NULL
   RETURN d.lightRagId AS id,
          coalesce(d.lightRagName,d.document,'') AS name,
          coalesce(d.lightRagContentHash,'') AS content_hash,
          coalesce(d.lightRagContentSummary,'') AS content_summary,
          coalesce(d.lightRagContentLength,0) AS content_length,
          coalesce(d.lightRagCreatedAt,d.lightRagUpdatedAt,
                   '1970-01-01T00:00:00+00:00') AS created_at,
          coalesce(d.lightRagIndexVersion,$version) AS index_version
   ORDER BY id SKIP $skip LIMIT $limit"""

_CHUNK_QUERY = """MATCH (c:Chunk) WHERE c.lightRagId IS NOT NULL
   RETURN c.lightRagId AS id,
          coalesce(c.lightRagDocumentId,c.document,'') AS document_id,
          coalesce(c.document,'') AS document_name,
          coalesce(c.lightRagPosition,c.chunkNr,0) AS position,
          coalesce(c.text,'') AS text,
          coalesce(c.embedding,[]) AS embedding,
          coalesce(c.lightRagIndexVersion,$version) AS index_version
   ORDER BY id SKIP $skip LIMIT $limit"""

# Zweistufiges WITH wie in `_ENTITY_RETURN_QUERY`: Neo4j 5 lehnt ein CASE ab,
# das collect(...) und eine implizit gruppierte Referenz auf e mischt.
_ENTITY_QUERY = """MATCH (e:Entity)
   OPTIONAL MATCH (e)-[:referenced_in]->(chunk:Chunk)
   WITH e, collect(DISTINCT coalesce(chunk.lightRagId,
                                     elementId(chunk))) AS linked_chunk_ids
   WITH e,
        CASE WHEN size(coalesce(e[$all_source_chunk_ids_property],[])) > 0
             THEN e[$all_source_chunk_ids_property]
             ELSE linked_chunk_ids END AS source_chunk_ids
   RETURN coalesce(e.lightRagId,elementId(e)) AS id,
          coalesce(e.name,'') AS name,
          coalesce(e[$typed_primary_type_property],
                   e[$ontology_primary_type_property],
                   e[$entity_type_property]) AS entity_type,
          coalesce(e[$description_property],
                   reduce(text='', value IN coalesce(e.descriptions,[]) |
                     text + CASE WHEN text='' THEN '' ELSE '\\n' END + value),
                   e.description,'') AS description,
          coalesce(e[$description_fragments_property],[]) AS description_fragments,
          source_chunk_ids,
          coalesce(e.embedding,[]) AS embedding,
          coalesce(e[$index_version_property],$version) AS index_version
   ORDER BY id SKIP $skip LIMIT $limit"""

# `tripleEmbedding` fehlt in `_RELATION_RETURN_QUERY` - es wird ausschliesslich
# ueber den Relationship-Vektorindex gelesen. Fuer den Snapshot muss es
# explizit mit heraus, sonst ist die Tripelsuche von HippoRAG 2 tot.
_RELATION_QUERY = """MATCH (source:Entity)-[r:RELATED]->(target:Entity)
   OPTIONAL MATCH (source)-[:referenced_in]->(source_chunk:Chunk)
   OPTIONAL MATCH (target)-[:referenced_in]->(target_chunk:Chunk)
   WITH source,target,r,
        collect(DISTINCT coalesce(source_chunk.lightRagId,
                                  elementId(source_chunk))) AS source_chunks,
        collect(DISTINCT coalesce(target_chunk.lightRagId,
                                  elementId(target_chunk))) AS target_chunks
   WITH source,target,r,
        CASE WHEN size(coalesce(r[$all_source_chunk_ids_property],[])) > 0
             THEN r[$all_source_chunk_ids_property]
             WHEN size(coalesce(r[$source_chunk_ids_property],[])) > 0
             THEN r[$source_chunk_ids_property]
             ELSE [chunk IN source_chunks
                   WHERE chunk IN target_chunks] END AS chunk_ids
   RETURN coalesce(r.lightRagId,elementId(r)) AS id,
          coalesce(source.lightRagId,elementId(source)) AS source_entity_id,
          coalesce(target.lightRagId,elementId(target)) AS target_entity_id,
          coalesce(source.name,'') AS source_name,
          coalesce(target.name,'') AS target_name,
          coalesce(r.description,type(r)) AS description,
          coalesce(r[$description_fragments_property],[]) AS description_fragments,
          coalesce(r[$keywords_property],[]) AS keywords,
          type(r) AS native_type,
          toFloat(coalesce(r.weight,1.0)) AS weight,
          CASE WHEN toInteger(coalesce(r[$mention_count_property],
                                       size(chunk_ids),1)) < 1
               THEN 1
               ELSE toInteger(coalesce(r[$mention_count_property],
                                       size(chunk_ids),1)) END AS mention_count,
          chunk_ids AS source_chunk_ids,
          coalesce(r.embedding,[]) AS embedding,
          coalesce(r.tripleEmbedding,[]) AS triple_embedding,
          coalesce(r[$index_version_property],$version) AS index_version
   ORDER BY id SKIP $skip LIMIT $limit"""


def export_snapshot(
    connection,
    directory: str | Path,
    *,
    embedding_dimensions: int,
    page_size: int = DEFAULT_PAGE_SIZE,
    vector_dtype: str = "float32",
    score_convention: str = DEFAULT_SCORE_CONVENTION,
    max_source_ids_per_entity: int = 300,
    max_source_ids_per_relation: int = 300,
    notes: str = "",
    progress: Callable[[str], None] = print,
) -> Path:
    """Liest den bestehenden LightRAG-Graphen aus Neo4j in einen Snapshot.

    Kein LLM-Aufruf und keine Neuindexierung: die teure Arbeit steckt bereits
    in der Datenbank, hier wird sie nur herausgeschrieben.

    Der Speicherbedarf ist beschraenkt, weil Datensaetze seitenweise gelesen
    und direkt in eine memmap-Datei geschrieben werden - ein Vollexport
    materialisiert nie alle Vektoren im RAM.

    **Nicht ausgefuehrt.** Beim Bau des Prüfstands war die Datenbank dieses
    Projekts nicht erreichbar; die Queries sind gegen
    `lightRag/storage.py` und `hippoRagRetrieval/storage.py` abgeglichen, aber
    nicht gegen eine laufende Instanz. Erster Lauf deshalb mit kleinem
    `--limit` und anschliessendem Konformitaetstest.
    """
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    validate_score_convention(score_convention)
    if embedding_dimensions < 1:
        raise ValueError("embedding_dimensions must be positive")
    if page_size < 1:
        raise ValueError("page_size must be positive")

    counts = {
        name: int(connection.execute_query(query)[0]["total"])
        for name, query in _COUNT_QUERIES.items()
    }
    progress(f"Neo4j meldet: {counts}")

    dtype = np.dtype(vector_dtype)
    matrices = {
        kind: _open_memmap(
            target / f"vectors_{kind}.npy",
            rows=counts["chunks"] if kind == "chunk"
            else counts["entities"] if kind == "entity"
            else counts["relations"],
            dimensions=embedding_dimensions,
            dtype=dtype,
        )
        for kind in VECTOR_KINDS
    }
    usable = {
        kind: np.zeros(matrices[kind].shape[0], dtype=bool) for kind in VECTOR_KINDS
    }

    written = {
        "documents": _write_documents(connection, target, counts, page_size, progress),
        "chunks": _write_chunks(
            connection, target, counts, page_size,
            matrices["chunk"], usable["chunk"], embedding_dimensions, progress,
        ),
        "entities": _write_entities(
            connection, target, counts, page_size,
            matrices["entity"], usable["entity"], embedding_dimensions, progress,
        ),
        "relations": _write_relations(
            connection, target, counts, page_size,
            matrices["relation"], usable["relation"],
            matrices["relation_triple"], usable["relation_triple"],
            embedding_dimensions, progress,
        ),
    }

    for kind in VECTOR_KINDS:
        matrices[kind].flush()
        np.save(target / f"usable_{kind}.npy", usable[kind], allow_pickle=False)

    manifest = SnapshotManifest(
        format_version=SNAPSHOT_FORMAT_VERSION,
        index_version=LIGHTRAG_INDEX_VERSION,
        embedding_dimensions=embedding_dimensions,
        vector_dtype=str(dtype),
        score_convention=score_convention,
        max_source_ids_per_entity=max_source_ids_per_entity,
        max_source_ids_per_relation=max_source_ids_per_relation,
        counts=written,
        source="neo4j-export",
        notes=notes,
    )
    payload = manifest.to_json()
    payload["counts"] = {
        **written,
        "entity_vectors": int(usable["entity"].sum()),
        "relation_vectors": int(usable["relation"].sum()),
        "relation_triple_vectors": int(usable["relation_triple"].sum()),
        "chunk_vectors": int(usable["chunk"].sum()),
    }
    (target / "manifest.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    progress(f"Snapshot geschrieben: {target}")
    return target


def _open_memmap(path: Path, rows: int, dimensions: int, dtype) -> np.ndarray:
    return np.lib.format.open_memmap(
        path, mode="w+", dtype=dtype, shape=(max(rows, 0), dimensions)
    )


def _paged(
    connection, query: str, total: int, page_size: int, extra: dict[str, Any]
) -> Iterator[dict]:
    """Blaettert per SKIP/LIMIT bei stabiler Sortierung auf der ID."""
    skip = 0
    while skip < total:
        rows = connection.execute_query(
            query,
            {
                **extra,
                **_PROPERTIES,
                "version": LIGHTRAG_INDEX_VERSION,
                "skip": skip,
                "limit": page_size,
            },
        )
        if not rows:
            return
        for row in rows:
            yield row
        skip += len(rows)


def _write_documents(connection, target, counts, page_size, progress) -> int:
    written = 0
    with (target / "documents.jsonl").open("w", encoding="utf-8") as handle:
        for row in _paged(
            connection, _DOCUMENT_QUERY, counts["documents"], page_size, {}
        ):
            handle.write(LightRagDocument.model_validate(row).model_dump_json() + "\n")
            written += 1
    progress(f"documents: {written}")
    return written


def _write_chunks(
    connection, target, counts, page_size, matrix, usable, dimensions, progress
) -> int:
    written = 0
    with (target / "chunks.jsonl").open("w", encoding="utf-8") as handle:
        for row in _paged(
            connection, _CHUNK_QUERY, counts["chunks"], page_size, {}
        ):
            embedding = row.pop("embedding", []) or []
            chunk = LightRagChunk.model_validate({**row, "embedding": []})
            handle.write(chunk.model_dump_json() + "\n")
            _store_vector(matrix, usable, written, embedding, dimensions)
            written += 1
    progress(f"chunks: {written}")
    return written


def _write_entities(
    connection, target, counts, page_size, matrix, usable, dimensions, progress
) -> int:
    written = 0
    with (target / "entities.jsonl").open("w", encoding="utf-8") as handle:
        for row in _paged(
            connection, _ENTITY_QUERY, counts["entities"], page_size, {}
        ):
            embedding = row.pop("embedding", []) or []
            entity = LightRagEntity.model_validate({**row, "embedding": []})
            handle.write(entity.model_dump_json() + "\n")
            _store_vector(matrix, usable, written, embedding, dimensions)
            written += 1
    progress(f"entities: {written}")
    return written


def _write_relations(
    connection, target, counts, page_size,
    matrix, usable, triple_matrix, triple_usable, dimensions, progress,
) -> int:
    written = 0
    with (target / "relations.jsonl").open("w", encoding="utf-8") as handle:
        for row in _paged(
            connection, _RELATION_QUERY, counts["relations"], page_size, {}
        ):
            embedding = row.pop("embedding", []) or []
            triple_embedding = row.pop("triple_embedding", []) or []
            row["source_chunk_ids"] = [
                item for item in row.get("source_chunk_ids", []) if item is not None
            ]
            relation = LightRagRelation.model_validate(
                {**row, "embedding": [], "triple_embedding": []}
            )
            handle.write(relation.model_dump_json() + "\n")
            _store_vector(matrix, usable, written, embedding, dimensions)
            _store_vector(
                triple_matrix, triple_usable, written, triple_embedding, dimensions
            )
            written += 1
    progress(f"relations: {written}")
    return written


def _store_vector(matrix, usable, index: int, vector, dimensions: int) -> None:
    """Ein Vektor falscher Laenge wird verworfen, nicht stillschweigend gekuerzt.

    Ein Index, der mit einer anderen `EMBEDDING_DIMENSIONS`-Einstellung
    geschrieben wurde, faellt so beim Export auf und nicht erst als
    unerklaerliche Rangfolge im Benchmark.
    """
    if index >= matrix.shape[0]:
        raise IndexError(
            "more rows than the count query reported - the graph changed during "
            "the export; re-run it against a quiescent database"
        )
    if not vector or len(vector) != dimensions:
        return
    matrix[index] = np.asarray(vector, dtype=matrix.dtype)
    usable[index] = True
