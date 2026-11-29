from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Literal

import numpy as np

from lightRag.models import (
    LIGHTRAG_INDEX_VERSION,
    LightRagChunk,
    LightRagDocument,
    LightRagEntity,
    LightRagRelation,
)

from .similarity import DEFAULT_SCORE_CONVENTION, validate_score_convention


SNAPSHOT_FORMAT_VERSION = 1

VectorKind = Literal["chunk", "entity", "relation", "relation_triple"]
VECTOR_KINDS: tuple[VectorKind, ...] = (
    "chunk",
    "entity",
    "relation",
    "relation_triple",
)

_RECORD_FILES = {
    "documents": "documents.jsonl",
    "chunks": "chunks.jsonl",
    "entities": "entities.jsonl",
    "relations": "relations.jsonl",
}

# Beide Modelle tragen ihre Vektoren als Felder; im Snapshot liegen sie in
# eigenen Matrizen, damit die JSONL-Dateien lesbar und klein bleiben.
_STRIPPED_FIELDS = {
    "chunks": ("embedding",),
    "entities": ("embedding",),
    "relations": ("embedding", "triple_embedding"),
}


@dataclass(frozen=True)
class VectorBlock:
    """Eine Vektormatrix samt vorberechneter Zeilennormen und Gueltigkeitsmaske.

    `usable` trennt "Vektor fehlt" von "Vektor ist der Nullvektor". Das
    Produktionsverhalten unterscheidet beides: ein Eintrag ohne Embedding
    nimmt an keiner Suche teil, waehrend ein Nullvektor rechnerisch Score 0
    ergaebe und damit bei `min_score=0.0` faelschlich auftauchte.
    """

    matrix: np.ndarray
    norms: np.ndarray
    usable: np.ndarray

    @property
    def dimensions(self) -> int:
        return int(self.matrix.shape[1]) if self.matrix.ndim == 2 else 0

    @classmethod
    def from_rows(
        cls, rows: list[list[float]], dimensions: int, dtype: str
    ) -> "VectorBlock":
        matrix = np.zeros((len(rows), dimensions), dtype=np.dtype(dtype))
        usable = np.zeros(len(rows), dtype=bool)
        for index, vector in enumerate(rows):
            if not vector:
                continue
            if len(vector) != dimensions:
                raise ValueError(
                    f"vector at row {index} has {len(vector)} dimensions, "
                    f"expected {dimensions}"
                )
            matrix[index] = np.asarray(vector, dtype=np.dtype(dtype))
            usable[index] = True
        return cls._with_norms(matrix, usable)

    @classmethod
    def _with_norms(cls, matrix: np.ndarray, usable: np.ndarray) -> "VectorBlock":
        as_float32 = matrix.astype(np.float32, copy=False)
        norms = np.linalg.norm(as_float32, axis=1).astype(np.float32)
        # Eine Nullzeile ist rechnerisch nicht nutzbar, egal was die Maske sagt.
        usable = usable & (norms > 0.0)
        return cls(matrix=as_float32, norms=norms, usable=usable)


@dataclass
class SnapshotManifest:
    format_version: int = SNAPSHOT_FORMAT_VERSION
    index_version: int = LIGHTRAG_INDEX_VERSION
    embedding_dimensions: int = 0
    vector_dtype: str = "float32"
    score_convention: str = DEFAULT_SCORE_CONVENTION
    max_source_ids_per_entity: int = 300
    max_source_ids_per_relation: int = 300
    counts: dict[str, int] = field(default_factory=dict)
    source: str = "unknown"
    notes: str = ""

    def to_json(self) -> dict:
        return {
            "format_version": self.format_version,
            "index_version": self.index_version,
            "embedding_dimensions": self.embedding_dimensions,
            "vector_dtype": self.vector_dtype,
            "score_convention": self.score_convention,
            "max_source_ids_per_entity": self.max_source_ids_per_entity,
            "max_source_ids_per_relation": self.max_source_ids_per_relation,
            "counts": dict(self.counts),
            "source": self.source,
            "notes": self.notes,
        }

    @classmethod
    def from_json(cls, payload: dict) -> "SnapshotManifest":
        if payload.get("format_version") != SNAPSHOT_FORMAT_VERSION:
            raise ValueError(
                f"snapshot format version {payload.get('format_version')} is not "
                f"supported, expected {SNAPSHOT_FORMAT_VERSION}"
            )
        return cls(
            format_version=payload["format_version"],
            index_version=payload.get("index_version", LIGHTRAG_INDEX_VERSION),
            embedding_dimensions=payload.get("embedding_dimensions", 0),
            vector_dtype=payload.get("vector_dtype", "float32"),
            score_convention=validate_score_convention(
                payload.get("score_convention", DEFAULT_SCORE_CONVENTION)
            ),
            max_source_ids_per_entity=payload.get("max_source_ids_per_entity", 300),
            max_source_ids_per_relation=payload.get(
                "max_source_ids_per_relation", 300
            ),
            counts=dict(payload.get("counts", {})),
            source=payload.get("source", "unknown"),
            notes=payload.get("notes", ""),
        )


@dataclass
class GraphSnapshot:
    """Ein eingefrorener LightRAG-Index: alles, was Retrieval braucht, ohne DB.

    Die Reihenfolge der Records entspricht der Zeilenreihenfolge der
    zugehoerigen Vektormatrix - das ist die einzige Invariante, auf der die
    gesamte Vektorsuche aufsetzt.
    """

    manifest: SnapshotManifest
    documents: list[LightRagDocument]
    chunks: list[LightRagChunk]
    entities: list[LightRagEntity]
    relations: list[LightRagRelation]
    vectors: dict[str, VectorBlock]

    def __post_init__(self) -> None:
        self._validate_alignment()

    def _validate_alignment(self) -> None:
        expected = {
            "chunk": len(self.chunks),
            "entity": len(self.entities),
            "relation": len(self.relations),
            "relation_triple": len(self.relations),
        }
        for kind, rows in expected.items():
            block = self.vectors.get(kind)
            if block is None:
                raise ValueError(f"snapshot is missing the '{kind}' vector block")
            if block.matrix.shape[0] != rows:
                raise ValueError(
                    f"vector block '{kind}' has {block.matrix.shape[0]} rows but "
                    f"the snapshot holds {rows} records"
                )

    @property
    def embedding_dimensions(self) -> int:
        return self.manifest.embedding_dimensions

    def describe(self) -> dict:
        return {
            **self.manifest.to_json(),
            "counts": {
                "documents": len(self.documents),
                "chunks": len(self.chunks),
                "entities": len(self.entities),
                "relations": len(self.relations),
                "entity_vectors": int(self.vectors["entity"].usable.sum()),
                "relation_vectors": int(self.vectors["relation"].usable.sum()),
                "relation_triple_vectors": int(
                    self.vectors["relation_triple"].usable.sum()
                ),
                "chunk_vectors": int(self.vectors["chunk"].usable.sum()),
            },
        }


def build_snapshot(
    documents: Iterable[LightRagDocument],
    chunks: Iterable[LightRagChunk],
    entities: Iterable[LightRagEntity],
    relations: Iterable[LightRagRelation],
    *,
    embedding_dimensions: int | None = None,
    vector_dtype: str = "float32",
    score_convention: str = DEFAULT_SCORE_CONVENTION,
    max_source_ids_per_entity: int = 300,
    max_source_ids_per_relation: int = 300,
    source: str = "unknown",
    notes: str = "",
) -> GraphSnapshot:
    """Baut einen Snapshot aus Modellobjekten und zieht die Vektoren heraus."""
    document_list = list(documents)
    chunk_list = list(chunks)
    entity_list = list(entities)
    relation_list = list(relations)

    dimensions = embedding_dimensions or _infer_dimensions(
        chunk_list, entity_list, relation_list
    )
    vectors = {
        "chunk": VectorBlock.from_rows(
            [item.embedding for item in chunk_list], dimensions, vector_dtype
        ),
        "entity": VectorBlock.from_rows(
            [item.embedding for item in entity_list], dimensions, vector_dtype
        ),
        "relation": VectorBlock.from_rows(
            [item.embedding for item in relation_list], dimensions, vector_dtype
        ),
        "relation_triple": VectorBlock.from_rows(
            [item.triple_embedding for item in relation_list],
            dimensions,
            vector_dtype,
        ),
    }
    manifest = SnapshotManifest(
        embedding_dimensions=dimensions,
        vector_dtype=vector_dtype,
        score_convention=validate_score_convention(score_convention),
        max_source_ids_per_entity=max_source_ids_per_entity,
        max_source_ids_per_relation=max_source_ids_per_relation,
        counts={
            "documents": len(document_list),
            "chunks": len(chunk_list),
            "entities": len(entity_list),
            "relations": len(relation_list),
        },
        source=source,
        notes=notes,
    )
    return GraphSnapshot(
        manifest=manifest,
        documents=document_list,
        chunks=_stripped(chunk_list, _STRIPPED_FIELDS["chunks"]),
        entities=_stripped(entity_list, _STRIPPED_FIELDS["entities"]),
        relations=_stripped(relation_list, _STRIPPED_FIELDS["relations"]),
        vectors=vectors,
    )


def save_snapshot(snapshot: GraphSnapshot, directory: str | Path) -> Path:
    """Schreibt den Snapshot als JSONL plus .npy-Matrizen."""
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)

    _write_jsonl(target / _RECORD_FILES["documents"], snapshot.documents)
    _write_jsonl(target / _RECORD_FILES["chunks"], snapshot.chunks)
    _write_jsonl(target / _RECORD_FILES["entities"], snapshot.entities)
    _write_jsonl(target / _RECORD_FILES["relations"], snapshot.relations)

    dtype = np.dtype(snapshot.manifest.vector_dtype)
    for kind in VECTOR_KINDS:
        block = snapshot.vectors[kind]
        np.save(
            target / f"vectors_{kind}.npy",
            block.matrix.astype(dtype, copy=False),
            allow_pickle=False,
        )
        np.save(target / f"usable_{kind}.npy", block.usable, allow_pickle=False)

    (target / "manifest.json").write_text(
        json.dumps(snapshot.describe(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return target


def load_snapshot(directory: str | Path, *, mmap: bool = True) -> GraphSnapshot:
    """Laedt einen Snapshot; die Vektormatrizen per mmap, wenn moeglich.

    `mmap` haelt den Speicherbedarf beim Start klein - bei einem
    HotpotQA-grossen Index sind die Matrizen zusammen mehrere hundert Megabyte
    und werden ohnehin nur zeilenweise gelesen.
    """
    source = Path(directory)
    manifest = SnapshotManifest.from_json(
        json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    )

    documents = _read_jsonl(source / _RECORD_FILES["documents"], LightRagDocument)
    chunks = _read_jsonl(source / _RECORD_FILES["chunks"], LightRagChunk)
    entities = _read_jsonl(source / _RECORD_FILES["entities"], LightRagEntity)
    relations = _read_jsonl(source / _RECORD_FILES["relations"], LightRagRelation)

    mmap_mode = "r" if mmap else None
    vectors: dict[str, VectorBlock] = {}
    for kind in VECTOR_KINDS:
        matrix = np.load(source / f"vectors_{kind}.npy", mmap_mode=mmap_mode)
        usable = np.load(source / f"usable_{kind}.npy")
        # Das Matmul laeuft in float32; float16-Snapshots werden dafuer
        # hochgezogen, was den Speicher der mmap-Variante wieder aufhebt -
        # deshalb bleibt float32 der Standard beim Export.
        as_float32 = (
            matrix if matrix.dtype == np.float32
            else np.asarray(matrix, dtype=np.float32)
        )
        norms = np.linalg.norm(as_float32, axis=1).astype(np.float32)
        vectors[kind] = VectorBlock(
            matrix=as_float32, norms=norms, usable=usable & (norms > 0.0)
        )

    return GraphSnapshot(
        manifest=manifest,
        documents=documents,
        chunks=chunks,
        entities=entities,
        relations=relations,
        vectors=vectors,
    )


def _stripped(records: list, fields: tuple[str, ...]) -> list:
    return [item.model_copy(update={name: [] for name in fields}) for item in records]


def _infer_dimensions(chunks, entities, relations) -> int:
    for collection, attribute in (
        (chunks, "embedding"),
        (entities, "embedding"),
        (relations, "embedding"),
        (relations, "triple_embedding"),
    ):
        for item in collection:
            vector = getattr(item, attribute, None)
            if vector:
                return len(vector)
    return 0


def _write_jsonl(path: Path, records: list) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(record.model_dump_json() + "\n")


def _read_jsonl(path: Path, model) -> list:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(model.model_validate_json(line))
    return records
