from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


LIGHTRAG_INDEX_VERSION = 6

LightRagMode = Literal["local", "global", "hybrid", "mix"]
LightRagDocumentState = Literal["pending", "processing", "processed", "failed"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class LightRagDocument(BaseModel):
    id: str
    name: str
    content_hash: str
    content_summary: str = ""
    content_length: int = Field(default=0, ge=0)
    created_at: str = Field(default_factory=utc_now_iso)
    index_version: int = LIGHTRAG_INDEX_VERSION
    url: str | None = None


class BhBPage (LightRagDocument):
    url: str

class LightRagDeletionMetadata(BaseModel):
    requested_at: str | None = None
    last_attempt_at: str | None = None
    completed_at: str | None = None
    attempts: int = Field(default=0, ge=0)
    failed: bool = False
    failure_stage: str | None = None
    error_message: str | None = None


class LightRagDocumentStatus(BaseModel):
    document_id: str
    name: str
    content_hash: str
    content_summary: str = ""
    content_length: int = Field(default=0, ge=0)
    status: LightRagDocumentState
    created_at: str
    updated_at: str
    chunks_count: int = Field(default=0, ge=0)
    chunk_ids: list[str] = Field(default_factory=list)
    error_message: str | None = None
    deletion: LightRagDeletionMetadata = Field(
        default_factory=LightRagDeletionMetadata
    )


class LightRagChunk(BaseModel):
    id: str
    document_id: str
    document_name: str
    position: int = Field(ge=0)
    text: str
    embedding: list[float] = Field(default_factory=list)
    index_version: int = LIGHTRAG_INDEX_VERSION
    url: str | None = None

class LightRagEntity(BaseModel):
    id: str
    name: str
    description: str
    entity_type: str | None = None
    description_fragments: list[str] = Field(default_factory=list)
    source_chunk_ids: list[str] = Field(default_factory=list)
    embedding: list[float] = Field(default_factory=list)
    index_version: int = LIGHTRAG_INDEX_VERSION


class LightRagRelation(BaseModel):
    id: str
    source_entity_id: str
    target_entity_id: str
    source_name: str
    target_name: str
    description: str
    description_fragments: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    native_type: str = "RELATED"
    weight: float = Field(default=1.0, ge=0.0)
    mention_count: int = Field(default=1, ge=1)
    source_chunk_ids: list[str] = Field(default_factory=list)
    embedding: list[float] = Field(default_factory=list)
    # Knappes (subject, predicate, object) statt der langen Beschreibung -
    # HippoRAG 2 seedet ausschliesslich ueber Query-zu-Tripel-Aehnlichkeit.
    triple_embedding: list[float] = Field(default_factory=list)
    index_version: int = LIGHTRAG_INDEX_VERSION


class QueryKeywords(BaseModel):
    high_level_keywords: list[str] = Field(default_factory=list)
    low_level_keywords: list[str] = Field(default_factory=list)


class VectorHit(BaseModel):
    id: str
    score: float


class RankedEntity(BaseModel):
    entity: LightRagEntity
    score: float
    matched_by: list[str] = Field(default_factory=list)


class RankedRelation(BaseModel):
    relation: LightRagRelation
    score: float
    matched_by: list[str] = Field(default_factory=list)


class RankedChunk(BaseModel):
    chunk: LightRagChunk
    score: float
    supporting_item_ids: list[str] = Field(default_factory=list)
    # "vector" marks chunks surfaced by mix mode's independent vector search
    # (official LightRAG's chunk_tracking source "C") rather than through an
    # entity or relation. Purely diagnostic, does not affect ranking/selection.
    source: Literal["graph", "vector"] = "graph"


class GraphChunkCandidate(BaseModel):
    chunk_id: str
    supporting_item_ids: list[str] = Field(default_factory=list)
    vector_score: float | None = None


class LightRagPriorAnchor(BaseModel):
    requested_name: str
    requested_type: str
    entity_id: str
    entity_name: str
    entity_type: str | None = None


class LightRagPriorStep(BaseModel):
    predicate: str
    direction: Literal["outgoing", "incoming"]
    target_type: str


class LightRagPriorPath(BaseModel):
    """Ein vollstaendig gelaufener Pfad, mit Namen statt nur einer Zahl.

    `completed_path_count` allein sagt nicht, welche Entitaeten der Prior
    erreicht hat - und genau das braucht die Kopfraumanalyse: liegt ein
    verfehlter Gold-Chunk an einer Entitaet, die der Pfad getroffen hat?
    Die Listen sind parallel: `entity_ids[i]`/`entity_names[i]` ist der
    Knoten vor `relation_ids[i]`/`predicates[i]`, Index 0 ist der Anker.
    """

    entity_ids: list[str] = Field(default_factory=list)
    entity_names: list[str] = Field(default_factory=list)
    relation_ids: list[str] = Field(default_factory=list)
    predicates: list[str] = Field(default_factory=list)
    validation_statuses: list[str] = Field(default_factory=list)
    confidence: float = 0.0


class LightRagPriorDiagnostics(BaseModel):
    question_type: str
    anchors: list[LightRagPriorAnchor] = Field(default_factory=list)
    steps: list[LightRagPriorStep] = Field(default_factory=list)
    completed_path_count: int = Field(default=0, ge=0)
    # Ohne die naechsten vier Felder heisst `anchors: []` gleichzeitig "das
    # Modell hat keinen Anker vorgeschlagen", "der Name stand nicht im Graphen",
    # "der Typ passte nicht" und "die Expansion ist geflogen". Ein Nullbefund
    # ist so nicht interpretierbar.
    proposed_anchor_count: int = Field(default=0, ge=0)
    anchors_dropped_unknown_name: int = Field(default=0, ge=0)
    anchors_dropped_type_mismatch: int = Field(default=0, ge=0)
    expansion_error: str | None = None
    # Gedeckelt: der Median liegt bei zwei Pfaden je Frage, der beobachtete
    # Ausreisser bei 19.
    paths: list[LightRagPriorPath] = Field(default_factory=list)
    # Zaehlt die ausgelieferten top_k-Eintraege, die der Typbonus angefasst
    # hat - der Kanal war bisher pro Entitaet unsichtbar.
    type_boosted_entity_count: int = Field(default=0, ge=0)
    type_boosted_relation_count: int = Field(default=0, ge=0)
    # Woran der Walk stirbt. `completed_path_count: 0` heisst sonst
    # gleichzeitig "Praedikat nirgends vorhanden", "Zielklasse passte nicht",
    # "Zyklus" und "vom Beam abgeschnitten" - vier Ursachen mit vier
    # verschiedenen Gegenmitteln. `deepest_step_reached` sagt zusaetzlich, ob
    # eine Kette am ersten oder erst am zweiten Hop scheitert: nur im zweiten
    # Fall gibt es ein Praefix, das ein Teilpfad ueberhaupt retten koennte.
    deepest_step_reached: int = Field(default=0, ge=0)
    rejected_predicate: int = Field(default=0, ge=0)
    rejected_target_type: int = Field(default=0, ge=0)
    rejected_cycle: int = Field(default=0, ge=0)
    dropped_by_beam: int = Field(default=0, ge=0)
    # Kanten, die Praedikat, Zielklasse und Zyklusfreiheit erfuellen und nur in
    # der Gegenrichtung liegen. Misst, was eine Richtungslockerung braechte,
    # ohne sie zu bauen.
    reachable_if_flipped: int = Field(default=0, ge=0)


class LightRagRetrieval(BaseModel):
    question: str
    mode: LightRagMode
    keywords: QueryKeywords
    entities: list[RankedEntity] = Field(default_factory=list)
    relations: list[RankedRelation] = Field(default_factory=list)
    chunks: list[RankedChunk] = Field(default_factory=list)
    context: str = ""
    prior: LightRagPriorDiagnostics | None = None


class IndexingResult(BaseModel):
    document_id: str
    chunks_indexed: int = 0
    entities_upserted: int = 0
    relations_upserted: int = 0
    skipped: bool = False
