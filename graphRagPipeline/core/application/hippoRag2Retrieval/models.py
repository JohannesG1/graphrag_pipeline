from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from lightRag.models import LightRagChunk


# Welche Relationen der gerenderte Kontext traegt.
#  none     - wie bisher: nur Chunks und Entitaetsnamen, kein Faktenblock.
#  matched  - die gematchten Tripel, die den Walk geseedet haben. Liegen
#             ohnehin vor, kosten keine zusaetzliche Abfrage.
#  expanded - zusaetzlich die Relationen der hoechstgerankten PPR-Entitaeten
#             (`get_relations_for_entities`), wie LightRAG sie liefert.
CONTEXT_RELATION_MODES = ("none", "matched", "expanded")


class HippoRag2Overrides(BaseModel):
    linking_top_k: int | None = Field(default=None, ge=1, le=500)
    top_k_seed_passages: int | None = Field(default=None, ge=1, le=50_000)
    passage_node_weight: float | None = Field(default=None, ge=0.0, le=1_000.0)
    passage_score_normalization: Literal["min_max", "max"] | None = None
    relation_edge_weight_mode: Literal["mention_count", "constant"] | None = None
    specificity_exponent: float | None = Field(default=None, ge=0.0, le=2.0)
    passage_instruction: Literal["default", "baseline"] | None = None
    context_relations: Literal["none", "matched", "expanded"] | None = None
    context_relation_limit: int | None = Field(default=None, ge=0, le=500)


class HippoRag2Triple(BaseModel):
    relation_id: str
    source_entity_id: str
    target_entity_id: str
    source_name: str
    target_name: str
    description: str
    similarity: float
    kept: bool = True


class HippoRag2SeedNode(BaseModel):
    node_id: str
    node_type: Literal["phrase", "passage"]
    name: str
    similarity: float
    reset_probability: float


class HippoRag2RankedEntity(BaseModel):
    entity_id: str
    name: str
    ppr_score: float
    # `_rank_entities` laedt die Entitaeten ohnehin vollstaendig; die
    # Beschreibung wurde bisher nur weggeworfen. Default leer, damit aeltere
    # Antworten weiterhin validieren.
    description: str = ""


class HippoRag2ContextRelation(BaseModel):
    """Eine Relation, wie sie im gerenderten Kontext steht.

    `origin` trennt die beiden Quellen: `matched` sind die Tripel aus dem
    Query-zu-Tripel-Abgleich, `expanded` die ueber die Top-PPR-Entitaeten
    nachgeladenen. Ohne die Unterscheidung laesst sich hinterher nicht sagen,
    welcher der beiden Kanaele eine Antwort getragen hat."""

    relation_id: str
    source_name: str
    target_name: str
    description: str
    keywords: list[str] = Field(default_factory=list)
    score: float = 0.0
    origin: Literal["matched", "expanded"] = "matched"


class HippoRag2RankedChunk(BaseModel):
    chunk: LightRagChunk
    score: float


class HippoRag2Retrieval(BaseModel):
    question: str
    triples: list[HippoRag2Triple] = Field(default_factory=list)
    seed_nodes: list[HippoRag2SeedNode] = Field(default_factory=list)
    entities: list[HippoRag2RankedEntity] = Field(default_factory=list)
    # Die Relationen, die tatsaechlich im Kontext gelandet sind - nicht zu
    # verwechseln mit `triples`, das den Abgleich vor dem Filter abbildet.
    relations: list[HippoRag2ContextRelation] = Field(default_factory=list)
    chunks: list[HippoRag2RankedChunk] = Field(default_factory=list)
    context: str = ""
    message: str | None = None
