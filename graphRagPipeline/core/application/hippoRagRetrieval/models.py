from __future__ import annotations

from pydantic import BaseModel, Field

from lightRag.models import LightRagChunk


class HippoRagSeedEntity(BaseModel):
    """A query-linked entity used to seed Personalized PageRank."""

    entity_id: str
    name: str
    similarity: float
    specificity: float
    seed_weight: float
    # How the entity was linked to the query: "vector" (embedding nearest
    # neighbour of an extracted keyword), "name" (a keyword canonically names
    # this node) or "vector+name". Diagnostic only - the weighting treats a
    # name match as similarity 1.0 regardless.
    link_source: str = "vector"


# Wie in hippoRag2Retrieval.models - HippoRAG 1 kennt keinen
# Query-zu-Tripel-Abgleich, also gibt es hier nur "aus" oder "ueber die
# Top-Entitaeten nachgeladen".
CONTEXT_RELATION_MODES = ("none", "expanded")


class HippoRagRankedEntity(BaseModel):
    entity_id: str
    name: str
    ppr_score: float
    # `_rank_entities` haelt die vollstaendige Entitaet ohnehin in der Hand.
    description: str = ""


class HippoRagContextRelation(BaseModel):
    """Eine Relation, wie sie im gerenderten Kontext steht."""

    relation_id: str
    source_name: str
    target_name: str
    description: str
    keywords: list[str] = Field(default_factory=list)
    score: float = 0.0


class HippoRagRankedChunk(BaseModel):
    chunk: LightRagChunk
    score: float
    supporting_entity_ids: list[str] = Field(default_factory=list)


class HippoRagRetrieval(BaseModel):
    question: str
    seed_entities: list[HippoRagSeedEntity] = Field(default_factory=list)
    entities: list[HippoRagRankedEntity] = Field(default_factory=list)
    # Die Relationen, die tatsaechlich im Kontext gelandet sind.
    relations: list[HippoRagContextRelation] = Field(default_factory=list)
    chunks: list[HippoRagRankedChunk] = Field(default_factory=list)
    context: str = ""
    # Set when retrieval stopped early (e.g. no seed entities linked) instead
    # of raising - callers get an empty-but-valid result plus the reason.
    message: str | None = None
