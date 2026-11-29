from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from lightRag.models import LightRagChunk, LightRagEntity


# Welche Relationen der gerenderte Kontext als eigenen Block traegt.
#  none     - der Kontext vor 2026-09-03: Sources, aktivierte Pfade,
#             aktivierte Entitaeten. Relationen stehen dann nur innerhalb der
#             Pfade (`A <-[beschreibung]-> B`).
#  expanded - zusaetzlich eine flache Relationsliste aus dem aktivierten
#             Teilgraphen, wie LightRAG und HippoRAG sie liefern. Erreicht
#             auch Kanten, die es in keinen der top-k Pfade geschafft haben.
CONTEXT_RELATION_MODES = ("none", "expanded")


class QasaSeed(BaseModel):
    query_entity: str
    entity_id: str
    name: str
    match_source: Literal["name", "vector"]
    match_score: float
    initial_activation: float


class QasaRankedEntity(BaseModel):
    entity: LightRagEntity
    activation: float


class QasaPath(BaseModel):
    entity_ids: list[str]
    names: list[str]
    relation_ids: list[str] = Field(default_factory=list)
    edge_descriptions: list[str] = Field(default_factory=list)
    mean_activation: float

    @property
    def hops(self) -> int:
        return max(0, len(self.entity_ids) - 1)


class QasaContextRelation(BaseModel):
    """Eine Relation, wie sie im Relationsblock des Kontexts steht."""

    relation_id: str
    source_name: str
    target_name: str
    description: str
    score: float = 0.0


class QasaRankedChunk(BaseModel):
    chunk: LightRagChunk
    score: float
    vector_score: float | None = None
    supporting_entity_ids: list[str] = Field(default_factory=list)
    supporting_relation_ids: list[str] = Field(default_factory=list)


class QasaStepDiagnostics(BaseModel):
    step: int
    active_before: int
    candidate_edges: int
    gate_pruned_edges: int
    monotonic_pruned_edges: int
    updated_nodes: int
    active_after: int
    sources_loaded: int = 0
    sources_reused: int = 0
    frontier_dropped: int = 0
    expansion_seconds: float = 0.0


class QasaDiagnostics(BaseModel):
    extracted_entity_count: int = 0
    exact_seed_count: int = 0
    vector_seed_count: int = 0
    active_node_count: int = 0
    active_edge_count: int = 0
    active_nodes_truncated: bool = False
    active_edges_truncated: bool = False
    path_candidates_truncated: bool = False
    steps: list[QasaStepDiagnostics] = Field(default_factory=list)


class QasaRetrieval(BaseModel):
    question: str
    extracted_entities: list[str] = Field(default_factory=list)
    seeds: list[QasaSeed] = Field(default_factory=list)
    entities: list[QasaRankedEntity] = Field(default_factory=list)
    paths: list[QasaPath] = Field(default_factory=list)
    # Der flache Relationsblock; leer im Modus `none`. Nicht zu verwechseln
    # mit den Relationen *innerhalb* der Pfade, die es immer gibt.
    relations: list[QasaContextRelation] = Field(default_factory=list)
    chunks: list[QasaRankedChunk] = Field(default_factory=list)
    context: str = ""
    diagnostics: QasaDiagnostics = Field(default_factory=QasaDiagnostics)
    execution: dict = Field(default_factory=dict)
    message: str | None = None
