from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from hippoRag2Ogr2Retrieval.models import OntologyQueryPlan
from ontologyRetrieval.models import RetrievalAssertion
from pathRagRetrieval.models import PathRagPath, PathRagRankedChunk, PathRagRetrieval


class PathOntologySettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal["off", "rerank", "guided", "permuted"] = "guided"
    strength: float = Field(default=0.5, ge=0.0, lt=1.0)
    expand_targets: bool = False
    evidence_selection: bool = False
    render_ontology: bool = False
    permutation_seed: int = Field(default=42, ge=0, le=2**32 - 1)


class OntologyHop(BaseModel):
    source_entity_id: str
    target_entity_id: str
    assertion: RetrievalAssertion | None = None
    direction: Literal["outgoing", "incoming", "unknown"] = "unknown"
    multiplier: float = 1.0
    compatible: bool = False


class OntologyPath(PathRagPath):
    path_id: str = ""
    anchor_entity_id: str | None = None
    ontology_hops: list[OntologyHop] = Field(default_factory=list)
    flow_reliability: float = 0.0
    ontology_multiplier: float = 1.0
    expanded_target: bool = False


class OntologyChunk(PathRagRankedChunk):
    supporting_assertion_ids: list[str] = Field(default_factory=list)
    covered_hops: list[str] = Field(default_factory=list)


class PathOntologyDiagnostics(BaseModel):
    settings: PathOntologySettings
    ontology_version: str
    plan: OntologyQueryPlan | None = None
    fallback_reason: str | None = None
    effective_parameters: dict = Field(default_factory=dict)
    assertions_loaded: int = 0
    assertions_usable: int = 0
    rejected_unverified: int = 0
    rejected_validation: int = 0
    ignored_non_native_assertions: int = 0
    entities_with_types: int = 0
    neighbours_considered: int = 0
    neighbours_retained: int = 0
    neighbour_selections_changed: int = 0
    boosted_transitions: int = 0
    penalized_transitions: int = 0
    neutral_transitions: int = 0
    path_limit_drops: int = 0
    candidate_paths: int = 0
    expanded_paths: int = 0
    selected_paths: int = 0
    comparison_anchors: list[str] = Field(default_factory=list)
    selected_anchors: list[str] = Field(default_factory=list)
    evidence_hops: int = 0
    covered_evidence_hops: int = 0
    fully_supported_paths: int = 0
    context_chunk_ids: list[str] = Field(default_factory=list)
    context_truncated: bool = False


class PathRagOntologyRetrieval(PathRagRetrieval):
    paths: list[OntologyPath] = Field(default_factory=list)
    chunks: list[OntologyChunk] = Field(default_factory=list)
    ontology: PathOntologyDiagnostics
