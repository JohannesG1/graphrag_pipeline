from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from hippoRag2Retrieval.models import HippoRag2RankedChunk, HippoRag2Retrieval
from ontologyRetrieval.models import OntologyChannelDiagnostics


OntologyDirection = Literal["outgoing", "incoming", "either"]
OntologyQuestionType = Literal["bridge", "comparison", "other"]


class OntologyPlanStep(BaseModel):
    predicate: str
    direction: OntologyDirection = "either"
    expected_target_types: list[str] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class OntologyPathPlan(BaseModel):
    anchor_entity_ids: list[str] = Field(default_factory=list)
    steps: list[OntologyPlanStep] = Field(default_factory=list, max_length=2)


class OntologyQueryPlan(BaseModel):
    question_type: OntologyQuestionType = "other"
    paths: list[OntologyPathPlan] = Field(default_factory=list, max_length=4)
    reasoning: str = ""


class HippoRag2Ogr2RankedChunk(HippoRag2RankedChunk):
    channels: list[Literal["ppr", "dense", "ontology"]] = Field(
        default_factory=list
    )
    assertion_ids: list[str] = Field(default_factory=list)
    path_ids: list[str] = Field(default_factory=list)
    coverage_keys: list[str] = Field(default_factory=list)
    ontology_score: float | None = None
    hop_count: int | None = None


class HippoRag2Ogr2Diagnostics(OntologyChannelDiagnostics):
    strategy: Literal["directed_evidence_expansion"] = (
        "directed_evidence_expansion"
    )
    plan: OntologyQueryPlan | None = None
    anchor_entity_ids: list[str] = Field(default_factory=list)
    native_candidates: int = 0
    paths_evaluated: int = 0
    hops_evaluated: int = 0
    rejected_direction: int = 0
    rejected_type: int = 0
    ontology_overlap_candidates: int = 0
    ontology_novel_candidates: int = 0
    ontology_candidates_appended: int = 0
    combined_candidates: int = 0
    reranker_candidate_limit: int = 0
    final_ontology_quota: int = 0
    final_ontology_selected: int = 0
    blocked_by_quota: int = 0
    blocked_by_diversity: int = 0


class HippoRag2Ogr2Retrieval(HippoRag2Retrieval):
    chunks: list[HippoRag2Ogr2RankedChunk] = Field(default_factory=list)
    ontology: HippoRag2Ogr2Diagnostics = Field(
        default_factory=HippoRag2Ogr2Diagnostics
    )
