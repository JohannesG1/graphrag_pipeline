from __future__ import annotations

from typing import Literal

from pydantic import Field

from lightRag.models import LightRagRetrieval, RankedChunk
from ontologyRetrieval.models import OntologyChannelDiagnostics


class LightRagOgr2RankedChunk(RankedChunk):
    channels: list[Literal["graph", "vector", "ontology"]] = Field(
        default_factory=list
    )
    assertion_ids: list[str] = Field(default_factory=list)
    ontology_score: float | None = None


class LightRagOgr2Diagnostics(OntologyChannelDiagnostics):
    strategy: Literal["append_then_rerank"] = "append_then_rerank"
    native_candidates: int = 0
    ontology_overlap_candidates: int = 0
    ontology_novel_candidates: int = 0
    ontology_candidates_appended: int = 0
    combined_candidates: int = 0
    reranker_candidate_limit: int = 0


class LightRagOgr2Retrieval(LightRagRetrieval):
    chunks: list[LightRagOgr2RankedChunk] = Field(default_factory=list)
    ontology: LightRagOgr2Diagnostics = Field(
        default_factory=LightRagOgr2Diagnostics
    )

