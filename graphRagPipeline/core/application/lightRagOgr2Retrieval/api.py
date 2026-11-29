from __future__ import annotations

import dataclasses

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from lightRag.models import LightRagMode
from ontologyRetrieval.gate import AssertionGate

from .models import LightRagOgr2Retrieval
from .retrieval import (
    LightRagOgr2Retriever,
    get_light_rag_ogr_2_retriever,
)


lightRagOgr2Router = APIRouter(
    prefix="/lightRagOgr2",
    tags=["light-rag-ogr-2"],
)


class LightRagOgr2RetrieveRequest(BaseModel):
    question: str = Field(min_length=1)
    mode: LightRagMode = "mix"
    top_k: int = Field(default=40, ge=1, le=1000)
    top_k_chunks: int = Field(default=5, ge=1, le=100)
    max_context_characters: int = Field(default=30_000, ge=1, le=200_000)
    enable_rerank: bool = True
    use_specificity_weighting: bool | None = None
    enable_ontology_channel: bool | None = None
    require_grounded: bool | None = None
    allow_fallback_predicate: bool | None = None
    allow_domain_range_violation: bool | None = None
    allow_validation_fallback: bool | None = None
    max_ontology_candidates: int | None = Field(default=None, ge=0, le=100)
    min_ontology_score: float | None = Field(default=None, ge=0.0, le=1.0)


@lightRagOgr2Router.post("/retrieve", response_model=LightRagOgr2Retrieval)
def retrieve_light_rag_ogr_2_context(
    request: LightRagOgr2RetrieveRequest,
    retriever: LightRagOgr2Retriever = Depends(
        get_light_rag_ogr_2_retriever
    ),
) -> LightRagOgr2Retrieval:
    configured = dataclasses.replace(
        retriever,
        enable_ontology_channel=(
            retriever.enable_ontology_channel
            if request.enable_ontology_channel is None
            else request.enable_ontology_channel
        ),
        gate=_gate_with_overrides(retriever.gate, request),
        max_ontology_candidates=(
            retriever.max_ontology_candidates
            if request.max_ontology_candidates is None
            else request.max_ontology_candidates
        ),
        min_ontology_score=(
            retriever.min_ontology_score
            if request.min_ontology_score is None
            else request.min_ontology_score
        ),
    )
    return configured.retrieve(
        question=request.question,
        mode=request.mode,
        top_k=request.top_k,
        top_k_chunks=request.top_k_chunks,
        max_context_characters=request.max_context_characters,
        enable_rerank=request.enable_rerank,
        use_specificity_weighting=request.use_specificity_weighting,
    )


def _gate_with_overrides(
    gate: AssertionGate,
    request: LightRagOgr2RetrieveRequest,
) -> AssertionGate:
    overrides = {
        name: value
        for name, value in (
            ("require_grounded", request.require_grounded),
            ("allow_fallback_predicate", request.allow_fallback_predicate),
            (
                "allow_domain_range_violation",
                request.allow_domain_range_violation,
            ),
            ("allow_validation_fallback", request.allow_validation_fallback),
        )
        if value is not None
    }
    return dataclasses.replace(gate, **overrides) if overrides else gate

