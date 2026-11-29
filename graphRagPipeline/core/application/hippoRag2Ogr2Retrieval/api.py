from __future__ import annotations

import dataclasses
from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from hippoRag2Retrieval.models import HippoRag2Overrides
from ontologyRetrieval.gate import AssertionGate

from .models import HippoRag2Ogr2Retrieval
from .retrieval import (
    HippoRag2Ogr2Retriever,
    get_hippo_rag_2_ogr_2_retriever,
)


hippoRag2Ogr2Router = APIRouter(
    prefix="/hippoRag2Ogr2",
    tags=["hippo-rag-2-ogr-2"],
)


class HippoRag2Ogr2RetrieveRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k_entities: int = Field(default=60, ge=1, le=1000)
    top_k_chunks: int = Field(default=5, ge=1, le=100)
    max_context_characters: int = Field(default=30_000, ge=1, le=200_000)
    enable_rerank: bool = True
    enable_triple_filter: bool = True
    enable_ontology_channel: bool | None = None
    require_grounded: bool | None = None
    allow_fallback_predicate: bool | None = None
    allow_domain_range_violation: bool | None = None
    allow_validation_fallback: bool | None = None
    max_ontology_candidates: int | None = Field(default=None, ge=0, le=100)
    min_ontology_score: float | None = Field(default=None, ge=0.0, le=1.0)
    max_final_ontology_fraction: float | None = Field(
        default=None, ge=0.0, le=1.0
    )
    linking_top_k: int | None = Field(default=None, ge=1, le=500)
    top_k_seed_passages: int | None = Field(default=None, ge=1, le=50_000)
    passage_node_weight: float | None = Field(default=None, ge=0.0, le=1_000.0)
    passage_score_normalization: Literal["min_max", "max"] | None = None
    relation_edge_weight_mode: Literal["mention_count", "constant"] | None = None
    specificity_exponent: float | None = Field(default=None, ge=0.0, le=2.0)
    passage_instruction: Literal["default", "baseline"] | None = None
    context_relations: Literal["none", "matched", "expanded"] | None = None
    context_relation_limit: int | None = Field(default=None, ge=0, le=500)

    def to_overrides(self) -> HippoRag2Overrides:
        return HippoRag2Overrides(
            linking_top_k=self.linking_top_k,
            top_k_seed_passages=self.top_k_seed_passages,
            passage_node_weight=self.passage_node_weight,
            passage_score_normalization=self.passage_score_normalization,
            relation_edge_weight_mode=self.relation_edge_weight_mode,
            specificity_exponent=self.specificity_exponent,
            passage_instruction=self.passage_instruction,
            context_relations=self.context_relations,
            context_relation_limit=self.context_relation_limit,
        )


@hippoRag2Ogr2Router.post("/retrieve", response_model=HippoRag2Ogr2Retrieval)
def retrieve_hippo_rag_2_ogr_2_context(
    request: HippoRag2Ogr2RetrieveRequest,
    retriever: HippoRag2Ogr2Retriever = Depends(
        get_hippo_rag_2_ogr_2_retriever
    ),
) -> HippoRag2Ogr2Retrieval:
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
        max_final_ontology_fraction=(
            retriever.max_final_ontology_fraction
            if request.max_final_ontology_fraction is None
            else request.max_final_ontology_fraction
        ),
    )
    return configured.retrieve(
        question=request.question,
        top_k_entities=request.top_k_entities,
        top_k_chunks=request.top_k_chunks,
        max_context_characters=request.max_context_characters,
        enable_rerank=request.enable_rerank,
        enable_triple_filter=request.enable_triple_filter,
        overrides=request.to_overrides(),
    )


def _gate_with_overrides(
    gate: AssertionGate,
    request: HippoRag2Ogr2RetrieveRequest,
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

