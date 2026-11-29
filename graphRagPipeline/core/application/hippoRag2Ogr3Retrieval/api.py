from __future__ import annotations

import dataclasses
from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from hippoRag2Retrieval.models import HippoRag2Overrides

from .models import HippoRag2Ogr3Retrieval
from .retrieval import (
    HippoRag2Ogr3Retriever,
    get_hippo_rag_2_ogr_3_retriever,
)


hippoRag2Ogr3Router = APIRouter(
    prefix="/hippoRag2Ogr3",
    tags=["hippo-rag-2-ogr-3"],
)


class HippoRag2Ogr3RetrieveRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k_entities: int = Field(default=60, ge=1, le=1000)
    top_k_chunks: int = Field(default=5, ge=1, le=100)
    max_context_characters: int = Field(default=30_000, ge=1, le=200_000)
    enable_rerank: bool = True
    enable_triple_filter: bool = True
    enable_ontology_channel: bool | None = None
    max_typed_queries: int | None = Field(default=None, ge=1, le=4)
    ontology_linking_top_k: int | None = Field(default=None, ge=1, le=100)
    max_ontology_seed_entities: int | None = Field(default=None, ge=1, le=100)
    max_ontology_seed_fraction: float | None = Field(
        default=None, ge=0.0, lt=1.0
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


@hippoRag2Ogr3Router.post("/retrieve", response_model=HippoRag2Ogr3Retrieval)
def retrieve_hippo_rag_2_ogr_3_context(
    request: HippoRag2Ogr3RetrieveRequest,
    retriever: HippoRag2Ogr3Retriever = Depends(
        get_hippo_rag_2_ogr_3_retriever
    ),
) -> HippoRag2Ogr3Retrieval:
    configured = dataclasses.replace(
        retriever,
        **{
            name: value
            for name, value in (
                ("enable_ontology_channel", request.enable_ontology_channel),
                ("max_typed_queries", request.max_typed_queries),
                ("ontology_linking_top_k", request.ontology_linking_top_k),
                (
                    "max_ontology_seed_entities",
                    request.max_ontology_seed_entities,
                ),
                (
                    "max_ontology_seed_fraction",
                    request.max_ontology_seed_fraction,
                ),
            )
            if value is not None
        },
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
