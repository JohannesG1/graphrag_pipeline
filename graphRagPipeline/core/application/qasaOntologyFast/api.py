"""Endpunkt `/qasaOntologyFast/retrieve`.

Spiegelt die Parameter von `/qasa/retrieve` und ergänzt zwei einzeln
abschaltbare Filterkanäle. Die Zellen des Versuchsplans: beide aus (exakter
No-op und ohne Predictor-Aufruf), nur `node_filter`, nur `edge_filter`, beide.
Nur so sind die Anteile beider Kanäle getrennt zuordenbar.
"""

from __future__ import annotations

from functools import partial
from typing import Literal

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from utils.retrieval_budget import phase
from utils.retrieval_http import run_retrieval

from .filters import FastSettings
from .models import QasaOntologyFastRetrieval
from .retrieval import (
    QasaOntologyFastRetriever,
    get_qasa_ontology_fast_retriever,
)


qasaOntologyFastRouter = APIRouter(
    prefix="/qasaOntologyFast", tags=["qasaOntologyFast"]
)


class QasaOntologyFastRetrieveRequest(BaseModel):
    question: str = Field(min_length=1)
    timeout_seconds: float = Field(default=150.0, gt=0.0, le=600.0)
    top_k_entities: int = Field(default=30, ge=1, le=500)
    top_k_paths: int = Field(default=30, ge=1, le=500)
    top_k_chunks: int = Field(default=5, ge=1, le=100)
    max_context_characters: int = Field(default=30_000, ge=1, le=200_000)
    enable_rerank: bool = False
    top_k_rerank_candidates: int | None = Field(default=None, ge=1, le=1000)
    max_steps: int = Field(default=3, ge=1, le=10)
    decay: float = Field(default=0.7, gt=0.0, le=1.0)
    threshold: float = Field(default=0.01, ge=0.0, le=10.0)
    enable_gate: bool = True
    max_neighbours_per_node: int = Field(default=80, ge=1, le=10_000)
    max_active_nodes: int = Field(default=2_000, ge=1, le=100_000)
    max_frontier_nodes: int | None = Field(default=None, ge=0, le=100_000)
    use_search_hints: bool = True
    context_relations: Literal["none", "expanded"] | None = None
    context_relation_limit: int | None = Field(default=None, ge=0, le=500)

    # Labelprädikat auf das Expansionsziel; spart Embedding-Ladevorgänge.
    ontology_node_filter: bool = False
    # Kantentypliste im Match; verlässt die native RELATED-Schicht.
    ontology_edge_filter: bool = False
    ontology_min_class_depth: int = Field(default=3, ge=0, le=10)

    def to_fast(self) -> FastSettings:
        return FastSettings(
            node_filter=self.ontology_node_filter,
            edge_filter=self.ontology_edge_filter,
            min_class_depth=self.ontology_min_class_depth,
        )


async def _retriever_factory():
    return get_qasa_ontology_fast_retriever


@qasaOntologyFastRouter.post("/retrieve", response_model=QasaOntologyFastRetrieval)
async def retrieve_qasa_ontology_fast(
    request: QasaOntologyFastRetrieveRequest,
    http_request: Request,
    retriever_factory=Depends(_retriever_factory),
) -> QasaOntologyFastRetrieval:
    return await run_retrieval(
        http_request, "qasaOntologyFast", request.timeout_seconds,
        partial(_retrieve, retriever_factory, request),
    )


def _retrieve(
    retriever_factory,
    request: QasaOntologyFastRetrieveRequest,
) -> QasaOntologyFastRetrieval:
    with phase("initialization"):
        retriever: QasaOntologyFastRetriever = retriever_factory()
    return retriever.retrieve(
        question=request.question,
        fast=request.to_fast(),
        max_frontier_nodes=request.max_frontier_nodes,
        top_k_entities=request.top_k_entities,
        top_k_paths=request.top_k_paths,
        top_k_chunks=request.top_k_chunks,
        max_context_characters=request.max_context_characters,
        enable_rerank=request.enable_rerank,
        top_k_rerank_candidates=request.top_k_rerank_candidates,
        max_steps=request.max_steps,
        decay=request.decay,
        threshold=request.threshold,
        enable_gate=request.enable_gate,
        max_neighbours_per_node=request.max_neighbours_per_node,
        max_active_nodes=request.max_active_nodes,
        use_search_hints=request.use_search_hints,
        context_relations=request.context_relations,
        context_relation_limit=request.context_relation_limit,
    )
