"""Endpunkt `/qasaOntology/retrieve`.

Spiegelt die Parameter von `/qasa/retrieve` und ergaenzt den Ontologiekanal.
Die drei Zellen des Versuchsplans sind `mode=off` (exakter No-op, auch ohne
Predictor-Aufruf), `mode=guided` und `mode=permuted` als Negativkontrolle.
"""

from __future__ import annotations

from functools import partial
from typing import Literal

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from utils.retrieval_budget import phase
from utils.retrieval_http import run_retrieval

from .guidance import GuidanceSettings
from .models import QasaOntologyRetrieval
from .retrieval import QasaOntologyRetriever, get_qasa_ontology_retriever


qasaOntologyRouter = APIRouter(prefix="/qasaOntology", tags=["qasaOntology"])


class QasaOntologyRetrieveRequest(BaseModel):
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

    # Ontologiekanal
    ontology_mode: Literal["off", "guided", "permuted"] = "off"
    ontology_strength: float = Field(default=0.5, ge=0.0, le=10.0)
    ontology_min_class_depth: int = Field(default=3, ge=0, le=10)
    ontology_lineage_signal: float = Field(default=0.5, ge=0.0, le=1.0)

    def to_guidance(self) -> GuidanceSettings:
        return GuidanceSettings(
            mode=self.ontology_mode,
            strength=self.ontology_strength,
            min_class_depth=self.ontology_min_class_depth,
            lineage_signal=self.ontology_lineage_signal,
        )


async def _retriever_factory():
    return get_qasa_ontology_retriever


@qasaOntologyRouter.post("/retrieve", response_model=QasaOntologyRetrieval)
async def retrieve_qasa_ontology_context(
    request: QasaOntologyRetrieveRequest,
    http_request: Request,
    retriever_factory=Depends(_retriever_factory),
) -> QasaOntologyRetrieval:
    return await run_retrieval(
        http_request, "qasaOntology", request.timeout_seconds,
        partial(_retrieve, retriever_factory, request),
    )


def _retrieve(
    retriever_factory,
    request: QasaOntologyRetrieveRequest,
) -> QasaOntologyRetrieval:
    with phase("initialization"):
        retriever: QasaOntologyRetriever = retriever_factory()
    return retriever.retrieve(
        question=request.question,
        guidance=request.to_guidance(),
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
