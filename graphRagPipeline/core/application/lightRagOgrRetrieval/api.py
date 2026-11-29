from dataclasses import replace
from functools import partial

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from lightRag.models import LightRagMode
from utils.retrieval_budget import phase
from utils.retrieval_http import run_retrieval

from .models import LightRagOgrRetrieval
from .retrieval import LightRagOgrRetriever, get_light_rag_ogr_retriever


lightRagOgrRouter = APIRouter(prefix="/lightRagOgr", tags=["light-rag-ogr"])


class LightRagOgrRetrieveRequest(BaseModel):
    question: str = Field(min_length=1)
    timeout_seconds: float = Field(default=150.0, gt=0.0, le=600.0)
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


async def _retriever_factory():
    return get_light_rag_ogr_retriever


@lightRagOgrRouter.post("/retrieve", response_model=LightRagOgrRetrieval)
async def retrieve_light_rag_ogr_context(
    request: LightRagOgrRetrieveRequest,
    http_request: Request,
    retriever_factory=Depends(_retriever_factory),
) -> LightRagOgrRetrieval:
    return await run_retrieval(http_request, "lightrag_ogr", request.timeout_seconds, partial(_retrieve, retriever_factory, request))


def _retrieve(retriever_factory, request: LightRagOgrRetrieveRequest) -> LightRagOgrRetrieval:
    with phase("initialization"):
        retriever: LightRagOgrRetriever = retriever_factory()
    retriever = replace(
        retriever,
        enable_ontology_channel=(
            retriever.enable_ontology_channel
            if request.enable_ontology_channel is None
            else request.enable_ontology_channel
        ),
        gate=_gate_with_overrides(retriever, request),
    )
    return retriever.retrieve(
        question=request.question,
        mode=request.mode,
        top_k=request.top_k,
        top_k_chunks=request.top_k_chunks,
        max_context_characters=request.max_context_characters,
        enable_rerank=request.enable_rerank,
        use_specificity_weighting=request.use_specificity_weighting,
    )


def _gate_with_overrides(
    retriever: LightRagOgrRetriever, request: LightRagOgrRetrieveRequest
):
    import dataclasses

    overrides = {
        name: value
        for name, value in (
            ("require_grounded", request.require_grounded),
            ("allow_fallback_predicate", request.allow_fallback_predicate),
            (
                "allow_domain_range_violation",
                request.allow_domain_range_violation,
            ),
        )
        if value is not None
    }
    if not overrides:
        return retriever.gate
    return dataclasses.replace(retriever.gate, **overrides)
