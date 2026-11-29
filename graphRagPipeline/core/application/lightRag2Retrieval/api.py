from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from lightRag.models import LightRagMode, LightRagRetrieval

from .retrieval import LightRag2Retriever, get_light_rag_2_retriever

lightRag2Router = APIRouter(prefix="/lightRag2", tags=["light-rag-2"])


class LightRag2RetrieveRequest(BaseModel):
    question: str = Field(min_length=1)
    mode: LightRagMode = "hybrid"
    top_k: int = Field(default=40, ge=1, le=1000)
    top_k_chunks: int = Field(default=5, ge=1, le=100)
    max_context_characters: int = Field(default=30_000, ge=1, le=200_000)
    enable_rerank: bool = True
    use_specificity_weighting: bool | None = None
    # Die drei Massnahmen einzeln schaltbar - alle drei false entspricht
    # exakt /lightRag/retrieve und ist damit die Kontrollbedingung.
    enable_seed_filtering: bool | None = None
    enable_relation_seed_filtering: bool | None = None
    enable_convergence_bonus: bool | None = None
    enable_support_weighting: bool | None = None


@lightRag2Router.post("/retrieve", response_model=LightRagRetrieval)
def retrieve_light_rag_2_context(
    request: LightRag2RetrieveRequest,
    retriever: LightRag2Retriever = Depends(get_light_rag_2_retriever),
) -> LightRagRetrieval:
    # Der Retriever wird pro Request injiziert, die Schalter duerfen also
    # direkt gesetzt werden, ohne einen anderen Aufruf zu beeinflussen.
    if request.enable_seed_filtering is not None:
        retriever.enable_seed_filtering = request.enable_seed_filtering
    if request.enable_relation_seed_filtering is not None:
        retriever.enable_relation_seed_filtering = (
            request.enable_relation_seed_filtering
        )
    if request.enable_convergence_bonus is not None:
        retriever.enable_convergence_bonus = request.enable_convergence_bonus
    if request.enable_support_weighting is not None:
        retriever.enable_support_weighting = request.enable_support_weighting
    return retriever.retrieve(
        question=request.question,
        mode=request.mode,
        top_k=request.top_k,
        top_k_chunks=request.top_k_chunks,
        max_context_characters=request.max_context_characters,
        enable_rerank=request.enable_rerank,
        use_specificity_weighting=request.use_specificity_weighting,
    )
