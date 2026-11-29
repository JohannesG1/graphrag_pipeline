from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from .indexing import LightRagIndexer, get_light_rag_indexer
from .models import (
    IndexingResult,
    LightRagDocumentStatus,
    LightRagMode,
    LightRagRetrieval,
)
from .retrieval import (
    DEFAULT_CONTEXT_BLOCKS,
    DEFAULT_MIN_VECTOR_SCORE,
    LightRagContextBlocks,
    LightRagRetriever,
    get_light_rag_retriever,
)
from .storage import LightRagStorage, get_light_rag_storage


lightRagRouter = APIRouter(prefix="/lightRag", tags=["light-rag"])


class LightRagIndexRequest(BaseModel):
    name: str = Field(min_length=1)
    text: str = Field(min_length=1)
    document_id: str | None = None
    url: str | None = None


class LightRagRetrieveRequest(BaseModel):
    question: str = Field(min_length=1)
    mode: LightRagMode = "hybrid"
    top_k: int = Field(default=40, ge=1, le=1000)
    top_k_chunks: int = Field(default=5, ge=1, le=100)
    max_context_characters: int = Field(default=30_000, ge=1, le=200_000)
    enable_rerank: bool = True
    use_specificity_weighting: bool | None = None
    min_vector_score: float = Field(
        default=DEFAULT_MIN_VECTOR_SCORE, ge=0.0, le=1.0, allow_inf_nan=False,
        description="Minimum entity/relation vector score; does not filter the mix chunk channel.",
    )
    context_blocks: LightRagContextBlocks = Field(
        default=DEFAULT_CONTEXT_BLOCKS,
        description=(
            "Which blocks besides the chunks reach the prompt: expanded = "
            "entities and relations, entities = entity descriptions only "
            "(HippoRAG 2's relnone), none = sources only."
        ),
    )


@lightRagRouter.post("/index", response_model=IndexingResult)
def index_light_rag_document(
    request: LightRagIndexRequest,
    indexer: LightRagIndexer = Depends(get_light_rag_indexer),
) -> IndexingResult:
    return indexer.index_document(
        name=request.name,
        text=request.text,
        document_id=request.document_id,
        url=request.url,
    )


@lightRagRouter.get(
    "/documents/{document_id}/status",
    response_model=LightRagDocumentStatus | None,
)
def get_light_rag_document_status(
    document_id: str,
    storage: LightRagStorage = Depends(get_light_rag_storage),
) -> LightRagDocumentStatus | None:
    return storage.get_document_status(document_id)


@lightRagRouter.post("/retrieve", response_model=LightRagRetrieval)
def retrieve_light_rag_context(
    request: LightRagRetrieveRequest,
    retriever: LightRagRetriever = Depends(get_light_rag_retriever),
) -> LightRagRetrieval:
    return retriever.retrieve(
        question=request.question,
        mode=request.mode,
        top_k=request.top_k,
        top_k_chunks=request.top_k_chunks,
        max_context_characters=request.max_context_characters,
        enable_rerank=request.enable_rerank,
        use_specificity_weighting=request.use_specificity_weighting,
        min_vector_score=request.min_vector_score,
        context_blocks=request.context_blocks,
    )
