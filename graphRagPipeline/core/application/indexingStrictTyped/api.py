from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from Indexing_onthologie.models import OntologySchemaView
from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY
from lightRag.models import LightRagDocumentStatus
from lightRag.storage import LightRagStorage, get_light_rag_storage

from .indexing import StrictTypedIndexer, get_strict_typed_indexer
from .models import StrictTypedIndexingResult

indexingStrictTypedRouter = APIRouter(
    prefix="/indexingStrictTyped",
    tags=["indexing-strict-typed"],
)


class StrictTypedIndexRequest(BaseModel):
    name: str = Field(min_length=1)
    text: str = Field(min_length=1)
    document_id: str | None = None


@indexingStrictTypedRouter.get("/schema", response_model=OntologySchemaView)
def get_indexing_strict_typed_schema() -> OntologySchemaView:
    return OntologySchemaView.model_validate(HEAVY_REFINED_ONTOLOGY.as_dict())


@indexingStrictTypedRouter.post("/index", response_model=StrictTypedIndexingResult)
def index_document_strictly_typed(
        request: StrictTypedIndexRequest,
        indexer: StrictTypedIndexer = Depends(get_strict_typed_indexer),
) -> StrictTypedIndexingResult:
    return indexer.index_document(
        name=request.name,
        text=request.text,
        document_id=request.document_id,
    )


@indexingStrictTypedRouter.get(
    "/documents/{document_id}/status",
    response_model=LightRagDocumentStatus | None,
)
def get_indexing_strict_typed_document_status(
        document_id: str,
        storage: LightRagStorage = Depends(get_light_rag_storage),
) -> LightRagDocumentStatus | None:
    return storage.get_document_status(document_id)
