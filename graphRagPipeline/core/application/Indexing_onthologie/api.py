from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from lightRag.models import LightRagDocumentStatus
from lightRag.storage import LightRagStorage, get_light_rag_storage

from .indexing import OntologyIndexer, get_indexing_ontology_indexer
from .models import OntologyIndexingResult, OntologySchemaView
from .ontology_refined import HEAVY_REFINED_ONTOLOGY

indexingOntologyRouter = APIRouter(
    prefix="/indexingOntology",
    tags=["indexing-ontology"],
)


class OntologyIndexRequest(BaseModel):
    name: str = Field(min_length=1)
    text: str = Field(min_length=1)
    document_id: str | None = None


@indexingOntologyRouter.get("/schema", response_model=OntologySchemaView)
def get_indexing_ontology_schema() -> OntologySchemaView:
    return OntologySchemaView.model_validate(HEAVY_REFINED_ONTOLOGY.as_dict())


@indexingOntologyRouter.post("/index", response_model=OntologyIndexingResult)
def index_document_with_ontology(
    request: OntologyIndexRequest,
    indexer: OntologyIndexer = Depends(get_indexing_ontology_indexer),
) -> OntologyIndexingResult:
    return indexer.index_document(
        name=request.name,
        text=request.text,
        document_id=request.document_id,
    )


@indexingOntologyRouter.get(
    "/documents/{document_id}/status",
    response_model=LightRagDocumentStatus | None,
)
def get_indexing_ontology_document_status(
    document_id: str,
    storage: LightRagStorage = Depends(get_light_rag_storage),
) -> LightRagDocumentStatus | None:
    return storage.get_document_status(document_id)
