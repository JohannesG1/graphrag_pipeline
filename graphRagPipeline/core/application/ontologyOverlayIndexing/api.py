from typing import Callable

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from Indexing_onthologie.models import OntologySchemaView
from Indexing_onthologie.ontology import HardcodedOntology
from Indexing_onthologie.ontology_dbpedia_core import DBPEDIA_CORE_ONTOLOGY
from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY
from Indexing_onthologie.ontology_small import SMALL_ONTOLOGY
from Indexing_onthologie.ontology_yago45 import YAGO45_ONTOLOGY
from Indexing_onthologie.storage import (
    OntologyIndexMetadataStore,
    get_ontology_index_metadata_store,
    get_ontology_index_metadata_store_no_tbox,
)
from lightRag.models import LightRagDocumentStatus
from lightRag.storage import LightRagStorage, get_light_rag_storage

from .indexing import (
    OntologyOverlayIndexer,
    ontology_overlay_indexer_dependency,
)
from .models import OntologyOverlayIndexingResult


ontologyOverlayRouter = APIRouter(
    prefix="/ontologyOverlay",
    tags=["ontology-overlay"],
)

# Einzige Stelle, an der die Overlay-Endpunkte Ontologie und Metadaten-Store waehlen; der Leerpfad ist der bisherige Refined-Endpunkt mit T-Box.
OVERLAY_ENDPOINTS: dict[
    str, tuple[HardcodedOntology, Callable[[], OntologyIndexMetadataStore]]
] = {
    "": (HEAVY_REFINED_ONTOLOGY, get_ontology_index_metadata_store),
    "/small": (SMALL_ONTOLOGY, get_ontology_index_metadata_store_no_tbox),
    "/yago45": (YAGO45_ONTOLOGY, get_ontology_index_metadata_store_no_tbox),
    "/dbpedia": (DBPEDIA_CORE_ONTOLOGY, get_ontology_index_metadata_store_no_tbox),
}


class OntologyOverlayIndexRequest(BaseModel):
    name: str = Field(min_length=1)
    text: str = Field(min_length=1)
    document_id: str | None = None


def _add_overlay_routes(
    path: str,
    ontology: HardcodedOntology,
    metadata_store: Callable[[], OntologyIndexMetadataStore],
) -> None:
    """Registriert Schema- und Index-Route; die Paare unterscheiden sich nur in Ontologie und Metadaten-Store."""
    schema = OntologySchemaView.model_validate(ontology.as_dict())
    get_indexer = ontology_overlay_indexer_dependency(ontology, metadata_store)
    suffix = path.strip("/") or "refined"

    @ontologyOverlayRouter.get(
        f"{path}/schema",
        response_model=OntologySchemaView,
        name=f"ontology_overlay_schema_{suffix}",
    )
    def get_ontology_overlay_schema() -> OntologySchemaView:
        return schema

    @ontologyOverlayRouter.post(
        f"{path}/index",
        response_model=OntologyOverlayIndexingResult,
        name=f"ontology_overlay_index_{suffix}",
    )
    def index_document_with_ontology_overlay(
        request: OntologyOverlayIndexRequest,
        indexer: OntologyOverlayIndexer = Depends(get_indexer),
    ) -> OntologyOverlayIndexingResult:
        return indexer.index_document(
            name=request.name,
            text=request.text,
            document_id=request.document_id,
        )


for _path, (_ontology, _metadata_store) in OVERLAY_ENDPOINTS.items():
    _add_overlay_routes(_path, _ontology, _metadata_store)


@ontologyOverlayRouter.get(
    "/documents/{document_id}/status",
    response_model=LightRagDocumentStatus | None,
)
def get_ontology_overlay_document_status(
    document_id: str,
    storage: LightRagStorage = Depends(get_light_rag_storage),
) -> LightRagDocumentStatus | None:
    return storage.get_document_status(document_id)
