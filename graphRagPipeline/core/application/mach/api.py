from functools import partial
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import ConfigDict, Field, field_validator

from Indexing_onthologie.api import OntologyIndexRequest
from Indexing_onthologie.models import OntologySchemaView
from hippoRag2Retrieval.api import HippoRag2RetrieveRequest
from hippoRag2Retrieval.retrieval import HippoRag2Retriever, get_hippo_rag_2_retriever
from indexingTyped.UnifiedOntologyRetriever import empty_prediction
from indexingTyped.answer_type import run_answer_type_prediction
from indexingTyped.api import (
    AnswerTypeHippoRag2RetrieveRequest,
    HippoRag2PriorRetrieveRequest,
    HippoRag2SignatureWeightRetrieveRequest,
    HippoRag2UnifiedRetrieveRequest,
    TypedRetrieveRequest,
)
from indexingTyped.models import AnswerTypeHint, AnswerTypeSelectionSettings
from indexingTyped.LightRagUnifiedRetriever import LightRagUnifiedRetriever
from lightRag.api import LightRagRetrieveRequest
from lightRag.models import LightRagDocumentStatus, LightRagMode
from lightRag.retrieval import LightRagRetriever, get_light_rag_retriever
from lightRag.storage import LightRagStorage, get_light_rag_storage
from lightragOntPriorRetrieval import UNCLEAR, OntologyPathPrior, QuestionTypePrediction
from lightragOntPriorRetrieval.questionTypePredictor import getPromptQuestionTypePredictor
from mach.table_indexing import ErpTableIndexer
from mach.table_retrieval import (
    ErpHippoRag2Retrieval,
    ErpHippoRag2PriorRetrieval,
    ErpHippoRag2UnifiedRetrieval,
    ErpHippoRag2SignatureWeightRetrieval,
    ErpHippoRag2AnswerTypeRetrieval,
    ErpLightRagRetrieval,
    ErpLightRagUnifiedRetrieval,
    ErpQasaRetrieval,
    attach_tables,
)
from mach.table_storage import ErpTableStore, get_erp_table_store
from mach.openie_indexing import (
    MachOpenIeIndexer,
    MachOpenIeIndexingResult,
    get_mach_specific_open_ie_indexer,
)
from mach.tables import TableParseError
from ontologyOverlayIndexing.models import OntologyOverlayIndexingResult
from qasaRetrieval.api import QasaRetrieveRequest
from qasaRetrieval.retrieval import get_qasa_retriever
from .retrieval import (
    get_erp_answer_type_predictor,
    get_erp_answer_type_hippo_rag_2_retriever,
    get_erp_signature_weight_retriever,
    get_erp_typed_hippo_rag_2_retriever,
    get_erp_prior_predictor,
    get_erp_prior_hippo_rag_2_retriever,
    get_erp_unified_retriever,
    get_erp_light_rag_unified_retriever,
    get_erp_light_rag_parallel_unified_retriever,
)
from .ontology_erp_medium import ERP_MEDIUM_ONTOLOGY
from .light_rag_api import erpLightRagVariantsRouter
from utils.retrieval_http import run_retrieval
from utils.retrieval_budget import phase

from .BhbDocumentProcessor import get_bhb_indexer, get_mach_specific_bhb_indexer

meinERPRouter = APIRouter(
    prefix="/meinERP",
    tags=["indexing-ontology"],
)
meinERPRouter.include_router(erpLightRagVariantsRouter)


class MachOntologyIndexRequest(OntologyIndexRequest):
    url: str = Field(min_length=1)


@meinERPRouter.get("/schema", response_model=OntologySchemaView)
def get_indexing_ontology_schema() -> OntologySchemaView:
    return OntologySchemaView.model_validate(ERP_MEDIUM_ONTOLOGY.as_dict())


@meinERPRouter.post("/index", response_model=OntologyOverlayIndexingResult)
def index_bhb_document_with_ontology(
    request: MachOntologyIndexRequest,
    indexer: ErpTableIndexer = Depends(get_bhb_indexer),
) -> OntologyOverlayIndexingResult:
    try:
        return indexer.index_document(
            name=request.name,
            text=request.text,
            document_id=request.document_id,
            url=request.url,
        )
    except TableParseError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error



@meinERPRouter.post("/machSpecific/index", response_model=OntologyOverlayIndexingResult)
def index_bhb_mach_specific_document_with_ontology(
    request: MachOntologyIndexRequest,
    indexer: ErpTableIndexer = Depends(get_mach_specific_bhb_indexer),
) -> OntologyOverlayIndexingResult:
    """
    Verwendet den neuen Updateten Mach Spezifischen Graph Creator
    """
    try:
        return indexer.index_document(
            name=request.name,
            text=request.text,
            document_id=request.document_id,
            url=request.url,
        )
    except TableParseError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error



@meinERPRouter.post("/machSpecific/openIe/index", response_model=MachOpenIeIndexingResult)
def index_bhb_mach_specific_document_open_ie(
    request: MachOntologyIndexRequest,
    indexer: MachOpenIeIndexer = Depends(get_mach_specific_open_ie_indexer),
) -> MachOpenIeIndexingResult:
    """Schemalose Variante von /machSpecific/index: gleicher Chunker, Tabellenpfad und Graph Creator, kein Ontologie-Overlay."""
    try:
        return indexer.index_document(
            name=request.name,
            text=request.text,
            document_id=request.document_id,
            url=request.url,
        )
    except TableParseError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@meinERPRouter.get(
    "/documents/{document_id}/status",
    response_model=LightRagDocumentStatus | None,
)
def get_indexing_ontology_document_status(
    document_id: str,
    storage: LightRagStorage = Depends(get_light_rag_storage),
) -> LightRagDocumentStatus | None:
    return storage.get_document_status(document_id)


class ErpLightRagRetrieveRequest(LightRagRetrieveRequest):
    mode: LightRagMode = "mix"
    top_k_table_chunks: int = Field(default=3, ge=0, le=20)


class ErpHippoRag2RetrieveRequest(HippoRag2RetrieveRequest):
    top_k_table_chunks: int = Field(default=3, ge=0, le=20)


class ErpUnifiedRetrieveRequest(HippoRag2UnifiedRetrieveRequest):
    top_k_table_chunks: int = Field(default=3, ge=0, le=20)


class ErpPriorHippoRag2RetrieveRequest(HippoRag2PriorRetrieveRequest):
    model_config = ConfigDict(extra="forbid")

    enable_typed_query: Literal[False] = False
    question_type: Literal["bridge", "comparison", "unclear"] | None = None
    top_k_table_chunks: Literal[0] = 0
    timeout_seconds: float = Field(default=240.0, gt=0.0, le=600.0)


class ErpTypedHippoRag2RetrieveRequest(TypedRetrieveRequest):
    model_config = ConfigDict(extra="forbid")

    top_k_table_chunks: Literal[0] = 0
    timeout_seconds: float = Field(default=240.0, gt=0.0, le=600.0)


class ErpSignatureWeightRetrieveRequest(HippoRag2SignatureWeightRetrieveRequest):
    model_config = ConfigDict(extra="forbid")

    enable_typed_query: bool = False
    question_type: Literal["bridge", "comparison", "unclear"] | None = None
    top_k_table_chunks: Literal[0] = 0
    timeout_seconds: float = Field(default=240.0, gt=0.0, le=600.0)

    @field_validator("answer_type")
    @classmethod
    def resolve_erp_answer_type(cls, value):
        if value is None:
            return None
        resolved = ERP_MEDIUM_ONTOLOGY.resolve_class(value, use_fallback=False)
        if not resolved or resolved == ERP_MEDIUM_ONTOLOGY.class_fallback:
            raise ValueError(f"Unknown ERP answer_type: {value}")
        return resolved


class ErpAnswerTypeHippoRag2RetrieveRequest(AnswerTypeHippoRag2RetrieveRequest):
    model_config = ConfigDict(extra="forbid")

    top_k_table_chunks: Literal[0] = 0
    timeout_seconds: float = Field(default=240.0, gt=0.0, le=600.0)


class ErpLightRagUnifiedRetrieveRequest(ErpLightRagRetrieveRequest):
    mode: Literal["mix"] = "mix"
    enable_typed_query: bool = True
    enable_prior: bool = True
    enable_ontology_channel: bool = True
    answer_type: AnswerTypeSelectionSettings = Field(default_factory=AnswerTypeSelectionSettings)
    timeout_seconds: float = Field(default=240.0, gt=0.0, le=600.0)


class ErpFastQasaRetrieveRequest(QasaRetrieveRequest):
    """Bound native QASA expansion and share Top-k across text and table chunks."""

    max_frontier_nodes: int = Field(default=25, ge=1, le=100_000)
    top_k_table_chunks: Literal[0] = 0


@meinERPRouter.post("/qasa/fast/retrieve", response_model=ErpQasaRetrieval)
async def retrieve_erp_fast_qasa(
    request: ErpFastQasaRetrieveRequest,
    http_request: Request,
    table_store: ErpTableStore = Depends(get_erp_table_store),
) -> ErpQasaRetrieval:
    return await run_retrieval(
        http_request, "erp_qasa_fast", request.timeout_seconds,
        partial(_retrieve_erp_fast_qasa, request, table_store),
    )


def _retrieve_erp_fast_qasa(
    request: ErpFastQasaRetrieveRequest,
    table_store: ErpTableStore,
) -> ErpQasaRetrieval:
    with phase("initialization"):
        retriever = get_qasa_retriever()
    result = retriever.retrieve(**request.model_dump(exclude={"timeout_seconds", "top_k_table_chunks"}))
    return attach_tables(
        result, ErpQasaRetrieval, table_store,
        retriever.storage, retriever.embedder, 0, request.max_context_characters,
    )


@meinERPRouter.post("/hippoRag2/retrieve", response_model=ErpHippoRag2Retrieval)
def retrieve_erp_hippo_rag_2(
    request: ErpHippoRag2RetrieveRequest,
    retriever: HippoRag2Retriever = Depends(get_hippo_rag_2_retriever),
    table_store: ErpTableStore = Depends(get_erp_table_store),
) -> ErpHippoRag2Retrieval:
    result = retriever.retrieve(
        question=request.question,
        top_k_entities=request.top_k_entities,
        top_k_chunks=request.top_k_chunks,
        max_context_characters=request.max_context_characters,
        enable_rerank=request.enable_rerank,
        enable_triple_filter=request.enable_triple_filter,
        overrides=request.to_overrides(),
    )
    return attach_tables(
        result, ErpHippoRag2Retrieval, table_store,
        retriever.storage, retriever.embedder,
        request.top_k_table_chunks, request.max_context_characters,
    )


@meinERPRouter.post("/prior/hippoRag2/retrieve", response_model=ErpHippoRag2PriorRetrieval)
async def retrieve_erp_prior_hippo_rag_2(
    request: ErpPriorHippoRag2RetrieveRequest,
    http_request: Request,
    table_store: ErpTableStore = Depends(get_erp_table_store),
) -> ErpHippoRag2PriorRetrieval:
    return await run_retrieval(
        http_request, "erp_hippo2_prior", request.timeout_seconds,
        partial(_retrieve_erp_prior_hippo_rag_2, request, table_store),
    )


def _retrieve_erp_prior_hippo_rag_2(request, table_store):
    with phase("initialization"):
        retriever = get_erp_prior_hippo_rag_2_retriever()
    prediction = OntologyPathPrior(question=request.question, question_type=request.question_type or UNCLEAR)
    if request.prior_restart_weight > 0.0:
        with phase("prior_prediction"):
            question_type = (
                QuestionTypePrediction(question_type=request.question_type)
                if request.question_type is not None
                else getPromptQuestionTypePredictor().predict(question=request.question)
            )
            prediction = get_erp_prior_predictor().predict(
                question=request.question, questionTypePrediction=question_type,
            )
    result = retriever.retrieve_with_prior(
        question=request.question,
        prior_prediction=prediction,
        top_k_entities=request.top_k_entities,
        top_k_chunks=request.top_k_chunks,
        max_context_characters=request.max_context_characters,
        enable_rerank=request.enable_rerank,
        enable_triple_filter=request.enable_triple_filter,
        overrides=request.to_overrides(),
        prior_restart_weight=request.prior_restart_weight,
    )
    return attach_tables(
        result, ErpHippoRag2PriorRetrieval, table_store,
        retriever.storage, retriever.embedder, 0, request.max_context_characters,
    )


@meinERPRouter.post("/typed/hippoRag2/retrieve", response_model=ErpHippoRag2Retrieval)
async def retrieve_erp_typed_hippo_rag_2(
    request: ErpTypedHippoRag2RetrieveRequest,
    http_request: Request,
    table_store: ErpTableStore = Depends(get_erp_table_store),
) -> ErpHippoRag2Retrieval:
    return await run_retrieval(
        http_request, "erp_hippo2_typed", request.timeout_seconds,
        partial(_retrieve_erp_typed_hippo_rag_2, request, table_store),
    )


def _retrieve_erp_typed_hippo_rag_2(request, table_store):
    with phase("initialization"):
        retriever = get_erp_typed_hippo_rag_2_retriever(request.enable_typed_query)
    result = retriever.retrieve(
        question=request.question,
        top_k_entities=request.top_k_entities,
        top_k_chunks=request.top_k_chunks,
        max_context_characters=request.max_context_characters,
        enable_rerank=request.enable_rerank,
        enable_triple_filter=request.enable_triple_filter,
        overrides=request.to_overrides(),
    )
    return attach_tables(
        result, ErpHippoRag2Retrieval, table_store,
        retriever.storage, retriever.embedder, 0, request.max_context_characters,
    )


@meinERPRouter.post("/signatureWeights/hippoRag2/retrieve", response_model=ErpHippoRag2SignatureWeightRetrieval)
async def retrieve_erp_hippo_rag_2_signature_weights(
    request: ErpSignatureWeightRetrieveRequest,
    http_request: Request,
    table_store: ErpTableStore = Depends(get_erp_table_store),
) -> ErpHippoRag2SignatureWeightRetrieval:
    return await run_retrieval(
        http_request, "erp_hippo2_signature_weights", request.timeout_seconds,
        partial(_retrieve_erp_hippo_rag_2_signature_weights, request, table_store),
    )


def _retrieve_erp_hippo_rag_2_signature_weights(request, table_store):
    with phase("initialization"):
        retriever = get_erp_signature_weight_retriever(request.enable_typed_query, request.signature_weights)
    question_type = request.question_type
    hint = AnswerTypeHint()
    if request.answer_type is not None:
        hint = AnswerTypeHint(answer_form="typed_entity", target_type=request.answer_type, status="predicted")
    if request.signature_weights.mode != "off":
        with phase("signature_prediction"):
            if question_type is None:
                question_type = getPromptQuestionTypePredictor().predict(request.question).question_type
            if hint.status != "predicted":
                hint = run_answer_type_prediction(get_erp_answer_type_predictor(), request.question).hint
    result = retriever.retrieve_with_signature_weights(
        question=request.question,
        question_type=question_type or UNCLEAR,
        answer_type_hint=hint,
        top_k_entities=request.top_k_entities,
        top_k_chunks=request.top_k_chunks,
        max_context_characters=request.max_context_characters,
        enable_rerank=request.enable_rerank,
        enable_triple_filter=request.enable_triple_filter,
        overrides=request.to_overrides(),
        weight_settings=request.signature_weights,
    )
    return attach_tables(
        result, ErpHippoRag2SignatureWeightRetrieval, table_store,
        retriever.storage, retriever.embedder, 0, request.max_context_characters,
    )


@meinERPRouter.post("/answerType/hippoRag2/retrieve", response_model=ErpHippoRag2AnswerTypeRetrieval)
async def retrieve_erp_hippo_rag_2_answer_type(
    request: ErpAnswerTypeHippoRag2RetrieveRequest,
    http_request: Request,
    table_store: ErpTableStore = Depends(get_erp_table_store),
) -> ErpHippoRag2AnswerTypeRetrieval:
    return await run_retrieval(
        http_request, "erp_hippo2_typed_answer_type", request.timeout_seconds,
        partial(_retrieve_erp_hippo_rag_2_answer_type, request, table_store),
    )


def _retrieve_erp_hippo_rag_2_answer_type(request, table_store):
    with phase("initialization"):
        retriever = get_erp_answer_type_hippo_rag_2_retriever(request.enable_typed_query)
    result = retriever.retrieve(
        question=request.question,
        top_k_entities=request.top_k_entities,
        top_k_chunks=request.top_k_chunks,
        max_context_characters=request.max_context_characters,
        enable_rerank=request.enable_rerank,
        enable_triple_filter=request.enable_triple_filter,
        overrides=request.to_overrides(),
        answer_type_settings=request.answer_type,
    )
    return attach_tables(
        result, ErpHippoRag2AnswerTypeRetrieval, table_store,
        retriever.base.storage, retriever.base.embedder, 0, request.max_context_characters,
    )


@meinERPRouter.post("/unified/hippoRag2/retrieve", response_model=ErpHippoRag2UnifiedRetrieval)
def retrieve_erp_unified_hippo_rag_2(
    request: ErpUnifiedRetrieveRequest,
    table_store: ErpTableStore = Depends(get_erp_table_store),
) -> ErpHippoRag2UnifiedRetrieval:
    retriever = get_erp_unified_retriever(
        request.enable_typed_query, request.signature_weights,
    )
    prior_active = request.prior_restart_weight > 0.0
    weights_active = request.signature_weights.mode != "off"
    gate_active = request.answer_type.enabled
    if request.question_type is not None:
        type_prediction = QuestionTypePrediction(question_type=request.question_type)
    elif prior_active or weights_active:
        type_prediction = getPromptQuestionTypePredictor().predict(request.question)
    else:
        type_prediction = QuestionTypePrediction(question_type=UNCLEAR)

    hint = AnswerTypeHint()
    if request.answer_type_override:
        resolved = ERP_MEDIUM_ONTOLOGY.resolve_class(
            request.answer_type_override, use_fallback=False,
        )
        if not resolved or resolved == ERP_MEDIUM_ONTOLOGY.class_fallback:
            raise HTTPException(
                status_code=422,
                detail=f"Unknown answer_type_override: {request.answer_type_override}",
            )
        hint = AnswerTypeHint(
            answer_form="typed_entity", target_type=resolved, status="predicted",
        )
    answer_prediction = empty_prediction(hint)
    if hint.status != "predicted" and (weights_active or gate_active):
        answer_prediction = run_answer_type_prediction(
            get_erp_answer_type_predictor(), request.question,
        )
    prior_prediction = OntologyPathPrior(
        question_type=type_prediction.question_type,
        question=request.question,
    )
    if prior_active:
        prior_prediction = get_erp_prior_predictor().predict(
            question=request.question,
            questionTypePrediction=type_prediction,
        )
    result = retriever.retrieve(
        question=request.question,
        prior_prediction=prior_prediction,
        question_type=type_prediction.question_type,
        answer_type_prediction=answer_prediction,
        top_k_entities=request.top_k_entities,
        top_k_chunks=request.top_k_chunks,
        max_context_characters=request.max_context_characters,
        enable_rerank=request.enable_rerank,
        enable_triple_filter=request.enable_triple_filter,
        overrides=request.to_overrides(),
        prior_restart_weight=request.prior_restart_weight,
        weight_settings=request.signature_weights,
        answer_type_settings=request.answer_type,
    )
    return attach_tables(
        result, ErpHippoRag2UnifiedRetrieval, table_store,
        retriever.base.storage, retriever.base.embedder,
        request.top_k_table_chunks, request.max_context_characters,
    )


@meinERPRouter.post("/lightRag/retrieve", response_model=ErpLightRagRetrieval)
def retrieve_erp_light_rag(
    request: ErpLightRagRetrieveRequest,
    retriever: LightRagRetriever = Depends(get_light_rag_retriever),
    table_store: ErpTableStore = Depends(get_erp_table_store),
) -> ErpLightRagRetrieval:
    result = retriever.retrieve(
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
    return attach_tables(
        result, ErpLightRagRetrieval, table_store,
        retriever.storage, retriever.embedder,
        request.top_k_table_chunks, request.max_context_characters,
    )


@meinERPRouter.post("/unified/lightRag/retrieve", response_model=ErpLightRagUnifiedRetrieval)
async def retrieve_erp_unified_light_rag(
    request: ErpLightRagUnifiedRetrieveRequest,
    http_request: Request,
    table_store: ErpTableStore = Depends(get_erp_table_store),
) -> ErpLightRagUnifiedRetrieval:
    return await run_retrieval(
        http_request, "erp_lightrag_unified", request.timeout_seconds,
        partial(_retrieve_erp_unified_light_rag, request, table_store),
    )


def _retrieve_erp_unified_light_rag(
    request: ErpLightRagUnifiedRetrieveRequest,
    table_store: ErpTableStore,
) -> ErpLightRagUnifiedRetrieval:
    return _run_unified_light_rag(get_erp_light_rag_unified_retriever(), request, table_store)


@meinERPRouter.post("/unified/lightRag/parallel/retrieve", response_model=ErpLightRagUnifiedRetrieval)
async def retrieve_erp_unified_light_rag_parallel(
    request: ErpLightRagUnifiedRetrieveRequest,
    http_request: Request,
    table_store: ErpTableStore = Depends(get_erp_table_store),
) -> ErpLightRagUnifiedRetrieval:
    return await run_retrieval(
        http_request, "erp_lightrag_unified_parallel", request.timeout_seconds,
        partial(_retrieve_erp_unified_light_rag_parallel, request, table_store),
    )


def _retrieve_erp_unified_light_rag_parallel(
    request: ErpLightRagUnifiedRetrieveRequest,
    table_store: ErpTableStore,
) -> ErpLightRagUnifiedRetrieval:
    return _run_unified_light_rag(
        get_erp_light_rag_parallel_unified_retriever(), request, table_store,
    )


def _run_unified_light_rag(
    retriever: LightRagUnifiedRetriever,
    request: ErpLightRagUnifiedRetrieveRequest,
    table_store: ErpTableStore,
) -> ErpLightRagUnifiedRetrieval:
    parameters = request.model_dump(exclude={"timeout_seconds", "answer_type", "top_k_table_chunks"})
    result = retriever.retrieve(**parameters, answer_type_settings=request.answer_type)
    return attach_tables(
        result, ErpLightRagUnifiedRetrieval, table_store,
        retriever.base.storage, retriever.base.embedder,
        request.top_k_table_chunks, request.max_context_characters,
    )
