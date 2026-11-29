from functools import partial
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from Indexing_onthologie.catalog import OntologyKey, get_ontology
from Indexing_onthologie.models import OntologySchemaView
from Indexing_onthologie.ontology_refined import REFINED_CLASSES, HEAVY_REFINED_ONTOLOGY
from hippoRag2Retrieval.api import HippoRag2RetrieveRequest
from hippoRag2Retrieval.models import HippoRag2Retrieval
from lightRag.api import LightRagRetrieveRequest
from lightRag.llm import create_light_rag_chat_client
from lightRag.models import LightRagDocumentStatus
from lightRag.models import LightRagRetrieval
from lightRag.storage import LightRagStorage, get_light_rag_storage
from lightragOntPriorRetrieval import (
    UNCLEAR,
    OntologyPathPrior,
    PromptOntologyPathPrior,
    PromptQuestionTypePredictor,
    QuestionTypePrediction,
)
from lightragOntPriorRetrieval.ontologyPathPrior import getPromptOntologyPathPrior
from lightragOntPriorRetrieval.questionTypePredictor import getPromptQuestionTypePredictor
from qasaRetrieval.api import QasaRetrieveRequest
from .twoStepTypedIndexing import get_indexing_typed_two_step_indexer, TwoStepTypedIndexer

from .AnswerTypeRetrievers import (
    get_answer_type_hippo_rag_2_retriever,
    get_answer_type_light_rag_retriever,
    get_answer_type_qasa_retriever,
)
from .models import (
    AnswerTypeHint,
    AnswerTypeSelectionSettings,
    HippoRag2AnswerTypeRetrieval,
    LightRagAnswerTypeRetrieval,
    QasaAnswerTypeRetrieval,
    TypedIndexingResult,
)
from .LightRagTypedRetriever import (
    get_indexing_typed_light_rag_retriever,
    LightRagTypedRetriever,
)
from .HippoRag2TypedRetriever import (
    HippoRag2PriorRetrieval,
    HippoRag2PriorRetriever,
    get_indexing_typed_prior_retriever,
    get_indexing_typed_retriever,
)
from .SignatureWeightRetriever import (
    HippoRag2SignatureWeightRetrieval,
    get_signature_weight_retriever,
)
from .UnifiedOntologyRetriever import (
    HippoRag2UnifiedRetrieval,
    empty_prediction,
    get_unified_ontology_retriever,
)
from .answer_type import get_answer_type_predictor, run_answer_type_prediction
from .signature_weights import SignatureWeightSettings
from .LightRagUnifiedRetriever import (
    LightRagUnifiedRetrieval,
    get_light_rag_unified_retriever,
)
from utils.retrieval_budget import phase
from utils.retrieval_http import run_retrieval

indexingTypedRouter = APIRouter(
    prefix="/indexingTyped",
    tags=["indexing-typed"],
)


class TypedIndexRequest(BaseModel):
    name: str = Field(min_length=1)
    text: str = Field(min_length=1)
    document_id: str | None = None


@indexingTypedRouter.get("/schema", response_model=OntologySchemaView)
def get_indexing_typed_schema() -> OntologySchemaView:
    return OntologySchemaView.model_validate(HEAVY_REFINED_ONTOLOGY.as_dict())


@indexingTypedRouter.post("/index", response_model=TypedIndexingResult)
def index_document_with_types(
        request: TypedIndexRequest,
        indexer: TwoStepTypedIndexer = Depends(get_indexing_typed_two_step_indexer)
) -> TypedIndexingResult:
    return indexer.index_document(
        name=request.name,
        text=request.text,
        document_id=request.document_id,
    )


@indexingTypedRouter.get(
    "/documents/{document_id}/status",
    response_model=LightRagDocumentStatus | None,
)
def get_indexing_typed_document_status(
        document_id: str,
        storage: LightRagStorage = Depends(get_light_rag_storage),
) -> LightRagDocumentStatus | None:
    return storage.get_document_status(document_id)


class TypedRetrieveRequest(HippoRag2RetrieveRequest):
    enable_typed_query: bool = True


class TypedLightRagRetrieveRequest(LightRagRetrieveRequest):
    enable_typed_query: bool = True


@indexingTypedRouter.post(
    "/lightRag/retrieve", response_model=LightRagRetrieval
)
def retrieve_light_rag_with_types(
        request: TypedLightRagRetrieveRequest,
) -> LightRagRetrieval:
    retriever = get_indexing_typed_light_rag_retriever(
        request.enable_typed_query
    )
    return retriever.retrieve(
        question=request.question,
        mode=request.mode,
        top_k=request.top_k,
        top_k_chunks=request.top_k_chunks,
        max_context_characters=request.max_context_characters,
        enable_rerank=request.enable_rerank,
        use_specificity_weighting=request.use_specificity_weighting,
        min_vector_score=request.min_vector_score,
    )


@indexingTypedRouter.post("/retrieve", response_model=HippoRag2Retrieval)
def retrieve_with_typed_facts(
        request: TypedRetrieveRequest,
) -> HippoRag2Retrieval:
    retriever = get_indexing_typed_retriever(request.enable_typed_query)
    return retriever.retrieve(
        question=request.question,
        top_k_entities=request.top_k_entities,
        top_k_chunks=request.top_k_chunks,
        max_context_characters=request.max_context_characters,
        enable_rerank=request.enable_rerank,
        enable_triple_filter=request.enable_triple_filter,
        overrides=request.to_overrides(),
    )


@indexingTypedRouter.post("/prior/retrieve", response_model=LightRagRetrieval)
def retrieve_light_rag_context(
        request: LightRagRetrieveRequest,
        priorPredicter: PromptOntologyPathPrior = Depends(getPromptOntologyPathPrior),
        typePreictor: PromptQuestionTypePredictor = Depends(getPromptQuestionTypePredictor),
) -> LightRagRetrieval:
    retriever: LightRagTypedRetriever = get_indexing_typed_light_rag_retriever(True)
    questionType: QuestionTypePrediction = typePreictor.predict(question=request.question)
    priorPrediction: OntologyPathPrior = priorPredicter.predict(question=request.question,
                                                                questionTypePrediction=questionType)

    return retriever.retrieve_with_prior(
        question=request.question,
        mode=request.mode,
        top_k=request.top_k,
        top_k_chunks=request.top_k_chunks,
        max_context_characters=request.max_context_characters,
        enable_rerank=request.enable_rerank,
        use_specificity_weighting=request.use_specificity_weighting,
        priorPrediction=priorPrediction,
        min_vector_score=request.min_vector_score,
    )


class HippoRag2PriorRetrieveRequest(HippoRag2RetrieveRequest):
    prior_restart_weight: float = Field(default=0.1, ge=0.0, le=1.0)


@indexingTypedRouter.post(
    "/prior/hipporag2/retrieve", response_model=HippoRag2PriorRetrieval
)
def retrieve_HippoRAG2_prior_context(
        request: HippoRag2PriorRetrieveRequest,
        prior_predictor: PromptOntologyPathPrior = Depends(getPromptOntologyPathPrior),
        type_predictor: PromptQuestionTypePredictor = Depends(
            getPromptQuestionTypePredictor
        ),
) -> HippoRag2PriorRetrieval:
    retriever: HippoRag2PriorRetriever = get_indexing_typed_prior_retriever(True)
    question_type: QuestionTypePrediction = type_predictor.predict(
        question=request.question
    )
    prior_prediction: OntologyPathPrior = prior_predictor.predict(
        question=request.question,
        questionTypePrediction=question_type,
    )
    return retriever.retrieve_with_prior(
        question=request.question,
        prior_prediction=prior_prediction,
        top_k_entities=request.top_k_entities,
        top_k_chunks=request.top_k_chunks,
        max_context_characters=request.max_context_characters,
        enable_rerank=request.enable_rerank,
        enable_triple_filter=request.enable_triple_filter,
        overrides=request.to_overrides(),
        prior_restart_weight=request.prior_restart_weight,
    )


class HippoRag2SignatureWeightRetrieveRequest(TypedRetrieveRequest):
    """HippoRAG 2 mit ontologiegefuehrten Kantengewichten.

    `question_type` und `answer_type` sind Uebersteuerungen: gesetzt, sparen
    sie den jeweiligen LLM-Aufruf. Fuer eine Obergrenzenzelle laesst sich so
    HotpotQAs Goldlabel einsetzen, ohne den Retriever zu aendern.
    """

    signature_weights: SignatureWeightSettings = Field(
        default_factory=SignatureWeightSettings
    )
    question_type: str | None = None
    answer_type: str | None = None


@indexingTypedRouter.post(
    "/signatureWeights/hippoRag2/retrieve",
    response_model=HippoRag2SignatureWeightRetrieval,
)
def retrieve_hippo_rag_2_with_signature_weights(
        request: HippoRag2SignatureWeightRetrieveRequest,
        type_predictor: PromptQuestionTypePredictor = Depends(
            getPromptQuestionTypePredictor
        ),
) -> HippoRag2SignatureWeightRetrieval:
    retriever = get_signature_weight_retriever(
        request.enable_typed_query, request.signature_weights
    )
    settings = request.signature_weights
    question_type = request.question_type
    hint = AnswerTypeHint()
    if request.answer_type:
        resolved = HEAVY_REFINED_ONTOLOGY.resolve_class(
            request.answer_type, use_fallback=False
        )
        if not resolved or resolved == HEAVY_REFINED_ONTOLOGY.class_fallback:
            raise HTTPException(
                status_code=422,
                detail=f"Unknown answer_type: {request.answer_type}",
            )
        hint = AnswerTypeHint(
            answer_form="typed_entity", target_type=resolved, status="predicted"
        )
    # Die Kontrollzelle darf nicht nur rechnerisch, sondern auch im Aufwand
    # identisch zum nativen Lauf sein - im Modus `off` faellt deshalb auch die
    # Vorhersage weg.
    if settings.mode != "off":
        if question_type is None:
            question_type = type_predictor.predict(
                question=request.question
            ).question_type
        if hint.status != "predicted":
            hint = run_answer_type_prediction(
                get_answer_type_predictor(), request.question
            ).hint
    return retriever.retrieve_with_signature_weights(
        question=request.question,
        question_type=question_type or UNCLEAR,
        answer_type_hint=hint,
        top_k_entities=request.top_k_entities,
        top_k_chunks=request.top_k_chunks,
        max_context_characters=request.max_context_characters,
        enable_rerank=request.enable_rerank,
        enable_triple_filter=request.enable_triple_filter,
        overrides=request.to_overrides(),
        weight_settings=settings,
    )


class AnswerTypeLightRagRetrieveRequest(TypedLightRagRetrieveRequest):
    answer_type: AnswerTypeSelectionSettings = Field(
        default_factory=AnswerTypeSelectionSettings
    )


class LightRagUnifiedRetrieveRequest(AnswerTypeLightRagRetrieveRequest):
    ontology: OntologyKey = "refined"
    mode: Literal["mix"] = "mix"
    enable_prior: bool = True
    enable_ontology_channel: bool = True
    timeout_seconds: float = Field(default=150.0, gt=0.0, le=600.0)


async def _light_rag_unified_factory():
    return get_light_rag_unified_retriever


@indexingTypedRouter.post(
    "/unified/lightRag/retrieve", response_model=LightRagUnifiedRetrieval,
)
async def retrieve_light_rag_unified(
    request: LightRagUnifiedRetrieveRequest,
    http_request: Request,
    retriever_factory=Depends(_light_rag_unified_factory),
) -> LightRagUnifiedRetrieval:
    return await run_retrieval(
        http_request, "lightrag_unified", request.timeout_seconds,
        partial(_retrieve_light_rag_unified, retriever_factory, request),
    )


def _retrieve_light_rag_unified(retriever_factory, request):
    with phase("initialization"):
        retriever = retriever_factory(ontology=get_ontology(request.ontology))
    parameters = request.model_dump(exclude={"timeout_seconds", "answer_type", "ontology"})
    return retriever.retrieve(**parameters, answer_type_settings=request.answer_type)


class AnswerTypeHippoRag2RetrieveRequest(TypedRetrieveRequest):
    answer_type: AnswerTypeSelectionSettings = Field(
        default_factory=AnswerTypeSelectionSettings
    )


class AnswerTypeQasaRetrieveRequest(QasaRetrieveRequest):
    answer_type: AnswerTypeSelectionSettings = Field(
        default_factory=AnswerTypeSelectionSettings
    )


@indexingTypedRouter.post(
    "/answerType/lightRag/retrieve",
    response_model=LightRagAnswerTypeRetrieval,
)
def retrieve_light_rag_with_answer_type(
    request: AnswerTypeLightRagRetrieveRequest,
) -> LightRagAnswerTypeRetrieval:
    retriever = get_answer_type_light_rag_retriever(
        request.enable_typed_query
    )
    return retriever.retrieve(
        question=request.question,
        mode=request.mode,
        top_k=request.top_k,
        top_k_chunks=request.top_k_chunks,
        max_context_characters=request.max_context_characters,
        enable_rerank=request.enable_rerank,
        use_specificity_weighting=request.use_specificity_weighting,
        answer_type_settings=request.answer_type,
        min_vector_score=request.min_vector_score,
    )


@indexingTypedRouter.post(
    "/answerType/hippoRag2/retrieve",
    response_model=HippoRag2AnswerTypeRetrieval,
)
def retrieve_hippo_rag_2_with_answer_type(
    request: AnswerTypeHippoRag2RetrieveRequest,
) -> HippoRag2AnswerTypeRetrieval:
    retriever = get_answer_type_hippo_rag_2_retriever(
        request.enable_typed_query
    )
    return retriever.retrieve(
        question=request.question,
        top_k_entities=request.top_k_entities,
        top_k_chunks=request.top_k_chunks,
        max_context_characters=request.max_context_characters,
        enable_rerank=request.enable_rerank,
        enable_triple_filter=request.enable_triple_filter,
        overrides=request.to_overrides(),
        answer_type_settings=request.answer_type,
    )


@indexingTypedRouter.post(
    "/answerType/qasa/retrieve",
    response_model=QasaAnswerTypeRetrieval,
)
def retrieve_qasa_with_answer_type(
    request: AnswerTypeQasaRetrieveRequest,
) -> QasaAnswerTypeRetrieval:
    retriever = get_answer_type_qasa_retriever()
    return retriever.retrieve(
        question=request.question,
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
        answer_type_settings=request.answer_type,
    )


class HippoRag2UnifiedRetrieveRequest(TypedRetrieveRequest):
    """HippoRAG 2 mit Ontologiesteuerung vor, waehrend und nach dem Walk.

    Die drei Stufen sind einzeln abschaltbar: `prior_restart_weight = 0`,
    `signature_weights.mode = "off"` und `answer_type.enabled = false` sind je
    ein exakter No-op, alle drei zusammen ergeben `/indexingTyped/retrieve`.
    Nur so laesst sich ein Effekt der Kombination einer Stufe zuordnen.

    `question_type` und `answer_type_override` sparen den jeweiligen
    LLM-Aufruf; mit HotpotQAs Goldlabel ergibt das die Obergrenzenzelle ohne
    Praediktorfehler.
    """

    ontology: OntologyKey = "refined"
    prior_restart_weight: float = Field(default=0.1, ge=0.0, le=1.0)
    signature_weights: SignatureWeightSettings = Field(
        default_factory=SignatureWeightSettings
    )
    answer_type: AnswerTypeSelectionSettings = Field(
        default_factory=AnswerTypeSelectionSettings
    )
    question_type: str | None = None
    answer_type_override: str | None = None


def _unified_prior_predictor(
    request: HippoRag2UnifiedRetrieveRequest,
) -> PromptOntologyPathPrior:
    return PromptOntologyPathPrior(
        create_light_rag_chat_client(), ontology=get_ontology(request.ontology)
    )


@indexingTypedRouter.post(
    "/unified/hippoRag2/retrieve",
    response_model=HippoRag2UnifiedRetrieval,
)
def retrieve_hippo_rag_2_unified(
        request: HippoRag2UnifiedRetrieveRequest,
        prior_predictor: PromptOntologyPathPrior = Depends(
            _unified_prior_predictor
        ),
        type_predictor: PromptQuestionTypePredictor = Depends(
            getPromptQuestionTypePredictor
        ),
) -> HippoRag2UnifiedRetrieval:
    ontology = get_ontology(request.ontology)
    retriever = get_unified_ontology_retriever(
        request.enable_typed_query, request.signature_weights, ontology=ontology
    )
    prior_active = request.prior_restart_weight > 0.0
    weights_active = request.signature_weights.mode != "off"
    gate_active = request.answer_type.enabled

    # Jede Vorhersage nur, wenn eine aktive Stufe sie braucht - eine
    # abgeschaltete Stufe darf auch im Aufwand nichts kosten.
    type_prediction: QuestionTypePrediction | None = None
    if request.question_type is not None:
        type_prediction = QuestionTypePrediction(
            question_type=request.question_type
        )
    elif prior_active or weights_active:
        type_prediction = type_predictor.predict(question=request.question)
    if type_prediction is None:
        type_prediction = QuestionTypePrediction(question_type=UNCLEAR)

    hint = AnswerTypeHint()
    if request.answer_type_override:
        resolved = ontology.resolve_class(
            request.answer_type_override, use_fallback=False
        )
        if not resolved or resolved == ontology.class_fallback:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Unknown answer_type_override: "
                    f"{request.answer_type_override}"
                ),
            )
        hint = AnswerTypeHint(
            answer_form="typed_entity", target_type=resolved, status="predicted"
        )
    # Ein Aufruf fuer beide Stufen, die den Antworttyp brauchen.
    answer_type_prediction = empty_prediction(hint)
    if hint.status != "predicted" and (weights_active or gate_active):
        answer_type_prediction = run_answer_type_prediction(
            get_answer_type_predictor(ontology), request.question
        )

    prior_prediction = OntologyPathPrior(
        question_type=type_prediction.question_type,
        question=request.question,
    )
    if prior_active:
        prior_prediction = prior_predictor.predict(
            question=request.question,
            questionTypePrediction=type_prediction,
        )

    return retriever.retrieve(
        question=request.question,
        prior_prediction=prior_prediction,
        question_type=type_prediction.question_type,
        answer_type_prediction=answer_type_prediction,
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
