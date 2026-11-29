"""Isolated ERP LightRAG endpoints sharing the native text/table Top-k."""

import logging
from dataclasses import replace
from functools import partial
from typing import Literal

from fastapi import APIRouter, Depends, Request
from pydantic import ConfigDict, Field

from indexingTyped.AnswerTypeRetrievers import _predict
from indexingTyped.models import AnswerTypeSelectionSettings
from lightRag.api import LightRagRetrieveRequest
from lightRag.models import LightRagPriorDiagnostics
from lightragOntPriorRetrieval import UNCLEAR, QuestionTypePrediction
from lightragOntPriorRetrieval.questionTypePredictor import getPromptQuestionTypePredictor
from utils.retrieval_budget import RetrievalTimeout, phase
from utils.retrieval_http import run_retrieval

from .light_rag_retrieval import (
    get_erp_answer_type_light_rag_retriever,
    get_erp_evidence_fusion_light_rag_retriever,
    get_erp_prior_light_rag_retriever,
    get_erp_typed_light_rag_retriever,
)
from .retrieval import get_erp_prior_predictor
from .table_retrieval import (
    ErpLightRagAnswerTypeRetrieval,
    ErpLightRagEvidenceFusionRetrieval,
    ErpLightRagRetrieval,
    attach_tables,
)
from .table_storage import ErpTableStore, get_erp_table_store


logger = logging.getLogger(__name__)
erpLightRagVariantsRouter = APIRouter()


class ErpLightRagVariantRequest(LightRagRetrieveRequest):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["mix"] = "mix"
    top_k_table_chunks: Literal[0] = 0
    timeout_seconds: float = Field(default=240.0, gt=0.0, le=600.0)

    def native_parameters(self):
        return {name: getattr(self, name) for name in LightRagRetrieveRequest.model_fields
                if name not in {"min_vector_score", "context_blocks"}}


class ErpTypedLightRagRetrieveRequest(ErpLightRagVariantRequest):
    enable_typed_query: bool = True


class ErpAnswerTypeLightRagRetrieveRequest(ErpLightRagVariantRequest):
    answer_type: AnswerTypeSelectionSettings = Field(default_factory=AnswerTypeSelectionSettings)


class ErpPriorLightRagRetrieveRequest(ErpLightRagVariantRequest):
    enable_prior: bool = True
    question_type: Literal["bridge", "comparison", "unclear"] | None = None


class ErpEvidenceFusionLightRagRetrieveRequest(ErpLightRagVariantRequest):
    enable_ontology_channel: bool = True


def _configured(retriever, request):
    return replace(retriever, min_vector_score=request.min_vector_score, context_blocks=request.context_blocks)


def _with_tables(result, response_type, retriever, request, table_store):
    return attach_tables(
        result, response_type, table_store,
        retriever.storage, retriever.embedder, 0, request.max_context_characters,
    )


@erpLightRagVariantsRouter.post("/typed/lightRag/retrieve", response_model=ErpLightRagRetrieval)
async def retrieve_erp_typed_light_rag(
    request: ErpTypedLightRagRetrieveRequest,
    http_request: Request,
    table_store: ErpTableStore = Depends(get_erp_table_store),
) -> ErpLightRagRetrieval:
    return await run_retrieval(
        http_request, "erp_lightrag_typed", request.timeout_seconds,
        partial(_retrieve_typed, request, table_store),
    )


def _retrieve_typed(request, table_store):
    with phase("initialization"):
        retriever = _configured(get_erp_typed_light_rag_retriever(request.enable_typed_query), request)
    result = retriever.retrieve(**request.native_parameters())
    return _with_tables(result, ErpLightRagRetrieval, retriever, request, table_store)


@erpLightRagVariantsRouter.post("/answerType/lightRag/retrieve", response_model=ErpLightRagAnswerTypeRetrieval)
async def retrieve_erp_answer_type_light_rag(
    request: ErpAnswerTypeLightRagRetrieveRequest,
    http_request: Request,
    table_store: ErpTableStore = Depends(get_erp_table_store),
) -> ErpLightRagAnswerTypeRetrieval:
    return await run_retrieval(
        http_request, "erp_lightrag_answer_type", request.timeout_seconds,
        partial(_retrieve_answer_type, request, table_store),
    )


def _retrieve_answer_type(request, table_store):
    with phase("initialization"):
        processor = get_erp_answer_type_light_rag_retriever()
        base = _configured(processor.base, request)
    selected = base.retrieve(**request.native_parameters())
    with phase("answer_type_context"):
        prediction = _predict(processor.predictor, request.question, request.answer_type)
        result = processor.apply_to_retrieval(
            selected, prediction, request.answer_type, request.max_context_characters, request.context_blocks,
        )
    return _with_tables(result, ErpLightRagAnswerTypeRetrieval, base, request, table_store)


@erpLightRagVariantsRouter.post("/prior/lightRag/retrieve", response_model=ErpLightRagRetrieval)
async def retrieve_erp_prior_light_rag(
    request: ErpPriorLightRagRetrieveRequest,
    http_request: Request,
    table_store: ErpTableStore = Depends(get_erp_table_store),
) -> ErpLightRagRetrieval:
    return await run_retrieval(
        http_request, "erp_lightrag_prior", request.timeout_seconds,
        partial(_retrieve_prior, request, table_store),
    )


def _retrieve_prior(request, table_store):
    with phase("initialization"):
        retriever = _configured(get_erp_prior_light_rag_retriever(), request)
    prediction, diagnostics = None, None
    if request.enable_prior:
        with phase("prior_prediction"):
            try:
                question_type = (
                    QuestionTypePrediction(question_type=request.question_type)
                    if request.question_type is not None
                    else getPromptQuestionTypePredictor().predict(question=request.question)
                )
                prediction = get_erp_prior_predictor().predict(
                    question=request.question, questionTypePrediction=question_type,
                )
            except RetrievalTimeout:
                raise
            except Exception as error:
                logger.warning("ERP LightRAG prior prediction failed: %s", error)
                diagnostics = LightRagPriorDiagnostics(
                    question_type=UNCLEAR,
                    expansion_error=f"prior_prediction: {type(error).__name__}: {error}",
                )
    if prediction is None:
        result = retriever.retrieve(**request.native_parameters())
        if diagnostics is not None:
            result = result.model_copy(update={"prior": diagnostics})
    else:
        result = retriever.retrieve_with_prior(priorPrediction=prediction, **request.native_parameters())
    return _with_tables(result, ErpLightRagRetrieval, retriever, request, table_store)


@erpLightRagVariantsRouter.post("/evidenceFusion/lightRag/retrieve", response_model=ErpLightRagEvidenceFusionRetrieval)
async def retrieve_erp_evidence_fusion_light_rag(
    request: ErpEvidenceFusionLightRagRetrieveRequest,
    http_request: Request,
    table_store: ErpTableStore = Depends(get_erp_table_store),
) -> ErpLightRagEvidenceFusionRetrieval:
    return await run_retrieval(
        http_request, "erp_lightrag_evidence_fusion", request.timeout_seconds,
        partial(_retrieve_evidence_fusion, request, table_store),
    )


def _retrieve_evidence_fusion(request, table_store):
    with phase("initialization"):
        retriever = replace(
            _configured(get_erp_evidence_fusion_light_rag_retriever(), request),
            enable_ontology_channel=request.enable_ontology_channel,
        )
    result = retriever.retrieve(**request.native_parameters())
    return _with_tables(result, ErpLightRagEvidenceFusionRetrieval, retriever, request, table_store)
