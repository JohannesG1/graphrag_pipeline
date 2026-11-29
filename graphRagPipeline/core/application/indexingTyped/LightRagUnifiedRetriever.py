from __future__ import annotations

import logging
from dataclasses import dataclass, replace

from pydantic import Field

from Indexing_onthologie.ontology import HardcodedOntology
from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY
from lightRag.llm import create_light_rag_chat_client

from lightRag.models import LightRagPriorDiagnostics, LightRagRetrieval
from lightRag.retrieval import (
    LightRagContextBlocks,
    LightRagRetriever,
    _QueryAnalysis,
    _RankedGraph,
    _validate_retrieval_request,
)
from lightRagOgrRetrieval.retrieval import LightRagOgrRetriever
from lightragOntPriorRetrieval import (
    UNCLEAR,
    OntologyPathPrior,
    PromptOntologyPathPrior,
    PromptQuestionTypePredictor,
)
from lightragOntPriorRetrieval.questionTypePredictor import getPromptQuestionTypePredictor
from ontologyRetrieval.gate import AssertionGate
from ontologyRetrieval.models import OntologyChannelDiagnostics
from ontologyRetrieval.storage import OntologyRetrievalStore, get_ontology_retrieval_store
from utils.retrieval_budget import RetrievalTimeout, check_budget, phase

from .AnswerTypeRetrievers import LightRagAnswerTypeRetriever, _predict
from .LightRagTypedRetriever import LightRagTypedRetriever, get_indexing_typed_light_rag_retriever
from .answer_type import AnswerTypePredictor, get_answer_type_predictor
from .models import AnswerTypeSelectionSettings, LightRagAnswerTypeRetrieval


logger = logging.getLogger(__name__)


class LightRagUnifiedRetrieval(LightRagAnswerTypeRetrieval):
    ontology: OntologyChannelDiagnostics = Field(default_factory=OntologyChannelDiagnostics)


@dataclass
class LightRagUnifiedRetriever:
    """Typed search, path prior, gated OGR fusion and ATFA on one LightRAG index.

    Reranking runs once on the fused chunk pool before ATFA. ATFA only changes
    graph context; chunk identity, order and scores are already final.
    Request overrides are applied to copies so cached dependencies stay stable.
    """

    base: LightRagTypedRetriever
    ontology_store: OntologyRetrievalStore
    prior_predictor: PromptOntologyPathPrior
    question_type_predictor: PromptQuestionTypePredictor
    answer_type_predictor: AnswerTypePredictor

    def retrieve(
        self,
        question: str,
        mode: str = "mix",
        top_k: int = 40,
        top_k_chunks: int = 5,
        max_context_characters: int = 30_000,
        enable_rerank: bool = True,
        use_specificity_weighting: bool | None = None,
        min_vector_score: float | None = None,
        context_blocks: LightRagContextBlocks | None = None,
        enable_typed_query: bool = True,
        enable_prior: bool = True,
        enable_ontology_channel: bool = True,
        answer_type_settings: AnswerTypeSelectionSettings | None = None,
    ) -> LightRagUnifiedRetrieval:
        _validate_retrieval_request(question, mode, top_k, top_k_chunks)
        if mode != "mix":
            raise ValueError("Unified LightRAG requires mode='mix'")
        base = replace(
            self.base,
            enable_typed_query=enable_typed_query,
            min_vector_score=(
                self.base.min_vector_score if min_vector_score is None else min_vector_score
            ),
            context_blocks=context_blocks or self.base.context_blocks,
        )
        settings = answer_type_settings or AnswerTypeSelectionSettings()
        use_specificity = (
            base.use_specificity_weighting
            if use_specificity_weighting is None else use_specificity_weighting
        )
        analysis, graph, prior_diagnostics = self._analyze_and_rank_graph(
            base, question, mode, top_k, use_specificity, enable_prior,
        )
        check_budget()
        chunk_selector = LightRagOgrRetriever(
            **{name: getattr(base, name) for name in LightRagRetriever.__dataclass_fields__},
            ontology_store=self.ontology_store,
            enable_ontology_channel=enable_ontology_channel,
            ontology_version=base.ontology.version,
            gate=AssertionGate(allow_validation_fallback=False),
        )
        with phase("chunk_fusion_and_reranking"):
            context, ontology_diagnostics = chunk_selector.select_context(
                question, graph, analysis.embeddings["chunk"], top_k_chunks,
                max_context_characters, enable_rerank, mode,
            )
        selected = LightRagRetrieval(
            question=question, mode=mode, keywords=analysis.keywords,
            entities=graph.entities, relations=graph.relations,
            chunks=context.chunks, context=context.text, prior=prior_diagnostics,
        )
        check_budget()
        with phase("answer_type_context"):
            answer_prediction = _predict(self.answer_type_predictor, question, settings)
            processor = LightRagAnswerTypeRetriever(
                base=base, predictor=self.answer_type_predictor,
                typed_graph_reader=base.typed_graph_reader, ontology=base.ontology,
            )
            annotated = processor.apply_to_retrieval(
                selected, answer_prediction, settings, max_context_characters,
                base.context_blocks,
            )
        check_budget()
        return LightRagUnifiedRetrieval(
            **annotated.model_dump(), ontology=ontology_diagnostics,
        )

    def _analyze_and_rank_graph(
        self,
        base: LightRagTypedRetriever,
        question: str,
        mode: str,
        top_k: int,
        use_specificity: bool,
        enable_prior: bool,
    ) -> tuple[_QueryAnalysis, _RankedGraph, LightRagPriorDiagnostics | None]:
        """Analyse the query, then predict the prior and rank the graph, one after the other."""
        with phase("query_analysis"):
            analysis = base._analyze_query_and_create_embeddings(question, mode)
        check_budget()
        with phase("graph_retrieval"):
            prediction, prior_diagnostics = (
                self._predict_prior(question) if enable_prior else (None, None)
            )
            graph, prior_diagnostics = _rank_graph(
                base, prediction, prior_diagnostics, analysis, mode, top_k, use_specificity,
            )
        return analysis, graph, prior_diagnostics

    def _predict_prior(
        self, question: str,
    ) -> tuple[OntologyPathPrior | None, LightRagPriorDiagnostics | None]:
        """Run question type and path prior; any failure except a timeout disables the prior."""
        try:
            question_type = self.question_type_predictor.predict(question=question)
            prediction = self.prior_predictor.predict(
                question=question, questionTypePrediction=question_type,
            )
        except RetrievalTimeout:
            raise
        except Exception as error:
            logger.warning("LightRAG prior prediction failed: %s", error)
            return None, LightRagPriorDiagnostics(
                question_type=UNCLEAR,
                expansion_error=f"prior_prediction: {type(error).__name__}: {error}",
            )
        return prediction, None


def _rank_graph(
    base: LightRagTypedRetriever,
    prediction: OntologyPathPrior | None,
    prior_diagnostics: LightRagPriorDiagnostics | None,
    analysis: _QueryAnalysis,
    mode: str,
    top_k: int,
    use_specificity: bool,
) -> tuple[_RankedGraph, LightRagPriorDiagnostics | None]:
    if prediction is not None:
        return base._retrieve_with_prior(prediction, analysis, mode, top_k, use_specificity)
    graph = base._retrieve_expand_and_rank_graph(analysis, mode, top_k, use_specificity)
    return graph, prior_diagnostics


def get_light_rag_unified_retriever(
    ontology: HardcodedOntology = HEAVY_REFINED_ONTOLOGY,
) -> LightRagUnifiedRetriever:
    return LightRagUnifiedRetriever(
        base=get_indexing_typed_light_rag_retriever(True, ontology),
        ontology_store=get_ontology_retrieval_store(),
        prior_predictor=PromptOntologyPathPrior(
            create_light_rag_chat_client(), ontology=ontology
        ),
        question_type_predictor=getPromptQuestionTypePredictor(),
        answer_type_predictor=get_answer_type_predictor(ontology),
    )
