"""Unified LightRAG with query analysis and prior prediction running concurrently."""

from __future__ import annotations

import logging
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, fields

from Indexing_onthologie.ontology import HardcodedOntology
from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY
from lightRag.models import LightRagPriorDiagnostics, QueryKeywords
from lightRag.retrieval import _QueryAnalysis, _RankedGraph, _with_query_fallback
from lightragOntPriorRetrieval import OntologyPathPrior
from utils.retrieval_budget import RetrievalTimeout, check_budget, phase

from .LightRagTypedRetriever import LightRagTypedRetriever
from .LightRagUnifiedRetriever import (
    LightRagUnifiedRetriever,
    _rank_graph,
    get_light_rag_unified_retriever,
)
from .models import TypedQueryTerms


logger = logging.getLogger(__name__)


@dataclass
class LightRagParallelUnifiedRetriever(LightRagUnifiedRetriever):
    """Unified LightRAG whose three independent LLM strands start at once.

    Keyword analysis, typed query analysis and the chain question type -> path
    prior share no inputs; the graph search is the first step that needs both
    the query analysis and the prior. Each strand runs in its own copy of the
    request context, so the retrieval budget bounds every LLM call, unlike the
    worker threads of the sequential typed analysis. Query embeddings are
    created as soon as both analyses are back, while the prior chain may still
    run. Graph ranking, chunk fusion, reranking and answer-type selection are
    inherited unchanged.
    """

    def _analyze_and_rank_graph(
        self,
        base: LightRagTypedRetriever,
        question: str,
        mode: str,
        top_k: int,
        use_specificity: bool,
        enable_prior: bool,
    ) -> tuple[_QueryAnalysis, _RankedGraph, LightRagPriorDiagnostics | None]:
        with phase("query_analysis_and_prior"):
            analysis, prediction, prior_diagnostics = self._analyze_and_predict(
                base, question, mode, enable_prior,
            )
        check_budget()
        with phase("graph_retrieval"):
            graph, prior_diagnostics = _rank_graph(
                base, prediction, prior_diagnostics, analysis, mode, top_k, use_specificity,
            )
        return analysis, graph, prior_diagnostics

    def _analyze_and_predict(
        self,
        base: LightRagTypedRetriever,
        question: str,
        mode: str,
        enable_prior: bool,
    ) -> tuple[_QueryAnalysis, OntologyPathPrior | None, LightRagPriorDiagnostics | None]:
        executor = ThreadPoolExecutor(max_workers=3, thread_name_prefix="lightrag_parallel")
        try:
            keywords_future = _submit(executor, base.query_analyzer.analyze, question)
            typed_future = (
                _submit(executor, _analyze_typed, base, question)
                if base.enable_typed_query else None
            )
            prior_future = (
                _submit(executor, self._predict_prior, question) if enable_prior else None
            )
            keywords = keywords_future.result()
            typed_terms = _typed_terms(typed_future)
            analysis = _query_analysis(base, question, mode, keywords, typed_terms)
            prediction, prior_diagnostics = (
                prior_future.result() if prior_future is not None else (None, None)
            )
        finally:
            # Nach einem Fehler nicht auf die übrigen Stränge warten, ihre Ergebnisse verfallen.
            executor.shutdown(wait=False, cancel_futures=True)
        return analysis, prediction, prior_diagnostics


def _submit(executor: ThreadPoolExecutor, function, *args) -> Future:
    # Eine eigene Kontextkopie je Strang, weil ein Context nicht in zwei Threads zugleich laufen darf.
    return executor.submit(copy_context().run, function, *args)


def _analyze_typed(base: LightRagTypedRetriever, question: str) -> TypedQueryTerms:
    return base.typed_query_analyzer.analyze(question)


def _typed_terms(future: Future | None) -> TypedQueryTerms | None:
    """Mirror the sequential fallback: a failed typed analysis keeps format-only embeddings."""
    if future is None:
        return None
    try:
        return future.result()
    except RetrievalTimeout:
        raise
    except Exception as error:
        logger.warning(
            "Typed query analysis failed; using format-only embeddings: %s", error,
        )
        return TypedQueryTerms()


def _query_analysis(
    base: LightRagTypedRetriever,
    question: str,
    mode: str,
    keywords: QueryKeywords,
    typed_terms: TypedQueryTerms | None,
) -> _QueryAnalysis:
    """Build the embeddings exactly as `LightRagTypedRetriever` does for both typed settings."""
    keywords = _with_query_fallback(keywords, question)
    if typed_terms is None:
        embeddings = base._query_embeddings(question, keywords, mode)
    else:
        embeddings = base._typed_query_embeddings(question, keywords, mode, typed_terms)
    return _QueryAnalysis(keywords=keywords, embeddings=embeddings)


def get_light_rag_parallel_unified_retriever(
    ontology: HardcodedOntology = HEAVY_REFINED_ONTOLOGY,
) -> LightRagParallelUnifiedRetriever:
    sequential = get_light_rag_unified_retriever(ontology)
    return LightRagParallelUnifiedRetriever(
        **{item.name: getattr(sequential, item.name) for item in fields(sequential)}
    )
