"""Individually measurable LightRAG extensions bound to the ERP ontology."""

from dataclasses import replace
from functools import lru_cache

from indexingTyped.AnswerTypeRetrievers import LightRagAnswerTypeRetriever
from indexingTyped.LightRagTypedRetriever import LightRagTypedRetriever
from indexingTyped.query_analysis import PromptTypedQueryAnalyzer
from lightRag.llm import create_light_rag_chat_client
from lightRag.retrieval import LightRagRetriever, get_light_rag_retriever
from lightRagOgrRetrieval.retrieval import LightRagOgrRetriever
from ontologyRetrieval.gate import AssertionGate

from .ontology_erp_medium import ERP_MEDIUM_ONTOLOGY
from .retrieval import (
    get_erp_answer_type_predictor,
    get_erp_ontology_retrieval_store,
    get_erp_typed_graph_reader,
)


def _native_fields():
    base = get_light_rag_retriever()
    return {name: getattr(base, name) for name in LightRagRetriever.__dataclass_fields__}


@lru_cache(maxsize=2)
def get_erp_typed_light_rag_retriever(enable_typed_query=True):
    return LightRagTypedRetriever(
        **_native_fields(),
        enable_typed_query=enable_typed_query,
        typed_query_analyzer=(
            PromptTypedQueryAnalyzer(create_light_rag_chat_client(), ontology=ERP_MEDIUM_ONTOLOGY)
            if enable_typed_query else None
        ),
        ontology=ERP_MEDIUM_ONTOLOGY,
    )


@lru_cache(maxsize=1)
def get_erp_prior_light_rag_retriever():
    return replace(
        get_erp_typed_light_rag_retriever(False),
        typed_graph_reader=get_erp_typed_graph_reader(),
    )


@lru_cache(maxsize=1)
def get_erp_answer_type_light_rag_retriever():
    return LightRagAnswerTypeRetriever(
        base=get_erp_typed_light_rag_retriever(False),
        predictor=get_erp_answer_type_predictor(),
        typed_graph_reader=get_erp_typed_graph_reader(),
        ontology=ERP_MEDIUM_ONTOLOGY,
    )


@lru_cache(maxsize=1)
def get_erp_evidence_fusion_light_rag_retriever():
    return LightRagOgrRetriever(
        **_native_fields(),
        ontology_store=get_erp_ontology_retrieval_store(),
        ontology_version=ERP_MEDIUM_ONTOLOGY.version,
        gate=AssertionGate(allow_validation_fallback=False),
    )
