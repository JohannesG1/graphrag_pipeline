"""ERP-bound components for HippoRAG 2 and LightRAG retrieval."""

import threading
from functools import lru_cache

from db.DbConnection import getDbConnection
from indexingTyped.LightRagParallelUnifiedRetriever import get_light_rag_parallel_unified_retriever
from indexingTyped.LightRagUnifiedRetriever import get_light_rag_unified_retriever
from indexingTyped.UnifiedOntologyRetriever import (
    HippoRag2PriorSignatureRetriever,
    HippoRag2UnifiedRetriever,
)
from indexingTyped.HippoRag2TypedRetriever import HippoRag2PriorRetriever, HippoRag2TypedRetriever, _base_fields
from indexingTyped.AnswerTypeRetrievers import HippoRag2AnswerTypeRetriever
from indexingTyped.SignatureWeightRetriever import HippoRag2SignatureWeightRetriever
from indexingTyped.answer_type import PromptAnswerTypePredictor
from indexingTyped.graph_reader import Neo4jTypedGraphReader
from indexingTyped.signature_weights import SignatureWeightSettings
from hippoRag2Retrieval.retrieval import get_hippo_rag_2_retriever
from lightRag.llm import create_light_rag_chat_client
from lightragOntPriorRetrieval import PromptOntologyPathPrior
from ontologyRetrieval.storage import (
    Neo4jOntologyRetrievalStore,
    Neo4jOntologyRetrievalStoreFromEdges,
)

from .ontology_erp_medium import ERP_MEDIUM_ONTOLOGY


@lru_cache(maxsize=1)
def get_erp_typed_graph_reader():
    return Neo4jTypedGraphReader(getDbConnection(), ERP_MEDIUM_ONTOLOGY)


@lru_cache(maxsize=1)
def get_erp_prior_predictor():
    return PromptOntologyPathPrior(create_light_rag_chat_client(), ERP_MEDIUM_ONTOLOGY)


@lru_cache(maxsize=1)
def get_erp_answer_type_predictor():
    return PromptAnswerTypePredictor(create_light_rag_chat_client(), ERP_MEDIUM_ONTOLOGY)


class ErpOntologyRetrievalStore(Neo4jOntologyRetrievalStore):
    """Read assertion nodes and entity types from the No-T-Box ERP overlay."""

    def __init__(self, connection):
        super().__init__(connection)
        self._type_reader = Neo4jOntologyRetrievalStoreFromEdges(connection)

    def get_entity_types(self, ontology_version, entity_ids):
        return self._type_reader.get_entity_types(ontology_version, entity_ids)


@lru_cache(maxsize=1)
def get_erp_ontology_retrieval_store():
    return ErpOntologyRetrievalStore(getDbConnection())


_UNIFIED_RETRIEVERS = {}
_TYPED_RETRIEVERS = {}
_SIGNATURE_WEIGHT_RETRIEVERS = {}
_ANSWER_TYPE_RETRIEVERS = {}
_RETRIEVER_LOCK = threading.Lock()


def get_erp_typed_hippo_rag_2_retriever(enable_typed_query=True):
    with _RETRIEVER_LOCK:
        if enable_typed_query not in _TYPED_RETRIEVERS:
            _TYPED_RETRIEVERS[enable_typed_query] = HippoRag2TypedRetriever(
                **_base_fields(get_hippo_rag_2_retriever()),
                enable_typed_query=enable_typed_query,
            )
        return _TYPED_RETRIEVERS[enable_typed_query]


@lru_cache(maxsize=1)
def get_erp_prior_hippo_rag_2_retriever():
    return HippoRag2PriorRetriever(
        **_base_fields(get_hippo_rag_2_retriever()),
        enable_typed_query=False,
        typed_graph_reader=get_erp_typed_graph_reader(),
        ontology=ERP_MEDIUM_ONTOLOGY,
    )


def get_erp_signature_weight_retriever(enable_typed_query=False, weight_settings=None):
    settings = weight_settings or SignatureWeightSettings()
    key = (enable_typed_query, settings.cache_key())
    with _RETRIEVER_LOCK:
        if key not in _SIGNATURE_WEIGHT_RETRIEVERS:
            _SIGNATURE_WEIGHT_RETRIEVERS[key] = HippoRag2SignatureWeightRetriever(
                **_base_fields(get_hippo_rag_2_retriever()),
                enable_typed_query=enable_typed_query,
                typed_graph_reader=get_erp_typed_graph_reader(),
                ontology=ERP_MEDIUM_ONTOLOGY,
                weight_settings=settings,
            )
        return _SIGNATURE_WEIGHT_RETRIEVERS[key]


def get_erp_answer_type_hippo_rag_2_retriever(enable_typed_query=True):
    with _RETRIEVER_LOCK:
        if enable_typed_query not in _ANSWER_TYPE_RETRIEVERS:
            _ANSWER_TYPE_RETRIEVERS[enable_typed_query] = HippoRag2AnswerTypeRetriever(
                base=HippoRag2TypedRetriever(
                    **_base_fields(get_hippo_rag_2_retriever()),
                    enable_typed_query=enable_typed_query,
                ),
                predictor=get_erp_answer_type_predictor(),
                typed_graph_reader=get_erp_typed_graph_reader(),
                ontology=ERP_MEDIUM_ONTOLOGY,
            )
        return _ANSWER_TYPE_RETRIEVERS[enable_typed_query]


def get_erp_unified_retriever(enable_typed_query=True, weight_settings=None):
    settings = weight_settings or SignatureWeightSettings()
    key = (enable_typed_query, settings.cache_key())
    cached = _UNIFIED_RETRIEVERS.get(key)
    if cached is not None:
        return cached
    with _RETRIEVER_LOCK:
        if key not in _UNIFIED_RETRIEVERS:
            reader = get_erp_typed_graph_reader()
            base = HippoRag2PriorSignatureRetriever(
                **_base_fields(get_hippo_rag_2_retriever()),
                enable_typed_query=enable_typed_query,
                typed_graph_reader=reader,
                ontology=ERP_MEDIUM_ONTOLOGY,
                weight_settings=settings,
            )
            _UNIFIED_RETRIEVERS[key] = HippoRag2UnifiedRetriever(
                base=base, typed_graph_reader=reader,
                ontology=ERP_MEDIUM_ONTOLOGY,
            )
    return _UNIFIED_RETRIEVERS[key]


def get_erp_light_rag_unified_retriever():
    retriever = get_light_rag_unified_retriever(ERP_MEDIUM_ONTOLOGY)
    retriever.ontology_store = get_erp_ontology_retrieval_store()
    return retriever


def get_erp_light_rag_parallel_unified_retriever():
    retriever = get_light_rag_parallel_unified_retriever(ERP_MEDIUM_ONTOLOGY)
    retriever.ontology_store = get_erp_ontology_retrieval_store()
    return retriever
