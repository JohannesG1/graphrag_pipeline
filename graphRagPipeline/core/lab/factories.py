from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from hippoRag2Retrieval.graph_cache import clear_ppr_graph
from hippoRag2Retrieval.retrieval import HippoRag2Retriever
from hippoRagRetrieval.retrieval import HippoRagRetriever
from lightRag.models import QueryKeywords
from lightRag.retrieval import LightRagRetriever
from pathRagRetrieval.retrieval import PathRagRetriever
from qasaRetrieval.retrieval import QasaRetriever

from .graph_reader import SnapshotGraphReader, SnapshotQasaGraphReader
from .snapshot import GraphSnapshot
from .storage import SnapshotLightRagStorage


class QueryEmbeddingService(Protocol):
    def batch_encode_queries(self, queries: list[str]) -> list[list[float]]: ...


class StaticQueryAnalyzer:
    """`QueryAnalyzer` aus einer vorgegebenen Tabelle statt aus dem LLM.

    LightRAG, HippoRAG 1 und PathRAG brauchen je Frage eine
    Keyword-Extraktion. Solange das Fragenset feststeht, ist deren Ergebnis
    eine Konstante - im Prüfstand wird es deshalb einmal aufgezeichnet und
    danach nachgeschlagen. Eine unbekannte Frage ist ein Fehler und kein
    stiller Rueckfall: sonst misst der Lauf eine leere Keywordliste statt
    einer Aenderung am Retrieval.
    """

    def __init__(self, keywords_by_question: dict[str, QueryKeywords]) -> None:
        self._keywords = dict(keywords_by_question)

    def analyze(self, question: str) -> QueryKeywords:
        keywords = self._keywords.get(question)
        if keywords is None:
            raise KeyError(
                f"no recorded keywords for question {question!r} - record them "
                "first instead of measuring against an empty keyword list"
            )
        return keywords.model_copy(deep=True)


@dataclass
class SnapshotBackend:
    """Storage und GraphReader eines Snapshots, gemeinsam fuer alle Retriever.

    Zwei Reader, weil zwei Protokolle: `graph_reader` bedient HippoRAG 1/2 und
    PathRAG, `qasa_graph_reader` das QASA-Backend mit seiner eigenen
    Frontier-Expansion.
    """

    snapshot: GraphSnapshot
    storage: SnapshotLightRagStorage
    graph_reader: SnapshotGraphReader
    qasa_graph_reader: SnapshotQasaGraphReader


def open_snapshot(
    snapshot: GraphSnapshot, *, score_convention: str | None = None
) -> SnapshotBackend:
    """Baut Storage und Reader und leert den prozessweiten PPR-Cache.

    Der Cache in `hippoRag2Retrieval.graph_cache` schluesselt nur auf die
    Anzahl Kanten, Anzahl Chunkquellen und das Passagen-Kantengewicht. Zwei
    verschiedene Snapshots mit denselben drei Zahlen bekaemen sonst denselben
    Graphen - beim Wechsel zwischen Ablationszellen ein Fehler, der als
    Nullbefund aussieht.
    """
    clear_ppr_graph()
    return SnapshotBackend(
        snapshot=snapshot,
        storage=SnapshotLightRagStorage(
            snapshot, score_convention=score_convention
        ),
        graph_reader=SnapshotGraphReader(snapshot),
        qasa_graph_reader=SnapshotQasaGraphReader(snapshot),
    )


def build_hippo_rag_2(
    backend: SnapshotBackend,
    embedder: QueryEmbeddingService,
    **overrides,
) -> HippoRag2Retriever:
    """HippoRAG 2 ohne Tripelfilter und ohne Reranker: null LLM-Aufrufe.

    Das ist die schnellste vollstaendig deterministische Zelle des
    Prüfstands - genau die Konfiguration, in der die offenen Sweeps
    (`passage_node_weight`, `top_k_seed_passages`, `linking_top_k`,
    `relation_edge_weight_mode`) gemessen werden koennen.
    """
    return HippoRag2Retriever(
        storage=backend.storage,
        graph_reader=backend.graph_reader,
        embedder=embedder,
        **overrides,
    )


def build_light_rag(
    backend: SnapshotBackend,
    embedder: QueryEmbeddingService,
    query_analyzer,
    **overrides,
) -> LightRagRetriever:
    return LightRagRetriever(
        storage=backend.storage,
        query_analyzer=query_analyzer,
        embedder=embedder,
        **overrides,
    )


def build_hippo_rag_1(
    backend: SnapshotBackend,
    embedder: QueryEmbeddingService,
    query_analyzer,
    **overrides,
) -> HippoRagRetriever:
    return HippoRagRetriever(
        storage=backend.storage,
        graph_reader=backend.graph_reader,
        query_analyzer=query_analyzer,
        embedder=embedder,
        **overrides,
    )


def build_path_rag(
    backend: SnapshotBackend,
    embedder: QueryEmbeddingService,
    query_analyzer,
    **overrides,
) -> PathRagRetriever:
    return PathRagRetriever(
        storage=backend.storage,
        graph_reader=backend.graph_reader,
        query_analyzer=query_analyzer,
        embedder=embedder,
        **overrides,
    )


def build_qasa(
    backend: SnapshotBackend,
    embedder: QueryEmbeddingService,
    entity_extractor,
    **overrides,
) -> QasaRetriever:
    return QasaRetriever(
        storage=backend.storage,
        graph_reader=backend.qasa_graph_reader,
        entity_extractor=entity_extractor,
        embedder=embedder,
        **overrides,
    )
