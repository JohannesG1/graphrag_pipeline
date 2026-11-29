from __future__ import annotations

import os
import threading

import networkx as nx
import numpy as np
import scipy.sparse as sp

from hippoRagRetrieval.storage import HippoRagGraphReader


# Kantengewicht der Entity-Entity-Kanten im Walk. "mention_count" ist das
# gewachsene Verhalten (LightRAG schreibt die Zahl der Quellchunks als
# `r.weight`), "constant" das des Originals, das allen Fakt- und
# contains-Kanten Gewicht 1 gibt.
RELATION_EDGE_WEIGHT_MODES = ("mention_count", "constant")
DEFAULT_RELATION_EDGE_WEIGHT_MODE = "mention_count"

# Obergrenze der anfrageklassenweise gewichteten Matrizen. Jede kostet eine
# Kopie der Kantendaten, deshalb klein - und verdraengt wird in
# Einfuegereihenfolge, nicht nach Zugriff: ein Sweep faehrt die Zellen
# nacheinander, da nuetzt LRU nichts und kostet nur Buchfuehrung.
DEFAULT_MAX_WEIGHTED_MATRICES = int(
    os.getenv("HIPPORAG2_MAX_WEIGHTED_MATRICES", "8")
)


class PprMatrix:
    """Row-normalized transition matrix of the PPR graph, plus the lookups a
    personalized walk needs.

    `index_by_node` is the reason this exists in this shape: building the
    restart vector through it costs one assignment per seed, while networkx
    rebuilds it with a dict lookup per *graph node*.
    """

    def __init__(
        self,
        transition: sp.csr_array,
        nodelist: list[str],
        index_by_node: dict[str, int],
        dangling: np.ndarray,
    ) -> None:
        self.transition = transition
        self.nodelist = nodelist
        self.index_by_node = index_by_node
        self.dangling = dangling

    @property
    def order(self) -> int:
        return len(self.nodelist)


class PprGraph:
    """The networkx graph HippoRAG 2 walks, plus the set of passage nodes in
    it, built once and reused."""

    def __init__(
        self,
        graph: nx.Graph,
        passage_node_ids: frozenset[str],
        passage_edge_weight: float = 1.0,
        max_weighted_matrices: int = DEFAULT_MAX_WEIGHTED_MATRICES,
    ) -> None:
        self.graph = graph
        self.passage_node_ids = passage_node_ids
        self.passage_edge_weight = passage_edge_weight
        self._matrices: dict[str, PprMatrix] = {}
        self._weighted: dict[str, PprMatrix] = {}
        self._attachments: dict[str, object] = {}
        self._endpoints: tuple[np.ndarray, np.ndarray] | None = None
        self._base: tuple[sp.csr_array, list[str], dict[str, int]] | None = None
        self._matrix_lock = threading.Lock()
        # Eigener, reentranter Lock: eine Anlage darf beim Bauen weitere
        # Anlagen anfragen, und ueber den Matrixlock waere das ein Deadlock.
        self._attachment_lock = threading.RLock()
        self.max_weighted_matrices = max_weighted_matrices

    def matrix(
        self,
        relation_edge_weight_mode: str = DEFAULT_RELATION_EDGE_WEIGHT_MODE,
    ) -> PprMatrix:
        """The other half of the slowness the graph cache did not fix.

        Caching the networkx graph removed the per-request `add_edge` storm,
        but `nx.pagerank` delegates to `_pagerank_scipy`, which starts with
        `nodelist = list(G)` and `nx.to_scipy_sparse_array(G, ...)` followed by
        a row normalization - i.e. it walks every node and every edge again on
        *every* call, in Python, holding the GIL. On a full HotpotQA index that
        dominates the request, and concurrent benchmark workers serialize
        behind it. The matrix depends only on the cached graph, so it is built
        once too - one per Kantengewichtsmodus, damit ein Sweep beide Modi
        abwechselnd fahren kann, ohne den Graphen neu zu bauen.
        """
        if relation_edge_weight_mode not in RELATION_EDGE_WEIGHT_MODES:
            raise ValueError(
                "relation_edge_weight_mode must be one of "
                f"{RELATION_EDGE_WEIGHT_MODES}"
            )
        cached = self._matrices.get(relation_edge_weight_mode)
        if cached is not None:
            return cached
        with self._matrix_lock:
            if relation_edge_weight_mode not in self._matrices:
                self._matrices[relation_edge_weight_mode] = self._build_matrix(
                    relation_edge_weight_mode
                )
        return self._matrices[relation_edge_weight_mode]

    def nodelist(self) -> list[str]:
        """Knotenreihenfolge der Matrix - dieselbe fuer jeden Gewichtsmodus."""
        _, nodelist, _ = self._adjacency()
        return nodelist

    def nonzero_endpoints(self) -> tuple[np.ndarray, np.ndarray]:
        """Zeilen- und Spaltenindex jedes CSR-Nichtnulleintrags, einmal gebaut.

        Wer Kantengewichte anfragebezogen veraendern will, braucht die Zuordnung
        `Nichtnulleintrag -> Knotenpaar`. Sie haengt nur an der Struktur, nicht
        am Gewichtsmodus, und ist auf einem HotpotQA-Index sechsstellig - also
        genau einmal je Graph, nicht je Anfrage.
        """
        if self._endpoints is None:
            adjacency, _, _ = self._adjacency()
            rows = np.repeat(
                np.arange(adjacency.shape[0], dtype=np.int64),
                np.diff(adjacency.indptr),
            )
            self._endpoints = (rows, adjacency.indices.astype(np.int64))
        return self._endpoints

    def attachment(self, key: str, factory):
        """Ein Memo, das an der Lebensdauer *dieses* Graphen haengt.

        Die Gruppenzuordnung der Kanten wird aus der typisierten Ebene gebaut
        und ist so lange gueltig wie der Graph selbst. Sie hier abzulegen
        bindet ihre Invalidierung an `clear_ppr_graph()`, statt einen zweiten
        Cache mit eigenem Schluessel danebenzustellen.
        """
        cached = self._attachments.get(key)
        if cached is not None:
            return cached
        with self._attachment_lock:
            if key not in self._attachments:
                self._attachments[key] = factory()
        return self._attachments[key]

    def matrix_with_multipliers(
        self,
        relation_edge_weight_mode: str,
        cache_key: str,
        multipliers: np.ndarray,
    ) -> PprMatrix:
        """Wie `matrix`, aber mit einem Faktor je Nichtnulleintrag.

        `cache_key` benennt die Anfrageklasse, fuer die die Faktoren gelten -
        nicht die einzelne Anfrage. Ein signaturbasiertes Gewicht haengt nur an
        wenigen diskreten Groessen (Fragetyp, Antworttyp, Parameter), deshalb
        bleibt die Matrix cachebar; ein Gewicht aus einer LLM-Bewertung je
        Kante waere es nicht. Der Cache ist bewusst klein und verdraengt in
        Einfuegereihenfolge: jede Matrix kostet eine Kopie der Kantendaten.
        """
        if relation_edge_weight_mode not in RELATION_EDGE_WEIGHT_MODES:
            raise ValueError(
                "relation_edge_weight_mode must be one of "
                f"{RELATION_EDGE_WEIGHT_MODES}"
            )
        full_key = f"{relation_edge_weight_mode}|{cache_key}"
        cached = self._weighted.get(full_key)
        if cached is not None:
            return cached
        adjacency, nodelist, index_by_node = self._adjacency()
        if multipliers.shape[0] != adjacency.data.shape[0]:
            raise ValueError(
                "multipliers must have one value per graph edge entry "
                f"({adjacency.data.shape[0]}), got {multipliers.shape[0]}"
            )
        with self._matrix_lock:
            if full_key not in self._weighted:
                base = self._weighted_adjacency(relation_edge_weight_mode)
                weighted = sp.csr_array(
                    (
                        base.data * multipliers.astype(float),
                        base.indices.copy(),
                        base.indptr.copy(),
                    ),
                    shape=base.shape,
                )
                if len(self._weighted) >= self.max_weighted_matrices:
                    self._weighted.pop(next(iter(self._weighted)))
                self._weighted[full_key] = _row_normalized(
                    weighted, nodelist, index_by_node
                )
        return self._weighted[full_key]

    def _weighted_adjacency(self, relation_edge_weight_mode: str) -> sp.csr_array:
        adjacency, nodelist, _ = self._adjacency()
        if relation_edge_weight_mode == "constant":
            return _with_constant_relation_weights(
                adjacency, nodelist, self.passage_node_ids,
                self.passage_edge_weight,
            )
        return adjacency

    def _adjacency(self) -> tuple[sp.csr_array, list[str], dict[str, int]]:
        """Struktur und Knotenreihenfolge sind modusunabhaengig, also einmal."""
        if self._base is None:
            nodelist = list(self.graph)
            adjacency = nx.to_scipy_sparse_array(
                self.graph, nodelist=nodelist, weight="weight", dtype=float
            ).tocsr()
            index_by_node = {node: index for index, node in enumerate(nodelist)}
            self._base = (adjacency, nodelist, index_by_node)
        return self._base

    def _build_matrix(self, relation_edge_weight_mode: str) -> PprMatrix:
        _, nodelist, index_by_node = self._adjacency()
        return _row_normalized(
            self._weighted_adjacency(relation_edge_weight_mode),
            nodelist,
            index_by_node,
        )


def _with_constant_relation_weights(
    adjacency: sp.csr_array,
    nodelist: list[str],
    passage_node_ids: frozenset[str],
    passage_edge_weight: float,
) -> sp.csr_array:
    """Setzt jede Entity-Entity-Kante auf 1,0, wie im Original.

    LightRAG schreibt als Relationsgewicht die Zahl der Quellchunks; auf einem
    grossen Korpus zieht eine haeufige Relation dadurch den Grossteil der Masse
    eines Entity-Knotens ab, bevor sie eine Passage erreicht. Ersetzt werden
    nur die Werte - Struktur und Knotenreihenfolge teilen sich beide Modi.
    """
    is_passage = np.fromiter(
        (node in passage_node_ids for node in nodelist),
        dtype=bool,
        count=len(nodelist),
    )
    rows = np.repeat(
        np.arange(adjacency.shape[0]), np.diff(adjacency.indptr)
    )
    passage_edge = is_passage[rows] | is_passage[adjacency.indices]
    data = np.where(passage_edge, float(passage_edge_weight), 1.0)
    return sp.csr_array(
        (data, adjacency.indices.copy(), adjacency.indptr.copy()),
        shape=adjacency.shape,
    )


def _row_normalized(
    adjacency: sp.csr_array,
    nodelist: list[str],
    index_by_node: dict[str, int],
) -> PprMatrix:
    out_weight = adjacency.sum(axis=1)
    dangling = np.where(out_weight == 0)[0]
    # Same normalization networkx applies, kept here so the walk below is a
    # drop-in replacement for nx.pagerank rather than a different algorithm.
    out_weight = np.asarray(out_weight, dtype=float).copy()
    out_weight[out_weight != 0] = 1.0 / out_weight[out_weight != 0]
    scaling = sp.dia_array(
        (out_weight.T, 0), shape=adjacency.shape
    ).tocsr()
    return PprMatrix(
        transition=(scaling @ adjacency).tocsr(),
        nodelist=nodelist,
        index_by_node=index_by_node,
        dangling=dangling,
    )


_CACHE: PprGraph | None = None
_CACHE_KEY: tuple[int, int, float] | None = None
_LOCK = threading.Lock()


def get_ppr_graph(
    graph_reader: HippoRagGraphReader, passage_edge_weight: float
) -> PprGraph:
    """Build (once) the entity+passage graph for Personalized PageRank.

    This is the reason HippoRAG 2 was slow. HippoRAG 1 rebuilt a
    networkx graph per request from the cached edge list, which was already
    wasteful but survivable. Adding passage nodes roughly doubles the node
    count and adds one edge per (entity, source chunk) pair - on a HotpotQA-
    sized corpus that is hundreds of thousands of `add_edge` calls in pure
    Python **on every single request**, before PageRank even starts.

    The inputs are process-wide cached (Neo4jHippoRagGraphReader), so the
    assembled graph can be too. Keyed on the shape of those inputs, so a cache
    invalidation followed by a re-fetch of a changed corpus rebuilds it.
    """
    global _CACHE, _CACHE_KEY

    edges = graph_reader.get_entity_relation_edges()
    chunk_sources = graph_reader.get_entity_chunk_sources()
    key = (len(edges), len(chunk_sources), passage_edge_weight)

    cached = _CACHE
    if cached is not None and _CACHE_KEY == key:
        return cached

    with _LOCK:
        if _CACHE is not None and _CACHE_KEY == key:
            return _CACHE
        graph = nx.Graph()
        for source_id, target_id, weight in edges:
            if graph.has_edge(source_id, target_id):
                graph[source_id][target_id]["weight"] += weight
            else:
                graph.add_edge(source_id, target_id, weight=weight)

        passage_node_ids: set[str] = set()
        for entity_id, chunk_ids in chunk_sources.items():
            for chunk_id in chunk_ids:
                passage_node_ids.add(chunk_id)
                if graph.has_edge(entity_id, chunk_id):
                    graph[entity_id][chunk_id]["weight"] += passage_edge_weight
                else:
                    graph.add_edge(entity_id, chunk_id, weight=passage_edge_weight)

        _CACHE = PprGraph(
            graph, frozenset(passage_node_ids), passage_edge_weight
        )
        _CACHE_KEY = key
    return _CACHE


def clear_ppr_graph() -> None:
    global _CACHE, _CACHE_KEY
    with _LOCK:
        _CACHE = None
        _CACHE_KEY = None
