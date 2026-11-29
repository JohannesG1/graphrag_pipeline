from __future__ import annotations

import threading
from collections import OrderedDict

from hippoRagRetrieval.storage import HippoRagGraphReader
from utils.retrieval_budget import budget_lock, check_budget, measured


class PathGraph:
    """Weighted adjacency of the Entity graph, built once and reused.

    PathRAG never runs a global propagation the way PPR does - it only walks
    outward from the linked nodes - so an adjacency dict is enough and no
    networkx graph has to be assembled.
    """

    def __init__(self, adjacency: dict[str, list[tuple[str, float]]], edge_snapshot=None) -> None:
        self.adjacency = adjacency
        self.edge_snapshot = edge_snapshot
        self._traversals = OrderedDict()
        self._lock = threading.Lock()

    def neighbours(self, entity_id: str) -> list[tuple[str, float]]:
        return self.adjacency.get(entity_id, [])

    def traversal(self, cap: int):
        with budget_lock(self._lock):
            if cap in self._traversals:
                self._traversals.move_to_end(cap)
                return self._traversals[cap]
            forward = {}
            reverse = {}
            for index, (source, neighbours) in enumerate(self.adjacency.items()):
                if index % 1024 == 0:
                    check_budget()
                forward[source] = tuple(neighbours[:cap])
                for target, _ in forward[source]:
                    reverse.setdefault(target, []).append(source)
            self._traversals[cap] = (forward, reverse)
            if len(self._traversals) > 2:
                self._traversals.popitem(last=False)
            return forward, reverse


_CACHE: PathGraph | None = None
_CACHE_EDGES: list | None = None
_LOCK = threading.Lock()


@measured("path_graph")
def get_path_graph(graph_reader: HippoRagGraphReader) -> PathGraph:
    """Cache against the immutable edge snapshot, never merely its length."""
    global _CACHE, _CACHE_EDGES

    edges = graph_reader.get_entity_relation_edges()

    cached = _CACHE
    if cached is not None and _CACHE_EDGES is edges:
        return cached

    with budget_lock(_LOCK):
        if _CACHE is not None and _CACHE_EDGES is edges:
            return _CACHE
        weights: dict[str, dict[str, float]] = {}
        for index, (source_id, target_id, weight) in enumerate(edges):
            if index % 1024 == 0:
                check_budget()
            if source_id == target_id:
                continue
            weights.setdefault(source_id, {})
            weights.setdefault(target_id, {})
            weights[source_id][target_id] = (
                weights[source_id].get(target_id, 0.0) + weight
            )
            weights[target_id][source_id] = (
                weights[target_id].get(source_id, 0.0) + weight
            )
        # Sorted once here so the traversal's neighbour cap keeps the
        # strongest edges instead of whatever order Neo4j returned.
        adjacency = {}
        for index, (entity_id, neighbours) in enumerate(weights.items()):
            if index % 1024 == 0:
                check_budget()
            adjacency[entity_id] = sorted(
                neighbours.items(), key=lambda item: (-item[1], item[0])
            )
        check_budget()
        _CACHE = PathGraph(adjacency, edge_snapshot=edges)
        _CACHE_EDGES = edges
    return _CACHE


def clear_path_graph() -> None:
    global _CACHE, _CACHE_EDGES
    with _LOCK:
        _CACHE = None
        _CACHE_EDGES = None
