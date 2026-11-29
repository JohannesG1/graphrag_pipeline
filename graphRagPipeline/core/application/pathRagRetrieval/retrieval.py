from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable, Protocol

from hippoRagRetrieval.storage import (
    HippoRagGraphReader,
    get_hippo_rag_graph_reader,
)
from lightRag.llm import create_light_rag_chat_client
from lightRag.models import RankedChunk
from lightRag.query_analysis import PromptQueryAnalyzer, QueryAnalyzer
from lightRag.reranking import ChunkReranker, get_light_rag_reranker
from lightRag.storage import LightRagStorage, get_light_rag_storage
from utils.retrieval_budget import budgeted, check_budget, count_work, measured, phase

from .graph_cache import PathGraph, get_path_graph
from .models import (
    PathRagNode,
    PathRagPath,
    PathRagRankedChunk,
    PathRagRetrieval,
)


class QueryEmbeddingService(Protocol):
    def batch_encode_queries(self, queries: list[str]) -> list[list[float]]: ...


@dataclass
class PathRagRetriever:
    """PathRAG retrieval (Chen et al., arXiv:2502.14902) over the same
    Entity/RELATED/Chunk graph LightRAG indexes - no separate indexing
    pipeline, like the HippoRAG modules next door.

    What makes it a different retrieval paradigm rather than another variant:
    LightRAG scores *nodes* and expands one hop, HippoRAG spreads PPR mass
    over *nodes* globally. PathRAG scores *paths* between the linked nodes and
    keeps only the ones that survive a flow-based pruning, so the unit of
    evidence is a chain of relations rather than a set of entities. That is
    the property multi-hop questions actually need.

    Three parts, following the paper:

    1. Node linking: query keywords -> graph entities by embedding similarity
       (the paper's single-stage keyword matching, not LightRAG's dual level).
    2. Flow-based pruning: resource starts at 1 on a linked node and is split
       over its successors, decayed by `decay_rate` per hop, and stops
       descending once an edge falls below `pruning_threshold`.
    3. Path-based prompting: the surviving paths are rendered as text in
       *ascending* reliability, so the most reliable path is last - the paper
       places it in the "golden memory region" at the end of the prompt to
       work around the lost-in-the-middle effect.

    Deviations from the reference implementation, all deliberate:

    - `decay_rate` defaults to the reference's 0.8, not the paper's stated
      0.7; both are exposed so the difference can be measured.
    - The reference enumerates paths per (source, target) pair over a graph
      small enough to brute-force. On a HotpotQA-sized graph that explodes, so
      the walk is bounded by `max_neighbours_per_node`, `max_paths_per_pair`
      and a distance filter that only steps into nodes which can still reach
      a linked node within the remaining hop budget. The filter is exact - it
      removes only paths that could never have been completed.
    - A chunk reranker is available (`enable_rerank`), as for the other
      backends, so the final selection step is comparable and only candidate
      generation differs. The paper has no reranker; `enable_rerank=False` is
      the faithful configuration.
    """

    storage: LightRagStorage
    graph_reader: HippoRagGraphReader
    query_analyzer: QueryAnalyzer
    embedder: QueryEmbeddingService
    reranker: ChunkReranker | None = None
    # N=40 in the paper's experiments.
    top_k_nodes: int = 40
    # K=15 retained paths in the paper's experiments.
    top_k_paths: int = 15
    # The reference hard-codes three levels of nesting; same limit here.
    max_hops: int = 3
    decay_rate: float = 0.8
    pruning_threshold: float = 0.3
    node_candidates_per_keyword: int = 15
    min_node_score: float = 0.2
    # Guards the walk on hub entities - neighbours are pre-sorted by edge
    # weight, so the cap keeps the strongest ones.
    max_neighbours_per_node: int = 40
    max_paths_per_pair: int = 32
    rerank_candidate_multiplier: int = 4
    prepared_graph: PathGraph | None = None

    def __post_init__(self) -> None:
        if not 0.0 < self.decay_rate <= 1.0:
            raise ValueError("decay_rate must be in (0, 1]")
        if self.pruning_threshold < 0.0:
            raise ValueError("pruning_threshold must not be negative")
        if self.max_hops < 1:
            raise ValueError("max_hops must be at least 1")
        if self.top_k_nodes < 1 or self.top_k_paths < 1:
            raise ValueError("top_k_nodes and top_k_paths must be at least 1")
        if self.max_neighbours_per_node < 1:
            raise ValueError("max_neighbours_per_node must be at least 1")
        if self.max_paths_per_pair < 1:
            raise ValueError("max_paths_per_pair must be at least 1")
        if self.rerank_candidate_multiplier < 1:
            raise ValueError("rerank_candidate_multiplier must be at least 1")

    @budgeted("pathrag")
    def retrieve(
        self,
        question: str,
        top_k_nodes: int | None = None,
        top_k_paths: int | None = None,
        top_k_chunks: int = 5,
        max_context_characters: int = 30_000,
        enable_rerank: bool = True,
        top_k_rerank_candidates: int | None = None,
    ) -> PathRagRetrieval:
        _validate_retrieval_request(
            question, top_k_chunks, top_k_nodes, top_k_paths
        )
        node_limit = top_k_nodes or self.top_k_nodes
        path_limit = top_k_paths or self.top_k_paths

        nodes = self._link_nodes(question, node_limit)
        if not nodes:
            return PathRagRetrieval(
                question=question,
                message="No query keywords could be linked to the graph",
            )
        scored_paths = self._collect_paths([node.entity_id for node in nodes])
        paths = self._describe_paths(scored_paths[:path_limit])
        chunks = self._select_chunks(
            question,
            paths,
            nodes,
            top_k_chunks,
            enable_rerank,
            top_k_rerank_candidates,
        )
        return PathRagRetrieval(
            question=question,
            nodes=nodes,
            paths=paths,
            chunks=chunks,
            context=_render_context(paths, chunks, max_context_characters),
            message=None if paths else "No relational path between the linked nodes",
        )

    @measured("node_linking")
    def _link_nodes(self, question: str, limit: int) -> list[PathRagNode]:
        """Keywords -> entities, by embedding similarity plus exact name.

        Reuses LightRAG's low-level keyword extraction rather than a second
        prompt, exactly as hippoRagRetrieval does, so the two differ in how
        they use the linked nodes and not in how they find them."""
        with phase("query_analysis"):
            keywords = self.query_analyzer.analyze(question)
        phrases = keywords.low_level_keywords or [question]

        similarity_by_entity = self._search_candidates(phrases)
        vector_matched = set(similarity_by_entity)
        name_matched = self._match_by_name(phrases)
        # A keyword that canonically names a node is a stronger link than any
        # cosine neighbour of it, so it enters at the maximum similarity.
        for entity_id in name_matched:
            similarity_by_entity[entity_id] = 1.0
        if not similarity_by_entity:
            return []

        selected = sorted(
            similarity_by_entity.items(), key=lambda item: (-item[1], item[0])
        )[:limit]
        entities_by_id = {
            entity.id: entity
            for entity in self.storage.get_entities(
                entity_id for entity_id, _ in selected
            )
        }
        return [
            PathRagNode(
                entity_id=entity_id,
                name=entities_by_id[entity_id].name,
                similarity=similarity,
                link_source=_link_source(
                    entity_id in vector_matched, entity_id in name_matched
                ),
            )
            for entity_id, similarity in selected
            if entity_id in entities_by_id
        ]

    def _search_candidates(self, phrases: list[str]) -> dict[str, float]:
        with phase("embedding"):
            embeddings = self.embedder.batch_encode_queries(phrases)
        best: dict[str, float] = {}
        for embedding in embeddings:
            hits = self.storage.search_entities(
                [embedding], self.node_candidates_per_keyword, self.min_node_score
            )
            for hit in hits:
                best[hit.id] = max(hit.score, best.get(hit.id, 0.0))
        return best

    def _match_by_name(self, phrases: list[str]) -> set[str]:
        matched: set[str] = set()
        for phrase in phrases:
            if not phrase or not phrase.strip():
                continue
            entity = self.storage.find_entity_by_name(phrase)
            if entity is not None:
                matched.add(entity.id)
        return matched

    @measured("path_search")
    def _collect_paths(
        self, node_ids: list[str]
    ) -> list[tuple[tuple[str, ...], float]]:
        """All pruned paths between linked nodes, best reliability first."""
        graph = self.prepared_graph or get_path_graph(self.graph_reader)
        targets = set(node_ids)
        # One multi-source BFS instead of a reachability test per step: a node
        # is only worth entering if it can still reach some linked node within
        # the hops that are left.
        distance = _distance_to_targets(graph, targets, self.max_hops - 1, self.max_neighbours_per_node)

        best_by_path: dict[tuple[str, ...], float] = {}
        for source in node_ids:
            check_budget()
            paths_by_target = self._walk(graph, source, targets, distance)
            for paths in paths_by_target.values():
                for path, reliability in self._flow_scores(source, paths):
                    key = _undirected_key(path)
                    if reliability > best_by_path.get(key, 0.0):
                        best_by_path[key] = reliability
        return sorted(
            best_by_path.items(), key=lambda item: (-item[1], item[0])
        )

    def _walk(
        self,
        graph: PathGraph,
        source: str,
        targets: set[str],
        distance: dict[str, int],
    ) -> dict[str, list[tuple[str, ...]]]:
        """Depth-limited simple paths from `source` to any other linked node.

        Stops at the first linked node reached: a path running *through*
        another linked node is already covered by its two halves, and letting
        the walk continue multiplies the branching for no new evidence."""
        paths_by_target: dict[str, list[tuple[str, ...]]] = {}
        stack: list[tuple[str, ...]] = [(source,)]
        forward, _ = graph.traversal(self.max_neighbours_per_node)
        popped = 0
        while stack:
            if popped % 256 == 0:
                check_budget()
            popped += 1
            path = stack.pop()
            used_hops = len(path) - 1
            if used_hops >= self.max_hops:
                continue
            remaining = self.max_hops - used_hops
            for neighbour, _ in forward.get(path[-1], ()):
                if neighbour in path:
                    continue
                if neighbour in targets and neighbour != source:
                    bucket = paths_by_target.setdefault(neighbour, [])
                    if len(bucket) < self.max_paths_per_pair:
                        bucket.append((*path, neighbour))
                    continue
                reachable_in = distance.get(neighbour)
                if reachable_in is None or reachable_in > remaining - 1:
                    continue
                stack.append((*path, neighbour))
        count_work("path_stack_pops", popped)
        return paths_by_target

    def _flow_scores(
        self, source: str, paths: list[tuple[str, ...]]
    ) -> list[tuple[tuple[str, ...], float]]:
        """Flow-based pruning, over the successor map the candidate paths
        induce - not over the whole graph. That is what makes a threshold as
        blunt as 0.3 workable: the branching factor here is the number of
        candidate paths through a node, not its graph degree."""
        follow: dict[str, set[str]] = {}
        for path in paths:
            for current, following in zip(path, path[1:]):
                follow.setdefault(current, set()).add(following)
        edge_weights: dict[tuple[str, str], float] = {}
        self._propagate(source, follow, edge_weights, 1.0, 0)
        scored = []
        for path in paths:
            total = sum(
                edge_weights.get(edge, 0.0) for edge in zip(path, path[1:])
            )
            scored.append((path, total / max(1, len(path) - 1)))
        return scored

    def _propagate(
        self,
        node: str,
        follow: dict[str, set[str]],
        edge_weights: dict[tuple[str, str], float],
        incoming: float,
        depth: int,
    ) -> None:
        check_budget()
        successors = follow.get(node)
        if not successors or depth >= self.max_hops:
            return
        share = incoming / len(successors)
        for successor in sorted(successors):
            edge = (node, successor)
            edge_weights[edge] = edge_weights.get(edge, 0.0) + share
            if edge_weights[edge] <= self.pruning_threshold:
                continue
            self._propagate(
                successor,
                follow,
                edge_weights,
                edge_weights[edge] * self.decay_rate,
                depth + 1,
            )

    def _describe_paths(
        self, scored_paths: list[tuple[tuple[str, ...], float]]
    ) -> list[PathRagPath]:
        entity_ids = list(
            dict.fromkeys(
                entity_id for path, _ in scored_paths for entity_id in path
            )
        )
        if not entity_ids:
            return []
        names = {
            entity.id: entity.name
            for entity in self.storage.get_entities(entity_ids)
        }
        descriptions = self.storage.get_relation_descriptions([
            edge for path, _ in scored_paths for edge in zip(path, path[1:])
        ])
        return [
            PathRagPath(
                entity_ids=list(path),
                names=[names.get(entity_id, entity_id) for entity_id in path],
                edge_descriptions=[
                    descriptions.get(frozenset(edge), "")
                    for edge in zip(path, path[1:])
                ],
                reliability=reliability,
            )
            for path, reliability in scored_paths
        ]

    def _rerank_candidate_limit(
        self, top_k_chunks: int, requested: int | None, use_reranker: bool
    ) -> int:
        if not use_reranker:
            return top_k_chunks
        if requested is not None:
            return max(top_k_chunks, requested)
        return top_k_chunks * self.rerank_candidate_multiplier

    @measured("chunk_selection")
    def _select_chunks(
        self,
        question: str,
        paths: list[PathRagPath],
        nodes: list[PathRagNode],
        top_k_chunks: int,
        enable_rerank: bool,
        top_k_rerank_candidates: int | None,
    ) -> list[PathRagRankedChunk]:
        """A chunk inherits the reliability of every kept path that touches
        one of its entities. Falls back to the linked nodes themselves when
        no path exists at all, so a question whose evidence sits in a single
        passage still returns something.

        Note that pruning lowers a path's reliability rather than removing
        it - as in the reference, an edge below the threshold simply stops
        propagating, and the top-K cut is what discards weak paths."""
        use_reranker = enable_rerank and self.reranker is not None
        candidate_limit = self._rerank_candidate_limit(
            top_k_chunks, top_k_rerank_candidates, use_reranker
        )
        chunk_scores: dict[str, float] = {}
        supporters: dict[str, list[str]] = {}
        contributions: Iterable[tuple[list[str], float]] = (
            [(path.entity_ids, path.reliability) for path in paths]
            if paths
            else [([node.entity_id], node.similarity) for node in nodes]
        )
        selected_ids = list(dict.fromkeys(entity_id for ids, _ in contributions for entity_id in ids))
        chunk_sources = self.graph_reader.get_entity_chunk_sources_for(selected_ids)
        count_work("source_entities_loaded", len(selected_ids))
        for entity_ids, score in contributions:
            for entity_id in entity_ids:
                for chunk_id in chunk_sources.get(entity_id, ()):
                    chunk_scores[chunk_id] = (
                        chunk_scores.get(chunk_id, 0.0) + score
                    )
                    if entity_id not in supporters.setdefault(chunk_id, []):
                        supporters[chunk_id].append(entity_id)

        candidate_ids = sorted(
            chunk_scores, key=lambda chunk_id: (-chunk_scores[chunk_id], chunk_id)
        )[:candidate_limit]
        chunks_by_id = {
            chunk.id: chunk for chunk in self.storage.get_chunk_texts(candidate_ids)
        }
        candidates = [
            PathRagRankedChunk(
                chunk=chunks_by_id[chunk_id],
                score=chunk_scores[chunk_id],
                supporting_entity_ids=supporters.get(chunk_id, []),
            )
            for chunk_id in candidate_ids
            if chunk_id in chunks_by_id
        ]
        if use_reranker:
            with phase("reranking"):
                return _as_path_rag_chunks(
                    self.reranker.rerank(
                        question, _as_ranked_chunks(candidates), top_k_chunks
                    ),
                    candidates,
                )
        return candidates[:top_k_chunks]


def _distance_to_targets(
    graph: PathGraph, targets: set[str], max_distance: int, neighbour_cap: int | None = None
) -> dict[str, int]:
    """Multi-source BFS: hops from each node to the nearest linked node."""
    distance = {target: 0 for target in targets}
    if max_distance < 1:
        return distance
    frontier = deque((target, 0) for target in targets)
    reverse = graph.traversal(neighbour_cap)[1] if neighbour_cap is not None else None
    scanned = 0
    while frontier:
        check_budget()
        node, hops = frontier.popleft()
        if hops >= max_distance:
            continue
        neighbours = reverse.get(node, ()) if reverse is not None else (item[0] for item in graph.neighbours(node))
        for neighbour in neighbours:
            scanned += 1
            if scanned % 1024 == 0:
                check_budget()
            if neighbour in distance:
                continue
            distance[neighbour] = hops + 1
            frontier.append((neighbour, hops + 1))
    count_work("path_bfs_edges", scanned)
    return distance


def _undirected_key(path: tuple[str, ...]) -> tuple[str, ...]:
    """A path and its reverse are the same evidence - normalize before dedup."""
    reversed_path = tuple(reversed(path))
    return min(path, reversed_path)


def _validate_retrieval_request(
    question: str,
    top_k_chunks: int,
    top_k_nodes: int | None,
    top_k_paths: int | None,
) -> None:
    if not question or not question.strip():
        raise ValueError("question must be non-empty")
    if top_k_chunks < 1:
        raise ValueError("top_k_chunks must be at least 1")
    if top_k_nodes is not None and top_k_nodes < 1:
        raise ValueError("top_k_nodes must be at least 1")
    if top_k_paths is not None and top_k_paths < 1:
        raise ValueError("top_k_paths must be at least 1")


def _link_source(by_vector: bool, by_name: bool) -> str:
    if by_vector and by_name:
        return "vector+name"
    return "name" if by_name else "vector"


def _as_ranked_chunks(chunks: list[PathRagRankedChunk]) -> list[RankedChunk]:
    return [
        RankedChunk(
            chunk=item.chunk,
            score=item.score,
            supporting_item_ids=item.supporting_entity_ids,
        )
        for item in chunks
    ]


def _as_path_rag_chunks(
    reranked: list[RankedChunk], originals: list[PathRagRankedChunk]
) -> list[PathRagRankedChunk]:
    by_id = {item.chunk.id: item for item in originals}
    return [
        by_id.get(
            item.chunk.id,
            PathRagRankedChunk(chunk=item.chunk, score=item.score),
        )
        for item in reranked
    ]


def _render_path(path: PathRagPath) -> str:
    parts = [path.names[0] if path.names else ""]
    for description, name in zip(path.edge_descriptions, path.names[1:]):
        arrow = f" -[{description}]-> " if description else " -> "
        parts.append(f"{arrow}{name}")
    return "".join(parts)


def _render_context(
    paths: list[PathRagPath],
    chunks: list[PathRagRankedChunk],
    max_characters: int,
) -> str:
    sections = ["-----Sources-----"]
    sections.extend(
        f"[{item.chunk.document_name}#{item.chunk.position}; score={item.score:.4f}]\n"
        f"{item.chunk.text}"
        for item in chunks
    )
    # Ascending on purpose: the paper puts the most reliable path last, in the
    # prompt region the model attends to most.
    sections.append("-----Relational Paths-----")
    sections.extend(
        f"{_render_path(path)} (reliability={path.reliability:.4f})"
        for path in reversed(paths)
    )
    return "\n".join(sections)[: max(0, max_characters)]


def get_path_rag_retriever() -> PathRagRetriever:
    import os

    from utils.embedding import getRemoteEmbedder

    return PathRagRetriever(
        storage=get_light_rag_storage(),
        graph_reader=get_hippo_rag_graph_reader(),
        query_analyzer=PromptQueryAnalyzer(create_light_rag_chat_client()),
        embedder=getRemoteEmbedder(),
        # Same cached reranker instance LightRAG and HippoRAG use.
        reranker=get_light_rag_reranker(),
        top_k_nodes=int(os.getenv("PATHRAG_TOP_K_NODES", "40")),
        top_k_paths=int(os.getenv("PATHRAG_TOP_K_PATHS", "15")),
        max_hops=int(os.getenv("PATHRAG_MAX_HOPS", "3")),
        decay_rate=float(os.getenv("PATHRAG_DECAY_RATE", "0.8")),
        pruning_threshold=float(os.getenv("PATHRAG_PRUNING_THRESHOLD", "0.3")),
        max_neighbours_per_node=int(
            os.getenv("PATHRAG_MAX_NEIGHBOURS_PER_NODE", "40")
        ),
        max_paths_per_pair=int(os.getenv("PATHRAG_MAX_PATHS_PER_PAIR", "32")),
        rerank_candidate_multiplier=int(
            os.getenv("LIGHTRAG_RERANKER_CANDIDATE_MULTIPLIER", "4")
        ),
    )
