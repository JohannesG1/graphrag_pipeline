from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from hippoRagRetrieval.storage import (
    HippoRagGraphReader,
    get_hippo_rag_graph_reader,
)
import os

from utils.embedding import getRemoteEmbedder
from lightRag.models import RankedChunk
from lightRag.reranking import ChunkReranker, get_light_rag_reranker
from lightRag.storage import LightRagStorage, get_light_rag_storage

from .models import (
    CONTEXT_RELATION_MODES,
    HippoRag2ContextRelation,
    HippoRag2Overrides,
    HippoRag2RankedChunk,
    HippoRag2RankedEntity,
    HippoRag2Retrieval,
    HippoRag2SeedNode,
    HippoRag2Triple,
)
from .graph_cache import (
    DEFAULT_RELATION_EDGE_WEIGHT_MODE,
    RELATION_EDGE_WEIGHT_MODES,
    PprMatrix,
    get_ppr_graph,
)
from .recognition_memory import TripleFilter, get_hippo_rag_2_triple_filter


class QueryEmbeddingService(Protocol):
    def batch_encode_queries(self, queries: list[str]) -> list[list[float]]: ...



QUERY_TO_FACT_INSTRUCTION = (
    "Given a question, retrieve relevant triplet facts that matches this question."
)
QUERY_TO_PASSAGE_INSTRUCTION = (
    "Given a question, retrieve relevant documents that best answer the question."
)

BASELINE_QUERY_TO_PASSAGE_INSTRUCTION = (
    "Given a question, retrieve Wikipedia passages containing "
    "the facts needed to answer the question."
)
PASSAGE_INSTRUCTIONS = {
    "default": QUERY_TO_PASSAGE_INSTRUCTION,
    "baseline": BASELINE_QUERY_TO_PASSAGE_INSTRUCTION,
}
PASSAGE_SCORE_NORMALIZATIONS = ("min_max", "max")


def _instructed(instruction: str, question: str) -> str:
    return f"Instruct: {instruction}\nQuery: {question}"


@dataclass(frozen=True)
class _SeedSettings:
    """Aufgeloeste Seeding-Parameter einer einzelnen Anfrage.

    Getrennt von den Feldern des Retrievers, weil ein Sweep sie pro Request
    ueberschreibt und der Retriever zwischen Requests unveraendert bleiben
    muss."""

    linking_top_k: int
    top_k_seed_passages: int
    passage_node_weight: float
    passage_score_normalization: str
    relation_edge_weight_mode: str
    specificity_exponent: float
    passage_instruction: str
    context_relations: str
    context_relation_limit: int


@dataclass
class HippoRag2Retriever:

    storage: LightRagStorage
    graph_reader: HippoRagGraphReader
    embedder: QueryEmbeddingService
    triple_filter: TripleFilter | None = None
    reranker: ChunkReranker | None = None

    damping_factor: float = 0.5

    linking_top_k: int = 5

    min_triple_score: float = 0.0

    top_k_seed_passages: int = 200

    passage_node_weight: float = 0.05
    passage_edge_weight: float = 1.0

    passage_score_normalization: str = "min_max"
    relation_edge_weight_mode: str = DEFAULT_RELATION_EDGE_WEIGHT_MODE
    specificity_exponent: float = 1.0
    passage_instruction: str = "default"
    rerank_candidate_multiplier: int = 4
    context_relations: str = "expanded"

    context_relation_limit: int = 40



    def retrieve(
        self,
        question: str,
        top_k_entities: int = 60,
        top_k_chunks: int = 5,
        max_context_characters: int = 30_000,
        enable_rerank: bool = True,
        enable_triple_filter: bool = True,
        overrides: HippoRag2Overrides | None = None,
    ) -> HippoRag2Retrieval:
        settings = self.settings_for(overrides)
        fact_embedding, passage_embedding = self._encode_query_embeddings(
            question, settings
        )
        triples = self._match_triples(
            question, fact_embedding, enable_triple_filter,
            settings.linking_top_k,
        )
        passage_hits = self.storage.search_chunks_by_vector(
            passage_embedding, settings.top_k_seed_passages
        )
        kept_triples = [triple for triple in triples if triple.kept]
        if not kept_triples:
              return self._dense_passage_only(
                question, triples, passage_hits, top_k_chunks,
                max_context_characters, enable_rerank, settings,
            )

        seeds = self._build_seed_nodes(kept_triples, passage_hits, settings)
        if not seeds:
            return HippoRag2Retrieval(
                question=question,
                triples=triples,
                message="No triples or passages could be linked to the graph",
            )

        ppr_scores, passage_node_ids = self._run_personalized_page_rank(
            seeds, settings
        )
        if not ppr_scores:
            return self._dense_passage_only(
                question, triples, passage_hits, top_k_chunks,
                max_context_characters, enable_rerank, settings,
            )
        chunks = self._select_chunks(
            question, ppr_scores, passage_node_ids, top_k_chunks, enable_rerank
        )
        entities = self._rank_entities(ppr_scores, top_k_entities)
        relations, context = self._build_context(
            triples, entities, chunks, max_context_characters, settings
        )
        return HippoRag2Retrieval(
            question=question,
            triples=triples,
            seed_nodes=seeds,
            entities=entities,
            relations=relations,
            chunks=chunks,
            context=context,
        )

    def _encode_query_embeddings(
        self,
        question: str,
        settings: _SeedSettings,
    ) -> tuple[list[float], list[float]]:
        """Erzeugt die getrennten Fact- und Passage-Queryvektoren."""
        embeddings = self.embedder.batch_encode_queries(
            [
                _instructed(QUERY_TO_FACT_INSTRUCTION, question),
                _instructed(
                    PASSAGE_INSTRUCTIONS[settings.passage_instruction], question
                ),
            ]
        )
        if len(embeddings) != 2:
            raise ValueError("HippoRAG2 query embedding returned != 2 vectors")
        return embeddings[0], embeddings[1]

    def _match_triples(
        self,
        question: str,
        query_embedding: list[float],
        enable_triple_filter: bool,
        linking_top_k: int | None = None,
    ) -> list[HippoRag2Triple]:

        top_k = self.linking_top_k if linking_top_k is None else linking_top_k
        hits = self.storage.search_relation_triples(
            [query_embedding], top_k, self.min_triple_score
        )
        if not hits:
            return []
        score_by_id = {hit.id: hit.score for hit in hits}
        relations = self.storage.get_relations(score_by_id.keys())
        triples = [
            HippoRag2Triple(
                relation_id=relation.id,
                source_entity_id=relation.source_entity_id,
                target_entity_id=relation.target_entity_id,
                source_name=relation.source_name,
                target_name=relation.target_name,
                description=relation.description,
                similarity=score_by_id.get(relation.id, 0.0),
            )
            for relation in relations
        ]
        triples.sort(key=lambda item: (-item.similarity, item.relation_id))
        if enable_triple_filter and self.triple_filter is not None:
            return self.triple_filter.filter(question, triples)
        return triples

    def settings_for(
        self, overrides: HippoRag2Overrides | None = None
    ) -> _SeedSettings:
        """Ueberschreibungen der Anfrage schlagen die Felder des Retrievers."""

        def pick(name: str):
            value = getattr(overrides, name, None) if overrides else None
            return getattr(self, name) if value is None else value

        settings = _SeedSettings(
            linking_top_k=pick("linking_top_k"),
            top_k_seed_passages=pick("top_k_seed_passages"),
            passage_node_weight=pick("passage_node_weight"),
            passage_score_normalization=pick("passage_score_normalization"),
            relation_edge_weight_mode=pick("relation_edge_weight_mode"),
            specificity_exponent=pick("specificity_exponent"),
            passage_instruction=pick("passage_instruction"),
            context_relations=pick("context_relations"),
            context_relation_limit=pick("context_relation_limit"),
        )
        _validate_settings(settings)
        return settings

    def _build_seed_nodes(
        self,
        triples: list[HippoRag2Triple],
        passage_hits,
        settings: _SeedSettings | None = None,
    ) -> list[HippoRag2SeedNode]:
        """Restart weights over phrase and passage nodes, following the
        official graph_search_with_fact_entities:

        - a phrase inherits the score of each fact naming it, divided by how
          many chunks the phrase occurs in (node specificity is *kept* in
          HippoRAG 2, contrary to what the paper text suggests), then averaged
          over those facts;
        - only the `linking_top_k` highest-weighted phrases survive;
        - passages are weighted by their min-max-normalized retrieval score
          times `passage_node_weight` and simply *added* - the two groups are
          not normalized into shares, PPR normalizes the sum.
        """
        settings = settings or self.settings_for()
        chunk_counts = self.graph_reader.get_entity_chunk_sources()
        totals: dict[str, float] = {}
        occurrences: dict[str, int] = {}
        names: dict[str, str] = {}
        for triple in triples:
            for entity_id, name in (
                (triple.source_entity_id, triple.source_name),
                (triple.target_entity_id, triple.target_name),
            ):
                if not entity_id:
                    continue
                source_chunks = len(chunk_counts.get(entity_id, ()))
                # Auf einem grossen Korpus selektiert der volle Exponent fast
                # nur noch sehr seltene Entitaeten; 0,5 daempft das, 0,0 schaltet
                # die Specificity ab.
                divisor = (
                    float(source_chunks) ** settings.specificity_exponent
                    if source_chunks > 0
                    else 1.0
                )
                score = (
                    triple.similarity / divisor
                    if divisor > 0.0
                    else triple.similarity
                )
                totals[entity_id] = totals.get(entity_id, 0.0) + score
                occurrences[entity_id] = occurrences.get(entity_id, 0) + 1
                names.setdefault(entity_id, name)

        phrase_weights = {
            entity_id: total / occurrences[entity_id]
            for entity_id, total in totals.items()
        }
        phrase_weights = dict(
            sorted(
                phrase_weights.items(), key=lambda item: (-item[1], item[0])
            )[: settings.linking_top_k]
        )

        passage_weights = _normalized_passage_scores(
            {hit.id: hit.score for hit in passage_hits},
            settings.passage_score_normalization,
        )
        passage_weights = {
            chunk_id: score * settings.passage_node_weight
            for chunk_id, score in passage_weights.items()
            if score > 0.0
        }

        seeds = [
            HippoRag2SeedNode(
                node_id=entity_id,
                node_type="phrase",
                name=names.get(entity_id, entity_id),
                similarity=weight,
                reset_probability=weight,
            )
            for entity_id, weight in phrase_weights.items()
            if weight > 0.0
        ]
        seeds.extend(
            HippoRag2SeedNode(
                node_id=chunk_id,
                node_type="passage",
                name=chunk_id,
                similarity=(
                    weight / settings.passage_node_weight
                    if settings.passage_node_weight > 0.0
                    else 0.0
                ),
                reset_probability=weight,
            )
            for chunk_id, weight in passage_weights.items()
        )
        return seeds

    def _dense_passage_only(
        self,
        question: str,
        triples: list[HippoRag2Triple],
        passage_hits,
        top_k_chunks: int,
        max_context_characters: int,
        enable_rerank: bool,
        settings: _SeedSettings | None = None,
    ) -> HippoRag2Retrieval:
        scores = {hit.id: hit.score for hit in passage_hits}
        chunks_by_id = {
            chunk.id: chunk for chunk in self.storage.get_chunks(scores.keys())
        }
        candidates = [
            HippoRag2RankedChunk(chunk=chunks_by_id[chunk_id], score=score)
            for chunk_id, score in sorted(
                scores.items(), key=lambda item: (-item[1], item[0])
            )
            if chunk_id in chunks_by_id
        ]
        chunks = self._apply_reranker(
            question, candidates, top_k_chunks, enable_rerank
        )
        # Ohne PPR gibt es keine gerankten Entitaeten, also auch nichts zum
        # Expandieren. Die gematchten Tripel koennen trotzdem vorliegen (der
        # Filter kann sie verworfen haben, dann bleibt die Liste leer) und
        # gehoeren in den Kontext, sobald der Modus sie zulaesst.
        settings = settings or self.settings_for()
        relations, context = self._build_context(
            triples, [], chunks, max_context_characters, settings
        )
        return HippoRag2Retrieval(
            question=question,
            triples=triples,
            relations=relations,
            chunks=chunks,
            context=context,
            message="No facts survived the filter; returning dense passage retrieval",
        )

    def _run_personalized_page_rank(
        self,
        seeds: list[HippoRag2SeedNode],
        settings: _SeedSettings | None = None,
    ) -> tuple[dict[str, float], frozenset[str]]:
        settings = settings or self.settings_for()
        ppr_graph = get_ppr_graph(self.graph_reader, self.passage_edge_weight)
        matrix = ppr_graph.matrix(settings.relation_edge_weight_mode)
        # Seeds absent from the graph carry no edges, so they could only ever
        # return their own restart mass; dropping them keeps the cached graph
        # immutable (and therefore shareable across requests).
        personalization = {
            seed.node_id: seed.reset_probability
            for seed in seeds
            if seed.node_id in matrix.index_by_node
        }
        if not personalization:
            return {}, ppr_graph.passage_node_ids
        return (
            _personalized_page_rank(
                matrix, personalization, self.damping_factor
            ),
            ppr_graph.passage_node_ids,
        )

    def _select_chunks(
        self,
        question: str,
        ppr_scores: dict[str, float],
        passage_node_ids: frozenset[str],
        top_k_chunks: int,
        enable_rerank: bool,
    ) -> list[HippoRag2RankedChunk]:
        """Passage ranking is a lookup, not an aggregation: the walk already
        scored the passage nodes."""
        use_reranker = enable_rerank and self.reranker is not None
        candidate_limit = (
            top_k_chunks * self.rerank_candidate_multiplier
            if use_reranker
            else top_k_chunks
        )
        # The graph knows which nodes are passages, so exactly `candidate_limit`
        # chunks are fetched - no over-fetching entity ids and discarding the
        # ones storage.get_chunks fails to resolve.
        ordered_ids = sorted(
            (
                node_id
                for node_id, score in ppr_scores.items()
                if score > 0.0 and node_id in passage_node_ids
            ),
            key=lambda node_id: (-ppr_scores[node_id], node_id),
        )[:candidate_limit]
        chunks_by_id = {
            chunk.id: chunk for chunk in self.storage.get_chunks(ordered_ids)
        }
        candidates = [
            HippoRag2RankedChunk(
                chunk=chunks_by_id[node_id], score=ppr_scores[node_id]
            )
            for node_id in ordered_ids
            if node_id in chunks_by_id
        ]

        return self._apply_reranker(
            question, candidates, top_k_chunks, enable_rerank
        )

    def _apply_reranker(
        self,
        question: str,
        candidates: list[HippoRag2RankedChunk],
        top_k_chunks: int,
        enable_rerank: bool,
    ) -> list[HippoRag2RankedChunk]:
        if not (enable_rerank and self.reranker is not None):
            return candidates[:top_k_chunks]
        reranked = self.reranker.rerank(
            question,
            [
                RankedChunk(chunk=item.chunk, score=item.score)
                for item in candidates
            ],
            top_k_chunks,
        )
        return [
            HippoRag2RankedChunk(chunk=item.chunk, score=item.score)
            for item in reranked
        ]

    def _collect_context_relations(
        self,
        triples: list[HippoRag2Triple],
        entities: list[HippoRag2RankedEntity],
        settings: _SeedSettings,
    ) -> list[HippoRag2ContextRelation]:
        """Die Relationen, die in den Prompt gerendert werden.

        Zwei Quellen, in dieser Reihenfolge: erst die gematchten Tripel (sie
        sind die einzigen, von denen bekannt ist, dass sie zur Frage passen),
        danach die Relationen der hoechstgerankten PPR-Entitaeten. Deduplizert
        ueber die Relations-Id, damit ein bereits gematchtes Tripel nicht ein
        zweites Mal als `expanded` erscheint - und damit die Rangfolge des
        Abgleichs erhalten bleibt."""
        mode = settings.context_relations
        if mode == "none" or settings.context_relation_limit <= 0:
            return []

        collected: list[HippoRag2ContextRelation] = []
        seen: set[str] = set()
        for triple in sorted(
            (item for item in triples if item.kept),
            key=lambda item: (-item.similarity, item.relation_id),
        ):
            if triple.relation_id in seen:
                continue
            seen.add(triple.relation_id)
            collected.append(
                HippoRag2ContextRelation(
                    relation_id=triple.relation_id,
                    source_name=triple.source_name,
                    target_name=triple.target_name,
                    description=triple.description,
                    score=triple.similarity,
                    origin="matched",
                )
            )

        if mode != "expanded" or not entities:
            return collected[: settings.context_relation_limit]

        remaining = settings.context_relation_limit - len(collected)
        if remaining <= 0:
            return collected[: settings.context_relation_limit]

        # Der Aufschlag gegenueber `matched`: eine Abfrage je Anfrage. Sie
        # laeuft ueber dieselbe Storage-Methode, mit der LightRAG seinen
        # Relationsblock fuellt, damit der Systemvergleich nicht zusaetzlich
        # zwei verschiedene Auswahlregeln vergleicht. Das Limit wird
        # grosszuegiger angefragt als gebraucht, weil bereits gematchte
        # Relationen unter den Treffern sein koennen und hier wegfallen.
        ppr_by_id = {item.entity_id: item.ppr_score for item in entities}
        try:
            expanded = self.storage.get_relations_for_entities(
                list(ppr_by_id), remaining + len(seen)
            )
        except Exception:  # pragma: no cover - Storage meldet den Fehler
            logger.exception("expanding context relations failed")
            return collected[: settings.context_relation_limit]

        scored = []
        for relation in expanded:
            if relation.id in seen:
                continue
            # Kein eigener Retrievalscore vorhanden: die Relation wird ueber
            # ihre Endpunkte erreicht, also erbt sie deren PPR-Masse.
            score = max(
                ppr_by_id.get(relation.source_entity_id, 0.0),
                ppr_by_id.get(relation.target_entity_id, 0.0),
            )
            scored.append((score, relation))
        scored.sort(key=lambda item: (-item[0], item[1].id))
        for score, relation in scored[:remaining]:
            collected.append(
                HippoRag2ContextRelation(
                    relation_id=relation.id,
                    source_name=relation.source_name,
                    target_name=relation.target_name,
                    description=relation.description,
                    keywords=list(relation.keywords),
                    score=score,
                    origin="expanded",
                )
            )
        return collected

    def _build_context(
        self,
        triples: list[HippoRag2Triple],
        entities: list[HippoRag2RankedEntity],
        chunks: list[HippoRag2RankedChunk],
        max_context_characters: int,
        settings: _SeedSettings,
    ) -> tuple[list[HippoRag2ContextRelation], str]:
        """Sammelt den Faktenblock und rendert ihn - eine Naht, damit jede
        Unterklasse (OGR, typisiert, Prior) denselben Kontext bekommt, ohne
        die Sammellogik zu kennen."""
        relations = self._collect_context_relations(triples, entities, settings)
        # `none` ist die Kontrollzelle und muss den Kontext von vor
        # 2026-09-03 exakt reproduzieren - also auch ohne die
        # Entitaetsbeschreibungen, die sonst mitgerendert werden. Sie sind
        # kein Nebeneffekt, sondern ein spuerbarer Teil des Kontextbudgets.
        return relations, _render_context(
            entities,
            relations,
            chunks,
            max_context_characters,
            with_entity_descriptions=settings.context_relations != "none",
        )

    def _rank_entities(
        self, ppr_scores: dict[str, float], top_k_entities: int
    ) -> list[HippoRag2RankedEntity]:
        ordered_ids = sorted(
            ppr_scores, key=lambda node_id: (-ppr_scores[node_id], node_id)
        )[: top_k_entities * 4]
        entities = self.storage.get_entities(ordered_ids)
        by_id = {entity.id: entity for entity in entities}
        return [
            HippoRag2RankedEntity(
                entity_id=node_id,
                name=by_id[node_id].name,
                ppr_score=ppr_scores[node_id],
                description=by_id[node_id].description,
            )
            for node_id in ordered_ids
            if node_id in by_id
        ][:top_k_entities]


def _normalized_passage_scores(
    scores: dict[str, float], mode: str = "min_max"
) -> dict[str, float]:
    """Normiert die dichten Passage-Scores vor der Gewichtung.

    `min_max` ist die Formel des Originals, dort aber ueber den *ganzen*
    Korpus. Auf einer Top-k-Liste spreizt dieselbe Formel die Gruppe kuenstlich
    und setzt die schlechteste Passage auf exakt null. `max` teilt nur durch
    das Maximum und laesst die Gruppe damit dort, wo sie im Original liegt.
    """
    if not scores:
        return {}
    values = list(scores.values())
    highest = max(values)
    if mode == "max":
        if highest <= 0.0:
            return {key: 1.0 for key in scores}
        return {key: value / highest for key, value in scores.items()}
    lowest = min(values)
    if highest - lowest <= 0.0:
        return {key: 1.0 for key in scores}
    return {
        key: (value - lowest) / (highest - lowest)
        for key, value in scores.items()
    }


def _validate_settings(settings: _SeedSettings) -> None:
    if settings.linking_top_k < 1:
        raise ValueError("linking_top_k must be at least 1")
    if settings.top_k_seed_passages < 1:
        raise ValueError("top_k_seed_passages must be at least 1")
    if settings.passage_node_weight < 0.0:
        raise ValueError("passage_node_weight must not be negative")
    if settings.passage_score_normalization not in PASSAGE_SCORE_NORMALIZATIONS:
        raise ValueError(
            "passage_score_normalization must be one of "
            f"{PASSAGE_SCORE_NORMALIZATIONS}"
        )
    if settings.relation_edge_weight_mode not in RELATION_EDGE_WEIGHT_MODES:
        raise ValueError(
            "relation_edge_weight_mode must be one of "
            f"{RELATION_EDGE_WEIGHT_MODES}"
        )
    if settings.specificity_exponent < 0.0:
        raise ValueError("specificity_exponent must not be negative")
    if settings.passage_instruction not in PASSAGE_INSTRUCTIONS:
        raise ValueError(
            f"passage_instruction must be one of {tuple(PASSAGE_INSTRUCTIONS)}"
        )
    if settings.context_relations not in CONTEXT_RELATION_MODES:
        raise ValueError(
            f"context_relations must be one of {CONTEXT_RELATION_MODES}"
        )
    if settings.context_relation_limit < 0:
        raise ValueError("context_relation_limit must not be negative")

def _personalized_page_rank(
    matrix: PprMatrix,
    personalization: dict[str, float],
    alpha: float,
    max_iter: int = 100,
    tol: float = 1.0e-6,
) -> dict[str, float]:
    """Power iteration over the cached transition matrix.

    Identical to nx.pagerank with `dangling=personalization` - same update,
    same convergence test - but it reuses the matrix instead of rebuilding it
    per call, and fills the restart vector through the index map, which costs
    one write per seed rather than a dict lookup per graph node.
    """
    restart = np.zeros(matrix.order, dtype=float)
    for node_id, weight in personalization.items():
        restart[matrix.index_by_node[node_id]] = weight
    total = restart.sum()
    if total <= 0.0:
        return {}
    restart /= total

    scores = restart.copy()
    for _ in range(max_iter):
        previous = scores
        scores = (
            alpha
            * (
                previous @ matrix.transition
                + previous[matrix.dangling].sum() * restart
            )
            + (1.0 - alpha) * restart
        )
        if np.absolute(scores - previous).sum() < matrix.order * tol:
            break
    # Nodes in a component the seeds cannot reach stay exactly zero, and every
    # caller either iterates the mapping or indexes a key it found there - so
    # dropping them is a smaller result, not a different one.
    return {
        node_id: float(score)
        for node_id, score in zip(matrix.nodelist, scores)
        if score > 0.0
    }


def _render_context(
    entities: list[HippoRag2RankedEntity],
    relations: list[HippoRag2ContextRelation],
    chunks: list[HippoRag2RankedChunk],
    max_characters: int,
    with_entity_descriptions: bool = True,
) -> str:
    """Wortgleich aufgebaut wie `lightRag.retrieval._render_context`.

    Absicht: derselbe Prompt (`_graph_benchmark_prompt` im Benchmark) sieht bei
    beiden Systemen dieselbe Struktur, sodass ein Vergleich der beiden
    Retriever nicht zusaetzlich zwei verschiedene Kontextformate vergleicht.
    Sources stehen zuerst, damit das Zeichenbudget nie die Dokumente
    abschneidet, bevor es an den Faktenblock geht."""
    sections = ["-----Sources-----"]
    sections.extend(
        f"[{item.chunk.document_name}#{item.chunk.position}; score={item.score:.6f}]\n"
        f"{item.chunk.text}"
        for item in chunks
    )
    sections.append("-----Entities-----")
    sections.extend(
        f"{item.name} (ppr_score={item.ppr_score:.6f})"
        + (
            f": {item.description}"
            if with_entity_descriptions and item.description
            else ""
        )
        for item in entities
    )
    if relations:
        sections.append("-----Relationships-----")
        sections.extend(
            f"{item.source_name} <-> {item.target_name} "
            f"(score={item.score:.6f}; origin={item.origin}"
            + (
                f"; keywords={', '.join(item.keywords)}"
                if item.keywords
                else ""
            )
            + f"): {item.description}"
            for item in relations
        )
    return "\n".join(sections)[: max(0, max_characters)]


def get_hippo_rag_2_retriever() -> HippoRag2Retriever:


    return HippoRag2Retriever(
        storage=get_light_rag_storage(),
        # Shared with the HippoRAG 1 module: same cached graph, one pull.
        graph_reader=get_hippo_rag_graph_reader(),
        embedder=getRemoteEmbedder(),
        triple_filter=get_hippo_rag_2_triple_filter(),
        reranker=get_light_rag_reranker(),
        linking_top_k=int(os.getenv("HIPPORAG2_LINKING_TOP_K", "5")),
        damping_factor=float(os.getenv("HIPPORAG2_DAMPING", "0.5")),
        top_k_seed_passages=int(os.getenv("HIPPORAG2_TOP_K_SEED_PASSAGES", "200")),
        passage_node_weight=float(
            os.getenv("HIPPORAG2_PASSAGE_NODE_WEIGHT", "0.05")
        ),
        passage_score_normalization=os.getenv(
            "HIPPORAG2_PASSAGE_SCORE_NORMALIZATION", "min_max"
        ),
        relation_edge_weight_mode=os.getenv(
            "HIPPORAG2_RELATION_EDGE_WEIGHT_MODE",
            DEFAULT_RELATION_EDGE_WEIGHT_MODE,
        ),
        specificity_exponent=float(
            os.getenv("HIPPORAG2_SPECIFICITY_EXPONENT", "1.0")
        ),
        passage_instruction=os.getenv(
            "HIPPORAG2_PASSAGE_INSTRUCTION", "default"
        ),
        rerank_candidate_multiplier=int(
            os.getenv("LIGHTRAG_RERANKER_CANDIDATE_MULTIPLIER", "4")
        ),
        context_relations=os.getenv("HIPPORAG2_CONTEXT_RELATIONS", "expanded"),
        context_relation_limit=int(
            os.getenv("HIPPORAG2_CONTEXT_RELATION_LIMIT", "40")
        ),
    )
