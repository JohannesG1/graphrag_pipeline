from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

from lightRag.llm import create_light_rag_chat_client
from lightRag.models import (
    LightRagMode,
    LightRagRelation,
    RankedChunk,
    VectorHit,
)
from lightRag.query_analysis import PromptQueryAnalyzer
from lightRag.reranking import get_light_rag_reranker
from lightRag.retrieval import (
    LightRagRetriever,
    _GraphSearchState,
    _QueryAnalysis,
    _RankedGraph,
    _rank_entities,
    _rank_relations,
)
from lightRag.storage import get_light_rag_storage


@dataclass
class _LightRag2State(_GraphSearchState):
    """Zusaetzlich zum Basiszustand: welche Seeds einen Knoten erreicht haben."""

    seed_entity_ids: set[str] = field(default_factory=set)
    reached_by: dict[str, set[str]] = field(default_factory=dict)


@dataclass
class LightRag2Retriever(LightRagRetriever):
    """Dieselbe Pipeline wie LightRAG, mit drei geaenderten Entscheidungen.

    Der Vergleich mit HippoRAG 2 legt drei Stellen offen, an denen die
    LightRAG-Architektur Information wegwirft, die sie bereits hat. Alle drei
    sind reine Retrieval-Aenderungen - derselbe Index, derselbe Graph, kein
    zusaetzlicher LLM-Call.

    1. **Seed-Filterung.** LightRAG nimmt jeden der `top_k` Vektortreffer
       oberhalb von `min_vector_score` als gleichwertigen Einstiegspunkt. Bei
       einem gemessenen Aehnlichkeitsband von 0,75-0,86 greift ein absoluter
       Schwellwert von 0,2 nie, es starten also ~40 kaum unterscheidbare
       Seeds, und jeder zieht Nachbarn und Chunks nach. Hier wird relativ zum
       besten Treffer gekappt, die Zahl gedeckelt und die Restverteilung per
       Softmax geschaerft - dieselbe Loesung, die `hippoRagRetrieval` fuer
       dasselbe Problem schon verwendet.

    2. **Konvergenz statt Maximum.** Die Basis setzt
       `entity_scores[id] = max(propagiert, bisher)`. Eine Entitaet, die von
       drei Seeds erreicht wird, steht damit gleichauf mit einer, die von
       einem erreicht wird - obwohl genau diese Mehrfacherreichbarkeit die
       Bruecke einer Bridge-Frage kennzeichnet. Das Maximum bleibt (es
       verhindert, dass mehrere schwache Zugriffswege sich aufaddieren), aber
       ein gedeckelter Bonus haelt fest, von wie vielen *verschiedenen* Seeds
       ein Knoten erreicht wurde.

    3. **Graphgestuetzte Chunk-Bewertung.** Die Basis bewertet Chunks mit der
       reinen Kosinusaehnlichkeit zur Frage; die unterstuetzenden Graphobjekte
       werden mitgefuehrt, aber nie verrechnet, und ohne Reranker entscheidet
       am Ende die Round-Robin-Reihenfolge. Der Graph grenzt den Suchraum also
       ein, ohne ihn zu ranken. Hier geht die Zahl der unterstuetzenden
       Objekte gedeckelt in den Score ein, und danach wird sortiert. Damit
       das die *Auswahl* und nicht nur die Reihenfolge beeinflusst, wird
       vorher ein groesserer Kandidatenpool geladen und erst nach der
       Gewichtung gekappt.

    Jede Massnahme ist einzeln abschaltbar, damit ihr Beitrag getrennt
    ausgewiesen werden kann; alle drei aus entspricht der Basis.
    """

    # --- 1. Seed-Filterung ---
    enable_seed_filtering: bool = True
    max_seed_entities: int = 10
    # Das Band der Kosinuswerte ist gemessen nur ~0,11 breit (0,75-0,86).
    # Ein Margin, der schmaler ist als dieses Band, laesst im Median zwei
    # Seeds uebrig - das ist keine Filterung mehr, sondern eine Kappung auf
    # den besten Treffer, und der Konvergenzbonus kann dann per Konstruktion
    # nie greifen. Der Margin ist deshalb bewusst grosszuegig; die eigentliche
    # Auswahl trifft die Rangdeckelung `max_seed_entities`.
    seed_score_margin: float = 0.15
    seed_softmax_temperature: float = 0.05

    # --- 1b. Seed-Filterung auf dem globalen Pfad ---
    # In hybrid/mix liefert `_retrieve_from_relations` `top_k` (=40)
    # ungefilterte Relationen, deren Endpunkte anschliessend zu Entitaeten
    # werden. Filtert man nur den lokalen Pfad, verengt man die eine Haelfte
    # des Retrievals und laesst die andere unveraendert - der Kandidatenpool
    # schrumpft, ohne praeziser zu werden. Getrennt schaltbar, damit der
    # Beitrag der beiden Pfade auseinandergehalten werden kann.
    enable_relation_seed_filtering: bool = True
    max_seed_relations: int = 10

    # --- 2. Konvergenzbonus ---
    enable_convergence_bonus: bool = True
    convergence_bonus: float = 0.15
    max_convergence_seeds: int = 3

    # --- 3. Graphgestuetzte Chunk-Bewertung ---
    enable_support_weighting: bool = True
    support_bonus: float = 0.10
    max_support_items: int = 5
    # Die Basis bricht das Laden bei `top_k_chunks` ab. Eine Neubewertung
    # danach kann nur noch umsortieren, nie neu auswaehlen - der Effekt auf
    # Recall waere exakt null. Deshalb wird ein groesserer Pool geladen und
    # erst nach der Gewichtung gekappt. Analog zu
    # `rerank_candidate_multiplier`; groesser = teurer, weil jeder Kandidat
    # sein 2560-dim Embedding mitbringt.
    support_candidate_multiplier: int = 4

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.max_seed_entities < 1:
            raise ValueError("max_seed_entities must be at least 1")
        if self.seed_score_margin < 0.0:
            raise ValueError("seed_score_margin must not be negative")
        if self.seed_softmax_temperature <= 0.0:
            raise ValueError("seed_softmax_temperature must be positive")
        if self.convergence_bonus < 0.0 or self.support_bonus < 0.0:
            raise ValueError("bonus values must not be negative")
        if self.max_convergence_seeds < 1 or self.max_support_items < 1:
            raise ValueError("cap values must be at least 1")
        if self.max_seed_relations < 1:
            raise ValueError("max_seed_relations must be at least 1")
        if self.support_candidate_multiplier < 1:
            raise ValueError(
                "support_candidate_multiplier must be at least 1"
            )

    def _retrieve_expand_and_rank_graph(
        self,
        analysis: _QueryAnalysis,
        mode: LightRagMode,
        top_k: int,
        use_specificity: bool,
    ) -> _RankedGraph:
        # Gleiche Reihenfolge wie in der Basis, nur mit erweitertem Zustand.
        state = _LightRag2State()
        if mode in ("local", "hybrid", "mix"):
            self._retrieve_from_entities(
                state, analysis.embeddings["local"], top_k, use_specificity
            )
        if mode in ("global", "hybrid", "mix"):
            self._retrieve_from_relations(
                state, analysis.embeddings["global"], top_k
            )
        relations = self.storage.get_relations(state.relation_scores.keys())
        self._propagate_relations_to_entities(state, relations)
        if self.enable_convergence_bonus:
            self._apply_convergence_bonus(state, relations)
        entities = self.storage.get_entities(state.entity_scores.keys())
        return _RankedGraph(
            entities=_rank_entities(entities, state, top_k, use_specificity),
            relations=_rank_relations(relations, state, top_k, use_specificity),
        )

    def _retrieve_from_entities(
        self,
        state: _GraphSearchState,
        query_embedding: list[float],
        top_k: int,
        use_specificity: bool,
    ) -> None:
        hits = self.storage.search_entities(
            [query_embedding], top_k, self.min_vector_score
        )
        for entity_id, score in self._select_seeds(hits):
            state.entity_scores[entity_id] = score
            state.entity_matches.setdefault(entity_id, set()).add(
                "low-level-vector"
            )
            if isinstance(state, _LightRag2State):
                state.seed_entity_ids.add(entity_id)
        relations = self.storage.get_relations_for_entities(
            state.entity_scores.keys(),
            limit=top_k * 2,
            use_specificity=use_specificity,
        )
        for relation in relations:
            state.local_relation_ids.append(relation.id)
            endpoint_score = max(
                state.entity_scores.get(relation.source_entity_id, 0.0),
                state.entity_scores.get(relation.target_entity_id, 0.0),
            )
            propagated = self.neighbor_decay * endpoint_score
            state.relation_scores[relation.id] = max(
                propagated, state.relation_scores.get(relation.id, 0.0)
            )
            state.relation_matches.setdefault(relation.id, set()).add(
                "entity-neighbor"
            )

    def _select_seeds(self, hits: list[VectorHit]) -> list[tuple[str, float]]:
        return self._filter_hits(
            hits, self.enable_seed_filtering, self.max_seed_entities
        )

    def _filter_hits(
        self,
        hits: list[VectorHit],
        enabled: bool,
        max_items: int,
    ) -> list[tuple[str, float]]:
        """Relative Kappung, Rangdeckelung und Softmax-Schaerfung.

        Der beste Treffer behaelt seinen Originalscore, damit die Skala mit
        dem relationsbasierten Pfad vergleichbar bleibt - eine auf Summe 1
        normierte Verteilung waere gegenueber den rohen Kosinuswerten aus
        `search_relations` nicht mehr kommensurabel."""
        if not hits:
            return []
        if not enabled:
            return [(hit.id, hit.score) for hit in hits]
        best = max(hit.score for hit in hits)
        kept = [
            hit for hit in hits if hit.score >= best - self.seed_score_margin
        ][:max_items]
        return [
            (
                hit.id,
                best
                * math.exp(
                    (hit.score - best) / self.seed_softmax_temperature
                ),
            )
            for hit in kept
        ]

    def _retrieve_from_relations(
        self,
        state: _GraphSearchState,
        query_embedding: list[float],
        top_k: int,
    ) -> None:
        hits = self.storage.search_relations(
            [query_embedding], top_k, self.min_vector_score
        )
        for relation_id, score in self._filter_hits(
            hits, self.enable_relation_seed_filtering, self.max_seed_relations
        ):
            state.global_relation_ids.append(relation_id)
            state.relation_scores[relation_id] = max(
                score, state.relation_scores.get(relation_id, 0.0)
            )
            state.relation_matches.setdefault(relation_id, set()).add(
                "high-level-vector"
            )

    def _apply_convergence_bonus(
        self, state: _LightRag2State, relations: list[LightRagRelation]
    ) -> None:
        """Zaehlt, von wie vielen verschiedenen Seeds ein Knoten erreicht wird.

        Bei einer Bridge-Frage ist die gesuchte Zwischenentitaet der Knoten,
        den beide Frageanker erreichen. Das Maximum in der Basis verwirft
        genau diese Information."""
        reached: dict[str, set[str]] = {}
        seeds = state.seed_entity_ids
        for relation in relations:
            source = relation.source_entity_id
            target = relation.target_entity_id
            if source in seeds and target not in seeds:
                reached.setdefault(target, set()).add(source)
            elif target in seeds and source not in seeds:
                reached.setdefault(source, set()).add(target)
        state.reached_by = reached
        for entity_id, origins in reached.items():
            if entity_id not in state.entity_scores:
                continue
            count = min(len(origins), self.max_convergence_seeds)
            if count < 2:
                continue
            state.entity_scores[entity_id] = min(
                1.0,
                state.entity_scores[entity_id]
                * (1.0 + self.convergence_bonus * (count - 1)),
            )
            state.entity_matches.setdefault(entity_id, set()).add(
                f"convergence:{count}"
            )

    def _load_ranked_chunks(
        self,
        selected_ids: list[str],
        supporting_items: dict[str, list[str]],
        vector_chunk_ids: set[str],
        query_embedding: list[float],
        top_k_chunks: int,
    ) -> list[RankedChunk]:
        if not self.enable_support_weighting:
            return super()._load_ranked_chunks(
                selected_ids,
                supporting_items,
                vector_chunk_ids,
                query_embedding,
                top_k_chunks,
            )
        # Groesserer Pool, damit die Gewichtung die Auswahl beeinflussen kann
        # und nicht nur die bereits gekappte Liste umsortiert.
        pool_size = min(
            len(selected_ids),
            top_k_chunks * self.support_candidate_multiplier,
        )
        candidates = super()._load_ranked_chunks(
            selected_ids,
            supporting_items,
            vector_chunk_ids,
            query_embedding,
            max(pool_size, top_k_chunks),
        )
        rescored = [
            item.model_copy(update={"score": self._support_score(item)})
            for item in candidates
        ]
        # Erst hier entsteht ueberhaupt eine Rangfolge nach Score - die Basis
        # gibt die Round-Robin-Reihenfolge unveraendert weiter.
        rescored.sort(key=lambda item: (-item.score, item.chunk.id))
        return rescored[:top_k_chunks]

    def _support_score(self, item: RankedChunk) -> float:
        extra = min(len(item.supporting_item_ids), self.max_support_items) - 1
        if extra <= 0:
            return item.score
        return min(1.0, item.score * (1.0 + self.support_bonus * extra))


def get_light_rag_2_retriever() -> LightRag2Retriever:
    from utils.embedding import getRemoteEmbedder

    chat_client = create_light_rag_chat_client()
    return LightRag2Retriever(
        storage=get_light_rag_storage(),
        query_analyzer=PromptQueryAnalyzer(chat_client),
        embedder=getRemoteEmbedder(),
        reranker=get_light_rag_reranker(),
        min_vector_score=float(os.getenv("LIGHTRAG_MIN_VECTOR_SCORE", "0.2")),
        rerank_candidate_multiplier=int(
            os.getenv("LIGHTRAG_RERANKER_CANDIDATE_MULTIPLIER", "4")
        ),
        max_seed_entities=int(os.getenv("LIGHTRAG2_MAX_SEED_ENTITIES", "10")),
        seed_score_margin=float(
            os.getenv("LIGHTRAG2_SEED_SCORE_MARGIN", "0.08")
        ),
        seed_softmax_temperature=float(
            os.getenv("LIGHTRAG2_SEED_SOFTMAX_TEMPERATURE", "0.05")
        ),
        convergence_bonus=float(
            os.getenv("LIGHTRAG2_CONVERGENCE_BONUS", "0.15")
        ),
        support_bonus=float(os.getenv("LIGHTRAG2_SUPPORT_BONUS", "0.10")),
        max_seed_relations=int(os.getenv("LIGHTRAG2_MAX_SEED_RELATIONS", "10")),
        support_candidate_multiplier=int(
            os.getenv("LIGHTRAG2_SUPPORT_CANDIDATE_MULTIPLIER", "4")
        ),
    )
