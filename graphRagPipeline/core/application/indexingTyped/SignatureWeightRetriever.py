from __future__ import annotations

"""HippoRAG 2 mit ontologiegefuehrten Kantengewichten im PPR-Walk.

Eingriffspunkt: die Uebergangsmatrix, *vor* dem Walk. Nicht der Restartvektor
(das ist der Ontologie-Prior) und nicht die Trefferliste danach (das war der
OGR-Kanal, gemessen negativ). Damit haengt das Verfahren an keiner der beiden
Trichterstufen des Priors - es braucht weder einen geerdeten Anker noch eine
Praedikatvorhersage und wirkt in jeder Frage, die ueberhaupt einen Walk
bekommt.

Der Zustand je Anfrage laeuft ueber eine ContextVar statt ueber ein Feld: der
Retriever ist ein prozessweites Singleton und wird von den Benchmark-Workern
nebenlaeufig benutzt. Dasselbe Muster benutzt bereits der OGR-Retriever.
"""

import threading
import time
from contextvars import ContextVar
from dataclasses import dataclass, field

import numpy as np
from pydantic import Field

from Indexing_onthologie.ontology import HardcodedOntology
from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY
from hippoRag2Retrieval.graph_cache import get_ppr_graph
from hippoRag2Retrieval.models import (
    HippoRag2Overrides,
    HippoRag2Retrieval,
    HippoRag2SeedNode,
)
from hippoRag2Retrieval.retrieval import (
    _SeedSettings,
    _personalized_page_rank,
    get_hippo_rag_2_retriever,
)

from .HippoRag2TypedRetriever import HippoRag2TypedRetriever, _base_fields
from .graph_reader import TypedGraphReader, get_typed_graph_reader
from .models import AnswerTypeHint
from .signature_weights import (
    EdgeGroupIndex,
    SignatureWeightDiagnostics,
    SignatureWeightSettings,
    WeightProfile,
    build_group_index,
    build_pair_signatures,
    describe_groups,
    entries_summary,
    multiplier_table,
    profile_from,
    resolve_multipliers,
)


GROUP_ATTACHMENT_KEY = "signature_weights.groups"


class HippoRag2SignatureWeightRetrieval(HippoRag2Retrieval):
    signature_weights: SignatureWeightDiagnostics = Field(
        default_factory=SignatureWeightDiagnostics
    )


@dataclass(frozen=True)
class _ActiveWeights:
    cache_key: str
    multipliers: np.ndarray


_ACTIVE: ContextVar[_ActiveWeights | None] = ContextVar(
    "signature_weight_multipliers", default=None
)


@dataclass
class HippoRag2SignatureWeightRetriever(HippoRag2TypedRetriever):
    """Gewichtet die Kanten der Uebergangsmatrix nach Signaturkompatibilitaet.

    `weight_settings.mode == "off"` ist ein exakter No-op: es wird gar keine
    gewichtete Matrix gebaut, sondern der native Pfad genommen. Ohne diese
    Eigenschaft waere die Kontrollzelle keine Kontrolle.
    """

    typed_graph_reader: TypedGraphReader | None = None
    ontology: HardcodedOntology = HEAVY_REFINED_ONTOLOGY
    weight_settings: SignatureWeightSettings = field(
        default_factory=SignatureWeightSettings
    )

    def retrieve_with_signature_weights(
        self,
        question: str,
        question_type: str,
        answer_type_hint: AnswerTypeHint,
        top_k_entities: int = 60,
        top_k_chunks: int = 5,
        max_context_characters: int = 30_000,
        enable_rerank: bool = True,
        enable_triple_filter: bool = True,
        overrides: HippoRag2Overrides | None = None,
        weight_settings: SignatureWeightSettings | None = None,
    ) -> HippoRag2SignatureWeightRetrieval:
        if not question or not question.strip():
            raise ValueError("question must be non-empty")
        if top_k_entities < 1 or top_k_chunks < 1:
            raise ValueError("top_k_entities and top_k_chunks must be at least 1")
        settings = weight_settings or self.weight_settings
        if settings.min_multiplier > settings.max_multiplier:
            raise ValueError("min_multiplier must not exceed max_multiplier")

        profile = profile_from(question_type, answer_type_hint)
        diagnostics = SignatureWeightDiagnostics(
            mode=settings.mode,
            question_type=profile.question_type,
            answer_type=profile.answer_type,
            answer_type_status=answer_type_hint.status,
            settings=settings,
        )
        active, diagnostics = self._prepare_weights(
            profile, settings, diagnostics
        )
        token = _ACTIVE.set(active)
        try:
            native = super().retrieve(
                question=question,
                top_k_entities=top_k_entities,
                top_k_chunks=top_k_chunks,
                max_context_characters=max_context_characters,
                enable_rerank=enable_rerank,
                enable_triple_filter=enable_triple_filter,
                overrides=overrides,
            )
        finally:
            _ACTIVE.reset(token)
        return HippoRag2SignatureWeightRetrieval(
            **native.model_dump(),
            signature_weights=diagnostics,
        )

    def _run_personalized_page_rank(
        self,
        seeds: list[HippoRag2SeedNode],
        settings: _SeedSettings | None = None,
    ) -> tuple[dict[str, float], frozenset[str]]:
        active = _ACTIVE.get()
        if active is None:
            return super()._run_personalized_page_rank(seeds, settings)
        settings = settings or self.settings_for()
        ppr_graph = get_ppr_graph(self.graph_reader, self.passage_edge_weight)
        matrix = ppr_graph.matrix_with_multipliers(
            settings.relation_edge_weight_mode,
            active.cache_key,
            active.multipliers,
        )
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

    def _prepare_weights(
        self,
        profile: WeightProfile,
        settings: SignatureWeightSettings,
        diagnostics: SignatureWeightDiagnostics,
    ) -> tuple[_ActiveWeights | None, SignatureWeightDiagnostics]:
        if settings.mode == "off":
            return None, diagnostics.model_copy(
                update={"fallback_reason": "mode_off"}
            )
        if self.typed_graph_reader is None:
            return None, diagnostics.model_copy(
                update={"fallback_reason": "no_typed_graph_reader"}
            )
        if profile.answer_type is None and profile.question_type != "comparison":
            # Ohne Antworttyp und ohne Vergleichsregel waere jeder Faktor 1,0 -
            # dann ist der native Pfad nicht nur gleichwertig, sondern billiger.
            return None, diagnostics.model_copy(
                update={"fallback_reason": "no_usable_query_signal"}
            )

        started_at = time.monotonic()
        ppr_graph = get_ppr_graph(self.graph_reader, self.passage_edge_weight)
        index = self._group_index(ppr_graph)
        if index.group_signatures == ():
            return None, diagnostics.model_copy(
                update={
                    "fallback_reason": "no_typed_edges_in_graph",
                    "graph_edge_entries": int(index.group_of_entry.shape[0]),
                }
            )
        table = multiplier_table(
            index.group_signatures, profile, settings, self.ontology
        )
        multipliers = resolve_multipliers(index, table)
        boosted, penalized, neutral, largest, smallest = entries_summary(
            multipliers
        )
        if boosted == 0 and penalized == 0:
            return None, diagnostics.model_copy(
                update={
                    "fallback_reason": "no_edge_affected",
                    "graph_edge_entries": int(multipliers.shape[0]),
                    "typed_edge_entries": index.typed_entries,
                    "signature_groups": len(index.group_signatures),
                }
            )
        cache_key = (
            f"{self.ontology.name}:{self.ontology.version}|"
            f"{settings.cache_key()}|{profile.key()}"
        )
        updated = diagnostics.model_copy(
            update={
                "applied": True,
                "graph_edge_entries": int(multipliers.shape[0]),
                "typed_edge_entries": index.typed_entries,
                "signature_groups": len(index.group_signatures),
                "boosted_entries": boosted,
                "penalized_entries": penalized,
                "neutral_entries": neutral,
                "max_multiplier_applied": largest,
                "min_multiplier_applied": smallest,
                "matrix_cache_key": cache_key,
                "build_latency_ms": (time.monotonic() - started_at) * 1000.0,
                "top_groups": describe_groups(
                    index, table, settings.max_reported_groups
                ),
            }
        )
        return _ActiveWeights(cache_key, multipliers), updated

    def _group_index(self, ppr_graph) -> EdgeGroupIndex:
        """Signaturgruppen je Graph, nicht je Anfrage.

        Die eine Python-Schleife ueber alle Kanteneintraege steckt hier drin.
        Sie haengt am gecachten Graphen und wird mit ihm verworfen; eine
        Neuindexierung aendert dessen Cacheschluessel und damit auch diese
        Zuordnung.
        """

        def build() -> EdgeGroupIndex:
            reader = self.typed_graph_reader
            pairs = build_pair_signatures(
                reader.get_typed_adjacency(),
                reader.get_entity_types(),
                self.ontology,
            )
            rows, cols = ppr_graph.nonzero_endpoints()
            return build_group_index(
                ppr_graph.nodelist(), rows, cols, pairs
            )

        attachment_key = (
            f"{GROUP_ATTACHMENT_KEY}:{self.ontology.name}:{self.ontology.version}"
        )
        return ppr_graph.attachment(attachment_key, build)


_RETRIEVERS: dict[tuple[bool, str], HippoRag2SignatureWeightRetriever] = {}
_RETRIEVER_LOCK = threading.Lock()


def get_signature_weight_retriever(
    enable_typed_query: bool = True,
    weight_settings: SignatureWeightSettings | None = None,
) -> HippoRag2SignatureWeightRetriever:
    settings = weight_settings or SignatureWeightSettings()
    key = (enable_typed_query, settings.cache_key())
    cached = _RETRIEVERS.get(key)
    if cached is not None:
        return cached
    with _RETRIEVER_LOCK:
        if key not in _RETRIEVERS:
            base = get_hippo_rag_2_retriever()
            _RETRIEVERS[key] = HippoRag2SignatureWeightRetriever(
                **_base_fields(base),
                enable_typed_query=enable_typed_query,
                typed_graph_reader=get_typed_graph_reader(),
                weight_settings=settings,
            )
    return _RETRIEVERS[key]


def clear_signature_weight_retrievers() -> None:
    with _RETRIEVER_LOCK:
        _RETRIEVERS.clear()
