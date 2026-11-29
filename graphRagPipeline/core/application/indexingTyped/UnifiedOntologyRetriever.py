from __future__ import annotations

"""Ontologiesteuerung an allen drei Stellen eines HippoRAG-2-Laufs.

Der Pfad-Prior wirkt vor dem Walk auf den Restartvektor, die signaturbasierte
Kantengewichtung waehrend des Walks auf die Uebergangsmatrix, das
Antworttyp-Gate nach dem Walk auf die Ergebnisliste. Die drei veraendern
disjunkte Eingaben desselben PPR-Aufrufs und sind deshalb kombinierbar, ohne
einen der bestehenden Retriever zu aendern - diese Datei verdrahtet sie nur.

Drei Dinge unterscheiden die Kombination von drei Einzellaeufen:

1. **Eine Vorhersage je Groesse statt zweier.** Fragetyp und Antworttyp
   brauchen mehrere Stufen gemeinsam; einzeln gefahren sagt jeder Endpunkt sie
   fuer sich vorher. Hier bestimmt der Aufrufer sie einmal und reicht sie
   durch; das Gate bekommt den fertigen Hint ueber
   `_PrecomputedAnswerTypePredictor` statt eines zweiten LLM-Aufrufs. Die
   echten Kosten dieser einen Vorhersage stehen danach in der Diagnostik, die
   sonst die Kosten des Gate-eigenen Aufrufs zeigen wuerde.
2. **Prior-Seeds sind im Nachfilter Anker.** `_mix_seed_nodes` gibt einem
   Knoten ohne nativen Seed den Typ `phrase`, und genau diese Knoten sammelt
   `HippoRag2AnswerTypeRetriever` als Anker des Bridge-Korridors. Ein vom
   Prior eingebrachter Startknoten kann vom Gate also nicht wegfallen. Das
   faellt hier ohne Zutun an, ist aber die Eigenschaft, an der eine spaetere
   Aenderung an `_mix_seed_nodes` zuerst bricht.
3. **Jede Stufe bleibt einzeln abschaltbar.** `prior_restart_weight = 0`,
   `signature_weights.mode = "off"` und `answer_type.enabled = false` sind je
   ein exakter No-op; alle drei zusammen ergeben denselben Lauf wie
   `/indexingTyped/retrieve`. Ohne diese Eigenschaft liesse sich ein Effekt
   der Kombination keiner der drei Stufen zuordnen.
"""

import threading
from dataclasses import dataclass

from pydantic import Field

from Indexing_onthologie.ontology import HardcodedOntology
from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY
from hippoRag2Retrieval.models import HippoRag2Overrides, HippoRag2Retrieval
from hippoRag2Retrieval.retrieval import get_hippo_rag_2_retriever
from lightragOntPriorRetrieval import OntologyPathPrior
from llm import TokenUsageTotals

from .AnswerTypeRetrievers import HippoRag2AnswerTypeRetriever
from .answer_type import PredictionRun
from .graph_reader import TypedGraphReader, get_typed_graph_reader
from .HippoRag2TypedRetriever import (
    HippoRag2PriorDiagnostics,
    HippoRag2PriorRetrieval,
    HippoRag2PriorRetriever,
    _base_fields,
)
from .models import (
    AnswerTypeDiagnostics,
    AnswerTypeHint,
    AnswerTypeSelectionSettings,
)
from .signature_weights import (
    SignatureWeightDiagnostics,
    SignatureWeightSettings,
    profile_from,
)
from .SignatureWeightRetriever import (
    _ACTIVE,
    HippoRag2SignatureWeightRetriever,
)


class HippoRag2UnifiedRetrieval(HippoRag2Retrieval):
    """Ein Ergebnis mit der Diagnostik aller drei Stufen nebeneinander.

    Getrennte Bloecke statt eines gemeinsamen: nur so laesst sich im Sweep
    ablesen, welche Stufe in einer Frage ueberhaupt gegriffen hat.
    """

    prior: HippoRag2PriorDiagnostics
    signature_weights: SignatureWeightDiagnostics = Field(
        default_factory=SignatureWeightDiagnostics
    )
    answer_type: AnswerTypeDiagnostics = Field(
        default_factory=AnswerTypeDiagnostics
    )


@dataclass
class HippoRag2PriorSignatureRetriever(
    HippoRag2SignatureWeightRetriever, HippoRag2PriorRetriever
):
    """Prior im Restartvektor, Signaturgewichte in der Uebergangsmatrix.

    Die MRO nimmt `retrieve_with_prior` von der Priorklasse und
    `_run_personalized_page_rank` von der Gewichtungsklasse. Beide bleiben
    unveraendert: der Prior mischt die Seeds und stoesst den Walk an, der Walk
    liest dann die gewichtete Matrix statt der nativen.
    """

    def retrieve_with_prior_and_signature_weights(
        self,
        question: str,
        prior_prediction: OntologyPathPrior,
        question_type: str,
        answer_type_hint: AnswerTypeHint,
        top_k_entities: int = 60,
        top_k_chunks: int = 5,
        max_context_characters: int = 30_000,
        enable_rerank: bool = True,
        enable_triple_filter: bool = True,
        overrides: HippoRag2Overrides | None = None,
        prior_restart_weight: float | None = None,
        weight_settings: SignatureWeightSettings | None = None,
    ) -> tuple[HippoRag2PriorRetrieval, SignatureWeightDiagnostics]:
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
        # Die ContextVar statt eines Feldes, weil der Retriever ein Singleton
        # ist und die Benchmark-Worker ihn nebenlaeufig benutzen.
        token = _ACTIVE.set(active)
        try:
            walk = self.retrieve_with_prior(
                question=question,
                prior_prediction=prior_prediction,
                top_k_entities=top_k_entities,
                top_k_chunks=top_k_chunks,
                max_context_characters=max_context_characters,
                enable_rerank=enable_rerank,
                enable_triple_filter=enable_triple_filter,
                overrides=overrides,
                prior_restart_weight=prior_restart_weight,
            )
        finally:
            _ACTIVE.reset(token)
        return walk, diagnostics


@dataclass
class _PrecomputedAnswerTypePredictor:
    """Gibt einen bereits bestimmten Hint zurueck, ohne das Modell zu fragen.

    Damit laeuft `HippoRag2AnswerTypeRetriever` unveraendert, verursacht aber
    keinen zweiten Antworttyp-Aufruf neben dem der Gewichtungsstufe.
    """

    hint: AnswerTypeHint

    def predict(self, question: str) -> AnswerTypeHint:
        return self.hint


@dataclass
class _UnifiedWalkAdapter:
    """Reicht den kombinierten Walk unter der `retrieve`-Signatur durch, die
    `HippoRag2AnswerTypeRetriever` von seinem `base` erwartet.

    Der Umweg ueber einen Adapter haelt die Nachfilterlogik an genau einer
    Stelle: das Gate sieht einen gewoehnlichen HippoRAG-2-Retriever und weiss
    nichts von Prior oder Gewichtung.
    """

    retriever: HippoRag2PriorSignatureRetriever
    prior_prediction: OntologyPathPrior
    question_type: str
    answer_type_hint: AnswerTypeHint
    prior_restart_weight: float | None = None
    weight_settings: SignatureWeightSettings | None = None
    walk: HippoRag2PriorRetrieval | None = None
    signature_weights: SignatureWeightDiagnostics | None = None

    @property
    def storage(self):
        return self.retriever.storage

    def settings_for(self, overrides: HippoRag2Overrides | None = None):
        return self.retriever.settings_for(overrides)

    def retrieve(
        self,
        question: str,
        top_k_entities: int = 60,
        top_k_chunks: int = 5,
        max_context_characters: int = 30_000,
        enable_rerank: bool = True,
        enable_triple_filter: bool = True,
        overrides: HippoRag2Overrides | None = None,
    ) -> HippoRag2PriorRetrieval:
        walk, diagnostics = (
            self.retriever.retrieve_with_prior_and_signature_weights(
                question=question,
                prior_prediction=self.prior_prediction,
                question_type=self.question_type,
                answer_type_hint=self.answer_type_hint,
                top_k_entities=top_k_entities,
                top_k_chunks=top_k_chunks,
                max_context_characters=max_context_characters,
                enable_rerank=enable_rerank,
                enable_triple_filter=enable_triple_filter,
                overrides=overrides,
                prior_restart_weight=self.prior_restart_weight,
                weight_settings=self.weight_settings,
            )
        )
        self.walk = walk
        self.signature_weights = diagnostics
        return walk


@dataclass
class HippoRag2UnifiedRetriever:
    """Faehrt die drei Stufen in einem Lauf und fuehrt ihre Diagnostik zusammen."""

    base: HippoRag2PriorSignatureRetriever
    typed_graph_reader: TypedGraphReader
    ontology: HardcodedOntology = HEAVY_REFINED_ONTOLOGY

    def retrieve(
        self,
        question: str,
        prior_prediction: OntologyPathPrior,
        question_type: str,
        answer_type_prediction: PredictionRun,
        top_k_entities: int = 60,
        top_k_chunks: int = 5,
        max_context_characters: int = 30_000,
        enable_rerank: bool = True,
        enable_triple_filter: bool = True,
        overrides: HippoRag2Overrides | None = None,
        prior_restart_weight: float | None = None,
        weight_settings: SignatureWeightSettings | None = None,
        answer_type_settings: AnswerTypeSelectionSettings | None = None,
    ) -> HippoRag2UnifiedRetrieval:
        if not question or not question.strip():
            raise ValueError("question must be non-empty")
        adapter = _UnifiedWalkAdapter(
            retriever=self.base,
            prior_prediction=prior_prediction,
            question_type=question_type,
            answer_type_hint=answer_type_prediction.hint,
            prior_restart_weight=prior_restart_weight,
            weight_settings=weight_settings,
        )
        gate = HippoRag2AnswerTypeRetriever(
            base=adapter,
            predictor=_PrecomputedAnswerTypePredictor(
                answer_type_prediction.hint
            ),
            typed_graph_reader=self.typed_graph_reader,
            ontology=self.ontology,
        )
        gated = gate.retrieve(
            question=question,
            top_k_entities=top_k_entities,
            top_k_chunks=top_k_chunks,
            max_context_characters=max_context_characters,
            enable_rerank=enable_rerank,
            enable_triple_filter=enable_triple_filter,
            overrides=overrides,
            answer_type_settings=answer_type_settings,
        )
        walk = adapter.walk
        if walk is None:
            raise RuntimeError("Unified retrieval did not run the walk")
        values = gated.model_dump()
        values.pop("prior", None)
        values.pop("signature_weights", None)
        values.pop("answer_type", None)
        return HippoRag2UnifiedRetrieval(
            **values,
            prior=walk.prior,
            signature_weights=(
                adapter.signature_weights or SignatureWeightDiagnostics()
            ),
            answer_type=_with_real_prediction_cost(
                gated.answer_type, answer_type_prediction
            ),
        )


def _with_real_prediction_cost(
    diagnostics: AnswerTypeDiagnostics,
    prediction: PredictionRun,
) -> AnswerTypeDiagnostics:
    """Traegt die Kosten der einen geteilten Vorhersage nach.

    Das Gate hat den Hint hier fertig bekommen und wuerde sonst Latenz null
    und null Tokens melden - eine Kostenaussage, die den Lauf zu guenstig
    darstellt.
    """
    return diagnostics.model_copy(
        update={
            "prediction_latency_ms": prediction.latency_ms,
            "prediction_tokens": prediction.tokens,
        }
    )


def empty_prediction(hint: AnswerTypeHint | None = None) -> PredictionRun:
    """Ein Vorhersagelauf ohne Modellaufruf - fuer uebersteuerte oder
    abgeschaltete Stufen."""
    return PredictionRun(
        hint=hint or AnswerTypeHint(),
        latency_ms=0.0,
        tokens=TokenUsageTotals(),
    )


_UNIFIED_RETRIEVERS: dict[tuple[bool, str, HardcodedOntology], HippoRag2UnifiedRetriever] = {}
_RETRIEVER_LOCK = threading.Lock()


def get_unified_ontology_retriever(
    enable_typed_query: bool = True,
    weight_settings: SignatureWeightSettings | None = None,
    ontology: HardcodedOntology = HEAVY_REFINED_ONTOLOGY,
) -> HippoRag2UnifiedRetriever:
    """Wie beim Gewichtungsretriever gehen die Parameter in den Cacheschluessel.

    Sonst liefert eine zweite Zelle den Retriever der ersten und damit deren
    Matrixcache zurueck.
    """
    settings = weight_settings or SignatureWeightSettings()
    key = (enable_typed_query, settings.cache_key(), ontology)
    cached = _UNIFIED_RETRIEVERS.get(key)
    if cached is not None:
        return cached
    with _RETRIEVER_LOCK:
        if key not in _UNIFIED_RETRIEVERS:
            base = get_hippo_rag_2_retriever()
            reader = get_typed_graph_reader(ontology)
            _UNIFIED_RETRIEVERS[key] = HippoRag2UnifiedRetriever(
                base=HippoRag2PriorSignatureRetriever(
                    **_base_fields(base),
                    enable_typed_query=enable_typed_query,
                    typed_graph_reader=reader,
                    ontology=ontology,
                    weight_settings=settings,
                ),
                typed_graph_reader=reader,
                ontology=ontology,
            )
    return _UNIFIED_RETRIEVERS[key]


def clear_unified_ontology_retrievers() -> None:
    with _RETRIEVER_LOCK:
        _UNIFIED_RETRIEVERS.clear()
