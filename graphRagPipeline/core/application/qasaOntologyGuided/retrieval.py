"""QASA mit ontologiegefuehrter Frontier-Sortierung.

Komponiert den nativen `QasaRetriever` mit dem vorhandenen Antwortklassen-
Predictor und den Typlabels aus dem `TypedGraphReader`. Der Eingriff ist ein
Faktor auf den Sortierschluessel der Frontier in `_spread`; die Aktivierungen
selbst bleiben unveraendert, gekappt wird nur, wer noch expandieren darf.

Ohne gesetzten `max_frontier_nodes` ist der Kanal weitgehend wirkungslos, weil
dann jeder aktivierte Knoten ohnehin expandiert. Die Antwort meldet das als
`frontier_cap_missing`, damit eine Nullwirkung nicht mit einem nicht
angewandten Mechanismus verwechselt wird.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from Indexing_onthologie.ontology import HardcodedOntology
from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY
from indexingTyped.answer_type import (
    get_answer_type_predictor,
    run_answer_type_prediction,
)
from indexingTyped.graph_reader import TypedGraphReader, get_typed_graph_reader
from qasaRetrieval.models import QasaRetrieval
from qasaRetrieval.retrieval import QasaRetriever, get_qasa_retriever
from utils.retrieval_budget import measured

from .guidance import GuidanceSettings, build_frontier_boost
from .models import QasaOntologyRetrieval


@dataclass
class QasaOntologyRetriever:
    """Duenne Huelle um QASA; alle Retrievalparameter gehen durch."""

    base: QasaRetriever
    typed_graph_reader: TypedGraphReader
    predictor: object = None
    ontology: HardcodedOntology = field(default=HEAVY_REFINED_ONTOLOGY)

    def retrieve(
        self,
        *,
        question: str,
        guidance: GuidanceSettings,
        max_frontier_nodes: int | None = None,
        **overrides,
    ) -> QasaOntologyRetrieval:
        boost, diagnostics = self._prepare(question, guidance)

        if boost is not None and not max_frontier_nodes:
            # Ohne Deckel entscheidet die Reihenfolge nichts; ehrlich melden
            # statt einen Effekt zu behaupten, den es nicht geben kann.
            diagnostics = _with_reason(diagnostics, "frontier_cap_missing")

        base_result = self.base.retrieve(
            question=question,
            max_frontier_nodes=max_frontier_nodes,
            frontier_boost=boost,
            **overrides,
        )
        values = base_result.model_dump()
        values.update(ontology_guidance=diagnostics.as_dict())
        return QasaOntologyRetrieval(**values)

    @measured("ontology_guidance")
    def _prepare(self, question: str, guidance: GuidanceSettings):
        if guidance.mode == "off":
            return build_frontier_boost(
                ontology=self.ontology, entity_types={},
                target_type=None, settings=guidance,
            )
        target = self._predict_target_type(question)
        entity_types = self.typed_graph_reader.get_entity_types()
        return build_frontier_boost(
            ontology=self.ontology,
            entity_types=entity_types,
            target_type=target,
            settings=guidance,
        )

    def _predict_target_type(self, question: str) -> str | None:
        predictor = self.predictor or get_answer_type_predictor()
        run = run_answer_type_prediction(predictor, question)
        return getattr(run.hint, "target_type", None)


def _with_reason(diagnostics, reason: str):
    from dataclasses import replace

    return replace(diagnostics, fallback_reason=reason)


_RETRIEVER: QasaOntologyRetriever | None = None
_LOCK = threading.Lock()


def get_qasa_ontology_retriever() -> QasaOntologyRetriever:
    global _RETRIEVER
    if _RETRIEVER is not None:
        return _RETRIEVER
    with _LOCK:
        if _RETRIEVER is None:
            _RETRIEVER = QasaOntologyRetriever(
                base=get_qasa_retriever(),
                typed_graph_reader=get_typed_graph_reader(),
            )
    return _RETRIEVER


def clear_qasa_ontology_retriever() -> None:
    global _RETRIEVER
    with _LOCK:
        _RETRIEVER = None
