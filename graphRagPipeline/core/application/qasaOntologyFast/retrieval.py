"""QASA mit ontologiegefilterter Expansion.

Der Eingriff sitzt im Speicher-Layer, nicht in der Sortierung: Ein
Labelprädikat und eine Kantentypliste im Topologie-Match sorgen dafür, dass
nicht passende Kandidaten gar nicht erst gelesen werden. Beides ist einzeln
abschaltbar; mit beiden Kanälen aus fährt der Endpunkt exakt den nativen Pfad.

Die Zuordnung von Klassenschlüssel auf Neo4j-Label und von Prädikat auf
Kantentyp wird einmal je Prozess aus `db.labels()` und
`db.relationshipTypes()` gelesen und gecacht - geraten wird nichts.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field, replace

from Indexing_onthologie.ontology import HardcodedOntology
from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY
from db.DbConnection import Neo4jConnection, getDbConnection
from indexingTyped.answer_type import (
    get_answer_type_predictor,
    run_answer_type_prediction,
)
from qasaRetrieval.retrieval import QasaRetriever, get_qasa_retriever
from qasaRetrieval.storage import Neo4jQasaGraphReader
from utils.retrieval_budget import measured

from .filters import (
    FastSettings,
    baue_filter,
    loese_filter,
    setze_filter,
)
from .models import QasaOntologyFastRetrieval
from .storage import FilteringQasaGraphReader


def _normalisiert(wert: str) -> str:
    return wert.replace("_", "").replace(" ", "").casefold()


@dataclass
class SchemaZuordnung:
    """Klassenschlüssel -> Label und Prädikat -> Kantentyp, einmal gelesen."""

    labels: dict[str, str] = field(default_factory=dict)
    relation_types: dict[str, str] = field(default_factory=dict)

    @classmethod
    def lesen(
        cls, connection: Neo4jConnection, ontology: HardcodedOntology
    ) -> "SchemaZuordnung":
        vorhandene_labels = {
            _normalisiert(row["label"]): row["label"]
            for row in connection.execute_query(
                "CALL db.labels() YIELD label RETURN label"
            )
        }
        vorhandene_typen = {
            _normalisiert(row["relationshipType"]): row["relationshipType"]
            for row in connection.execute_query(
                "CALL db.relationshipTypes() YIELD relationshipType"
                " RETURN relationshipType"
            )
        }
        return cls(
            labels={
                key: vorhandene_labels[_normalisiert(key)]
                for key in ontology.classes
                if _normalisiert(key) in vorhandene_labels
            },
            relation_types={
                key: vorhandene_typen[_normalisiert(key)]
                for key in ontology.relations
                if _normalisiert(key) in vorhandene_typen
            },
        )


@dataclass
class QasaOntologyFastRetriever:
    """Hülle um QASA; tauscht nur den Graph-Reader gegen den filternden."""

    base: QasaRetriever
    connection: Neo4jConnection
    ontology: HardcodedOntology = field(default=HEAVY_REFINED_ONTOLOGY)
    predictor: object = None
    _zuordnung: SchemaZuordnung | None = field(default=None, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def zuordnung(self) -> SchemaZuordnung:
        if self._zuordnung is not None:
            return self._zuordnung
        with self._lock:
            if self._zuordnung is None:
                self._zuordnung = SchemaZuordnung.lesen(self.connection, self.ontology)
        return self._zuordnung

    def retrieve(
        self, *, question: str, fast: FastSettings, **overrides
    ) -> QasaOntologyFastRetrieval:
        filter_, diagnostics = self._prepare(question, fast)

        gefilterter_retriever = replace(
            self.base,
            graph_reader=FilteringQasaGraphReader(base=self.base.graph_reader),
        )
        token = setze_filter(filter_)
        try:
            base_result = gefilterter_retriever.retrieve(question=question, **overrides)
        finally:
            loese_filter(token)

        values = base_result.model_dump()
        values.update(ontology_fast=diagnostics.as_dict())
        return QasaOntologyFastRetrieval(**values)

    @measured("ontology_filter")
    def _prepare(self, question: str, fast: FastSettings):
        if not fast.aktiv:
            return baue_filter(
                ontology=self.ontology,
                label_map={},
                relation_type_map={},
                target_type=None,
                settings=fast,
            )
        zuordnung = self.zuordnung()
        return baue_filter(
            ontology=self.ontology,
            label_map=zuordnung.labels,
            relation_type_map=zuordnung.relation_types,
            target_type=self._predict_target_type(question),
            settings=fast,
        )

    def _predict_target_type(self, question: str) -> str | None:
        predictor = self.predictor or get_answer_type_predictor()
        run = run_answer_type_prediction(predictor, question)
        return getattr(run.hint, "target_type", None)


_RETRIEVER: QasaOntologyFastRetriever | None = None
_LOCK = threading.Lock()


def get_qasa_ontology_fast_retriever() -> QasaOntologyFastRetriever:
    global _RETRIEVER
    if _RETRIEVER is not None:
        return _RETRIEVER
    with _LOCK:
        if _RETRIEVER is None:
            _RETRIEVER = QasaOntologyFastRetriever(
                base=get_qasa_retriever(),
                connection=getDbConnection(),
            )
    return _RETRIEVER


def clear_qasa_ontology_fast_retriever() -> None:
    global _RETRIEVER
    with _LOCK:
        _RETRIEVER = None
