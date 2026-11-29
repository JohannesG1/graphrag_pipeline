"""Antwortmodell des ontologiegefilterten QASA-Endpunkts."""

from __future__ import annotations

from pydantic import BaseModel, Field

from qasaRetrieval.models import QasaRetrieval


class QasaOntologyFastInfo(BaseModel):
    """Diagnose der beiden Filterkanäle, immer vorhanden."""

    node_filter: bool = False
    edge_filter: bool = False
    applied: bool = False
    fallback_reason: str | None = None
    target_type: str | None = None
    class_depth: int = 0
    admitted_labels: int = 0
    relation_types: int = 0
    typed_relation_types: int = 0


class QasaOntologyFastRetrieval(QasaRetrieval):
    ontology_fast: QasaOntologyFastInfo = Field(default_factory=QasaOntologyFastInfo)
