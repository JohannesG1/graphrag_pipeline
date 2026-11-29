"""Antwortmodell des ontologiegefuehrten QASA-Endpunkts."""

from __future__ import annotations

from pydantic import BaseModel, Field

from qasaRetrieval.models import QasaRetrieval


class QasaOntologyGuidance(BaseModel):
    """Diagnose des Ontologiekanals, immer vorhanden."""

    mode: str = "off"
    strength: float = 0.0
    applied: bool = False
    fallback_reason: str | None = None
    target_type: str | None = None
    effective_target_type: str | None = None
    class_depth: int = 0
    typed_entities: int = 0
    matching_entities: int = 0


class QasaOntologyRetrieval(QasaRetrieval):
    ontology_guidance: QasaOntologyGuidance = Field(
        default_factory=QasaOntologyGuidance
    )
