from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


OntologyValidationStatus = Literal[
    "valid",
    "fallback",
    "domain_range_violation",
]
OntologyEvidenceStatus = Literal["grounded", "unverified"]


class RetrievalAssertion(BaseModel):
    """Eine gerichtete, typisierte Aussage aus der Ontologie-Metadatenebene."""

    assertion_id: str
    relation_id: str
    source_entity_id: str
    target_entity_id: str
    source_name: str
    target_name: str
    predicate: str
    validation_status: OntologyValidationStatus = "fallback"
    evidence_status: OntologyEvidenceStatus = "unverified"
    source_chunk_ids: list[str] = Field(default_factory=list)
    ontology_version: str = ""


class AdmittedAssertion(BaseModel):
    """Eine vom Qualitätsgate zugelassene Aussage samt ihrem Gewicht."""

    assertion: RetrievalAssertion
    weight: float = 1.0
    matched_by: list[str] = Field(default_factory=list)


class OntologyChannelDiagnostics(BaseModel):
    """Warum der Ontologiekanal wirkte oder nicht.

    Ohne diese Zahlen ist ein Nullergebnis nicht interpretierbar: Ein
    ausbleibender Effekt kann bedeuten, dass keine Assertions gefunden wurden,
    dass das Gate alle verworfen hat oder dass die vorgeschlagenen Chunks im
    Kandidatenbudget niemanden verdrängt haben. Das sind drei verschiedene
    Befunde und sie gehören getrennt ins Benchmarkresultat."""

    enabled: bool = False
    relation_ids_seen: int = 0
    assertions_loaded: int = 0
    assertions_admitted: int = 0
    rejected_unverified: int = 0
    rejected_validation: int = 0
    rejected_predicate: int = 0
    chunk_candidates: int = 0
    chunks_injected: int = 0
    # Die vom Ontologiekanal vorgeschlagenen Chunk-IDs, um im Nachhinein zu
    # sehen, welche davon das Kandidatenbudget ueberlebt haben.
    selected_chunk_ids: list[str] = Field(default_factory=list)
    candidate_limit: int = 0
    fallback_reason: str | None = None
