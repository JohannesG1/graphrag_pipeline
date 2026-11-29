from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from lightRag.graph_creation import ExtractedEntity, ExtractedRelation
from lightRag.models import IndexingResult


OntologyValidationStatus = Literal[
    "valid",
    "fallback",
    "domain_range_violation",
]
OntologyEvidenceStatus = Literal["grounded", "unverified"]


class OntologyExtractedEntity(ExtractedEntity):
    ontology_types: list[str] = Field(default_factory=list)
    raw_types: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    evidence: str = ""


class OntologyExtractedRelation(ExtractedRelation):
    predicate: str = "related_to"
    proposed_predicate: str = "related_to"
    raw_predicate: str = ""
    validation_status: OntologyValidationStatus = "fallback"
    evidence: str = ""
    evidence_status: OntologyEvidenceStatus = "unverified"


class OntologyExtractedGraph(BaseModel):
    entities: list[OntologyExtractedEntity] = Field(default_factory=list)
    relationships: list[OntologyExtractedRelation] = Field(default_factory=list)


class OntologyEntityMetadata(BaseModel):
    entity_id: str
    canonical_name: str
    primary_type: str = "entity"
    ontology_types: list[str] = Field(default_factory=list)
    raw_types: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    source_chunk_ids: list[str] = Field(default_factory=list)
    ontology_version: str


class OntologyAssertion(BaseModel):
    assertion_id: str
    relation_id: str
    source_entity_id: str
    target_entity_id: str
    source_name: str
    target_name: str
    predicate: str
    proposed_predicate: str
    raw_predicate: str
    description: str
    evidence: str = ""
    validation_status: OntologyValidationStatus
    evidence_status: OntologyEvidenceStatus = "unverified"
    source_chunk_id: str
    ontology_version: str
    description_fragments: list[str] = Field(default_factory=list)
    evidence_quotes: list[str] = Field(default_factory=list)
    source_chunk_ids: list[str] = Field(default_factory=list)


class OntologyClassView(BaseModel):
    key: str
    label: str
    description: str
    parent: str | None = None
    aliases: list[str] = Field(default_factory=list)


class OntologyRelationView(BaseModel):
    key: str
    label: str
    description: str
    domain: list[str] = Field(default_factory=list)
    range: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    symmetric: bool = False


class OntologySchemaView(BaseModel):
    name: str
    version: str
    class_fallback: str
    relation_fallback: str
    class_count: int
    relation_count: int
    classes: list[OntologyClassView] = Field(default_factory=list)
    relations: list[OntologyRelationView] = Field(default_factory=list)


class OntologyIndexingResult(IndexingResult):
    assertions_upserted: int = 0
    fallback_entities: int = 0
    fallback_relations: int = 0
    domain_range_violations: int = 0
    unverified_assertions: int = 0
    skipped_assertions: int = 0
    collapsed_relations: int = 0
