from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from Indexing_onthologie.models import OntologyValidationStatus
from hippoRag2Retrieval.models import HippoRag2Retrieval
from lightRag.models import IndexingResult, LightRagRetrieval
from llm import TokenUsageRecord, TokenUsageTotals
from qasaRetrieval.models import QasaRetrieval


class TypedEntityRecord(BaseModel):
    """Eine Entitaet mit der vollstaendigen Klassenlinie als Labelmenge."""

    entity_id: str
    name: str
    primary_type: str
    lineage_types: list[str] = Field(default_factory=list)
    raw_types: list[str] = Field(default_factory=list)
    source_chunk_ids: list[str] = Field(default_factory=list)


class TypedRelationRecord(BaseModel):
    """Ein gerichteter Fakt, der als typisierte Kante geschrieben wird."""

    source_entity_id: str
    target_entity_id: str
    source_name: str
    target_name: str
    predicate: str
    raw_predicate: str
    validation_status: OntologyValidationStatus
    source_chunk_ids: list[str] = Field(default_factory=list)


class TypedIndexingResult(IndexingResult):
    typed_entities: int = 0
    typed_edges: int = 0
    # Relationen ohne spezifisches Praedikat; sie bleiben allein als RELATED.
    untyped_relations: int = 0
    domain_range_violations: int = 0
    fallback_entities: int = 0
    # Kanten, deren Endpunkt im LightRAG-Graphen fehlt - eine Kennzahl, kein Fehler.
    skipped_edges: int = 0
    # Ein Eintrag je LLM-Aufruf dieses Laufs, in Aufrufreihenfolge; `label`
    # nennt den Anlass, `subject`/`subject_id` bei Zusammenfassungen das Objekt.
    token_usage: list[TokenUsageRecord] = Field(default_factory=list)
    token_totals: TokenUsageTotals = Field(default_factory=TokenUsageTotals)


class TypedQueryTerms(BaseModel):
    entity_types: list[str] = Field(default_factory=list)
    relation_predicates: list[str] = Field(default_factory=list)


AnswerForm = Literal["typed_entity", "literal", "boolean", "unknown"]
AnswerTypeStatus = Literal["predicted", "abstained", "invalid"]


class AnswerTypeHint(BaseModel):
    answer_form: AnswerForm = "unknown"
    target_type: str | None = None
    status: AnswerTypeStatus = "abstained"


class AnswerTypeSelectionSettings(BaseModel):
    enabled: bool = True
    enable_selection: bool = True
    enable_filtering: bool = False
    render_types: bool = True
    min_typed_coverage: float = Field(default=0.5, ge=0.0, le=1.0)
    max_selectivity: float = Field(default=0.5, gt=0.0, le=1.0)
    protected_head_fraction: float = Field(default=0.2, ge=0.0, le=1.0)
    max_promoted_fraction: float = Field(default=0.2, ge=0.0, le=1.0)
    max_filtered_fraction: float = Field(default=0.2, ge=0.0, le=1.0)
    filter_bridge_hops: int = Field(default=2, ge=0, le=10)


class AnswerTypeDiagnostics(BaseModel):
    prediction: AnswerTypeHint = Field(default_factory=AnswerTypeHint)
    settings: AnswerTypeSelectionSettings = Field(
        default_factory=AnswerTypeSelectionSettings
    )
    gate_admitted: bool = False
    selection_applied: bool = False
    filter_applied: bool = False
    types_rendered: bool = False
    fallback_reason: str | None = None
    candidate_count: int = Field(default=0, ge=0)
    typed_candidate_count: int = Field(default=0, ge=0)
    compatible_candidate_count: int = Field(default=0, ge=0)
    typed_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    selectivity: float = Field(default=0.0, ge=0.0, le=1.0)
    information_bits: float = Field(default=0.0, ge=0.0)
    prediction_latency_ms: float = Field(default=0.0, ge=0.0)
    type_lookup_latency_ms: float = Field(default=0.0, ge=0.0)
    prediction_tokens: TokenUsageTotals = Field(default_factory=TokenUsageTotals)
    promoted_entity_ids: list[str] = Field(default_factory=list)
    promoted_relation_ids: list[str] = Field(default_factory=list)
    promoted_path_ids: list[str] = Field(default_factory=list)
    filtered_entity_ids: list[str] = Field(default_factory=list)
    filtered_relation_ids: list[str] = Field(default_factory=list)
    filtered_path_ids: list[str] = Field(default_factory=list)
    filter_reasons: dict[str, int] = Field(default_factory=dict)
    filter_warnings: list[str] = Field(default_factory=list)
    rendered_primary_types: dict[str, str] = Field(default_factory=dict)
    context_changed: bool = False


class LightRagAnswerTypeRetrieval(LightRagRetrieval):
    answer_type: AnswerTypeDiagnostics = Field(
        default_factory=AnswerTypeDiagnostics
    )


class HippoRag2AnswerTypeRetrieval(HippoRag2Retrieval):
    answer_type: AnswerTypeDiagnostics = Field(
        default_factory=AnswerTypeDiagnostics
    )


class QasaAnswerTypeRetrieval(QasaRetrieval):
    answer_type: AnswerTypeDiagnostics = Field(
        default_factory=AnswerTypeDiagnostics
    )
