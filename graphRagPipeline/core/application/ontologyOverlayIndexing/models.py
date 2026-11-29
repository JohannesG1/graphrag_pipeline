from __future__ import annotations

from pydantic import Field

from lightRag.models import IndexingResult
from llm import TokenUsageRecord, TokenUsageTotals


ONTOLOGY_OVERLAY_INDEX_VERSION = 1


class OntologyOverlayIndexingResult(IndexingResult):
    ontology_name: str
    ontology_version: str
    overlay_index_version: int = ONTOLOGY_OVERLAY_INDEX_VERSION
    base_document_reused: bool = False
    chunks_annotated: int = 0
    overlay_entity_candidates: int = 0
    overlay_relation_candidates: int = 0
    overlay_entities_matched: int = 0
    overlay_relations_matched: int = 0
    overlay_entities_specific: int = 0
    typed_entities: int = 0
    typed_edges: int = 0
    assertions_upserted: int = 0
    fallback_entities: int = 0
    fallback_relations: int = 0
    untyped_relations: int = 0
    domain_range_violations: int = 0
    unverified_assertions: int = 0
    skipped_overlay_entities: int = 0
    skipped_overlay_relations: int = 0
    skipped_typed_edges: int = 0
    token_usage: list[TokenUsageRecord] = Field(default_factory=list)
    token_totals: TokenUsageTotals = Field(default_factory=TokenUsageTotals)
