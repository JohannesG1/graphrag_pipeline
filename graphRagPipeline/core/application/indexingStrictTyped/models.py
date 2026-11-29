from __future__ import annotations

from pydantic import BaseModel, Field

from lightRag.models import IndexingResult, LightRagRelation
from llm import TokenUsageRecord, TokenUsageTotals


class SchemaFilterCounts(BaseModel):
    """Was der harte Schemafilter verworfen hat, getrennt nach Grund.

    Jede Relation zaehlt genau einmal, beim ersten zutreffenden Grund in der
    Reihenfolge der Felder; Entitaeten ebenso."""

    fallback_relations: int = 0
    domain_range_violations: int = 0
    unverified_relations: int = 0
    untyped_endpoint_relations: int = 0
    untyped_entities: int = 0
    isolated_entities: int = 0

    def add(self, other: "SchemaFilterCounts") -> None:
        for name in type(self).model_fields:
            setattr(self, name, getattr(self, name) + getattr(other, name))


class StrictTypedRelation(LightRagRelation):
    """Eine LightRAG-Relation, die unter ihrem Praedikat als eigener Kantentyp liegt.

    `native_type` traegt den Kantentyp (`BORN_IN`), `predicate` den
    Ontologieschluessel. Die Id haengt an Quelle, Praedikat und Ziel, sodass
    zwei Praedikate zwischen denselben Entitaeten zwei Kanten ergeben."""

    predicate: str
    raw_predicates: list[str] = Field(default_factory=list)
    evidence_quotes: list[str] = Field(default_factory=list)


class StrictTypedIndexingResult(IndexingResult):
    # `relations_upserted` zaehlt geschriebene typisierte Kanten.
    typed_entities: int = 0
    # Kanten, deren Endpunkt im Graphen fehlte - eine Kennzahl, kein Fehler.
    skipped_edges: int = 0
    dropped: SchemaFilterCounts = Field(default_factory=SchemaFilterCounts)
    token_usage: list[TokenUsageRecord] = Field(default_factory=list)
    token_totals: TokenUsageTotals = Field(default_factory=TokenUsageTotals)
