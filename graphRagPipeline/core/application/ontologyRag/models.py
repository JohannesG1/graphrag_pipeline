from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


VERSION = "1.0.0"
ERP = "urn:ontology-rag:erp:"
XSD = "http://www.w3.org/2001/XMLSchema#"


def stable_id(prefix: str, *parts: Any) -> str:
    payload = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return prefix + "-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Finding(Model):
    code: str
    message: str
    severity: Literal["warning", "error"] = "warning"
    subjects: list[str] = Field(default_factory=list)


class OntologyDocument(Model):
    name: str = Field(min_length=1, max_length=500)
    text: str = Field(max_length=10_000_000)
    format: Literal["turtle", "xml"] = "turtle"


class OntologyRequest(Model):
    name: str = Field(min_length=1, max_length=200)
    documents: list[OntologyDocument] = Field(default_factory=list, max_length=32)
    shapes: list[OntologyDocument] = Field(default_factory=list, max_length=16)
    required_capabilities: list[str] = Field(default_factory=list)


class SchemaTerm(Model):
    iri: str
    role: Literal["class", "individual", "object_property", "datatype_property", "annotation_property"]
    labels: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    parents: list[str] = Field(default_factory=list)
    types: list[str] = Field(default_factory=list)
    domains: list[dict[str, Any]] = Field(default_factory=list)
    ranges: list[dict[str, Any]] = Field(default_factory=list)
    inverse: list[str] = Field(default_factory=list)
    characteristics: list[str] = Field(default_factory=list)


class OntologyBundle(Model):
    id: str
    name: str
    compiler_version: str = VERSION
    documents: list[OntologyDocument]
    shapes: list[OntologyDocument] = Field(default_factory=list)
    terms: list[SchemaTerm] = Field(default_factory=list)
    capabilities: dict[str, str] = Field(default_factory=dict)
    findings: list[Finding] = Field(default_factory=list)
    rdf_turtle: str = ""
    shapes_turtle: str = ""


class SourceRequest(Model):
    corpus_id: str = Field(min_length=1, max_length=200)
    source_key: str = Field(min_length=1, max_length=500)
    name: str = Field(min_length=1, max_length=500)
    content: str = Field(min_length=1, max_length=64_000_000)
    format: Literal["markdown", "text", "pdf_base64"] = "markdown"
    release: str | None = None
    assertions: list[SourceAssertion] = Field(default_factory=list, max_length=10000)


class SourceRevision(SourceRequest):
    id: str
    content_hash: str


class SourceBlock(Model):
    id: str
    source_id: str
    text: str
    kind: Literal["heading", "paragraph", "table_row", "step", "notice"]
    parent_id: str | None = None
    heading_path: list[str] = Field(default_factory=list)
    start: int
    end: int
    line: int = 1
    page: int | None = None
    table_id: str | None = None
    cells: dict[str, str] = Field(default_factory=dict)
    context_ids: list[str] = Field(default_factory=list)
    terms: list[str] = Field(default_factory=list)
    embedding: list[float] = Field(default_factory=list)
    quality: Literal["structured", "uncertain"] = "structured"


class Resource(Model):
    id: str
    name: str
    kind: str
    owner_id: str | None = None
    types: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    authority: Literal["document", "ontology"] = "document"
    release: str | None = None
    complete: bool = False
    position: int = 0


class Value(Model):
    kind: Literal["resource", "literal"]
    value: str
    datatype: str | None = None
    language: str | None = None

    @model_validator(mode="after")
    def validate_kind(self):
        if self.kind == "resource" and (self.datatype or self.language):
            raise ValueError("Resource references cannot have a literal datatype")
        if self.language and self.datatype not in (None, "http://www.w3.org/1999/02/22-rdf-syntax-ns#langString"):
            raise ValueError("Language literals require rdf:langString")
        return self


class Fact(Model):
    id: str
    subject: str
    predicate: str
    object: Value
    evidence_ids: list[str] = Field(default_factory=list)
    authority: Literal["document", "ontology"] = "document"
    support: Literal["supported", "unassessed", "unsupported"] = "supported"
    validation: Literal["valid", "unknown", "violation"] = "valid"
    scope: str = ""
    condition: dict[str, Any] | None = None
    polarity: Literal["positive", "negative"] = "positive"


class SourceAssertion(Model):
    """Reviewed source assertion; its quote must resolve to one source block."""

    subject_name: str = Field(min_length=1, max_length=500)
    owner_name: str | None = None
    predicate: str = Field(min_length=1, max_length=1000)
    object: Value
    quote: str = Field(min_length=1, max_length=12000)
    condition: dict[str, Any] | None = None
    polarity: Literal["positive", "negative"] = "positive"


SourceRequest.model_rebuild()
SourceRevision.model_rebuild()


class IndexOptions(Model):
    use_embeddings: bool = True
    extract_with_llm: bool = False
    max_block_characters: int = Field(default=3000, ge=200, le=12000)
    batch_size: int = Field(default=16, ge=1, le=128)
    profile: Literal["erp_manual"] = "erp_manual"
    class_mapping: dict[str, str] = Field(default_factory=dict)
    allow_partial: bool = False


class IndexRequest(Model):
    corpus_id: str = Field(min_length=1, max_length=200)
    source_ids: list[str] = Field(min_length=1, max_length=200)
    bundle_id: str
    options: IndexOptions = Field(default_factory=IndexOptions)


class IndexJob(Model):
    id: str
    request: IndexRequest
    fingerprint: str
    embedding_fingerprint: str = "disabled"
    state: Literal["pending", "running", "succeeded", "failed", "cancelled"] = "pending"
    epoch: int = 0
    lease_until: float = 0
    completed_sources: list[str] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    error: str | None = None
    block_count: int = 0
    resource_count: int = 0
    fact_count: int = 0
    embedding_dimensions: int = 0


class PublicationRequest(Model):
    job_id: str
    expected_snapshot_id: str | None = None


class Publication(Model):
    id: str
    corpus_id: str
    bundle_id: str
    source_ids: list[str]
    fingerprint: str
    embedding_fingerprint: str
    embedding_dimensions: int
    partial: bool = False
    findings: list[Finding] = Field(default_factory=list)


class KeywordTerm(Model):
    text: str = Field(min_length=1, max_length=200)
    match: Literal["identifier_exact", "token_exact", "phrase_exact", "normalized_match"] = "identifier_exact"


class KeywordOptions(Model):
    mode: Literal["off", "auto", "on", "only"] = "auto"
    terms: list[KeywordTerm] = Field(default_factory=list, max_length=12)


class PlanStep(Model):
    predicate: str
    direction: Literal["outgoing", "incoming"] = "outgoing"
    target_types: list[str] = Field(default_factory=list)


class LiteralFilter(Model):
    predicate: str
    operator: Literal["eq", "gt", "ge", "lt", "le"] = "eq"
    value: str


class QueryPlan(Model):
    intent: Literal["lookup", "list", "procedure", "rule", "schema", "graph"] = "lookup"
    anchor_ids: list[str] = Field(default_factory=list, max_length=20)
    owner_id: str | None = None
    schema_iri: str | None = None
    steps: list[PlanStep] = Field(default_factory=list, max_length=2)
    literal_filter: LiteralFilter | None = None


class RetrievalOptions(Model):
    keyword_search: KeywordOptions = Field(default_factory=KeywordOptions)
    ontology_enabled: bool = True
    use_vectors: bool = True
    rerank: bool = False
    candidate_limit: int = Field(default=60, ge=1, le=500)
    max_bundles: int = Field(default=8, ge=1, le=50)
    max_context_tokens: int = Field(default=6000, ge=100, le=32000)
    offset: int = Field(default=0, ge=0)
    page_size: int = Field(default=100, ge=1, le=500)
    include_diagnostics: bool = True


class RetrievalRequest(Model):
    corpus_id: str
    snapshot_id: str | None = None
    bundle_id: str | None = None
    question: str = Field(min_length=1, max_length=6000)
    owner_id: str | None = None
    release: str | None = None
    situation: dict[str, Any] = Field(default_factory=dict)
    plan: QueryPlan | None = None
    options: RetrievalOptions = Field(default_factory=RetrievalOptions)


class EvidenceBundle(Model):
    id: str
    blocks: list[SourceBlock]
    resource_ids: list[str] = Field(default_factory=list)
    fact_ids: list[str] = Field(default_factory=list)
    channels: list[str] = Field(default_factory=list)
    matched_terms: list[str] = Field(default_factory=list)
    score: float = 0


class RetrievalResult(Model):
    snapshot_id: str
    bundle_id: str
    status: Literal["ready", "partial", "needs_clarification", "insufficient_evidence", "conflicting_evidence"]
    query_plan: QueryPlan
    bundles: list[EvidenceBundle] = Field(default_factory=list)
    resources: list[Resource] = Field(default_factory=list)
    facts: list[Fact] = Field(default_factory=list)
    schema_terms: list[SchemaTerm] = Field(default_factory=list)
    missing_context: list[str] = Field(default_factory=list)
    coverage: str = "unknown"
    next_offset: int | None = None
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class AnswerRequest(RetrievalRequest):
    generate: bool = False


class AnswerResult(Model):
    retrieval: RetrievalResult
    answer: str
    citations: list[str] = Field(default_factory=list)
    generated: bool = False
