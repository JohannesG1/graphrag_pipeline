"""Schemaloses MACH-spezifisches Indexing: BHB-Chunker, Tabellenzeilen und MACH-Zweischritt ohne Ontologie-Overlay."""
from __future__ import annotations

import os
from dataclasses import dataclass

from pydantic import Field

from lightRag.LightRagDocumentProcessor import (
    EmbeddingService,
    LightRagDocumentProcessor,
    keyed_lock,
    sha256,
    stable_id,
)
from lightRag.graph_creation import canonical_name
from lightRag.llm import create_light_rag_chat_client
from lightRag.models import IndexingResult
from lightRag.storage import LightRagStorage, get_light_rag_storage
from lightRag.summarization import DescriptionAccumulator, PromptDescriptionSummarizer
from llm import (
    TokenUsageRecord,
    TokenUsageTotals,
    collect_token_usage,
    summarize_token_usage,
    token_usage_scope,
)
from mach.BhbDocumentProcessor import get_bhb_chunker
from mach.TwoStepMachSpecificGraphCreation import TwoStepMachSpecificPromptGraphCreator
from mach.table_indexing import (
    ErpTableChunk,
    ErpTableChunkingMixin,
    count_table_tokens,
    has_table_source,
    scoped_table_graph,
)
from mach.table_storage import ErpTableStore
from mach.tables import TABLE_INDEX_VERSION
from utils.embedding import getRemoteEmbedder

TOKEN_USAGE_SCOPE = "machOpenIe"


class MachOpenIeIndexingResult(IndexingResult):
    token_usage: list[TokenUsageRecord] = Field(default_factory=list)
    token_totals: TokenUsageTotals = Field(default_factory=TokenUsageTotals)


@dataclass
class MachOpenIeDocumentProcessor(ErpTableChunkingMixin, LightRagDocumentProcessor):
    """Nativer LightRAG-Schreibpfad; Tabellenzeilen erhalten wie im Overlay ein qualifiziertes Zeilensubjekt."""

    table_store: object = None
    token_counter: object = count_table_tokens

    def _index_chunk(self, chunk):
        if not isinstance(chunk, ErpTableChunk):
            return super()._index_chunk(chunk)
        graph = scoped_table_graph(
            self.graph_creator.create(chunk.text, chunk.document_name), chunk
        )
        entities_by_name = {canonical_name(entity.name): entity for entity in graph.entities}
        entity_count = self._index_entities(graph.entities, chunk.id)
        endpoint_count, relation_count = self._index_relations(
            graph.relationships, chunk.id, entities_by_name
        )
        return entity_count + endpoint_count, relation_count


@dataclass
class MachOpenIeIndexer:
    storage: LightRagStorage
    document_processor: MachOpenIeDocumentProcessor
    table_store: ErpTableStore

    def index_document(
        self,
        name: str,
        text: str,
        document_id: str | None = None,
        url: str | None = None,
    ) -> MachOpenIeIndexingResult:
        if not name or not name.strip():
            raise ValueError("name must be non-empty")
        if not text or not text.strip():
            raise ValueError("text must be non-empty")
        name = name.strip()
        content_hash = sha256(text)
        if has_table_source(text):
            # Gleiche ID-Bildung wie ErpTableIndexer, damit die Tabellenversion in der ID steckt.
            document_id = document_id or stable_id("erp-doc", TABLE_INDEX_VERSION, name, content_hash)
            self.table_store.assert_compatible(document_id)
            self.table_store.ensure_schema()
        resolved_id = document_id or stable_id("lr-doc", name, content_hash)
        with collect_token_usage() as token_usage, token_usage_scope(
            TOKEN_USAGE_SCOPE, document=name, document_id=resolved_id
        ), keyed_lock(f"document:{resolved_id}"):
            if self.storage.has_document(resolved_id):
                return MachOpenIeIndexingResult(document_id=resolved_id, skipped=True)
            result = self.document_processor.index_new_document(
                name, text, content_hash, resolved_id, url=url
            )
        return MachOpenIeIndexingResult(
            **result.model_dump(),
            token_usage=token_usage,
            token_totals=summarize_token_usage(token_usage),
        )


def build_mach_open_ie_indexer(
    *,
    storage: LightRagStorage,
    embedder: EmbeddingService,
    chunker,
    table_store: ErpTableStore,
) -> MachOpenIeIndexer:
    """Gleiche Zusammenfassungs- und Extraktionseinstellungen wie `get_mach_specific_bhb_indexer`, nur ohne Overlay-Annotator."""
    chat_client = create_light_rag_chat_client()
    processor = MachOpenIeDocumentProcessor(
        storage=storage,
        graph_creator=TwoStepMachSpecificPromptGraphCreator(
            create_light_rag_chat_client(),
            max_gleaning=1,
        ),
        embedder=embedder,
        chunker=chunker,
        description_accumulator=DescriptionAccumulator(
            summarizer=PromptDescriptionSummarizer(
                chat_client,
                max_tokens=int(os.getenv("LIGHTRAG_SUMMARY_OUTPUT_TOKENS", "800")),
            ),
            force_summary_after=int(os.getenv("LIGHTRAG_FORCE_SUMMARY_AFTER", "8")),
            summary_max_tokens=int(os.getenv("LIGHTRAG_SUMMARY_MAX_TOKENS", "1200")),
            summary_context_tokens=int(
                os.getenv("LIGHTRAG_SUMMARY_CONTEXT_TOKENS", "12000")
            ),
        ),
        table_store=table_store,
    )
    return MachOpenIeIndexer(
        storage=storage, document_processor=processor, table_store=table_store
    )


def get_mach_specific_open_ie_indexer() -> MachOpenIeIndexer:
    from db.DbConnection import getDbConnection

    return build_mach_open_ie_indexer(
        storage=get_light_rag_storage(),
        embedder=getRemoteEmbedder(),
        chunker=get_bhb_chunker(),
        table_store=ErpTableStore(getDbConnection()),
    )


__all__ = [
    "MachOpenIeDocumentProcessor",
    "MachOpenIeIndexer",
    "MachOpenIeIndexingResult",
    "build_mach_open_ie_indexer",
    "get_mach_specific_open_ie_indexer",
]
