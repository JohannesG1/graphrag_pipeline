from __future__ import annotations

import os
from dataclasses import dataclass, field

from llm import token_usage_scope
from utils.embedding import getRemoteEmbedder
from .LightRagDocumentProcessor import (
    EmbeddingService,
    LightRagDocumentProcessor,
    keyed_lock,
    make_entity_id,
    make_relation_id,
    sha256,
    stable_id,
)
from .chunking import LightRagChunker
from .graph_creation import GraphCreator, PromptGraphCreator
from .llm import create_light_rag_chat_client
from .models import (
    IndexingResult,
    LightRagDeletionMetadata,
    LightRagDocumentStatus,
    utc_now_iso,
)
from .storage import LightRagStorage, get_light_rag_storage
from .summarization import DescriptionAccumulator, PromptDescriptionSummarizer
from .twoStepGraphCreation import TwoStepPromptGraphCreator


@dataclass
class LightRagIndexer:
    storage: LightRagStorage
    graph_creator: GraphCreator
    embedder: EmbeddingService
    chunker: LightRagChunker = field(default_factory=LightRagChunker)
    description_accumulator: DescriptionAccumulator = field(
        default_factory=lambda: DescriptionAccumulator(
            summarizer=PromptDescriptionSummarizer(
                create_light_rag_chat_client()
            )
        )
    )
    document_processor: LightRagDocumentProcessor = field(init=False)

    def __post_init__(self) -> None:
        self.document_processor = LightRagDocumentProcessor(
            storage=self.storage,
            graph_creator=self.graph_creator,
            embedder=self.embedder,
            chunker=self.chunker,
            description_accumulator=self.description_accumulator,
        )

    def index_document(
        self,
        name: str,
        text: str,
        document_id: str | None = None,
        url: str | None = None,
    ) -> IndexingResult:
        if not name or not name.strip():
            raise ValueError("name must be non-empty")
        if not text or not text.strip():
            raise ValueError("text must be non-empty")
        content_hash = sha256(text)
        resolved_id = document_id or stable_id("lr-doc", name.strip(), content_hash)
        with token_usage_scope(
            "lightRag", document=name.strip(), document_id=resolved_id
        ), keyed_lock(f"document:{resolved_id}"):
            if self.storage.has_document(resolved_id):
                return IndexingResult(document_id=resolved_id, skipped=True)
            return self.document_processor.index_new_document(
                name.strip(), text, content_hash, resolved_id, url=url
            )

    def begin_deletion(self, document_id: str) -> LightRagDocumentStatus:
        with keyed_lock(f"document:{document_id}"):
            status = self._require_document_status(document_id)
            now = utc_now_iso()
            previous = status.deletion
            metadata = LightRagDeletionMetadata(
                requested_at=previous.requested_at or now,
                last_attempt_at=now,
                attempts=previous.attempts + 1,
            )
            self.storage.update_deletion_metadata(document_id, metadata)
            return self._require_document_status(document_id)

    def mark_deletion_failed(
        self, document_id: str, failure_stage: str, error_message: str
    ) -> LightRagDocumentStatus:
        if not failure_stage.strip():
            raise ValueError("failure_stage must be non-empty")
        if not error_message.strip():
            raise ValueError("error_message must be non-empty")
        with keyed_lock(f"document:{document_id}"):
            status = self._require_document_status(document_id)
            now = utc_now_iso()
            previous = status.deletion
            metadata = previous.model_copy(
                update={
                    "requested_at": previous.requested_at or now,
                    "last_attempt_at": now,
                    "attempts": max(1, previous.attempts),
                    "failed": True,
                    "failure_stage": failure_stage.strip(),
                    "error_message": error_message.strip(),
                    "completed_at": None,
                }
            )
            self.storage.update_deletion_metadata(document_id, metadata)
            return self._require_document_status(document_id)

    def mark_deletion_complete(
        self, document_id: str
    ) -> LightRagDocumentStatus:
        with keyed_lock(f"document:{document_id}"):
            status = self._require_document_status(document_id)
            now = utc_now_iso()
            previous = status.deletion
            metadata = previous.model_copy(
                update={
                    "requested_at": previous.requested_at or now,
                    "last_attempt_at": now,
                    "completed_at": now,
                    "attempts": max(1, previous.attempts),
                    "failed": False,
                    "failure_stage": None,
                    "error_message": None,
                }
            )
            self.storage.update_deletion_metadata(document_id, metadata)
            return self._require_document_status(document_id)

    def _require_document_status(
        self, document_id: str
    ) -> LightRagDocumentStatus:
        status = self.storage.get_document_status(document_id)
        if status is None:
            raise KeyError(f"Unknown LightRAG document: {document_id}")
        return status


def get_light_rag_indexer() -> LightRagIndexer:
    chat_client = create_light_rag_chat_client()
    return LightRagIndexer(
        storage=get_light_rag_storage(),
        graph_creator=TwoStepPromptGraphCreator(chat_client, max_gleaning=1, use_chain_of_thought=False),#PromptGraphCreator(chat_client, max_gleaning=1),
        embedder=getRemoteEmbedder(),
        description_accumulator=DescriptionAccumulator(
            summarizer=PromptDescriptionSummarizer(
                chat_client,
                max_tokens=int(
                    os.getenv("LIGHTRAG_SUMMARY_OUTPUT_TOKENS", "800")
                ),
            ),
            force_summary_after=int(
                os.getenv("LIGHTRAG_FORCE_SUMMARY_AFTER", "8")
            ),
            summary_max_tokens=int(
                os.getenv("LIGHTRAG_SUMMARY_MAX_TOKENS", "1200")
            ),
            summary_context_tokens=int(
                os.getenv("LIGHTRAG_SUMMARY_CONTEXT_TOKENS", "12000")
            ),
        ),
    )
