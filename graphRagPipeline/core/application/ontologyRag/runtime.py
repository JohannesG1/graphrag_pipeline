from __future__ import annotations

import threading

from .indexing import IndexingService, IndexWorker
from .models import stable_id
from .retrieval import RetrievalService
from .storage import Neo4jStore


class EmbeddingAdapter:
    def __init__(self):
        from utils.embedding import getRemoteEmbedder
        self.client = getRemoteEmbedder()
        self.fingerprint = stable_id("embedding", self.client.model_name, self.client.embedding_url, self.client.normalize_embeddings, "document-heading-v1")

    def encode_documents(self, texts):
        return self.client.batch_encode_documents(texts)

    def encode_query(self, text):
        return self.client.encode_query(text)


class ChatAdapter:
    def __init__(self):
        from llm import get_llm_provider
        provider = get_llm_provider()
        self.client = provider.create_chat_client()
        self.fingerprint = stable_id("chat", provider.settings.model, provider.settings.api_base, "ontology-rag-v1")

    def complete(self, messages, **kwargs):
        from lightRag.llm import final_answer_text
        return final_answer_text(self.client.complete(messages, **kwargs))


class Runtime:
    def __init__(self, store, embedder=None, chat=None, *, start_worker=False):
        self.store = store
        self.indexing = IndexingService(store, embedder, chat)
        self.retrieval = RetrievalService(store, embedder, chat)
        self.worker = IndexWorker(self.indexing) if start_worker else None
        if self.worker:
            self.worker.start()

    def close(self):
        if self.worker:
            self.worker.close()


_runtime = None
_lock = threading.Lock()


def get_runtime() -> Runtime:
    global _runtime
    with _lock:
        if _runtime is None:
            from db.DbConnection import getDbConnection
            store = Neo4jStore(getDbConnection())
            store.initialize()
            _runtime = Runtime(store, EmbeddingAdapter(), ChatAdapter(), start_worker=True)
        return _runtime


def clear_runtime():
    global _runtime
    with _lock:
        if _runtime:
            _runtime.close()
            _runtime = None
