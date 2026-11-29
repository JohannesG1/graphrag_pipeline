import math
import os
from dataclasses import dataclass

import chromadb
import requests

from MachReranker import ChunkReranker, PromptMachReranker

EMBEDDING_URL = "https://your-llm-server.example/v1/embeddings"
EMBEDDING_MODEL = "qwen3-embedding-4b"
EMBEDDING_DIMENSIONS = 2560


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    source_path: str
    chunk_position: int | None
    chunk_count: int | None
    distance: float
    passage_id: str | None = None


class MachContextVectorRetriever:
    """Load the most relevant MACH chunks from the configured Chroma collection."""

    def __init__(self, chromahost, chroma_port, collection, *, enable_rerank: bool = False,
                 candidate_multiplier: int = int(os.getenv("LIGHTRAG_RERANKER_CANDIDATE_MULTIPLIER", "4")),
                 reranker: ChunkReranker | None = None,
                 chroma_client=None) -> None:
        if candidate_multiplier < 1:
            raise ValueError("candidate_multiplier must be at least 1")
        self.enable_rerank = enable_rerank
        self.candidate_multiplier = candidate_multiplier
        self.reranker = (reranker or PromptMachReranker()) if enable_rerank else None
        self.reranker_model = self.reranker.client.model if isinstance(self.reranker, PromptMachReranker) else None
        self.client = chroma_client or chromadb.HttpClient(host=chromahost, port=chroma_port)
        self.collection = self.client.get_collection(name=collection)

    @property
    def reranker_max_candidates(self) -> int | None:
        return self.reranker.max_candidates if self.reranker is not None else None

    def embed_question(self, question: str) -> list[float]:
        response = requests.post(
            EMBEDDING_URL,
            headers={"accept": "application/json", "Content-Type": "application/json"},
            json={"input": question, "model": EMBEDDING_MODEL},
            timeout=60,
        )
        response.raise_for_status()
        data = response.json().get("data")
        values = data[0].get("embedding")
        vector = [float(value) for value in values[:EMBEDDING_DIMENSIONS]]
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector

    def retrieve(self, question: str, top_k: int) -> str:
        candidate_count = top_k * self.candidate_multiplier if self.enable_rerank else top_k
        result = self.collection.query(query_embeddings=[self.embed_question(question)], n_results=candidate_count,
                                       include=["documents", "metadatas", "distances"])
        documents = result.get("documents", [[]])[0] or []
        metadatas = result.get("metadatas", [[]])[0] or []
        distances = result.get("distances", [[]])[0] or []
        chunks: list[RetrievedChunk] = []
        for text, metadata, distance in zip(documents, metadatas, distances):
            values = metadata or {}
            passage_id = values.get("passage_id") or values.get("document_id")
            chunks.append(RetrievedChunk(str(text), str(values.get("source_path", "unknown source")),
                                         values.get("chunk_position"), values.get("chunk_count"), float(distance),
                                         str(passage_id) if passage_id else None))
        if self.reranker is not None:
            chunks = self.reranker.rerank(question, chunks, top_k)
        return "\n\n".join(chunk.text for chunk in chunks[:top_k])
