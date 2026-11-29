from __future__ import annotations

import re
from typing import List

from objects import TextChunk
from utils.embedding import Embedder, getRemoteEmbedder


class Chunker:
    """Deterministic whitespace-token chunker without a local model."""

    def __init__(
        self,
        embeddingsService: Embedder | None,
        size: int = 1000,
        prev_overlap: int = 100,
        next_overlap: int = 100,
    ) -> None:
        if size < 1:
            raise ValueError("size must be positive")
        if prev_overlap < 0 or next_overlap < 0:
            raise ValueError("overlap must not be negative")
        self.embeddingsService = embeddingsService
        self.size = size
        self.prev_overlap = prev_overlap
        self.next_overlap = next_overlap

    def createEmbedding(self, text: str):
        if self.embeddingsService is None:
            return None
        return self.embeddingsService.encode_document(document=text)

    def chunkTextAndCreateEmbedding(
        self, text: str, documentName: str
    ) -> List[TextChunk]:
        tokens = list(re.finditer(r"\S+", text or ""))
        chunks: list[TextChunk] = []
        for chunk_number, base_start in enumerate(range(0, len(tokens), self.size)):
            base_end = min(base_start + self.size, len(tokens))
            start = max(0, base_start - self.prev_overlap)
            end = min(len(tokens), base_end + self.next_overlap)
            chunk_text = text[tokens[start].start() : tokens[end - 1].end()].strip()
            chunks.append(
                TextChunk(
                    text=chunk_text,
                    chunkNr=chunk_number,
                    document=documentName,
                    embedding=self.createEmbedding(chunk_text),
                )
            )
        return chunks


def get_chunker() -> Chunker:
    return Chunker(embeddingsService=getRemoteEmbedder())
