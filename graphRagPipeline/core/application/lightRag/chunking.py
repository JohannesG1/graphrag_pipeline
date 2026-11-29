from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class LightRagChunker:
    """Dependency-free, deterministic word-token chunker with overlap."""

    chunk_size: int = 1000
    overlap: int = 100

    def __post_init__(self) -> None:
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be at least 1")
        if self.overlap < 0 or self.overlap >= self.chunk_size:
            raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    def split(self, text: str) -> list[str]:
        tokens = list(re.finditer(r"\S+", text or ""))
        if not tokens:
            return []

        chunks: list[str] = []
        step = self.chunk_size - self.overlap
        for start in range(0, len(tokens), step):
            end = min(start + self.chunk_size, len(tokens))
            char_start = tokens[start].start()
            char_end = tokens[end - 1].end()
            chunk = text[char_start:char_end].strip()
            if chunk:
                chunks.append(chunk)
            if end == len(tokens):
                break
        return chunks
