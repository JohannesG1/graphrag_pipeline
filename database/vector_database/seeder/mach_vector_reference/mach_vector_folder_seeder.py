from __future__ import annotations

import hashlib
import logging
import math
import re
from dataclasses import dataclass
from dataclasses import field
from functools import cached_property
from io import BytesIO
from pathlib import Path
from typing import Any, Sequence

import chromadb
import requests


logger = logging.getLogger(__name__)

TH_EMBEDDING_URL = "https://your-llm-server.example/v1/embeddings"
TH_EMBEDDING_MODEL = "qwen3-embedding-4b"
TH_EMBEDDING_DIMENSIONS = 2560
TEXT_SUFFIXES = {".adoc", ".asciidoc", ".asc", ".md", ".markdown", ".rst", ".txt"}
KNOWN_BINARY_SUFFIXES = {
    ".pdf", ".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx", ".zip",
    ".gz", ".tar", ".7z", ".rar", ".png", ".jpg", ".jpeg", ".gif",
    ".webp", ".bmp", ".mp3", ".mp4", ".mov", ".avi", ".mkv", ".wav",
}


_ASCIIDOC_TABLE_DELIMITER = re.compile(r"^\s*\|===\s*$")
_ASCIIDOC_TABLE_CELL = re.compile(r"^\s*(?:a|\^\.)?\|\s?(.*)$")


def _flatten_asciidoc_tables(text: str) -> str:
    """Wandle BHB-Tabellen in Textzeilen um, die Docling verlustfrei lesen kann."""
    flattened: list[str] = []
    in_table = False
    for line in text.splitlines():
        if _ASCIIDOC_TABLE_DELIMITER.match(line):
            in_table = not in_table
            flattened.append("")
            continue
        if in_table and (cell := _ASCIIDOC_TABLE_CELL.match(line)):
            flattened.append(cell.group(1).strip())
            continue
        flattened.append(line)
    return "\n".join(flattened)


def _word_boundary_tail(text: str, max_chars: int) -> str:
    """Liefere das Ende eines Chunks, an der naechsten Wortgrenze abgeschnitten."""
    tail = text[-max_chars:]
    if len(text) > max_chars:
        space_index = tail.find(" ")
        if space_index != -1:
            tail = tail[space_index + 1:]
    return tail.strip()


@dataclass(frozen=True)
class MachDoclingChunker:
    """Lokale Kopie der fuer die Graph-Variante verwendeten BHB-Chunking-Logik."""

    chunk_size: int = 1000
    tokenizer_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    merge_peers: bool = True
    include_headings: bool = False
    overlap: int = 100

    def __post_init__(self) -> None:
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be at least 1")
        if self.overlap < 0:
            raise ValueError("overlap must be >= 0")

    @cached_property
    def _converter(self) -> Any:
        from docling.datamodel.base_models import InputFormat
        from docling.document_converter import DocumentConverter

        return DocumentConverter(allowed_formats=[InputFormat.ASCIIDOC])

    @cached_property
    def _chunker(self) -> Any:
        from docling.chunking import HybridChunker
        from docling_core.transforms.chunker.hierarchical_chunker import (
            ChunkingDocSerializer,
            ChunkingSerializerProvider,
        )
        from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
        from docling_core.transforms.serializer.markdown import MarkdownParams, MarkdownTableSerializer

        class MarkdownTableSerializerProvider(ChunkingSerializerProvider):
            def get_serializer(self, doc):
                return ChunkingDocSerializer(
                    doc=doc,
                    table_serializer=MarkdownTableSerializer(),
                    params=MarkdownParams(compact_tables=True),
                )

        tokenizer = HuggingFaceTokenizer.from_pretrained(
            model_name=self.tokenizer_model,
            max_tokens=self.chunk_size,
            model_max_length=10**9,
        )
        return HybridChunker(
            tokenizer=tokenizer,
            merge_peers=self.merge_peers,
            repeat_table_header=True,
            omit_header_on_overflow=False,
            serializer_provider=MarkdownTableSerializerProvider(),
        )

    def split(self, text: str) -> list[str]:
        if not text or not text.strip():
            return []
        from docling.datamodel.base_models import DocumentStream

        source = DocumentStream(
            name="document.adoc",
            stream=BytesIO(_flatten_asciidoc_tables(text).encode("utf-8")),
        )
        try:
            result = self._converter.convert(source)
        except Exception as error:
            logger.warning("Docling parsing failed; using the unstructured fallback: %s", error)
            return self._apply_overlap(self._naive_split(text))
        chunks: list[str] = []
        for chunk in self._chunker.chunk(result.document):
            content = self._chunker.contextualize(chunk) if self.include_headings else chunk.text
            content = content.strip()
            if content:
                chunks.append(content)
        return self._apply_overlap(chunks)

    def _naive_split(self, text: str) -> list[str]:
        char_budget = max(self.chunk_size * 4, 1)
        paragraphs = [paragraph.strip() for paragraph in text.split("\n\n") if paragraph.strip()]
        if not paragraphs:
            paragraphs = [text.strip()]
        chunks: list[str] = []
        current = ""
        for paragraph in paragraphs:
            candidate = f"{current}\n\n{paragraph}" if current else paragraph
            if len(candidate) <= char_budget or not current:
                current = candidate
            else:
                chunks.append(current)
                current = paragraph
            while len(current) > char_budget:
                chunks.append(current[:char_budget])
                current = current[char_budget:]
        if current:
            chunks.append(current)
        return chunks

    def _apply_overlap(self, chunks: list[str]) -> list[str]:
        if self.overlap <= 0 or len(chunks) < 2:
            return chunks
        overlapped = [chunks[0]]
        for previous, current in zip(chunks, chunks[1:]):
            tail = _word_boundary_tail(previous, self.overlap)
            overlapped.append(f"{tail} {current}" if tail else current)
        return overlapped


@dataclass
class ThEmbeddingClient:
    """Minimaler lokaler Client fuer das OpenAI-kompatible TH-Embedding-Modell."""

    embedding_url: str = TH_EMBEDDING_URL
    model_name: str = TH_EMBEDDING_MODEL
    dimensions: int = TH_EMBEDDING_DIMENSIONS
    batch_size: int = 16
    timeout_seconds: float = 60.0
    session: requests.Session = field(default_factory=requests.Session)

    def batch_encode_documents(self, documents: list[str]) -> list[list[float]]:
        if not documents or any(not document.strip() for document in documents):
            raise ValueError("documents must contain at least one non-empty text")
        embeddings: list[list[float]] = []
        for batch in _batches(documents, self.batch_size):
            embeddings.extend(self._embed_many(batch))
        return embeddings

    def _embed_many(self, texts: Sequence[str]) -> list[list[float]]:
        response = self.session.post(
            self.embedding_url,
            headers={"accept": "application/json", "Content-Type": "application/json"},
            json={"input": list(texts) if len(texts) > 1 else texts[0], "model": self.model_name},
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        data = response.json().get("data")
        if not isinstance(data, list) or not data:
            raise RuntimeError("embedding response has no data")
        embeddings = [self._prepare_vector(item.get("embedding")) for item in sorted(data, key=lambda item: item.get("index", 0))]
        if len(embeddings) != len(texts):
            raise RuntimeError(f"expected {len(texts)} embeddings, got {len(embeddings)}")
        return embeddings

    def _prepare_vector(self, values: Any) -> list[float]:
        if not isinstance(values, list) or not values:
            raise RuntimeError("embedding response contains an empty vector")
        vector = [float(value) for value in values[:self.dimensions]]
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector


@dataclass(frozen=True)
class SeederConfig:
    chroma_host: str
    chroma_port: int
    collection_name: str
    max_file_size_bytes: int
    chroma_batch_size: int

    def validate(self) -> None:
        if not self.chroma_host:
            raise ValueError("chroma_host must not be empty")
        if not 1 <= self.chroma_port <= 65535:
            raise ValueError("chroma_port must be between 1 and 65535")
        if not self.collection_name:
            raise ValueError("collection_name must not be empty")
        if self.max_file_size_bytes < 1:
            raise ValueError("max_file_size_bytes must be positive")
        if self.chroma_batch_size < 1:
            raise ValueError("chroma_batch_size must be positive")


@dataclass(frozen=True)
class ChunkedDocument:
    source_path: str
    chunks: list[str]


def iter_files(root: Path) -> list[Path]:
    """Liefere alle regulaeren Dateien eines Ordners in stabiler Reihenfolge."""
    return sorted(
        (path for path in root.rglob("*") if path.is_file()),
        key=lambda path: str(path).casefold(),
    )


def looks_binary(data: bytes) -> bool:
    """Erkenne Binaerdaten fuer Dateien ohne bekannte Endung."""
    if b"\x00" in data:
        return True
    if not data:
        return False
    suspicious = sum(byte < 32 and byte not in (9, 10, 13) for byte in data[:8192])
    return suspicious / min(len(data), 8192) > 0.10


def read_document(path: Path, config: SeederConfig) -> str | None:
    """Lese eine Textdatei; Office- und Mediendateien bleiben ausgeschlossen."""
    if path.suffix.casefold() in KNOWN_BINARY_SUFFIXES:
        return None
    size = path.stat().st_size
    if size > config.max_file_size_bytes:
        raise ValueError(f"file is too large ({size} bytes; max={config.max_file_size_bytes})")
    data = path.read_bytes()
    if path.suffix.casefold() not in TEXT_SUFFIXES and looks_binary(data):
        return None
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return data.decode(encoding).strip()
        except UnicodeDecodeError:
            continue
    return None


def chunk_documents(root: Path, config: SeederConfig, chunker: MachDoclingChunker) -> tuple[list[ChunkedDocument], list[str]]:
    """Lies und zerlege alle textuellen Dokumente mit dem lokalen Docling-Chunker."""
    documents: list[ChunkedDocument] = []
    skipped: list[str] = []
    for path in iter_files(root):
        source_path = path.relative_to(root).as_posix()
        text = read_document(path, config)
        if not text:
            skipped.append(source_path)
            continue
        chunks = chunker.split(text)
        if not chunks:
            skipped.append(source_path)
            continue
        documents.append(ChunkedDocument(source_path=source_path, chunks=chunks))
    return documents, skipped


def chunk_id(source_path: str, position: int) -> str:
    """Erzeuge eine stabile ID, die ein erneutes Seeding als Upsert ausfuehrt."""
    source_hash = hashlib.sha256(source_path.encode("utf-8")).hexdigest()
    return f"mach-{source_hash}-{position}"


def _batches(items: Sequence[Any], size: int) -> list[Sequence[Any]]:
    return [items[index:index + size] for index in range(0, len(items), size)]


def index_document(
    collection: Any,
    document: ChunkedDocument,
    embedder: ThEmbeddingClient,
    config: SeederConfig,
) -> int:
    """Embedde und ersetze alle Chunks eines Quelldokuments in Chroma."""
    embedding_inputs = [f"{document.source_path}\n{chunk}" for chunk in document.chunks]
    embeddings = embedder.batch_encode_documents(embedding_inputs)
    if len(embeddings) != len(document.chunks):
        raise RuntimeError(
            f"embedding count differs for {document.source_path!r}: "
            f"expected {len(document.chunks)}, got {len(embeddings)}"
        )

    collection.delete(where={"source_path": document.source_path})
    chunk_count = len(document.chunks)
    rows = list(zip(range(chunk_count), document.chunks, embeddings))
    for batch in _batches(rows, config.chroma_batch_size):
        positions, texts, vectors = zip(*batch)
        collection.upsert(
            ids=[chunk_id(document.source_path, position) for position in positions],
            documents=list(texts),
            embeddings=list(vectors),
            metadatas=[
                {
                    "title": document.source_path,
                    "source_path": document.source_path,
                    "chunk_position": position,
                    "chunk_count": chunk_count,
                }
                for position in positions
            ],
        )
        for position in positions:
            print(
                f"indexed chunk [{position + 1}/{chunk_count}]: {document.source_path}",
                flush=True,
            )
    return chunk_count


def run(config: SeederConfig, root_folder: Path) -> None:
    """Seede einen Ordner rekursiv in eine eigene Chroma-Referenzsammlung."""
    config.validate()
    root = root_folder.resolve()
    if not root.is_dir():
        raise ValueError(f"folder does not exist or is not a directory: {root}")

    chunker = MachDoclingChunker()
    embedder = ThEmbeddingClient()
    print(f"Scanning folder recursively: {root}", flush=True)
    documents, skipped = chunk_documents(root, config, chunker)
    chunk_total = sum(len(document.chunks) for document in documents)
    print(
        f"Prepared {len(documents)} documents and {chunk_total} Docling chunks; "
        f"skipped {len(skipped)} files.",
        flush=True,
    )

    client = chromadb.HttpClient(host=config.chroma_host, port=config.chroma_port)
    collection = client.get_or_create_collection(
        name=config.collection_name,
        configuration={"hnsw": {"space": "cosine"}},
    )
    print(f"Collection {config.collection_name!r} is ready.", flush=True)

    failures: list[str] = []
    indexed_chunks = 0
    for position, document in enumerate(documents, start=1):
        try:
            indexed_chunks += index_document(collection, document, embedder, config)
            print(
                f"[{position}/{len(documents)}] indexed document with {len(document.chunks)} chunks: "
                f"{document.source_path}",
                flush=True,
            )
        except Exception as error:  # noqa: BLE001 - alle Quellen sollen verarbeitet werden
            failures.append(f"{document.source_path}: {error}")
            print(f"[{position}/{len(documents)}] failed: {failures[-1]}", flush=True)

    print(
        f"Seeding finished: indexed_documents={len(documents) - len(failures)}, "
        f"indexed_chunks={indexed_chunks}, skipped={len(skipped)}, failed={len(failures)}.",
        flush=True,
    )
    if failures:
        raise RuntimeError(f"{len(failures)} document(s) failed to index")


def main() -> None:
    # Alles bewusst hard-coded. Zum Anpassen nur diesen Block aendern.
    root_folder = Path(r"E:\Studium\master\Master Thesis\prototype\database\graphdb\seeder\mach_bhb_seeder\docs")
    config = SeederConfig(
        chroma_host="localhost",
        chroma_port=7000,
        collection_name="mach_bhb_reference",
        max_file_size_bytes=10 * 1024 * 1024,
        chroma_batch_size=64,
    )
    run(config, root_folder)


if __name__ == "__main__":
    main()
