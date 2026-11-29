import json
import os
from functools import lru_cache
from typing import List
import requests

from .http_pool import with_connection_pool
from .retrieval_budget import bounded_timeout, check_budget, measured
import math
from dataclasses import dataclass, field
from typing import Sequence

EMBEDDING_URL = "https://your-llm-server.example/v1/embeddings"
EMBEDDING_MODEL = "qwen3-embedding-4b"

def get_question_embedding(question: str) -> List[float]:
    """Fetch an embedding using the same ENV-configured client as indexing."""
    return getRemoteEmbedder().encode_query(question)


class Embedder:
    def encode_query(self, query: str) -> list[float]:
        pass

    def encode_document(self, document: str) -> list[float]:
        pass

    def batch_encode_documents(
            self,
            documents: str | Sequence[str],
            *,
            batch_size: int | None = None,
            show_progress_bar: bool = False,  # kept for API compatibility
    ) -> list[list[float]]:
        pass

    def batch_encode_queries(
            self,
            queries: str | Sequence[str],
            *,
            batch_size: int | None = None,
            show_progress_bar: bool = False,  # kept for API compatibility
    ) -> list[list[float]]:
        pass

    def similarity(
            self,
            queries: str | Sequence[str],
            documents: str | Sequence[str],
    ) -> list[list[float]]:
        pass

@dataclass
class RemoteEmbedder(Embedder):
    """
    Wrapper for a remote OpenAI-compatible embeddings endpoint.

    Public methods return Python lists:
    - encode_query(...) -> list[float]
    - encode_document(...) -> list[float]
    - batch_encode_documents(...) -> list[list[float]]
    - similarity(...) -> list[list[float]]
    """

    embedding_url: str = "https://your-llm-server.example/v1/embeddings"
    model_name: str = "qwen3-embedding-4b"
    batch_size: int = 16
    normalize_embeddings: bool = True
    timeout_seconds: float = 60.0
    api_key: str | None = None
    # MRL-Kuerzung der Modellausgabe; None laesst den vollen Vektor durch.
    dimensions: int | None = None

    session: requests.Session = field(default_factory=requests.Session, init=False)

    def __post_init__(self) -> None:
        with_connection_pool(self.session)

        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        if not self.embedding_url.strip():
            raise ValueError("embedding_url must be non-empty.")

        if not self.model_name.strip():
            raise ValueError("model_name must be non-empty.")

    def encode_query(self, query: str) -> list[float]:
        """
        Encode a single query.

        Returns:
            list[float]
        """
        return self._embed_one(query)

    def encode_document(self, document: str) -> list[float]:
        """
        Encode a single document.

        Returns:
            list[float]
        """
        return self._embed_one(document)

    def batch_encode_documents(
        self,
        documents: list[str],
        *,
        batch_size: int | None = None,
        show_progress_bar: bool = False,  # kept for API compatibility
    ) -> list[list[float]]:
        """
        Encode one or more documents.

        Returns:
            list[list[float]]
        """
        texts = self._ensure_list(documents)
        actual_batch_size = batch_size or self.batch_size

        embeddings: list[list[float]] = []

        for batch in self._batched(texts, actual_batch_size):
            embeddings.extend(self._embed_many(batch))

        return embeddings

    def batch_encode_queries(
        self,
        queries: str | Sequence[str],
        *,
        batch_size: int | None = None,
        show_progress_bar: bool = False,  # kept for API compatibility
    ) -> list[list[float]]:
        """
        Encode one or more queries.

        Returns:
            list[list[float]]
        """
        texts = self._ensure_list(queries)
        actual_batch_size = batch_size or self.batch_size

        embeddings: list[list[float]] = []

        for batch in self._batched(texts, actual_batch_size):
            embeddings.extend(self._embed_many(batch))

        return embeddings

    def similarity(
        self,
        queries: str | Sequence[str],
        documents: str | Sequence[str],
    ) -> list[list[float]]:
        """
        Calculate query-to-document cosine similarity scores.

        Returns:
            [
                [query_1_score_for_doc_1, query_1_score_for_doc_2, ...],
                [query_2_score_for_doc_1, query_2_score_for_doc_2, ...],
            ]
        """
        query_embeddings = self.batch_encode_queries(queries)
        document_embeddings = self.batch_encode_documents(documents)

        return [
            [
                self._cosine_similarity(query_embedding, document_embedding)
                for document_embedding in document_embeddings
            ]
            for query_embedding in query_embeddings
        ]

    def _embed_one(self, text: str) -> list[float]:
        return self._embed_many([text])[0]

    @measured("embedding_http")
    def _embed_many(self, texts: Sequence[str]) -> list[list[float]]:
        texts = self._ensure_list(texts)
        payload = {
            "input": texts if len(texts) > 1 else texts[0],
            "model": self.model_name,
        }
        headers = {
            "accept": "application/json",
            "Content-Type": "application/json",
        }

        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            response = self.session.post(
                self.embedding_url,
                headers=headers,
                data=json.dumps(payload),
                timeout=bounded_timeout(self.timeout_seconds)
            )
            response.raise_for_status()
            check_budget()
            body = response.json()
            data = body.get("data")
            if not isinstance(data, list) or not data:
                raise ValueError(f"Invalid embedding response: missing non-empty 'data'. Response={body}")
            embeddings: list[list[float]] = []
            # OpenAI-compatible APIs usually return data in input order.
            # Sorting by index makes this robust if the server includes it.
            sorted_data = sorted(
                data,
                key=lambda item: item.get("index", 0) if isinstance(item, dict) else 0,
            )

            for item in sorted_data:
                embedding = item.get("embedding") if isinstance(item, dict) else None
                if not isinstance(embedding, list) or not embedding:
                    raise ValueError(f"Invalid embedding item: {item}")
                vector = [float(value) for value in embedding]
                # Matryoshka-Reduktion: Praefix nehmen, danach normieren.
                if self.dimensions is not None and len(vector) > self.dimensions:
                    vector = vector[: self.dimensions]
                if self.normalize_embeddings:
                    vector = self._normalize(vector)
                embeddings.append(vector)
            if len(embeddings) != len(texts):
                raise ValueError(
                    f"Expected {len(texts)} embeddings, got {len(embeddings)}."
                )
            return embeddings
        except requests.RequestException as exc:
            raise RuntimeError(f"Failed to fetch embeddings from remote service: {exc}") from exc
        except ValueError as exc:
            raise RuntimeError(f"Invalid embedding response: {exc}") from exc

    @staticmethod
    def _ensure_list(texts: str | Sequence[str]) -> list[str]:
        if isinstance(texts, str):
            texts = [texts]
        else:
            texts = list(texts)
        if not texts:
            raise ValueError("Provide at least one text.")
        if not all(isinstance(text, str) and text.strip() for text in texts):
            raise ValueError("Every input must be a non-empty string.")

        return texts

    @staticmethod
    def _batched(texts: Sequence[str], batch_size: int) -> list[list[str]]:
        return [
            list(texts[i : i + batch_size])
            for i in range(0, len(texts), batch_size)
        ]

    @staticmethod
    def _normalize(vector: list[float]) -> list[float]:
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        if len(a) != len(b):
            raise ValueError(
                f"Embedding dimensions differ: {len(a)} != {len(b)}"
            )

        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot / (norm_a * norm_b)


@dataclass
class LocalEmbedder (Embedder):

    """
    Wrapper for Jasper Token Compression 600M.

    Public methods return Python lists:
    - encode_queries(...) -> list[list[float]]
    - encode_documents(...) -> list[list[float]]
    - similarity(...) -> list[list[float]]
    """

    model_name: str = "infgrad/Jasper-Token-Compression-600M"
    device: str | None = None
    compression_ratio: float = 0.3333
    batch_size: int = 16
    normalize_embeddings: bool = True

    def __post_init__(self) -> None:
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError(
                "LocalEmbedder requires the optional local-embedding "
                "dependencies torch and sentence-transformers. The deployed "
                "API uses RemoteEmbedder and does not install them."
            ) from error

        if not 0.0 < self.compression_ratio <= 1.0:
            raise ValueError("compression_ratio must be > 0 and <= 1.")

        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        if self.device == "cuda":
            if torch.cuda.is_bf16_supported():
                dtype = torch.bfloat16
            else:
                dtype = torch.float16
        else:
            dtype = torch.float32

        self.model = SentenceTransformer(
            self.model_name,
            device=self.device,
            trust_remote_code=True,
            model_kwargs={
                "torch_dtype": dtype,
                "attn_implementation": "sdpa",
            },
            tokenizer_kwargs={
                "padding_side": "left",
            },
        )

    def encode_query(self, query: str) -> list[float]:
       embedding = self.model.encode(
            query,
            prompt_name="query",
            normalize_embeddings=self.normalize_embeddings,
            compression_ratio=self.compression_ratio,
            convert_to_tensor=True,
            show_progress_bar=False,
        )
       return embedding.detach().cpu().tolist()

    def encode_document(self, document: str) -> list[float]:
        embedding = self.model.encode(
            document,
            normalize_embeddings=self.normalize_embeddings,
            compression_ratio=self.compression_ratio,
            convert_to_tensor=True,
            show_progress_bar=False,
        )
        return embedding.detach().cpu().tolist()


    def batch_encode_documents(
            self,
            documents: str | Sequence[str],
            *,
            batch_size: int | None = None,
            show_progress_bar: bool = False,
    ) -> list[list[float]]:
        """
        Encode one or more documents.

        Returns:
            list[list[float]]
        """
        embeddings = self.model.encode(
            self._ensure_list(documents),
            normalize_embeddings=self.normalize_embeddings,
            compression_ratio=self.compression_ratio,
            batch_size=batch_size or self.batch_size,
            convert_to_tensor=True,
            show_progress_bar=show_progress_bar,
        )

        return embeddings.detach().cpu().tolist()

    def similarity(
            self,
            queries: str | Sequence[str],
            documents: str | Sequence[str],
    ) -> list[list[float]]:
        """
        Calculate query-to-document similarity scores.

        Returns:
            A matrix shaped like:
            [
                [query_1_score_for_doc_1, query_1_score_for_doc_2, ...],
                [query_2_score_for_doc_1, query_2_score_for_doc_2, ...],
            ]
        """
        query_embeddings = self.model.encode(
            self._ensure_list(queries),
            prompt_name="query",
            normalize_embeddings=self.normalize_embeddings,
            compression_ratio=self.compression_ratio,
            batch_size=self.batch_size,
            convert_to_tensor=True,
            show_progress_bar=False,
        )

        document_embeddings = self.model.encode(
            self._ensure_list(documents),
            normalize_embeddings=self.normalize_embeddings,
            compression_ratio=self.compression_ratio,
            batch_size=self.batch_size,
            convert_to_tensor=True,
            show_progress_bar=False,
        )

        scores = self.model.similarity(
            query_embeddings,
            document_embeddings,
        )

        return scores.detach().cpu().tolist()

    @staticmethod
    def _ensure_list(texts: str | Sequence[str]) -> list[str]:
        if isinstance(texts, str):
            return [texts]

        texts = list(texts)

        if not texts:
            raise ValueError("Provide at least one text.")

        if not all(isinstance(text, str) and text.strip() for text in texts):
            raise ValueError("Every input must be a non-empty string.")

        return texts

def getLocalEmbedder () -> Embedder:
    return LocalEmbedder()

@lru_cache(maxsize=1)
def getRemoteEmbedder () -> Embedder:
    """Prozessweiter Embedder, damit Verbindungen ueber Anfragen hinweg halten.

    Bisher entstand je Indexierungsanfrage eine eigene Session, die nach dem
    letzten Vektor verfiel - der TLS-Handshake fiel damit pro Dokument erneut
    an. Die Konfiguration wird beim ersten Aufruf eingefroren; Tests und
    Konfigurationswechsel loesen das ueber `clearRemoteEmbedder`."""
    return RemoteEmbedder(
        embedding_url=os.getenv("EMBEDDING_API_URL", EMBEDDING_URL),
        model_name=os.getenv("EMBEDDING_MODEL", EMBEDDING_MODEL),
        timeout_seconds=float(os.getenv("EMBEDDING_TIMEOUT_SECONDS", "60")),
        api_key=os.getenv("EMBEDDING_API_KEY", os.getenv("LLM_API_KEY")),
        dimensions=int(os.getenv("EMBEDDING_DIMENSIONS", "2560")),
    )


def clearRemoteEmbedder() -> None:
    """Clear the cached embedder, primarily for tests and configuration reloads."""
    getRemoteEmbedder.cache_clear()
