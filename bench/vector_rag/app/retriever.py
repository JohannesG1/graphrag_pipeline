import requests
import json
import time
from collections.abc import Callable

from config import (
    CHROMA_HOST,
    CHROMA_PORT,
    COLLECTION_NAME,
    EMBEDDING_URL,
    EMBEDDING_MODEL,
    QUERY_INSTRUCTION_TASK,
    RERANKER_CANDIDATE_MULTIPLIER,
    RERANKER_MODEL,
)
from pydantic import BaseModel
from reranker import DocumentReranker, create_vector_rag_reranker


def format_query(question: str) -> str:
    """Wrap the question in the embedder's task instruction.

    Only the query gets this - the indexed documents are embedded bare. The
    seeder used to have it the other way round; see
    database/vector_database/seeder/vectordb_seeder/
    HotpotQqVectorDbSeederPooled_Validation_distractor.py.
    """
    return f"Instruct: {QUERY_INSTRUCTION_TASK}\nQuery: {question}"


def get_embedding(text, retries=3):
    payload = json.dumps({
        "input": text,
        "model": EMBEDDING_MODEL
    })
    headers = {
        'accept': 'application/json',
        'Content-Type': 'application/json'
    }
    for attempt in range(retries):
        try:
            response = requests.post(EMBEDDING_URL, headers=headers, data=payload, timeout=10)
            response.raise_for_status()
            return response.json()["data"][0]["embedding"]
        except Exception as e:
            if attempt < retries - 1:
                wait = (attempt + 1) * 2
                time.sleep(wait)
            else:
                return None

class Document(BaseModel):
    title: str
    text: str

class VectorRetriever:
    def __init__(
        self,
        k=3,
        enable_reranker: bool = False,
        candidate_multiplier: int = RERANKER_CANDIDATE_MULTIPLIER,
        reranker: DocumentReranker | None = None,
        chroma_client=None,
        embedder: Callable[[str], list[float] | None] = get_embedding,
        collection_name: str | None = None,
    ):
        if k < 1:
            raise ValueError("k must be at least 1")
        if candidate_multiplier < 1:
            raise ValueError("candidate_multiplier must be at least 1")

        self.k = k
        self.enable_reranker = enable_reranker
        self.candidate_multiplier = candidate_multiplier
        self.reranker = (
            reranker or create_vector_rag_reranker()
            if enable_reranker
            else None
        )
        self.reranker_model = RERANKER_MODEL if enable_reranker else None
        self.embedder = embedder

        if chroma_client is None:
            import chromadb

            chroma_client = chromadb.HttpClient(
                host=CHROMA_HOST,
                port=CHROMA_PORT,
            )
        self.client = chroma_client
        self.collection_name = collection_name or COLLECTION_NAME
        self.collection = self.client.get_collection(name=self.collection_name)

    @property
    def candidate_pool_size(self) -> int:
        if self.enable_reranker:
            return self.k * self.candidate_multiplier
        return self.k

    @property
    def reranker_max_candidates(self) -> int | None:
        if self.reranker is None:
            return None
        return self.reranker.max_candidates

    def retrieve(self, query, k=None) -> list[Document]:
        k = k if k is not None else self.k
        if k < 1:
            raise ValueError("k must be at least 1")

        documents = []
        embedding = self.embedder(format_query(query))
        if not embedding:
            return []

        candidate_count = (
            k * self.candidate_multiplier
            if self.enable_reranker
            else k
        )

        results = self.collection.query(
            query_embeddings=[embedding],
            n_results=candidate_count,
        )

        if results['documents']:
            for doc, metadata in zip(results['documents'][0], results['metadatas'][0]):
                documents.append(Document(text=doc, title=metadata['title']))

        if self.enable_reranker and self.reranker is not None:
            return self.reranker.rerank(query, documents, k)
        return documents[:k]
