

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Iterable

import chromadb
import requests
from datasets import load_dataset

CHROMA_HOST = os.getenv("CHROMA_HOST", "localhost")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))
COLLECTION_NAME = os.getenv(
    "COLLECTION_NAME", "two_wiki_pooled_for_baseline_validation"
)
EMBEDDING_URL = os.getenv(
    "EMBEDDING_URL", "https://your-llm-server.example/v1/embeddings"
)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "qwen3-embedding-4b")

DATASET_NAME = os.getenv("DATASET_NAME", "framolfese/2WikiMultihopQA")
DATASET_SPLIT = os.getenv("DATASET_SPLIT", "validation")
DATASET_COUNT = int(os.getenv("DATASET_COUNT", "2000"))
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "12"))
EMBEDDING_MAX_ATTEMPTS = int(os.getenv("EMBEDDING_MAX_ATTEMPTS", "3"))
INDEX_TITLE = os.getenv("INDEX_TITLE", "true").strip().casefold() not in {
    "0",
    "false",
    "no",
    "off",
}

# The parquet mirror uses HotpotQA's field name; the official script calls the
# same field "content".
PARAGRAPH_FIELDS = ("sentences", "content")

QUERY_TASK = (
    "Given a question, retrieve Wikipedia passages containing "
    "the facts needed to answer the question."
)


def format_query(question: str) -> str:
    """Instruction wrapper for the QUERY side only - never for documents."""
    return f"Instruct: {QUERY_TASK}\nQuery: {question}"


def build_document_text(title: str, text: str) -> str:
    """What actually gets embedded for a paragraph."""
    return f"{title}\n{text}" if INDEX_TITLE else text


def get_embedding(text: str) -> list[float]:
    payload = json.dumps({"input": text, "model": EMBEDDING_MODEL})
    headers = {"accept": "application/json", "Content-Type": "application/json"}
    last_error: Exception | None = None
    for attempt in range(1, EMBEDDING_MAX_ATTEMPTS + 1):
        try:
            response = requests.post(
                EMBEDDING_URL, headers=headers, data=payload, timeout=60
            )
            response.raise_for_status()
            embedding = response.json()["data"][0]["embedding"]
            if not isinstance(embedding, list) or not embedding:
                raise ValueError("embedding is empty")
            return [float(value) for value in embedding]
        except Exception as error:  # noqa: BLE001 - reported to the caller
            last_error = error
            if attempt < EMBEDDING_MAX_ATTEMPTS:
                time.sleep(2 ** (attempt - 1))
    raise RuntimeError(
        f"embedding failed after {EMBEDDING_MAX_ATTEMPTS} attempts: {last_error}"
    )


def extract_paragraphs(sample: dict[str, Any]) -> list[tuple[str, list[str]]]:
    context = sample["context"]
    for field in PARAGRAPH_FIELDS:
        if field in context:
            return list(zip(context["title"], context[field]))
    raise KeyError(
        f"context has none of {PARAGRAPH_FIELDS}, got {sorted(context)}"
    )


def document_id(title: str, text: str) -> str:
    content_hash = hashlib.md5(text.encode("utf-8")).hexdigest()
    return f"{title}_{content_hash}"


def collect_unique_paragraphs(
    dataset: Iterable[dict[str, Any]]
) -> tuple[dict[str, tuple[str, str]], Counter]:
    """Deduplicate paragraphs corpus-wide; 2Wiki reuses them across questions.

    `is_supporting` is deliberately not stored: whether a paragraph is gold is
    a property of a *question*, not of the corpus - the same paragraph is gold
    for one question and a distractor for another.
    """
    unique: dict[str, tuple[str, str]] = {}
    question_types: Counter = Counter()
    for sample in dataset:
        question_types[sample.get("type", "unknown")] += 1
        for title, sentences in extract_paragraphs(sample):
            text = " ".join(sentences).strip()
            if not text:
                continue
            unique.setdefault(document_id(title, text), (title, text))
    return unique, question_types


def process_paragraph(
    doc_id: str, title: str, text: str, collection
) -> tuple[bool, str]:
    try:
        # No instruction prefix: this is the document side.
        embedding = get_embedding(build_document_text(title, text))
        collection.upsert(
            ids=[doc_id],
            embeddings=[embedding],
            documents=[text],
            metadatas=[{"title": title}],
        )
        return True, title
    except Exception as error:  # noqa: BLE001 - collected into the summary
        return False, f"failed for {title!r}: {error}"


def main() -> None:
    print(f"Connecting to ChromaDB at {CHROMA_HOST}:{CHROMA_PORT}...", flush=True)
    client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME, configuration={"hnsw": {"space": "cosine"}}
    )
    print(f"Collection {COLLECTION_NAME!r} ready.", flush=True)

    print(f"Loading {DATASET_NAME} ({DATASET_SPLIT})...", flush=True)
    dataset = load_dataset(DATASET_NAME, split=DATASET_SPLIT)
    if DATASET_COUNT:
        dataset = dataset.select(range(min(DATASET_COUNT, len(dataset))))

    unique, question_types = collect_unique_paragraphs(dataset)
    total = len(unique)
    print(
        f"{len(dataset)} samples -> {total} unique paragraphs "
        f"(title {'included in' if INDEX_TITLE else 'excluded from'} the "
        f"embedded text). Starting ingestion...",
        flush=True,
    )

    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [
            executor.submit(process_paragraph, doc_id, title, text, collection)
            for doc_id, (title, text) in unique.items()
        ]
        for completed, future in enumerate(as_completed(futures), start=1):
            success, result = future.result()
            if not success:
                failures.append(result)
                print(f"[{completed}/{total}] {result}", flush=True)
            elif completed % 100 == 0 or completed == total:
                print(f"[{completed}/{total}] processed", flush=True)

    print(
        f"Seeding finished: succeeded={total - len(failures)}, "
        f"failed={len(failures)}.",
        flush=True,
    )
    print(f"Question types: {dict(sorted(question_types.items()))}", flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} paragraph(s) failed to embed")


if __name__ == "__main__":
    main()
