import json
import time
import requests
import chromadb
import hashlib
import argparse
from datasets import load_dataset
from typing import List, Dict, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed


# Configuration
CHROMA_HOST = "localhost"
CHROMA_PORT = 8000
COLLECTION_NAME = "distractor_pooled_for_baseline_validation_v3"

EMBEDDING_URL = "https://your-llm-server.example/v1/embeddings"
EMBEDDING_MODEL = "qwen3-embedding-4b"

DATASET_RANGE = None  # Example: range(10000)


def get_embedding(text: str, max_retries: int = 3, timeout: int = 60) -> Optional[List[float]]:
    """Fetch embedding from remote th.mylab service with retries."""
    payload = json.dumps({
        "input": text,
        "model": EMBEDDING_MODEL
    })

    headers = {
        "accept": "application/json",
        "Content-Type": "application/json"
    }

    for attempt in range(1, max_retries + 1):
        try:
            response = requests.post(
                EMBEDDING_URL,
                headers=headers,
                data=payload,
                timeout=timeout,
            )
            response.raise_for_status()
            response_json = response.json()
            return response_json["data"][0]["embedding"]

        except Exception as e:
            print(f"Embedding failed, attempt {attempt}/{max_retries}: {e}")

            if attempt < max_retries:
                time.sleep(2 * attempt)

    return None


def extract_paragraphs(sample: Dict) -> List[Tuple[str, List[str]]]:
    """Extract titles and sentences from HotpotQA sample."""
    titles = sample["context"]["title"]
    sentences = sample["context"]["sentences"]
    return list(zip(titles, sentences))


def get_supporting_titles(sample: Dict) -> set:
    """Extract supporting document titles for metadata."""
    return set(sample["supporting_facts"]["title"])


def make_doc_id(title: str, text: str) -> str:
    """Generate the exact same ChromaDB ID as the original ingestion script."""
    content_hash = hashlib.md5(text.encode("utf-8")).hexdigest()
    return f"{title}_{content_hash}"


def build_unique_docs(dataset) -> Dict[str, Tuple[str, List[str], bool, str]]:
    """
    Build the same unique_docs mapping as your original script.

    Returns:
        doc_id -> (title, sentences, is_supporting, text)
    """
    unique_docs = {}

    for sample in dataset:
        paragraphs = extract_paragraphs(sample)
        supporting_titles = get_supporting_titles(sample)

        for title, sentences in paragraphs:
            text = " ".join(sentences).strip()

            if not text:
                continue

            doc_id = make_doc_id(title, text)

            if doc_id not in unique_docs:
                is_supporting = title in supporting_titles
                unique_docs[doc_id] = (title, sentences, is_supporting, text)

    return unique_docs


def batched(items: List[str], batch_size: int):
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]


def index_missing_document(
    doc_id: str,
    title: str,
    sentences: List[str],
    is_supporting: bool,
    text: str,
    collection,
) -> Tuple[bool, str]:
    """
    Embed and add one missing document.

    Returns:
        (success, message)
    """
    embedding = get_embedding(text)

    if embedding is None:
        return False, f"Embedding failed for {doc_id}"

    try:
        collection.add(
            ids=[doc_id],
            embeddings=[embedding],
            documents=[text],
            metadatas=[{
                "title": title,
                "is_supporting": is_supporting,
            }],
        )
        return True, doc_id

    except Exception as e:
        return False, f"ChromaDB add failed for {doc_id}: {e}"


def safe_chroma_get(collection, max_retries: int = 5, **kwargs):
    """Retry Chroma get calls if the HTTP server drops the connection."""
    for attempt in range(1, max_retries + 1):
        try:
            return collection.get(**kwargs)
        except Exception as e:
            print(f"Chroma get failed, attempt {attempt}/{max_retries}: {e}")

            if attempt == max_retries:
                raise

            time.sleep(2 * attempt)


def safe_chroma_add(collection, max_retries: int = 5, **kwargs):
    """Retry Chroma add calls if the HTTP server drops the connection."""
    for attempt in range(1, max_retries + 1):
        try:
            return collection.add(**kwargs)
        except Exception as e:
            print(f"Chroma add failed, attempt {attempt}/{max_retries}: {e}")

            if attempt == max_retries:
                raise

            time.sleep(2 * attempt)


def load_existing_chroma_ids(collection, page_size: int = 1000) -> set:
    """
    Load all existing Chroma IDs by paging through the collection.

    This avoids sending thousands of IDs in one HTTP request.
    """
    total_in_chroma = collection.count()
    existing_ids = set()

    print(f"Loading existing Chroma IDs from collection...")
    print(f"Chroma collection count: {total_in_chroma}")

    for offset in range(0, total_in_chroma, page_size):
        result = safe_chroma_get(
            collection,
            limit=page_size,
            offset=offset,
            include=[],
        )

        batch_ids = result["ids"]
        existing_ids.update(batch_ids)

        print(
            f"Loaded Chroma IDs [{min(offset + page_size, total_in_chroma)}/{total_in_chroma}]"
        )

    return existing_ids


def index_missing_document(
    doc_id: str,
    title: str,
    sentences: List[str],
    is_supporting: bool,
    text: str,
    collection,
) -> Tuple[bool, str]:
    """
    Embed and add one missing document.

    Returns:
        (success, message)
    """
    embedding = get_embedding(text)

    if embedding is None:
        return False, f"Embedding failed for {doc_id}"

    try:
        safe_chroma_add(
            collection,
            ids=[doc_id],
            embeddings=[embedding],
            documents=[text],
            metadatas=[{
                "title": title,
                "is_supporting": is_supporting,
            }],
        )
        return True, doc_id

    except Exception as e:
        return False, f"ChromaDB add failed for {doc_id}: {e}"


def check_and_repair(
    collection,
    unique_docs: Dict[str, Tuple[str, List[str], bool, str]],
    batch_size: int,
    max_workers: int,
):
    """
    Check expected HotpotQA IDs against existing Chroma IDs.

    Existing docs are only counted.
    Missing docs are embedded and added.
    """
    total_expected = len(unique_docs)

    existing_chroma_ids = load_existing_chroma_ids(
        collection=collection,
        page_size=batch_size,
    )

    expected_ids = set(unique_docs.keys())

    existing_expected_ids = expected_ids.intersection(existing_chroma_ids)
    missing_ids = list(expected_ids - existing_chroma_ids)

    existing_count = len(existing_expected_ids)
    missing_count = len(missing_ids)

    print("\nID comparison completed.")
    print(f"Expected unique docs:       {total_expected}")
    print(f"Existing expected docs:     {existing_count}")
    print(f"Missing expected docs:      {missing_count}")
    print(f"Extra docs in Chroma:       {len(existing_chroma_ids - expected_ids)}")

    reindexed_count = 0
    failed_count = 0
    failed_ids = []

    if not missing_ids:
        print("No missing documents found.")
        return {
            "total_expected": total_expected,
            "existing_count": existing_count,
            "missing_count": missing_count,
            "reindexed_count": 0,
            "failed_count": 0,
            "failed_ids": [],
        }

    print(f"\nAttempting to re-index {len(missing_ids)} missing documents...")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {}

        for doc_id in missing_ids:
            title, sentences, is_supporting, text = unique_docs[doc_id]

            future = executor.submit(
                index_missing_document,
                doc_id,
                title,
                sentences,
                is_supporting,
                text,
                collection,
            )

            futures[future] = doc_id

        completed = 0

        for future in as_completed(futures):
            completed += 1
            success, message = future.result()

            if success:
                reindexed_count += 1

                if reindexed_count % 10 == 0:
                    print(
                        f"[{completed}/{missing_count}] "
                        f"Re-indexed {reindexed_count} documents..."
                    )

            else:
                failed_count += 1
                failed_ids.append(futures[future])
                print(f"[{completed}/{missing_count}] ERROR: {message}")

    return {
        "total_expected": total_expected,
        "existing_count": existing_count,
        "missing_count": missing_count,
        "reindexed_count": reindexed_count,
        "failed_count": failed_count,
        "failed_ids": failed_ids,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=CHROMA_HOST)
    parser.add_argument("--port", type=int, default=CHROMA_PORT)
    parser.add_argument("--collection", default=COLLECTION_NAME)
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--max-workers", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--failed-output", default="failed_reindex_ids.txt")
    args = parser.parse_args()

    print(f"Connecting to ChromaDB at {args.host}:{args.port}...")

    try:
        chroma_client = chromadb.HttpClient(host=args.host, port=args.port)

        # Important: do not use get_or_create_collection here.
        # If the collection name is wrong, this should fail loudly.
        collection = chroma_client.get_collection(name=args.collection)

        print(f"Collection '{args.collection}' ready.")
        print(f"Current Chroma count: {collection.count()}")

    except Exception as e:
        print(f"Failed to connect to ChromaDB or collection: {e}")
        exit(1)

    print("Loading HotpotQA distractor train split...")
    dataset = load_dataset("hotpot_qa", "distractor", split="train")

    if DATASET_RANGE:
        dataset = dataset.select(DATASET_RANGE)

    if args.limit is not None:
        dataset = dataset.select(range(args.limit))

    print(f"Processing {len(dataset)} samples for unique paragraphs...")
    unique_docs = build_unique_docs(dataset)

    print(f"Found {len(unique_docs)} unique expected paragraphs.")
    print("Checking ChromaDB and repairing missing documents...")

    stats = check_and_repair(
        collection=collection,
        unique_docs=unique_docs,
        batch_size=args.batch_size,
        max_workers=args.max_workers,
    )

    print("\nRepair completed.")
    print(f"Expected unique docs:       {stats['total_expected']}")
    print(f"Already existing in Chroma: {stats['existing_count']}")
    print(f"Missing found:              {stats['missing_count']}")
    print(f"Successfully re-indexed:    {stats['reindexed_count']}")
    print(f"Failed to re-index:         {stats['failed_count']}")

    if stats["failed_ids"]:
        with open(args.failed_output, "w", encoding="utf-8") as f:
            for doc_id in stats["failed_ids"]:
                f.write(doc_id + "\n")

        print(f"Failed IDs written to: {args.failed_output}")

    print(f"Final Chroma count: {collection.count()}")