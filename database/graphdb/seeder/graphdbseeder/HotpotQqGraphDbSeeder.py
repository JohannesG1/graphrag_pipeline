from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

import requests
from datasets import load_dataset


API_BASE_URL = "http://127.0.0.1:8001"
DATASET_START = 0
DATASET_COUNT = 2500
MAX_WORKERS = 60
REQUEST_BACKOFF_CAP_SECONDS = 30.0
ABORT_AFTER_CONSECUTIVE_FAILURES = 0

INDEXING_TYPED_API_PATH = "/indexingTyped/index"
ONTOLOGY_OVERLAY_API_PATH = "/ontologyOverlay/index"
ONTOLOGY_OVERLAY_API_PATH_NOTBOX = "/ontologyOverlay/indexNoTbox"
# Overlay ohne T-Box, gleiche Pipeline, nur die Ontologie unterscheidet sich.
ONTOLOGY_OVERLAY_API_PATH_SMALL = "/ontologyOverlay/small/index"
ONTOLOGY_OVERLAY_API_PATH_YAGO45 = "/ontologyOverlay/yago45/index"
ONTOLOGY_OVERLAY_API_PATH_DBPEDIA = "/ontologyOverlay/dbpedia/index"

API_PATH_LIGHT_RAG_BASE = "/lightRag/index"




API_PATH = ONTOLOGY_OVERLAY_API_PATH_NOTBOX
# Gesetzt, sobald der Lauf abbricht - laufende Retries geben dann
# sofort auf, statt noch minutenlang gegen einen toten Core zu laufen.
_ABORT = threading.Event()


@dataclass(frozen=True)
class SeederConfig:
    api_base_url: str
    api_path: str
    dataset_name: str
    dataset_config: str
    dataset_split: str
    dataset_start: int
    dataset_count: int
    max_workers: int
    api_timeout_seconds: float
    api_wait_seconds: float
    request_max_attempts: int
    request_backoff_cap_seconds: float
    abort_after_consecutive_failures: int

    @classmethod
    def from_environment(cls) -> "SeederConfig":
        # Fail loudly instead of silently ignoring a stale deployment env var.
        backend = os.getenv("RAG_BACKEND")
        if backend is not None and backend.strip().lower() != "light":
            raise ValueError(
                f"RAG_BACKEND={backend!r} is no longer supported - the hippo "
                "backend was removed because HippoRAG retrieval reuses the "
                "LightRAG graph. Unset it or set it to 'light'."
            )

        config = cls(
            api_base_url=os.getenv("API_BASE_URL", API_BASE_URL).rstrip("/"),
            api_path=os.getenv("API_PATH", API_PATH).strip(),
            dataset_name=os.getenv("DATASET_NAME", "hotpotqa/hotpot_qa"),
            dataset_config=os.getenv("DATASET_CONFIG", "distractor"),
            dataset_split=os.getenv("DATASET_SPLIT", "validation"),
            dataset_start=int(os.getenv("DATASET_START", str(DATASET_START))),
            dataset_count=int(os.getenv("DATASET_COUNT", str(DATASET_COUNT))),
            max_workers=int(os.getenv("MAX_WORKERS", str(MAX_WORKERS))),
            api_timeout_seconds=float(os.getenv("API_TIMEOUT_SECONDS", "600")),
            api_wait_seconds=float(os.getenv("API_WAIT_SECONDS", "600")),
            request_max_attempts=int(os.getenv("REQUEST_MAX_ATTEMPTS", "6")),
            request_backoff_cap_seconds=float(os.getenv(
                "REQUEST_BACKOFF_CAP_SECONDS",
                str(REQUEST_BACKOFF_CAP_SECONDS),
            )),
            abort_after_consecutive_failures=int(os.getenv(
                "ABORT_AFTER_CONSECUTIVE_FAILURES",
                str(ABORT_AFTER_CONSECUTIVE_FAILURES),
            )),
        )
        config.validate()
        return config

    def validate(self) -> None:
        if not self.api_base_url:
            raise ValueError("API_BASE_URL must not be empty")
        if not self.api_path.startswith("/"):
            raise ValueError("API_PATH must start with a slash")
        if self.dataset_start < 0:
            raise ValueError("DATASET_START must not be negative")
        if self.dataset_count < 0:
            raise ValueError("DATASET_COUNT must not be negative")
        if self.max_workers < 1:
            raise ValueError("MAX_WORKERS must be positive")
        if self.api_timeout_seconds <= 0 or self.api_wait_seconds <= 0:
            raise ValueError("API timeout values must be positive")
        if self.request_max_attempts < 1:
            raise ValueError("REQUEST_MAX_ATTEMPTS must be positive")
        if self.request_backoff_cap_seconds <= 0:
            raise ValueError(
                "REQUEST_BACKOFF_CAP_SECONDS must be positive"
            )
        if self.abort_after_consecutive_failures < 0:
            raise ValueError(
                "ABORT_AFTER_CONSECUTIVE_FAILURES must not be negative"
            )


def extract_paragraphs(sample: dict[str, Any]) -> list[tuple[str, list[str]]]:
    """Extract document titles and their sentences from a HotpotQA sample."""
    return list(zip(sample["context"]["title"], sample["context"]["sentences"]))



def wait_for_api(config: SeederConfig) -> None:
    """Wait until the Core service and its Neo4j dependency are ready."""
    url = f"{config.api_base_url}/health/ready"
    deadline = time.monotonic() + config.api_wait_seconds
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            response = requests.get(url, timeout=min(5.0, config.api_timeout_seconds))
            response.raise_for_status()
            if response.json().get("status") == "ready":
                print(f"GraphRAG API is ready at {url}", flush=True)
                return
        except (requests.RequestException, ValueError) as error:
            last_error = error
        time.sleep(2.0)
    raise RuntimeError(
        f"GraphRAG API did not become ready within {config.api_wait_seconds:g}s: "
        f"{last_error}"
    )


def _post_with_retry(
    url: str,
    *,
    payload: dict[str, Any],
    config: SeederConfig,
    headers: dict[str, str] | None = None,
) -> requests.Response:
    last_error: Exception | None = None
    for attempt in range(config.request_max_attempts):
        if _ABORT.is_set():
            raise RuntimeError(f"request to {url} skipped - run is aborting")
        try:
            response = requests.post(
                url,
                json=payload,
                headers=headers,
                timeout=config.api_timeout_seconds,
            )
            if response.status_code == 429 or response.status_code >= 500:
                response.raise_for_status()
            response.raise_for_status()
            return response
        except requests.RequestException as error:
            last_error = error
            if attempt + 1 < config.request_max_attempts:
                time.sleep(
                    min(config.request_backoff_cap_seconds, 2.0**attempt)
                )
    raise RuntimeError(
        f"request to {url} failed after {config.request_max_attempts} attempts: "
        f"{last_error}"
    ) from last_error


def _should_abort(config: SeederConfig, consecutive_failures: int) -> bool:
    """Haeuft sich eine Serie von Fehlern, ist der Core weg und jeder weitere
    Request faellt ebenfalls durch. Frueh abbrechen laesst den Job neu starten,
    dessen wait_for_api auf den Core wartet und der alles bereits Indexierte
    ueberspringt - statt Stunden gegen ein totes Backend zu laufen."""
    return (
        config.abort_after_consecutive_failures > 0
        and consecutive_failures >= config.abort_after_consecutive_failures
    )


def build_api_request(
    text: str, title: str, api_path: str = API_PATH
) -> tuple[str, dict[str, Any]]:
    """LightRAG performs chunking and embedding in the Core API. Its stable
    document IDs make repeated Kubernetes Jobs idempotent."""
    return api_path, {"name": title, "text": text}


def send_text_to_api(
    text: str, title: str, config: SeederConfig
) -> tuple[bool, dict[str, Any] | str]:
    try:
        path, payload = build_api_request(
            text=text, title=title, api_path=config.api_path
        )
        response = _post_with_retry(
            f"{config.api_base_url}{path}", payload=payload, config=config
        )
        return True, response.json()
    except (RuntimeError, ValueError) as error:
        return False, f"API error for {title!r}: {error}"


def _load_selected_dataset(config: SeederConfig):
    dataset = load_dataset(
        config.dataset_name,
        config.dataset_config,
        split=config.dataset_split,
    )
    start = min(config.dataset_start, len(dataset))
    stop = (
        len(dataset)
        if config.dataset_count == 0
        else min(start + config.dataset_count, len(dataset))
    )
    return dataset.select(range(start, stop))


def run(config: SeederConfig) -> None:
    _ABORT.clear()
    wait_for_api(config)
    print(
        f"Loading {config.dataset_name}/{config.dataset_config} "
        f"({config.dataset_split})...",
        flush=True,
    )
    dataset = _load_selected_dataset(config)
    endpoint = f"{config.api_base_url}{config.api_path}"
    print(
        f"Indexing {len(dataset)} samples through {endpoint} with "
        f"{config.max_workers} workers...",
        flush=True,
    )

    failures: list[str] = []
    consecutive_failures = 0
    aborted = False

    with ThreadPoolExecutor(max_workers=config.max_workers) as executor:
        futures = []
        for row in dataset:
            for title, sentences in extract_paragraphs(row):
                text = " ".join(sentences).strip()
                if not text:
                    continue
                futures.append(
                    executor.submit(send_text_to_api, text, title, config)
                )

        total = len(futures)
        print(f"Submitted {total} paragraphs.", flush=True)
        for completed, future in enumerate(as_completed(futures), start=1):
            success, result = future.result()
            if not success:
                failures.append(str(result))
                consecutive_failures += 1
                print(f"[{completed}/{total}] {result}", flush=True)
                if _should_abort(config, consecutive_failures):
                    aborted = True
                    _ABORT.set()
                    executor.shutdown(wait=False, cancel_futures=True)
                    break
                continue
            consecutive_failures = 0
            if completed % 10 == 0 or completed == total:
                print(f"[{completed}/{total}] completed", flush=True)

    succeeded = total - len(failures)
    print(
        f"Seeding finished: succeeded={succeeded}, "
        f"failed={len(failures)}.",
        flush=True,
    )
    if aborted:
        raise RuntimeError(
            f"aborted after {consecutive_failures} consecutive failures - "
            "restart the Job, it skips everything already indexed"
        )
    if failures:
        raise RuntimeError(f"{len(failures)} paragraph(s) failed to index")


def main() -> None:
    run(SeederConfig.from_environment())


if __name__ == "__main__":
    main()
