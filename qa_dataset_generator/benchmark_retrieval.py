"""Benchmark Core retrieval with the validated synthetic multi-hop questions."""

from __future__ import annotations

import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import requests

try:
    from .benchmark_dataset import compute_retrieval_metrics, write_json
except ImportError:  # Direct execution: python qa_dataset_generator/benchmark_retrieval.py
    from benchmark_dataset import compute_retrieval_metrics, write_json


PROGRAM_DIR = Path(__file__).resolve().parent
RagBackend = Literal["light"]


def load_questions(path: Path, limit: int = 0) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Fragen fehlen: {path}. Führe zuerst generate_qa_dataset.py aus."
        )
    questions: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            question = json.loads(line)
            gold_count = len(question.get("gold_passage_ids", []))
            if not question.get("question") or not (1 <= gold_count <= 4):
                raise ValueError(f"Ungültige Frage in Zeile {line_number}")
            questions.append(question)
            if limit and len(questions) == limit:
                break
    return questions


def retrieve_passage_ids(
    *,
    base_url: str,
    backend: RagBackend,
    question: str,
    k: int,
    timeout_seconds: float,
) -> list[str]:
    if backend != "light":
        raise ValueError(f"Unbekanntes Backend: {backend}")
    response = requests.post(
        f"{base_url.rstrip('/')}/lightRag/retrieve",
        json={
            "question": question,
            "mode": "hybrid",
            "top_k": max(40, k),
            "top_k_chunks": k,
            "max_context_characters": 200_000,
        },
        timeout=timeout_seconds,
    )
    response.raise_for_status()
    result = response.json()
    return [
        str(item["chunk"]["document_name"])
        for item in result.get("chunks", [])
    ]


def evaluate_question(
    question: dict[str, Any],
    *,
    backend: RagBackend,
    base_url: str,
    k: int,
    timeout_seconds: float,
    max_attempts: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    last_error: Exception | None = None
    for attempt in range(max_attempts):
        try:
            retrieved_ids = retrieve_passage_ids(
                base_url=base_url,
                backend=backend,
                question=str(question["question"]),
                k=k,
                timeout_seconds=timeout_seconds,
            )
            metrics = compute_retrieval_metrics(
                question["gold_passage_ids"],
                retrieved_ids,
                k=k,
            )
            return {
                "id": question["id"],
                "question": question["question"],
                "type": question.get("type"),
                "scope": question.get("scope"),
                "gold_passage_ids": question["gold_passage_ids"],
                "retrieved_passage_ids": retrieved_ids,
                "duration_seconds": time.perf_counter() - started,
                "metrics": metrics,
                "error": None,
            }
        except (requests.RequestException, KeyError, TypeError, ValueError) as error:
            last_error = error
            if attempt + 1 < max_attempts:
                time.sleep(min(8.0, 2.0**attempt))
    return {
        "id": question.get("id"),
        "question": question.get("question"),
        "gold_passage_ids": question.get("gold_passage_ids"),
        "retrieved_passage_ids": [],
        "duration_seconds": time.perf_counter() - started,
        "metrics": None,
        "error": str(last_error),
    }


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Fasst die Retrieval-Ergebnisse zusammen; Fragen brauchen 1 bis 4 Gold-Passagen."""
    successful = [item for item in results if item["metrics"] is not None]
    if not successful:
        return {
            "successful_questions": 0,
            "failed_questions": len(results),
            "avg_recall_at_k": 0.0,
            "joint_success_at_k": 0.0,
            "hop_recall_at_k_by_position": {},
            "joint_success_at_k_by_hop_count": {},
            "mean_reciprocal_rank_first_gold": 0.0,
            "avg_duration_seconds": 0.0,
        }

    max_hop_count = max(len(item["metrics"]["hop_hits_at_k"]) for item in successful)
    hop_recall_by_position = {}
    for position in range(max_hop_count):
        hits = [
            item["metrics"]["hop_hits_at_k"][position]
            for item in successful
            if position < len(item["metrics"]["hop_hits_at_k"])
        ]
        if hits:
            hop_recall_by_position[str(position + 1)] = statistics.fmean(hits)

    joint_success_by_hop_count = {}
    for hop_count in sorted({len(item["gold_passage_ids"]) for item in successful}):
        matching = [
            item for item in successful if len(item["gold_passage_ids"]) == hop_count
        ]
        joint_success_by_hop_count[str(hop_count)] = statistics.fmean(
            item["metrics"]["joint_success_at_k"] for item in matching
        )

    return {
        "successful_questions": len(successful),
        "failed_questions": len(results) - len(successful),
        "avg_recall_at_k": statistics.fmean(
            item["metrics"]["recall_at_k"] for item in successful
        ),
        "joint_success_at_k": statistics.fmean(
            item["metrics"]["joint_success_at_k"] for item in successful
        ),
        "hop_recall_at_k_by_position": hop_recall_by_position,
        "joint_success_at_k_by_hop_count": joint_success_by_hop_count,
        "mean_reciprocal_rank_first_gold": statistics.fmean(
            item["metrics"]["reciprocal_rank_first_gold"] for item in successful
        ),
        "avg_duration_seconds": statistics.fmean(
            item["duration_seconds"] for item in successful
        ),
    }


def run_benchmark(
    *,
    questions_path: Path,
    output_dir: Path,
    backend: RagBackend,
    base_url: str,
    k_values: list[int],
    question_limit: int,
    max_workers: int,
    timeout_seconds: float,
    max_attempts: int,
) -> list[dict[str, Any]]:
    questions = load_questions(questions_path, question_limit)
    if not questions:
        raise ValueError("Der Fragendatensatz ist leer.")
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[dict[str, Any]] = []

    for k in k_values:
        print(f"Benchmarke {len(questions)} Fragen mit {backend}, k={k} ...")
        results: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(
                    evaluate_question,
                    question,
                    backend=backend,
                    base_url=base_url,
                    k=k,
                    timeout_seconds=timeout_seconds,
                    max_attempts=max_attempts,
                )
                for question in questions
            ]
            for position, future in enumerate(as_completed(futures), start=1):
                results.append(future.result())
                print(f"k={k}: {position}/{len(futures)}")

        results.sort(key=lambda item: str(item.get("id")))
        output = {
            "backend": backend,
            "k": k,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "questions_path": str(questions_path.resolve()),
            "summary": summarize(results),
            "results": results,
        }
        output_path = output_dir / f"retrieval_{backend}_k_{k}.json"
        write_json(output, output_path)
        print(f"Ergebnis gespeichert: {output_path.resolve()}")
        outputs.append(output)
    return outputs


def main() -> int:
    # ---------------------------------------------------------------------
    # Benchmark-Konfiguration: Parameter werden direkt hier gesteuert.
    # ---------------------------------------------------------------------
    questions_path = PROGRAM_DIR / "output" / "questions.jsonl"
    output_dir = PROGRAM_DIR / "output" / "retrieval_results"
    backend: RagBackend = "light"
    base_url = "http://127.0.0.1:8000"
    k_values = [2, 3, 5, 10]
    question_limit = 0  # 0 = alle validierten Fragen
    max_workers = 8
    timeout_seconds = 600.0
    max_attempts = 3

    try:
        outputs = run_benchmark(
            questions_path=questions_path,
            output_dir=output_dir,
            backend=backend,
            base_url=base_url,
            k_values=k_values,
            question_limit=question_limit,
            max_workers=max_workers,
            timeout_seconds=timeout_seconds,
            max_attempts=max_attempts,
        )
    except (FileNotFoundError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        print(f"Fehler: {error}", file=sys.stderr)
        return 1

    for output in outputs:
        print(f"k={output['k']}: {output['summary']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
