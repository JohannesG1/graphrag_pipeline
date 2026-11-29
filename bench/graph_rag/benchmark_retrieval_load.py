"""Compare retrieval concurrency on a fixed local question set without answer generation."""

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import requests
from pathRagBenchmark.PathRagRetriever import PathRagRetriever


def quantile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def retrieve(base_url, backend, row, payload, http_client=requests):
    started = time.perf_counter()
    record = {"question_id": row.get("_id", row.get("id")), "question": row["question"]}
    try:
        response = http_client.post(
            base_url.rstrip("/") + {"qasa": "/qasa/retrieve", "pathrag": "/pathRag/retrieve"}[backend],
            json={**payload, "question": row["question"]}, timeout=(10, payload["timeout_seconds"] + 15),
        )
        record["status"] = response.status_code
        try:
            body = response.json()
        except ValueError:
            body = {"message": response.text[:1000]}
        record["ok"] = response.ok and isinstance(body, dict) and isinstance(body.get("chunks"), list)
        if record["ok"]:
            record["execution"] = body.get("execution")
            record["diagnostics"] = body.get("diagnostics")
            titles = {item["chunk"].get("document_name") or item["chunk"].get("document_id") for item in body["chunks"]}
            facts = row.get("supporting_facts", {})
            gold = set(facts.get("title", [])) if isinstance(facts, dict) else {item[0] for item in facts}
            record["retrieved_titles"] = sorted(title for title in titles if title)
            if gold:
                record["retrieval_recall"] = len(gold & titles) / len(gold)
                record["all_gold_found"] = gold <= titles
        else:
            record["error"] = body
    except requests.RequestException as error:
        record.update(ok=False, status=None, error={"type": type(error).__name__, "message": str(error)})
    record["elapsed_seconds"] = time.perf_counter() - started
    return record


def run_cell(base_url, backend, rows, payload, workers, output):
    started = time.perf_counter()
    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(retrieve, base_url, backend, row, payload) for row in rows]
        for future in as_completed(pending):
            result = {"kind": "request", "backend": backend, "workers": workers, **future.result()}
            results.append(result)
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()
    elapsed = time.perf_counter() - started
    successes = [row for row in results if row["ok"]]
    summary = {
        "kind": "summary", "backend": backend, "workers": workers,
        "requests": len(results), "successful": len(successes),
        "timeouts": sum(row.get("status") == 504 or (isinstance(row.get("error"), dict) and row["error"].get("type") in {"ReadTimeout", "ConnectTimeout"}) for row in results),
        "elapsed_seconds": elapsed, "successful_per_minute": len(successes) * 60 / max(elapsed, 1e-9),
        "all_requests_p50_seconds": quantile([row["elapsed_seconds"] for row in results], 0.5),
        "all_requests_p95_seconds": quantile([row["elapsed_seconds"] for row in results], 0.95),
        "successful_p95_seconds": quantile([row["elapsed_seconds"] for row in successes], 0.95),
    }
    output.write(json.dumps(summary) + "\n")
    output.flush()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions", type=Path, help="JSON list or JSONL with question and optional supporting_facts")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--backends", nargs="+", choices=["qasa", "pathrag"], default=["qasa", "pathrag"])
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--timeout-seconds", type=float, default=150)
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("output/retrieval_load"))
    args = parser.parse_args()
    if args.limit < 1 or any(worker < 1 for worker in args.workers) or not 0 < args.timeout_seconds <= 600:
        parser.error("limit/workers must be positive; timeout must be in (0, 600]")
    raw = args.questions.read_bytes()
    text = raw.decode("utf-8-sig")
    rows = (json.loads(text) if text.lstrip().startswith("[") else [json.loads(line) for line in text.splitlines() if line.strip()])[:args.limit]
    if not rows or any(not isinstance(row.get("question"), str) or not row["question"].strip() for row in rows):
        parser.error("question set must contain nonempty question strings")
    payload = {"timeout_seconds": args.timeout_seconds, "enable_rerank": args.rerank, "top_k_chunks": 5}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = args.output_dir / ("retrieval_load_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".jsonl")
    with destination.open("x", encoding="utf-8") as output:
        output.write(json.dumps({"kind": "configuration", "base_url": args.base_url, "question_sha256": hashlib.sha256(raw).hexdigest(), "question_count": len(rows), "payload": payload, "workers": args.workers, "backends": args.backends}) + "\n")
        for backend in args.backends:
            if backend == "pathrag":
                preparation = PathRagRetriever(base_url=args.base_url).prepare()
                output.write(json.dumps({"kind": "preparation", "backend": backend, **preparation}) + "\n")
                output.flush()
            for workers in args.workers:
                print(json.dumps(run_cell(args.base_url, backend, rows, payload, workers, output)), flush=True)
    print(destination)


if __name__ == "__main__":
    main()
