"""HotpotQA-style benchmark run against 2WikiMultiHopQA.

Sits next to run_hotpotqa.py and shares this directory's machinery by plain
sibling import - everything except the dataset is already dataset-agnostic.
The retriever adapters talk to the Core API, `HybridRunner` reads `question`,
`answer`, `supporting_facts.title` and `type`, and `compute_scores` scores an
answer string; none of that knows which dataset it came from, and 2Wiki
exposes the same field names as HotpotQA.

Two things differ from the HotpotQA run and matter for reading the numbers:

- `bridge_comparison` questions (20.8% of 2Wiki) have **4** gold paragraphs,
  not 2. `retrievalRecall` divides by the number of gold titles, so those
  questions cannot exceed 0.5 at k=2 or 0.75 at k=3 no matter how good
  retrieval is. Results are therefore also broken down per question type -
  read `by_type`, not just `averages`.
- 2Wiki's distractors were filtered by entity type, so they are the same kind
  of thing as the gold paragraphs. Expect lower absolute numbers than on
  HotpotQA and do not read that as a regression.

Run from this directory: python run_2wiki.py
"""

from __future__ import annotations

import json

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from datasets import load_dataset

from KgEval import HybridRunner, config_with_prompt_mode
from graphRagObjects import BenchmarkResult
from hippoRag2Benchmark.HippoRag2Retriever import HippoRag2Retriever
from hippoRagBenchmark.HippoRagRetriever import HippoRagRetriever
from lightRag2Benchmark.LightRag2Retriever import LightRag2Retriever
from lightRagOffTheShelveBenchmark.LightRagRetriever import LightRagRetriever
from pathRagBenchmark.PathRagRetriever import PathRagRetriever

MAX_WORKERS = 12
# Parquet mirror: the official xanhho repo is script-based and datasets>=4 no
# longer executes dataset scripts. Same fields, HotpotQA's exact shape.
DATASET_NAME = os.getenv("DATASET_NAME", "framolfese/2WikiMultihopQA")
DATASET_SPLIT = os.getenv("DATASET_SPLIT", "validation")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "results")


def _parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--vector-prompt",
        action="store_true",
        help=(
            "Use only the retrieved chunks with the Vector-RAG prompt and "
            "generation temperature; omit graph entities and relations."
        ),
    )
    return parser.parse_args(argv)


def getFileName(sanitized_model_name, questions, time, k, config):
    # "2wiki" prefix so these never land in the same namespace as the HotpotQA
    # result files, which carry no dataset marker.
    return (
        f"results_2wiki_graphRag_k_{k}_config_{config}_model_"
        f"{sanitized_model_name}_questions_{questions}_time_{time}.json"
    )


def run_evaluation(
        runner,
        model,
        questions,
        dataset,
        filepath,
        k,
        max_workers=MAX_WORKERS,
):
    dataset = dataset.select(range(questions))
    prepare = getattr(getattr(runner, "retriever", None), "prepare", None)
    if callable(prepare):
        preparation = prepare()
        with open(f"{filepath}.preparation.json", "w", encoding="utf-8") as stream:
            json.dump(preparation, stream, ensure_ascii=False, indent=2)
    print(
        f"Running {len(dataset)} questions with "
        f"{min(max_workers, len(dataset))} thread workers..."
    )

    with ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="2wiki",
    ) as executor:
        futures = [
            executor.submit(runner.run, row=row, model=model, index=i, k=k)
            for i, row in enumerate(dataset)
        ]
        # Retries against transient HTTP errors already happen inside the
        # retriever adapters. If a question still fails after those are
        # exhausted, skip just that question instead of crashing the whole
        # (multi-hour) sweep.
        results = []
        for future in futures:
            try:
                results.append(future.result())
            except Exception as error:
                print(f"Frage übersprungen nach Fehler: {error}")

    if not results:
        print("Keine erfolgreichen Ergebnisse - Lauf wird übersprungen.")
        return
    if len(results) < len(futures):
        print(f"{len(futures) - len(results)} von {len(futures)} Fragen übersprungen.")

    # from_results also fills by_type/counts_by_type - required here because
    # bridge_comparison's 4 gold paragraphs cap its recall at low k.
    benchmarkResult = BenchmarkResult.from_results(results)
    print(benchmarkResult)
    benchmarkResult.write_json(file_path=filepath)


if __name__ == "__main__":
    try:
        args = _parse_args()
        dataset = load_dataset(DATASET_NAME, split=DATASET_SPLIT)
        print(f"{DATASET_NAME} ({DATASET_SPLIT}): {len(dataset)} Fragen geladen.")

        hippoRagRetriever = HippoRagRetriever()
        lightRagRetriever = LightRagRetriever()
        # The recognition-memory ablation: same backend, filter on and off.
        hippoRag2Retriever = HippoRag2Retriever()
        hippoRag2NoFilterRetriever = HippoRag2Retriever(enable_triple_filter=False)
        lightRag2Retriever = LightRag2Retriever()
        pathRagRetriever = PathRagRetriever()
        pathRagFaithfulRetriever = PathRagRetriever(enable_rerank=False)

        for retriever in [
            lightRagRetriever,
            hippoRagRetriever,
            hippoRag2Retriever,
            hippoRag2NoFilterRetriever,
            lightRag2Retriever,
            pathRagRetriever,
            pathRagFaithfulRetriever,
        ]:
            for model in ["gemma4-31b"]:
                for questions in [100, 500]:
                    os.makedirs(OUTPUT_DIR, exist_ok=True)
                    hybridRunner = HybridRunner(
                        retriever=retriever,
                        use_vector_prompt=args.vector_prompt,
                    )
                    for k in [2, 3, 5]:
                        output_filepath = os.path.join(
                            OUTPUT_DIR,
                            getFileName(
                                k=k,
                                sanitized_model_name=model,
                                questions=questions,
                                time=datetime.now().strftime(
                                    "%Y-%m-%dT%H-%M-%S-%f"
                                ),
                                config=config_with_prompt_mode(
                                    retriever.getConfigInfo(),
                                    args.vector_prompt,
                                ),
                            ),
                        )
                        print(output_filepath)
                        run_evaluation(
                            model=model,
                            questions=questions,
                            dataset=dataset,
                            runner=hybridRunner,
                            filepath=output_filepath,
                            k=k,
                            max_workers=MAX_WORKERS,
                        )
    except Exception as e:
        print(f"Kritischer Fehler beim Setup: {e}")
