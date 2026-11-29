from __future__ import annotations

import json
import os
import time
from datetime import datetime

from datasets import load_dataset

from answer_generator import generate_answer, generateAnswerIrCOT
from evaluator import compute_scores, llm_as_judge, semantic_answer_similarity
from retriever import VectorRetriever

# Parquet mirror: the official xanhho repo is script-based and datasets>=4 no
# longer executes dataset scripts.
DATASET_NAME = os.getenv("DATASET_NAME", "framolfese/2WikiMultihopQA")
DATASET_SPLIT = os.getenv("DATASET_SPLIT", "validation")
COLLECTION_NAME = os.getenv(
    "COLLECTION_NAME", "two_wiki_pooled_for_baseline_validation"
)
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "results")
RERANKER_SETTINGS = (True, False)
K_VALUES = tuple(
    int(value) for value in os.getenv("K_VALUES", "2,3,5,10").split(",")
)

QUESTIONS = int(os.getenv("QUESTIONS", "1000"))

REQUEST_DELAY_SECONDS = float(os.getenv("REQUEST_DELAY_SECONDS", "1.0"))


def output_filename(model: str, questions, k: int, reranking: str, prompting: str) -> str:
    count = "AllQuestions" if questions is None else f"QuestionNum{questions}"
    return (
        f"results_2wiki_vector_rag_{prompting}_{reranking}_{count}_"
        f"EvidenceNum_{k}_model_{model}.json"
    )


def _load_previous_results(path: str) -> tuple[list[dict], set[int]]:
    """Resume support: a full sweep runs for hours, so a crash must not throw
    away everything already scored."""
    if not os.path.exists(path):
        return [], set()
    try:
        with open(path, "r", encoding="utf-8") as handle:
            previous = json.load(handle).get("detailed_results", [])
    except json.JSONDecodeError:
        print("Warnung: Bestehende Ergebnisdatei ist beschädigt. Beginne von vorne.")
        return [], set()
    print(f"Fortsetzung von {path}: {len(previous)} Fragen bereits bearbeitet.")
    return previous, {
        item["question_index"] for item in previous if "question_index" in item
    }


def _label(em: float, f1: float, similarity: float, judge: str) -> str:
    if em == 1:
        return "exact_match"
    if f1 >= 0.5:
        return "partial_lexical_match"
    if similarity >= 0.85 and judge == "yes":
        return "likely_equivalent_alias"
    if similarity >= 0.60:
        return "semantically_related_needs_review"
    return "likely_incorrect"


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _metrics(results: list[dict]) -> dict:
    scored = [item for item in results if item.get("metrics")]
    judged = [item.get("llm_judge_opinion") for item in results]
    correct = judged.count("yes")
    incorrect = judged.count("no")
    return {
        "count": len(results),
        "avg_retrieval_recall_at_k": _mean(
            [item["recall_at_k"] for item in results if "recall_at_k" in item]
        ),
        "avg_em": _mean([item["metrics"]["em"] for item in scored]),
        "avg_f1": _mean([item["metrics"]["f1"] for item in scored]),
        "avg_precision": _mean([item["metrics"]["precision"] for item in scored]),
        "avg_recall": _mean([item["metrics"]["recall"] for item in scored]),
        "avg_duration_seconds": _mean(
            [item["duration_seconds"] for item in results if "duration_seconds" in item]
        ),
        "avg_retrieval_time": _mean(
            [item["duration_retrieval"] for item in results if "duration_retrieval" in item]
        ),
        "avg_generator_time": _mean(
            [item["duration_generator"] for item in results if "duration_generator" in item]
        ),
        "llm_judge_accuracy": correct / (correct + incorrect)
        if (correct + incorrect)
        else 0.0,
        "llm_judge_correct": correct,
        "llm_judge_incorrect": incorrect,
        "avg_semantic_similarity": _mean(
            [item.get("semantic_similarity", 0.0) for item in scored]
        ),
    }


def metrics_by_type(results: list[dict]) -> dict[str, dict]:
    """Per question type. Not optional on this dataset: bridge_comparison's 4
    gold paragraphs cap its recall@k, which in the aggregate is
    indistinguishable from a retrieval failure."""
    grouped: dict[str, list[dict]] = {}
    for item in results:
        grouped.setdefault(item.get("type") or "unknown", []).append(item)
    return {name: _metrics(group) for name, group in sorted(grouped.items())}


def run_evaluation(retriever, questions, model, k, dataset, irCot=False):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    filepath = os.path.join(
        OUTPUT_DIR,
        output_filename(
            model=model.replace("/", "_").replace(":", "_"),
            questions=questions,
            k=k,
            reranking="reranked" if retriever.enable_reranker else "no_rerank",
            prompting="irCot" if irCot else "baseline",
        ),
    )
    detailed_results, processed = _load_previous_results(filepath)

    if questions is not None:
        dataset = dataset.select(range(min(questions, len(dataset))))

    print(f"Fragen zu bearbeiten: {len(dataset)}")
    print(
        f"Collection: {retriever.collection_name} | "
        f"Reranking: {retriever.enable_reranker} | "
        f"Kandidatenpool: {retriever.candidate_pool_size} | finales k: {retriever.k}"
    )

    failed: list[int] = []
    for index, row in enumerate(dataset):
        if index in processed:
            continue

        question = row["question"]
        ground_truth = row["answer"]
        time.sleep(REQUEST_DELAY_SECONDS)
        print("-" * 50)
        print(f"Frage {index + 1}/{len(dataset)}: {question}")
        try:
            generate = generateAnswerIrCOT if irCot else generate_answer
            answer, passages, usage, timeUsage = generate(
                question, retriever, model=model
            )

            gold_titles = set(row["supporting_facts"]["title"])
            retrieved_titles = {passage.title for passage in passages}
            recall_at_k = (
                len(gold_titles & retrieved_titles) / len(gold_titles)
                if gold_titles
                else 0.0
            )

            entry = {
                "question_index": index,
                # 2Wiki has no `level`; `type` is the only stratifier, and the
                # one that matters because of the 4-gold bridge_comparison.
                "type": row["type"],
                "question": question,
                "ground_truth": ground_truth,
                "num_retrieved_docs": len(passages),
                "num_gold_docs": len(gold_titles),
                "evidence": [
                    {"title": item.title, "text": item.text} for item in passages
                ],
                "supportingFactsTitles": row["supporting_facts"]["title"],
                "recall_at_k": recall_at_k,
                "duration_seconds": timeUsage.total_time,
                "duration_retrieval": timeUsage.retrieval_time,
                "duration_generator": timeUsage.generator_time,
            }

            if answer:
                em, f1, precision, recall = compute_scores(answer, ground_truth)
                judge = llm_as_judge(question, answer, ground_truth, model)
                similarity = semantic_answer_similarity(answer, ground_truth)
                entry.update({
                    "llm_answer": answer,
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "total_tokens": usage.total_tokens,
                    "llm_judge_opinion": judge,
                    "llm_judge_normalized": 1 if judge == "yes" else 0,
                    "metrics": {
                        "em": em,
                        "f1": f1,
                        "precision": precision,
                        "recall": recall,
                    },
                    "semantic_similarity": similarity,
                    "label": _label(em, f1, similarity, judge),
                })
                print(f"Erwartete Antwort: {ground_truth}")
                print(f"LLM Antwort:       {answer}")
                print(
                    f"EM: {em} | F1: {f1:.4f} | Zeit: {timeUsage.total_time:.2f}s | "
                    f"recall@k: {recall_at_k:.4f} ({len(gold_titles)} Gold-Absätze)"
                )
            else:
                print("Ergebnis:          FEHLER (Keine Antwort)")
                entry.update({"llm_answer": None, "metrics": None})

            detailed_results.append(entry)
        except Exception as error:
            print(f"Fehler bei Frage {index + 1}: {error}")
            failed.append(index)
            continue

        # Written after every question so a crash keeps the work done so far.
        with open(filepath, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "dataset": DATASET_NAME,
                    "split": DATASET_SPLIT,
                    "collection": retriever.collection_name,
                    "model": model,
                    "timestamp": datetime.now().isoformat(),
                    "total_tests": len(detailed_results),
                    "docs_per_question_config": retriever.k,
                    "reranker_enabled": retriever.enable_reranker,
                    "reranker_model": retriever.reranker_model,
                    "reranker_max_candidates": retriever.reranker_max_candidates,
                    "retrieval_candidate_pool_size": retriever.candidate_pool_size,
                    "overall_metrics": _metrics(detailed_results),
                    "metrics_by_type": metrics_by_type(detailed_results),
                    "detailed_results": detailed_results,
                },
                handle,
                ensure_ascii=False,
                indent=4,
            )

    overall = _metrics(detailed_results)
    print("\n" + "=" * 50)
    print("2WIKI VECTOR RAG BENCHMARK ABGESCHLOSSEN")
    print(f"Fehlgeschlagen: {failed}")
    print(f"Gesamtanzahl:      {overall['count']}")
    print(f"Average recall@k:  {overall['avg_retrieval_recall_at_k']*100:.2f}%")
    print(f"Average EM:        {overall['avg_em']*100:.2f}%")
    print(f"Average F1:        {overall['avg_f1']*100:.2f}%")
    for name, values in metrics_by_type(detailed_results).items():
        print(
            f"  {name:<20} n={values['count']:<5} "
            f"recall@k={values['avg_retrieval_recall_at_k']:.4f} "
            f"em={values['avg_em']:.4f} f1={values['avg_f1']:.4f}"
        )
    print("=" * 50)
    print(f"Ergebnisse gespeichert in: {filepath}")


def _check_collection(retriever, questions: int) -> None:
    """Fail loudly on an empty or unexpectedly small collection.

    Evaluating questions whose paragraphs were never indexed produces a low
    recall@k that looks exactly like bad retrieval, so this is checked once up
    front instead of being discovered in the results.
    """
    indexed = retriever.collection.count()
    print(f"Collection {retriever.collection_name!r}: {indexed} Dokumente.")
    if indexed == 0:
        raise RuntimeError(
            f"Collection {retriever.collection_name!r} ist leer - erst "
            "database/vector_database/seeder/vectordb_seeder/"
            "TwoWikiVectorDbSeeder.py ausführen."
        )
    # 2Wiki has 10 paragraphs per question, heavily deduplicated across
    # questions, so this is a floor rather than an exact expectation.
    if questions and indexed < questions:
        print(
            f"WARNUNG: nur {indexed} Dokumente indexiert, aber {questions} "
            "Fragen sollen ausgewertet werden - recall@k wird dadurch "
            "kuenstlich gedrueckt. QUESTIONS an den Seeder-Umfang anpassen."
        )


if __name__ == "__main__":
    try:
        dataset = load_dataset(DATASET_NAME, split=DATASET_SPLIT)
        questions = QUESTIONS or len(dataset)
        print(f"{DATASET_NAME} ({DATASET_SPLIT}): {len(dataset)} Fragen geladen.")
        print(
            f"Auswertung: {questions} Fragen x k={list(K_VALUES)} x "
            f"reranker={list(RERANKER_SETTINGS)} = "
            f"{questions * len(K_VALUES) * len(RERANKER_SETTINGS)} Fragen-Laeufe."
        )

        for model in ["gemma4-31b"]:
            for useIrCot in [False]:
                for enable_reranker in RERANKER_SETTINGS:
                    for k in K_VALUES:
                        retriever = VectorRetriever(
                            k=k,
                            enable_reranker=enable_reranker,
                            collection_name=COLLECTION_NAME,
                        )
                        _check_collection(retriever, questions)
                        run_evaluation(
                            retriever,
                            questions=questions,
                            model=model,
                            k=k,
                            dataset=dataset,
                            irCot=useIrCot,
                        )
    except Exception as error:
        print(f"Kritischer Fehler beim Setup: {error}")
