import errno
import time
import json
import os
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from datasets import load_dataset
from retriever import VectorRetriever
from evaluator import compute_scores, llm_as_judge, semantic_answer_similarity
from answer_generator import generate_answer, TimeUsage, generateAnswerIrCOT

# True: 4k Vektorkandidaten laden und höchstens 20 mit chat-fast reranken.
# False: die direkten Top-k-Ergebnisse der Vektorsuche verwenden.
MAX_WORKERS = 8
CHECKPOINT_INTERVAL = 10
FILE_OPERATION_ATTEMPTS = 5
RETRYABLE_FILE_ERRNOS = {errno.EACCES, errno.EPERM, errno.EINVAL}


def _retry_file_delay(attempt):
    time.sleep(0.2 * (2 ** attempt))


def _load_json_with_retry(path, attempts=FILE_OPERATION_ATTEMPTS):
    for attempt in range(attempts):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                return json.load(handle)
        except (OSError, json.JSONDecodeError) as error:
            retryable = (
                isinstance(error, json.JSONDecodeError)
                or error.errno in RETRYABLE_FILE_ERRNOS
            )
            if not retryable or attempt == attempts - 1:
                raise
            _retry_file_delay(attempt)


def _write_json_atomic(path, payload, attempts=FILE_OPERATION_ATTEMPTS):
    output_path = os.path.abspath(path)
    temporary_path = f"{output_path}.{os.getpid()}.tmp"

    for attempt in range(attempts):
        try:
            with open(temporary_path, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=4)
            os.replace(temporary_path, output_path)
            return
        except OSError as error:
            if error.errno not in RETRYABLE_FILE_ERRNOS or attempt == attempts - 1:
                if os.path.exists(temporary_path):
                    error.add_note(
                        f"Der letzte vollstaendige Zwischenstand liegt unter: {temporary_path}"
                    )
                raise
            _retry_file_delay(attempt)


def _run_question(index, row, retriever, model, ir_cot, question_count):
    question = row['question']
    ground_truth = row['answer']
    time.sleep(1)
    print("-" * 50)
    print(f"Frage {index + 1}/{question_count}: {question}")

    if ir_cot:
        answer, passages, usage, timeUsage = generateAnswerIrCOT(question, retriever, model=model)
    else:
        answer, passages, usage, timeUsage = generate_answer(question, retriever, model=model)
    gold_titles = set(row["supporting_facts"]["title"])
    retrieved_titles = set(passage.title for passage in passages)
    found_gold_docs = len(gold_titles.intersection(retrieved_titles))
    total_gold_docs = len(gold_titles)
    recall_at_k = found_gold_docs / total_gold_docs if total_gold_docs > 0 else 0.0

    result_entry = {
        "question_index": index,
        "level": row["level"],
        "type": row["type"],
        "question": question,
        "ground_truth": ground_truth,
        "num_retrieved_docs": len(passages),
        "evidence": [{"title": p.title, "text": p.text} for p in passages],
        "supportingFactsTitles": row["supporting_facts"]["title"],
        "recall_at_k": recall_at_k,
        "duration_seconds": timeUsage.total_time,
        "duration_retrieval": timeUsage.retrieval_time,
        "duration_generator": timeUsage.generator_time,
    }

    if answer:
        em, f1, prec, rec = compute_scores(answer, ground_truth)
        judge_opinion = llm_as_judge(question, answer, ground_truth, model)
        semantic_similarity = semantic_answer_similarity(answer, ground_truth)

        if em == 1:
            label = "exact_match"
        elif f1 >= 0.5:
            label = "partial_lexical_match"
        elif semantic_similarity >= 0.85 and judge_opinion == "yes":
            label = "likely_equivalent_alias"
        elif semantic_similarity >= 0.60:
            label = "semantically_related_needs_review"
        else:
            label = "likely_incorrect"

        result_entry.update({
            "llm_answer": answer,
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
            "llm_judge_opinion": judge_opinion,
            "llm_judge_normalized": 1 if judge_opinion == "yes" else 0,
            "metrics": {"em": em, "f1": f1, "precision": prec, "recall": rec},
            "semantic_similarity": semantic_similarity,
            "label": label
        })

        print(f"Erwartete Antwort: {ground_truth}")
        print(f"LLM Antwort:       {answer}")
        print(f"EM: {em} | F1: {f1:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | Zeit: {timeUsage.total_time:.2f}s | supporting Facts: {recall_at_k:.4f}")
        print(f"LLM Judge: {judge_opinion}")
    else:
        print("Ergebnis:          ⚠️ FEHLER (Keine Antwort)")
        result_entry.update({
            "llm_answer": None,
            "metrics": None
        })

    return result_entry


def run_hotpotqa_evaluation(
        retriever,
        x,
        LLM_MODEL,
        k,
        dataset,
        irCot=False,
        onlyHardQuestions: bool = False,
        output_dir="results_hotpotqa",
        max_workers=MAX_WORKERS,
        checkpoint_interval=CHECKPOINT_INTERVAL,
):
    print(f"Lade HotpotQA Datensatz (erste {x} Fragen)...")

    os.makedirs(output_dir, exist_ok=True)
    sanitized_model_name = LLM_MODEL.replace("/", "_").replace(":", "_")
    prompting = "irCot" if irCot else "baseline"
    reranking = "reranked" if retriever.enable_reranker else "no_rerank"
    if x is not None:
        output_filename = f"results_vector_rag_{prompting}_{reranking}_QuestionNum{x}_EvidenceNum_{k}_model_{sanitized_model_name}.json"
    else:
        output_filename = f"results_vector_rag_{prompting}_{reranking}_AllQuestions_EvidenceNum_{k}_model_{sanitized_model_name}.json"
    output_filepath = os.path.join(output_dir, output_filename)

    detailed_results = []
    processed_indices = set()

    if os.path.exists(output_filepath):
        print(f"Fortsetzung von existierender Datei: {output_filepath}")
        try:
            existing_data = _load_json_with_retry(output_filepath)
            detailed_results = existing_data.get("detailed_results", [])
            for result in detailed_results:
                if "question_index" in result:
                    processed_indices.add(result["question_index"])
            print(f"{len(processed_indices)} Fragen bereits bearbeitet.")
        except json.JSONDecodeError:
            print("Warnung: Bestehende Ergebnisdatei ist beschädigt. Beginne von vorne.")
            detailed_results = []
            processed_indices = set()


    try:
        if onlyHardQuestions:
            hardQuestions = []
            for i in dataset:
                if i["level"] == "hard":
                    hardQuestions.append(i)
            print(len(hardQuestions))
            dataset = hardQuestions
        if x is not None:
            # Take a slice of the dataset based on x, but be careful if dataset is not a list
            if isinstance(dataset, list):
                 dataset = dataset[:x]
            else: # Assuming it's a datasets.Dataset object
                dataset = dataset.select(range(x))


    except Exception as e:
        print(f"Fehler beim Laden oder Verarbeiten des Datasets: {e}")
        return

    failed_requests = []

    print(f"Fragen zu bearbeiten: {len(dataset)}")
    print(
        f"Reranking: {retriever.enable_reranker} | "
        f"Kandidatenpool: {retriever.candidate_pool_size} | "
        f"finales k: {retriever.k}"
    )
    pending_questions = [
        (i, row)
        for i, row in enumerate(dataset)
        if i not in processed_indices
    ]
    total_count = len(detailed_results)
    num_valid_results = 0
    avg_em, avg_f1, avg_prec, avg_rec, avg_retrieval_recall_at_k, avg_duration, avg_retrieval_time, avg_generator_time, llm_judge_accuracy, llm_judge_correct, llm_judge_incorrect, avg_semantic_similarity = (0,) * 12

    with ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="vector-hotpotqa",
    ) as executor:
        future_to_index = {
            executor.submit(
                _run_question,
                i,
                row,
                retriever,
                LLM_MODEL,
                irCot,
                len(dataset),
            ): i
            for i, row in pending_questions
        }

        for completed_count, future in enumerate(as_completed(future_to_index), start=1):
            i = future_to_index[future]
            try:
                detailed_results.append(future.result())
                detailed_results.sort(key=lambda result: result.get("question_index", -1))
            except Exception as e:
                print(f"Fehler bei der Bearbeitung von Frage {i+1}: {e}")
                failed_requests.append(i)

            should_checkpoint = (
                completed_count % max(1, checkpoint_interval) == 0
                or completed_count == len(future_to_index)
            )
            if not should_checkpoint:
                continue

            # Recalculate summary and save at each checkpoint
            total_count = len(detailed_results)
            if total_count > 0:
                valid_results = [r for r in detailed_results if r.get('metrics')]
                num_valid_results = len(valid_results)

                if num_valid_results > 0:
                    total_em = sum(r['metrics']['em'] for r in valid_results)
                    total_f1 = sum(r['metrics']['f1'] for r in valid_results)
                    total_prec = sum(r['metrics']['precision'] for r in valid_results)
                    total_recall = sum(r['metrics']['recall'] for r in valid_results)
                    total_retrieval_recall_at_k = sum(r['recall_at_k'] for r in detailed_results if 'recall_at_k' in r)
                    total_duration = sum(r['duration_seconds'] for r in detailed_results if 'duration_seconds' in r)
                    total_retrieval_time = sum(r['duration_retrieval'] for r in detailed_results if 'duration_retrieval' in r)
                    total_generator_time = sum(r['duration_generator'] for r in detailed_results if 'duration_generator' in r)
                    llm_judge_correct = sum(1 for r in detailed_results if r.get("llm_judge_opinion") == "yes")
                    llm_judge_incorrect = sum(1 for r in detailed_results if r.get("llm_judge_opinion") == "no")

                    avg_em = total_em / num_valid_results
                    avg_f1 = total_f1 / num_valid_results
                    avg_prec = total_prec / num_valid_results
                    avg_rec = total_recall / num_valid_results
                    avg_retrieval_recall_at_k = total_retrieval_recall_at_k / total_count
                    avg_duration = total_duration / total_count
                    avg_retrieval_time = total_retrieval_time / total_count
                    avg_generator_time = total_generator_time / total_count
                    llm_judge_accuracy = (llm_judge_correct / (llm_judge_correct + llm_judge_incorrect)) if (llm_judge_correct + llm_judge_incorrect) > 0 else 0
                    avg_semantic_similarity = (
                            sum(r.get("semantic_similarity", 0.0) for r in valid_results)
                            / len(valid_results)
                    )
                else:
                    avg_em, avg_f1, avg_prec, avg_rec, avg_retrieval_recall_at_k, avg_duration, avg_retrieval_time, avg_generator_time, llm_judge_accuracy, llm_judge_correct, llm_judge_incorrect, avg_semantic_similarity = (0,)*12


                final_output = {
                    "model": LLM_MODEL,
                    "timestamp": datetime.now().isoformat(),
                    "total_tests": total_count,
                    "docs_per_question_config": retriever.k,
                    "reranker_enabled": retriever.enable_reranker,
                    "reranker_model": retriever.reranker_model,
                    "reranker_max_candidates": retriever.reranker_max_candidates,
                    "retrieval_candidate_pool_size": retriever.candidate_pool_size,
                    "overall_metrics": {
                        "avg_retrieval_recall_at_k": avg_retrieval_recall_at_k,
                        "avg_em": avg_em,
                        "avg_f1": avg_f1,
                        "avg_precision": avg_prec,
                        "avg_recall": avg_rec,
                        "avg_duration_seconds": avg_duration,
                        "avg_retrieval_time": avg_retrieval_time,
                        "avg_generator_time": avg_generator_time,
                        "llm_judge_accuracy": llm_judge_accuracy,
                        "llm_judge_correct": llm_judge_correct,
                        "llm_judge_incorrect": llm_judge_incorrect,
                        "avg_semantic_similarity": avg_semantic_similarity
                    },
                    "detailed_results": detailed_results
                }

                _write_json_atomic(output_filepath, final_output)

    # Final summary print at the end
    if total_count > 0:
        print(f"failed requests: {failed_requests}")
        print("\n" + "=" * 50)
        print("VECTOR RAG BENCHMARK ABGESCHLOSSEN")
        print(f"Gesamtanzahl:    {total_count}")
        if num_valid_results > 0:
            print(f"Average EM:      {avg_em*100:.2f}%")
            print(f"Average F1:      {avg_f1*100:.2f}%")
            print(f"Average Precision: {avg_prec*100:.2f}%")
            print(f"Average Recall:    {avg_rec*100:.2f}%")
            print(f"Average Duration:  {avg_duration:.2f}s")
            print(f"LLM Judge Accuracy: {llm_judge_accuracy*100:.2f}%")
        print("=" * 50)
        print(f"Ergebnisse gespeichert in: {output_filename}")

if __name__ == "__main__":
    try:# ,
        local_cache_folder = r"C:\Users\johan\.cache\hotpotqa"
        os.makedirs(local_cache_folder, exist_ok=True)

        dataset = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")

        for model in ["gemma4-31b"]:
            for rerankerEnabled in [True]:
                for q in [None]:#, None
                    for k in [2]:
                        retriever = VectorRetriever(
                            k=k,
                            enable_reranker=rerankerEnabled,
                        )
                        run_hotpotqa_evaluation(retriever, x=q, LLM_MODEL=model, irCot=False, k = k, dataset=dataset, output_dir="results_hotpotqa_reindexed")
    except Exception as e:
        print(f"Kritischer Fehler waehrend des Benchmarks: {e}")
        traceback.print_exc()
