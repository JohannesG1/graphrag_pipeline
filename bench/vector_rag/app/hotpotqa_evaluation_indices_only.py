import time
import requests
import json
import os
from datetime import datetime
from datasets import load_dataset
from pydantic import BaseModel
from typing import Tuple
from config import  LLM_API_BASE
from retriever import VectorRetriever
from evaluator import compute_scores


class Usage (BaseModel):
    completion_tokens: int
    prompt_tokens: int
    total_tokens: int

class TimeUsage (BaseModel):
    retrieval_time: float
    generator_time: float
    total_time: float

def call_llm(prompt, model, temperature=0.7) -> Tuple[str, Usage] | None:
    """Ruft das LLM über eine OpenAI-kompatible API auf."""
    url = f"{LLM_API_BASE}/chat/completions"
    headers = {
        "Content-Type": "application/json"
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant that provides concise factual answers."},
            {"role": "user", "content": prompt}
        ],
        "temperature": temperature
    }
    while True:
        try:
            response = requests.post(url, headers=headers, json=payload)
            if response.status_code == 429:
                print("⚠️ 429 Too Many Requests: Warte 1 Minute und versuche es erneut...")
                time.sleep(60)
                continue  # Jumps back to the start of the while loop to retry
            response.raise_for_status()
            data = response.json()
            answer = data["choices"][0]["message"]["content"].strip()
            usage = data.get("usage", {})
            usage = Usage(
                completion_tokens=usage.get("completion_tokens"),
                prompt_tokens = usage.get("prompt_tokens"),
                total_tokens = usage.get("total_tokens")
            )
            return answer, usage

        except Exception as e:
            print(f"LLM API Fehler: {e}")
            return None

def generate_answer(question, retriever, model):
    """Führt RAG aus: Retrieval von k Dokumenten -> Enhanced Prompt -> LLM."""
    start_time = time.time()
    passages = retriever.retrieve(question)
    retrieval_time = time.time() - start_time
    context_str = ""
    for idx, passage in enumerate(passages):
        text = passage.text
        context_str += f"Document [{idx+1}]: {text}\n"

    prompt = f"""You are an expert assistant. Answer the question below using only the provided documents as context.
        Your answer must be extremely concise: 1-5 words, usually just the entity name or a 'yes'/'no'.
        Do not use full sentences.
        
        Context Documents:
        {context_str}
        
        Question: {question}

        Answer (1-5 words):
    """
    answer, usage = call_llm(prompt, model=model)
    duration = time.time() - start_time

    timeUsage = TimeUsage(total_time=duration, retrieval_time=retrieval_time, generator_time=duration-retrieval_time)
    return answer, passages, usage, timeUsage

def run_hotpotqa_evaluation(
    retriever,
    LLM_MODEL,
    k,
    dataset,
    question_indices: list[int],
    onlyHardQuestions: bool = False,
):
    """
    Evaluate only dataset rows at the supplied zero-based enumeration indices.

    Example: question_indices=[3401] evaluates the same row that would be
    encountered as ``i == 3401`` in ``for i, row in enumerate(dataset)``.
    There is deliberately no range/x parameter: every row not in this list is
    ignored.
    """
    print(
        "Selecting HotpotQA questions from "
        f"{len(question_indices)} hard-coded row indices..."
    )

    try:
        if not question_indices:
            raise ValueError("question_indices must contain at least one row index.")

        # De-duplicate while retaining the exact order supplied in the hard-coded list.
        requested_indices = list(dict.fromkeys(question_indices))

        invalid_indices = [
            index
            for index in requested_indices
            if not isinstance(index, int) or isinstance(index, bool)
            or index < 0 or index >= len(dataset)
        ]
        valid_indices = [
            index for index in requested_indices if index not in invalid_indices
        ]

        if invalid_indices:
            print(
                "Warning: the following row indices are outside this dataset split "
                f"(valid range: 0 to {len(dataset) - 1}): {invalid_indices}"
            )

        if not valid_indices:
            print("No valid row indices selected. Nothing to evaluate.")
            return

        # `dataset.select(...)` selects by positional row index, exactly matching
        # `i` in `for i, row in enumerate(dataset)`.
        selected_dataset = dataset.select(valid_indices)
        selected_rows = list(zip(valid_indices, selected_dataset))

        excluded_non_hard_indices = []
        if onlyHardQuestions:
            filtered_rows = []
            for source_index, row in selected_rows:
                if row["level"] == "hard":
                    filtered_rows.append((source_index, row))
                else:
                    excluded_non_hard_indices.append(source_index)
            selected_rows = filtered_rows

        print(f"Requested row indices: {len(requested_indices)}")
        print(f"Selected questions: {len(selected_rows)}")

        if excluded_non_hard_indices:
            print(
                "Excluded because onlyHardQuestions=True: "
                f"{excluded_non_hard_indices}"
            )

        if not selected_rows:
            print("No questions selected. Nothing to evaluate.")
            return

    except Exception as e:
        print(f"Fehler beim Auswählen der Fragen: {e}")
        return

    total_retrieval_recall_at_k = 0
    total_em = 0
    total_f1 = 0
    total_prec = 0
    total_recall = 0
    total_count = 0
    total_duration = 0
    total_retrieval_time = 0
    total_generator_time = 0
    failed_requests = []
    detailed_results = []
    print(f"fragen: {len(selected_rows)}")
    for evaluation_index, (source_index, row) in enumerate(selected_rows):
        question = row['question']
        ground_truth = row['answer']
        total_count += 1
        time.sleep(1)
        print("-" * 50)
        print(
            f"Frage {evaluation_index + 1} (dataset index {source_index}): "
            f"{question} aus : {len(selected_rows)}"
        )
        try:
            answer, passages, usage, timeUsage = generate_answer(question, retriever, model=LLM_MODEL)
            gold_titles = set(row["supporting_facts"]["title"])
            retrieved_titles = set(passage.title for passage in passages)
            found_gold_docs = len(gold_titles.intersection(retrieved_titles))
            total_gold_docs = len(gold_titles)
            recall_at_k = found_gold_docs / total_gold_docs if total_gold_docs > 0 else 0.0
            if answer:
                em, f1, prec, rec = compute_scores(answer, ground_truth)

                total_em += em
                total_f1 += f1
                total_prec += prec
                total_recall += rec
                total_retrieval_recall_at_k += recall_at_k
                total_duration += timeUsage.total_time
                total_retrieval_time += timeUsage.retrieval_time
                total_generator_time += timeUsage.generator_time
                print(f"Erwartete Antwort: {ground_truth}")
                print(f"LLM Antwort:       {answer}")
                print(f"EM: {em} | F1: {f1:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | Zeit: {timeUsage.total_time:.2f}s | supporting Facts: {recall_at_k:.4f}")

                detailed_results.append({
                    "question_index": source_index,
                    "level": row["level"],
                    "type": row["type"],
                    "question": question,
                    "llm_answer": answer,
                    "ground_truth": ground_truth,
                    "recall_at_k": recall_at_k,
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "total_tokens": usage.total_tokens,
                    "supportingFactsTitles": row["supporting_facts"]["title"],
                    "num_retrieved_docs": len(passages),
                    "evidence": [{"title": p.title, "text": p.text} for p in passages],
                    "duration_seconds": timeUsage.total_time,
                    "duration_retrieval": timeUsage.retrieval_time,
                    "duration_generator": timeUsage.generator_time,
                    "metrics": {
                        "em": em,
                        "f1": f1,
                        "precision": prec,
                        "recall": rec
                    }
                })
            else:
                print("Ergebnis:          ⚠️ FEHLER (Keine Antwort)")
                detailed_results.append({
                    "question_index": source_index,
                    "question": question,
                    "llm_answer": None,
                    "ground_truth": ground_truth,
                    "num_retrieved_docs": len(passages),
                    "evidence": passages,
                    "duration_seconds": timeUsage.total_time,
                    "metrics": None
                })
        except Exception as e:
            print(e)
            failed_requests.append(source_index)

    # Gesamtergebnisse
    avg_em = (total_em / total_count) if total_count > 0 else 0
    avg_f1 = (total_f1 / total_count) if total_count > 0 else 0
    avg_prec = (total_prec / total_count) if total_count > 0 else 0
    avg_rec = (total_recall / total_count) if total_count > 0 else 0
    avg_duration = (total_duration / total_count) if total_count > 0 else 0
    avg_retrieval_recall_at_k = (
            total_retrieval_recall_at_k / total_count
    ) if total_count > 0 else 0
    avg_retrieval_time = (total_retrieval_time / total_count) if total_count > 0 else 0
    avg_generator_time = (total_generator_time / total_count) if total_count > 0 else 0
    print(f"failed: {failed_requests}")
    print("\n" + "=" * 50)
    print("VECTOR RAG BENCHMARK ABGESCHLOSSEN")
    print(f"Gesamtanzahl:    {total_count}")
    print(f"Average EM:      {avg_em*100:.2f}%")
    print(f"Average F1:      {avg_f1*100:.2f}%")
    print(f"Average Precision: {avg_prec*100:.2f}%")
    print(f"Average Recall:    {avg_rec*100:.2f}%")
    print(f"Average Duration:  {avg_duration:.2f}s")
    print("=" * 50)
    output_dir = "baseline"#"data_kompleterArtikel" # data_kompleterArtikel, hard_data
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sanitized_model_name = LLM_MODEL.replace("/", "_").replace(":", "_")

    output_filename = (
        f"results_vector_rag_SelectedIndices{total_count}_EvidenceNum_{k}_"
        f"model_{sanitized_model_name}_time_{timestamp}.json"
    )
    output_filepath = os.path.join(output_dir, output_filename)
    final_output = {
        "model": LLM_MODEL,
        "timestamp": datetime.now().isoformat(),
        "total_tests": total_count,
        "docs_per_question_config": retriever.k,
        "requested_question_indices": requested_indices,
        "invalid_question_indices": invalid_indices,
        "evaluated_question_indices": [source_index for source_index, _ in selected_rows],
        "evaluated_hotpotqa_ids": [row["id"] for _, row in selected_rows],
        "overall_metrics": {
            "avg_retrieval_recall_at_k": avg_retrieval_recall_at_k,
            "avg_em": avg_em,
            "avg_f1": avg_f1,
            "avg_precision": avg_prec,
            "avg_recall": avg_rec,
            "avg_duration_seconds": avg_duration,
            "avg_retrieval_time": avg_retrieval_time,
            "avg_generator_time": avg_generator_time
        },
        "detailed_results": detailed_results
    }
    
    with open(output_filepath, "w", encoding="utf-8") as f:
        json.dump(final_output, f, ensure_ascii=False, indent=4)
    
    print(f"Ergebnisse gespeichert in: {output_filename}")

if __name__ == "__main__":
    try:
        local_cache_folder = r"C:\Users\johan\.cache\hotpotqa"
        os.makedirs(local_cache_folder, exist_ok=True)

        dataset = load_dataset(
            "hotpotqa/hotpot_qa",
            "fullwiki",
            split="validation",
            cache_dir=local_cache_folder,
        )

        # These are zero-based row indices from enumerate(dataset), not values
        # from row["id"]. Example: [3401] evaluates the row where i == 3401.
        # Every dataset row not listed here is ignored.
        QUESTION_INDICES = [
            3401,
            # 15,
            # 987,
        ]

        for model in ["gemma4-31b"]:
            for k in [10]:
                retriever = VectorRetriever(k=k)
                run_hotpotqa_evaluation(
                    retriever=retriever,
                    LLM_MODEL=model,
                    k=k,
                    dataset=dataset,
                    question_indices=QUESTION_INDICES,
                    onlyHardQuestions=False,
                )
    except Exception as e:
        print(f"Kritischer Fehler beim Setup: {e}")
