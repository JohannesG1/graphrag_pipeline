"""Benchmark a MACH Chroma retriever against validated synthetic QA records."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import requests

from BaseAnswerGenerator import BasicAnswerGenerator
from BaseLlmAdapter import BaseLlmAdapter
from OntologyIrCotAnswerGenerator import OntologyIrCotAnswerGenerator
from HippoRag2Retriever import MachContextHippoRag2Retriever
from FastQasaRetriever import MachContextFastQasaRetriever
from LightRagRetriever import MachContextLightRagRetriever
from MachReranker import PromptMachReranker
from PureNativeRetriever import MachContextPureHippoRag2Retriever, MachContextPureLightRagRetriever
from OntologyHippoRag2Retriever import (
    MachContextPriorHippoRag2Retriever,
    MachContextSignatureWeightHippoRag2Retriever,
    MachContextTypedHippoRag2Retriever,
    MachContextTypedAnswerTypeHippoRag2Retriever,
)
from LlmJudge import judge_answer
from OntologyLightRagRetriever import (
    MachContextTypedLightRagRetriever,
    MachContextAnswerTypeLightRagRetriever,
    MachContextPriorLightRagRetriever,
    MachContextEvidenceFusionLightRagRetriever,
)
from UnifiedHippoRag2Retriever import MachContextUnifiedHippoRag2Retriever
from UnifiedLightRagRetriever import (
    MachContextParallelUnifiedLightRagRetriever,
    MachContextUnifiedLightRagRetriever,
)
from VectorRetriever import MachContextVectorRetriever

PROGRAM_DIR = Path(__file__).resolve().parent
CHROMA_HOST = "localhost"
CHROMA_PORT = 7000
COLLECTION_NAME = "mach_bhb_reference"
EMBEDDING_URL = "https://your-llm-server.example/v1/embeddings"
EMBEDDING_MODEL = "qwen3-embedding-4b"
EMBEDDING_DIMENSIONS = 2560
LLM_API_BASE = "https://your-llm-server.example/v1"
LLM_MODEL = "gemma4-31b"
LLM_MAX_RETRIES = 3
MAX_WORKERS = 5


@dataclass(frozen=True)
class GoldPassage:
    passage_id: str
    text: str
    source: str
    provenance: dict[str, Any]


def load_questions(path: Path, limit: int = 0) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Fragen fehlen: {path}")
    questions: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not row.get("id") or not row.get("question") or not row.get("answer"):
                raise ValueError(f"Ungültige Frage in Zeile {line_number}")
            gold_ids = row.get("gold_passage_ids")
            if not isinstance(gold_ids, list) or not gold_ids:
                raise ValueError(f"Frage in Zeile {line_number} benötigt mindestens eine Gold-Passage")
            questions.append(row)
            if limit and len(questions) >= limit:
                break
    return questions


def load_gold_passages(path: Path) -> dict[str, GoldPassage]:
    if not path.is_file():
        raise FileNotFoundError(f"Korpus fehlt: {path}")
    passages: dict[str, GoldPassage] = {}
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            passage_id, text = str(row.get("passage_id") or ""), str(row.get("text") or "").strip()
            if not passage_id or not text:
                raise ValueError(f"Ungültige Passage in Zeile {line_number}")
            if passage_id in passages:
                raise ValueError(f"Doppelte Passage-ID im Korpus: {passage_id}")
            passages[passage_id] = GoldPassage(passage_id, text,
                                               str(row.get("relative_source") or row.get("source") or ""),
                                               dict(row.get("provenance") or {}))
    return passages


def gold_passages_for_question(question: dict[str, Any], passages: dict[str, GoldPassage]) -> list[GoldPassage]:
    missing = [passage_id for passage_id in question["gold_passage_ids"] if passage_id not in passages]
    if missing:
        raise ValueError(f"Gold-Passagen für Frage {question['id']} fehlen im Korpus: {', '.join(missing)}")
    return [passages[passage_id] for passage_id in question["gold_passage_ids"]]


def validate_gold_coverage(questions: Iterable[dict[str, Any]], passages: dict[str, GoldPassage]) -> None:
    """Reject mismatched QA and corpus exports before any retrieval or LLM call."""
    missing_by_question = {
        str(question["id"]): [passage_id for passage_id in question["gold_passage_ids"] if passage_id not in passages]
        for question in questions
    }
    missing_by_question = {question_id: missing for question_id, missing in missing_by_question.items() if missing}
    if missing_by_question:
        examples = "; ".join(
            f"{question_id}: {', '.join(missing)}"
            for question_id, missing in list(missing_by_question.items())[:3]
        )
        raise ValueError(
            f"{len(missing_by_question)} Fragen referenzieren Gold-Passagen, die nicht im Korpus liegen. "
            f"Fragen und Korpus müssen aus demselben Generatorlauf stammen. Beispiele: {examples}"
        )


def evaluate_question(question: dict[str, Any], *, gold_corpus: dict[str, GoldPassage], retriever, adapter,
                      top_k: int) -> dict[str, Any]:
    started = time.perf_counter()
    question_text = str(question["question"])
    gold_passages = gold_passages_for_question(question, gold_corpus)
    context = retriever.retrieve(question_text, top_k)
    answer = adapter.get_Answer(question_text, context=context)
    gold_evidence = [asdict(passage) for passage in gold_passages]

    verdict, judge_response = judge_answer(adapter=adapter.client, question=question_text, generated_answer=answer,
                                           reference_answer=str(question["answer"]), gold_passages=gold_evidence)
    return {
        "id": question["id"], "question": question["question"], "reference_answer": question["answer"],
        "generated_answer": answer,
        "llm_judge": verdict, "judge_response": judge_response, "type": question.get("type"),
        "scope": question.get("scope"), "gold_passage_ids": question["gold_passage_ids"],
        "gold_passages": gold_evidence,
        "retrieved_context": context,
        "correct": verdict == "yes", "duration_seconds": time.perf_counter() - started, "error": None,
    }


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [result for result in results if result["error"] is None]
    judged = [result for result in successful if result["llm_judge"] in {"yes", "partial", "no"}]
    correct_answers = sum(result["llm_judge"] == "yes" for result in judged)
    partial_answers = sum(result["llm_judge"] == "partial" for result in judged)
    return {
        "question_count": len(results), "successful_questions": len(successful),
        "failed_questions": len(results) - len(successful),
        "correct_answers": correct_answers,
        "partial_answers": partial_answers,
        "incorrect_answers": sum(result["llm_judge"] == "no" for result in judged),
        "llm_judge_accuracy": correct_answers / len(judged) if judged else 0.0,
        "llm_judge_partial_rate": partial_answers / len(judged) if judged else 0.0,
        "avg_duration_seconds": sum(result["duration_seconds"] for result in successful) / len(
            successful) if successful else 0.0,
    }


def evaluate_question_safely(question: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    try:
        return evaluate_question(question, **kwargs)
    except (RuntimeError, ValueError, requests.RequestException) as error:
        return {"id": question.get("id"), "question": question.get("question"), "llm_judge": None,
                "correct": None, "duration_seconds": 0.0, "error": str(error)}


def print_result(done: int, total: int, question: dict[str, Any], result: dict[str, Any]) -> None:
    print(f"\n{done}/{total}: {question['id']}")
    print(f"Frage: {question['question']}")
    if result["error"]:
        print(f"Fehler: {result['error']}")
    else:
        print(f"Antwort: {result['generated_answer']}")
        verdict_label = {"yes": "korrekt", "partial": "teilweise korrekt", "no": "nicht korrekt"}[
            result["llm_judge"]]
        print(f"LLM-Judge: {verdict_label}")


def run_benchmark(*, questions_path: Path, corpus_path: Path, output_dir: Path, top_k: int, question_limit: int,
                  retriever, adapter, max_workers: int = MAX_WORKERS) -> dict[str, Any]:
    validate_retriever_endpoints([retriever])
    questions = load_questions(questions_path, question_limit)
    gold_corpus = load_gold_passages(corpus_path)
    validate_gold_coverage(questions, gold_corpus)
    results: list[dict[str, Any] | None] = [None] * len(questions)
    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="mach_context") as executor:
        futures = {
            executor.submit(evaluate_question_safely, question, gold_corpus=gold_corpus, retriever=retriever,
                            adapter=adapter, top_k=top_k): index
            for index, question in enumerate(questions)
        }
        for done, future in enumerate(as_completed(futures), start=1):
            index = futures[future]
            results[index] = future.result()
            print_result(done, len(questions), questions[index], results[index])
    output = {
        "timestamp": datetime.now(timezone.utc).isoformat(), "questions_path": str(questions_path.resolve()),
        "corpus_path": str(corpus_path.resolve()),
        "retriever": type(retriever).__name__,
        "enable_rerank": retriever.enable_rerank,
        "reranker_model": getattr(retriever, "reranker_model", None),
        "reranker_max_candidates": getattr(retriever, "reranker_max_candidates", None),
        "rerank_candidate_multiplier": getattr(retriever, "candidate_multiplier", None),
        "top_k_table_chunks": getattr(retriever, "top_k_table_chunks", None),
        "max_frontier_nodes": getattr(retriever, "max_frontier_nodes", None),
        "retriever_config": getattr(retriever, "retriever_config", None),
        "collection_name": COLLECTION_NAME if isinstance(retriever, MachContextVectorRetriever) else None,
        "top_k": top_k, "max_workers": max_workers, "summary": summarize(results), "results": results,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_path = output_dir / (
        f"results_mach_context_k_{top_k}_{type(retriever).__name__}_{type(adapter).__name__}_"
        f"{'reranked' if retriever.enable_rerank else 'no_rerank'}_{timestamp}.json"
    )
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Ergebnis gespeichert: {output_path.resolve()}")
    return output


def validate_retriever_endpoints(retrievers: Iterable[Any]) -> None:
    """Check declared endpoint requirements before starting any benchmark cell."""
    for retriever in retrievers:
        validate = getattr(retriever, "validate_endpoint", None)
        if validate is not None:
            validate()


def main() -> int:
    questions_path = PROGRAM_DIR / "src" / "questions.jsonl"
    corpus_path = PROGRAM_DIR / "src" / "corpus.jsonl"
    output_dir = PROGRAM_DIR / "results_1200_updated_questions_graphrag_ontology_not_mach_specific_indexing"
    top_k = [10] #2,3,5,
    question_limit = 1200
    retriever = [
        # MachContextSignatureWeightHippoRag2Retriever(enable_rerank=False),
        # MachContextTypedHippoRag2Retriever(enable_rerank=False),
        # MachContextTypedAnswerTypeHippoRag2Retriever(enable_rerank=False),
        # MachContextPriorHippoRag2Retriever(enable_rerank=False),
        # MachContextTypedLightRagRetriever(enable_rerank=False),
        # MachContextAnswerTypeLightRagRetriever(enable_rerank=False),
        MachContextPriorLightRagRetriever(enable_rerank=False),
        # MachContextEvidenceFusionLightRagRetriever(enable_rerank=False),

        # MachContextFastQasaRetriever(enable_rerank=True),
        # MachContextFastQasaRetriever(enable_rerank=False),
        # MachContextUnifiedHippoRag2Retriever(enable_rerank=True),
        # MachContextParallelUnifiedLightRagRetriever(enable_rerank=False),
        # MachContextPureHippoRag2Retriever(enable_rerank=True),
        # MachContextPureLightRagRetriever(enable_rerank=False),
        # MachContextVectorRetriever(
        #     chromahost=CHROMA_HOST,
        #     chroma_port=CHROMA_PORT,
        #     collection=COLLECTION_NAME,
        #     enable_rerank=True,
        #     candidate_multiplier=4,
        #     reranker=PromptMachReranker(
        #         client=BaseLlmAdapter(model="chat-fast"),
        #         max_candidates=20,
        #         max_characters_per_chunk=1600,
        #         max_output_tokens=1024,
        #     ),
        # ),
    ]
    try:
        validate_retriever_endpoints(retriever)
        adapter = BasicAnswerGenerator(model=LLM_MODEL)
        ircotAdapter = OntologyIrCotAnswerGenerator(model=LLM_MODEL)
        for retr in retriever:
            for k in top_k:
                output = run_benchmark(questions_path=questions_path, corpus_path=corpus_path, output_dir=output_dir,
                                       top_k=k, question_limit=question_limit, retriever=retr, adapter=adapter)
                print(output["summary"])
    except (FileNotFoundError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        print(f"Fehler: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
