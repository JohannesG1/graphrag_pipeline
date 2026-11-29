from evaluator import compute_scores, llm_as_judge
from graphRagObjects import EvaluationResult, Retriever
from answer_generator import generate_answer, generateAnswerHybrid, HybridRagResult


def compute_retrieval_recall(gold_titles, fetched_titles):
    unique_gold_titles = list(dict.fromkeys(gold_titles))
    unique_retrieved_titles = list(dict.fromkeys(fetched_titles))
    if not unique_gold_titles:
        return 0.0, unique_gold_titles, unique_retrieved_titles
    found_titles = set(unique_gold_titles).intersection(unique_retrieved_titles)
    return (
        len(found_titles) / len(unique_gold_titles),
        unique_gold_titles,
        unique_retrieved_titles,
    )


def config_with_prompt_mode(config: str, use_vector_prompt: bool) -> str:
    return f"{config}_vectorprompt" if use_vector_prompt else config


class HybridRunner:


    def __init__(self, retriever, use_vector_prompt: bool = False):
        self.retriever = retriever
        self.use_vector_prompt = use_vector_prompt


    def run (self, row, model, index, k):
        question = row['question']
        ground_truth = row['answer']
        print(f"question: {question}")
        result: HybridRagResult = generateAnswerHybrid(
            question=question,
            retriever=self.retriever,
            model=model,
            k=k,
            use_vector_prompt=self.use_vector_prompt,
        )
        em, f1, prec, rec = compute_scores(result.answer, ground_truth)
        judge_opinion = llm_as_judge(question, result.answer, ground_truth, model)
        retrieval_recall, gold_titles, retrieved_titles = compute_retrieval_recall(
            row["supporting_facts"]["title"], result.fetchedTitles
        )

        print(f"gold answer: {ground_truth}")
        print(f"answer: {result.answer}")
        print(f"em: {em}, f1: {f1}, prec: {prec}, rec: {rec}")
        print(f"llm judge: {judge_opinion}")
        print(f"token usage {result.tokenUsage}", f"time usage {result.timeUsage}")
        print(f"retrieval recall: {retrieval_recall}")
        print(("*" * 10) + f"{index}" + "*" * 10)

        return EvaluationResult(
            retrievalRecall=retrieval_recall,
            question_index=index,
            type=row["type"],
            question=question,
            ground_truth=ground_truth,
            gold_titles=gold_titles,
            retrieved_titles=retrieved_titles,
            duration=result.timeUsage.total_time,
            duration_retrieval=result.timeUsage.retrieval_time,
            duration_generator=result.timeUsage.generator_time,
            em=em,
            f1=f1,
            recall=rec,
            precision=prec,
            prompt_tokens=result.tokenUsage.prompt_tokens,
            completion_tokens=result.tokenUsage.completion_tokens,
            total_tokens=result.tokenUsage.total_tokens,
            answer=result.answer,
            llm_judge_opinion=judge_opinion,
            llm_judge_normalized=1 if judge_opinion == "yes" else 0,
            ontology=result.ontology,
            retrieval_diagnostics=result.retrieval_diagnostics,
            prior=result.prior,
            answer_type=result.answer_type,
            signature_weights=result.signature_weights,
        )


class KgEvalRunner():

    def __init__(self, retriever):
        super().__init__(retriever)

    def run (self, row, model, index):
        question = row['question']
        ground_truth = row['answer']

        answer, usage, timeUsage = generate_answer(question=question, retriever=self.retriever, model=model)
        em, f1, prec, rec = compute_scores(answer, ground_truth)
        judge_opinion = llm_as_judge(question, answer, ground_truth, model)
        print(f"question: {question}")
        print(f"gold answer: {ground_truth}")
        print(f"answer: {answer}")
        print(f"llm judge: {judge_opinion}")
        print(em, f1, prec, rec)
        print(usage)
        print(timeUsage)
        print("*" * 10)
        return EvaluationResult(
            question_index=index,
            type=row["type"],
            question=question,
            ground_truth=ground_truth,
            duration=timeUsage.total_time,
            duration_retrieval=timeUsage.retrieval_time,
            duration_generator=timeUsage.generator_time,
            em=em,
            f1=f1,
            recall=rec,
            precision=prec,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
            answer=answer,
            llm_judge_opinion=judge_opinion,
            llm_judge_normalized=1 if judge_opinion == "yes" else 0,
        )
