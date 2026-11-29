import time

from pydantic import BaseModel

from utils import call_llm, Usage


class TimeUsage(BaseModel):
    retrieval_time: float
    generator_time: float
    total_time: float


def generate_answer(question, retriever, model):
    """Führt RAG aus: Retrieval von k Dokumenten -> Enhanced Prompt -> LLM."""
    start_time = time.time()
    passages = retriever.retrieve(question)
    retrieval_time = time.time() - start_time
    context_str = ""
    for idx, passage in enumerate(passages):
        text = passage.text
        context_str += f"Document [{idx + 1}]: {text}\n"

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

    timeUsage = TimeUsage(total_time=duration, retrieval_time=retrieval_time, generator_time=duration - retrieval_time)
    return answer, passages, usage, timeUsage


def generateAnswerIrCOT(question, retriever, model, max_iterations=3):
    """
    Führt RAG mit Interleaving Retrieval und Chain-of-Thought aus.
    """
    start_time = time.time()
    total_retrieval_time = 0
    total_generator_time = 0
    total_usage = Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)

    all_passages = []
    current_query = question
    answer = ""

    for i in range(max_iterations):
        # 1. Retrieve
        retrieval_start = time.time()
        passages = retriever.retrieve(current_query)
        total_retrieval_time += time.time() - retrieval_start

        all_passages.extend(passages)

        context_str = ""
        for idx, passage in enumerate(all_passages):
            context_str += f"Document [{idx + 1}]: {passage.text}\n"

        generator_start = time.time()

        if i == max_iterations - 1:
            prompt = f"""You are an expert assistant. Answer the question below using only the provided documents as context.
            Your answer must be extremely concise: 1-5 words, usually just the entity name or a 'yes'/'no'.
            Do not use full sentences.
            
            Context Documents:
            {context_str}
            
            Question: {question}
            
            Answer (1-5 words):
            """
            answer, usage = call_llm(prompt, model=model)
        else:
            prompt_for_next_query = f"""You are a helpful assistant. Your task is to help answer a question by breaking it down into smaller, searchable parts.
            Based on the original question and the retrieved context, what is the best next search query to find the final answer?
            The new search query should be a question.
            
            Original Question: {question}
            
            Retrieved Context:
            {context_str}
            
            New Search Query:
            """
            next_query, usage = call_llm(prompt_for_next_query, model=model)
            current_query = next_query.strip()

        total_generator_time += time.time() - generator_start
        total_usage.prompt_tokens += usage.prompt_tokens
        total_usage.completion_tokens += usage.completion_tokens
        total_usage.total_tokens += usage.total_tokens

    duration = time.time() - start_time
    timeUsage = TimeUsage(total_time=duration, retrieval_time=total_retrieval_time, generator_time=total_generator_time)

    return answer, all_passages, total_usage, timeUsage
