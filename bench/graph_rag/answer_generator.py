import time


from graphRagObjects import Retrieval, HybridKgRetrieval, HybridRagResult, TimeUsage
from utils import call_llm


VECTOR_PROMPT_TEMPERATURE = 0.7


def _chunk_document_context(chunks) -> str:
    return "".join(
        f"Document [{index}]: {chunk.text}\n"
        for index, chunk in enumerate(chunks, start=1)
    )


def _vector_benchmark_prompt(question: str, context: str) -> str:
    """Build the same user prompt as vector_rag/app/answer_generator.py."""
    return f"""You are an expert assistant. Answer the question below using only the provided documents as context.
        Your answer must be extremely concise: 1-5 words, usually just the entity name or a 'yes'/'no'.
        Do not use full sentences.

        Context Documents:
        {context}

        Question: {question}

        Answer (1-5 words):
    """


def _graph_benchmark_prompt(question: str, context: str) -> str:
    return f"""You are an expert assistant. Answer the question below using only the provided context.
           Your answer must be extremely concise: 1-5 words, usually just the entity name or a 'yes'/'no'.
           Do not use full sentences.

           Context Information:
           {context}

           Question: {question}

           Answer (1-5 words):
       """




def generateAnswerHybrid(
        question,
        retriever,
        model,
        k,
        use_vector_prompt: bool = False,
) -> HybridRagResult:
    start_time = time.time()
    result: HybridKgRetrieval = retriever.retrieve(question, topKDocuments=k)
    retrieval_finished = time.time()
    if result.message is not None:
        print(result.message)
    fetchedTitles = [result.document for result in result.textchunks]
    seedEntities, entities, relations = result.getSomeStats()
    print(f"seedEntities: {seedEntities}, entities: {entities}, relations: {relations}")

    if use_vector_prompt:
        context_str = _chunk_document_context(result.textchunks)
        prompt = _vector_benchmark_prompt(question, context_str)
        retrieval_time = retrieval_finished - start_time
        answer, usage = call_llm(
            prompt, model=model, temperature=VECTOR_PROMPT_TEMPERATURE
        )
    else:
        context_str = result.toLlmContext()
        prompt = _graph_benchmark_prompt(question, context_str)
        retrieval_time = time.time() - start_time
        answer, usage = call_llm(prompt, model=model)
    duration = time.time() - start_time

    timeUsage = TimeUsage(total_time=duration, retrieval_time=retrieval_time, generator_time=duration - retrieval_time)
    return HybridRagResult(timeUsage=timeUsage, fetchedTitles=fetchedTitles, answer=answer, tokenUsage=usage,
                           ontology=getattr(result, "ontology", None),
                           retrieval_diagnostics=getattr(result, "retrieval_diagnostics", None),
                           prior=getattr(result, "prior", None),
                           answer_type=getattr(result, "answer_type", None),
                           signature_weights=getattr(
                               result, "signature_weights", None))




def generate_answer(question, retriever, model):
    """Führt RAG aus: Retrieval von k Dokumenten -> Enhanced Prompt -> LLM."""
    start_time = time.time()
    result: Retrieval = retriever.retrieve(question)
    seedEntities, entities, relations = result.getSomeStats()
    print(f"seedEntities: {seedEntities}, entities: {entities}, relations: {relations}")
    context_str = result.toLlmContext()
    retrieval_time = time.time() - start_time

    prompt = f"""You are an expert assistant. Answer the question below using only the provided documents as context.
        Your answer must be extremely concise: 1-5 words, usually just the entity name or a 'yes'/'no'.
        Do not use full sentences.

        Context Information:
        {context_str}

        Question: {question}

        Answer (1-5 words):
    """
    answer, usage = call_llm(prompt, model=model)
    duration = time.time() - start_time

    timeUsage = TimeUsage(total_time=duration, retrieval_time=retrieval_time, generator_time=duration - retrieval_time)
    return answer, usage, timeUsage,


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
