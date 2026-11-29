import json
from typing import Any

from BaseLlmAdapter import BaseLlmAdapter


LLM_JUDGE_PROMPT = """Du bewertest eine RAG-Antwort anhand der Frage und der Gold-Dokumente;
die Referenzantwort dient nur als Orientierung. Bewerte den Inhalt, nicht den Wortlaut.
Antworte ausschließlich mit einem Wort: yes, partial oder no.

yes: Alle wesentlichen Teile der Frage sind korrekt beantwortet und die Kernaussagen durch die Gold-Dokumente gedeckt.
partial: Mindestens ein wesentlicher Teil ist korrekt beantwortet, aber andere Teile fehlen, werden als unsicher bezeichnet oder zusätzliche Aussagen sind nicht durch die Gold-Dokumente belegbar.
no: Kein wesentlicher Teil ist korrekt beantwortet oder eine zentrale Aussage widerspricht den Gold-Dokumenten.
Bloße Unsicherheit ohne beantworteten Teil ist no. Unwesentliche Auslassungen zählen nicht als partial."""


def judge_answer(*, adapter: BaseLlmAdapter, question: str, generated_answer: str,
                 reference_answer: str, gold_passages: list[dict[str, Any]]) -> tuple[str, str]:
    messages = [
        {"role": "system", "content": LLM_JUDGE_PROMPT},
        {"role": "user", "content": json.dumps({
            "question": question,
            "generated_answer": generated_answer,
            "reference_answer": reference_answer,
            "gold_documents": gold_passages,
        }, ensure_ascii=False)},
    ]
    response = adapter.complete(messages)
    verdict = response.strip().casefold().split(maxsplit=1)[0].strip(".,:;!\"'`*")
    if verdict not in {"yes", "partial", "no"}:
        raise ValueError(f"Ungültiges Judge-Urteil: {response!r}")
    return verdict, response
