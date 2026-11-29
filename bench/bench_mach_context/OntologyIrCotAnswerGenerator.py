"""Ontologiegeleitete Teilfragen mit schrittweiser Evidenzsuche."""

from __future__ import annotations

import json
import re
from typing import Any

import requests

from BaseAnswerGenerator import BaseAnswerGenerator
from BaseLlmAdapter import BaseLlmAdapter


SCHEMA_URL = "http://127.0.0.1:8001/meinERP/schema"
MAX_STEPS = 2
MAX_CONTEXT_CHARACTERS = 24000
NO_EVIDENCE_ANSWER = "Ich bin mir mangels ausreichender Informationen nicht sicher."


class OntologyIrCotAnswerGenerator(BaseAnswerGenerator):
    """Plant typisierte Teilfragen und beantwortet nur belegte Zwischenschritte."""

    def __init__(
        self,
        model: str,
        retries: int = 3,
        retriever: Any | None = None,
        top_k: int = 5,
        schema: dict[str, Any] | None = None,
        schema_url: str = SCHEMA_URL,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k muss positiv sein")
        self.model = model
        self.retries = retries
        self.client = BaseLlmAdapter(model=model, retries=retries)
        self.retriever = retriever
        self.top_k = top_k
        self.schema = schema
        self.schema_url = schema_url

    def get_Answer(self, question: str, context: str) -> str:
        schema = self._get_schema()
        steps = self._plan(question, schema)
        initial_sources = self._sources(context)
        sources = [initial_sources] if initial_sources else []
        verified: list[dict[str, str]] = []
        missing: list[str] = []

        for step in steps:
            subquestion = step["question"]
            for index, previous in enumerate(verified, start=1):
                subquestion = subquestion.replace(f"{{step_{index}_answer}}", previous["answer"])
            if re.search(r"\{step_\d+_answer\}", subquestion):
                missing.append(subquestion)
                continue
            evidence = self._find_evidence(subquestion, sources, verified)
            if evidence is None and self.retriever is not None:
                search_query = self._search_query(subquestion, step, schema)
                extra = self._sources(self.retriever.retrieve(search_query, self.top_k))
                if extra and extra not in sources:
                    sources.insert(0, extra)
                evidence = self._find_evidence(subquestion, sources, verified)
            if evidence is not None:
                verified.append({"question": subquestion, **evidence})
            else:
                missing.append(subquestion)

        if not verified:
            return NO_EVIDENCE_ANSWER
        return self._final_answer(question, verified, missing)

    def _get_schema(self) -> dict[str, Any]:
        if self.schema is None:
            response = requests.get(self.schema_url, timeout=30)
            response.raise_for_status()
            self.schema = response.json()
        if not isinstance(self.schema, dict):
            raise ValueError("Ungültiges Ontologieschema")
        if not isinstance(self.schema.get("classes"), list) or not isinstance(self.schema.get("relations"), list):
            raise ValueError("Ontologieschema ohne Klassen oder Relationen")
        return self.schema

    def _plan(self, question: str, schema: dict[str, Any]) -> list[dict[str, str | None]]:
        classes = {
            item["key"]: item for item in schema["classes"]
            if isinstance(item, dict) and isinstance(item.get("key"), str)
        }
        relations = {
            item["key"]: item for item in schema["relations"]
            if isinstance(item, dict) and isinstance(item.get("key"), str)
        }
        catalog = {
            "classes": [{"key": key, "label": item.get("label", "")} for key, item in classes.items()],
            "relations": [
                {"key": key, "label": item.get("label", ""), "domain": item.get("domain", []),
                 "range": item.get("range", [])}
                for key, item in relations.items()
            ],
        }
        messages = [
            {"role": "system", "content": (
                "Zerlege die ERP-Frage in ein oder zwei nacheinander lösbare Suchfragen. "
                "Nutze ausschließlich Klassen- und Relationsschlüssel aus dem Schema. "
                "Die Ontologie beschreibt mögliche Beziehungen, aber keine konkreten Fakten. "
                "Antworte nur als JSON: {\"steps\":[{\"question\":\"...\","
                "\"relation\":null,\"source_type\":null,\"target_type\":null,"
                "\"direction\":\"forward\"}]}. "
                "Setze relation und Typen auf null, wenn kein passender Schemapfad existiert. "
                "Bei zwei Schritten darf die zweite Suchfrage {step_1_answer} verwenden. "
                "direction ist forward oder reverse und bezeichnet die Richtung der Schema-Relation."
            )},
            {"role": "user", "content": json.dumps({"question": question, "ontology": catalog}, ensure_ascii=False)},
        ]
        data = self._parse_json(self.client.complete(messages))
        raw_steps = data.get("steps") if isinstance(data, dict) else None
        steps: list[dict[str, str | None]] = []
        for item in raw_steps[:MAX_STEPS] if isinstance(raw_steps, list) else []:
            if not isinstance(item, dict) or not isinstance(item.get("question"), str):
                continue
            subquestion = item["question"].strip()[:500]
            if not subquestion:
                continue
            relation = item.get("relation")
            source_type = item.get("source_type")
            target_type = item.get("target_type")
            direction = item.get("direction")
            if not self._valid_signature(relation, source_type, target_type, direction, classes, relations):
                relation = source_type = target_type = None
                direction = "forward"
            steps.append({"question": subquestion, "relation": relation, "source_type": source_type,
                          "target_type": target_type, "direction": direction})
        return steps or [{"question": question, "relation": None, "source_type": None,
                          "target_type": None, "direction": "forward"}]

    @staticmethod
    def _valid_signature(
        relation: Any,
        source_type: Any,
        target_type: Any,
        direction: Any,
        classes: dict[str, dict[str, Any]],
        relations: dict[str, dict[str, Any]],
    ) -> bool:
        if relation is None:
            return True
        if not all(isinstance(value, str) for value in (relation, source_type, target_type, direction)):
            return False
        if relation not in relations or source_type not in classes or target_type not in classes:
            return False
        if direction not in {"forward", "reverse"}:
            return False
        definition = relations[relation]
        domain = definition.get("domain") or []
        range_types = definition.get("range") or []
        if direction == "reverse":
            domain, range_types = range_types, domain
        return (
            any(OntologyIrCotAnswerGenerator._is_a(source_type, key, classes) for key in domain)
            and any(OntologyIrCotAnswerGenerator._is_a(target_type, key, classes) for key in range_types)
        )

    @staticmethod
    def _is_a(actual: str, expected: str, classes: dict[str, dict[str, Any]]) -> bool:
        current = actual
        while current in classes:
            if current == expected:
                return True
            parent = classes[current].get("parent")
            if not isinstance(parent, str) or parent == current:
                break
            current = parent
        return False

    @staticmethod
    def _sources(context: str) -> str:
        text = str(context or "")
        text = text.split("-----Entities-----", 1)[0]
        text = text.split("-----Relationships-----", 1)[0]
        return text.strip()

    @staticmethod
    def _parse_json(response: str) -> dict[str, Any] | None:
        text = response.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
        try:
            value = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return None
        return value if isinstance(value, dict) else None

    def _search_query(self, question: str, step: dict[str, str | None], schema: dict[str, Any]) -> str:
        if not step["relation"]:
            return question
        definition = next((item for item in schema["relations"] if item.get("key") == step["relation"]), {})
        label = definition.get("label") or step["relation"]
        return f"{question} Beziehung: {label}. Zieltyp: {step['target_type']}."[:700]

    def _find_evidence(
        self, question: str, sources: list[str], verified: list[dict[str, str]]
    ) -> dict[str, str] | None:
        if not sources:
            return None
        source_text = "\n\n".join(sources)[:MAX_CONTEXT_CHARACTERS]
        messages = [
            {"role": "system", "content": (
                "Beantworte die Teilfrage ausschließlich aus den Dokumentauszügen. "
                "Graphangaben und Ontologieschema sind keine Belege. "
                "Gib nur JSON mit answer und quote zurück. quote muss ein wörtlicher "
                "zusammenhängender Beleg aus den Dokumentauszügen sein. "
                "Wenn die Teilfrage nicht belegt ist, gib {\"answer\":null,\"quote\":null} zurück."
            )},
            {"role": "user", "content": json.dumps({"question": question, "previous_steps": verified,
                                                   "documentation": source_text}, ensure_ascii=False)},
        ]
        data = self._parse_json(self.client.complete(messages))
        if not data or not isinstance(data.get("answer"), str) or not isinstance(data.get("quote"), str):
            return None
        answer, quote = data["answer"].strip(), data["quote"].strip()
        if not answer or len(quote) < 8 or len(quote) > 2000:
            return None
        normalized_sources = " ".join(source_text.split()).casefold()
        if " ".join(quote.split()).casefold() not in normalized_sources:
            return None
        if not self._verify_evidence(question, answer, quote):
            return None
        return {"answer": answer[:1000], "quote": quote}

    def _verify_evidence(self, question: str, answer: str, quote: str) -> bool:
        messages = [
            {"role": "system", "content": (
                "Prüfe, ob der angegebene wörtliche Beleg die Antwort auf die Teilfrage "
                "ohne zusätzliches Wissen trägt. Antworte ausschließlich yes oder no."
            )},
            {"role": "user", "content": json.dumps({"question": question, "answer": answer, "quote": quote},
                                                   ensure_ascii=False)},
        ]
        return self.client.complete(messages).strip().casefold() == "yes"

    def _final_answer(self, question: str, verified: list[dict[str, str]], missing: list[str]) -> str:
        messages = [
            {"role": "system", "content": (
                "Beantworte die ERP-Frage auf Deutsch ausschließlich anhand der belegten Teilantworten. "
                "Beantworte belegte Teile. Falls für einen Teil ein Beleg fehlt, benenne die Unsicherheit "
                "ausdrücklich. Erfinde keine Fakten; die Ontologie selbst ist keine Evidenz."
            )},
            {"role": "user", "content": json.dumps({"question": question, "verified_steps": verified,
                                                   "unverified_questions": missing}, ensure_ascii=False)},
        ]
        return self.client.complete(messages)
