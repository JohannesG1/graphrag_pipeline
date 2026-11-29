"""Canonical passage corpus and benchmark question records."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol, Sequence


_WORD_PATTERN = re.compile(r"\S+")
_HOP_PREFIX = re.compile(r"^<\d+-hop>\s*", re.IGNORECASE)


@dataclass(frozen=True)
class CanonicalPassage:
    passage_id: str
    document_id: str
    source: str
    relative_source: str
    source_title: str
    position: int
    text: str
    sentences: tuple[str, ...]
    content_hash: str
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        record = asdict(self)
        record["sentences"] = list(self.sentences)
        record["title"] = self.passage_id
        record["word_count"] = len(_WORD_PATTERN.findall(self.text))
        record["schema_version"] = 1
        return record


@dataclass(frozen=True)
class EvidenceSelection:
    """Ergebnis der Evidenzpruefung fuer 1 bis 4 Gold-Passagen."""

    valid: bool
    reason: str
    question_type: str
    bridge_entity: str | None
    supporting_sentence_ids: tuple[tuple[int, ...], ...]
    single_context_answerable: tuple[bool, ...]
    full_context_answerable: bool
    intermediate_answers: tuple[str | None, ...]


class EvidenceVerifier(Protocol):
    def verify(
        self,
        *,
        question: str,
        answer: str,
        passages: Sequence[CanonicalPassage],
    ) -> EvidenceSelection:
        ...


class OpenAIEvidenceVerifier:
    """Use the configured generation model as a strict evidence selector."""

    def __init__(
        self,
        client: Any,
        model: str,
        *,
        max_attempts: int = 3,
    ) -> None:
        self.client = client
        self.model = model
        self.max_attempts = max_attempts

    def verify(
        self,
        *,
        question: str,
        answer: str,
        passages: Sequence[CanonicalPassage],
    ) -> EvidenceSelection:
        hop_count = len(passages)
        if not (1 <= hop_count <= 4):
            return _invalid_selection(
                "Es werden zwischen einer und vier Passagen unterstützt."
            )

        rendered_passages = []
        for context_index, passage in enumerate(passages):
            rendered_sentences = "\n".join(
                f"  [{sentence_index}] {sentence}"
                for sentence_index, sentence in enumerate(passage.sentences)
            )
            rendered_passages.append(
                f"Kontext {context_index} ({passage.passage_id}):\n{rendered_sentences}"
            )

        prompt = _build_evidence_prompt(
            question=question,
            answer=answer,
            rendered_passages=rendered_passages,
            hop_count=hop_count,
        )

        last_error: Exception | None = None
        for attempt in range(self.max_attempts):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "Du bist ein strenger Datenqualitätsprüfer und "
                                "antwortest ausschließlich mit gültigem JSON."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.0,
                )
                content = response.choices[0].message.content or ""
                payload = _extract_json_object(content)
                return _parse_evidence_selection(payload, passages)
            except Exception as error:  # API and malformed model output
                last_error = error
                if attempt + 1 < self.max_attempts:
                    time.sleep(min(4.0, 2.0**attempt))
        raise RuntimeError(
            f"Evidenzprüfung nach {self.max_attempts} Versuchen fehlgeschlagen: "
            f"{last_error}"
        ) from last_error


def _build_evidence_prompt(
    *,
    question: str,
    answer: str,
    rendered_passages: Sequence[str],
    hop_count: int,
) -> str:
    """Baut die Pruefanweisung passend zur Anzahl der Gold-Passagen (1 bis 4)."""
    if hop_count == 1:
        necessity = (
            "Prüfe, ob die Referenzantwort korrekt und vollständig aus diesem "
            "einen Kontext ableitbar ist."
        )
        type_hint = '"fact"'
        answerable_line = ""
    else:
        necessity = (
            f"Nutze ausschließlich die {hop_count} Kontexte. Eine gültige Frage "
            f"muss alle {hop_count} Kontexte zwingend benötigen: Mit allen "
            "zusammen ist die Referenzantwort ableitbar, mit jedem einzelnen "
            "Kontext allein jedoch nicht. Wähle aus jedem Kontext die minimale "
            "Menge notwendiger Satznummern."
        )
        type_hint = '"bridge" oder "comparison"'
        answerable_line = (
            '  "single_context_answerable": ['
            + ", ".join(["false"] * hop_count)
            + "],\n"
        )

    supporting_example = ",\n".join(
        '    {"context_index": %d, "sentence_indices": [0], '
        '"intermediate_answer": "... oder null"}' % index
        for index in range(hop_count)
    )

    return f"""
Du prüfst einen synthetischen QA-Datensatz für einen Retrieval-Benchmark.
{necessity} Erfinde keine Fakten und ändere die Referenzantwort nicht.

Frage: {question}
Referenzantwort: {answer}

{chr(10).join(rendered_passages)}

Antworte ausschließlich als JSON-Objekt mit diesem Schema:
{{
  "valid": true,
  "reason": "kurze Begründung",
  "question_type": {type_hint},
  "bridge_entity": "Zwischenergebnis oder null",
  "full_context_answerable": true,
{answerable_line}  "supporting_sentences": [
{supporting_example}
  ]
}}
""".strip()


def split_sentences(text: str) -> list[str]:
    """Return deterministic sentence-like units without external NLP models."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []

    sentences: list[str] = []
    for block in re.split(r"\n+", normalized):
        block = " ".join(block.split())
        if not block:
            continue
        parts = re.split(
            r"(?<=[.!?])\s+(?=[A-ZÄÖÜ0-9„“\"(])",
            block,
        )
        sentences.extend(part.strip() for part in parts if part.strip())
    return sentences


def build_canonical_passages(
    documents: Iterable[Any],
    *,
    max_words: int,
    overlap_words: int,
) -> list[CanonicalPassage]:
    if max_words < 1:
        raise ValueError("max_words muss mindestens 1 sein")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("overlap_words muss >= 0 und kleiner als max_words sein")

    passages: list[CanonicalPassage] = []
    seen_ids: set[str] = set()
    for document in documents:
        metadata = dict(document.metadata)
        relative_source = str(
            metadata.get("relative_source") or metadata.get("filename") or "document"
        ).replace("\\", "/")
        source = str(metadata.get("source", relative_source))
        source_title = str(metadata.get("filename") or Path(relative_source).name)
        document_id = "doc-" + _sha256(relative_source.casefold())[:16]
        sentence_groups = _chunk_sentences(
            split_sentences(document.text),
            max_words=max_words,
            overlap_words=overlap_words,
        )
        for position, sentences in enumerate(sentence_groups):
            passage_text = "\n".join(sentences).strip()
            content_hash = _sha256(passage_text)
            slug = _slug(Path(source_title).stem) or "document"
            passage_id = f"{slug}::{position:04d}::{content_hash[:12]}"
            if passage_id in seen_ids:
                raise ValueError(f"Doppelte Passage-ID erzeugt: {passage_id}")
            seen_ids.add(passage_id)
            passages.append(
                CanonicalPassage(
                    passage_id=passage_id,
                    document_id=document_id,
                    source=source,
                    relative_source=relative_source,
                    source_title=source_title,
                    position=position,
                    text=passage_text,
                    sentences=tuple(sentences),
                    content_hash=content_hash,
                )
            )
    return passages


def build_canonical_passages_from_evidence_units(
    units: Iterable[Mapping[str, Any]],
) -> list[CanonicalPassage]:
    """Build passages whose evidence units and provenance are supplied by a source parser."""
    passages: list[CanonicalPassage] = []
    seen_ids: set[str] = set()
    for raw_unit in units:
        text = str(raw_unit.get("text") or "").strip()
        evidence_units = tuple(
            str(value).strip()
            for value in raw_unit.get("evidence_units") or []
            if str(value).strip()
        )
        relative_source = str(raw_unit.get("relative_source") or "document")
        position = int(raw_unit.get("position") or 0)
        if not text or not evidence_units:
            continue
        content_hash = _sha256(text)
        document_id = "doc-" + _sha256(relative_source.casefold())[:16]
        source_title = str(raw_unit.get("source_title") or Path(relative_source).name)
        source_slug = _slug(relative_source) or "document"
        passage_id = f"{source_slug}::{position:04d}::{content_hash[:12]}"
        if passage_id in seen_ids:
            raise ValueError(f"Doppelte Passage-ID erzeugt: {passage_id}")
        seen_ids.add(passage_id)
        provenance = raw_unit.get("provenance") or {}
        if not isinstance(provenance, Mapping):
            raise ValueError("Passagenprovenienz muss ein Objekt sein.")
        passages.append(
            CanonicalPassage(
                passage_id=passage_id,
                document_id=document_id,
                source=str(raw_unit.get("source") or relative_source),
                relative_source=relative_source,
                source_title=source_title,
                position=position,
                text=text,
                sentences=evidence_units,
                content_hash=content_hash,
                provenance=dict(provenance),
            )
        )
    return passages


def build_benchmark_records(
    rows: Iterable[Mapping[str, Any]],
    passages: Sequence[CanonicalPassage],
    verifier: EvidenceVerifier,
    *,
    require_distinct_source_documents: bool = False,
    max_questions_per_passage_pair: int = 3,
    seen_question_ids: set[str] | None = None,
    pair_counts: dict[tuple[str, ...], int] | None = None,
    row_offset: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return canonical questions and rejected candidates.

    seen_question_ids und pair_counts werden, falls uebergeben, in place
    fortgeschrieben. So gelten Duplikatpruefung und die Kappung je
    Passagenmenge auch ueber mehrere Generierungsrunden hinweg. row_offset
    verschiebt row_number, damit sie zur Zeile im zusammengefuehrten
    Rohdatensatz passt.
    """
    passage_by_id = {passage.passage_id: passage for passage in passages}
    passage_id_by_text = {
        _normalize_context(passage.text): passage.passage_id for passage in passages
    }
    questions: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    if seen_question_ids is None:
        seen_question_ids = set()
    if pair_counts is None:
        pair_counts = {}

    for row_number, row in enumerate(rows, start=row_offset):
        question = str(row.get("user_input") or "").strip()
        answer = str(row.get("reference") or "").strip()
        context_values = _as_list(row.get("reference_contexts"))
        context_ids = [str(item) for item in _as_list(row.get("reference_context_ids"))]
        if not context_ids:
            context_ids = [
                passage_id_by_text.get(_normalize_context(str(context)), "")
                for context in context_values
            ]
        context_ids = [item for item in context_ids if item]

        base_rejection = {
            "row_number": row_number,
            "question": question,
            "reference": answer,
            "reference_context_ids": context_ids,
        }
        if not question or not answer:
            rejected.append({**base_rejection, "reason": "Frage oder Antwort ist leer."})
            continue
        if not (1 <= len(context_ids) <= 4) or len(set(context_ids)) != len(context_ids):
            rejected.append(
                {
                    **base_rejection,
                    "reason": "Es werden ein bis vier unterschiedliche Gold-Passagen benötigt.",
                }
            )
            continue
        if any(passage_id not in passage_by_id for passage_id in context_ids):
            rejected.append(
                {**base_rejection, "reason": "Mindestens eine Passage-ID ist unbekannt."}
            )
            continue

        gold_passages = [passage_by_id[passage_id] for passage_id in context_ids]
        distinct_document_ids = {passage.document_id for passage in gold_passages}
        if require_distinct_source_documents and len(distinct_document_ids) != len(gold_passages):
            rejected.append(
                {
                    **base_rejection,
                    "reason": "Die Gold-Passagen stammen nicht alle aus unterschiedlichen Quelldokumenten.",
                }
            )
            continue

        pair_key = tuple(sorted(context_ids))
        if pair_counts.get(pair_key, 0) >= max_questions_per_passage_pair:
            rejected.append(
                {
                    **base_rejection,
                    "reason": "Maximale Anzahl Fragen für dieses Passagenpaar erreicht.",
                }
            )
            continue

        verification = verifier.verify(
            question=question,
            answer=answer,
            passages=gold_passages,
        )
        validation_error = _validate_evidence_selection(verification, gold_passages)
        if validation_error:
            rejected.append(
                {
                    **base_rejection,
                    "reason": validation_error,
                    "verifier_reason": verification.reason,
                }
            )
            continue

        question_id = f"ragas-{len(gold_passages)}h-" + _sha256(
            question + "\0" + "\0".join(context_ids)
        )[:20]
        if question_id in seen_question_ids:
            rejected.append({**base_rejection, "reason": "Doppelte Frage."})
            continue
        seen_question_ids.add(question_id)
        pair_counts[pair_key] = pair_counts.get(pair_key, 0) + 1

        supporting_facts = [
            {
                "passage_id": passage.passage_id,
                "title": passage.passage_id,
                "sentence_ids": list(sentence_ids),
                "sentences": [passage.sentences[index] for index in sentence_ids],
                "provenance": passage.provenance,
            }
            for passage, sentence_ids in zip(
                gold_passages, verification.supporting_sentence_ids
            )
        ]
        hop_path = [
            {
                "hop": index + 1,
                "passage_id": passage.passage_id,
                "supporting_sentence_ids": list(sentence_ids),
                "intermediate_answer": verification.intermediate_answers[index],
                "provenance": passage.provenance,
            }
            for index, (passage, sentence_ids) in enumerate(
                zip(gold_passages, verification.supporting_sentence_ids)
            )
        ]
        rubrics = _as_mapping(row.get("rubrics"))
        canonical_record = {
            "schema_version": 1,
            "id": question_id,
            "question": question,
            "answer": answer,
            "type": verification.question_type,
            "level": "hard",
            "hop_count": len(gold_passages),
            "scope": (
                "single_passage"
                if len(gold_passages) == 1
                else "multi_document"
                if len(distinct_document_ids) > 1
                else "multi_passage"
            ),
            "gold_passage_ids": context_ids,
            "supporting_facts": supporting_facts,
            "hop_path": hop_path,
            "bridge_entity": verification.bridge_entity,
            "generation_relationship": rubrics.get(
                "relationship_type", "keyphrases_overlap"
            ),
            "generation_bridge_terms": _as_list(rubrics.get("bridge_terms")),
            "synthesizer_name": row.get("synthesizer_name"),
            "validation": {
                "full_context_answerable": verification.full_context_answerable,
                "single_context_answerable": list(
                    verification.single_context_answerable
                ),
                "reason": verification.reason,
            },
        }
        questions.append(canonical_record)

    return questions, rejected


def compute_retrieval_metrics(
    gold_passage_ids: Sequence[str],
    retrieved_passage_ids: Sequence[str],
    *,
    k: int,
) -> dict[str, Any]:
    """Compute strict multi-hop retrieval metrics for one question."""
    if k < 1:
        raise ValueError("k muss mindestens 1 sein")
    gold = list(dict.fromkeys(str(item) for item in gold_passage_ids))
    retrieved = list(dict.fromkeys(str(item) for item in retrieved_passage_ids))[:k]
    ranks = {
        passage_id: retrieved.index(passage_id) + 1
        for passage_id in gold
        if passage_id in retrieved
    }
    found = len(ranks)
    recall = found / len(gold) if gold else 0.0
    joint_success = bool(gold) and found == len(gold)
    return {
        "k": k,
        "gold_count": len(gold),
        "retrieved_count": len(retrieved),
        "recall_at_k": recall,
        "joint_success_at_k": int(joint_success),
        "hop_hits_at_k": [int(passage_id in ranks) for passage_id in gold],
        "gold_ranks": [ranks.get(passage_id) for passage_id in gold],
        "last_gold_rank": max(ranks.values()) if joint_success else None,
        "reciprocal_rank_first_gold": (
            1.0 / min(ranks.values()) if ranks else 0.0
        ),
    }


def write_jsonl(records: Iterable[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(json.dumps(dict(record), ensure_ascii=False) + "\n")


def write_json(
    value: Mapping[str, Any] | Iterable[Mapping[str, Any]],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Any = dict(value) if isinstance(value, Mapping) else list(value)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
        file.write("\n")


def _chunk_sentences(
    sentences: Sequence[str],
    *,
    max_words: int,
    overlap_words: int,
) -> list[tuple[str, ...]]:
    groups: list[tuple[str, ...]] = []
    start = 0
    while start < len(sentences):
        end = start
        word_count = 0
        while end < len(sentences):
            sentence_words = len(_WORD_PATTERN.findall(sentences[end]))
            if end > start and word_count + sentence_words > max_words:
                break
            word_count += sentence_words
            end += 1
            if word_count >= max_words:
                break
        if end == start:
            end += 1
        groups.append(tuple(sentences[start:end]))
        if end == len(sentences):
            break

        next_start = end
        overlap_count = 0
        while next_start > start and overlap_count < overlap_words:
            next_start -= 1
            overlap_count += len(_WORD_PATTERN.findall(sentences[next_start]))
        if next_start <= start:
            next_start = end
        start = next_start
    return groups


def _parse_evidence_selection(
    payload: Mapping[str, Any],
    passages: Sequence[CanonicalPassage],
) -> EvidenceSelection:
    supports_by_context: dict[int, tuple[tuple[int, ...], str | None]] = {}
    for item in payload.get("supporting_sentences") or []:
        if not isinstance(item, Mapping):
            continue
        context_index = int(item.get("context_index", -1))
        sentence_indices = tuple(
            dict.fromkeys(int(value) for value in item.get("sentence_indices") or [])
        )
        intermediate_answer = item.get("intermediate_answer")
        supports_by_context[context_index] = (
            sentence_indices,
            str(intermediate_answer).strip() if intermediate_answer else None,
        )

    hop_count = len(passages)
    selections: list[tuple[int, ...]] = []
    intermediates: list[str | None] = []
    for context_index in range(hop_count):
        indices, intermediate = supports_by_context.get(context_index, ((), None))
        valid_indices = tuple(
            index
            for index in indices
            if 0 <= index < len(passages[context_index].sentences)
        )
        selections.append(valid_indices)
        intermediates.append(intermediate)

    answerable_values = payload.get("single_context_answerable") or [True] * hop_count
    if not isinstance(answerable_values, list) or len(answerable_values) != hop_count:
        answerable_values = [True] * hop_count
    question_type = str(payload.get("question_type") or "bridge").strip().lower()
    return EvidenceSelection(
        valid=bool(payload.get("valid", False)),
        reason=str(payload.get("reason") or "Keine Begründung geliefert."),
        question_type=question_type,
        bridge_entity=(
            str(payload["bridge_entity"]).strip()
            if payload.get("bridge_entity")
            else None
        ),
        supporting_sentence_ids=tuple(selections),
        single_context_answerable=tuple(bool(value) for value in answerable_values),
        full_context_answerable=bool(payload.get("full_context_answerable", False)),
        intermediate_answers=tuple(intermediates),
    )


def _validate_evidence_selection(
    selection: EvidenceSelection,
    passages: Sequence[CanonicalPassage],
) -> str | None:
    if not selection.valid:
        return f"Verifier lehnt die Frage ab: {selection.reason}"
    valid_types = {"bridge", "comparison"} if len(passages) > 1 else {"fact"}
    if selection.question_type not in valid_types:
        return f"Unbekannter Fragetyp: {selection.question_type}"
    if not selection.full_context_answerable:
        return "Die Frage ist auch mit allen vorgelegten Kontexten nicht sicher beantwortbar."
    if len(passages) > 1 and any(selection.single_context_answerable):
        return "Mindestens eine einzelne Passage reicht bereits zur Beantwortung aus."
    for passage, sentence_ids in zip(passages, selection.supporting_sentence_ids):
        if not sentence_ids:
            return "Für jede Gold-Passage muss mindestens ein Evidenzsatz vorliegen."
        if any(index < 0 or index >= len(passage.sentences) for index in sentence_ids):
            return "Der Verifier lieferte eine ungültige Satznummer."
    return None


def _invalid_selection(reason: str) -> EvidenceSelection:
    return EvidenceSelection(
        valid=False,
        reason=reason,
        question_type="bridge",
        bridge_entity=None,
        supporting_sentence_ids=(),
        single_context_answerable=(),
        full_context_answerable=False,
        intermediate_answers=(),
    )


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, float) and math.isnan(value):
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(stripped)
            except (ValueError, SyntaxError, json.JSONDecodeError):
                continue
            if isinstance(parsed, (list, tuple)):
                return list(parsed)
        return [value]
    return [value]


def _as_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, str) and value.strip():
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(value)
            except (ValueError, SyntaxError, json.JSONDecodeError):
                continue
            if isinstance(parsed, Mapping):
                return dict(parsed)
    return {}


def _extract_json_object(text: str) -> Mapping[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    decoder = json.JSONDecoder()
    for position, character in enumerate(cleaned):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(cleaned[position:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, Mapping):
            return value
    raise ValueError("Modellantwort enthält kein gültiges JSON-Objekt")


def _normalize_context(text: str) -> str:
    return " ".join(_HOP_PREFIX.sub("", text.strip()).split())


def _slug(value: str) -> str:
    normalized = value.casefold().replace("ß", "ss")
    normalized = re.sub(r"[^a-z0-9]+", "-", normalized)
    return normalized.strip("-")


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()
