from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from .snapshot import GraphSnapshot


QUESTION_SET_FORMAT_VERSION = 1


class Question(BaseModel):
    """Eine Evaluationsfrage samt der Titel, die sie belegen."""

    id: str
    question: str
    answer: str
    gold_titles: list[str] = Field(default_factory=list)
    type: str = ""
    level: str = ""
    source_index: int | None = None


class QuestionSet(BaseModel):
    """Ein eingefrorenes Fragenset.

    `corpus_questions` (K) und `len(questions)` (N) sind bewusst zwei Zahlen.
    Der Korpus entsteht aus den Absaetzen von K Fragen, gefragt werden N davon.
    Ein Korpus aus nur N=150 Fragen umfasst ~1.500 Passagen und macht Retrieval
    kuenstlich leicht - dieselbe Verzerrung, die im Projekt schon einmal mit
    +0,05 bis +0,07 Recall gemessen wurde.
    """

    format_version: int = QUESTION_SET_FORMAT_VERSION
    name: str
    source: str = "hotpotqa/hotpot_qa:distractor:validation"
    corpus_questions: int = 0
    seed: int = 0
    strata: list[str] = Field(default_factory=lambda: ["type"])
    notes: str = ""
    questions: list[Question] = Field(default_factory=list)

    def __len__(self) -> int:
        return len(self.questions)

    def counts_by(self, field: str) -> dict[str, int]:
        return dict(
            Counter(getattr(item, field) or "?" for item in self.questions)
        )

    def describe(self) -> dict:
        return {
            "name": self.name,
            "source": self.source,
            "corpus_questions": self.corpus_questions,
            "eval_questions": len(self.questions),
            "seed": self.seed,
            "by_type": self.counts_by("type"),
            "by_level": self.counts_by("level"),
            "notes": self.notes,
        }


@dataclass(frozen=True)
class RestrictionReport:
    """Was beim Zuschnitt auf einen Snapshot herausgefallen ist.

    Fehlt auch nur ein Gold-Titel im Korpus, ist der Recall dieser Frage nach
    oben gedeckelt - und der Vergleich zweier Zellen misst dann teilweise die
    Luecke im Index statt den Unterschied im Retrieval. Deshalb ist das ein
    Bericht und keine stille Filterung.
    """

    kept: QuestionSet
    dropped: list[Question]
    missing_titles: dict[str, list[str]]

    @property
    def dropped_share(self) -> float:
        total = len(self.kept) + len(self.dropped)
        return len(self.dropped) / total if total else 0.0

    def summary(self) -> dict:
        return {
            "kept": len(self.kept),
            "dropped": len(self.dropped),
            "dropped_share": round(self.dropped_share, 4),
            "example_missing": dict(list(self.missing_titles.items())[:5]),
        }


def save_question_set(question_set: QuestionSet, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        question_set.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return target


def load_question_set(path: str | Path) -> QuestionSet:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("format_version") != QUESTION_SET_FORMAT_VERSION:
        raise ValueError(
            f"question set format {payload.get('format_version')} is not "
            f"supported, expected {QUESTION_SET_FORMAT_VERSION}"
        )
    return QuestionSet.model_validate(payload)


def stratified_sample(
    items: list, count: int, key, seed: int
) -> list:
    """Zieht `count` Elemente und haelt die Verteilung ueber `key`.

    Groessenproportional statt gleichverteilt: HotpotQA ist zu rund 80 %
    bridge und 20 % comparison, und ein Set, das beide gleich stark besetzt,
    misst etwas anderes als der Vollauf. Der Rest wird deterministisch nach
    dem groessten Nachkommaanteil vergeben, damit dieselbe Eingabe immer
    dasselbe Set ergibt.
    """
    if count >= len(items):
        return list(items)
    if count <= 0:
        return []
    groups: dict[str, list] = defaultdict(list)
    for item in items:
        groups[key(item)].append(item)

    generator = random.Random(seed)
    quotas: dict[str, float] = {
        name: len(members) * count / len(items) for name, members in groups.items()
    }
    allocation = {name: int(quota) for name, quota in quotas.items()}
    remainder = count - sum(allocation.values())
    # Groesster Nachkommaanteil zuerst, bei Gleichstand alphabetisch.
    for name in sorted(
        quotas, key=lambda item: (-(quotas[item] - int(quotas[item])), item)
    )[:remainder]:
        allocation[name] += 1

    sampled: list = []
    for name in sorted(groups):
        members = sorted(groups[name], key=_stable_key)
        take = min(allocation.get(name, 0), len(members))
        sampled.extend(generator.sample(members, take))
    return sorted(sampled, key=_stable_key)


def build_hotpotqa_question_set(
    *,
    name: str,
    corpus_questions: int = 1000,
    eval_questions: int = 150,
    seed: int = 20260824,
    strata: tuple[str, ...] = ("type",),
    split: str = "validation",
    config: str = "distractor",
    notes: str = "",
) -> QuestionSet:
    """Zieht N Evalfragen aus den ersten K Fragen des Splits.

    Die ersten K, nicht K zufaellige: der Graph- und der Vektor-Seeder des
    Projekts indexieren ebenfalls ab `DATASET_START` fortlaufend. Ein anders
    gezogenes Fragenset haette Gold-Absaetze, die gar nicht im Index liegen.
    """
    from datasets import load_dataset

    dataset = load_dataset("hotpotqa/hotpot_qa", config, split=split)
    corpus_size = min(corpus_questions, len(dataset))
    rows = dataset.select(range(corpus_size))

    candidates = [
        Question(
            id=f"hotpot-{index}",
            question=row["question"],
            answer=row["answer"],
            gold_titles=list(dict.fromkeys(row["supporting_facts"]["title"])),
            type=row.get("type", ""),
            level=row.get("level", ""),
            source_index=index,
        )
        for index, row in enumerate(rows)
    ]

    def stratum(item: Question) -> str:
        return "|".join(getattr(item, field) or "?" for field in strata)

    sampled = stratified_sample(candidates, eval_questions, stratum, seed)
    return QuestionSet(
        name=name,
        source=f"hotpotqa/hotpot_qa:{config}:{split}",
        corpus_questions=corpus_size,
        seed=seed,
        strata=list(strata),
        notes=notes,
        questions=sampled,
    )


def restrict_to_snapshot(
    question_set: QuestionSet, snapshot: GraphSnapshot
) -> RestrictionReport:
    """Entfernt Fragen, deren Gold-Titel nicht vollstaendig im Korpus liegen."""
    available = {document.name for document in snapshot.documents}
    available |= {chunk.document_name for chunk in snapshot.chunks}

    kept: list[Question] = []
    dropped: list[Question] = []
    missing: dict[str, list[str]] = {}
    for question in question_set.questions:
        absent = [title for title in question.gold_titles if title not in available]
        if absent:
            dropped.append(question)
            missing[question.id] = absent
        else:
            kept.append(question)

    return RestrictionReport(
        kept=question_set.model_copy(update={"questions": kept}, deep=True),
        dropped=dropped,
        missing_titles=missing,
    )


def _stable_key(question: Question):
    return (question.source_index if question.source_index is not None else 0, question.id)
