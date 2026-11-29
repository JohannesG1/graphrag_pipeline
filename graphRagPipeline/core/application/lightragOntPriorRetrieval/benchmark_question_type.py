"""Misst, wie zuverlaessig der Prompt HotpotQA-Fragen als comparison/bridge erkennt.

Gemessen wird ausschliesslich die Klassifikationsguete gegen das `type`-Feld des
offiziellen Validation-Splits - kein Retrieval, keine Antwortqualitaet.

Der Predictor kennt mit `unclear` eine Enthaltung, HotpotQA nicht. Deshalb stehen
drei Zahlen nebeneinander: Abdeckung (Anteil der Festlegungen), selektive
Accuracy (Trefferquote unter den Festlegungen) und strikte Accuracy (Enthaltung
zaehlt als Fehler). Nur alle drei zusammen sind lesbar - Enthalten hebt die
selektive Accuracy beliebig.

Startbar ueber `benchmark_question_type.ps1` neben dieser Datei; das Skript setzt
PYTHONPATH samt LLM-Variablen und reicht alle Argumente durch. Ein direkter
Aufruf der .py braucht `graphRagPipeline/core/application` im Importpfad - per
PYTHONPATH oder in PyCharm als Sources Root markiert.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field

from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY
from lightRag.llm import create_light_rag_chat_client
from lightragOntPriorRetrieval import OntologyPathPrior, PromptOntologyPathPrior
from lightragOntPriorRetrieval.questionTypePredictor import (
    BRIDGE,
    COMPARISON,
    GOLD_TYPES,
    PREDICTED_TYPES,
    UNCLEAR,
    PromptQuestionTypePredictor,
)


DEFAULT_SEED = 20260831


class Sample(BaseModel):
    """Eine Frage mit Goldtyp und dem, was der Predictor daraus gemacht hat."""

    index: int
    question: str
    gold_type: str
    predicted_type: str = ""
    parsed: bool = False
    error: str = ""
    prior: OntologyPathPrior | None = None

    @property
    def prior_asked(self) -> bool:
        """Der Prior wird nur bei einer Festlegung ueberhaupt angefragt."""
        return self.prior is not None and self.committed

    @property
    def committed(self) -> bool:
        return self.predicted_type in GOLD_TYPES

    @property
    def abstained(self) -> bool:
        return self.predicted_type == UNCLEAR

    @property
    def correct(self) -> bool:
        return self.committed and self.predicted_type == self.gold_type


class ClassMetrics(BaseModel):
    support: int = 0
    predicted: int = 0
    true_positives: int = 0
    abstained: int = 0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0


class BenchmarkReport(BaseModel):
    questions: int = 0
    scored: int = 0
    failed: int = 0
    committed: int = 0
    abstained: int = 0
    correct: int = 0
    # Trefferquote unter den Festlegungen; hier setzt der Prior an.
    selective_accuracy: float = 0.0
    coverage: float = 0.0
    # Enthaltung als Fehler gewertet; die Untergrenze.
    strict_accuracy: float = 0.0
    macro_f1: float = 0.0
    # Antworten, aus denen kein Typ lesbar war; sie enden als Enthaltung.
    unparsed: int = 0
    per_class: dict[str, ClassMetrics] = Field(default_factory=dict)
    confusion: dict[str, dict[str, int]] = Field(default_factory=dict)


def load_hotpotqa_samples(
    questions: int,
    *,
    balanced: bool = False,
    seed: int = DEFAULT_SEED,
    config: str = "distractor",
    split: str = "validation",
) -> list[Sample]:
    """Zieht Fragen aus den ersten Zeilen des Splits, wie die Seeder des Projekts."""
    from datasets import load_dataset

    dataset = load_dataset("hotpotqa/hotpot_qa", config, split=split)
    candidates = [
        Sample(index=index, question=row["question"], gold_type=row.get("type", ""))
        for index, row in enumerate(dataset)
        if row.get("type") in GOLD_TYPES
    ]
    if not balanced:
        return candidates[:questions]
    return _balanced_sample(candidates, questions, seed)


def _balanced_sample(candidates: list[Sample], questions: int, seed: int) -> list[Sample]:
    """Gleicht die 80/20-Schieflage des Splits aus, sonst tragt bridge die Accuracy."""
    by_type: dict[str, list[Sample]] = defaultdict(list)
    for sample in candidates:
        by_type[sample.gold_type].append(sample)
    generator = random.Random(seed)
    share = max(1, questions // max(1, len(by_type)))
    sampled: list[Sample] = []
    for question_type in sorted(by_type):
        members = by_type[question_type]
        sampled.extend(generator.sample(members, min(share, len(members))))
    sampled.sort(key=lambda item: item.index)
    return sampled[:questions]


def run_predictions(
    predictor: PromptQuestionTypePredictor,
    ontologyPredictor: PromptOntologyPathPrior,
    samples: list[Sample],
    *,
    max_workers: int = 1,
) -> list[Sample]:
    def predict(sample: Sample) -> Sample:
        try:
            prediction = predictor.predict(sample.question)
            prior = ontologyPredictor.predict(sample.question, prediction)
            if prior.dropped_steps > 0:
                print(sample.question + "\n")
        except Exception as error:
            return sample.model_copy(update={"error": str(error)})
        return sample.model_copy(
            update={
                "predicted_type": prediction.question_type,
                "parsed": prediction.parsed,
                "prior": prior,
            }
        )

    with ThreadPoolExecutor(
        max_workers=max_workers,
        thread_name_prefix="questiontype",
    ) as executor:
        return list(executor.map(predict, samples))


def build_report(samples: list[Sample]) -> BenchmarkReport:
    scored = [sample for sample in samples if not sample.error]
    confusion = {
        gold: {predicted: 0 for predicted in PREDICTED_TYPES} for gold in GOLD_TYPES
    }
    for sample in scored:
        row = confusion.setdefault(sample.gold_type, {})
        row[sample.predicted_type] = row.get(sample.predicted_type, 0) + 1

    gold_counts = Counter(sample.gold_type for sample in scored)
    predicted_counts = Counter(
        sample.predicted_type for sample in scored if sample.committed
    )
    per_class: dict[str, ClassMetrics] = {}
    for question_type in GOLD_TYPES:
        of_class = [sample for sample in scored if sample.gold_type == question_type]
        hits = sum(1 for sample in of_class if sample.correct)
        support = gold_counts.get(question_type, 0)
        # Enthaltungen zaehlen nicht als Vorhersage; sie senken Recall, nicht Precision.
        predicted = predicted_counts.get(question_type, 0)
        precision = hits / predicted if predicted else 0.0
        recall = hits / support if support else 0.0
        denominator = precision + recall
        per_class[question_type] = ClassMetrics(
            support=support,
            predicted=predicted,
            true_positives=hits,
            abstained=sum(1 for sample in of_class if sample.abstained),
            precision=precision,
            recall=recall,
            f1=2 * precision * recall / denominator if denominator else 0.0,
        )

    committed = sum(1 for sample in scored if sample.committed)
    correct = sum(1 for sample in scored if sample.correct)
    return BenchmarkReport(
        questions=len(samples),
        scored=len(scored),
        failed=len(samples) - len(scored),
        committed=committed,
        abstained=sum(1 for sample in scored if sample.abstained),
        correct=correct,
        selective_accuracy=correct / committed if committed else 0.0,
        coverage=committed / len(scored) if scored else 0.0,
        strict_accuracy=correct / len(scored) if scored else 0.0,
        macro_f1=(
            sum(item.f1 for item in per_class.values()) / len(per_class)
            if per_class
            else 0.0
        ),
        unparsed=sum(1 for sample in scored if not sample.parsed),
        per_class=per_class,
        confusion=confusion,
    )


class PriorReport(BaseModel):
    """Beschreibende Kennzahlen zum Pfad-Prior; ohne Gold-Pfade kein Guetemass."""

    asked: int = 0
    applies: int = 0
    # Die Leitzahl: Anteil brauchbarer Plaene unter den angefragten Fragen.
    applies_rate: float = 0.0
    unparsed: int = 0
    dropped_anchors: int = 0
    dropped_steps: int = 0
    repaired_steps: int = 0
    # Anteil der behaltenen Schritte, die nur dank Richtungsdrehung ueberlebt haben.
    repair_share: float = 0.0
    steps_histogram: dict[str, int] = Field(default_factory=dict)
    asked_by_type: dict[str, int] = Field(default_factory=dict)
    applies_by_type: dict[str, int] = Field(default_factory=dict)


def build_prior_report(samples: list[Sample]) -> PriorReport:
    priors = [sample.prior for sample in samples if sample.prior_asked]
    applying = [prior for prior in priors if prior.applies]
    kept_steps = sum(len(prior.steps) for prior in priors)
    repaired = sum(prior.repaired_steps for prior in priors)
    return PriorReport(
        asked=len(priors),
        applies=len(applying),
        applies_rate=len(applying) / len(priors) if priors else 0.0,
        unparsed=sum(1 for prior in priors if not prior.parsed),
        dropped_anchors=sum(prior.dropped_anchors for prior in priors),
        dropped_steps=sum(prior.dropped_steps for prior in priors),
        repaired_steps=repaired,
        repair_share=repaired / kept_steps if kept_steps else 0.0,
        steps_histogram=dict(
            sorted(Counter(str(len(prior.steps)) for prior in priors).items())
        ),
        asked_by_type=dict(Counter(prior.question_type for prior in priors)),
        applies_by_type=dict(Counter(prior.question_type for prior in applying)),
    )


def format_prior_report(report: PriorReport) -> str:
    histogram = ", ".join(
        f"{count}x {steps}" for steps, count in report.steps_histogram.items()
    )
    lines = [
        f"Prior angefragt: {report.asked}  unlesbare Antworten: {report.unparsed}",
        f"applies: {report.applies_rate:.4f} ({report.applies}/{report.asked})",
        f"Verworfen: {report.dropped_anchors} Anker, {report.dropped_steps} Schritte"
        f"  -  repariert: {report.repaired_steps}"
        f" ({report.repair_share:.4f} der behaltenen Schritte)",
        f"Schritte je Plan: {histogram or '-'}",
    ]
    for question_type in sorted(report.asked_by_type):
        asked = report.asked_by_type[question_type]
        applies = report.applies_by_type.get(question_type, 0)
        lines.append(
            f"  {question_type:<12}{applies:>6}/{asked:<6}"
            f"applies {applies / asked if asked else 0.0:.4f}"
        )
    return "\n".join(lines)


def format_report(report: BenchmarkReport) -> str:
    lines = [
        f"Fragen: {report.questions}  gewertet: {report.scored}  Fehler: {report.failed}",
        f"Abdeckung: {report.coverage:.4f} ({report.committed}/{report.scored})"
        f"  Enthaltungen: {report.abstained}  davon unlesbar: {report.unparsed}",
        f"Selektive Accuracy: {report.selective_accuracy:.4f} "
        f"({report.correct}/{report.committed})",
        f"Strikte Accuracy: {report.strict_accuracy:.4f} "
        f"({report.correct}/{report.scored})",
        f"Macro-F1: {report.macro_f1:.4f}",
        "",
        f"{'Klasse':<12}{'Support':>8}{'Praed.':>8}{'Enth.':>8}"
        f"{'Prec.':>9}{'Recall':>9}{'F1':>9}",
    ]
    for question_type in GOLD_TYPES:
        metrics = report.per_class.get(question_type, ClassMetrics())
        lines.append(
            f"{question_type:<12}{metrics.support:>8}{metrics.predicted:>8}"
            f"{metrics.abstained:>8}{metrics.precision:>9.4f}"
            f"{metrics.recall:>9.4f}{metrics.f1:>9.4f}"
        )
    lines += ["", "Konfusion (Zeile = gold, Spalte = vorhergesagt):"]
    lines.append(f"{'':<12}" + "".join(f"{name:>12}" for name in PREDICTED_TYPES))
    for gold in GOLD_TYPES:
        row = report.confusion.get(gold, {})
        lines.append(
            f"{gold:<12}"
            + "".join(f"{row.get(name, 0):>12}" for name in PREDICTED_TYPES)
        )
    return "\n".join(lines)


def format_errors(samples: list[Sample], limit: int = 0) -> str:
    """Listet falsche Festlegungen, Enthaltungen und Aufruffehler getrennt."""
    wrong = [
        sample
        for sample in samples
        if not sample.error and sample.committed and not sample.correct
    ]
    abstained = [
        sample for sample in samples if not sample.error and sample.abstained
    ]
    failed = [sample for sample in samples if sample.error]
    if not wrong and not abstained and not failed:
        return "Keine Fehlklassifikationen."

    lines: list[str] = []
    if wrong:
        lines.append(f"Falsche Festlegungen ({len(wrong)}):")
        lines += _listing(wrong, limit)
    if abstained:
        lines.append(f"Enthaltungen ({len(abstained)}):")
        lines += _listing(abstained, limit)
    if failed:
        lines.append(f"Fehlgeschlagene Aufrufe ({len(failed)}):")
        for sample in failed:
            lines.append(f"  [{sample.index}] {sample.error}")
            lines.append(f"        {sample.question}")
    return "\n".join(lines)


def _listing(samples: list[Sample], limit: int) -> list[str]:
    shown = samples if limit <= 0 else samples[:limit]
    lines: list[str] = []
    for sample in shown:
        # Rueckfall heisst: der Typ ist nicht vom Modell gelesen, sondern Default.
        marker = "" if sample.parsed else "  [Rueckfall]"
        lines.append(
            f"  [{sample.index}] gold={sample.gold_type} "
            f"-> pred={sample.predicted_type}{marker}"
        )
        lines.append(f"        {sample.question}")
    if len(shown) < len(samples):
        lines.append(f"  ... {len(samples) - len(shown)} weitere, siehe --max-errors")
    return lines


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=int, default=10)
    parser.add_argument(
        "--balanced",
        action="store_true",
        help="gleich viele comparison- und bridge-Fragen statt der Splitverteilung",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--max-errors",
        type=int,
        default=0,
        dest="max_errors",
        help="hoechstens so viele Faelle je Block ausgeben, 0 = alle",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="optionale JSON-Datei mit Report und allen Einzelvorhersagen",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    samples = load_hotpotqa_samples(
        arguments.questions,
        balanced=arguments.balanced,
        seed=arguments.seed,
    )
    print(
        f"Starte {len(samples)} Fragen "
        f"(comparison {sum(1 for s in samples if s.gold_type == COMPARISON)}, "
        f"bridge {sum(1 for s in samples if s.gold_type == BRIDGE)})"
    )
    client = create_light_rag_chat_client()
    predictor = PromptQuestionTypePredictor(client)
    ontologyPredictor = PromptOntologyPathPrior(client=client, ontology=HEAVY_REFINED_ONTOLOGY)

    results = run_predictions(predictor,ontologyPredictor, samples, max_workers=arguments.workers)
    report = build_report(results)
    prior_report = build_prior_report(results)
    print()
    print(format_report(report))
    print()
    print(format_prior_report(prior_report))
    print()
    print(format_errors(results, limit=arguments.max_errors))

    if arguments.output:
        payload = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "questions": arguments.questions,
            "balanced": arguments.balanced,
            "seed": arguments.seed,
            "report": report.model_dump(),
            "prior_report": prior_report.model_dump(),
            "samples": [sample.model_dump() for sample in results],
        }
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\nGeschrieben: {arguments.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
