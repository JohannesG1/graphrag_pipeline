from __future__ import annotations

from pydantic import BaseModel, Field

import numpy as np

from .evaluation import RetrievalRecord


DEFAULT_RESAMPLES = 10_000
DEFAULT_CONFIDENCE = 0.95


class PairedComparison(BaseModel):
    """Der gepaarte Vergleich zweier Zellen auf demselben Fragenset.

    Gepaart, nicht unabhaengig: beide Zellen beantworten dieselben Fragen, und
    ein Grossteil davon gleich. Die Varianz zwischen den Fragen ist damit kein
    Rauschen mehr, sondern faellt heraus - deshalb entscheidet ein
    150-Fragen-Set gepaarte Unterschiede ab ~0,04, waehrend ein unabhaengiger
    Vergleich dafuer ein Vielfaches braeuchte.
    """

    metric: str
    k: int
    baseline: str
    candidate: str
    questions: int
    baseline_mean: float
    candidate_mean: float
    delta: float
    ci_low: float
    ci_high: float
    confidence: float
    wins: int
    losses: int
    ties: int
    resamples: int

    @property
    def significant(self) -> bool:
        """Schliesst das Intervall die Null aus?"""
        return self.ci_low > 0.0 or self.ci_high < 0.0

    def verdict(self) -> str:
        if not self.significant:
            return "kein belegter Unterschied"
        return "besser" if self.delta > 0 else "schlechter"

    def line(self) -> str:
        return (
            f"k={self.k:<3} {self.metric:<7} "
            f"{self.baseline_mean:.4f} -> {self.candidate_mean:.4f}  "
            f"Delta {self.delta:+.4f} "
            f"[{self.ci_low:+.4f}, {self.ci_high:+.4f}]  "
            f"W/L/T {self.wins}/{self.losses}/{self.ties}  "
            f"{self.verdict()}"
        )


class ComparisonReport(BaseModel):
    baseline: str
    candidate: str
    metric: str
    comparisons: list[PairedComparison] = Field(default_factory=list)
    skipped: dict[str, str] = Field(default_factory=dict)

    def lines(self) -> list[str]:
        return [item.line() for item in self.comparisons]


def paired_bootstrap(
    baseline_values: list[float],
    candidate_values: list[float],
    *,
    resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = 20260828,
) -> tuple[float, float, float]:
    """Mittleres Delta samt Perzentil-Intervall ueber gepaarte Differenzen.

    Bootstrap statt t-Test, weil die frageweisen Deltas alles andere als
    normalverteilt sind: bei Recall@2 mit zwei Gold-Titeln nehmen sie fast nur
    die Werte -0,5, 0 und +0,5 an, mit einer sehr hohen Masse auf der Null.
    """
    if len(baseline_values) != len(candidate_values):
        raise ValueError("paired comparison needs the same questions on both sides")
    if not baseline_values:
        return 0.0, 0.0, 0.0
    deltas = np.asarray(candidate_values, dtype=float) - np.asarray(
        baseline_values, dtype=float
    )
    observed = float(deltas.mean())
    if resamples < 1 or deltas.size < 2:
        return observed, observed, observed

    generator = np.random.default_rng(seed)
    indices = generator.integers(0, deltas.size, size=(resamples, deltas.size))
    means = deltas[indices].mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [tail, 1.0 - tail])
    return observed, float(low), float(high)


def compare_cells(
    baseline_records: list[RetrievalRecord],
    candidate_records: list[RetrievalRecord],
    *,
    metric: str = "recall",
    resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = 20260828,
) -> ComparisonReport:
    """Vergleicht zwei Zellen je k auf den Fragen, die beide beantwortet haben."""
    baseline_name = baseline_records[0].cell if baseline_records else "baseline"
    candidate_name = candidate_records[0].cell if candidate_records else "candidate"
    report = ComparisonReport(
        baseline=baseline_name, candidate=candidate_name, metric=metric
    )

    baseline_index = _index(baseline_records)
    candidate_index = _index(candidate_records)
    for k in sorted(set(baseline_index) & set(candidate_index)):
        shared = sorted(set(baseline_index[k]) & set(candidate_index[k]))
        if not shared:
            report.skipped[str(k)] = "keine gemeinsam beantworteten Fragen"
            continue
        baseline_values = [
            baseline_index[k][question_id].metrics()[metric] for question_id in shared
        ]
        candidate_values = [
            candidate_index[k][question_id].metrics()[metric] for question_id in shared
        ]
        delta, low, high = paired_bootstrap(
            baseline_values, candidate_values,
            resamples=resamples, confidence=confidence, seed=seed,
        )
        wins = sum(
            1 for left, right in zip(baseline_values, candidate_values) if right > left
        )
        losses = sum(
            1 for left, right in zip(baseline_values, candidate_values) if right < left
        )
        report.comparisons.append(
            PairedComparison(
                metric=metric,
                k=k,
                baseline=baseline_name,
                candidate=candidate_name,
                questions=len(shared),
                baseline_mean=float(np.mean(baseline_values)),
                candidate_mean=float(np.mean(candidate_values)),
                delta=delta,
                ci_low=low,
                ci_high=high,
                confidence=confidence,
                wins=wins,
                losses=losses,
                ties=len(shared) - wins - losses,
                resamples=resamples,
            )
        )
    return report


def detectable_delta(
    baseline_records: list[RetrievalRecord],
    candidate_records: list[RetrievalRecord],
    *,
    metric: str = "recall",
) -> dict[int, float]:
    """Halbe Intervallbreite je k - was das Set ueberhaupt aufloesen kann.

    Nuetzlich vor einem Sweep: liegt der erwartete Effekt darunter, ist die
    Antwort des Prüfstands "kein belegter Unterschied", egal wie oft man ihn
    laufen laesst. Dann fuehrt nur ein groesseres N oder der Vollauf weiter.
    """
    report = compare_cells(
        baseline_records, candidate_records, metric=metric
    )
    return {
        item.k: (item.ci_high - item.ci_low) / 2.0 for item in report.comparisons
    }


def _index(
    records: list[RetrievalRecord],
) -> dict[int, dict[str, RetrievalRecord]]:
    index: dict[int, dict[str, RetrievalRecord]] = {}
    for record in records:
        if record.error is not None:
            continue
        index.setdefault(record.k, {})[record.question_id] = record
    return index
