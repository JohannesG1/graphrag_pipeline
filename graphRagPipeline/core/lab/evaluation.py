from __future__ import annotations

from collections import defaultdict

from pydantic import BaseModel, Field


METRICS = ("recall", "hit", "full", "mrr")


class RetrievalRecord(BaseModel):
    """Das Ergebnis einer Frage in einer Zelle bei einem k.

    Enthaelt die geholten Titel und nicht nur die Kennzahl: damit lassen sich
    Metriken spaeter nachrechnen, ohne den Lauf zu wiederholen, und ein
    auffaelliger Fall ist direkt nachlesbar.
    """

    cell: str
    question_id: str
    question: str
    type: str = ""
    level: str = ""
    k: int
    gold_titles: list[str] = Field(default_factory=list)
    retrieved_titles: list[str] = Field(default_factory=list)
    duration_seconds: float = 0.0
    error: str | None = None

    @property
    def found(self) -> int:
        return len(set(self.gold_titles) & set(self.retrieved_titles))

    def metrics(self) -> dict[str, float]:
        return {
            "recall": retrieval_recall(self.gold_titles, self.retrieved_titles),
            "hit": 1.0 if self.found else 0.0,
            "full": (
                1.0
                if self.gold_titles and self.found == len(set(self.gold_titles))
                else 0.0
            ),
            "mrr": reciprocal_rank(self.gold_titles, self.retrieved_titles),
        }


def retrieval_recall(gold_titles, retrieved_titles) -> float:
    """Wortgleich mit `bench/graph_rag/KgEval.compute_retrieval_recall`.

    Bewusst dieselbe Formel wie im bestehenden Benchmark - waere sie hier
    anders definiert, waeren Prüfstandzahlen und Vollauf nicht mehr auf
    derselben Skala und der Prüfstand koennte nicht als Vorfilter dienen.
    """
    unique_gold = list(dict.fromkeys(gold_titles))
    unique_retrieved = list(dict.fromkeys(retrieved_titles))
    if not unique_gold:
        return 0.0
    found = set(unique_gold) & set(unique_retrieved)
    return len(found) / len(unique_gold)


def reciprocal_rank(gold_titles, retrieved_titles) -> float:
    """Kehrwert des Rangs des ersten Gold-Titels.

    Recall sagt, *ob* die Gold-Passage im Fenster liegt; MRR sagt, *wie weit
    oben*. Eine Aenderung, die nur umsortiert, ist an Recall@k unsichtbar und
    an MRR sofort erkennbar - genau der Unterschied zwischen "fehlt im
    Kandidatenpool" und "nur falsch sortiert".
    """
    gold = set(gold_titles)
    if not gold:
        return 0.0
    for rank, title in enumerate(dict.fromkeys(retrieved_titles), start=1):
        if title in gold:
            return 1.0 / rank
    return 0.0


class MetricSummary(BaseModel):
    questions: int = 0
    errors: int = 0
    recall: float = 0.0
    hit: float = 0.0
    full: float = 0.0
    mrr: float = 0.0
    zero_gold_rate: float = 0.0
    mean_duration_seconds: float = 0.0


class CellSummary(BaseModel):
    cell: str
    by_k: dict[int, MetricSummary] = Field(default_factory=dict)
    by_k_and_type: dict[int, dict[str, MetricSummary]] = Field(
        default_factory=dict
    )

    def table(self) -> list[dict]:
        return [
            {"k": k, **summary.model_dump()}
            for k, summary in sorted(self.by_k.items())
        ]


def summarize(records: list[RetrievalRecord], cell: str = "") -> CellSummary:
    """Fasst Records nach k und zusaetzlich nach Fragetyp zusammen.

    Die Aufschluesselung nach `type` ist kein Beiwerk: der comparison-Einbruch
    bei k=2 (0,889 dicht gegen 0,503 mit HippoRAG 2) war im Gesamtmittel nicht
    zu sehen und ist erst getrennt nach Typ aufgefallen.
    """
    name = cell or (records[0].cell if records else "")
    by_k: dict[int, list[RetrievalRecord]] = defaultdict(list)
    for record in records:
        by_k[record.k].append(record)

    summary = CellSummary(cell=name)
    for k, group in sorted(by_k.items()):
        summary.by_k[k] = _summarize_group(group)
        by_type: dict[str, list[RetrievalRecord]] = defaultdict(list)
        for record in group:
            by_type[record.type or "?"].append(record)
        summary.by_k_and_type[k] = {
            question_type: _summarize_group(items)
            for question_type, items in sorted(by_type.items())
        }
    return summary


def _summarize_group(records: list[RetrievalRecord]) -> MetricSummary:
    scored = [record for record in records if record.error is None]
    errors = len(records) - len(scored)
    if not scored:
        return MetricSummary(questions=0, errors=errors)
    metrics = [record.metrics() for record in scored]
    return MetricSummary(
        questions=len(scored),
        errors=errors,
        recall=_mean(item["recall"] for item in metrics),
        hit=_mean(item["hit"] for item in metrics),
        full=_mean(item["full"] for item in metrics),
        mrr=_mean(item["mrr"] for item in metrics),
        zero_gold_rate=_mean(
            1.0 if record.found == 0 else 0.0 for record in scored
        ),
        mean_duration_seconds=_mean(
            record.duration_seconds for record in scored
        ),
    )


def _mean(values) -> float:
    items = list(values)
    return sum(items) / len(items) if items else 0.0
