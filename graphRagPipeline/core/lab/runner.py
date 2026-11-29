from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable, Iterable

from .cells import Cell, build_retriever
from .evaluation import RetrievalRecord
from .factories import open_snapshot
from .questions import Question, QuestionSet, restrict_to_snapshot
from .recording import (
    JsonRecordStore,
    ReplayEmbedder,
    ReplayEntityExtractor,
    ReplayQueryAnalyzer,
    TextVectorStore,
)
from .snapshot import load_snapshot


DEFAULT_KS = (2, 3, 5, 10)


def run_cells(
    cells: list[Cell],
    question_set: QuestionSet,
    *,
    cache_dir: str | Path,
    ks: Iterable[int] = DEFAULT_KS,
    embedder=None,
    query_analyzer=None,
    entity_extractor=None,
    score_convention: str | None = None,
    restrict: bool = True,
    progress: Callable[[str], None] = print,
) -> list[RetrievalRecord]:
    """Faehrt jede Zelle ueber jedes k des Fragensets.

    Zellen werden nach Snapshot gruppiert. Das ist keine Kosmetik: der
    PPR-Graph wird prozessweit gecacht und beim Oeffnen eines Snapshots
    verworfen - ein Wechsel je Zelle wuerde ihn bei jedem Wechsel neu bauen.

    Je k wird eigens abgefragt statt einmal mit dem groessten k und
    anschliessendem Abschneiden. Mit aktivem Reranker waere das Abschneiden
    schlicht falsch, und ohne ihn kostet der ehrliche Weg bei 25-50 ms je
    Anfrage nichts, was das Sparen wert waere.
    """
    ks = sorted({int(item) for item in ks})
    if not ks:
        raise ValueError("at least one k is required")

    store = TextVectorStore.load_or_empty(cache_dir)
    records_store = JsonRecordStore.load_or_empty(cache_dir)
    embedder = embedder or ReplayEmbedder(store)
    query_analyzer = query_analyzer or ReplayQueryAnalyzer(records_store)
    entity_extractor = entity_extractor or ReplayEntityExtractor(records_store)

    records: list[RetrievalRecord] = []
    for snapshot_path, group in _grouped_by_snapshot(cells).items():
        snapshot = load_snapshot(snapshot_path)
        backend = open_snapshot(snapshot, score_convention=score_convention)
        questions = _questions_for(question_set, snapshot, restrict, progress)
        progress(
            f"[{snapshot_path}] {len(group)} Zelle(n), {len(questions)} Fragen, "
            f"k={ks}"
        )
        for cell in group:
            retriever = build_retriever(
                cell, backend, embedder,
                query_analyzer=query_analyzer,
                entity_extractor=entity_extractor,
            )
            started = time.perf_counter()
            cell_records = [
                _run_question(retriever, cell, question, k)
                for question in questions
                for k in ks
            ]
            records.extend(cell_records)
            failures = sum(1 for item in cell_records if item.error)
            progress(
                f"  {cell.name}: {len(cell_records)} Messungen in "
                f"{time.perf_counter() - started:.1f}s"
                + (f", {failures} Fehler" if failures else "")
            )
    return records


def _run_question(
    retriever, cell: Cell, question: Question, k: int
) -> RetrievalRecord:
    started = time.perf_counter()
    try:
        result = retriever.retrieve(
            question=question.question, top_k_chunks=k, **cell.retrieve
        )
        titles = retrieved_titles(result)
        error = None
    except Exception as failure:
        # Eine gescheiterte Frage darf den Lauf nicht kippen, muss aber
        # sichtbar bleiben - sie zaehlt in der Zusammenfassung als Fehler und
        # nicht als Recall 0.
        titles = []
        error = f"{type(failure).__name__}: {failure}"
    return RetrievalRecord(
        cell=cell.name,
        question_id=question.id,
        question=question.question,
        type=question.type,
        level=question.level,
        k=k,
        gold_titles=list(question.gold_titles),
        retrieved_titles=titles,
        duration_seconds=time.perf_counter() - started,
        error=error,
    )


def retrieved_titles(result) -> list[str]:
    """Zieht die Dokumenttitel in Rangfolge aus einem Retrieval-Ergebnis.

    Alle Backends geben `chunks` als Liste von Wrappern mit `.chunk` zurueck;
    der Titel steht dort in `document_name`. Bewusst ohne Deduplizierung -
    die Metriken deduplizieren selbst, und die Rohreihenfolge bleibt fuer eine
    spaetere Nachrechnung erhalten.
    """
    titles: list[str] = []
    for item in getattr(result, "chunks", []) or []:
        chunk = getattr(item, "chunk", item)
        name = getattr(chunk, "document_name", None) or getattr(
            chunk, "document_id", None
        )
        if name:
            titles.append(str(name))
    return titles


def _questions_for(
    question_set: QuestionSet, snapshot, restrict: bool, progress
) -> list[Question]:
    if not restrict:
        return list(question_set.questions)
    report = restrict_to_snapshot(question_set, snapshot)
    if report.dropped:
        progress(
            f"  {len(report.dropped)} von "
            f"{len(report.dropped) + len(report.kept)} Fragen verworfen: "
            "Gold-Titel fehlen im Korpus "
            f"({report.dropped_share:.1%})"
        )
    if not report.kept.questions:
        raise ValueError(
            "no question of this set is fully covered by the snapshot - the "
            "question set and the corpus do not belong together"
        )
    return list(report.kept.questions)


def _grouped_by_snapshot(cells: list[Cell]) -> dict[str, list[Cell]]:
    grouped: dict[str, list[Cell]] = defaultdict(list)
    for cell in cells:
        grouped[cell.snapshot].append(cell)
    return dict(grouped)


def save_records(records: list[RetrievalRecord], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(record.model_dump_json() + "\n")
    return target


def load_records(path: str | Path) -> list[RetrievalRecord]:
    records = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(RetrievalRecord.model_validate_json(line))
    return records


def records_by_cell(
    records: list[RetrievalRecord],
) -> dict[str, list[RetrievalRecord]]:
    grouped: dict[str, list[RetrievalRecord]] = defaultdict(list)
    for record in records:
        grouped[record.cell].append(record)
    return dict(grouped)


def save_summary(summaries: list, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(
            [summary.model_dump() for summary in summaries],
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return target


def open_recording_services(cache_dir: str | Path, cells: list[Cell]):
    """Baut die aufzeichnenden Huellen um die echten Dienste.

    Nur was die Zellen tatsaechlich brauchen wird angelegt - eine reine
    HippoRAG-2-Aufzeichnung soll keinen Chat-Client konstruieren und damit
    keine LLM-Konfiguration verlangen.
    """
    from utils.embedding import getRemoteEmbedder

    from .recording import (
        RecordingEmbedder,
        RecordingEntityExtractor,
        RecordingQueryAnalyzer,
    )

    store = TextVectorStore.load_or_empty(cache_dir)
    records_store = JsonRecordStore.load_or_empty(cache_dir)
    needs = {need for cell in cells for need in cell.needs}

    embedder = RecordingEmbedder(store, getRemoteEmbedder())
    analyzer = None
    extractor = None
    if "keywords" in needs:
        from lightRag.llm import create_light_rag_chat_client
        from lightRag.query_analysis import PromptQueryAnalyzer

        analyzer = RecordingQueryAnalyzer(
            records_store, PromptQueryAnalyzer(create_light_rag_chat_client())
        )
    if "question_entities" in needs:
        from lightRag.llm import create_light_rag_chat_client
        from qasaRetrieval.question_entities import PromptQuestionEntityExtractor

        extractor = RecordingEntityExtractor(
            records_store,
            PromptQuestionEntityExtractor(create_light_rag_chat_client()),
        )
    return embedder, analyzer, extractor, store, records_store


def save_cache(cache_dir: str | Path, store: TextVectorStore, records_store) -> Path:
    store.save(cache_dir)
    records_store.save(cache_dir)
    return Path(cache_dir)
