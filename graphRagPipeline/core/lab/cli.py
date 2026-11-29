from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m lab.cli",
        description="Prüfstand: Snapshots, Fragensets, Retrieval messen und vergleichen.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_snapshot_commands(subparsers)
    _add_evaluation_commands(subparsers)
    arguments = parser.parse_args(argv)
    return _COMMANDS[arguments.command](arguments)


def _add_snapshot_commands(subparsers) -> None:
    export = subparsers.add_parser(
        "export", help="Liest den LightRAG-Graphen aus Neo4j in einen Snapshot."
    )
    export.add_argument("--out", required=True, help="Zielverzeichnis")
    export.add_argument(
        "--dimensions", type=int,
        default=int(os.getenv("EMBEDDING_DIMENSIONS", "2560")),
        help="Embeddingdimension des Index (Default aus EMBEDDING_DIMENSIONS)",
    )
    export.add_argument("--page-size", type=int, default=500)
    export.add_argument(
        "--dtype", default="float32", choices=("float32", "float16"),
        help="float16 halbiert die Datei, wird beim Laden aber wieder "
             "hochgezogen - spart Platte, keinen Speicher",
    )
    export.add_argument(
        "--score-convention", default="neo4j", choices=("neo4j", "raw")
    )
    export.add_argument("--notes", default="")

    describe = subparsers.add_parser(
        "describe", help="Zeigt Manifest und Zaehlungen eines Snapshots."
    )
    describe.add_argument("snapshot")

    check = subparsers.add_parser(
        "check", help="Laedt einen Snapshot und misst eine Beispielsuche."
    )
    check.add_argument("snapshot")
    check.add_argument("--queries", type=int, default=10)

    synthetic = subparsers.add_parser(
        "synthetic", help="Schreibt den deterministischen Miniaturkorpus."
    )
    synthetic.add_argument("--out", required=True)
    synthetic.add_argument("--dimensions", type=int, default=64)

    derive = subparsers.add_parser(
        "derive",
        help="Leitet aus einem Snapshot einen zweiten mit veraendertem Graphen ab.",
    )
    derive.add_argument("snapshot")
    derive.add_argument("--out", required=True)
    derive.add_argument(
        "--merge-aliases", action="store_true",
        help="Entitaeten mit gleichem kanonischem Namen zusammenfassen",
    )
    derive.add_argument(
        "--min-mentions", type=int,
        help="Relationen unterhalb dieser Belegzahl verwerfen",
    )
    derive.add_argument(
        "--cap-entity-sources", type=int,
        help="Quellchunks je Entitaet auf diesen Wert kappen (FIFO)",
    )
    derive.add_argument("--notes", default="")


def _add_evaluation_commands(subparsers) -> None:
    questions = subparsers.add_parser(
        "questions", help="Fragensets bauen und pruefen."
    )
    questions.add_argument(
        "action", choices=("build", "describe"),
        help="build zieht ein neues Set aus HotpotQA, describe prueft ein vorhandenes",
    )
    questions.add_argument("--out", help="Zieldatei (build)")
    questions.add_argument("--path", help="Fragenset (describe)")
    questions.add_argument(
        "--corpus-questions", type=int, default=1000,
        help="K: Fragen, deren Absaetze den Korpus bilden",
    )
    questions.add_argument(
        "--eval-questions", type=int, default=150,
        help="N: tatsaechlich gestellte Fragen, stratifiziert nach type",
    )
    questions.add_argument("--seed", type=int, default=20260824)
    questions.add_argument("--name", default="")
    questions.add_argument("--notes", default="")
    questions.add_argument(
        "--snapshot", help="describe: gegen diesen Korpus auf Abdeckung pruefen"
    )

    record = subparsers.add_parser(
        "record",
        help="Zeichnet Fragevektoren und LLM-Ausgaben auf (braucht Netz).",
    )
    _add_run_arguments(record)

    evaluate = subparsers.add_parser(
        "eval", help="Misst die Zellen offline gegen das Fragenset."
    )
    _add_run_arguments(evaluate)
    evaluate.add_argument("--out", help="Verzeichnis fuer records.jsonl und summary.json")
    evaluate.add_argument("--json", action="store_true", help="nur JSON ausgeben")

    compare = subparsers.add_parser(
        "compare", help="Gepaarter Vergleich zweier Zellen aus einem Lauf."
    )
    compare.add_argument("--records", required=True, help="records.jsonl eines Laufs")
    compare.add_argument("--baseline", required=True, help="Name der Kontrollzelle")
    compare.add_argument(
        "--candidate", help="Name der Vergleichszelle; ohne Angabe alle anderen"
    )
    compare.add_argument(
        "--metric", default="recall", choices=("recall", "hit", "full", "mrr")
    )
    compare.add_argument("--resamples", type=int, default=10_000)
    compare.add_argument("--confidence", type=float, default=0.95)
    compare.add_argument("--json", action="store_true")


def _add_run_arguments(parser) -> None:
    parser.add_argument("--cells", required=True, help="Zellendatei (JSON)")
    parser.add_argument("--questions", required=True, help="Fragenset (JSON)")
    parser.add_argument(
        "--cache", required=True,
        help="Verzeichnis mit aufgezeichneten Fragevektoren und LLM-Ausgaben",
    )
    parser.add_argument(
        "--ks", default="2,3,5,10", help="Kommaliste der k-Werte"
    )
    parser.add_argument(
        "--score-convention", choices=("neo4j", "raw"),
        help="ueberschreibt die Konvention des Snapshots",
    )
    parser.add_argument(
        "--no-restrict", action="store_true",
        help="Fragen ohne vollstaendige Gold-Abdeckung nicht verwerfen",
    )


# ---- Snapshot-Kommandos ----------------------------------------------------


def _export(arguments) -> int:
    from db.DbConnection import getDbConnection

    from .export_neo4j import export_snapshot

    export_snapshot(
        getDbConnection(),
        arguments.out,
        embedding_dimensions=arguments.dimensions,
        page_size=arguments.page_size,
        vector_dtype=arguments.dtype,
        score_convention=arguments.score_convention,
        notes=arguments.notes,
    )
    return 0


def _describe(arguments) -> int:
    from .snapshot import load_snapshot

    print(json.dumps(load_snapshot(arguments.snapshot).describe(), indent=2,
                     ensure_ascii=False))
    return 0


def _check(arguments) -> int:
    """Ladezeit und Suchlatenz - die beiden Zahlen, die ueber den Loop entscheiden."""
    import numpy as np

    from .snapshot import load_snapshot
    from .storage import SnapshotLightRagStorage

    started = time.perf_counter()
    snapshot = load_snapshot(arguments.snapshot)
    load_seconds = time.perf_counter() - started
    storage = SnapshotLightRagStorage(snapshot)

    block = snapshot.vectors["chunk"]
    usable = np.flatnonzero(block.usable)
    if usable.size == 0:
        print("Snapshot enthaelt keine nutzbaren Chunkvektoren.", file=sys.stderr)
        return 1
    step = max(1, usable.size // arguments.queries)
    queries = [
        block.matrix[index].astype(float).tolist()
        for index in usable[::step][: arguments.queries]
    ]

    started = time.perf_counter()
    for query in queries:
        storage.search_relation_triples([query], top_k=200, min_score=0.0)
        storage.search_chunks_by_vector(query, top_k=200)
    search_seconds = (time.perf_counter() - started) / len(queries)

    print(json.dumps(
        {
            "snapshot": str(Path(arguments.snapshot)),
            "load_seconds": round(load_seconds, 3),
            "seconds_per_query": round(search_seconds, 4),
            **snapshot.describe(),
        },
        indent=2, ensure_ascii=False,
    ))
    return 0


def _synthetic(arguments) -> int:
    from .questions import Question, QuestionSet, save_question_set
    from .snapshot import save_snapshot
    from .synthetic import build_synthetic_snapshot

    snapshot, questions = build_synthetic_snapshot(dimensions=arguments.dimensions)
    target = save_snapshot(snapshot, arguments.out)
    question_set = QuestionSet(
        name="synthetic",
        source="lab/synthetic.py",
        corpus_questions=len(snapshot.documents),
        seed=0,
        notes="Miniaturset zum Miniaturkorpus - kein Ersatz fuer HotpotQA.",
        questions=[
            Question(
                id=f"synthetic-{index}",
                question=item.question,
                answer=item.answer,
                gold_titles=list(item.gold_titles),
                type=item.type,
                source_index=index,
            )
            for index, item in enumerate(questions)
        ],
    )
    save_question_set(question_set, target / "questions.json")
    print(f"{target} ({len(question_set)} Fragen)")
    return 0


# ---- Evaluations-Kommandos -------------------------------------------------


def _derive(arguments) -> int:
    """Der Indexierungsvergleich ohne Neuindexierung.

    Deckt alles ab, was nachtraeglich auf dem Graphen operiert. Ein anderer
    Extraktionsprompt oder ein anderes Chunking gehoert nicht dazu - das
    braucht einen echten Lauf.
    """
    from .snapshot import load_snapshot, save_snapshot
    from .transform import (
        cap_entity_sources,
        drop_weak_relations,
        merge_alias_entities,
        transform_snapshot,
    )

    snapshot = load_snapshot(arguments.snapshot)
    steps: list[str] = []
    if arguments.merge_aliases:
        snapshot = merge_alias_entities(snapshot)
        steps.append("merge-aliases")
    entities = (
        cap_entity_sources(arguments.cap_entity_sources)
        if arguments.cap_entity_sources
        else None
    )
    relations = (
        drop_weak_relations(arguments.min_mentions)
        if arguments.min_mentions
        else None
    )
    if entities or relations:
        snapshot = transform_snapshot(
            snapshot, entities=entities, relations=relations
        )
        if entities:
            steps.append(f"cap-entity-sources={arguments.cap_entity_sources}")
        if relations:
            steps.append(f"min-mentions={arguments.min_mentions}")
    if not steps:
        print("keine Ableitung angegeben - nichts zu tun", file=sys.stderr)
        return 2

    snapshot.manifest.notes = arguments.notes or ", ".join(steps)
    save_snapshot(snapshot, arguments.out)
    print(json.dumps(snapshot.describe(), indent=2, ensure_ascii=False))
    return 0


def _questions(arguments) -> int:
    from .questions import (
        build_hotpotqa_question_set,
        load_question_set,
        restrict_to_snapshot,
        save_question_set,
    )

    if arguments.action == "build":
        if not arguments.out:
            print("--out fehlt", file=sys.stderr)
            return 2
        name = arguments.name or (
            f"hotpot_k{arguments.corpus_questions}_n{arguments.eval_questions}"
        )
        question_set = build_hotpotqa_question_set(
            name=name,
            corpus_questions=arguments.corpus_questions,
            eval_questions=arguments.eval_questions,
            seed=arguments.seed,
            notes=arguments.notes,
        )
        save_question_set(question_set, arguments.out)
        print(json.dumps(question_set.describe(), indent=2, ensure_ascii=False))
        return 0

    if not arguments.path:
        print("--path fehlt", file=sys.stderr)
        return 2
    question_set = load_question_set(arguments.path)
    payload = question_set.describe()
    if arguments.snapshot:
        from .snapshot import load_snapshot

        report = restrict_to_snapshot(question_set, load_snapshot(arguments.snapshot))
        payload["coverage"] = report.summary()
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _record(arguments) -> int:
    """Der einzige Schritt, der Netz braucht - danach laeuft alles offline."""
    from .cells import load_cells
    from .questions import load_question_set
    from .runner import open_recording_services, run_cells, save_cache

    cells = load_cells(arguments.cells)
    question_set = load_question_set(arguments.questions)
    embedder, analyzer, extractor, store, records = open_recording_services(
        arguments.cache, cells
    )
    run_cells(
        cells, question_set,
        cache_dir=arguments.cache,
        ks=_parse_ks(arguments.ks),
        embedder=embedder,
        query_analyzer=analyzer,
        entity_extractor=extractor,
        score_convention=arguments.score_convention,
        restrict=not arguments.no_restrict,
    )
    save_cache(arguments.cache, store, records)
    print(
        f"aufgezeichnet: {embedder.recorded} Fragevektoren "
        f"({embedder.reused} wiederverwendet), {len(records)} LLM-Ausgaben "
        f"-> {arguments.cache}"
    )
    return 0


def _eval(arguments) -> int:
    from .cells import load_cells
    from .evaluation import summarize
    from .questions import load_question_set
    from .runner import records_by_cell, run_cells, save_records, save_summary

    cells = load_cells(arguments.cells)
    question_set = load_question_set(arguments.questions)
    quiet = arguments.json
    records = run_cells(
        cells, question_set,
        cache_dir=arguments.cache,
        ks=_parse_ks(arguments.ks),
        score_convention=arguments.score_convention,
        restrict=not arguments.no_restrict,
        progress=(lambda message: None) if quiet else print,
    )
    summaries = [
        summarize(items, cell) for cell, items in records_by_cell(records).items()
    ]
    if arguments.out:
        save_records(records, Path(arguments.out) / "records.jsonl")
        save_summary(summaries, Path(arguments.out) / "summary.json")

    if quiet:
        print(json.dumps(
            [summary.model_dump() for summary in summaries],
            indent=2, ensure_ascii=False,
        ))
    else:
        _print_summaries(summaries)
        if arguments.out:
            print(f"\n-> {arguments.out}/records.jsonl, {arguments.out}/summary.json")
    return 0


def _compare(arguments) -> int:
    from .runner import load_records, records_by_cell
    from .statistics import compare_cells

    grouped = records_by_cell(load_records(arguments.records))
    if arguments.baseline not in grouped:
        print(
            f"Zelle {arguments.baseline!r} nicht im Lauf. Vorhanden: "
            f"{sorted(grouped)}",
            file=sys.stderr,
        )
        return 2
    candidates = (
        [arguments.candidate]
        if arguments.candidate
        else [name for name in sorted(grouped) if name != arguments.baseline]
    )

    reports = []
    for candidate in candidates:
        if candidate not in grouped:
            print(f"Zelle {candidate!r} nicht im Lauf.", file=sys.stderr)
            return 2
        reports.append(
            compare_cells(
                grouped[arguments.baseline], grouped[candidate],
                metric=arguments.metric,
                resamples=arguments.resamples,
                confidence=arguments.confidence,
            )
        )

    if arguments.json:
        print(json.dumps(
            [report.model_dump() for report in reports], indent=2, ensure_ascii=False
        ))
        return 0

    for report in reports:
        print(f"\n{report.baseline}  ->  {report.candidate}")
        print("-" * 78)
        for line in report.lines():
            print("  " + line)
        for k, reason in report.skipped.items():
            print(f"  k={k}: {reason}")
    return 0


def _print_summaries(summaries) -> None:
    for summary in summaries:
        print(f"\n{summary.cell}")
        print("-" * 78)
        print(
            f"  {'k':>3}  {'recall':>7}  {'hit':>7}  {'full':>7}  {'mrr':>7}  "
            f"{'nullgold':>8}  {'n':>4}  {'ms':>6}"
        )
        for k, metrics in sorted(summary.by_k.items()):
            print(
                f"  {k:>3}  {metrics.recall:>7.4f}  {metrics.hit:>7.4f}  "
                f"{metrics.full:>7.4f}  {metrics.mrr:>7.4f}  "
                f"{metrics.zero_gold_rate:>8.4f}  {metrics.questions:>4}  "
                f"{metrics.mean_duration_seconds * 1000:>6.1f}"
            )
        for k, by_type in sorted(summary.by_k_and_type.items()):
            if len(by_type) < 2:
                continue
            parts = ", ".join(
                f"{name}={item.recall:.4f} (n={item.questions})"
                for name, item in sorted(by_type.items())
            )
            print(f"    k={k} nach type: {parts}")


def _parse_ks(raw: str) -> list[int]:
    values = [int(item) for item in str(raw).split(",") if item.strip()]
    if not values:
        raise ValueError("--ks needs at least one value")
    return values


_COMMANDS = {
    "export": _export,
    "describe": _describe,
    "check": _check,
    "synthetic": _synthetic,
    "derive": _derive,
    "questions": _questions,
    "record": _record,
    "eval": _eval,
    "compare": _compare,
}


if __name__ == "__main__":
    raise SystemExit(main())
