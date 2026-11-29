"""Kommandozeile der Ontologie-Lernpipeline.

Fuer lange Laeufe die richtige Bedienung: `run` startet, `resume` nimmt nach
einem Abbruch dieselbe Lauf-ID wieder auf, ohne fertige Chunks zu wiederholen.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pipeline.export_core import render_module, build_terms, statistics
from pipeline.models import ModuleOntology, ValidationReport
from pipeline.profiles import PROFILES, get_profile
from pipeline.run import RUNS_ROOT, Run, create_run, execute, list_runs, plan
from pipeline.validate import summarize


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ontologyLearning", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    start = sub.add_parser("run", help="Neuen Lauf anlegen und ausfuehren")
    start.add_argument("documents", nargs="+", help="Dateien oder Verzeichnisse")
    start.add_argument("--name", required=True, help="Name der Modulontologie")
    start.add_argument("--profile", default="erp_manual", choices=sorted(PROFILES))
    start.add_argument("--min-support", type=int, default=1)
    start.add_argument("--max-relation-chunks", type=int, default=None)
    start.add_argument("--chunk-size", type=int, default=700)
    start.add_argument("--workers", type=int, default=8, help="Parallele LLM-Aufrufe")
    start.add_argument("--reasoner", action="store_true", help="HermiT ueber owlready2 zuschalten")

    again = sub.add_parser("resume", help="Abgebrochenen Lauf fortsetzen")
    again.add_argument("run_id")
    again.add_argument("--max-relation-chunks", type=int, default=None)
    again.add_argument("--workers", type=int, default=8)
    again.add_argument("--reasoner", action="store_true")

    estimate = sub.add_parser("plan", help="Umfang und Aufrufzahl schaetzen, ohne LLM")
    estimate.add_argument("documents", nargs="+")
    estimate.add_argument("--chunk-size", type=int, default=700)
    estimate.add_argument("--workers", type=int, default=8)
    estimate.add_argument("--seconds-per-call", type=float, default=3.0)

    sub.add_parser("list", help="Vorhandene Laeufe auflisten")

    show = sub.add_parser("show", help="Ergebnis eines Laufs zusammenfassen")
    show.add_argument("run_id")

    export = sub.add_parser("export-core", help="Lauf als HardcodedOntology fuer den Core schreiben")
    export.add_argument("run_id")
    export.add_argument("--out", type=Path, default=None, help="Zieldatei; Vorgabe: <lauf>/learned_ontology.py")
    export.add_argument("--name", default=None)
    export.add_argument("--version", default="1.0.0")

    args = parser.parse_args(argv)

    if args.command == "run":
        run = create_run(args.name, args.profile, [str(Path(item)) for item in args.documents])
        print(f"Lauf {run.directory.name}")
        report = execute(
            run,
            min_support=args.min_support,
            max_relation_chunks=args.max_relation_chunks,
            run_reasoner=args.reasoner,
            chunk_size=args.chunk_size,
            workers=args.workers,
            progress=_print_progress,
        )
        print(summarize(report))
        print(run.path("ontology.ttl"))
        return 0 if report.ok else 1

    if args.command == "resume":
        run = Run(RUNS_ROOT / args.run_id)
        if not run.manifest_path.exists():
            print(f"Kein Lauf '{args.run_id}' unter {RUNS_ROOT}", file=sys.stderr)
            return 2
        report = execute(
            run,
            max_relation_chunks=args.max_relation_chunks,
            run_reasoner=args.reasoner,
            workers=args.workers,
            progress=_print_progress,
        )
        print(summarize(report))
        return 0 if report.ok else 1

    if args.command == "plan":
        report = plan(
            [str(Path(item)) for item in args.documents],
            chunk_size=args.chunk_size,
            workers=args.workers,
            seconds_per_call=args.seconds_per_call,
        )
        print(f"Dokumente:            {report['documents']}")
        print(f"Abschnitte:           {report['sections']}")
        print(f"Chunks:               {report['chunks']}")
        print(f"Woerter:              {report['words']}")
        print(f"davon kuerzer als --chunk-size: {report['chunks_below_size']}")
        print(f"LLM-Aufrufe Stufe 2:  {report['extraction_calls']}")
        print(
            f"Dauer bei {report['seconds_per_call']} s/Aufruf: "
            f"{report['hours_sequential']:.1f} h seriell, "
            f"{report['hours_parallel']:.1f} h mit {args.workers} Workern (Annahme, keine Messung)"
        )
        return 0

    if args.command == "list":
        for manifest in list_runs():
            done = sum(1 for state in manifest.stages.values() if state.done)
            flag = "fertig" if manifest.finished else f"{done}/{len(manifest.stages)} Stufen"
            print(f"{manifest.run_id}\t{manifest.profile}\t{flag}\t{manifest.name}")
        return 0

    if args.command == "show":
        run = Run(RUNS_ROOT / args.run_id)
        report_path = run.path("validation.json")
        if not report_path.exists():
            print("Noch keine Validierung vorhanden", file=sys.stderr)
            return 2
        report = ValidationReport.model_validate(json.loads(report_path.read_text(encoding="utf-8")))
        print(summarize(report))
        for finding in report.findings:
            subjects = f" [{', '.join(finding.subjects[:5])}]" if finding.subjects else ""
            print(f"  {finding.severity:8} {finding.code:24} {finding.message}{subjects}")
        return 0

    if args.command == "export-core":
        run = Run(RUNS_ROOT / args.run_id)
        source = run.path("ontology.json")
        if not source.exists():
            print("Lauf hat noch keine ontology.json", file=sys.stderr)
            return 2
        ontology = ModuleOntology.model_validate_json(source.read_text(encoding="utf-8"))
        profile = get_profile(ontology.profile)
        target = args.out or run.path("learned_ontology.py")
        target.write_text(
            render_module(
                ontology,
                profile,
                name=args.name or f"learned_{profile.name}",
                version=args.version,
                run_id=args.run_id,
            ),
            encoding="utf-8",
        )
        classes, relations = build_terms(ontology, profile)
        numbers = statistics(classes, relations)
        print(target)
        print(
            f"{numbers['classes']} Klassen, {numbers['relations']} Relationen, "
            f"Tiefe {numbers['max_depth']}, {numbers['connected_class_pairs']} verbundene Klassenpaare"
        )
        return 0

    return 2


def _print_progress(stage: str, message: str) -> None:
    print(f"[{stage}] {message}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
