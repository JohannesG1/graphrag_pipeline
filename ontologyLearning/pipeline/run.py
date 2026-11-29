"""Orchestrierung mit Wiederaufnahme.

Ein Lauf ueber ein Handbuchmodul dauert Stunden und bricht irgendwann ab. Darum
schreibt jede Stufe ihr Ergebnis sofort in den Lauf-Ordner, und Stufe 1 schreibt
je Chunk eine Zeile: nach einem Abbruch werden nur die fehlenden Chunks
nachgeholt, nicht der ganze Korpus.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

from . import extract, relations, taxonomy
from .consolidate import consolidate
from .ingestion import load_path
from .llmio import ChatClient, active_model_name, get_chat_client
from .models import (
    Chunk,
    ModuleOntology,
    OntologyClass,
    PropertyCandidate,
    RunManifest,
    StageState,
    TaxonomyEdge,
    TermMention,
    ValidationReport,
)
from .profiles import Profile, get_profile
from .serialize import to_turtle
from .validate import validate

RUNS_ROOT = Path(__file__).resolve().parent.parent / "runs"

STAGES = ("chunks", "terms", "classes", "taxonomy", "relations", "serialize", "validate")

Progress = Callable[[str, str], None]


def _noop(stage: str, message: str) -> None:
    return None


class Run:
    """Ein Lauf-Ordner samt Manifest; alle Pfade haengen hier."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)

    @property
    def manifest_path(self) -> Path:
        return self.directory / "manifest.json"

    def path(self, name: str) -> Path:
        return self.directory / name

    def load_manifest(self) -> RunManifest:
        return RunManifest.model_validate_json(self.manifest_path.read_text(encoding="utf-8"))

    def save_manifest(self, manifest: RunManifest) -> None:
        self.manifest_path.write_text(
            manifest.model_dump_json(indent=2), encoding="utf-8"
        )


def create_run(
    name: str,
    profile_name: str,
    documents: Sequence[str],
    *,
    runs_root: Path | None = None,
) -> Run:
    profile = get_profile(profile_name)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    slug = "".join(char if char.isalnum() else "-" for char in name).strip("-").lower()[:40]
    run_id = f"{stamp}_{slug or 'lauf'}"
    run = Run((runs_root or RUNS_ROOT) / run_id)
    run.save_manifest(
        RunManifest(
            run_id=run_id,
            name=name,
            profile=profile.name,
            base_iri=profile.base_iri,
            created_at=datetime.now(timezone.utc).isoformat(),
            documents=list(documents),
            stages={stage: StageState(name=stage) for stage in STAGES},
            llm_model=active_model_name(),
        )
    )
    return run


def execute(
    run: Run,
    *,
    client: ChatClient | None = None,
    min_support: int = 1,
    max_relation_chunks: int | None = None,
    run_reasoner: bool = False,
    chunk_size: int = 700,
    workers: int = 8,
    progress: Progress = _noop,
) -> ValidationReport:
    """Alle Stufen der Reihe nach; bereits erledigte werden uebersprungen."""
    manifest = run.load_manifest()
    profile = get_profile(manifest.profile)
    chat = client if client is not None else get_chat_client()

    chunks = _stage_chunks(run, manifest, chunk_size=chunk_size, progress=progress)
    mentions = _stage_terms(
        run, manifest, chunks, profile, chat, workers=workers, progress=progress
    )
    classes = _stage_classes(
        run, manifest, mentions, profile, chat, min_support=min_support, progress=progress
    )
    edges = _stage_taxonomy(run, manifest, classes, profile, chat, progress=progress)
    properties = _stage_relations(
        run,
        manifest,
        chunks,
        mentions,
        classes,
        profile,
        chat,
        max_chunks=max_relation_chunks,
        workers=workers,
        progress=progress,
    )

    ontology = ModuleOntology(
        name=manifest.name,
        profile=profile.name,
        base_iri=manifest.base_iri,
        classes=classes,
        taxonomy=edges,
        properties=properties,
    )
    run.path("ontology.json").write_text(ontology.model_dump_json(indent=2), encoding="utf-8")

    progress("serialize", "erzeuge Turtle")
    turtle = to_turtle(ontology, profile)
    run.path("ontology.ttl").write_text(turtle, encoding="utf-8")
    _mark(run, manifest, "serialize", items=turtle.count("\n"))

    progress("validate", "validiere")
    report = validate(ontology, profile, turtle, run_reasoner=run_reasoner)
    run.path("validation.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    _mark(run, manifest, "validate", items=len(report.findings))

    manifest = run.load_manifest()
    manifest.finished = True
    run.save_manifest(manifest)
    return report


def _stage_chunks(
    run: Run, manifest: RunManifest, *, chunk_size: int, progress: Progress
) -> list[Chunk]:
    target = run.path("chunks.jsonl")
    if manifest.stages["chunks"].done and target.exists():
        return _read_jsonl(target, Chunk)

    progress("chunks", "lese Dokumente")
    chunks: list[Chunk] = []
    for document in manifest.documents:
        chunks.extend(load_path(Path(document), size=chunk_size))
    _write_jsonl(target, chunks)
    _mark(run, manifest, "chunks", items=len(chunks))
    progress("chunks", f"{len(chunks)} Chunks")
    return chunks


def _stage_terms(
    run: Run,
    manifest: RunManifest,
    chunks: Sequence[Chunk],
    profile: Profile,
    client: ChatClient,
    *,
    workers: int,
    progress: Progress,
) -> list[TermMention]:
    """Ein Aufruf je Chunk, parallel; geschrieben wird in Chunkreihenfolge.

    `executor.map` liefert in Eingabereihenfolge, darum bleibt die Marke in
    `terms.done` luekenlos: ein Absturz verliert nur die noch offenen Chunks,
    nie einen bereits markierten.
    """
    target = run.path("terms.jsonl")
    done_path = run.path("terms.done")
    processed = set(done_path.read_text(encoding="utf-8").split()) if done_path.exists() else set()
    mentions = _read_jsonl(target, TermMention) if target.exists() else []

    pending = [chunk for chunk in chunks if chunk.id not in processed]
    if pending:
        lock = threading.Lock()

        def extract_one(chunk: Chunk) -> list[TermMention]:
            try:
                return extract.extract_chunk(client, chunk, profile)
            except Exception as error:
                with lock:
                    progress("terms", f"Chunk {chunk.id} uebersprungen: {error}")
                return []

        with target.open("a", encoding="utf-8") as sink, done_path.open("a", encoding="utf-8") as marker:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                for index, (chunk, found) in enumerate(
                    zip(pending, pool.map(extract_one, pending)), start=1
                ):
                    for mention in found:
                        sink.write(mention.model_dump_json() + "\n")
                    mentions.extend(found)
                    # Die Marke wird erst nach dem Schreiben gesetzt, sonst geht ein Chunk beim Absturz verloren.
                    marker.write(chunk.id + "\n")
                    sink.flush()
                    marker.flush()
                    if index % 50 == 0 or index == len(pending):
                        progress("terms", f"{index}/{len(pending)} Chunks, {len(mentions)} Terme")
    _mark(run, manifest, "terms", items=len(mentions))
    return mentions


def _stage_classes(
    run: Run,
    manifest: RunManifest,
    mentions: Sequence[TermMention],
    profile: Profile,
    client: ChatClient,
    *,
    min_support: int,
    progress: Progress,
) -> list[OntologyClass]:
    target = run.path("classes.json")
    if manifest.stages["classes"].done and target.exists():
        return [OntologyClass.model_validate(item) for item in json.loads(target.read_text(encoding="utf-8"))]

    progress("classes", f"verdichte {len(mentions)} Vorkommen")
    classes = consolidate(mentions, profile, client=client, min_support=min_support)
    target.write_text(
        json.dumps([item.model_dump() for item in classes], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _mark(run, manifest, "classes", items=len(classes))
    progress("classes", f"{len(classes)} kanonische Klassen")
    return classes


def _stage_taxonomy(
    run: Run,
    manifest: RunManifest,
    classes: Sequence[OntologyClass],
    profile: Profile,
    client: ChatClient,
    *,
    progress: Progress,
) -> list[TaxonomyEdge]:
    target = run.path("taxonomy.json")
    if manifest.stages["taxonomy"].done and target.exists():
        return [TaxonomyEdge.model_validate(item) for item in json.loads(target.read_text(encoding="utf-8"))]

    progress("taxonomy", "induziere Hierarchie")
    edges = taxonomy.induce(classes, profile, client=client)
    target.write_text(
        json.dumps([item.model_dump() for item in edges], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _mark(run, manifest, "taxonomy", items=len(edges))
    progress("taxonomy", f"{len(edges)} Kanten")
    return edges


def _stage_relations(
    run: Run,
    manifest: RunManifest,
    chunks: Sequence[Chunk],
    mentions: Sequence[TermMention],
    classes: Sequence[OntologyClass],
    profile: Profile,
    client: ChatClient,
    *,
    max_chunks: int | None,
    workers: int,
    progress: Progress,
) -> list[PropertyCandidate]:
    target = run.path("relations.json")
    if manifest.stages["relations"].done and target.exists():
        return [PropertyCandidate.model_validate(item) for item in json.loads(target.read_text(encoding="utf-8"))]

    progress("relations", "extrahiere Beziehungen")
    found = relations.extract_relations(
        client, chunks, mentions, classes, profile, max_chunks=max_chunks, workers=workers
    )
    found = relations.disambiguate(found)
    target.write_text(
        json.dumps([item.model_dump() for item in found], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _mark(run, manifest, "relations", items=len(found))
    progress("relations", f"{len(found)} Properties")
    return found


def _mark(run: Run, manifest: RunManifest, stage: str, *, items: int) -> None:
    current = run.load_manifest()
    state = current.stages.get(stage) or StageState(name=stage)
    state.done = True
    state.items = items
    state.finished_at = datetime.now(timezone.utc).isoformat()
    current.stages[stage] = state
    run.save_manifest(current)
    manifest.stages[stage] = state


def _write_jsonl(path: Path, items: Sequence[object]) -> None:
    with path.open("w", encoding="utf-8") as sink:
        for item in items:
            sink.write(item.model_dump_json() + "\n")


def _read_jsonl(path: Path, model) -> list:
    if not path.exists():
        return []
    result = []
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            line = line.strip()
            if line:
                result.append(model.model_validate_json(line))
    return result


def list_runs(runs_root: Path | None = None) -> list[RunManifest]:
    root = runs_root or RUNS_ROOT
    if not root.exists():
        return []
    manifests: list[RunManifest] = []
    for directory in sorted(root.iterdir(), reverse=True):
        candidate = directory / "manifest.json"
        if candidate.exists():
            try:
                manifests.append(RunManifest.model_validate_json(candidate.read_text(encoding="utf-8")))
            except Exception:
                continue
    return manifests


def plan(
    documents: Sequence[str],
    *,
    chunk_size: int = 700,
    workers: int = 8,
    seconds_per_call: float = 3.0,
) -> dict[str, object]:
    """Nur Ingestion: Umfang und Aufrufzahl schaetzen, bevor ein Lauf Geld kostet.

    Die Sekunden je Aufruf sind eine Annahme, keine Messung -- sie stehen im
    Ergebnis, damit die Hochrechnung als Annahme erkennbar bleibt.
    """
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(load_path(Path(document), size=chunk_size))

    words = sum(chunk.token_count for chunk in chunks)
    sections = len({tuple(chunk.heading_path) for chunk in chunks})
    single = sum(1 for chunk in chunks if chunk.token_count < chunk_size)
    calls = len(chunks)
    return {
        "documents": len(documents),
        "chunks": len(chunks),
        "words": words,
        "sections": sections,
        "chunks_below_size": single,
        "extraction_calls": calls,
        "seconds_per_call": seconds_per_call,
        "hours_sequential": calls * seconds_per_call / 3600,
        "hours_parallel": calls * seconds_per_call / max(1, workers) / 3600,
    }
