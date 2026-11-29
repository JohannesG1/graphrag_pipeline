"""FastAPI-Service: Upload, Lauf starten, Status abfragen, Turtle herunterladen.

Laeufe werden im Hintergrund ausgefuehrt, weil ein Handbuchmodul Stunden braucht
und kein HTTP-Client so lange offen bleibt. Der Status kommt aus dem Manifest im
Lauf-Ordner, nicht aus dem Prozessgedaechtnis -- so ueberlebt er einen Neustart.
"""

from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel

from pipeline.models import RunManifest, ValidationReport
from pipeline.profiles import PROFILES
from pipeline.run import RUNS_ROOT, Run, create_run, execute, list_runs

UPLOAD_ROOT = Path(__file__).resolve().parent.parent / "uploads"

app = FastAPI(title="Ontology Learning", version="0.1.0")

_active: dict[str, str] = {}
_lock = threading.Lock()


class StartRequest(BaseModel):
    name: str
    profile: str = "erp_manual"
    documents: list[str]
    min_support: int = 1
    max_relation_chunks: int | None = None
    chunk_size: int = 700
    workers: int = 8
    run_reasoner: bool = False


@app.get("/profiles")
def profiles() -> dict[str, list[dict[str, str]]]:
    return {
        name: [
            {"id": item.id, "label": item.label, "description": item.description}
            for item in profile.upper_classes
        ]
        for name, profile in PROFILES.items()
    }


@app.post("/documents")
async def upload(files: list[UploadFile]) -> dict[str, list[str]]:
    """Dateien in einen Ablageordner legen; der Pfad geht danach in `/runs`."""
    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    stored: list[str] = []
    for item in files:
        if not item.filename:
            continue
        target = UPLOAD_ROOT / Path(item.filename).name
        with target.open("wb") as sink:
            shutil.copyfileobj(item.file, sink)
        stored.append(str(target))
    if not stored:
        raise HTTPException(status_code=400, detail="Keine Datei empfangen")
    return {"documents": stored}


@app.post("/runs")
def start(request: StartRequest, background: BackgroundTasks) -> dict[str, str]:
    if request.profile not in PROFILES:
        raise HTTPException(status_code=400, detail=f"Unbekanntes Profil '{request.profile}'")
    missing = [item for item in request.documents if not Path(item).exists()]
    if missing:
        raise HTTPException(status_code=400, detail=f"Nicht gefunden: {missing}")

    run = create_run(request.name, request.profile, request.documents)
    background.add_task(_execute, run, request)
    return {"run_id": run.directory.name}


@app.post("/runs/{run_id}/resume")
def resume(run_id: str, background: BackgroundTasks) -> dict[str, str]:
    run = _require_run(run_id)
    manifest = run.load_manifest()
    request = StartRequest(name=manifest.name, profile=manifest.profile, documents=manifest.documents)
    background.add_task(_execute, run, request)
    return {"run_id": run_id}


@app.get("/runs")
def runs() -> list[RunManifest]:
    return list_runs()


@app.get("/runs/{run_id}")
def status(run_id: str) -> dict[str, object]:
    run = _require_run(run_id)
    manifest = run.load_manifest()
    with _lock:
        state = _active.get(run_id, "fertig" if manifest.finished else "wartet")
    report = None
    report_path = run.path("validation.json")
    if report_path.exists():
        report = ValidationReport.model_validate(json.loads(report_path.read_text(encoding="utf-8")))
    return {"manifest": manifest, "state": state, "validation": report}


@app.get("/runs/{run_id}/ontology.ttl")
def turtle(run_id: str) -> FileResponse:
    run = _require_run(run_id)
    path = run.path("ontology.ttl")
    if not path.exists():
        raise HTTPException(status_code=404, detail="Turtle noch nicht erzeugt")
    return FileResponse(path, media_type="text/turtle", filename=f"{run_id}.ttl")


@app.get("/runs/{run_id}/preview", response_class=PlainTextResponse)
def preview(run_id: str, lines: int = 120) -> str:
    run = _require_run(run_id)
    path = run.path("ontology.ttl")
    if not path.exists():
        raise HTTPException(status_code=404, detail="Turtle noch nicht erzeugt")
    return "\n".join(path.read_text(encoding="utf-8").splitlines()[:lines])


def _require_run(run_id: str) -> Run:
    # Pfadanteile im run_id wuerden aus dem Lauf-Ordner herausfuehren.
    if "/" in run_id or "\\" in run_id or run_id.startswith("."):
        raise HTTPException(status_code=400, detail="Ungueltige Lauf-ID")
    run = Run(RUNS_ROOT / run_id)
    if not run.manifest_path.exists():
        raise HTTPException(status_code=404, detail=f"Kein Lauf '{run_id}'")
    return run


def _execute(run: Run, request: StartRequest) -> None:
    run_id = run.directory.name
    with _lock:
        _active[run_id] = "laeuft"

    def progress(stage: str, message: str) -> None:
        with _lock:
            _active[run_id] = f"{stage}: {message}"

    try:
        execute(
            run,
            min_support=request.min_support,
            max_relation_chunks=request.max_relation_chunks,
            run_reasoner=request.run_reasoner,
            chunk_size=request.chunk_size,
            workers=request.workers,
            progress=progress,
        )
        with _lock:
            _active[run_id] = "fertig"
    except Exception as error:
        with _lock:
            _active[run_id] = f"abgebrochen: {error}"
