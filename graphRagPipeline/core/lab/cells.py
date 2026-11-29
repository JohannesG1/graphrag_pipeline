from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .factories import (
    SnapshotBackend,
    build_hippo_rag_1,
    build_hippo_rag_2,
    build_light_rag,
    build_path_rag,
    build_qasa,
)


# Welches Backend welche aufgezeichneten LLM-Ausgaben braucht. Nur `hippo2`
# kommt ohne aus und ist damit die einzige vollstaendig LLM-freie Zelle,
# solange Reranker und Tripelfilter abgeschaltet sind.
BACKEND_NEEDS = {
    "hippo2": (),
    "light": ("keywords",),
    "hippo1": ("keywords",),
    "pathrag": ("keywords",),
    "qasa": ("question_entities",),
}


@dataclass(frozen=True)
class Cell:
    """Eine Messzelle: Snapshot, Backend, Konstruktor- und Anfrageparameter.

    Der Snapshot ist Teil der Zelle und nicht der Umgebung. Genau das macht
    Indexierungsvergleiche moeglich: zwei Zellen mit demselben Backend und
    unterschiedlichem `snapshot` messen den Unterschied zwischen zwei
    Indexierungslaeufen, zwei Zellen mit demselben Snapshot und
    unterschiedlichem `retriever` den zwischen zwei Retrieval-Konfigurationen.
    """

    name: str
    snapshot: str
    backend: str = "hippo2"
    retriever: dict = field(default_factory=dict)
    retrieve: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("cell name must not be empty")
        if self.backend not in BACKEND_NEEDS:
            raise ValueError(
                f"unknown backend {self.backend!r}, expected one of "
                f"{tuple(BACKEND_NEEDS)}"
            )
        if "top_k_chunks" in self.retrieve:
            raise ValueError(
                "top_k_chunks is set per k by the runner - remove it from the cell"
            )

    @property
    def needs(self) -> tuple[str, ...]:
        return BACKEND_NEEDS[self.backend]

    @property
    def uses_llm(self) -> bool:
        """Ob die Zelle im Replay-Betrieb noch Aufzeichnungen braucht.

        Reranker und Tripelfilter zaehlen mit: beide sind LLM-Schritte, die
        der Prüfstand nicht ersetzt - eine Zelle mit `enable_rerank=True`
        laesst sich offline nicht fahren.
        """
        return bool(self.needs) or bool(
            self.retrieve.get("enable_rerank")
            or self.retrieve.get("enable_triple_filter")
        )

    def to_json(self) -> dict:
        return {
            "name": self.name,
            "snapshot": self.snapshot,
            "backend": self.backend,
            "retriever": dict(self.retriever),
            "retrieve": dict(self.retrieve),
        }


def load_cells(path: str | Path) -> list[Cell]:
    """Liest eine Zellendatei.

    `defaults` gilt fuer jede Zelle und wird von deren eigenen Werten
    ueberschrieben - so steht der Snapshotpfad einmal oben statt in jeder
    Zeile, und ein Sweep bleibt lesbar.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    defaults = payload.get("defaults", {})
    cells = [_cell_from_json(item, defaults) for item in payload["cells"]]
    _check_unique(cells)
    return cells


def save_cells(cells: list[Cell], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(
            {"cells": [cell.to_json() for cell in cells]},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return target


def sweep(
    base: Cell, parameter: str, values: list, *, target: str = "retriever"
) -> list[Cell]:
    """Erzeugt aus einer Basiszelle je einen Wert eine eigene Zelle.

    Die Basiszelle bleibt als erste im Ergebnis erhalten - sie ist die
    Kontrollbedingung, gegen die verglichen wird. Laeuft sie auseinander,
    misst der Sweep etwas anderes als er behauptet.
    """
    if target not in ("retriever", "retrieve"):
        raise ValueError("target must be 'retriever' or 'retrieve'")
    cells = [base]
    for value in values:
        overrides = {**getattr(base, target), parameter: value}
        cells.append(
            Cell(
                name=f"{base.name}_{parameter}{_slug(value)}",
                snapshot=base.snapshot,
                backend=base.backend,
                retriever=overrides if target == "retriever" else dict(base.retriever),
                retrieve=overrides if target == "retrieve" else dict(base.retrieve),
            )
        )
    _check_unique(cells)
    return cells


def build_retriever(
    cell: Cell,
    backend: SnapshotBackend,
    embedder,
    *,
    query_analyzer=None,
    entity_extractor=None,
):
    """Verdrahtet die Zelle gegen einen geoeffneten Snapshot."""
    if cell.backend == "hippo2":
        return build_hippo_rag_2(backend, embedder, **cell.retriever)
    if cell.backend == "light":
        return build_light_rag(
            backend, embedder, _required(query_analyzer, cell, "query_analyzer"),
            **cell.retriever,
        )
    if cell.backend == "hippo1":
        return build_hippo_rag_1(
            backend, embedder, _required(query_analyzer, cell, "query_analyzer"),
            **cell.retriever,
        )
    if cell.backend == "pathrag":
        return build_path_rag(
            backend, embedder, _required(query_analyzer, cell, "query_analyzer"),
            **cell.retriever,
        )
    return build_qasa(
        backend, embedder, _required(entity_extractor, cell, "entity_extractor"),
        **cell.retriever,
    )


def _required(value, cell: Cell, what: str):
    if value is None:
        raise ValueError(
            f"cell {cell.name!r} uses backend {cell.backend!r} and needs a "
            f"{what}; record the LLM outputs first (`lab record`)"
        )
    return value


def _cell_from_json(item: dict, defaults: dict) -> Cell:
    merged = {**defaults, **item}
    return Cell(
        name=merged["name"],
        snapshot=merged["snapshot"],
        backend=merged.get("backend", "hippo2"),
        retriever={
            **defaults.get("retriever", {}),
            **item.get("retriever", {}),
        },
        retrieve={
            **defaults.get("retrieve", {}),
            **item.get("retrieve", {}),
        },
    )


def _check_unique(cells: list[Cell]) -> None:
    names = [cell.name for cell in cells]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate cell names: {duplicates}")


def _slug(value) -> str:
    text = str(value)
    return text.replace(".", "p").replace("-", "m").replace(" ", "")
