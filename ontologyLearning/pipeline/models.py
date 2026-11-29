"""Datenmodelle der Ontologie-Lernpipeline.

Jede Stufe schreibt genau eines dieser Modelle als JSON in den Lauf-Ordner.
Die Modelle sind bewusst flach gehalten: sie sind zugleich das Resume-Format,
und ein Lauf ueber tausende Seiten muss stufenweise wieder einlesbar sein.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """Ein strukturbewusster Textabschnitt mit erhaltenem Ueberschriftenpfad."""

    id: str
    document: str
    heading_path: list[str] = Field(default_factory=list)
    text: str
    token_count: int = 0


class Evidence(BaseModel):
    """Belegstelle eines Terms; `quote` bleibt kurz, sonst blaeht der Lauf auf."""

    chunk_id: str
    document: str
    heading_path: list[str] = Field(default_factory=list)
    quote: str = ""


class TermMention(BaseModel):
    """Stufe 1: ein Termvorkommen in genau einem Chunk, noch nicht kanonisiert."""

    label: str
    upper_class: str
    kind: Literal["class", "individual"] = "class"
    definition: str = ""
    aliases: list[str] = Field(default_factory=list)
    evidence: Evidence


class OntologyClass(BaseModel):
    """Stufe 2: kanonische Klasse nach Zusammenfuehrung aller Vorkommen."""

    id: str
    label: str
    upper_class: str
    definition: str = ""
    aliases: list[str] = Field(default_factory=list)
    support: int = 0
    evidence: list[Evidence] = Field(default_factory=list)


class TaxonomyEdge(BaseModel):
    """Stufe 3: eine subClassOf-Kante; `parent` kann eine Oberklasse des Profils sein."""

    child: str
    parent: str
    support: int = 1
    source: Literal["llm", "profile", "heading"] = "llm"


class PropertyCandidate(BaseModel):
    """Stufe 4: eine Objekteigenschaft mit Domain und Range aus dem Klassenraum."""

    id: str
    label: str
    domain: str
    range: str
    definition: str = ""
    support: int = 1
    evidence: list[Evidence] = Field(default_factory=list)


class ModuleOntology(BaseModel):
    """Das Ergebnis eines Laufs ueber ein Dokument oder ein Handbuchmodul."""

    name: str
    profile: str
    base_iri: str
    classes: list[OntologyClass] = Field(default_factory=list)
    taxonomy: list[TaxonomyEdge] = Field(default_factory=list)
    properties: list[PropertyCandidate] = Field(default_factory=list)


class ValidationFinding(BaseModel):
    """Ein Befund der Validierung; `severity` steuert, ob der Lauf als sauber gilt."""

    code: str
    severity: Literal["error", "warning"]
    message: str
    subjects: list[str] = Field(default_factory=list)


class ValidationReport(BaseModel):
    """Sammelbericht; `ok` ist genau dann wahr, wenn kein Befund `error` ist."""

    ok: bool
    triple_count: int = 0
    class_count: int = 0
    property_count: int = 0
    findings: list[ValidationFinding] = Field(default_factory=list)


class StageState(BaseModel):
    """Fortschrittsmarke einer Stufe im Manifest des Lauf-Ordners."""

    name: str
    done: bool = False
    items: int = 0
    started_at: str = ""
    finished_at: str = ""
    note: str = ""


class RunManifest(BaseModel):
    """Manifest eines Laufs; einziger Ort, an dem Resume seinen Zustand liest."""

    run_id: str
    name: str
    profile: str
    base_iri: str
    created_at: str
    documents: list[str] = Field(default_factory=list)
    stages: dict[str, StageState] = Field(default_factory=dict)
    llm_model: str = ""
    finished: bool = False
