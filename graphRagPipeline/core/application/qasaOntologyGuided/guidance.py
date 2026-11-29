"""Ontologiesignal fuer die Frontier-Sortierung von QASA.

Der Eingriff sitzt vor der Kandidatenauswahl: `_spread` sortiert die Frontier
nach Aktivierung und `max_frontier_nodes` schneidet danach ab. Ein Faktor auf
den Sortierschluessel entscheidet damit, welche Knoten ueberhaupt expandiert
werden - und nicht bloss, wie eine bereits gefundene Menge gerankt wird.

Der Faktor ist auf die Taxonomietiefe der vorhergesagten Antwortklasse
bedingt. Gemessen an n=200 liegt QASA bei generischen Klassen (Tiefe <=1) mit
0,844 gegen 0,828 vor HippoRAG 2 und verliert nur bei spezifischen (Tiefe >=3,
0,738 gegen 0,902). Unbedingt angewandt waere der Faktor auf der generischen
Haelfte also Risiko ohne Kopfraum.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from Indexing_onthologie.ontology import HardcodedOntology


# Zielklasse trifft exakt oder der Knotentyp ist ein Nachfahre davon.
SIGNAL_MATCH = 1.0

# Der Knotentyp ist ein Vorfahre der Zielklasse - plausibler Zwischenschritt.
SIGNAL_LINEAGE = 0.5

SIGNAL_NONE = 0.0


@dataclass(frozen=True)
class GuidanceSettings:
    """Schalter des Ontologiekanals; `mode` waehlt die Zelle."""

    mode: str = "off"
    strength: float = 0.5
    min_class_depth: int = 3
    lineage_signal: float = SIGNAL_LINEAGE

    def validate(self) -> None:
        if self.mode not in ("off", "guided", "permuted"):
            raise ValueError("mode must be off, guided or permuted")
        if self.strength < 0.0:
            raise ValueError("strength must not be negative")
        if self.min_class_depth < 0:
            raise ValueError("min_class_depth must not be negative")
        if not 0.0 <= self.lineage_signal <= 1.0:
            raise ValueError("lineage_signal must be in [0, 1]")


@dataclass(frozen=True)
class GuidanceDiagnostics:
    """Trennt `kein Effekt` von `gar nicht gelaufen`."""

    mode: str
    strength: float
    applied: bool
    fallback_reason: str | None = None
    target_type: str | None = None
    effective_target_type: str | None = None
    class_depth: int = 0
    typed_entities: int = 0
    matching_entities: int = 0

    def as_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "strength": self.strength,
            "applied": self.applied,
            "fallback_reason": self.fallback_reason,
            "target_type": self.target_type,
            "effective_target_type": self.effective_target_type,
            "class_depth": self.class_depth,
            "typed_entities": self.typed_entities,
            "matching_entities": self.matching_entities,
        }


def permute_class(ontology: HardcodedOntology, class_key: str) -> str:
    """Fixpunktfreie, deterministische Permutation ueber die Klassenschluessel.

    Zyklische Verschiebung um eins auf der sortierten Schluesselliste: keine
    Klasse bildet auf sich selbst ab, und der Lauf ist ohne Seed reproduzierbar.
    Die Zelle trennt `das Schema traegt Signal` von `eine zusaetzliche
    Scoringdimension traegt Signal`.
    """
    schluessel = sorted(ontology.classes)
    if len(schluessel) < 2 or class_key not in schluessel:
        return class_key
    return schluessel[(schluessel.index(class_key) + 1) % len(schluessel)]


def class_depth(ontology: HardcodedOntology, class_key: str) -> int:
    """Laenge der Elternkette; Wurzelklassen haben Tiefe 1, Unbekanntes 0.

    `lineage` loest intern mit Fallback auf und gaebe fuer eine unbekannte
    Klasse die Tiefe der Fallbackklasse zurueck - hier wird deshalb vorher
    ohne Fallback geprueft.
    """
    try:
        if ontology.resolve_class(class_key, use_fallback=False) is None:
            return 0
        return len(ontology.lineage(class_key))
    except Exception:
        return 0


def _signal(
    ontology: HardcodedOntology,
    node_types: Sequence[str],
    target: str,
    lineage_signal: float,
) -> float:
    if not node_types:
        return SIGNAL_NONE
    if any(ontology.is_a(node_type, target) for node_type in node_types):
        return SIGNAL_MATCH
    if any(ontology.is_a(target, node_type) for node_type in node_types):
        return lineage_signal
    return SIGNAL_NONE


def build_frontier_boost(
    *,
    ontology: HardcodedOntology,
    entity_types: Mapping[str, Sequence[str]],
    target_type: str | None,
    settings: GuidanceSettings,
) -> tuple[Callable[[str], float] | None, GuidanceDiagnostics]:
    """Liefert den Faktor je Entitaets-ID und die Diagnose dazu.

    Gibt `None` zurueck, wenn der Kanal nicht greift - dann laeuft QASA exakt
    nativ, ohne zusaetzliche Rechenarbeit im Sortierschluessel.
    """
    settings.validate()

    if settings.mode == "off":
        return None, GuidanceDiagnostics(
            mode=settings.mode, strength=settings.strength, applied=False,
            fallback_reason="mode_off",
        )

    if not target_type:
        return None, GuidanceDiagnostics(
            mode=settings.mode, strength=settings.strength, applied=False,
            fallback_reason="no_answer_class_predicted",
        )

    # Ohne use_fallback=False liefert resolve_class fuer Unbekanntes die
    # Fallbackklasse `entity`, und der Kanal liefe auf einem Platzhalter.
    resolved = ontology.resolve_class(target_type, use_fallback=False)
    if not resolved:
        return None, GuidanceDiagnostics(
            mode=settings.mode, strength=settings.strength, applied=False,
            fallback_reason="answer_class_not_in_ontology", target_type=target_type,
        )

    tiefe = class_depth(ontology, resolved)
    if tiefe < settings.min_class_depth:
        return None, GuidanceDiagnostics(
            mode=settings.mode, strength=settings.strength, applied=False,
            fallback_reason="answer_class_too_generic", target_type=resolved,
            class_depth=tiefe,
        )

    effektiv = (
        permute_class(ontology, resolved)
        if settings.mode == "permuted"
        else resolved
    )

    # Einmal je Anfrage vorberechnet; der Sortierschluessel schlaegt danach nur nach.
    faktoren: dict[str, float] = {}
    treffer = 0
    for entity_id, typen in entity_types.items():
        signal = _signal(ontology, typen, effektiv, settings.lineage_signal)
        if signal <= 0.0:
            continue
        if signal >= SIGNAL_MATCH:
            treffer += 1
        faktoren[entity_id] = 1.0 + settings.strength * signal

    diagnose = GuidanceDiagnostics(
        mode=settings.mode,
        strength=settings.strength,
        applied=True,
        target_type=resolved,
        effective_target_type=effektiv,
        class_depth=tiefe,
        typed_entities=len(entity_types),
        matching_entities=treffer,
    )
    return (lambda entity_id: faktoren.get(entity_id, 1.0)), diagnose
