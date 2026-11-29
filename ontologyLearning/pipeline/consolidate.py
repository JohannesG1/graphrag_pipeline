"""Stufe 2: globale Abstraktion ueber alle Chunkgrenzen hinweg.

Das ist die Stelle, an der naive chunkweise Extraktion scheitert: derselbe
Begriff taucht auf Seite 40 und Seite 3100 unter drei Schreibweisen auf. Erst
deterministisch zusammenfassen, dann nur die verbleibenden mehrdeutigen Bloecke
vom Modell entscheiden lassen -- das haelt die Kosten linear und die Entscheidung
nachvollziehbar.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Sequence

from .llmio import ChatClient, complete_json
from .models import Evidence, OntologyClass, TermMention
from .naming import block_keys, class_id, normalize_label, token_set
from .profiles import Profile

_SYSTEM_DE = "Du fasst Begriffsvarianten zusammen und antwortest ausschliesslich mit JSON."
_SYSTEM_EN = "You merge term variants and answer with JSON only."

_USER_DE = """Die folgenden Begriffe wurden aus einem Fachtext extrahiert und gehoeren alle
zur Oberklasse "{upper_class}". Fasse zusammen, was denselben Gegenstand bezeichnet.

Regeln:
- Nur zusammenfassen, was wirklich dasselbe meint. Ober- und Unterbegriff sind NICHT dasselbe.
- Das kanonische Label ist die im Fachgebiet gebraeuchlichste Schreibweise aus der Liste.
- Begriffe, die allein stehen, als eigene Gruppe mit einem Element ausgeben.

Begriffe:
{items}

Antworte als JSON:
{{"groups": [{{"canonical": "...", "members": ["...", "..."]}}]}}"""

_USER_EN = """The following terms were extracted from a text and all belong to the upper class
"{upper_class}". Merge those that denote the same thing.

Rules:
- Only merge terms that really mean the same. A broader and a narrower term are NOT the same.
- The canonical label is the most common spelling among the listed ones.
- Terms that stand alone become their own single-member group.

Terms:
{items}

Answer as JSON:
{{"groups": [{{"canonical": "...", "members": ["...", "..."]}}]}}"""


class _Candidate:
    """Zwischenform zwischen Vorkommen und kanonischer Klasse."""

    def __init__(self, label: str, upper_class: str) -> None:
        self.label = label
        self.canonical = label
        self.upper_class = upper_class
        self.labels: dict[str, int] = defaultdict(int)
        self.aliases: set[str] = set()
        self.definitions: list[str] = []
        self.evidence: list[Evidence] = []
        self.support = 0

    def add(self, mention: TermMention) -> None:
        self.labels[mention.label] += 1
        self.support += 1
        self.aliases.update(mention.aliases)
        if mention.definition:
            self.definitions.append(mention.definition)
        if len(self.evidence) < 8:
            self.evidence.append(mention.evidence)

    @property
    def preferred_label(self) -> str:
        # Haeufigkeit entscheidet; bei Gleichstand die Schreibweise des aufnehmenden Kandidaten.
        return max(
            self.labels.items(),
            key=lambda item: (item[1], item[0] == self.canonical, len(item[0])),
        )[0]

    @property
    def best_definition(self) -> str:
        return max(self.definitions, key=len) if self.definitions else ""


def consolidate(
    mentions: Iterable[TermMention],
    profile: Profile,
    *,
    client: ChatClient | None = None,
    min_support: int = 1,
    max_block: int = 40,
) -> list[OntologyClass]:
    """Vorkommen zu kanonischen Klassen verdichten."""
    candidates = _group_exact(mentions)
    candidates = _merge_by_alias(candidates)
    if client is not None:
        candidates = _merge_by_model(candidates, profile, client, max_block=max_block)

    classes: list[OntologyClass] = []
    used_ids: set[str] = set()
    for candidate in sorted(candidates, key=lambda item: (-item.support, item.preferred_label)):
        if candidate.support < min_support:
            continue
        label = candidate.preferred_label
        identifier = _unique_id(class_id(label), used_ids)
        aliases = sorted(
            {value for value in candidate.aliases | set(candidate.labels) if value != label}
        )
        classes.append(
            OntologyClass(
                id=identifier,
                label=label,
                upper_class=candidate.upper_class,
                definition=candidate.best_definition,
                aliases=aliases[:10],
                support=candidate.support,
                evidence=candidate.evidence,
            )
        )
    return classes


def _group_exact(mentions: Iterable[TermMention]) -> list[_Candidate]:
    buckets: dict[tuple[str, str], _Candidate] = {}
    for mention in mentions:
        key = (mention.upper_class, normalize_label(mention.label))
        if not key[1]:
            continue
        candidate = buckets.get(key)
        if candidate is None:
            candidate = _Candidate(mention.label, mention.upper_class)
            buckets[key] = candidate
        candidate.add(mention)
    return list(buckets.values())


def _merge_by_alias(candidates: list[_Candidate]) -> list[_Candidate]:
    """Ein Alias des einen Kandidaten, der das Label des anderen ist, ist ein sicherer Merge."""
    by_key: dict[tuple[str, str], _Candidate] = {
        (item.upper_class, normalize_label(item.preferred_label)): item for item in candidates
    }
    absorbed: set[int] = set()
    for candidate in candidates:
        if id(candidate) in absorbed:
            continue
        for alias in list(candidate.aliases):
            target = by_key.get((candidate.upper_class, normalize_label(alias)))
            if target is None or target is candidate or id(target) in absorbed:
                continue
            _absorb(candidate, target)
            absorbed.add(id(target))
    return [item for item in candidates if id(item) not in absorbed]


def _absorb(target: _Candidate, source: _Candidate) -> None:
    for label, count in source.labels.items():
        target.labels[label] += count
    target.support += source.support
    target.aliases.update(source.aliases)
    target.definitions.extend(source.definitions)
    target.evidence.extend(source.evidence[: max(0, 8 - len(target.evidence))])


def _merge_by_model(
    candidates: list[_Candidate],
    profile: Profile,
    client: ChatClient,
    *,
    max_block: int,
) -> list[_Candidate]:
    """Nur lexikalisch verdaechtige Bloecke gehen ans Modell."""
    blocks = _build_blocks(candidates, max_block=max_block)
    absorbed: set[int] = set()
    for upper_class, block in blocks:
        by_label = {item.preferred_label: item for item in block}
        groups = _ask_groups(client, profile, upper_class, list(by_label))
        for group in groups:
            members = [by_label[label] for label in group if label in by_label]
            if len(members) < 2:
                continue
            primary = max(members, key=lambda item: item.support)
            for member in members:
                if member is primary or id(member) in absorbed:
                    continue
                _absorb(primary, member)
                absorbed.add(id(member))
    return [item for item in candidates if id(item) not in absorbed]


def _build_blocks(
    candidates: list[_Candidate], *, max_block: int
) -> list[tuple[str, list[_Candidate]]]:
    """Blocking nach Oberklasse und mehreren Schluesseln je Label.

    Ein Schluessel allein reicht nicht: das Kopfwort trennt deutsche Komposita wie
    "Beleg" und "Belegdokument", der Praefix trennt "Eingangsrechnung" von
    "Rechnung". Blocking braucht nur Recall -- entscheiden tut das Modell.
    """
    by_upper: dict[str, list[_Candidate]] = defaultdict(list)
    for candidate in candidates:
        by_upper[candidate.upper_class].append(candidate)

    blocks: list[tuple[str, list[_Candidate]]] = []
    for upper_class, group in by_upper.items():
        by_key: dict[str, list[_Candidate]] = defaultdict(list)
        for candidate in group:
            for key in block_keys(candidate.preferred_label):
                by_key[key].append(candidate)
        emitted: set[frozenset[int]] = set()
        for members in by_key.values():
            if len(members) < 2:
                continue
            for start in range(0, len(members), max_block):
                window = members[start : start + max_block]
                if len(window) < 2:
                    continue
                signature = frozenset(id(item) for item in window)
                # Ein Kandidat liegt in mehreren Schluesseln; identische Bloecke nur einmal fragen.
                if signature in emitted:
                    continue
                emitted.add(signature)
                blocks.append((upper_class, window))
    return blocks


def _ask_groups(
    client: ChatClient, profile: Profile, upper_class: str, labels: Sequence[str]
) -> list[list[str]]:
    german = profile.language == "de"
    prompt = (_USER_DE if german else _USER_EN).format(
        upper_class=upper_class,
        items="\n".join(f"- {label}" for label in labels),
    )
    try:
        payload = complete_json(
            client, _SYSTEM_DE if german else _SYSTEM_EN, prompt, max_tokens=2048
        )
    except Exception:
        # Ein fehlgeschlagener Block darf den Lauf nicht abbrechen; ohne Merge bleibt er getrennt.
        return []
    raw_groups = payload.get("groups") if isinstance(payload, dict) else payload
    if not isinstance(raw_groups, list):
        return []
    result: list[list[str]] = []
    for entry in raw_groups:
        members = entry.get("members") if isinstance(entry, dict) else entry
        if isinstance(members, list) and len(members) > 1:
            result.append([str(item).strip() for item in members])
    return result


def _unique_id(base: str, used: set[str]) -> str:
    identifier = base
    suffix = 2
    while identifier in used:
        identifier = f"{base}_{suffix}"
        suffix += 1
    used.add(identifier)
    return identifier


def lexical_neighbours(label: str, others: Iterable[str], *, threshold: float = 0.6) -> list[str]:
    """Hilfsfunktion fuer Tests und Diagnose: Token-Jaccard ueber normalisierte Labels."""
    source = token_set(label)
    if not source:
        return []
    matches: list[str] = []
    for other in others:
        target = token_set(other)
        if not target:
            continue
        overlap = len(source & target) / len(source | target)
        if overlap >= threshold:
            matches.append(other)
    return matches
