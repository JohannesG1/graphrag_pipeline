"""Stufe 4: Objekteigenschaften zwischen kanonischen Klassen.

Kandidatenpaare kommen aus dem gemeinsamen Auftreten in einem Chunk, nicht aus
freier Assoziation des Modells. Domain und Range muessen im bereits festgelegten
Klassenraum liegen -- alles andere wird verworfen statt repariert.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable, Sequence

from .llmio import ChatClient, complete_json
from .models import Chunk, Evidence, OntologyClass, PropertyCandidate, TermMention
from .naming import normalize_label, property_id
from .profiles import Profile

_SYSTEM_DE = "Du extrahierst Beziehungen zwischen Fachbegriffen und antwortest nur mit JSON."
_SYSTEM_EN = "You extract relations between domain terms and answer with JSON only."

_USER_DE = """Im folgenden Abschnitt kommen diese Fachbegriffe vor:
{labels}

Benenne die Beziehungen, die der Text zwischen genau diesen Begriffen ausdrueckt.

Regeln:
- Subjekt und Objekt muessen woertlich aus der Liste stammen.
- "relation" ist ein kurzes Verb oder eine Verbalphrase in Grundform, etwa "enthaelt" oder "setzt voraus".
- Keine Ist-ein-Beziehungen ausgeben, die sind bereits erfasst.
- Nur Beziehungen, die der Abschnitt wirklich behauptet.
- Hoechstens {max_relations} Beziehungen.

Abschnitt: {heading}

Text:
\"\"\"
{text}
\"\"\"

Antworte als JSON:
{{"relations": [{{"subject": "...", "relation": "...", "object": "..."}}]}}"""

_USER_EN = """The following domain terms occur in the section below:
{labels}

Name the relations the text expresses between exactly these terms.

Rules:
- Subject and object must be taken verbatim from the list.
- "relation" is a short verb phrase in base form, such as "contains" or "requires".
- Do not emit is-a relations, they are already covered.
- Only relations the section actually asserts.
- At most {max_relations} relations.

Section: {heading}

Text:
\"\"\"
{text}
\"\"\"

Answer as JSON:
{{"relations": [{{"subject": "...", "relation": "...", "object": "..."}}]}}"""


def build_label_index(classes: Sequence[OntologyClass]) -> dict[str, str]:
    """Normalisiertes Label oder Alias auf die kanonische Klassen-ID abbilden."""
    index: dict[str, str] = {}
    for item in classes:
        for name in [item.label, *item.aliases]:
            key = normalize_label(name)
            if key:
                index.setdefault(key, item.id)
    return index


def chunk_class_map(
    mentions: Iterable[TermMention], label_index: dict[str, str]
) -> dict[str, set[str]]:
    """Je Chunk die Menge der dort belegten kanonischen Klassen."""
    mapping: dict[str, set[str]] = defaultdict(set)
    for mention in mentions:
        class_ref = label_index.get(normalize_label(mention.label))
        if class_ref:
            mapping[mention.evidence.chunk_id].add(class_ref)
    return mapping


def extract_relations(
    client: ChatClient,
    chunks: Sequence[Chunk],
    mentions: Sequence[TermMention],
    classes: Sequence[OntologyClass],
    profile: Profile,
    *,
    max_chunks: int | None = None,
    max_relations: int = 12,
    workers: int = 8,
) -> list[PropertyCandidate]:
    """Ein Aufruf je Chunk mit mindestens zwei belegten Klassen."""
    label_index = build_label_index(classes)
    by_chunk = chunk_class_map(mentions, label_index)
    by_id = {item.id: item for item in classes}
    chunk_lookup = {chunk.id: chunk for chunk in chunks}

    candidates = [
        chunk_id for chunk_id, refs in by_chunk.items() if len(refs) >= 2 and chunk_id in chunk_lookup
    ]
    # Dichte Abschnitte zuerst: sie tragen die meisten Beziehungen je Aufruf.
    candidates.sort(key=lambda chunk_id: -len(by_chunk[chunk_id]))
    if max_chunks is not None:
        candidates = candidates[:max_chunks]

    jobs: list[tuple[Chunk, list[OntologyClass]]] = []
    for chunk_id in candidates:
        members = [by_id[ref] for ref in sorted(by_chunk[chunk_id]) if ref in by_id]
        if len(members) >= 2:
            jobs.append((chunk_lookup[chunk_id], members))

    def ask(job: tuple[Chunk, list[OntologyClass]]) -> tuple[Chunk, list[tuple[str, str, str]]]:
        chunk, members = job
        return chunk, _ask_relations(client, chunk, members, profile, max_relations=max_relations)

    collected: dict[tuple[str, str, str], PropertyCandidate] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        # map haelt die Reihenfolge, damit dieselbe Eingabe dieselbe Belegzaehlung ergibt.
        for chunk, triples in pool.map(ask, jobs):
            for triple in triples:
                _merge(collected, triple, chunk)
    return sorted(collected.values(), key=lambda item: (-item.support, item.id))


def _ask_relations(
    client: ChatClient,
    chunk: Chunk,
    members: Sequence[OntologyClass],
    profile: Profile,
    *,
    max_relations: int,
) -> list[tuple[str, str, str]]:
    german = profile.language == "de"
    prompt = (_USER_DE if german else _USER_EN).format(
        labels="\n".join(f"- {item.label}" for item in members),
        heading=" > ".join(chunk.heading_path) or "-",
        text=chunk.text,
        max_relations=max_relations,
    )
    try:
        payload = complete_json(
            client, _SYSTEM_DE if german else _SYSTEM_EN, prompt, max_tokens=2048
        )
    except Exception:
        return []
    raw = payload.get("relations") if isinstance(payload, dict) else payload
    if not isinstance(raw, list):
        return []

    by_label = {item.label.casefold(): item.id for item in members}
    triples: list[tuple[str, str, str]] = []
    for entry in raw[:max_relations]:
        if not isinstance(entry, dict):
            continue
        subject = by_label.get(str(entry.get("subject", "")).strip().casefold())
        target = by_label.get(str(entry.get("object", "")).strip().casefold())
        relation = str(entry.get("relation", "")).strip()
        # Selbstbezuege und unbekannte Enden sind der haeufigste Modellfehler hier.
        if subject and target and relation and subject != target:
            triples.append((subject, relation[:80], target))
    return triples


def _merge(
    collected: dict[tuple[str, str, str], PropertyCandidate],
    triple: tuple[str, str, str],
    chunk: Chunk,
) -> None:
    domain, label, range_ = triple
    key = (domain, normalize_label(label), range_)
    evidence = Evidence(
        chunk_id=chunk.id,
        document=chunk.document,
        heading_path=list(chunk.heading_path),
    )
    existing = collected.get(key)
    if existing is None:
        collected[key] = PropertyCandidate(
            id=property_id(label),
            label=label,
            domain=domain,
            range=range_,
            support=1,
            evidence=[evidence],
        )
        return
    existing.support += 1
    if len(existing.evidence) < 5:
        existing.evidence.append(evidence)


def disambiguate(properties: Sequence[PropertyCandidate]) -> list[PropertyCandidate]:
    """Gleiche ID mit unterschiedlicher Signatur trennen.

    Zwei rdfs:domain-Angaben an derselben Property sind in OWL ein Schnitt, nicht
    eine Vereinigung -- ein stiller Modellierungsfehler. Darum bekommt jede
    abweichende Signatur eine eigene ID statt einer zweiten Domain.
    """
    by_id: dict[str, list[PropertyCandidate]] = defaultdict(list)
    for item in properties:
        by_id[item.id].append(item)

    result: list[PropertyCandidate] = []
    for identifier, group in by_id.items():
        signatures = {(item.domain, item.range) for item in group}
        if len(signatures) <= 1:
            result.extend(group)
            continue
        for index, item in enumerate(sorted(group, key=lambda entry: (-entry.support, entry.domain)), start=1):
            renamed = item.model_copy(deep=True)
            renamed.id = identifier if index == 1 else f"{identifier}_{index}"
            result.append(renamed)
    return sorted(result, key=lambda item: (-item.support, item.id))
