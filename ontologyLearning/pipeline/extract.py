"""Stufe 1: Terme und Definitionen je Chunk.

Bewusst nur Extraktion, keine Abstraktion. Ein Chunk kennt seinen Kontext nicht,
also darf hier nichts entschieden werden, was den ganzen Korpus betrifft; das
passiert in `consolidate`.
"""

from __future__ import annotations

from typing import Sequence

from .llmio import ChatClient, complete_json
from .models import Chunk, Evidence, TermMention
from .profiles import Profile

_SYSTEM_DE = (
    "Du bist Ontologieingenieur und extrahierst Fachbegriffe aus technischer "
    "Dokumentation. Du antwortest ausschliesslich mit JSON."
)
_SYSTEM_EN = (
    "You are an ontology engineer extracting domain terms from text. "
    "You answer with JSON only."
)

_USER_DE = """{guidance}

Ordne jeden gefundenen Fachbegriff genau einer der folgenden Oberklassen zu:
{upper_classes}

Regeln:
- Nur Begriffe aufnehmen, die im Text tatsaechlich vorkommen.
- "kind" ist "class" fuer einen Begriffstyp und "individual" fuer eine benannte Einzelinstanz.
- "definition" nur fuellen, wenn der Text den Begriff erklaert; sonst leer lassen.
- "quote" ist ein woertlicher Ausschnitt von hoechstens 200 Zeichen.
- Keine Begriffe erfinden, keine Oberklasse ausserhalb der Liste verwenden.
- Hoechstens {max_terms} Begriffe.

Abschnitt: {heading}

Text:
\"\"\"
{text}
\"\"\"

Antworte als JSON:
{{"terms": [{{"label": "...", "upper_class": "...", "kind": "class|individual", "definition": "", "aliases": [], "quote": "..."}}]}}"""

_USER_EN = """{guidance}

Assign every extracted term to exactly one of these upper classes:
{upper_classes}

Rules:
- Only include terms that actually occur in the text.
- "kind" is "class" for a type and "individual" for a named instance.
- Fill "definition" only if the text explains the term; otherwise leave it empty.
- "quote" is a verbatim excerpt of at most 200 characters.
- Do not invent terms and do not use an upper class outside the list.
- At most {max_terms} terms.

Section: {heading}

Text:
\"\"\"
{text}
\"\"\"

Answer as JSON:
{{"terms": [{{"label": "...", "upper_class": "...", "kind": "class|individual", "definition": "", "aliases": [], "quote": "..."}}]}}"""


def build_prompt(chunk: Chunk, profile: Profile, *, max_terms: int = 25) -> tuple[str, str]:
    german = profile.language == "de"
    template = _USER_DE if german else _USER_EN
    system = _SYSTEM_DE if german else _SYSTEM_EN
    user = template.format(
        guidance=profile.guidance,
        upper_classes=profile.render_upper_classes(),
        heading=" > ".join(chunk.heading_path) or "-",
        text=chunk.text,
        max_terms=max_terms,
    )
    return system, user


def extract_chunk(
    client: ChatClient,
    chunk: Chunk,
    profile: Profile,
    *,
    max_terms: int = 25,
) -> list[TermMention]:
    """Ein Chunk, ein Aufruf. Unbrauchbare Eintraege werden still verworfen."""
    system, user = build_prompt(chunk, profile, max_terms=max_terms)
    payload = complete_json(client, system, user, max_tokens=3072)
    return parse_terms(payload, chunk, profile, max_terms=max_terms)


def parse_terms(
    payload: object,
    chunk: Chunk,
    profile: Profile,
    *,
    max_terms: int = 25,
) -> list[TermMention]:
    """Modellantwort in Modelle giessen und gegen die Oberklassen pruefen."""
    raw_terms = _terms_of(payload)
    allowed = set(profile.upper_class_ids)
    mentions: list[TermMention] = []
    seen: set[str] = set()

    for entry in raw_terms[: max_terms * 2]:
        if not isinstance(entry, dict):
            continue
        label = str(entry.get("label", "")).strip()
        upper = str(entry.get("upper_class", "")).strip()
        # Eine Halluzination auf der Oberklassenebene macht den Merge-Vertrag wertlos.
        if not label or upper not in allowed:
            continue
        key = label.casefold()
        if key in seen:
            continue
        seen.add(key)
        kind = str(entry.get("kind", "class")).strip().lower()
        mentions.append(
            TermMention(
                label=label,
                upper_class=upper,
                kind="individual" if kind == "individual" else "class",
                definition=str(entry.get("definition", "") or "").strip()[:600],
                aliases=_aliases_of(entry),
                evidence=Evidence(
                    chunk_id=chunk.id,
                    document=chunk.document,
                    heading_path=list(chunk.heading_path),
                    quote=str(entry.get("quote", "") or "").strip()[:200],
                ),
            )
        )
        if len(mentions) >= max_terms:
            break
    return mentions


def _terms_of(payload: object) -> Sequence[object]:
    if isinstance(payload, dict):
        for key in ("terms", "Terms", "items", "result"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
        return []
    if isinstance(payload, list):
        return payload
    return []


def _aliases_of(entry: dict) -> list[str]:
    raw = entry.get("aliases")
    if not isinstance(raw, list):
        return []
    result: list[str] = []
    for item in raw[:5]:
        text = str(item).strip()
        if text:
            result.append(text[:120])
    return result
