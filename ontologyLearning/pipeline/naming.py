"""Normalisierung und stabile Bezeichner.

Alle IDs werden deterministisch aus dem Label gebildet. Zwei Laeufe ueber
denselben Text erzeugen dieselbe Ontologie-IRI, sonst waeren Laeufe nicht
vergleichbar und ein Diff zwischen zwei Modulversionen waertlos.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata

_UMLAUTS = {"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue"}
_NON_WORD = re.compile(r"[^0-9A-Za-z]+")
_STOP_PREFIX = re.compile(
    r"^(der|die|das|den|dem|des|ein|eine|einen|einem|einer|the|a|an)\s+", re.IGNORECASE
)


def transliterate(value: str) -> str:
    for source, target in _UMLAUTS.items():
        value = value.replace(source, target)
    return unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")


def normalize_label(value: str) -> str:
    """Vergleichsform eines Labels: kleingeschrieben, ohne Artikel und Sonderzeichen."""
    cleaned = _STOP_PREFIX.sub("", (value or "").strip())
    cleaned = transliterate(cleaned).lower()
    return _NON_WORD.sub(" ", cleaned).strip()


def token_set(value: str) -> frozenset[str]:
    return frozenset(part for part in normalize_label(value).split() if len(part) > 1)


def head_token(value: str) -> str:
    """Kopfwort: im Deutschen und Englischen genuegt das letzte Token als Naeherung."""
    parts = normalize_label(value).split()
    return parts[-1] if parts else ""


def class_id(label: str) -> str:
    """CamelCase-ID mit Hash-Suffix bei Kollisionsgefahr durch Sonderzeichen."""
    parts = [part for part in _NON_WORD.split(transliterate(label).strip()) if part]
    if not parts:
        return "Klasse" + _digest(label)
    camel = "".join(part[:1].upper() + part[1:] for part in parts)
    if not camel[:1].isalpha():
        camel = "K" + camel
    return camel[:80]


def property_id(label: str) -> str:
    parts = [part for part in _NON_WORD.split(transliterate(label).strip()) if part]
    if not parts:
        return "relation" + _digest(label)
    head, *rest = parts
    camel = head.lower() + "".join(part[:1].upper() + part[1:] for part in rest)
    if not camel[:1].isalpha():
        camel = "p" + camel
    return camel[:80]


def _digest(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:8]


def block_keys(label: str, *, length: int = 4) -> set[str]:
    """Blockingschluessel eines Labels fuer den Kandidatenvergleich.

    Drei Sichten, weil keine allein genuegt: Kopfwort fuer mehrteilige Begriffe,
    Praefix und Suffix fuer deutsche Komposita, deren Kopf hinten steht. Der
    Schluessel ist kurz, damit "Beleg" und "Belegdokument" denselben Praefix
    ergeben -- Blocking braucht Recall, entschieden wird spaeter.
    """
    normalized = normalize_label(label)
    if not normalized:
        return set()
    joined = normalized.replace(" ", "")
    keys = {joined[:length], joined[-length:]}
    head = head_token(label)
    if head:
        keys.add(head[:length])
    return {key for key in keys if len(key) >= 3}
