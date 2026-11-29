"""Ein Chat-Client ohne Netz: erkennt die Stufe am geforderten JSON-Schluessel."""

from __future__ import annotations

import json
from typing import Sequence


class FakeChatClient:
    """Antwortet deterministisch; `calls` haelt die Prompts fuer Zusicherungen."""

    def __init__(self, terms: dict[str, list[dict]] | None = None) -> None:
        self.terms = terms or {}
        self.calls: list[str] = []

    def complete(
        self,
        messages: Sequence[dict],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        user = messages[-1]["content"]
        self.calls.append(user)
        if '"terms"' in user:
            return json.dumps({"terms": self._terms_for(user)})
        if '"groups"' in user:
            return json.dumps({"groups": self._groups_for(user)})
        if '"edges"' in user:
            return json.dumps({"edges": self._edges_for(user)})
        if '"relations"' in user:
            return json.dumps({"relations": self._relations_for(user)})
        return "{}"

    def _terms_for(self, prompt: str) -> list[dict]:
        for marker, payload in self.terms.items():
            if marker in prompt:
                return payload
        return []

    def _groups_for(self, prompt: str) -> list[dict]:
        labels = _listed_labels(prompt)
        # Varianten mit gemeinsamem Kopfwort werden zusammengefasst.
        if {"Beleg", "Belegdokument"} <= set(labels):
            return [{"canonical": "Beleg", "members": ["Beleg", "Belegdokument"]}]
        return []

    def _edges_for(self, prompt: str) -> list[dict]:
        labels = set(_listed_labels(prompt))
        edges = []
        if {"Eingangsrechnung", "Beleg"} <= labels:
            edges.append({"child": "Eingangsrechnung", "parent": "Beleg"})
        if {"Ausgangsrechnung", "Beleg"} <= labels:
            edges.append({"child": "Ausgangsrechnung", "parent": "Beleg"})
        return edges

    def _relations_for(self, prompt: str) -> list[dict]:
        labels = set(_listed_labels(prompt))
        if {"Rechnungspruefung", "Eingangsrechnung"} <= labels:
            return [
                {
                    "subject": "Rechnungspruefung",
                    "relation": "verarbeitet",
                    "object": "Eingangsrechnung",
                }
            ]
        return []


def _listed_labels(prompt: str) -> list[str]:
    labels = []
    for line in prompt.splitlines():
        stripped = line.strip()
        if stripped.startswith("- "):
            labels.append(stripped[2:].split(":")[0].strip())
    return labels
