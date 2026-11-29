from __future__ import annotations

from collections.abc import Mapping, Sequence

from pydantic import BaseModel, Field


DEFAULT_RRF_CONSTANT = 60


class FusedItem(BaseModel):
    id: str
    score: float
    channels: list[str] = Field(default_factory=list)


def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[str]],
    weights: Mapping[str, float] | None = None,
    constant: int = DEFAULT_RRF_CONSTANT,
) -> list[FusedItem]:
    """Rangfusion statt Score-Addition.

    Kosinusähnlichkeit, PPR-Masse und Gate-Gewicht liegen auf unterschiedlichen
    Skalen; sie zu addieren setzt willkürliche Umrechnungsfaktoren voraus. RRF
    braucht nur die Rangfolge je Kanal. Der Startwert 60 stammt aus Cormack et
    al. (SIGIR 2009), wo ungewichtete RRF gelernte Rangfusion schlägt - deshalb
    startet die erste Version mit gleichen Gewichten.

    Deterministisch: Bei gleichem Score entscheidet die ID, damit zwei Läufe
    mit identischem Index dieselbe Reihenfolge liefern."""
    if constant < 1:
        raise ValueError("constant must be at least 1")
    scores: dict[str, float] = {}
    channels: dict[str, list[str]] = {}
    for channel, ordered_ids in rankings.items():
        weight = 1.0 if weights is None else weights.get(channel, 1.0)
        if weight <= 0.0:
            continue
        seen: set[str] = set()
        rank = 0
        for item_id in ordered_ids:
            if item_id in seen:
                continue
            seen.add(item_id)
            rank += 1
            scores[item_id] = scores.get(item_id, 0.0) + weight / (
                constant + rank
            )
            channels.setdefault(item_id, []).append(channel)
    return [
        FusedItem(id=item_id, score=scores[item_id], channels=channels[item_id])
        for item_id in sorted(scores, key=lambda key: (-scores[key], key))
    ]


def round_robin_unique(*rankings: Sequence[str]) -> list[str]:
    """Reihum je ein Element pro Liste, Duplikate fallen weg.

    Gleiche Regel wie LightRAGs Mix-Modus, damit die Kontrollvariante ohne
    Ontologiekanal exakt dieselbe Reihenfolge liefert."""
    result: list[str] = []
    seen: set[str] = set()
    for position in range(max((len(item) for item in rankings), default=0)):
        for ranking in rankings:
            if position >= len(ranking):
                continue
            item_id = ranking[position]
            if item_id in seen:
                continue
            seen.add(item_id)
            result.append(item_id)
    return result
