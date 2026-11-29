"""Maps the core's `EntityType` scheme (objects.EntityType) down to WikiNER's
coarse PER/ORG/LOC/MISC gold labels, so any extractor's native predictions can
be compared against WikiNER regardless of how fine-grained its own scheme is.

Also defines `CoarsePrediction`, a lightweight stand-in for `objects.TextEntity`
used wherever a predicted entityType (e.g. WikiNER's own PER/ORG/LOC/MISC, or an
already coarse-mapped value) would otherwise violate `objects.EntityType`'s
Literal - that Pydantic validation is meant for the core's own extraction
schema, not for this benchmark's gold-label vocabulary."""
from dataclasses import dataclass
from typing import List

_ENTITY_TYPE_TO_WIKINER = {
    "PERSON": "PER",
    "ORGANIZATION": "ORG",
    "LOCATION": "LOC",
    "GPE": "LOC",  # countries/cities/states are geopolitical; WikiNER files them under LOC
}


def toWikiNerCoarseType(entityType: str) -> str:
    """Everything without an explicit mapping (PRODUCT, EVENT, OTHER, ...) becomes MISC,
    mirroring WikiNER's own catch-all bucket."""
    return _ENTITY_TYPE_TO_WIKINER.get(entityType, "MISC")


@dataclass
class CoarsePrediction:
    name: str
    entityType: str  # always PER/ORG/LOC/MISC here
    description: str = ""


class WikiNerCoarseAdapter:
    """Wraps any core extractor exposing `.extract(text) -> List[TextEntity-like]`
    and coarse-maps each prediction's entityType down to WikiNER's PER/ORG/LOC/MISC."""

    def __init__(self, extractor):
        self.extractor = extractor

    def extract(self, text: str) -> List[CoarsePrediction]:
        predicted = self.extractor.extract(text)
        return [
            CoarsePrediction(
                name=item.name,
                entityType=toWikiNerCoarseType(item.entityType),
                description=getattr(item, "description", ""),
            )
            for item in predicted
        ]
