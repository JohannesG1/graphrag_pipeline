"""Adapts the ontology-constrained typed extractors to the sentence-level `.extract()`
interface the WikiNER benchmark uses, via a coarse mapping down to PER/ORG/LOC/MISC."""
from typing import List

from Indexing_onthologie.ontology import HardcodedOntology

from nerBenchmark.wikiNerTypeMapping import CoarsePrediction

# Root ontology classes that map onto WikiNER's coarse scheme; every other resolvable
# class (and the unresolved fallback) collapses to MISC, mirroring WikiNER's own
# catch-all bucket. Walking the lineage means every descendant (artist, city,
# sports_team, ...) inherits its root's bucket without listing it explicitly.
_COARSE_ROOTS = {
    "person": "PER",
    "organization": "ORG",
    "place": "LOC",
}


def toCoarseType(ontologyTypes: List[str], ontology: HardcodedOntology) -> str:
    """Maps the first resolvable ontology type's class lineage down to PER/ORG/LOC/MISC."""
    for typeKey in ontologyTypes:
        for ancestor in ontology.lineage(typeKey):
            if ancestor in _COARSE_ROOTS:
                return _COARSE_ROOTS[ancestor]
    return "MISC"


class TypedOntologyExtractorAdapter:
    """Wraps an OntologyGraphCreator/TwoStepOntologyGraphCreator as `.extract(text)`.

    Both creators share the same `create(text, title="") -> OntologyExtractedGraph`
    interface (the two-step creator is a documented drop-in for the single-step one),
    so this adapter works unchanged for either. Predictions are returned as
    `CoarsePrediction`, not `objects.TextEntity` - PER/ORG/LOC/MISC aren't valid
    `objects.EntityType` values, so `TextEntity` would reject them."""

    def __init__(self, creator, ontology: HardcodedOntology):
        self.creator = creator
        self.ontology = ontology

    def extract(self, text: str) -> List[CoarsePrediction]:
        graph = self.creator.create(text)
        entities = []
        for item in graph.entities:
            coarseType = toCoarseType(item.ontology_types, self.ontology)
            entities.append(
                CoarsePrediction(
                    name=item.name,
                    entityType=coarseType,
                    description=f"ontology_types={item.ontology_types}",
                )
            )
        return entities
