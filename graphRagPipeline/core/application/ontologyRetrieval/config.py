from __future__ import annotations

import os

from Indexing_onthologie.ontology import HEAVY_ONTOLOGY, HardcodedOntology
from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY


def get_retrieval_ontology() -> HardcodedOntology:
    """Resolve the ontology object and storage version as one configuration."""
    version = os.getenv(
        "ONTOLOGY_RETRIEVAL_VERSION", HEAVY_REFINED_ONTOLOGY.version
    ).strip()
    ontologies = {
        HEAVY_ONTOLOGY.version: HEAVY_ONTOLOGY,
        HEAVY_REFINED_ONTOLOGY.version: HEAVY_REFINED_ONTOLOGY,
    }
    try:
        return ontologies[version]
    except KeyError as error:
        raise ValueError(
            f"Unsupported ontology retrieval version: {version!r}"
        ) from error
