from typing import Literal

from .ontology import HardcodedOntology
from .ontology_dbpedia_core import DBPEDIA_CORE_ONTOLOGY
from .ontology_refined import HEAVY_REFINED_ONTOLOGY
from .ontology_small import SMALL_ONTOLOGY
from .ontology_yago45 import YAGO45_ONTOLOGY


OntologyKey = Literal["small", "refined", "yago45", "dbpedia"]

ONTOLOGIES: dict[str, HardcodedOntology] = {
    "small": SMALL_ONTOLOGY,
    "refined": HEAVY_REFINED_ONTOLOGY,
    "yago45": YAGO45_ONTOLOGY,
    "dbpedia": DBPEDIA_CORE_ONTOLOGY,
}


def get_ontology(key: OntologyKey) -> HardcodedOntology:
    try:
        return ONTOLOGIES[key]
    except KeyError as error:
        raise ValueError(f"Unknown ontology: {key!r}") from error
