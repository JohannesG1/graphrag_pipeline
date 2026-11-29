from typing import Literal


OntologyKey = Literal["small", "refined", "yago45", "dbpedia"]


def validate_ontology(value: OntologyKey) -> OntologyKey:
    if value not in ("small", "refined", "yago45", "dbpedia"):
        raise ValueError(f"Unknown ontology: {value!r}")
    return value
