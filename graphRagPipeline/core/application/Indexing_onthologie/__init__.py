"""Ontology-constrained indexing for the shared LightRAG graph."""

from .ontology import HardcodedOntology

__all__ = ["HardcodedOntology", "OntologyIndexer"]



def __getattr__(name: str):
    if name == "OntologyIndexer":
        from .indexing import OntologyIndexer

        return OntologyIndexer
    raise AttributeError(name)
