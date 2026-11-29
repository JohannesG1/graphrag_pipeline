from __future__ import annotations

from typing import Literal

from pydantic import Field

from hippoRag2Ogr2Retrieval.models import OntologyQueryPlan
from hippoRag2Retrieval.models import HippoRag2Retrieval
from ontologyRetrieval.models import OntologyChannelDiagnostics


class HippoRag2Ogr3Diagnostics(OntologyChannelDiagnostics):
    strategy: Literal["typed_fact_seed_rescue"] = "typed_fact_seed_rescue"
    plan: OntologyQueryPlan | None = None
    planned_predicates: list[str] = Field(default_factory=list)
    planned_target_types: list[str] = Field(default_factory=list)
    native_relation_hits: int = 0
    typed_queries: int = 0
    typed_relation_hits: int = 0
    typed_relation_overlap: int = 0
    typed_relation_novel: int = 0
    ontology_seed_candidates: int = 0
    ontology_seed_nodes: int = 0
    native_seed_mass: float = 0.0
    ontology_seed_mass: float = 0.0
    ontology_seed_mass_fraction: float = 0.0


class HippoRag2Ogr3Retrieval(HippoRag2Retrieval):
    ontology: HippoRag2Ogr3Diagnostics = Field(
        default_factory=HippoRag2Ogr3Diagnostics
    )
