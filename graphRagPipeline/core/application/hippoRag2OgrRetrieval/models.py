from __future__ import annotations

from pydantic import Field

from hippoRag2Retrieval.models import (
    HippoRag2RankedChunk,
    HippoRag2Retrieval,
)

from ontologyRetrieval.models import OntologyChannelDiagnostics


class HippoRag2OgrRankedChunk(HippoRag2RankedChunk):
    # Welche Kanäle den Chunk vorgeschlagen haben - ohne das ist ein Effekt
    # des Ontologiekanals nicht von einem PPR-Effekt zu unterscheiden.
    channels: list[str] = Field(default_factory=list)
    assertion_ids: list[str] = Field(default_factory=list)


class HippoRag2OgrRetrieval(HippoRag2Retrieval):
    chunks: list[HippoRag2OgrRankedChunk] = Field(default_factory=list)
    ontology: OntologyChannelDiagnostics = OntologyChannelDiagnostics()
