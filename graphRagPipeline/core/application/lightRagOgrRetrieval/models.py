from __future__ import annotations

from lightRag.models import LightRagRetrieval

from ontologyRetrieval.models import OntologyChannelDiagnostics


class LightRagOgrRetrieval(LightRagRetrieval):
    ontology: OntologyChannelDiagnostics = OntologyChannelDiagnostics()
