from __future__ import annotations

from lightRagOffTheShelveBenchmark.LightRagRetriever import LightRagRetriever


class LightRagPriorRetriever(LightRagRetriever):
    """Benchmark adapter for LightRAG with the ontology prior."""

    endpoint_path = "/indexingTyped/prior/retrieve"

    def get_backend_name(self) -> str:
        return "lightPrior"
