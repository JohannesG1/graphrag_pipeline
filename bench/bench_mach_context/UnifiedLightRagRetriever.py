"""MACH Unified LightRAG with the ERP ontology and an optional table channel."""

import requests


class MachContextUnifiedLightRagRetriever:
    endpoint_path = "/meinERP/unified/lightRag/retrieve"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8001",
        top_k_table_chunks: int = 0,
        timeout_seconds: float = 240,
        enable_rerank: bool = True,
    ) -> None:
        if not 0 <= top_k_table_chunks <= 20:
            raise ValueError("top_k_table_chunks must be between 0 and 20")
        self.base_url = base_url.rstrip("/")
        self.top_k_table_chunks = top_k_table_chunks
        self.timeout_seconds = timeout_seconds
        self.enable_rerank = enable_rerank

    def validate_endpoint(self) -> None:
        """Reject an outdated Core before scheduling retrieval or answer calls."""
        try:
            response = requests.get(f"{self.base_url}/openapi.json", timeout=10)
            response.raise_for_status()
            paths = response.json()["paths"]
        except (requests.RequestException, ValueError, KeyError) as error:
            raise RuntimeError(
                f"MACH Unified LightRAG: Core unter {self.base_url} nicht pruefbar: {error}"
            ) from error
        if "post" not in paths.get(self.endpoint_path, {}):
            raise RuntimeError(
                f"MACH Unified LightRAG: POST {self.endpoint_path} fehlt im laufenden Core "
                f"unter {self.base_url}. Core mit dem aktuellen Code neu starten und "
                "die base_url pruefen; Benchmark wurde vor den Fragen abgebrochen."
            )

    def retrieve(self, question: str, top_k: int) -> str:
        response = requests.post(
            f"{self.base_url}{self.endpoint_path}",
            json={
                "question": question,
                "top_k_chunks": top_k,
                "top_k_table_chunks": self.top_k_table_chunks,
                "timeout_seconds": self.timeout_seconds,
                "enable_rerank": self.enable_rerank,
            },
            timeout=self.timeout_seconds + 30,
        )
        response.raise_for_status()
        return response.json()["context"]


class MachContextParallelUnifiedLightRagRetriever(MachContextUnifiedLightRagRetriever):
    """Same request against the endpoint that runs query analysis and prior concurrently."""

    endpoint_path = "/meinERP/unified/lightRag/parallel/retrieve"
