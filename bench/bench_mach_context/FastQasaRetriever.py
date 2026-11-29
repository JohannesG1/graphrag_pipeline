"""Native QASA with bounded expansion and one Top-k for text and table chunks."""

import requests

from PureNativeRetriever import DEFAULT_BASE_URL, TABLE_ROWS_MARKER


class MachContextFastQasaRetriever:
    endpoint_path = "/meinERP/qasa/fast/retrieve"
    top_k_table_chunks = 0

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        timeout_seconds: float = 150,
        enable_rerank: bool = True,
        max_frontier_nodes: int = 25,
    ) -> None:
        if not 0 < timeout_seconds <= 600:
            raise ValueError("timeout_seconds must be in (0, 600]")
        if not 1 <= max_frontier_nodes <= 100_000:
            raise ValueError("max_frontier_nodes must be between 1 and 100000")
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.enable_rerank = enable_rerank
        self.max_frontier_nodes = max_frontier_nodes

    def validate_endpoint(self) -> None:
        """Reject an outdated Core before scheduling benchmark questions."""
        try:
            response = requests.get(f"{self.base_url}/openapi.json", timeout=10)
            response.raise_for_status()
            paths = response.json()["paths"]
        except (requests.RequestException, ValueError, KeyError) as error:
            raise RuntimeError(
                f"MACH Fast QASA: Core unter {self.base_url} nicht pruefbar: {error}"
            ) from error
        if "post" not in paths.get(self.endpoint_path, {}):
            raise RuntimeError(
                f"MACH Fast QASA: POST {self.endpoint_path} fehlt im laufenden Core "
                f"unter {self.base_url}. Core mit dem aktuellen Code neu starten und "
                "die base_url pruefen; Benchmark wurde vor den Fragen abgebrochen."
            )

    def retrieve(self, question: str, top_k: int) -> str:
        response = requests.post(
            f"{self.base_url}{self.endpoint_path}",
            json={
                "question": question,
                "top_k_chunks": top_k,
                "top_k_table_chunks": 0,
                "max_frontier_nodes": self.max_frontier_nodes,
                "timeout_seconds": self.timeout_seconds,
                "enable_rerank": self.enable_rerank,
            },
            timeout=self.timeout_seconds + 30,
        )
        response.raise_for_status()
        payload = response.json()
        context = payload["context"]
        if payload.get("table_chunks") or TABLE_ROWS_MARKER in context:
            raise RuntimeError("Core ignoriert top_k_table_chunks=0: separater Tabellenkanal ist im Kontext")
        if len(payload["chunks"]) > top_k:
            raise RuntimeError("Core ueberschreitet das gemeinsame Top-k fuer Text- und Tabellenchunks")
        return context
