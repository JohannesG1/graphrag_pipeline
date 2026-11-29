"""Rein natives LightRAG / HippoRAG 2 auf dem MACH-Index.

Die `/meinERP`-Endpunkte durchsuchen standardmaessig zusaetzlich einen eigenen
Vektorindex nur ueber Tabellenzeilen (`top_k_table_chunks`, Default 3) und
stellen Treffer als `-----ERP Table Rows-----` vor den Kontext. Diese
Retriever schalten den Kanal ab (`top_k_table_chunks=0`): Tabellenzeilen
erreichen den Prompt nur noch als normale Chunks ueber das native Verfahren,
genau wie Fliesstext. `context` wird unveraendert weitergereicht.
"""

from typing import Any

import requests

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
TABLE_ROWS_MARKER = "-----ERP Table Rows-----"


class _MachContextPureNativeRetriever:
    endpoint_path = ""

    def __init__(self, base_url: str = DEFAULT_BASE_URL, timeout_seconds: float = 240,
                 enable_rerank: bool = True) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.enable_rerank = enable_rerank

    def _payload(self, question: str, top_k: int) -> dict[str, Any]:
        return {"question": question, "top_k_chunks": top_k, "top_k_table_chunks": 0,
                "enable_rerank": self.enable_rerank}

    def retrieve(self, question: str, top_k: int) -> str:
        response = requests.post(f"{self.base_url}{self.endpoint_path}", json=self._payload(question, top_k),
                                 timeout=self.timeout_seconds)
        response.raise_for_status()
        payload = response.json()
        context = payload["context"]
        # Fail fast: ein Core, der den Parameter ignoriert, liefert sonst still den Tabellenkanal mit.
        if payload.get("table_chunks") or TABLE_ROWS_MARKER in context:
            raise RuntimeError("Core ignoriert top_k_table_chunks=0: separater Tabellenkanal ist im Kontext")
        return context


class MachContextPureLightRagRetriever(_MachContextPureNativeRetriever):
    """Natives LightRAG (mix) ohne separaten Tabellenkanal."""

    endpoint_path = "/meinERP/lightRag/retrieve"


class MachContextPureHippoRag2Retriever(_MachContextPureNativeRetriever):
    """Natives HippoRAG 2 ohne separaten Tabellenkanal."""

    endpoint_path = "/meinERP/hippoRag2/retrieve"
