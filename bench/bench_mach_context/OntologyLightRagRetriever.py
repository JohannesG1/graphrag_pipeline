"""Benchmark adapters for isolated ERP LightRAG extensions."""

import requests

from PureNativeRetriever import DEFAULT_BASE_URL, TABLE_ROWS_MARKER


class _MachContextOntologyLightRagRetriever:
    endpoint_path = ""
    top_k_table_chunks = 0

    def __init__(self, base_url: str = DEFAULT_BASE_URL, timeout_seconds: float = 240,
                 enable_rerank: bool = True) -> None:
        if not 0 < timeout_seconds <= 600:
            raise ValueError("timeout_seconds must be in (0, 600]")
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.enable_rerank = enable_rerank

    def _method_payload(self) -> dict:
        raise NotImplementedError

    @property
    def retriever_config(self) -> dict:
        return {
            "endpoint_path": self.endpoint_path,
            "mode": "mix",
            "enable_typed_query": False,
            "enable_prior": False,
            "enable_ontology_channel": False,
            "answer_type": {"enabled": False},
            "timeout_seconds": self.timeout_seconds,
            **self._method_payload(),
        }

    def validate_endpoint(self) -> None:
        try:
            response = requests.get(f"{self.base_url}/openapi.json", timeout=10)
            response.raise_for_status()
            paths = response.json()["paths"]
        except (requests.RequestException, ValueError, KeyError) as error:
            raise RuntimeError(f"MACH LightRAG: Core unter {self.base_url} nicht pruefbar: {error}") from error
        if "post" not in paths.get(self.endpoint_path, {}):
            raise RuntimeError(
                f"MACH LightRAG: POST {self.endpoint_path} fehlt im laufenden Core "
                f"unter {self.base_url}. Core mit dem aktuellen Code neu starten und "
                "die base_url pruefen; Benchmark wurde vor den Fragen abgebrochen."
            )

    def retrieve(self, question: str, top_k: int) -> str:
        response = requests.post(
            f"{self.base_url}{self.endpoint_path}",
            json={
                "question": question, "mode": "mix", "top_k_chunks": top_k,
                "top_k_table_chunks": 0, "timeout_seconds": self.timeout_seconds,
                "enable_rerank": self.enable_rerank, **self._method_payload(),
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


class MachContextTypedLightRagRetriever(_MachContextOntologyLightRagRetriever):
    endpoint_path = "/meinERP/typed/lightRag/retrieve"

    def _method_payload(self) -> dict:
        return {"enable_typed_query": True}


class MachContextAnswerTypeLightRagRetriever(_MachContextOntologyLightRagRetriever):
    endpoint_path = "/meinERP/answerType/lightRag/retrieve"

    def _method_payload(self) -> dict:
        return {"answer_type": {"enabled": True}}


class MachContextPriorLightRagRetriever(_MachContextOntologyLightRagRetriever):
    endpoint_path = "/meinERP/prior/lightRag/retrieve"

    def _method_payload(self) -> dict:
        return {"enable_prior": True}


class MachContextEvidenceFusionLightRagRetriever(_MachContextOntologyLightRagRetriever):
    endpoint_path = "/meinERP/evidenceFusion/lightRag/retrieve"

    def _method_payload(self) -> dict:
        return {"enable_ontology_channel": True}
