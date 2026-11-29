"""MACH HippoRAG 2 variants with isolated ontology retrieval components."""

import requests

from PureNativeRetriever import DEFAULT_BASE_URL, TABLE_ROWS_MARKER


class _MachContextOntologyHippoRag2Retriever:
    endpoint_path = ""
    top_k_table_chunks = 0
    enable_prior = False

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
            "enable_prior": self.enable_prior,
            "timeout_seconds": self.timeout_seconds,
            **self._method_payload(),
        }

    def validate_endpoint(self) -> None:
        try:
            response = requests.get(f"{self.base_url}/openapi.json", timeout=10)
            response.raise_for_status()
            paths = response.json()["paths"]
        except (requests.RequestException, ValueError, KeyError) as error:
            raise RuntimeError(f"MACH HippoRAG 2: Core unter {self.base_url} nicht pruefbar: {error}") from error
        if "post" not in paths.get(self.endpoint_path, {}):
            raise RuntimeError(
                f"MACH HippoRAG 2: POST {self.endpoint_path} fehlt im laufenden Core "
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
                "timeout_seconds": self.timeout_seconds,
                "enable_rerank": self.enable_rerank,
                **self._method_payload(),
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


class MachContextPriorHippoRag2Retriever(_MachContextOntologyHippoRag2Retriever):
    """ERP path prior in the PPR restart, without typed queries or ATFA."""

    endpoint_path = "/meinERP/prior/hippoRag2/retrieve"

    def __init__(self, base_url: str = DEFAULT_BASE_URL, timeout_seconds: float = 240,
                 enable_rerank: bool = True, prior_restart_weight: float = 0.1) -> None:
        super().__init__(base_url, timeout_seconds, enable_rerank)
        if not 0 <= prior_restart_weight <= 1:
            raise ValueError("prior_restart_weight must be in [0, 1]")
        self.prior_restart_weight = prior_restart_weight

    @property
    def enable_prior(self) -> bool:
        return self.prior_restart_weight > 0

    def _method_payload(self) -> dict:
        return {"enable_typed_query": False, "prior_restart_weight": self.prior_restart_weight}


class MachContextSignatureWeightHippoRag2Retriever(_MachContextOntologyHippoRag2Retriever):
    """Signature weighting of PPR edges, with native fact queries."""

    endpoint_path = "/meinERP/signatureWeights/hippoRag2/retrieve"

    def _method_payload(self) -> dict:
        return {"enable_typed_query": False, "signature_weights": {"mode": "signature"}}


class MachContextTypedHippoRag2Retriever(_MachContextOntologyHippoRag2Retriever):
    """Additive typed fact query without answer-type context selection."""

    endpoint_path = "/meinERP/typed/hippoRag2/retrieve"

    def _method_payload(self) -> dict:
        return {"enable_typed_query": True}


class MachContextTypedAnswerTypeHippoRag2Retriever(_MachContextOntologyHippoRag2Retriever):
    """Additive typed fact query followed by answer-type context selection."""

    endpoint_path = "/meinERP/answerType/hippoRag2/retrieve"

    def _method_payload(self) -> dict:
        return {"enable_typed_query": True, "answer_type": {"enabled": True}}
