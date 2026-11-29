import requests


class MachContextUnifiedHippoRag2Retriever:
    def __init__(self, base_url: str = "http://127.0.0.1:8001", enable_rerank: bool = True) -> None:
        self.base_url = base_url.rstrip("/")
        self.enable_rerank = enable_rerank

    def retrieve(self, question: str, top_k: int) -> str:
        response = requests.post(
            f"{self.base_url}/meinERP/unified/hippoRag2/retrieve",
            json={"question": question, "top_k_chunks": top_k, "enable_rerank": self.enable_rerank},
            timeout=240,
        )
        response.raise_for_status()
        return response.json()["context"]
