
import requests
from graphRagObjects import HippoRagRetrieval

base_url = "http://127.0.0.1:8000"

class PureKGRetriever:

    def retrieve(
            self,
            question: str,
    ) -> HippoRagRetrieval:
        response = requests.get(
            f"{base_url}/pureKG/hippo_rag",
            params={
                "request": question,
            },
            headers={
                "accept": "application/json",
            },
            timeout=30,
        )

        response.raise_for_status()
        return HippoRagRetrieval.model_validate(response.json())