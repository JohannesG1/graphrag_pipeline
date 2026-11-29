from __future__ import annotations

from typing import Any

from qasaBenchmark import QasaRetriever


class QasaOntologyFastRetriever(QasaRetriever):
    """Adapt `/qasaOntologyFast/retrieve` to the shared HotpotQA benchmark contract.

    Erbt sämtliche QASA-Parameter und ergänzt die zwei Filterkanäle. Mit beiden
    aus ist die Zelle der exakte native Pfad und dient als Kontrolle.

    Der Kantenfilter verlässt die native `RELATED`-Schicht: Paare ohne
    typisiertes Gegenstück - gemessen 16,4 % - sind dann nicht erreichbar. Das
    steht im Konfignamen, damit eine solche Zelle nicht versehentlich als
    gleichwertig zur Kontrolle gelesen wird.
    """

    endpoint_path = "/qasaOntologyFast/retrieve"

    def __init__(
        self,
        *args: Any,
        ontology_node_filter: bool = False,
        ontology_edge_filter: bool = False,
        ontology_min_class_depth: int = 3,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if ontology_min_class_depth < 0:
            raise ValueError("ontology_min_class_depth must not be negative")
        self.ontology_node_filter = ontology_node_filter
        self.ontology_edge_filter = ontology_edge_filter
        self.ontology_min_class_depth = ontology_min_class_depth

    def get_backend_name(self) -> str:
        return "qasaOntFast"

    def getConfigInfo(self) -> str:
        kanal = {
            (False, False): "nofilter",
            (True, False): "node",
            (False, True): "edge",
            (True, True): "nodeedge",
        }[(self.ontology_node_filter, self.ontology_edge_filter)]
        parts = [super().getConfigInfo(), kanal]
        if kanal != "nofilter" and self.ontology_min_class_depth != 3:
            parts.append(f"depth{self.ontology_min_class_depth}")
        return "_".join(parts)

    def _request_payload(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        payload = super()._request_payload(*args, **kwargs)
        payload.update(
            ontology_node_filter=self.ontology_node_filter,
            ontology_edge_filter=self.ontology_edge_filter,
            ontology_min_class_depth=self.ontology_min_class_depth,
        )
        return payload
