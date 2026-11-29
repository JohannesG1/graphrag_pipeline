from __future__ import annotations

from typing import Any

from qasaBenchmark import QasaRetriever


class QasaOntologyRetriever(QasaRetriever):
    """Adapt `/qasaOntology/retrieve` to the shared HotpotQA benchmark contract.

    Erbt saemtliche QASA-Parameter und ergaenzt den Ontologiekanal. Die drei
    Zellen des Versuchsplans sind `off` (exakter No-op, auch ohne
    Predictor-Aufruf), `guided` und `permuted` als Negativkontrolle.

    Der Kanal wirkt nur zusammen mit `max_frontier_nodes`: ohne Deckel
    expandiert ohnehin jeder aktivierte Knoten, die Reihenfolge entscheidet
    dann nichts. Der Konstruktor lehnt diese Kombination deshalb ab, statt eine
    Nullzelle zu produzieren, die wie ein Befund aussieht.
    """

    endpoint_path = "/qasaOntology/retrieve"

    def __init__(
        self,
        *args: Any,
        ontology_mode: str = "guided",
        ontology_strength: float = 0.5,
        ontology_min_class_depth: int = 3,
        ontology_lineage_signal: float = 0.5,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if ontology_mode not in ("off", "guided", "permuted"):
            raise ValueError("ontology_mode must be off, guided or permuted")
        if ontology_strength < 0.0:
            raise ValueError("ontology_strength must not be negative")
        if ontology_min_class_depth < 0:
            raise ValueError("ontology_min_class_depth must not be negative")
        if not 0.0 <= ontology_lineage_signal <= 1.0:
            raise ValueError("ontology_lineage_signal must be in [0, 1]")
        if ontology_mode != "off" and not self.max_frontier_nodes:
            raise ValueError(
                "ontology_mode != off braucht max_frontier_nodes; ohne Deckel "
                "entscheidet die Frontier-Reihenfolge nichts"
            )
        self.ontology_mode = ontology_mode
        self.ontology_strength = ontology_strength
        self.ontology_min_class_depth = ontology_min_class_depth
        self.ontology_lineage_signal = ontology_lineage_signal

    def get_backend_name(self) -> str:
        return "qasaOnt"

    def getConfigInfo(self) -> str:
        parts = [super().getConfigInfo(), self.ontology_mode]
        if self.ontology_mode != "off":
            parts.append(f"str{_slug(self.ontology_strength)}")
            if self.ontology_min_class_depth != 3:
                parts.append(f"depth{self.ontology_min_class_depth}")
            if self.ontology_lineage_signal != 0.5:
                parts.append(f"lin{_slug(self.ontology_lineage_signal)}")
        return "_".join(parts)

    def _request_payload(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        payload = super()._request_payload(*args, **kwargs)
        payload.update(
            ontology_mode=self.ontology_mode,
            ontology_strength=self.ontology_strength,
            ontology_min_class_depth=self.ontology_min_class_depth,
            ontology_lineage_signal=self.ontology_lineage_signal,
        )
        return payload


def _slug(value: float | int) -> str:
    return str(value).replace(".", "p").rstrip("p0") or "0"
