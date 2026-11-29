from __future__ import annotations

from typing import Any

from graphRagObjects import HybridKgRetrieval
from hippoRag2Benchmark.HippoRag2Retriever import HippoRag2Retriever

from .AnswerTypeConfig import AnswerTypeConfig, attach_answer_type_diagnostics
from .ontology import OntologyKey, validate_ontology
from .SignatureWeightConfig import (
    SignatureWeightConfig,
    attach_signature_weight_diagnostics,
)


DEFAULT_PRIOR_RESTART_WEIGHT = 0.1


class HippoRag2UnifiedRetriever(HippoRag2Retriever):
    """Benchmarkadapter fuer die kombinierte Ontologiesteuerung.

    Der Endpunkt fuehrt Pfad-Prior (Restartvektor), Signaturgewichte
    (Uebergangsmatrix) und Antworttyp-Gate (Ergebnisliste) in einem Lauf. Jede
    Stufe ist einzeln abschaltbar, und die Ablation gehoert in denselben
    Sweep: nur wenn `restart0_sigoff_atoff` mitlaeuft, ist ein Effekt der
    Kombination von einem Effekt des typisierten Index zu trennen.

    `question_type` und `answer_type` sind Uebersteuerungen fuer die
    Obergrenzenzelle mit HotpotQAs Goldlabel; nicht gesetzt heisst, der Core
    sagt beides selbst vorher - einmal fuer alle Stufen.
    """

    endpoint_path = "/indexingTyped/unified/hippoRag2/retrieve"

    def __init__(
        self,
        *args: Any,
        ontology: OntologyKey = "refined",
        enable_typed_query: bool = True,
        prior_restart_weight: float = DEFAULT_PRIOR_RESTART_WEIGHT,
        signature_weight_config: SignatureWeightConfig | None = None,
        answer_type_config: AnswerTypeConfig | None = None,
        question_type: str | None = None,
        answer_type: str | None = None,
        **kwargs: Any,
    ) -> None:
        if not 0.0 <= prior_restart_weight <= 1.0:
            raise ValueError("prior_restart_weight must be between 0 and 1")
        self.ontology = validate_ontology(ontology)
        super().__init__(*args, **kwargs)
        self.enable_typed_query = enable_typed_query
        self.prior_restart_weight = prior_restart_weight
        self.signature_weight_config = (
            signature_weight_config or SignatureWeightConfig()
        )
        self.answer_type_config = answer_type_config or AnswerTypeConfig()
        self.question_type = question_type
        self.answer_type = answer_type

    def get_backend_name(self) -> str:
        return "hippo2Unified"

    def getConfigInfo(self) -> str:
        """Alle drei Stufen stehen immer im Namen, auch beim Default.

        Eine Kontrollzelle und eine Wirkzelle duerfen niemals denselben
        Dateinamen tragen - und hier gibt es drei Schalter statt einem.
        """
        parts = [super().getConfigInfo(), f"ontology-{self.ontology}"]
        if not self.enable_typed_query:
            parts.append("off")
        parts.append(f"restart{_slug_number(self.prior_restart_weight)}")
        parts.extend(self.signature_weight_config.config_slugs())
        if not self.answer_type_config.enabled:
            parts.append("atoff")
        else:
            parts.append("at")
            parts.extend(self.answer_type_config.config_slugs())
        if self.question_type is not None:
            parts.append(f"qt{self.question_type}")
        if self.answer_type is not None:
            parts.append(f"gold{self.answer_type}")
        return "_".join(parts)

    def _request_payload(
        self,
        question: str,
        top_k_documents: int,
    ) -> dict[str, Any]:
        payload = super()._request_payload(question, top_k_documents)
        payload["ontology"] = self.ontology
        payload["enable_typed_query"] = self.enable_typed_query
        payload["prior_restart_weight"] = self.prior_restart_weight
        payload["signature_weights"] = self.signature_weight_config.as_payload()
        payload["answer_type"] = self.answer_type_config.as_payload()
        if self.question_type is not None:
            payload["question_type"] = self.question_type
        if self.answer_type is not None:
            payload["answer_type_override"] = self.answer_type
        return payload

    @staticmethod
    def _to_benchmark_retrieval(
        question: str,
        payload: dict[str, Any],
    ) -> HybridKgRetrieval:
        result = HippoRag2Retriever._to_benchmark_retrieval(question, payload)
        prior = payload.get("prior")
        if prior is not None and not isinstance(prior, dict):
            raise ValueError("Unified response contains invalid prior diagnostics")
        result = result.model_copy(update={"prior": prior})
        result = attach_signature_weight_diagnostics(result, payload)
        return attach_answer_type_diagnostics(result, payload)


def _slug_number(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return str(value).replace(".", "p").replace("-", "m")
