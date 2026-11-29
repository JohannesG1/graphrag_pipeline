from __future__ import annotations

from dataclasses import dataclass

from .models import AdmittedAssertion, RetrievalAssertion


@dataclass(frozen=True)
class GateDecision:
    admitted: bool
    weight: float
    reason: str


@dataclass(frozen=True)
class AssertionGate:
    """Qualitätsgate für den zusätzlichen Ontologiekanal.

    Das Gate wird ausschliesslich auf den Ontologiekanal angewandt. Es entfernt
    weder eine native LightRAG-Kante noch einen HippoRAG-2-Seed. Grund: Der
    Grounding-Abgleich ist ein exakter Teilstringvergleich und hat eine reale
    False-Negative-Rate; ein hartes Gate über das Gesamtretrieval würde
    Ontologiequalität mit einem Messfehler der Belegprüfung verwechseln.

    Jede Lockerung ist eine eigene Ablation und darf nicht zusammen mit einer
    anderen aktiviert werden, sonst ist nicht trennbar, ob eine Wirkung aus der
    Ontologie oder aus zusätzlicher Graphdichte stammt."""

    require_grounded: bool = True
    allow_domain_range_violation: bool = False
    allow_validation_fallback: bool = True
    allow_fallback_predicate: bool = False
    fallback_weight: float = 0.5
    relation_fallback_predicate: str = "related_to"

    def __post_init__(self) -> None:
        if not 0.0 < self.fallback_weight <= 1.0:
            raise ValueError("fallback_weight must be in (0, 1]")

    def decide(self, assertion: RetrievalAssertion) -> GateDecision:
        if self.require_grounded and assertion.evidence_status != "grounded":
            return GateDecision(False, 0.0, "unverified")
        if (
            assertion.validation_status == "domain_range_violation"
            and not self.allow_domain_range_violation
        ):
            return GateDecision(False, 0.0, "domain_range_violation")
        if (
            assertion.validation_status == "fallback"
            and not self.allow_validation_fallback
        ):
            return GateDecision(False, 0.0, "validation_fallback")
        if (
            assertion.predicate == self.relation_fallback_predicate
            and not self.allow_fallback_predicate
        ):
            return GateDecision(False, 0.0, "fallback_predicate")
        weight = (
            self.fallback_weight
            if assertion.validation_status == "fallback"
            else 1.0
        )
        return GateDecision(True, weight, "admitted")


def admit(
    assertions: list[RetrievalAssertion],
    gate: AssertionGate,
    matched_by: str,
) -> tuple[list[AdmittedAssertion], dict[str, int]]:
    """Wendet das Gate an und zählt die Ablehnungsgründe getrennt."""
    admitted: list[AdmittedAssertion] = []
    counts = {
        "unverified": 0,
        "domain_range_violation": 0,
        "validation_fallback": 0,
        "fallback_predicate": 0,
    }
    for assertion in assertions:
        decision = gate.decide(assertion)
        if not decision.admitted:
            counts[decision.reason] = counts.get(decision.reason, 0) + 1
            continue
        admitted.append(
            AdmittedAssertion(
                assertion=assertion,
                weight=decision.weight,
                matched_by=[matched_by],
            )
        )
    return admitted, counts
