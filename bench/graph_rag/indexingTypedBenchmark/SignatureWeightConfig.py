from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from graphRagObjects import HybridKgRetrieval


MODES = ("off", "signature", "permuted")


@dataclass(frozen=True)
class SignatureWeightConfig:
    """Benchmarkseitige Fassung von `SignatureWeightSettings` des Cores.

    Drei Zellen gehoeren zusammen und muessen im selben Sweep laufen:
    `off` (Kontrolle, exakter No-op), `signature` (Wirkzelle) und `permuted`
    (Kontrolle mit bedeutungslosen Klassen). Ohne die dritte laesst sich ein
    Gewinn nicht von "eine zusaetzliche Scoring-Dimension hilft" trennen.
    """

    mode: str = "signature"
    answer_tail_boost: float = 0.6
    answer_head_boost: float = 0.2
    mismatch_penalty: float = 0.3
    comparison_same_class_boost: float = 0.3
    min_multiplier: float = 0.5
    max_multiplier: float = 3.0
    permutation_seed: int = 20260904

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        for name in (
            "answer_tail_boost",
            "answer_head_boost",
            "comparison_same_class_boost",
        ):
            _validate_non_negative(name, getattr(self, name))
        _validate_fraction("mismatch_penalty", self.mismatch_penalty)
        if not 0.0 < self.min_multiplier <= 1.0:
            raise ValueError("min_multiplier must be in (0, 1]")
        if self.max_multiplier < 1.0:
            raise ValueError("max_multiplier must be at least 1")
        if self.min_multiplier > self.max_multiplier:
            raise ValueError("min_multiplier must not exceed max_multiplier")

    def as_payload(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "answer_tail_boost": self.answer_tail_boost,
            "answer_head_boost": self.answer_head_boost,
            "mismatch_penalty": self.mismatch_penalty,
            "comparison_same_class_boost": self.comparison_same_class_boost,
            "min_multiplier": self.min_multiplier,
            "max_multiplier": self.max_multiplier,
            "permutation_seed": self.permutation_seed,
        }

    def config_slugs(self) -> list[str]:
        """Der Modus steht immer im Namen, die Parameter nur wenn abweichend.

        Dieselbe Regel wie beim Faktenblock: eine Kontroll- und eine Wirkzelle
        duerfen niemals denselben Dateinamen tragen.
        """
        if self.mode == "off":
            return ["sigoff"]
        slugs = ["sigperm" if self.mode == "permuted" else "sig"]
        defaults = SignatureWeightConfig()
        values = (
            ("t", self.answer_tail_boost, defaults.answer_tail_boost),
            ("h", self.answer_head_boost, defaults.answer_head_boost),
            ("m", self.mismatch_penalty, defaults.mismatch_penalty),
            (
                "c",
                self.comparison_same_class_boost,
                defaults.comparison_same_class_boost,
            ),
            ("lo", self.min_multiplier, defaults.min_multiplier),
            ("hi", self.max_multiplier, defaults.max_multiplier),
        )
        slugs.extend(
            f"{name}{_slug_number(value)}"
            for name, value, default in values
            if value != default
        )
        if (
            self.mode == "permuted"
            and self.permutation_seed != defaults.permutation_seed
        ):
            slugs.append(f"seed{self.permutation_seed}")
        return slugs


def attach_signature_weight_diagnostics(
    result: HybridKgRetrieval,
    payload: dict[str, Any],
) -> HybridKgRetrieval:
    diagnostics = payload.get("signature_weights")
    if not isinstance(diagnostics, dict):
        raise ValueError(
            "Signature-weight response contains invalid diagnostics"
        )
    return result.model_copy(update={"signature_weights": diagnostics})


def _validate_fraction(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(f"{name} must be between 0 and 1")


def _validate_non_negative(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must not be negative")


def _slug_number(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return str(value).replace(".", "p").replace("-", "m")
