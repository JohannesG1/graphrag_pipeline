from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from graphRagObjects import HybridKgRetrieval


@dataclass(frozen=True)
class AnswerTypeConfig:
    enabled: bool = True
    enable_selection: bool = True
    enable_filtering: bool = False
    render_types: bool = True
    min_typed_coverage: float = 0.5
    max_selectivity: float = 0.5
    protected_head_fraction: float = 0.2
    max_promoted_fraction: float = 0.2
    max_filtered_fraction: float = 0.2
    filter_bridge_hops: int = 2

    def __post_init__(self) -> None:
        _validate_fraction("min_typed_coverage", self.min_typed_coverage)
        _validate_fraction("max_selectivity", self.max_selectivity, zero=False)
        _validate_fraction(
            "protected_head_fraction", self.protected_head_fraction
        )
        _validate_fraction(
            "max_promoted_fraction", self.max_promoted_fraction
        )
        _validate_fraction(
            "max_filtered_fraction", self.max_filtered_fraction
        )
        if not isinstance(self.filter_bridge_hops, int) or not (
            0 <= self.filter_bridge_hops <= 10
        ):
            raise ValueError("filter_bridge_hops must be between 0 and 10")

    def as_payload(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "enable_selection": self.enable_selection,
            "enable_filtering": self.enable_filtering,
            "render_types": self.render_types,
            "min_typed_coverage": self.min_typed_coverage,
            "max_selectivity": self.max_selectivity,
            "protected_head_fraction": self.protected_head_fraction,
            "max_promoted_fraction": self.max_promoted_fraction,
            "max_filtered_fraction": self.max_filtered_fraction,
            "filter_bridge_hops": self.filter_bridge_hops,
        }

    def config_slugs(self) -> list[str]:
        if not self.enabled:
            return ["off"]
        slugs: list[str] = []
        if not self.enable_selection:
            slugs.append("noselection")
        if self.enable_filtering:
            slugs.append("filter")
        if not self.render_types:
            slugs.append("norender")
        defaults = AnswerTypeConfig()
        values = (
            ("coverage", self.min_typed_coverage, defaults.min_typed_coverage),
            ("selectivity", self.max_selectivity, defaults.max_selectivity),
            (
                "head",
                self.protected_head_fraction,
                defaults.protected_head_fraction,
            ),
            (
                "promote",
                self.max_promoted_fraction,
                defaults.max_promoted_fraction,
            ),
        )
        slugs.extend(
            f"{name}{_slug_number(value)}"
            for name, value, default in values
            if value != default
        )
        if self.enable_filtering:
            if self.max_filtered_fraction != defaults.max_filtered_fraction:
                slugs.append(
                    f"filtermax{_slug_number(self.max_filtered_fraction)}"
                )
            if self.filter_bridge_hops != defaults.filter_bridge_hops:
                slugs.append(f"bridge{self.filter_bridge_hops}")
        return slugs


def attach_answer_type_diagnostics(
    result: HybridKgRetrieval,
    payload: dict[str, Any],
) -> HybridKgRetrieval:
    diagnostics = payload.get("answer_type")
    if not isinstance(diagnostics, dict):
        raise ValueError("Answer-type response contains invalid diagnostics")
    return result.model_copy(update={"answer_type": diagnostics})


def _validate_fraction(name: str, value: float, zero: bool = True) -> None:
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(f"{name} must be between 0 and 1")
    if not zero and value == 0.0:
        raise ValueError(f"{name} must be greater than 0")


def _slug_number(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return str(value).replace(".", "p").replace("-", "m")
