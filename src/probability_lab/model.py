"""Generic model interface and a draw-aware Davidson-Elo chess baseline."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol

from probability_lab.canonical import semantic_id
from probability_lab.domain import (
    DomainValidationError,
    Outcome,
    WdlProbabilities,
    require_finite,
)


class ProbabilityModel(Protocol):
    """Minimal model contract reusable by future esports adapters."""

    @property
    def model_id(self) -> str: ...

    def parameters(self) -> dict[str, str]: ...

    def predict(self, side_a_rating: float, side_b_rating: float) -> WdlProbabilities: ...

    def update_ratings(
        self,
        side_a_rating: float,
        side_b_rating: float,
        outcome: Outcome,
        forecast: WdlProbabilities,
    ) -> tuple[float, float]: ...


def _number_text(value: float) -> str:
    return format(float(value), ".17g")


@dataclass(frozen=True, slots=True)
class DavidsonEloConfig:
    initial_rating: float = 1500.0
    rating_scale: float = 400.0
    k_factor: float = 20.0
    side_a_advantage: float = 35.0
    draw_parameter: float = 0.6

    def __post_init__(self) -> None:
        for field_name in (
            "initial_rating",
            "rating_scale",
            "k_factor",
            "side_a_advantage",
            "draw_parameter",
        ):
            object.__setattr__(self, field_name, require_finite(getattr(self, field_name), field_name))
        if self.rating_scale <= 0.0:
            raise DomainValidationError("rating_scale must be positive")
        if self.k_factor < 0.0:
            raise DomainValidationError("k_factor cannot be negative")
        if self.draw_parameter < 0.0:
            raise DomainValidationError("draw_parameter cannot be negative")

    def as_parameters(self) -> dict[str, str]:
        return {
            "draw_parameter": _number_text(self.draw_parameter),
            "initial_rating": _number_text(self.initial_rating),
            "k_factor": _number_text(self.k_factor),
            "rating_scale": _number_text(self.rating_scale),
            "side_a_advantage": _number_text(self.side_a_advantage),
        }


class DavidsonEloModel:
    """Davidson tie model over Elo-like latent ratings.

    With adjusted difference ``d = R_a - R_b + advantage`` and
    ``x = ln(10) * d / (2 * scale)``, the unnormalised weights are
    ``exp(x)``, ``2 * draw_parameter``, and ``exp(-x)``.
    """

    MODEL_FAMILY = "davidson-elo-v1"

    def __init__(self, config: DavidsonEloConfig | None = None) -> None:
        self.config = config or DavidsonEloConfig()
        self._parameters = self.config.as_parameters()
        self._model_id = semantic_id(self.MODEL_FAMILY, self._parameters)

    @property
    def model_id(self) -> str:
        return self._model_id

    def parameters(self) -> dict[str, str]:
        return dict(self._parameters)

    def predict(self, side_a_rating: float, side_b_rating: float) -> WdlProbabilities:
        side_a_rating = require_finite(side_a_rating, "side_a_rating")
        side_b_rating = require_finite(side_b_rating, "side_b_rating")
        difference = side_a_rating - side_b_rating + self.config.side_a_advantage
        log_a = math.log(10.0) * difference / (2.0 * self.config.rating_scale)
        log_b = -log_a
        log_draw = (
            math.log(2.0 * self.config.draw_parameter)
            if self.config.draw_parameter > 0.0
            else -math.inf
        )
        maximum = max(log_a, log_draw, log_b)
        weights = (
            math.exp(log_a - maximum),
            math.exp(log_draw - maximum) if math.isfinite(log_draw) else 0.0,
            math.exp(log_b - maximum),
        )
        denominator = sum(weights)
        return WdlProbabilities(
            side_a_win=weights[0] / denominator,
            draw=weights[1] / denominator,
            side_b_win=weights[2] / denominator,
        )

    def update_ratings(
        self,
        side_a_rating: float,
        side_b_rating: float,
        outcome: Outcome,
        forecast: WdlProbabilities,
    ) -> tuple[float, float]:
        side_a_rating = require_finite(side_a_rating, "side_a_rating")
        side_b_rating = require_finite(side_b_rating, "side_b_rating")
        actual_score = {
            Outcome.SIDE_A_WIN: 1.0,
            Outcome.DRAW: 0.5,
            Outcome.SIDE_B_WIN: 0.0,
        }[outcome]
        expected_score = forecast.side_a_win + 0.5 * forecast.draw
        adjustment = self.config.k_factor * (actual_score - expected_score)
        return side_a_rating + adjustment, side_b_rating - adjustment
