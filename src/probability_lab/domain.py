"""Validated domain objects shared by chess and future esports adapters."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import math
from types import MappingProxyType
from typing import Mapping


PROBABILITY_TOLERANCE = 1e-12


class DomainValidationError(ValueError):
    """Raised when an object would violate a probability-lab invariant."""


class Outcome(str, Enum):
    SIDE_A_WIN = "side_a_win"
    DRAW = "draw"
    SIDE_B_WIN = "side_b_win"


def require_nonempty(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DomainValidationError(f"{field_name} must be a non-empty string")
    return value.strip()


def require_utc(value: datetime, field_name: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise DomainValidationError(f"{field_name} must be timezone-aware UTC")
    if value.utcoffset() != timezone.utc.utcoffset(value):
        raise DomainValidationError(f"{field_name} must use UTC")
    return value


def utc_text(value: datetime) -> str:
    return require_utc(value, "datetime").isoformat().replace("+00:00", "Z")


def parse_utc_text(value: str, field_name: str = "datetime") -> datetime:
    require_nonempty(value, field_name)
    if not value.endswith("Z"):
        raise DomainValidationError(f"{field_name} must end with Z")
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as exc:
        raise DomainValidationError(f"{field_name} is not valid ISO-8601 UTC") from exc
    return require_utc(parsed, field_name)


def require_finite(value: float, field_name: str) -> float:
    converted = float(value)
    if not math.isfinite(converted):
        raise DomainValidationError(f"{field_name} must be finite")
    return converted


def _freeze_text_mapping(value: Mapping[str, str], field_name: str) -> Mapping[str, str]:
    frozen: dict[str, str] = {}
    for key, item in value.items():
        clean_key = require_nonempty(key, f"{field_name} key")
        if not isinstance(item, str):
            raise DomainValidationError(f"{field_name}[{clean_key!r}] must be a string")
        frozen[clean_key] = item
    return MappingProxyType(dict(sorted(frozen.items())))


@dataclass(frozen=True, slots=True)
class Competitor:
    competitor_id: str
    display_name: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "competitor_id", require_nonempty(self.competitor_id, "competitor_id"))
        object.__setattr__(self, "display_name", require_nonempty(self.display_name, "display_name"))


@dataclass(frozen=True, slots=True)
class MatchObservation:
    """A resolved source observation, not a pre-match signal.

    ``observed_at_utc`` is when the outcome becomes eligible to update model
    state. It may equal the event timestamp only under the documented
    forecast-first tie contract used for PGN backtests.
    """

    match_id: str
    source_id: str
    event_start_utc: datetime
    observed_at_utc: datetime
    side_a: Competitor
    side_b: Competitor
    outcome: Outcome
    metadata: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "match_id", require_nonempty(self.match_id, "match_id"))
        object.__setattr__(self, "source_id", require_nonempty(self.source_id, "source_id"))
        require_utc(self.event_start_utc, "event_start_utc")
        require_utc(self.observed_at_utc, "observed_at_utc")
        if self.observed_at_utc < self.event_start_utc:
            raise DomainValidationError("an outcome cannot be observed before its event starts")
        if self.side_a.competitor_id == self.side_b.competitor_id:
            raise DomainValidationError("a competitor cannot play itself")
        if not isinstance(self.outcome, Outcome):
            raise DomainValidationError("outcome must be an Outcome")
        object.__setattr__(self, "metadata", _freeze_text_mapping(self.metadata, "metadata"))


@dataclass(frozen=True, slots=True)
class PreMatchFeatureSnapshot:
    snapshot_id: str
    match_id: str
    model_id: str
    as_of_utc: datetime
    event_start_utc: datetime
    side_a_competitor_id: str
    side_b_competitor_id: str
    side_a_rating: float
    side_b_rating: float
    features: Mapping[str, str]

    def __post_init__(self) -> None:
        for field_name in (
            "snapshot_id",
            "match_id",
            "model_id",
            "side_a_competitor_id",
            "side_b_competitor_id",
        ):
            object.__setattr__(self, field_name, require_nonempty(getattr(self, field_name), field_name))
        require_utc(self.as_of_utc, "as_of_utc")
        require_utc(self.event_start_utc, "event_start_utc")
        if self.as_of_utc > self.event_start_utc:
            raise DomainValidationError("a feature snapshot cannot be later than the event")
        if self.side_a_competitor_id == self.side_b_competitor_id:
            raise DomainValidationError("snapshot competitors must differ")
        object.__setattr__(self, "side_a_rating", require_finite(self.side_a_rating, "side_a_rating"))
        object.__setattr__(self, "side_b_rating", require_finite(self.side_b_rating, "side_b_rating"))
        object.__setattr__(self, "features", _freeze_text_mapping(self.features, "features"))


@dataclass(frozen=True, slots=True)
class WdlProbabilities:
    side_a_win: float
    draw: float
    side_b_win: float

    def __post_init__(self) -> None:
        values = (
            require_finite(self.side_a_win, "side_a_win"),
            require_finite(self.draw, "draw"),
            require_finite(self.side_b_win, "side_b_win"),
        )
        if any(value < 0.0 for value in values):
            raise DomainValidationError("probabilities cannot be negative")
        if abs(sum(values) - 1.0) > PROBABILITY_TOLERANCE:
            raise DomainValidationError(
                f"probabilities must sum to one within {PROBABILITY_TOLERANCE:g}"
            )
        object.__setattr__(self, "side_a_win", values[0])
        object.__setattr__(self, "draw", values[1])
        object.__setattr__(self, "side_b_win", values[2])

    def for_outcome(self, outcome: Outcome) -> float:
        return {
            Outcome.SIDE_A_WIN: self.side_a_win,
            Outcome.DRAW: self.draw,
            Outcome.SIDE_B_WIN: self.side_b_win,
        }[outcome]

    def ordered(self) -> tuple[float, float, float]:
        return (self.side_a_win, self.draw, self.side_b_win)


@dataclass(frozen=True, slots=True)
class ProbabilityForecast:
    forecast_id: str
    match_id: str
    model_id: str
    snapshot_id: str
    as_of_utc: datetime
    event_start_utc: datetime
    probabilities: WdlProbabilities
    model_parameters: Mapping[str, str]

    def __post_init__(self) -> None:
        for field_name in ("forecast_id", "match_id", "model_id", "snapshot_id"):
            object.__setattr__(self, field_name, require_nonempty(getattr(self, field_name), field_name))
        require_utc(self.as_of_utc, "as_of_utc")
        require_utc(self.event_start_utc, "event_start_utc")
        if self.as_of_utc > self.event_start_utc:
            raise DomainValidationError("a forecast cannot be issued after the event starts")
        if not isinstance(self.probabilities, WdlProbabilities):
            raise DomainValidationError("probabilities must be WdlProbabilities")
        object.__setattr__(
            self,
            "model_parameters",
            _freeze_text_mapping(self.model_parameters, "model_parameters"),
        )


@dataclass(frozen=True, slots=True)
class ResolvedOutcome:
    match_id: str
    event_start_utc: datetime
    observed_at_utc: datetime
    outcome: Outcome

    def __post_init__(self) -> None:
        object.__setattr__(self, "match_id", require_nonempty(self.match_id, "match_id"))
        require_utc(self.event_start_utc, "event_start_utc")
        require_utc(self.observed_at_utc, "observed_at_utc")
        if self.observed_at_utc < self.event_start_utc:
            raise DomainValidationError("an outcome cannot be observed before its event starts")
        if not isinstance(self.outcome, Outcome):
            raise DomainValidationError("outcome must be an Outcome")
