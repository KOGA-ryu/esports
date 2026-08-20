"""Leakage-safe player-history features for chronological probability models.

This module deliberately stops at a source-neutral library boundary.  Upstream
adapters provide immutable per-player observations, including post-event
measurements.  The compiler exposes those measurements only through aggregates
of games whose outcomes were already observable before the target game began.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import json
import math
import os
from pathlib import Path
import re
import tempfile
from types import MappingProxyType
from typing import Any, Iterable, Iterator, Mapping, TextIO

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.domain import (
    DomainValidationError,
    parse_utc_text,
    require_nonempty,
    require_utc,
    utc_text,
)


OBSERVATION_SCHEMA = "esports-probability-lab/player-game-observation/v1"
SNAPSHOT_SCHEMA = "esports-probability-lab/chronological-feature-snapshot/v1"
PARQUET_SCHEMA = "esports-probability-lab/chronological-feature-table/v1"
OBSERVATION_RECORD_TYPE = "player_game_observation"
SNAPSHOT_RECORD_TYPE = "chronological_feature_snapshot"
FEATURE_COMPILER_VERSION = "chronological-player-features-v1"
ROLLING_WINDOWS = (10, 50, 200)

MAX_JSONL_LINE_BYTES = 1024 * 1024
MAX_JSONL_TOTAL_BYTES = 64 * 1024 * 1024
MAX_JSONL_RECORDS = 100_000
MAX_PERFORMANCE_METRICS = 128

_FEATURE_NAME = re.compile(r"[a-z][a-z0-9_.-]{0,63}")
_NUMERIC_FEATURE_NAME = re.compile(r"[a-z][a-z0-9_.-]{0,191}")
_TIME_CLASS = re.compile(r"[a-z][a-z0-9_-]{0,31}")


class OptionalParquetDependencyError(RuntimeError):
    """Raised before writing when the optional PyArrow dependency is absent."""


class PlayerColor(str, Enum):
    WHITE = "white"
    BLACK = "black"


class PlayerOutcome(str, Enum):
    WIN = "win"
    DRAW = "draw"
    LOSS = "loss"

    @property
    def score(self) -> float:
        return {
            PlayerOutcome.WIN: 1.0,
            PlayerOutcome.DRAW: 0.5,
            PlayerOutcome.LOSS: 0.0,
        }[self]


def _bounded_text(value: object, field_name: str, *, maximum: int = 512) -> str:
    clean = require_nonempty(value, field_name) if isinstance(value, str) else None
    if clean is None:
        raise DomainValidationError(f"{field_name} must be a non-empty string")
    if len(clean) > maximum:
        raise DomainValidationError(f"{field_name} exceeds {maximum} characters")
    return clean


def _finite_number(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DomainValidationError(f"{field_name} must be a JSON number")
    try:
        converted = float(value)
    except (OverflowError, ValueError) as exc:
        raise DomainValidationError(f"{field_name} must be finite") from exc
    if not math.isfinite(converted):
        raise DomainValidationError(f"{field_name} must be finite")
    return converted


def _positive_rating(value: object, field_name: str) -> float:
    converted = _finite_number(value, field_name)
    if not 0.0 < converted <= 100_000.0:
        raise DomainValidationError(f"{field_name} must be positive and at most 100000")
    return converted


def _feature_name(value: object, field_name: str) -> str:
    clean = _bounded_text(value, field_name, maximum=64)
    if _FEATURE_NAME.fullmatch(clean) is None:
        raise DomainValidationError(
            f"{field_name} must be a lowercase feature identifier"
        )
    return clean


def _freeze_numeric_mapping(
    value: Mapping[str, float], field_name: str
) -> Mapping[str, float]:
    if not isinstance(value, Mapping):
        raise DomainValidationError(f"{field_name} must be an object")
    frozen: dict[str, float] = {}
    for raw_key, raw_value in value.items():
        key = _bounded_text(raw_key, f"{field_name} key", maximum=192)
        if _NUMERIC_FEATURE_NAME.fullmatch(key) is None:
            raise DomainValidationError(
                f"{field_name} key must be a lowercase numeric-feature identifier"
            )
        if key in frozen:
            raise DomainValidationError(f"{field_name} contains duplicate key {key}")
        frozen[key] = _finite_number(raw_value, f"{field_name}[{key!r}]")
    if len(frozen) > MAX_PERFORMANCE_METRICS * 32:
        raise DomainValidationError(f"{field_name} contains too many values")
    return MappingProxyType(dict(sorted(frozen.items())))


def _strict_keys(
    value: Mapping[str, Any], required: frozenset[str], field_name: str
) -> None:
    missing = required - value.keys()
    extra = value.keys() - required
    if missing:
        raise DomainValidationError(
            f"{field_name} is missing fields: {', '.join(sorted(missing))}"
        )
    if extra:
        raise DomainValidationError(
            f"{field_name} has unsupported fields: {', '.join(sorted(extra))}"
        )


def _mapping(value: object, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise DomainValidationError(f"{field_name} must be a string-keyed object")
    return value


def _string_array(value: object, field_name: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise DomainValidationError(f"{field_name} must be an array")
    items = tuple(_bounded_text(item, f"{field_name} item") for item in value)
    if len(set(items)) != len(items):
        raise DomainValidationError(f"{field_name} cannot contain duplicates")
    return items


@dataclass(frozen=True, slots=True)
class PlayerGameObservation:
    """One resolved game from one tracked player's perspective.

    ``performance_measurements`` are current-game, post-event facts.  They are
    never copied into this game's pregame feature snapshot.
    """

    source_game_id: str
    tracked_player: str
    opponent: str
    color: PlayerColor
    event_start_utc: datetime
    observed_at_utc: datetime
    postgame_rating: float
    opponent_postgame_rating: float
    time_class: str
    time_control: str
    outcome: PlayerOutcome
    performance_measurements: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for field_name in ("source_game_id", "tracked_player", "opponent"):
            object.__setattr__(
                self,
                field_name,
                _bounded_text(getattr(self, field_name), field_name),
            )
        if self.tracked_player == self.opponent:
            raise DomainValidationError("tracked_player and opponent must differ")
        if not isinstance(self.color, PlayerColor):
            raise DomainValidationError("color must be PlayerColor")
        require_utc(self.event_start_utc, "event_start_utc")
        require_utc(self.observed_at_utc, "observed_at_utc")
        if self.observed_at_utc < self.event_start_utc:
            raise DomainValidationError("a game cannot be observed before it starts")
        object.__setattr__(
            self,
            "postgame_rating",
            _positive_rating(self.postgame_rating, "postgame_rating"),
        )
        object.__setattr__(
            self,
            "opponent_postgame_rating",
            _positive_rating(
                self.opponent_postgame_rating, "opponent_postgame_rating"
            ),
        )
        time_class = _bounded_text(self.time_class, "time_class", maximum=32)
        if _TIME_CLASS.fullmatch(time_class) is None:
            raise DomainValidationError("time_class must be a lowercase identifier")
        object.__setattr__(self, "time_class", time_class)
        object.__setattr__(
            self,
            "time_control",
            _bounded_text(self.time_control, "time_control", maximum=128),
        )
        if not isinstance(self.outcome, PlayerOutcome):
            raise DomainValidationError("outcome must be PlayerOutcome")
        measurements = _freeze_numeric_mapping(
            self.performance_measurements, "performance_measurements"
        )
        if len(measurements) > MAX_PERFORMANCE_METRICS:
            raise DomainValidationError("too many performance measurements")
        object.__setattr__(self, "performance_measurements", measurements)

    @property
    def logical_id(self) -> str:
        return semantic_id(
            "player-game-logical-v1",
            {
                "source_game_id": self.source_game_id,
                "tracked_player": self.tracked_player,
            },
        )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "color": self.color.value,
            "event_start_utc": utc_text(self.event_start_utc),
            "logical_id": self.logical_id,
            "observed_at_utc": utc_text(self.observed_at_utc),
            "opponent": self.opponent,
            "opponent_postgame_rating": self.opponent_postgame_rating,
            "outcome": self.outcome.value,
            "performance_measurements": dict(self.performance_measurements),
            "postgame_rating": self.postgame_rating,
            "source_game_id": self.source_game_id,
            "time_class": self.time_class,
            "time_control": self.time_control,
            "tracked_player": self.tracked_player,
        }

    @property
    def observation_id(self) -> str:
        return semantic_id("player-game-observation-v1", self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {
            **self._content_mapping(),
            "observation_id": self.observation_id,
            "record_type": OBSERVATION_RECORD_TYPE,
            "schema": OBSERVATION_SCHEMA,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "PlayerGameObservation":
        required = frozenset(
            {
                "color",
                "event_start_utc",
                "logical_id",
                "observation_id",
                "observed_at_utc",
                "opponent",
                "opponent_postgame_rating",
                "outcome",
                "performance_measurements",
                "postgame_rating",
                "record_type",
                "schema",
                "source_game_id",
                "time_class",
                "time_control",
                "tracked_player",
            }
        )
        _strict_keys(value, required, "observation record")
        if value["schema"] != OBSERVATION_SCHEMA:
            raise DomainValidationError("unsupported observation schema")
        if value["record_type"] != OBSERVATION_RECORD_TYPE:
            raise DomainValidationError("record_type is not player_game_observation")
        try:
            color = PlayerColor(value["color"])
            outcome = PlayerOutcome(value["outcome"])
        except (TypeError, ValueError) as exc:
            raise DomainValidationError("unsupported color or outcome") from exc
        observation = cls(
            source_game_id=_bounded_text(value["source_game_id"], "source_game_id"),
            tracked_player=_bounded_text(value["tracked_player"], "tracked_player"),
            opponent=_bounded_text(value["opponent"], "opponent"),
            color=color,
            event_start_utc=parse_utc_text(
                _bounded_text(value["event_start_utc"], "event_start_utc"),
                "event_start_utc",
            ),
            observed_at_utc=parse_utc_text(
                _bounded_text(value["observed_at_utc"], "observed_at_utc"),
                "observed_at_utc",
            ),
            postgame_rating=_positive_rating(
                value["postgame_rating"], "postgame_rating"
            ),
            opponent_postgame_rating=_positive_rating(
                value["opponent_postgame_rating"], "opponent_postgame_rating"
            ),
            time_class=_bounded_text(value["time_class"], "time_class"),
            time_control=_bounded_text(value["time_control"], "time_control"),
            outcome=outcome,
            performance_measurements=_freeze_numeric_mapping(
                _mapping(value["performance_measurements"], "performance_measurements"),
                "performance_measurements",
            ),
        )
        if value["logical_id"] != observation.logical_id:
            raise DomainValidationError("logical_id does not match the observation key")
        if value["observation_id"] != observation.observation_id:
            raise DomainValidationError("observation_id does not match record content")
        return observation


@dataclass(frozen=True, slots=True)
class FeatureCompilerConfig:
    """Versioned feature vocabulary and shrinkage policy."""

    performance_metric_names: tuple[str, ...] = ()
    rolling_windows: tuple[int, ...] = ROLLING_WINDOWS
    time_class_history_limit: int = 200
    opponent_history_limit: int = 200
    head_to_head_prior_strength: float = 20.0
    rating_scale: float = 400.0
    internal_initial_rating: float = 1500.0
    internal_k_factor: float = 20.0

    def __post_init__(self) -> None:
        names = tuple(
            _feature_name(name, "performance_metric_names item")
            for name in self.performance_metric_names
        )
        if len(names) > MAX_PERFORMANCE_METRICS:
            raise DomainValidationError("too many configured performance metrics")
        if len(set(names)) != len(names):
            raise DomainValidationError("performance_metric_names contains duplicates")
        object.__setattr__(self, "performance_metric_names", tuple(sorted(names)))
        if self.rolling_windows != ROLLING_WINDOWS:
            raise DomainValidationError("rolling_windows must be exactly (10, 50, 200)")
        for value, name in (
            (self.time_class_history_limit, "time_class_history_limit"),
            (self.opponent_history_limit, "opponent_history_limit"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 10_000:
                raise DomainValidationError(f"{name} must be an integer from 1 to 10000")
        prior = _finite_number(
            self.head_to_head_prior_strength, "head_to_head_prior_strength"
        )
        if not 0.0 < prior <= 1_000_000.0:
            raise DomainValidationError(
                "head_to_head_prior_strength must be positive and at most 1000000"
            )
        object.__setattr__(self, "head_to_head_prior_strength", prior)
        scale = _finite_number(self.rating_scale, "rating_scale")
        if not 1.0 <= scale <= 100_000.0:
            raise DomainValidationError("rating_scale must be from 1 to 100000")
        object.__setattr__(self, "rating_scale", scale)
        initial = _positive_rating(self.internal_initial_rating, "internal_initial_rating")
        object.__setattr__(self, "internal_initial_rating", initial)
        k_factor = _finite_number(self.internal_k_factor, "internal_k_factor")
        if not 0.0 < k_factor <= 1_000.0:
            raise DomainValidationError("internal_k_factor must be positive and at most 1000")
        object.__setattr__(self, "internal_k_factor", k_factor)

    def to_mapping(self) -> dict[str, object]:
        return {
            "feature_compiler_version": FEATURE_COMPILER_VERSION,
            "head_to_head_prior_strength": self.head_to_head_prior_strength,
            "internal_initial_rating": self.internal_initial_rating,
            "internal_k_factor": self.internal_k_factor,
            "opponent_history_limit": self.opponent_history_limit,
            "performance_metric_names": list(self.performance_metric_names),
            "rating_scale": self.rating_scale,
            "rolling_windows": list(self.rolling_windows),
            "time_class_history_limit": self.time_class_history_limit,
        }

    @property
    def compiler_id(self) -> str:
        return semantic_id("chronological-feature-compiler-v1", self.to_mapping())

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "FeatureCompilerConfig":
        required = frozenset(
            {
                "feature_compiler_version",
                "head_to_head_prior_strength",
                "internal_initial_rating",
                "internal_k_factor",
                "opponent_history_limit",
                "performance_metric_names",
                "rating_scale",
                "rolling_windows",
                "time_class_history_limit",
            }
        )
        _strict_keys(value, required, "compiler config")
        if value["feature_compiler_version"] != FEATURE_COMPILER_VERSION:
            raise DomainValidationError("unsupported feature compiler version")
        names = _string_array(value["performance_metric_names"], "performance_metric_names")
        windows = value["rolling_windows"]
        if not isinstance(windows, list) or any(
            isinstance(item, bool) or not isinstance(item, int) for item in windows
        ):
            raise DomainValidationError("rolling_windows must be an integer array")
        return cls(
            performance_metric_names=names,
            rolling_windows=tuple(windows),
            time_class_history_limit=value["time_class_history_limit"],
            opponent_history_limit=value["opponent_history_limit"],
            head_to_head_prior_strength=value["head_to_head_prior_strength"],
            rating_scale=value["rating_scale"],
            internal_initial_rating=value["internal_initial_rating"],
            internal_k_factor=value["internal_k_factor"],
        )


def _aggregate_feature_names(prefix: str, config: FeatureCompilerConfig) -> set[str]:
    names = {
        f"{prefix}.count",
        f"{prefix}.missing",
        f"{prefix}.score_mean",
        f"{prefix}.win_rate",
        f"{prefix}.draw_rate",
        f"{prefix}.loss_rate",
        f"{prefix}.baseline_residual_mean",
    }
    for metric in config.performance_metric_names:
        names.update(
            {
                f"{prefix}.performance.{metric}.count",
                f"{prefix}.performance.{metric}.missing",
                f"{prefix}.performance.{metric}.mean",
            }
        )
    return names


def expected_numeric_feature_names(config: FeatureCompilerConfig) -> frozenset[str]:
    names = {
        "target.baseline_expected_score",
        "target.is_white",
        "target.opponent_pregame_rating",
        "target.opponent_rating_from_observation",
        "target.opponent_rating_history_count",
        "target.opponent_rating_same_time_class",
        "target.rating_difference",
        "target.tracked_pregame_rating",
        "target.tracked_rating_from_observation",
        "target.tracked_rating_history_count",
        "target.tracked_rating_same_time_class",
        "history.eligible_count",
        "history.eligible_missing",
        "history.opponent.h2h_prior_strength",
        "history.opponent.h2h_residual_count",
        "history.opponent.h2h_residual_shrunk",
        "history.opponent.h2h_shrinkage_weight",
    }
    for window in config.rolling_windows:
        names.update(_aggregate_feature_names(f"history.all.w{window}", config))
    names.update(
        _aggregate_feature_names(
            f"history.time_class.w{config.time_class_history_limit}", config
        )
    )
    names.update(
        _aggregate_feature_names(
            f"history.opponent.w{config.opponent_history_limit}", config
        )
    )
    return frozenset(names)


@dataclass(frozen=True, slots=True)
class ChronologicalFeatureSnapshot:
    """A supervised row whose feature mapping is strictly pregame."""

    target_observation_id: str
    source_game_id: str
    tracked_player: str
    opponent: str
    color: PlayerColor
    event_start_utc: datetime
    observed_at_utc: datetime
    time_class: str
    time_control: str
    outcome: PlayerOutcome
    compiler_config: FeatureCompilerConfig
    history_observation_ids: tuple[str, ...]
    rating_observation_ids: tuple[str, ...]
    numeric_features: Mapping[str, float]

    def __post_init__(self) -> None:
        for field_name in (
            "target_observation_id",
            "source_game_id",
            "tracked_player",
            "opponent",
        ):
            object.__setattr__(
                self,
                field_name,
                _bounded_text(getattr(self, field_name), field_name),
            )
        if self.tracked_player == self.opponent:
            raise DomainValidationError("snapshot players must differ")
        if not isinstance(self.color, PlayerColor):
            raise DomainValidationError("snapshot color must be PlayerColor")
        if not isinstance(self.outcome, PlayerOutcome):
            raise DomainValidationError("snapshot outcome must be PlayerOutcome")
        if not isinstance(self.compiler_config, FeatureCompilerConfig):
            raise DomainValidationError("compiler_config must be FeatureCompilerConfig")
        require_utc(self.event_start_utc, "event_start_utc")
        require_utc(self.observed_at_utc, "observed_at_utc")
        if self.observed_at_utc < self.event_start_utc:
            raise DomainValidationError("snapshot outcome cannot precede its event")
        time_class = _bounded_text(self.time_class, "time_class", maximum=32)
        if _TIME_CLASS.fullmatch(time_class) is None:
            raise DomainValidationError("time_class must be a lowercase identifier")
        object.__setattr__(self, "time_class", time_class)
        object.__setattr__(
            self,
            "time_control",
            _bounded_text(self.time_control, "time_control", maximum=128),
        )
        history = tuple(
            _bounded_text(item, "history_observation_ids item")
            for item in self.history_observation_ids
        )
        if len(set(history)) != len(history):
            raise DomainValidationError("history_observation_ids contains duplicates")
        object.__setattr__(self, "history_observation_ids", history)
        rating_history = tuple(
            _bounded_text(item, "rating_observation_ids item")
            for item in self.rating_observation_ids
        )
        if len(set(rating_history)) != len(rating_history):
            raise DomainValidationError("rating_observation_ids contains duplicates")
        object.__setattr__(self, "rating_observation_ids", rating_history)
        features = _freeze_numeric_mapping(self.numeric_features, "numeric_features")
        expected = expected_numeric_feature_names(self.compiler_config)
        if features.keys() != expected:
            missing = expected - features.keys()
            extra = features.keys() - expected
            details = []
            if missing:
                details.append(f"missing {', '.join(sorted(missing))}")
            if extra:
                details.append(f"unsupported {', '.join(sorted(extra))}")
            raise DomainValidationError(
                "numeric_features do not match compiler vocabulary: " + "; ".join(details)
            )
        object.__setattr__(self, "numeric_features", features)

    @property
    def compiler_id(self) -> str:
        return self.compiler_config.compiler_id

    def _content_mapping(self) -> dict[str, object]:
        return {
            "color": self.color.value,
            "compiler_config": self.compiler_config.to_mapping(),
            "compiler_id": self.compiler_id,
            "event_start_utc": utc_text(self.event_start_utc),
            "history_observation_ids": list(self.history_observation_ids),
            "numeric_features": dict(self.numeric_features),
            "observed_at_utc": utc_text(self.observed_at_utc),
            "opponent": self.opponent,
            "outcome": self.outcome.value,
            "rating_observation_ids": list(self.rating_observation_ids),
            "source_game_id": self.source_game_id,
            "target_observation_id": self.target_observation_id,
            "time_class": self.time_class,
            "time_control": self.time_control,
            "tracked_player": self.tracked_player,
        }

    @property
    def snapshot_id(self) -> str:
        return semantic_id("chronological-feature-snapshot-v1", self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {
            **self._content_mapping(),
            "record_type": SNAPSHOT_RECORD_TYPE,
            "schema": SNAPSHOT_SCHEMA,
            "snapshot_id": self.snapshot_id,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ChronologicalFeatureSnapshot":
        required = frozenset(
            {
                "color",
                "compiler_config",
                "compiler_id",
                "event_start_utc",
                "history_observation_ids",
                "numeric_features",
                "observed_at_utc",
                "opponent",
                "outcome",
                "rating_observation_ids",
                "record_type",
                "schema",
                "snapshot_id",
                "source_game_id",
                "target_observation_id",
                "time_class",
                "time_control",
                "tracked_player",
            }
        )
        _strict_keys(value, required, "snapshot record")
        if value["schema"] != SNAPSHOT_SCHEMA:
            raise DomainValidationError("unsupported snapshot schema")
        if value["record_type"] != SNAPSHOT_RECORD_TYPE:
            raise DomainValidationError("record_type is not chronological_feature_snapshot")
        try:
            color = PlayerColor(value["color"])
            outcome = PlayerOutcome(value["outcome"])
        except (TypeError, ValueError) as exc:
            raise DomainValidationError("unsupported snapshot color or outcome") from exc
        config = FeatureCompilerConfig.from_mapping(
            _mapping(value["compiler_config"], "compiler_config")
        )
        if value["compiler_id"] != config.compiler_id:
            raise DomainValidationError("compiler_id does not match compiler_config")
        snapshot = cls(
            target_observation_id=_bounded_text(
                value["target_observation_id"], "target_observation_id"
            ),
            source_game_id=_bounded_text(value["source_game_id"], "source_game_id"),
            tracked_player=_bounded_text(value["tracked_player"], "tracked_player"),
            opponent=_bounded_text(value["opponent"], "opponent"),
            color=color,
            event_start_utc=parse_utc_text(
                _bounded_text(value["event_start_utc"], "event_start_utc"),
                "event_start_utc",
            ),
            observed_at_utc=parse_utc_text(
                _bounded_text(value["observed_at_utc"], "observed_at_utc"),
                "observed_at_utc",
            ),
            time_class=_bounded_text(value["time_class"], "time_class"),
            time_control=_bounded_text(value["time_control"], "time_control"),
            outcome=outcome,
            compiler_config=config,
            history_observation_ids=_string_array(
                value["history_observation_ids"], "history_observation_ids"
            ),
            rating_observation_ids=_string_array(
                value["rating_observation_ids"], "rating_observation_ids"
            ),
            numeric_features=_freeze_numeric_mapping(
                _mapping(value["numeric_features"], "numeric_features"),
                "numeric_features",
            ),
        )
        if value["snapshot_id"] != snapshot.snapshot_id:
            raise DomainValidationError("snapshot_id does not match record content")
        return snapshot


@dataclass(frozen=True, slots=True)
class ModelFeatureRow:
    """Stable model seam; labels remain separate from feature mappings."""

    snapshot_id: str
    event_start_utc: datetime
    target_observation_id: str
    tracked_player: str
    numeric_features: Mapping[str, float]
    categorical_features: Mapping[str, str]
    resolved_outcome: PlayerOutcome
    outcome_observed_at_utc: datetime

    def __post_init__(self) -> None:
        for field_name in ("snapshot_id", "target_observation_id", "tracked_player"):
            object.__setattr__(
                self, field_name, _bounded_text(getattr(self, field_name), field_name)
            )
        require_utc(self.event_start_utc, "event_start_utc")
        require_utc(self.outcome_observed_at_utc, "outcome_observed_at_utc")
        if self.outcome_observed_at_utc < self.event_start_utc:
            raise DomainValidationError("model-row outcome cannot precede the event")
        if not isinstance(self.resolved_outcome, PlayerOutcome):
            raise DomainValidationError("resolved_outcome must be PlayerOutcome")
        object.__setattr__(
            self,
            "numeric_features",
            _freeze_numeric_mapping(self.numeric_features, "numeric_features"),
        )
        if not isinstance(self.categorical_features, Mapping):
            raise DomainValidationError("categorical_features must be an object")
        categories = {
            _feature_name(key, "categorical feature key"): _bounded_text(
                value, f"categorical_features[{key!r}]", maximum=128
            )
            for key, value in self.categorical_features.items()
        }
        object.__setattr__(
            self, "categorical_features", MappingProxyType(dict(sorted(categories.items())))
        )


def model_feature_rows(
    snapshots: Iterable[ChronologicalFeatureSnapshot],
) -> tuple[ModelFeatureRow, ...]:
    """Return deterministic model inputs with the supervised label explicit."""

    ordered = _validate_snapshots(snapshots)
    return tuple(
        ModelFeatureRow(
            snapshot_id=item.snapshot_id,
            event_start_utc=item.event_start_utc,
            target_observation_id=item.target_observation_id,
            tracked_player=item.tracked_player,
            numeric_features=item.numeric_features,
            categorical_features={
                "target.color": item.color.value,
                "target.time_class": item.time_class,
                "target.time_control": item.time_control,
            },
            resolved_outcome=item.outcome,
            outcome_observed_at_utc=item.observed_at_utc,
        )
        for item in ordered
    )


def _elo_expected_score(rating: float, opponent_rating: float, scale: float) -> float:
    exponent = -(rating - opponent_rating) / scale
    try:
        return 1.0 / (1.0 + math.pow(10.0, exponent))
    except OverflowError:
        return 0.0 if exponent > 0.0 else 1.0


def _history_sort_key(
    observation: PlayerGameObservation,
) -> tuple[datetime, datetime, str, str]:
    return (
        observation.observed_at_utc,
        observation.event_start_utc,
        observation.source_game_id,
        observation.observation_id,
    )


def _target_sort_key(
    observation: PlayerGameObservation,
) -> tuple[datetime, str, str, str]:
    return (
        observation.event_start_utc,
        observation.tracked_player,
        observation.source_game_id,
        observation.observation_id,
    )


def _validate_paired_perspectives(observations: tuple[PlayerGameObservation, ...]) -> None:
    games: dict[str, list[PlayerGameObservation]] = {}
    for observation in observations:
        games.setdefault(observation.source_game_id, []).append(observation)
    inverse_outcome = {
        PlayerOutcome.WIN: PlayerOutcome.LOSS,
        PlayerOutcome.DRAW: PlayerOutcome.DRAW,
        PlayerOutcome.LOSS: PlayerOutcome.WIN,
    }
    for source_game_id, rows in games.items():
        if len(rows) == 1:
            continue
        if len(rows) != 2:
            raise DomainValidationError(
                f"source_game_id {source_game_id} has more than two player perspectives"
            )
        first, second = rows
        consistent = (
            first.tracked_player == second.opponent
            and first.opponent == second.tracked_player
            and first.color is not second.color
            and first.outcome is inverse_outcome[second.outcome]
            and first.event_start_utc == second.event_start_utc
            and first.observed_at_utc == second.observed_at_utc
            and first.postgame_rating == second.opponent_postgame_rating
            and first.opponent_postgame_rating == second.postgame_rating
            and first.time_class == second.time_class
            and first.time_control == second.time_control
        )
        if not consistent:
            raise DomainValidationError(
                f"source_game_id {source_game_id} has conflicting player perspectives"
            )


def _validate_observation_time_ties(
    observations: tuple[PlayerGameObservation, ...],
) -> None:
    """Reject simultaneous completions that make player recency ambiguous."""

    unique_games: dict[str, PlayerGameObservation] = {}
    for item in observations:
        existing = unique_games.get(item.source_game_id)
        if existing is None or item.tracked_player < existing.tracked_player:
            unique_games[item.source_game_id] = item
    participation: set[tuple[str, datetime]] = set()
    for item in unique_games.values():
        for player in (item.tracked_player, item.opponent):
            key = (player, item.observed_at_utc)
            if key in participation:
                raise DomainValidationError(
                    "one player has an ambiguous observation-time tie across games"
                )
            participation.add(key)


def _validate_observations(
    observations: Iterable[PlayerGameObservation],
) -> tuple[PlayerGameObservation, ...]:
    logical: dict[str, PlayerGameObservation] = {}
    for observation in observations:
        if not isinstance(observation, PlayerGameObservation):
            raise DomainValidationError(
                "observations must contain PlayerGameObservation values"
            )
        existing = logical.get(observation.logical_id)
        if existing is not None:
            kind = (
                "duplicate" if existing.observation_id == observation.observation_id else "conflicting"
            )
            raise DomainValidationError(
                f"{kind} observation for source game/player logical identity"
            )
        logical[observation.logical_id] = observation
    ordered = tuple(sorted(logical.values(), key=_target_sort_key))
    _validate_paired_perspectives(ordered)
    _validate_observation_time_ties(ordered)
    return ordered


def _validate_snapshots(
    snapshots: Iterable[ChronologicalFeatureSnapshot],
) -> tuple[ChronologicalFeatureSnapshot, ...]:
    logical: set[tuple[str, str]] = set()
    values: list[ChronologicalFeatureSnapshot] = []
    for snapshot in snapshots:
        if not isinstance(snapshot, ChronologicalFeatureSnapshot):
            raise DomainValidationError(
                "snapshots must contain ChronologicalFeatureSnapshot values"
            )
        key = (snapshot.compiler_id, snapshot.target_observation_id)
        if key in logical:
            raise DomainValidationError("duplicate snapshot target/compiler identity")
        logical.add(key)
        values.append(snapshot)
    return tuple(
        sorted(
            values,
            key=lambda item: (
                item.event_start_utc,
                item.tracked_player,
                item.source_game_id,
                item.snapshot_id,
            ),
        )
    )


def _aggregate(
    rows: tuple[PlayerGameObservation, ...],
    prefix: str,
    config: FeatureCompilerConfig,
    baseline_residuals: Mapping[str, float],
) -> dict[str, float]:
    count = len(rows)
    features = {
        f"{prefix}.count": float(count),
        f"{prefix}.missing": 1.0 if not rows else 0.0,
        f"{prefix}.score_mean": (
            sum(item.outcome.score for item in rows) / count if rows else 0.0
        ),
        f"{prefix}.win_rate": (
            sum(item.outcome is PlayerOutcome.WIN for item in rows) / count
            if rows
            else 0.0
        ),
        f"{prefix}.draw_rate": (
            sum(item.outcome is PlayerOutcome.DRAW for item in rows) / count
            if rows
            else 0.0
        ),
        f"{prefix}.loss_rate": (
            sum(item.outcome is PlayerOutcome.LOSS for item in rows) / count
            if rows
            else 0.0
        ),
        f"{prefix}.baseline_residual_mean": (
            sum(baseline_residuals[item.logical_id] for item in rows)
            / count
            if rows
            else 0.0
        ),
    }
    for metric in config.performance_metric_names:
        values = [
            item.performance_measurements[metric]
            for item in rows
            if metric in item.performance_measurements
        ]
        features[f"{prefix}.performance.{metric}.count"] = float(len(values))
        features[f"{prefix}.performance.{metric}.missing"] = (
            1.0 if not values else 0.0
        )
        features[f"{prefix}.performance.{metric}.mean"] = (
            sum(values) / len(values) if values else 0.0
        )
    return features


def _unique_eligible_games(
    target: PlayerGameObservation,
    observations: tuple[PlayerGameObservation, ...],
) -> tuple[PlayerGameObservation, ...]:
    """Choose one deterministic perspective for every strictly eligible game."""

    games: dict[str, PlayerGameObservation] = {}
    for item in observations:
        if item.observed_at_utc >= target.event_start_utc:
            continue
        existing = games.get(item.source_game_id)
        if existing is None or item.tracked_player < existing.tracked_player:
            games[item.source_game_id] = item
    return tuple(sorted(games.values(), key=_history_sort_key))


def _internal_ratings_as_of(
    target: PlayerGameObservation,
    observations: tuple[PlayerGameObservation, ...],
    config: FeatureCompilerConfig,
) -> tuple[float, float, tuple[str, ...]]:
    """Replay same-class, already-observed results through a fixed Elo prior."""

    ratings: dict[str, float] = {}
    eligible_games = tuple(
        item
        for item in _unique_eligible_games(target, observations)
        if item.time_class == target.time_class
    )
    for item in eligible_games:
        tracked_rating = ratings.get(
            item.tracked_player, config.internal_initial_rating
        )
        opponent_rating = ratings.get(item.opponent, config.internal_initial_rating)
        expected = _elo_expected_score(
            tracked_rating, opponent_rating, config.rating_scale
        )
        delta = config.internal_k_factor * (item.outcome.score - expected)
        ratings[item.tracked_player] = tracked_rating + delta
        ratings[item.opponent] = opponent_rating - delta
    return (
        ratings.get(target.tracked_player, config.internal_initial_rating),
        ratings.get(target.opponent, config.internal_initial_rating),
        tuple(item.observation_id for item in eligible_games),
    )


def _prior_observed_rating(
    player: str,
    target: PlayerGameObservation,
    observations: tuple[PlayerGameObservation, ...],
) -> tuple[float | None, int, bool, str | None]:
    """Return the last available source rating, preferring the target class."""

    by_game: dict[str, tuple[PlayerGameObservation, float]] = {}
    for item in observations:
        if item.observed_at_utc >= target.event_start_utc:
            continue
        if item.tracked_player == player:
            value = item.postgame_rating
        elif item.opponent == player:
            value = item.opponent_postgame_rating
        else:
            continue
        existing = by_game.get(item.source_game_id)
        if existing is None or item.tracked_player < existing[0].tracked_player:
            by_game[item.source_game_id] = (item, value)
    candidates = tuple(
        sorted(by_game.values(), key=lambda item: _history_sort_key(item[0]))
    )
    same_class = tuple(
        item for item in candidates if item[0].time_class == target.time_class
    )
    if same_class:
        return (
            same_class[-1][1],
            len(candidates),
            True,
            same_class[-1][0].observation_id,
        )
    if candidates:
        return (
            candidates[-1][1],
            len(candidates),
            False,
            candidates[-1][0].observation_id,
        )
    return None, 0, False, None


def _derived_pregame_ratings(
    target: PlayerGameObservation,
    observations: tuple[PlayerGameObservation, ...],
    config: FeatureCompilerConfig,
) -> tuple[float, float, int, int, bool, bool, bool, bool, tuple[str, ...]]:
    """Resolve ratings without consulting the target game's postgame fields."""

    internal_tracked, internal_opponent, internal_lineage = _internal_ratings_as_of(
        target, observations, config
    )
    (
        tracked_source,
        tracked_count,
        tracked_same_class,
        tracked_source_id,
    ) = _prior_observed_rating(
        target.tracked_player, target, observations
    )
    (
        opponent_source,
        opponent_count,
        opponent_same_class,
        opponent_source_id,
    ) = _prior_observed_rating(
        target.opponent, target, observations
    )
    lineage: set[str] = set()
    if tracked_source_id is not None:
        lineage.add(tracked_source_id)
    if opponent_source_id is not None:
        lineage.add(opponent_source_id)
    if tracked_source is None or opponent_source is None:
        lineage.update(internal_lineage)
    return (
        tracked_source if tracked_source is not None else internal_tracked,
        opponent_source if opponent_source is not None else internal_opponent,
        tracked_count,
        opponent_count,
        tracked_source is not None,
        opponent_source is not None,
        tracked_same_class,
        opponent_same_class,
        tuple(sorted(lineage)),
    )


def compile_chronological_snapshots(
    observations: Iterable[PlayerGameObservation],
    *,
    config: FeatureCompilerConfig | None = None,
) -> tuple[ChronologicalFeatureSnapshot, ...]:
    """Compile deterministic pregame rows under a strict availability boundary."""

    config = config or FeatureCompilerConfig()
    if not isinstance(config, FeatureCompilerConfig):
        raise DomainValidationError("config must be FeatureCompilerConfig")
    ordered = _validate_observations(observations)
    allowed_metrics = set(config.performance_metric_names)
    for observation in ordered:
        undeclared = observation.performance_measurements.keys() - allowed_metrics
        if undeclared:
            raise DomainValidationError(
                "observation contains undeclared performance metrics: "
                + ", ".join(sorted(undeclared))
            )

    derived_ratings = {
        item.logical_id: _derived_pregame_ratings(item, ordered, config)
        for item in ordered
    }
    baseline_residuals = {
        item.logical_id: item.outcome.score
        - _elo_expected_score(
            derived_ratings[item.logical_id][0],
            derived_ratings[item.logical_id][1],
            config.rating_scale,
        )
        for item in ordered
    }

    snapshots: list[ChronologicalFeatureSnapshot] = []
    by_player: dict[str, tuple[PlayerGameObservation, ...]] = {}
    for player in sorted({item.tracked_player for item in ordered}):
        by_player[player] = tuple(
            sorted(
                (item for item in ordered if item.tracked_player == player),
                key=_history_sort_key,
            )
        )

    for target in ordered:
        eligible = tuple(
            item
            for item in by_player[target.tracked_player]
            if item.logical_id != target.logical_id
            and item.observed_at_utc < target.event_start_utc
        )
        (
            tracked_pregame_rating,
            opponent_pregame_rating,
            tracked_rating_count,
            opponent_rating_count,
            tracked_from_observation,
            opponent_from_observation,
            tracked_same_class,
            opponent_same_class,
            rating_observation_ids,
        ) = derived_ratings[target.logical_id]
        features: dict[str, float] = {
            "target.rating_difference": (
                tracked_pregame_rating - opponent_pregame_rating
            ),
            "target.baseline_expected_score": _elo_expected_score(
                tracked_pregame_rating,
                opponent_pregame_rating,
                config.rating_scale,
            ),
            "target.is_white": 1.0 if target.color is PlayerColor.WHITE else 0.0,
            "target.tracked_pregame_rating": tracked_pregame_rating,
            "target.opponent_pregame_rating": opponent_pregame_rating,
            "target.tracked_rating_history_count": float(tracked_rating_count),
            "target.opponent_rating_history_count": float(opponent_rating_count),
            "target.tracked_rating_from_observation": (
                1.0 if tracked_from_observation else 0.0
            ),
            "target.opponent_rating_from_observation": (
                1.0 if opponent_from_observation else 0.0
            ),
            "target.tracked_rating_same_time_class": (
                1.0 if tracked_same_class else 0.0
            ),
            "target.opponent_rating_same_time_class": (
                1.0 if opponent_same_class else 0.0
            ),
            "history.eligible_count": float(len(eligible)),
            "history.eligible_missing": 1.0 if not eligible else 0.0,
        }
        for window in config.rolling_windows:
            features.update(
                _aggregate(
                    eligible[-window:],
                    f"history.all.w{window}",
                    config,
                    baseline_residuals,
                )
            )
        same_time_class = tuple(
            item for item in eligible if item.time_class == target.time_class
        )[-config.time_class_history_limit :]
        features.update(
            _aggregate(
                same_time_class,
                f"history.time_class.w{config.time_class_history_limit}",
                config,
                baseline_residuals,
            )
        )
        same_opponent = tuple(item for item in eligible if item.opponent == target.opponent)[
            -config.opponent_history_limit :
        ]
        features.update(
            _aggregate(
                same_opponent,
                f"history.opponent.w{config.opponent_history_limit}",
                config,
                baseline_residuals,
            )
        )
        residual_sum = sum(baseline_residuals[item.logical_id] for item in same_opponent)
        opponent_count = len(same_opponent)
        denominator = opponent_count + config.head_to_head_prior_strength
        features.update(
            {
                "history.opponent.h2h_prior_strength": (
                    config.head_to_head_prior_strength
                ),
                "history.opponent.h2h_residual_count": float(opponent_count),
                "history.opponent.h2h_residual_shrunk": residual_sum / denominator,
                "history.opponent.h2h_shrinkage_weight": opponent_count / denominator,
            }
        )
        snapshots.append(
            ChronologicalFeatureSnapshot(
                target_observation_id=target.observation_id,
                source_game_id=target.source_game_id,
                tracked_player=target.tracked_player,
                opponent=target.opponent,
                color=target.color,
                event_start_utc=target.event_start_utc,
                observed_at_utc=target.observed_at_utc,
                time_class=target.time_class,
                time_control=target.time_control,
                outcome=target.outcome,
                compiler_config=config,
                history_observation_ids=tuple(item.observation_id for item in eligible),
                rating_observation_ids=rating_observation_ids,
                numeric_features=features,
            )
        )
    return _validate_snapshots(snapshots)


class _DuplicateJsonKeyError(ValueError):
    def __init__(self, key: str) -> None:
        super().__init__(key)
        self.key = key


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateJsonKeyError(key)
        result[key] = value
    return result


def _bounded_json_integer(text: str) -> int:
    if len(text.lstrip("-")) > 308:
        raise ValueError("JSON integer exceeds the safe numeric bound")
    return int(text)


def _json_object(line: str, field_name: str) -> Mapping[str, Any]:
    try:
        value = json.loads(
            line,
            object_pairs_hook=_unique_json_object,
            parse_int=_bounded_json_integer,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON constant {value}")
            ),
        )
    except _DuplicateJsonKeyError as exc:
        raise DomainValidationError(
            f"{field_name} contains duplicate JSON key {exc.key!r}"
        ) from exc
    except RecursionError as exc:
        raise DomainValidationError(f"{field_name} exceeds safe JSON nesting") from exc
    except (json.JSONDecodeError, ValueError) as exc:
        raise DomainValidationError(f"{field_name} is not strict bounded JSON") from exc
    return _mapping(value, field_name)


def _bounded_lines(stream: TextIO) -> Iterator[str]:
    total_bytes = 0
    line_number = 0
    while True:
        raw_line = stream.readline(MAX_JSONL_LINE_BYTES + 1)
        if not isinstance(raw_line, str):
            raise DomainValidationError("JSONL stream must return text")
        if not raw_line:
            return
        line_number += 1
        try:
            byte_count = len(raw_line.encode("utf-8"))
        except UnicodeEncodeError as exc:
            raise DomainValidationError("JSONL stream is not valid UTF-8") from exc
        if byte_count > MAX_JSONL_LINE_BYTES:
            raise DomainValidationError(f"JSONL line {line_number} is too large")
        total_bytes += byte_count
        if total_bytes > MAX_JSONL_TOTAL_BYTES:
            raise DomainValidationError("JSONL aggregate byte limit exceeded")
        if line_number > MAX_JSONL_RECORDS:
            raise DomainValidationError("JSONL record limit exceeded")
        yield raw_line


def _load_jsonl(
    stream: TextIO,
    *,
    record_type: str,
    parser: Any,
    validator: Any,
) -> tuple[Any, ...]:
    records: list[Any] = []
    for line_number, raw_line in enumerate(_bounded_lines(stream), start=1):
        if not raw_line.strip():
            continue
        value = _json_object(raw_line, f"JSONL line {line_number}")
        if value.get("record_type") != record_type:
            raise DomainValidationError(
                f"JSONL line {line_number} has the wrong record_type"
            )
        records.append(parser(value))
    return validator(records)


def load_observation_jsonl(stream: TextIO) -> tuple[PlayerGameObservation, ...]:
    return _load_jsonl(
        stream,
        record_type=OBSERVATION_RECORD_TYPE,
        parser=PlayerGameObservation.from_mapping,
        validator=_validate_observations,
    )


def load_snapshot_jsonl(stream: TextIO) -> tuple[ChronologicalFeatureSnapshot, ...]:
    return _load_jsonl(
        stream,
        record_type=SNAPSHOT_RECORD_TYPE,
        parser=ChronologicalFeatureSnapshot.from_mapping,
        validator=_validate_snapshots,
    )


def _dump_jsonl(records: tuple[Any, ...], stream: TextIO) -> int:
    if len(records) > MAX_JSONL_RECORDS:
        raise DomainValidationError("JSONL record limit exceeded")
    total_bytes = 0
    for record in records:
        line = canonical_json(record.to_mapping()) + "\n"
        byte_count = len(line.encode("utf-8"))
        if byte_count > MAX_JSONL_LINE_BYTES:
            raise DomainValidationError(
                "a record exceeds the JSONL line limit"
            )
        total_bytes += byte_count
        if total_bytes > MAX_JSONL_TOTAL_BYTES:
            raise DomainValidationError("JSONL aggregate byte limit exceeded")
        stream.write(line)
    return len(records)


def dump_observation_jsonl(
    records: Iterable[PlayerGameObservation], stream: TextIO
) -> int:
    return _dump_jsonl(_validate_observations(records), stream)


def dump_snapshot_jsonl(
    records: Iterable[ChronologicalFeatureSnapshot], stream: TextIO
) -> int:
    return _dump_jsonl(_validate_snapshots(records), stream)


def read_observation_jsonl(path: Path) -> tuple[PlayerGameObservation, ...]:
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        return load_observation_jsonl(stream)


def read_snapshot_jsonl(path: Path) -> tuple[ChronologicalFeatureSnapshot, ...]:
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        return load_snapshot_jsonl(stream)


def _write_jsonl_path(path: Path, records: Iterable[Any], dumper: Any) -> int:
    destination = Path(path)
    if destination.exists():
        raise FileExistsError(destination)
    parent = destination.parent
    if not parent.is_dir():
        raise FileNotFoundError(parent)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            count = dumper(records, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, destination)
        return count
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_observation_jsonl(path: Path, records: Iterable[PlayerGameObservation]) -> int:
    return _write_jsonl_path(path, records, dump_observation_jsonl)


def write_snapshot_jsonl(
    path: Path, records: Iterable[ChronologicalFeatureSnapshot]
) -> int:
    return _write_jsonl_path(path, records, dump_snapshot_jsonl)


def write_snapshot_parquet(
    path: Path, records: Iterable[ChronologicalFeatureSnapshot]
) -> int:
    """Write a fixed-schema Parquet table when the optional PyArrow exists.

    PyArrow is imported only inside this function.  Absence is reported before
    any destination or temporary output is created.
    """

    snapshots = _validate_snapshots(records)
    compiler_ids = {item.compiler_id for item in snapshots}
    if len(compiler_ids) > 1:
        raise DomainValidationError("one Parquet table cannot mix compiler identities")
    try:
        import pyarrow as pa  # type: ignore[import-not-found]
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        if exc.name is None or exc.name.split(".", 1)[0] != "pyarrow":
            raise
        raise OptionalParquetDependencyError(
            "Parquet export requires the optional pyarrow package"
        ) from None

    destination = Path(path)
    if destination.exists():
        raise FileExistsError(destination)
    if not destination.parent.is_dir():
        raise FileNotFoundError(destination.parent)
    schema = pa.schema(
        [
            ("schema", pa.string()),
            ("snapshot_id", pa.string()),
            ("compiler_id", pa.string()),
            ("target_observation_id", pa.string()),
            ("source_game_id", pa.string()),
            ("tracked_player", pa.string()),
            ("opponent", pa.string()),
            ("event_start_utc", pa.string()),
            ("observed_at_utc", pa.string()),
            ("color", pa.string()),
            ("time_class", pa.string()),
            ("time_control", pa.string()),
            ("outcome", pa.string()),
            ("history_observation_ids", pa.list_(pa.string())),
            ("rating_observation_ids", pa.list_(pa.string())),
            ("numeric_features", pa.map_(pa.string(), pa.float64())),
        ],
        metadata={b"probability_lab.schema": PARQUET_SCHEMA.encode("ascii")},
    )
    rows = [
        {
            "schema": PARQUET_SCHEMA,
            "snapshot_id": item.snapshot_id,
            "compiler_id": item.compiler_id,
            "target_observation_id": item.target_observation_id,
            "source_game_id": item.source_game_id,
            "tracked_player": item.tracked_player,
            "opponent": item.opponent,
            "event_start_utc": utc_text(item.event_start_utc),
            "observed_at_utc": utc_text(item.observed_at_utc),
            "color": item.color.value,
            "time_class": item.time_class,
            "time_control": item.time_control,
            "outcome": item.outcome.value,
            "history_observation_ids": list(item.history_observation_ids),
            "rating_observation_ids": list(item.rating_observation_ids),
            "numeric_features": list(item.numeric_features.items()),
        }
        for item in snapshots
    ]
    table = pa.Table.from_pylist(rows, schema=schema)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
        pq.write_table(table, temporary)
        os.link(temporary, destination)
        return len(snapshots)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


__all__ = [
    "ChronologicalFeatureSnapshot",
    "FeatureCompilerConfig",
    "ModelFeatureRow",
    "OBSERVATION_SCHEMA",
    "OptionalParquetDependencyError",
    "PARQUET_SCHEMA",
    "PlayerColor",
    "PlayerGameObservation",
    "PlayerOutcome",
    "ROLLING_WINDOWS",
    "SNAPSHOT_SCHEMA",
    "compile_chronological_snapshots",
    "dump_observation_jsonl",
    "dump_snapshot_jsonl",
    "expected_numeric_feature_names",
    "load_observation_jsonl",
    "load_snapshot_jsonl",
    "model_feature_rows",
    "read_observation_jsonl",
    "read_snapshot_jsonl",
    "write_observation_jsonl",
    "write_snapshot_jsonl",
    "write_snapshot_parquet",
]
