"""Deterministic source-free rehearsal corpus for the matchup experiment.

The emulator advances the sealed development/evaluation windows immediately,
without pretending that a future Chess.com game occurred.  It generates only
synthetic player truth, pregame feature availability, oracle probabilities,
and outcomes from one content-addressed policy.  It performs no acquisition,
engine work, fitting, scoring, or publication.

The complete corpus is replayed from its retained prospective seal and
simulation policy before any public ID, mapping, render, or summary is emitted.
Synthetic identifiers never enter the real source namespaces.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import re
from typing import Final, Mapping

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.domain import DomainValidationError, Outcome, parse_utc_text, require_utc, utc_text
from probability_lab.matchup_experiment_seal import (
    MAX_MATCHUP_FEATURES,
    ProspectiveMatchupExperimentSeal,
    parse_prospective_matchup_experiment_seal,
    validate_prospective_matchup_experiment_seal,
)
from probability_lab.selective_game_report_publication import (
    SelectiveGameReportPublicationError,
    _open_direct_parent,
    _read_direct_at,
)


SYNTHETIC_MATCHUP_FEATURE_COEFFICIENT_VERSION: Final = (
    "synthetic-matchup-feature-coefficient-v1"
)
SYNTHETIC_MATCHUP_SIMULATION_POLICY_VERSION: Final = (
    "synthetic-matchup-simulation-policy-v1"
)
SYNTHETIC_MATCHUP_PLAYER_TRUTH_VERSION: Final = "synthetic-matchup-player-truth-v1"
SYNTHETIC_MATCHUP_FEATURE_VALUE_VERSION: Final = "synthetic-matchup-feature-value-v1"
SYNTHETIC_MATCHUP_ROW_VERSION: Final = "synthetic-matchup-row-v1"
SYNTHETIC_MATCHUP_COVERAGE_SLICE_VERSION: Final = (
    "synthetic-matchup-coverage-slice-v1"
)
SYNTHETIC_MATCHUP_COVERAGE_AUDIT_VERSION: Final = (
    "synthetic-matchup-coverage-audit-v1"
)
SYNTHETIC_MATCHUP_CORPUS_VERSION: Final = "synthetic-matchup-experiment-corpus-v1"
SYNTHETIC_MATCHUP_RESULT_VERSION: Final = "synthetic-matchup-experiment-result-v1"

MAX_SYNTHETIC_MATCHUP_ROWS: Final = 10_000
MAX_SYNTHETIC_MATCHUP_POLICY_BYTES: Final = 64 * 1024
MAX_SYNTHETIC_MATCHUP_CORPUS_BYTES: Final = 32 * 1024 * 1024
MAX_SYNTHETIC_MATCHUP_JSON_DEPTH: Final = 24
MAX_SYNTHETIC_MATCHUP_TEXT_BYTES: Final = 4_096
PPM: Final = 1_000_000

_SEMANTIC_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*:[0-9a-f]{64}\Z")
_PLAYER_RE = re.compile(r"[^\s\x00]{1,256}\Z")
_FEATURE_RE = re.compile(r"[a-z][a-z0-9_.-]{0,95}\Z")
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")

_SPLITS = {"development", "evaluation"}
_RATING_STATUSES = {"observed", "synthetic_missing"}
_HISTORY_STATUSES = {"observed", "insufficient_prior", "synthetic_missing"}
_FEATURE_STATUSES = {"observed", "unavailable_history"}


class SyntheticMatchupExperimentError(DomainValidationError):
    """A synthetic experiment DTO cannot support its claimed replay."""


def _text(value: object, field_name: str, *, maximum: int = MAX_SYNTHETIC_MATCHUP_TEXT_BYTES) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or "\x00" in value
        or len(value.encode("utf-8")) > maximum
    ):
        raise SyntheticMatchupExperimentError(
            f"{field_name} must be bounded canonical text"
        )
    return value


def _semantic_identifier(value: object, field_name: str) -> str:
    clean = _text(value, field_name, maximum=320)
    if _SEMANTIC_ID_RE.fullmatch(clean) is None:
        raise SyntheticMatchupExperimentError(f"{field_name} must be a semantic ID")
    return clean


def _player(value: object, field_name: str) -> str:
    clean = _text(value, field_name, maximum=256)
    if clean != clean.casefold() or _PLAYER_RE.fullmatch(clean) is None:
        raise SyntheticMatchupExperimentError(
            f"{field_name} must be a casefolded player ID"
        )
    return clean


def _feature_name(value: object, field_name: str) -> str:
    clean = _text(value, field_name, maximum=96)
    if _FEATURE_RE.fullmatch(clean) is None:
        raise SyntheticMatchupExperimentError(f"{field_name} must be a feature ID")
    return clean


def _integer(value: object, field_name: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise SyntheticMatchupExperimentError(
            f"{field_name} must be an integer from {minimum} to {maximum}"
        )
    return value


def _utc(value: object, field_name: str) -> datetime:
    try:
        return require_utc(value, field_name)  # type: ignore[arg-type]
    except DomainValidationError as exc:
        raise SyntheticMatchupExperimentError(f"{field_name} must be UTC") from exc


def _validate_instance(value: object, expected: type, label: str) -> None:
    try:
        if type(value) is not expected:
            raise SyntheticMatchupExperimentError(f"{label} must be an exact typed value")
        value.__post_init__()  # type: ignore[attr-defined]
    except SyntheticMatchupExperimentError:
        raise
    except (AttributeError, DomainValidationError, TypeError, ValueError, OverflowError) as exc:
        raise SyntheticMatchupExperimentError(f"{label} is structurally forged") from exc


def _identified(prefix: str, key: str, content: Mapping[str, object]) -> dict[str, object]:
    return {key: semantic_id(prefix, content), **content}


def _hash_integer(*parts: object) -> int:
    raw = canonical_json(list(parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest(), "big")


def _clamp(value: int, minimum: int, maximum: int) -> int:
    return max(minimum, min(maximum, value))


@dataclass(frozen=True, slots=True)
class SyntheticMatchupFeatureCoefficient:
    feature_name: str
    coefficient_ppm: int
    contract_version: str = SYNTHETIC_MATCHUP_FEATURE_COEFFICIENT_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != SYNTHETIC_MATCHUP_FEATURE_COEFFICIENT_VERSION:
            raise SyntheticMatchupExperimentError("synthetic coefficient version is unsupported")
        _feature_name(self.feature_name, "coefficient feature_name")
        _integer(
            self.coefficient_ppm,
            "coefficient_ppm",
            minimum=-250_000,
            maximum=250_000,
        )

    def _unchecked_mapping(self) -> dict[str, object]:
        return {
            "coefficient_ppm": self.coefficient_ppm,
            "contract_version": self.contract_version,
            "feature_name": self.feature_name,
        }

    @property
    def coefficient_id(self) -> str:
        _validate_instance(self, SyntheticMatchupFeatureCoefficient, "synthetic coefficient")
        return semantic_id(
            SYNTHETIC_MATCHUP_FEATURE_COEFFICIENT_VERSION,
            self._unchecked_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        _validate_instance(self, SyntheticMatchupFeatureCoefficient, "synthetic coefficient")
        return _identified(
            SYNTHETIC_MATCHUP_FEATURE_COEFFICIENT_VERSION,
            "coefficient_id",
            self._unchecked_mapping(),
        )


@dataclass(frozen=True, slots=True)
class SyntheticMatchupSimulationPolicy:
    seed_sha256: str
    development_game_count: int
    evaluation_game_count: int
    feature_coefficients: tuple[SyntheticMatchupFeatureCoefficient, ...]
    game_duration_seconds: int = 600
    rating_center: int = 2_500
    rating_spread: int = 300
    draw_probability_ppm: int = 300_000
    minimum_outcome_probability_ppm: int = 10_000
    white_probability_advantage_ppm: int = 25_000
    rating_slope_ppm_per_100_points: int = 50_000
    missing_rating_ppm: int = 20_000
    missing_history_ppm: int = 50_000
    schedule_policy: str = "balanced-hashed-round-robin-v1"
    event_clock_policy: str = "evenly-spaced-window-interior-v1"
    outcome_sampler: str = "sha256-inverse-cdf-ppm-v1"
    contract_version: str = SYNTHETIC_MATCHUP_SIMULATION_POLICY_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != SYNTHETIC_MATCHUP_SIMULATION_POLICY_VERSION:
            raise SyntheticMatchupExperimentError("synthetic simulation policy is unsupported")
        if not isinstance(self.seed_sha256, str) or _SHA256_RE.fullmatch(self.seed_sha256) is None:
            raise SyntheticMatchupExperimentError("simulation seed must be lowercase SHA-256")
        development = _integer(
            self.development_game_count,
            "development_game_count",
            minimum=1,
            maximum=MAX_SYNTHETIC_MATCHUP_ROWS,
        )
        evaluation = _integer(
            self.evaluation_game_count,
            "evaluation_game_count",
            minimum=1,
            maximum=MAX_SYNTHETIC_MATCHUP_ROWS,
        )
        if development + evaluation > MAX_SYNTHETIC_MATCHUP_ROWS:
            raise SyntheticMatchupExperimentError("synthetic row count exceeds its preflight bound")
        if type(self.feature_coefficients) is not tuple or not 1 <= len(
            self.feature_coefficients
        ) <= MAX_MATCHUP_FEATURES:
            raise SyntheticMatchupExperimentError("feature coefficients must be a bounded tuple")
        for item in self.feature_coefficients:
            _validate_instance(item, SyntheticMatchupFeatureCoefficient, "synthetic coefficient")
        names = tuple(item.feature_name for item in self.feature_coefficients)
        if names != tuple(sorted(set(names))):
            raise SyntheticMatchupExperimentError(
                "feature coefficients must be canonical and unique"
            )
        _integer(
            self.game_duration_seconds,
            "game_duration_seconds",
            minimum=1,
            maximum=86_400,
        )
        center = _integer(self.rating_center, "rating_center", minimum=2, maximum=9_998)
        spread = _integer(self.rating_spread, "rating_spread", minimum=1, maximum=4_000)
        if center - spread < 1 or center + spread > 9_999:
            raise SyntheticMatchupExperimentError("synthetic rating range exceeds chess bounds")
        draw = _integer(
            self.draw_probability_ppm,
            "draw_probability_ppm",
            minimum=10_000,
            maximum=900_000,
        )
        minimum_probability = _integer(
            self.minimum_outcome_probability_ppm,
            "minimum_outcome_probability_ppm",
            minimum=1,
            maximum=100_000,
        )
        if 2 * minimum_probability >= PPM - draw:
            raise SyntheticMatchupExperimentError(
                "minimum outcome probability leaves no decisive probability"
            )
        _integer(
            self.white_probability_advantage_ppm,
            "white_probability_advantage_ppm",
            minimum=-250_000,
            maximum=250_000,
        )
        _integer(
            self.rating_slope_ppm_per_100_points,
            "rating_slope_ppm_per_100_points",
            minimum=0,
            maximum=250_000,
        )
        for name in ("missing_rating_ppm", "missing_history_ppm"):
            _integer(getattr(self, name), name, minimum=0, maximum=PPM)
        if self.schedule_policy != "balanced-hashed-round-robin-v1":
            raise SyntheticMatchupExperimentError("synthetic schedule policy is unsupported")
        if self.event_clock_policy != "evenly-spaced-window-interior-v1":
            raise SyntheticMatchupExperimentError("synthetic event clock policy is unsupported")
        if self.outcome_sampler != "sha256-inverse-cdf-ppm-v1":
            raise SyntheticMatchupExperimentError("synthetic outcome sampler is unsupported")

    def _unchecked_mapping(self) -> dict[str, object]:
        return {
            "contract_version": self.contract_version,
            "development_game_count": self.development_game_count,
            "draw_probability_ppm": self.draw_probability_ppm,
            "evaluation_game_count": self.evaluation_game_count,
            "event_clock_policy": self.event_clock_policy,
            "feature_coefficients": [item.to_mapping() for item in self.feature_coefficients],
            "game_duration_seconds": self.game_duration_seconds,
            "minimum_outcome_probability_ppm": self.minimum_outcome_probability_ppm,
            "missing_history_ppm": self.missing_history_ppm,
            "missing_rating_ppm": self.missing_rating_ppm,
            "outcome_sampler": self.outcome_sampler,
            "rating_center": self.rating_center,
            "rating_slope_ppm_per_100_points": self.rating_slope_ppm_per_100_points,
            "rating_spread": self.rating_spread,
            "schedule_policy": self.schedule_policy,
            "seed_sha256": self.seed_sha256,
            "white_probability_advantage_ppm": self.white_probability_advantage_ppm,
        }

    @property
    def policy_id(self) -> str:
        _validate_instance(self, SyntheticMatchupSimulationPolicy, "simulation policy")
        return semantic_id(
            SYNTHETIC_MATCHUP_SIMULATION_POLICY_VERSION,
            self._unchecked_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        _validate_instance(self, SyntheticMatchupSimulationPolicy, "simulation policy")
        return _identified(
            SYNTHETIC_MATCHUP_SIMULATION_POLICY_VERSION,
            "policy_id",
            self._unchecked_mapping(),
        )


def default_synthetic_matchup_simulation_policy(
    seal: ProspectiveMatchupExperimentSeal,
    *,
    seed_sha256: str,
    development_game_count: int = 1_000,
    evaluation_game_count: int = 500,
) -> SyntheticMatchupSimulationPolicy:
    """Create the explicit default rehearsal policy for one retained seal."""

    validate_prospective_matchup_experiment_seal(seal)
    coefficient_values = {
        "pregame_is_white": 0,
        "prior_h2h_score_shrunk": 70_000,
        "prior_h2h_weight": 10_000,
        "prior_same_class_count_log1p": 5_000,
        "prior_same_class_missed_win_rate": -50_000,
        "prior_same_class_score_mean": 80_000,
        "prior_same_class_severe_error_rate": -70_000,
        "prior_same_class_wdl_loss_mean": -60_000,
    }
    return SyntheticMatchupSimulationPolicy(
        seed_sha256=seed_sha256,
        development_game_count=development_game_count,
        evaluation_game_count=evaluation_game_count,
        feature_coefficients=tuple(
            SyntheticMatchupFeatureCoefficient(
                feature_name=name,
                coefficient_ppm=coefficient_values[name],
            )
            for name in seal.feature_policy.feature_names
        ),
    )


@dataclass(frozen=True, slots=True)
class SyntheticMatchupPlayerTruth:
    player_id: str
    rating: int
    feature_traits_ppm: tuple[tuple[str, int], ...]
    contract_version: str = SYNTHETIC_MATCHUP_PLAYER_TRUTH_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != SYNTHETIC_MATCHUP_PLAYER_TRUTH_VERSION:
            raise SyntheticMatchupExperimentError("synthetic player truth version is unsupported")
        _player(self.player_id, "synthetic player_id")
        _integer(self.rating, "synthetic player rating", minimum=1, maximum=9_999)
        if type(self.feature_traits_ppm) is not tuple or not 1 <= len(
            self.feature_traits_ppm
        ) <= MAX_MATCHUP_FEATURES:
            raise SyntheticMatchupExperimentError("player feature traits must be bounded")
        names: list[str] = []
        for item in self.feature_traits_ppm:
            if type(item) is not tuple or len(item) != 2:
                raise SyntheticMatchupExperimentError("player feature trait must be a pair")
            names.append(_feature_name(item[0], "player trait feature_name"))
            _integer(item[1], "player trait value_ppm", minimum=-PPM, maximum=PPM)
        if tuple(names) != tuple(sorted(set(names))):
            raise SyntheticMatchupExperimentError("player feature traits must be canonical")

    def _unchecked_mapping(self) -> dict[str, object]:
        return {
            "contract_version": self.contract_version,
            "feature_traits_ppm": {
                name: value for name, value in self.feature_traits_ppm
            },
            "player_id": self.player_id,
            "rating": self.rating,
        }

    @property
    def truth_id(self) -> str:
        _validate_instance(self, SyntheticMatchupPlayerTruth, "synthetic player truth")
        return semantic_id(SYNTHETIC_MATCHUP_PLAYER_TRUTH_VERSION, self._unchecked_mapping())

    def to_mapping(self) -> dict[str, object]:
        _validate_instance(self, SyntheticMatchupPlayerTruth, "synthetic player truth")
        return _identified(
            SYNTHETIC_MATCHUP_PLAYER_TRUTH_VERSION,
            "truth_id",
            self._unchecked_mapping(),
        )


@dataclass(frozen=True, slots=True)
class SyntheticMatchupFeatureValue:
    feature_name: str
    latent_value_ppm: int
    status: str
    observed_value_ppm: int | None
    contract_version: str = SYNTHETIC_MATCHUP_FEATURE_VALUE_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != SYNTHETIC_MATCHUP_FEATURE_VALUE_VERSION:
            raise SyntheticMatchupExperimentError("synthetic feature value version is unsupported")
        _feature_name(self.feature_name, "synthetic feature_name")
        _integer(
            self.latent_value_ppm,
            "latent feature value_ppm",
            minimum=-PPM,
            maximum=PPM,
        )
        if self.status not in _FEATURE_STATUSES:
            raise SyntheticMatchupExperimentError("synthetic feature status is unsupported")
        if self.status == "observed":
            observed = _integer(
                self.observed_value_ppm,
                "observed feature value_ppm",
                minimum=-PPM,
                maximum=PPM,
            )
            if observed != self.latent_value_ppm:
                raise SyntheticMatchupExperimentError(
                    "observed synthetic feature differs from latent truth"
                )
        elif self.observed_value_ppm is not None:
            raise SyntheticMatchupExperimentError(
                "unavailable synthetic feature cannot expose an observed value"
            )

    def to_mapping(self) -> dict[str, object]:
        _validate_instance(self, SyntheticMatchupFeatureValue, "synthetic feature value")
        return {
            "contract_version": self.contract_version,
            "feature_name": self.feature_name,
            "latent_value_ppm": self.latent_value_ppm,
            "observed_value_ppm": self.observed_value_ppm,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class SyntheticMatchupRow:
    split: str
    ordinal: int
    source_game_id: str
    event_id: str
    unordered_pair_id: str
    event_start_utc: datetime
    game_end_utc: datetime
    outcome_observed_at_utc: datetime
    white_player_id: str
    black_player_id: str
    white_latent_rating: int
    black_latent_rating: int
    white_observed_rating: int | None
    black_observed_rating: int | None
    white_rating_status: str
    black_rating_status: str
    white_rating_available_at_utc: datetime | None
    black_rating_available_at_utc: datetime | None
    white_prior_game_count: int
    black_prior_game_count: int
    prior_pair_game_count: int
    white_prior_history_id: str
    black_prior_history_id: str
    white_history_status: str
    black_history_status: str
    white_history_available_at_utc: datetime | None
    black_history_available_at_utc: datetime | None
    feature_available_at_utc: datetime
    feature_values: tuple[SyntheticMatchupFeatureValue, ...]
    latent_baseline_probabilities_ppm: tuple[int, int, int]
    observed_baseline_probabilities_ppm: tuple[int, int, int] | None
    oracle_probabilities_ppm: tuple[int, int, int]
    outcome: Outcome
    contract_version: str = SYNTHETIC_MATCHUP_ROW_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != SYNTHETIC_MATCHUP_ROW_VERSION:
            raise SyntheticMatchupExperimentError("synthetic row version is unsupported")
        if self.split not in _SPLITS:
            raise SyntheticMatchupExperimentError("synthetic row split is unsupported")
        _integer(self.ordinal, "synthetic row ordinal", minimum=0, maximum=MAX_SYNTHETIC_MATCHUP_ROWS)
        for name in ("source_game_id", "event_id", "unordered_pair_id"):
            _semantic_identifier(getattr(self, name), name)
        start = _utc(self.event_start_utc, "synthetic event_start_utc")
        end = _utc(self.game_end_utc, "synthetic game_end_utc")
        observed = _utc(self.outcome_observed_at_utc, "synthetic outcome_observed_at_utc")
        feature_available = _utc(
            self.feature_available_at_utc,
            "synthetic feature_available_at_utc",
        )
        if not feature_available < start < end or observed != end:
            raise SyntheticMatchupExperimentError("synthetic row chronology is invalid")
        white = _player(self.white_player_id, "white_player_id")
        black = _player(self.black_player_id, "black_player_id")
        if white == black:
            raise SyntheticMatchupExperimentError("synthetic row participants must differ")
        expected_pair_id = semantic_id(
            "synthetic-unordered-pair-v1",
            {"players": sorted((white, black))},
        )
        if self.unordered_pair_id != expected_pair_id:
            raise SyntheticMatchupExperimentError("synthetic row pair identity is inconsistent")
        for name in ("white_latent_rating", "black_latent_rating"):
            _integer(getattr(self, name), name, minimum=1, maximum=9_999)
        for latent_name, observed_name, status_name, available_name in (
            (
                "white_latent_rating",
                "white_observed_rating",
                "white_rating_status",
                "white_rating_available_at_utc",
            ),
            (
                "black_latent_rating",
                "black_observed_rating",
                "black_rating_status",
                "black_rating_available_at_utc",
            ),
        ):
            status = getattr(self, status_name)
            available = getattr(self, available_name)
            observed_rating = getattr(self, observed_name)
            if status not in _RATING_STATUSES:
                raise SyntheticMatchupExperimentError("synthetic rating status is unsupported")
            if status == "observed":
                if observed_rating != getattr(self, latent_name):
                    raise SyntheticMatchupExperimentError(
                        "observed synthetic rating differs from latent truth"
                    )
                if available is None or not _utc(available, available_name) < start:
                    raise SyntheticMatchupExperimentError(
                        "observed synthetic rating must be strictly pregame"
                    )
            elif observed_rating is not None or available is not None:
                raise SyntheticMatchupExperimentError(
                    "missing synthetic rating cannot expose a value or availability"
                )
        for name in (
            "white_prior_game_count",
            "black_prior_game_count",
            "prior_pair_game_count",
        ):
            _integer(getattr(self, name), name, minimum=0, maximum=MAX_SYNTHETIC_MATCHUP_ROWS)
        for name in ("white_prior_history_id", "black_prior_history_id"):
            _semantic_identifier(getattr(self, name), name)
        for status_name, available_name in (
            ("white_history_status", "white_history_available_at_utc"),
            ("black_history_status", "black_history_available_at_utc"),
        ):
            status = getattr(self, status_name)
            available = getattr(self, available_name)
            if status not in _HISTORY_STATUSES:
                raise SyntheticMatchupExperimentError("synthetic history status is unsupported")
            if status == "observed":
                if available is None or not _utc(available, available_name) < start:
                    raise SyntheticMatchupExperimentError(
                        "observed synthetic history must be strictly pregame"
                    )
            elif available is not None:
                raise SyntheticMatchupExperimentError(
                    "missing synthetic history cannot name availability"
                )
        if type(self.feature_values) is not tuple or not 1 <= len(
            self.feature_values
        ) <= MAX_MATCHUP_FEATURES:
            raise SyntheticMatchupExperimentError("synthetic row features must be bounded")
        for item in self.feature_values:
            _validate_instance(item, SyntheticMatchupFeatureValue, "synthetic feature value")
        names = tuple(item.feature_name for item in self.feature_values)
        if names != tuple(sorted(set(names))):
            raise SyntheticMatchupExperimentError("synthetic row features must be canonical")
        for probabilities, label in (
            (self.latent_baseline_probabilities_ppm, "latent baseline probabilities"),
            (self.oracle_probabilities_ppm, "oracle probabilities"),
        ):
            if type(probabilities) is not tuple or len(probabilities) != 3:
                raise SyntheticMatchupExperimentError(f"{label} must be a three-tuple")
            for value in probabilities:
                _integer(value, label, minimum=1, maximum=PPM)
            if sum(probabilities) != PPM:
                raise SyntheticMatchupExperimentError(f"{label} must sum to one million")
        ratings_observed = (
            self.white_rating_status == "observed"
            and self.black_rating_status == "observed"
        )
        if ratings_observed:
            if self.observed_baseline_probabilities_ppm != self.latent_baseline_probabilities_ppm:
                raise SyntheticMatchupExperimentError(
                    "observed synthetic baseline differs from latent truth"
                )
        elif self.observed_baseline_probabilities_ppm is not None:
            raise SyntheticMatchupExperimentError(
                "missing synthetic ratings cannot expose an observed baseline"
            )
        if not isinstance(self.outcome, Outcome):
            raise SyntheticMatchupExperimentError("synthetic row outcome must be typed")

    @property
    def complete_pregame_input(self) -> bool:
        return (
            self.white_rating_status == "observed"
            and self.black_rating_status == "observed"
            and self.white_history_status == "observed"
            and self.black_history_status == "observed"
            and all(item.status == "observed" for item in self.feature_values)
        )

    def _unchecked_mapping(self) -> dict[str, object]:
        def available(value: datetime | None) -> str | None:
            return None if value is None else utc_text(value)

        return {
            "latent_baseline_probabilities_ppm": {
                "draw": self.latent_baseline_probabilities_ppm[1],
                "side_a_win": self.latent_baseline_probabilities_ppm[0],
                "side_b_win": self.latent_baseline_probabilities_ppm[2],
            },
            "black": {
                "history_available_at_utc": available(self.black_history_available_at_utc),
                "history_status": self.black_history_status,
                "player_id": self.black_player_id,
                "prior_game_count": self.black_prior_game_count,
                "latent_prior_history_id": self.black_prior_history_id,
                "latent_rating": self.black_latent_rating,
                "observed_rating": self.black_observed_rating,
                "rating_available_at_utc": available(self.black_rating_available_at_utc),
                "rating_status": self.black_rating_status,
            },
            "complete_pregame_input": self.complete_pregame_input,
            "contract_version": self.contract_version,
            "event_id": self.event_id,
            "event_start_utc": utc_text(self.event_start_utc),
            "feature_available_at_utc": utc_text(self.feature_available_at_utc),
            "feature_values": [item.to_mapping() for item in self.feature_values],
            "game_end_utc": utc_text(self.game_end_utc),
            "oracle_probabilities_ppm": {
                "draw": self.oracle_probabilities_ppm[1],
                "side_a_win": self.oracle_probabilities_ppm[0],
                "side_b_win": self.oracle_probabilities_ppm[2],
            },
            "observed_baseline_probabilities_ppm": (
                None
                if self.observed_baseline_probabilities_ppm is None
                else {
                    "draw": self.observed_baseline_probabilities_ppm[1],
                    "side_a_win": self.observed_baseline_probabilities_ppm[0],
                    "side_b_win": self.observed_baseline_probabilities_ppm[2],
                }
            ),
            "ordinal": self.ordinal,
            "outcome": self.outcome.value,
            "outcome_observed_at_utc": utc_text(self.outcome_observed_at_utc),
            "prior_pair_game_count": self.prior_pair_game_count,
            "source_game_id": self.source_game_id,
            "split": self.split,
            "unordered_pair_id": self.unordered_pair_id,
            "white": {
                "history_available_at_utc": available(self.white_history_available_at_utc),
                "history_status": self.white_history_status,
                "player_id": self.white_player_id,
                "prior_game_count": self.white_prior_game_count,
                "latent_prior_history_id": self.white_prior_history_id,
                "latent_rating": self.white_latent_rating,
                "observed_rating": self.white_observed_rating,
                "rating_available_at_utc": available(self.white_rating_available_at_utc),
                "rating_status": self.white_rating_status,
            },
        }

    @property
    def row_id(self) -> str:
        _validate_instance(self, SyntheticMatchupRow, "synthetic row")
        return semantic_id(SYNTHETIC_MATCHUP_ROW_VERSION, self._unchecked_mapping())

    def to_mapping(self) -> dict[str, object]:
        _validate_instance(self, SyntheticMatchupRow, "synthetic row")
        return _identified(
            SYNTHETIC_MATCHUP_ROW_VERSION,
            "row_id",
            self._unchecked_mapping(),
        )


@dataclass(frozen=True, slots=True)
class SyntheticMatchupCoverageSlice:
    scope: str
    row_count: int
    complete_pregame_input_count: int
    fully_observed_feature_row_count: int
    side_a_win_count: int
    draw_count: int
    side_b_win_count: int
    unique_player_count: int
    unique_pair_count: int
    event_day_count: int
    largest_player_game_count: int
    largest_player_game_share_ppm: int
    largest_player_exposure_share_ppm: int
    largest_pair_game_count: int
    largest_pair_game_share_ppm: int
    player_exposure_hhi_ppm: int
    pair_hhi_ppm: int
    contract_version: str = SYNTHETIC_MATCHUP_COVERAGE_SLICE_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != SYNTHETIC_MATCHUP_COVERAGE_SLICE_VERSION:
            raise SyntheticMatchupExperimentError("synthetic coverage slice is unsupported")
        if self.scope not in {"combined", *_SPLITS}:
            raise SyntheticMatchupExperimentError("synthetic coverage scope is unsupported")
        for name in (
            "row_count",
            "complete_pregame_input_count",
            "fully_observed_feature_row_count",
            "side_a_win_count",
            "draw_count",
            "side_b_win_count",
            "unique_player_count",
            "unique_pair_count",
            "event_day_count",
            "largest_player_game_count",
            "largest_pair_game_count",
        ):
            _integer(getattr(self, name), name, minimum=0, maximum=MAX_SYNTHETIC_MATCHUP_ROWS * 2)
        for name in (
            "largest_player_game_share_ppm",
            "largest_player_exposure_share_ppm",
            "largest_pair_game_share_ppm",
            "player_exposure_hhi_ppm",
            "pair_hhi_ppm",
        ):
            _integer(getattr(self, name), name, minimum=0, maximum=PPM)
        if self.complete_pregame_input_count > self.row_count:
            raise SyntheticMatchupExperimentError("complete synthetic rows exceed row count")
        if self.fully_observed_feature_row_count > self.row_count:
            raise SyntheticMatchupExperimentError("observed synthetic rows exceed row count")
        if self.side_a_win_count + self.draw_count + self.side_b_win_count != self.row_count:
            raise SyntheticMatchupExperimentError("synthetic outcomes do not partition rows")

    def _unchecked_mapping(self) -> dict[str, object]:
        return {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
        }

    @property
    def slice_id(self) -> str:
        _validate_instance(self, SyntheticMatchupCoverageSlice, "synthetic coverage slice")
        return semantic_id(
            SYNTHETIC_MATCHUP_COVERAGE_SLICE_VERSION,
            self._unchecked_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        _validate_instance(self, SyntheticMatchupCoverageSlice, "synthetic coverage slice")
        return _identified(
            SYNTHETIC_MATCHUP_COVERAGE_SLICE_VERSION,
            "slice_id",
            self._unchecked_mapping(),
        )


@dataclass(frozen=True, slots=True)
class SyntheticMatchupCoverageAudit:
    slices: tuple[SyntheticMatchupCoverageSlice, ...]
    missing_rating_side_count: int
    missing_history_side_count: int
    contract_version: str = SYNTHETIC_MATCHUP_COVERAGE_AUDIT_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != SYNTHETIC_MATCHUP_COVERAGE_AUDIT_VERSION:
            raise SyntheticMatchupExperimentError("synthetic coverage audit is unsupported")
        if type(self.slices) is not tuple or len(self.slices) != 3:
            raise SyntheticMatchupExperimentError("synthetic coverage requires three slices")
        for item in self.slices:
            _validate_instance(item, SyntheticMatchupCoverageSlice, "synthetic coverage slice")
        scopes = tuple(item.scope for item in self.slices)
        if scopes != ("combined", "development", "evaluation"):
            raise SyntheticMatchupExperimentError("synthetic coverage slices are not canonical")
        total_rows = self.slices[0].row_count
        for name in ("missing_rating_side_count", "missing_history_side_count"):
            _integer(getattr(self, name), name, minimum=0, maximum=total_rows * 2)
        if self.slices[1].row_count + self.slices[2].row_count != total_rows:
            raise SyntheticMatchupExperimentError("synthetic coverage splits do not partition rows")

    def _unchecked_mapping(self) -> dict[str, object]:
        return {
            "contract_version": self.contract_version,
            "effective_sample_size_estimated": False,
            "missing_history_side_count": self.missing_history_side_count,
            "missing_rating_side_count": self.missing_rating_side_count,
            "raw_n_is_effective_n": False,
            "slices": [item.to_mapping() for item in self.slices],
        }

    @property
    def audit_id(self) -> str:
        _validate_instance(self, SyntheticMatchupCoverageAudit, "synthetic coverage audit")
        return semantic_id(
            SYNTHETIC_MATCHUP_COVERAGE_AUDIT_VERSION,
            self._unchecked_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        _validate_instance(self, SyntheticMatchupCoverageAudit, "synthetic coverage audit")
        return _identified(
            SYNTHETIC_MATCHUP_COVERAGE_AUDIT_VERSION,
            "audit_id",
            self._unchecked_mapping(),
        )


def _player_truths(
    seal: ProspectiveMatchupExperimentSeal,
    policy: SyntheticMatchupSimulationPolicy,
) -> tuple[SyntheticMatchupPlayerTruth, ...]:
    feature_names = tuple(item.feature_name for item in policy.feature_coefficients)
    truths = []
    for player_id in seal.estimand.player_ids:
        rating_offset = (
            _hash_integer(policy.seed_sha256, "rating", player_id)
            % (2 * policy.rating_spread + 1)
        ) - policy.rating_spread
        traits = tuple(
            (
                name,
                (_hash_integer(policy.seed_sha256, "trait", player_id, name) % (2 * PPM + 1))
                - PPM,
            )
            for name in feature_names
        )
        truths.append(
            SyntheticMatchupPlayerTruth(
                player_id=player_id,
                rating=policy.rating_center + rating_offset,
                feature_traits_ppm=traits,
            )
        )
    return tuple(sorted(truths, key=lambda item: item.player_id))


def _pair_order(
    player_ids: tuple[str, ...],
    *,
    seed: str,
    split: str,
) -> tuple[tuple[str, str], ...]:
    values = tuple(combinations(player_ids, 2))
    return tuple(
        sorted(
            values,
            key=lambda pair: (
                _hash_integer(seed, "pair-order", split, pair[0], pair[1]),
                pair,
            ),
        )
    )


def _event_starts(
    start: datetime,
    end: datetime,
    *,
    count: int,
    duration_seconds: int,
) -> tuple[datetime, ...]:
    usable_seconds = int((end - start).total_seconds()) - duration_seconds
    if usable_seconds < count + 1:
        raise SyntheticMatchupExperimentError(
            "synthetic window is too small for unique interior event starts"
        )
    return tuple(
        start + timedelta(seconds=((index + 1) * usable_seconds // (count + 1)))
        for index in range(count)
    )


def _history_status(
    *,
    prior_count: int,
    minimum_count: int,
    missing_ppm: int,
    seed: str,
    split: str,
    ordinal: int,
    player_id: str,
) -> str:
    if prior_count < minimum_count:
        return "insufficient_prior"
    missing_draw = _hash_integer(
        seed,
        "history-missing",
        split,
        ordinal,
        player_id,
    ) % PPM
    return "synthetic_missing" if missing_draw < missing_ppm else "observed"


def _rating_status(
    *,
    missing_ppm: int,
    seed: str,
    split: str,
    ordinal: int,
    player_id: str,
) -> str:
    missing_draw = _hash_integer(
        seed,
        "rating-missing",
        split,
        ordinal,
        player_id,
    ) % PPM
    return "synthetic_missing" if missing_draw < missing_ppm else "observed"


def _feature_value(
    name: str,
    *,
    white: SyntheticMatchupPlayerTruth,
    black: SyntheticMatchupPlayerTruth,
    white_traits: Mapping[str, int],
    black_traits: Mapping[str, int],
    white_prior_count: int,
    black_prior_count: int,
    pair_prior_count: int,
) -> int:
    if name == "pregame_is_white":
        return PPM
    if name == "prior_h2h_score_shrunk":
        return _clamp((white.rating - black.rating) * 2_000, -PPM, PPM)
    if name == "prior_h2h_weight":
        return min(PPM, pair_prior_count * 100_000)
    if name == "prior_same_class_count_log1p":
        return min(PPM, min(white_prior_count, black_prior_count) * 50_000)
    return (white_traits[name] - black_traits[name]) // 2


def _probabilities(
    policy: SyntheticMatchupSimulationPolicy,
    *,
    rating_adjustment_ppm: int,
    feature_adjustment_ppm: int,
) -> tuple[int, int, int]:
    decisive = PPM - policy.draw_probability_ppm
    side_a_base = decisive // 2
    side_b_base = decisive - side_a_base
    requested = rating_adjustment_ppm + feature_adjustment_ppm
    minimum = policy.minimum_outcome_probability_ppm
    adjustment = _clamp(
        requested,
        -(side_a_base - minimum),
        side_b_base - minimum,
    )
    return (
        side_a_base + adjustment,
        policy.draw_probability_ppm,
        side_b_base - adjustment,
    )


def _outcome(probabilities: tuple[int, int, int], draw: int) -> Outcome:
    if draw < probabilities[0]:
        return Outcome.SIDE_A_WIN
    if draw < probabilities[0] + probabilities[1]:
        return Outcome.DRAW
    return Outcome.SIDE_B_WIN


def _generate_rows(
    seal: ProspectiveMatchupExperimentSeal,
    policy: SyntheticMatchupSimulationPolicy,
    truths: tuple[SyntheticMatchupPlayerTruth, ...],
) -> tuple[SyntheticMatchupRow, ...]:
    truth_by_player = {item.player_id: item for item in truths}
    coefficient_by_feature = {
        item.feature_name: item.coefficient_ppm for item in policy.feature_coefficients
    }
    player_counts = {player_id: 0 for player_id in seal.estimand.player_ids}
    player_history_ids = {
        player_id: semantic_id(
            "synthetic-player-history-chain-v1",
            {"player_id": player_id, "seed_sha256": policy.seed_sha256},
        )
        for player_id in seal.estimand.player_ids
    }
    pair_counts: dict[str, int] = {}
    rows: list[SyntheticMatchupRow] = []
    policy_id = policy.policy_id
    split_inputs = (
        (
            "development",
            seal.estimand.development_start_utc,
            seal.estimand.development_end_utc,
            policy.development_game_count,
        ),
        (
            "evaluation",
            seal.estimand.evaluation_start_utc,
            seal.estimand.evaluation_end_utc,
            policy.evaluation_game_count,
        ),
    )
    for split, window_start, window_end, count in split_inputs:
        pair_order = _pair_order(
            seal.estimand.player_ids,
            seed=policy.seed_sha256,
            split=split,
        )
        starts = _event_starts(
            window_start,
            window_end,
            count=count,
            duration_seconds=policy.game_duration_seconds,
        )
        pair_occurrences: dict[tuple[str, str], int] = {}
        for ordinal, event_start in enumerate(starts):
            pair = pair_order[ordinal % len(pair_order)]
            occurrence = pair_occurrences.get(pair, 0)
            pair_occurrences[pair] = occurrence + 1
            orientation_bit = _hash_integer(
                policy.seed_sha256,
                "orientation",
                split,
                pair[0],
                pair[1],
            ) % 2
            first_is_white = bool(orientation_bit ^ (occurrence % 2))
            white_id, black_id = pair if first_is_white else (pair[1], pair[0])
            white = truth_by_player[white_id]
            black = truth_by_player[black_id]
            pair_id = semantic_id(
                "synthetic-unordered-pair-v1",
                {"players": sorted(pair)},
            )
            source_game_id = semantic_id(
                "synthetic-chess-game-v1",
                {
                    "event_start_utc": utc_text(event_start),
                    "ordinal": ordinal,
                    "policy_id": policy_id,
                    "split": split,
                    "white_player_id": white_id,
                    "black_player_id": black_id,
                },
            )
            event_id = semantic_id(
                "synthetic-chess-event-v1",
                {"source_game_id": source_game_id},
            )
            pregame_available = event_start - timedelta(seconds=1)
            white_prior_count = player_counts[white_id]
            black_prior_count = player_counts[black_id]
            pair_prior_count = pair_counts.get(pair_id, 0)
            white_rating_status = _rating_status(
                missing_ppm=policy.missing_rating_ppm,
                seed=policy.seed_sha256,
                split=split,
                ordinal=ordinal,
                player_id=white_id,
            )
            black_rating_status = _rating_status(
                missing_ppm=policy.missing_rating_ppm,
                seed=policy.seed_sha256,
                split=split,
                ordinal=ordinal,
                player_id=black_id,
            )
            minimum_history = seal.feature_policy.minimum_history_games_per_side
            white_history_status = _history_status(
                prior_count=white_prior_count,
                minimum_count=minimum_history,
                missing_ppm=policy.missing_history_ppm,
                seed=policy.seed_sha256,
                split=split,
                ordinal=ordinal,
                player_id=white_id,
            )
            black_history_status = _history_status(
                prior_count=black_prior_count,
                minimum_count=minimum_history,
                missing_ppm=policy.missing_history_ppm,
                seed=policy.seed_sha256,
                split=split,
                ordinal=ordinal,
                player_id=black_id,
            )
            histories_observed = (
                white_history_status == "observed"
                and black_history_status == "observed"
            )
            white_traits = dict(white.feature_traits_ppm)
            black_traits = dict(black.feature_traits_ppm)
            feature_values = tuple(
                SyntheticMatchupFeatureValue(
                    feature_name=name,
                    latent_value_ppm=(
                        value := _feature_value(
                            name,
                            white=white,
                            black=black,
                            white_traits=white_traits,
                            black_traits=black_traits,
                            white_prior_count=white_prior_count,
                            black_prior_count=black_prior_count,
                            pair_prior_count=pair_prior_count,
                        )
                    ),
                    status=(
                        "observed"
                        if name == "pregame_is_white" or histories_observed
                        else "unavailable_history"
                    ),
                    observed_value_ppm=(
                        value
                        if name == "pregame_is_white" or histories_observed
                        else None
                    ),
                )
                for name in coefficient_by_feature
            )
            rating_adjustment = (
                (white.rating - black.rating)
                * policy.rating_slope_ppm_per_100_points
                // 100
            ) + policy.white_probability_advantage_ppm
            baseline = _probabilities(
                policy,
                rating_adjustment_ppm=rating_adjustment,
                feature_adjustment_ppm=0,
            )
            feature_adjustment = sum(
                item.latent_value_ppm
                * coefficient_by_feature[item.feature_name]
                // PPM
                for item in feature_values
            )
            oracle = _probabilities(
                policy,
                rating_adjustment_ppm=rating_adjustment,
                feature_adjustment_ppm=feature_adjustment,
            )
            sampled = _hash_integer(
                policy.seed_sha256,
                "outcome",
                source_game_id,
            ) % PPM
            game_end = event_start + timedelta(seconds=policy.game_duration_seconds)
            row = SyntheticMatchupRow(
                split=split,
                ordinal=ordinal,
                source_game_id=source_game_id,
                event_id=event_id,
                unordered_pair_id=pair_id,
                event_start_utc=event_start,
                game_end_utc=game_end,
                outcome_observed_at_utc=game_end,
                white_player_id=white_id,
                black_player_id=black_id,
                white_latent_rating=white.rating,
                black_latent_rating=black.rating,
                white_observed_rating=(
                    white.rating if white_rating_status == "observed" else None
                ),
                black_observed_rating=(
                    black.rating if black_rating_status == "observed" else None
                ),
                white_rating_status=white_rating_status,
                black_rating_status=black_rating_status,
                white_rating_available_at_utc=(
                    pregame_available if white_rating_status == "observed" else None
                ),
                black_rating_available_at_utc=(
                    pregame_available if black_rating_status == "observed" else None
                ),
                white_prior_game_count=white_prior_count,
                black_prior_game_count=black_prior_count,
                prior_pair_game_count=pair_prior_count,
                white_prior_history_id=player_history_ids[white_id],
                black_prior_history_id=player_history_ids[black_id],
                white_history_status=white_history_status,
                black_history_status=black_history_status,
                white_history_available_at_utc=(
                    pregame_available if white_history_status == "observed" else None
                ),
                black_history_available_at_utc=(
                    pregame_available if black_history_status == "observed" else None
                ),
                feature_available_at_utc=pregame_available,
                feature_values=feature_values,
                latent_baseline_probabilities_ppm=baseline,
                observed_baseline_probabilities_ppm=(
                    baseline
                    if white_rating_status == "observed"
                    and black_rating_status == "observed"
                    else None
                ),
                oracle_probabilities_ppm=oracle,
                outcome=_outcome(oracle, sampled),
            )
            rows.append(row)
            for player_id in (white_id, black_id):
                player_history_ids[player_id] = semantic_id(
                    "synthetic-player-history-chain-v1",
                    {
                        "previous_history_id": player_history_ids[player_id],
                        "source_game_id": source_game_id,
                    },
                )
                player_counts[player_id] += 1
            pair_counts[pair_id] = pair_prior_count + 1
    return tuple(rows)


def _coverage_slice(scope: str, rows: tuple[SyntheticMatchupRow, ...]) -> SyntheticMatchupCoverageSlice:
    player_counts: dict[str, int] = {}
    pair_counts: dict[str, int] = {}
    for row in rows:
        for player_id in (row.white_player_id, row.black_player_id):
            player_counts[player_id] = player_counts.get(player_id, 0) + 1
        pair_counts[row.unordered_pair_id] = pair_counts.get(row.unordered_pair_id, 0) + 1
    player_total = sum(player_counts.values())
    pair_total = sum(pair_counts.values())
    largest_player = max(player_counts.values(), default=0)
    largest_pair = max(pair_counts.values(), default=0)
    return SyntheticMatchupCoverageSlice(
        scope=scope,
        row_count=len(rows),
        complete_pregame_input_count=sum(row.complete_pregame_input for row in rows),
        fully_observed_feature_row_count=sum(
            all(item.status == "observed" for item in row.feature_values)
            for row in rows
        ),
        side_a_win_count=sum(row.outcome is Outcome.SIDE_A_WIN for row in rows),
        draw_count=sum(row.outcome is Outcome.DRAW for row in rows),
        side_b_win_count=sum(row.outcome is Outcome.SIDE_B_WIN for row in rows),
        unique_player_count=len(player_counts),
        unique_pair_count=len(pair_counts),
        event_day_count=len({row.event_start_utc.date() for row in rows}),
        largest_player_game_count=largest_player,
        largest_player_game_share_ppm=(0 if not rows else largest_player * PPM // len(rows)),
        largest_player_exposure_share_ppm=(
            0 if player_total == 0 else largest_player * PPM // player_total
        ),
        largest_pair_game_count=largest_pair,
        largest_pair_game_share_ppm=(
            0 if pair_total == 0 else largest_pair * PPM // pair_total
        ),
        player_exposure_hhi_ppm=(
            0
            if player_total == 0
            else sum(value * value for value in player_counts.values()) * PPM
            // (player_total * player_total)
        ),
        pair_hhi_ppm=(
            0
            if pair_total == 0
            else sum(value * value for value in pair_counts.values()) * PPM
            // (pair_total * pair_total)
        ),
    )


def _coverage(rows: tuple[SyntheticMatchupRow, ...]) -> SyntheticMatchupCoverageAudit:
    development = tuple(row for row in rows if row.split == "development")
    evaluation = tuple(row for row in rows if row.split == "evaluation")
    return SyntheticMatchupCoverageAudit(
        slices=(
            _coverage_slice("combined", rows),
            _coverage_slice("development", development),
            _coverage_slice("evaluation", evaluation),
        ),
        missing_rating_side_count=sum(
            status != "observed"
            for row in rows
            for status in (row.white_rating_status, row.black_rating_status)
        ),
        missing_history_side_count=sum(
            status != "observed"
            for row in rows
            for status in (row.white_history_status, row.black_history_status)
        ),
    )


def _readiness_mapping(
    seal: ProspectiveMatchupExperimentSeal,
    coverage: SyntheticMatchupCoverageAudit,
) -> dict[str, object]:
    development = coverage.slices[1]
    complete_share_ppm = (
        development.complete_pregame_input_count * PPM // development.row_count
    )
    dependence = seal.dependence_evaluation_policy
    structural_blockers: set[str] = set()
    if development.unique_player_count < dependence.minimum_distinct_players:
        structural_blockers.add("synthetic_player_count_below_policy_minimum")
    if development.unique_pair_count < dependence.minimum_distinct_pairs:
        structural_blockers.add("synthetic_pair_count_below_policy_minimum")
    if development.event_day_count < dependence.minimum_event_days:
        structural_blockers.add("synthetic_event_day_count_below_policy_minimum")
    if development.largest_player_game_share_ppm > dependence.max_player_game_share_ppm:
        structural_blockers.add("synthetic_player_concentration_above_policy_maximum")
    if development.largest_pair_game_share_ppm > dependence.max_pair_game_share_ppm:
        structural_blockers.add("synthetic_pair_concentration_above_policy_maximum")
    if complete_share_ppm < seal.feature_policy.minimum_feature_availability_ppm:
        structural_blockers.add("synthetic_complete_input_share_below_policy_minimum")
    return {
        "development_complete_input_share_ppm": complete_share_ppm,
        "minimum_feature_availability_ppm": (
            seal.feature_policy.minimum_feature_availability_ppm
        ),
        "scientific_blockers": [
            "effective_sample_size_not_estimated",
            "real_evidence_not_consumed",
            "synthetic_evaluation_outcomes_visible_not_sealed",
        ],
        "status": "synthetic-rehearsal-only",
        "structural_blockers": sorted(structural_blockers),
        "structural_gate_status": (
            "passed" if not structural_blockers else "blocked"
        ),
    }


def _generate_components(
    seal: ProspectiveMatchupExperimentSeal,
    policy: SyntheticMatchupSimulationPolicy,
) -> tuple[
    tuple[SyntheticMatchupPlayerTruth, ...],
    tuple[SyntheticMatchupRow, ...],
    SyntheticMatchupCoverageAudit,
]:
    validate_prospective_matchup_experiment_seal(seal)
    _validate_instance(policy, SyntheticMatchupSimulationPolicy, "simulation policy")
    coefficient_names = tuple(item.feature_name for item in policy.feature_coefficients)
    if coefficient_names != seal.feature_policy.feature_names:
        raise SyntheticMatchupExperimentError(
            "simulation features must exactly match the prospective seal"
        )
    truths = _player_truths(seal, policy)
    rows = _generate_rows(seal, policy, truths)
    return truths, rows, _coverage(rows)


@dataclass(frozen=True, slots=True)
class SyntheticMatchupExperimentCorpus:
    seal: ProspectiveMatchupExperimentSeal
    simulation_policy: SyntheticMatchupSimulationPolicy
    player_truths: tuple[SyntheticMatchupPlayerTruth, ...]
    rows: tuple[SyntheticMatchupRow, ...]
    coverage: SyntheticMatchupCoverageAudit
    contract_version: str = SYNTHETIC_MATCHUP_CORPUS_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != SYNTHETIC_MATCHUP_CORPUS_VERSION:
            raise SyntheticMatchupExperimentError("synthetic corpus version is unsupported")
        if type(self.seal) is not ProspectiveMatchupExperimentSeal:
            raise SyntheticMatchupExperimentError("synthetic corpus seal must be exact typed")
        if type(self.simulation_policy) is not SyntheticMatchupSimulationPolicy:
            raise SyntheticMatchupExperimentError("synthetic corpus policy must be exact typed")
        expected = _generate_components(self.seal, self.simulation_policy)
        if (
            self.player_truths != expected[0]
            or self.rows != expected[1]
            or self.coverage != expected[2]
        ):
            raise SyntheticMatchupExperimentError(
                "synthetic corpus differs from complete deterministic replay"
            )

    def _unchecked_mapping(self) -> dict[str, object]:
        return {
            "claim_boundary": {
                "artifact_is_synthetic": True,
                "effective_sample_size_estimated": False,
                "engine_evidence_retained": False,
                "evaluation_outcomes_are_visible_synthetic_draws": True,
                "external_game_evidence_retained": False,
                "holdout_validation_receipt_retained": False,
                "model_fit_artifact_retained": False,
                "network_execution_receipt_retained": False,
                "production_forecast_eligible": False,
                "real_match_outcome_evidence_retained": False,
                "source_database_evidence_retained": False,
                "synthetic_truth_may_not_be_reported_as_empirical_evidence": True,
            },
            "contract_version": self.contract_version,
            "coverage": self.coverage.to_mapping(),
            "player_truths": [item.to_mapping() for item in self.player_truths],
            "prospective_seal": self.seal.to_mapping(),
            "readiness": _readiness_mapping(self.seal, self.coverage),
            "rows": [item.to_mapping() for item in self.rows],
            "simulation_policy": self.simulation_policy.to_mapping(),
        }

    @property
    def corpus_id(self) -> str:
        _validate_instance(self, SyntheticMatchupExperimentCorpus, "synthetic corpus")
        return semantic_id(SYNTHETIC_MATCHUP_CORPUS_VERSION, self._unchecked_mapping())

    def to_mapping(self) -> dict[str, object]:
        _validate_instance(self, SyntheticMatchupExperimentCorpus, "synthetic corpus")
        return _identified(
            SYNTHETIC_MATCHUP_CORPUS_VERSION,
            "corpus_id",
            self._unchecked_mapping(),
        )


def build_synthetic_matchup_experiment_corpus(
    seal: ProspectiveMatchupExperimentSeal,
    simulation_policy: SyntheticMatchupSimulationPolicy,
) -> SyntheticMatchupExperimentCorpus:
    """Build a source-free corpus without fitting or external execution."""

    truths, rows, coverage = _generate_components(seal, simulation_policy)
    return SyntheticMatchupExperimentCorpus(
        seal=seal,
        simulation_policy=simulation_policy,
        player_truths=truths,
        rows=rows,
        coverage=coverage,
    )


def validate_synthetic_matchup_experiment_corpus(
    value: SyntheticMatchupExperimentCorpus,
) -> None:
    _validate_instance(value, SyntheticMatchupExperimentCorpus, "synthetic corpus")


def render_synthetic_matchup_experiment_corpus_bytes(
    value: SyntheticMatchupExperimentCorpus,
) -> bytes:
    validate_synthetic_matchup_experiment_corpus(value)
    mapping = _identified(
        SYNTHETIC_MATCHUP_CORPUS_VERSION,
        "corpus_id",
        value._unchecked_mapping(),
    )
    raw = (canonical_json(mapping) + "\n").encode("utf-8")
    if not 1 <= len(raw) <= MAX_SYNTHETIC_MATCHUP_CORPUS_BYTES:
        raise SyntheticMatchupExperimentError("synthetic corpus exceeds its byte bound")
    return raw


@dataclass(frozen=True, slots=True)
class SyntheticMatchupExperimentResult:
    corpus: SyntheticMatchupExperimentCorpus

    def __post_init__(self) -> None:
        validate_synthetic_matchup_experiment_corpus(self.corpus)

    def _unchecked_mapping(self) -> dict[str, object]:
        corpus_mapping = _identified(
            SYNTHETIC_MATCHUP_CORPUS_VERSION,
            "corpus_id",
            self.corpus._unchecked_mapping(),
        )
        raw = (canonical_json(corpus_mapping) + "\n").encode("utf-8")
        if not 1 <= len(raw) <= MAX_SYNTHETIC_MATCHUP_CORPUS_BYTES:
            raise SyntheticMatchupExperimentError("synthetic corpus exceeds its byte bound")
        return {
            "claim_boundary": {
                "artifact_write_receipt_retained": False,
                "engine_evidence_retained": False,
                "fit_artifact_retained": False,
                "holdout_evidence_retained": False,
                "network_execution_receipt_retained": False,
                "real_evidence_retained": False,
                "result_is_synthetic_rehearsal_only": True,
                "scoring_artifact_retained": False,
            },
            "corpus": {
                "byte_count": len(raw),
                "corpus_id": corpus_mapping["corpus_id"],
                "coverage": corpus_mapping["coverage"],
                "feature_names": [
                    item.feature_name
                    for item in self.corpus.simulation_policy.feature_coefficients
                ],
                "player_count": len(self.corpus.player_truths),
                "readiness": corpus_mapping["readiness"],
                "row_count": len(self.corpus.rows),
                "sha256": hashlib.sha256(raw).hexdigest(),
            },
            "mode": "synthetic-dry-run",
            "result_version": SYNTHETIC_MATCHUP_RESULT_VERSION,
        }

    @property
    def result_id(self) -> str:
        _validate_instance(self, SyntheticMatchupExperimentResult, "synthetic result")
        return semantic_id(SYNTHETIC_MATCHUP_RESULT_VERSION, self._unchecked_mapping())

    def to_mapping(self) -> dict[str, object]:
        _validate_instance(self, SyntheticMatchupExperimentResult, "synthetic result")
        return _identified(
            SYNTHETIC_MATCHUP_RESULT_VERSION,
            "result_id",
            self._unchecked_mapping(),
        )


def build_synthetic_matchup_experiment_result(
    seal: ProspectiveMatchupExperimentSeal,
    simulation_policy: SyntheticMatchupSimulationPolicy,
) -> SyntheticMatchupExperimentResult:
    return SyntheticMatchupExperimentResult(
        build_synthetic_matchup_experiment_corpus(seal, simulation_policy)
    )


def render_synthetic_matchup_simulation_policy_bytes(
    value: SyntheticMatchupSimulationPolicy,
) -> bytes:
    _validate_instance(value, SyntheticMatchupSimulationPolicy, "simulation policy")
    raw = (canonical_json(value.to_mapping()) + "\n").encode("utf-8")
    if not 1 <= len(raw) <= MAX_SYNTHETIC_MATCHUP_POLICY_BYTES:
        raise SyntheticMatchupExperimentError("simulation policy exceeds its byte bound")
    return raw


def _exact_dict(value: object, keys: set[str], field_name: str) -> dict[str, object]:
    if type(value) is not dict or set(value) != keys:
        raise SyntheticMatchupExperimentError(f"{field_name} has an unsupported schema")
    return value


def parse_synthetic_matchup_simulation_policy(
    value: object,
) -> SyntheticMatchupSimulationPolicy:
    mapping = _exact_dict(
        value,
        {
            "contract_version",
            "development_game_count",
            "draw_probability_ppm",
            "evaluation_game_count",
            "event_clock_policy",
            "feature_coefficients",
            "game_duration_seconds",
            "minimum_outcome_probability_ppm",
            "missing_history_ppm",
            "missing_rating_ppm",
            "outcome_sampler",
            "policy_id",
            "rating_center",
            "rating_slope_ppm_per_100_points",
            "rating_spread",
            "schedule_policy",
            "seed_sha256",
            "white_probability_advantage_ppm",
        },
        "synthetic simulation policy",
    )
    raw_coefficients = mapping["feature_coefficients"]
    if type(raw_coefficients) is not list or len(raw_coefficients) > MAX_MATCHUP_FEATURES:
        raise SyntheticMatchupExperimentError("synthetic coefficients are invalid")
    coefficients = []
    for raw in raw_coefficients:
        item = _exact_dict(
            raw,
            {"coefficient_id", "coefficient_ppm", "contract_version", "feature_name"},
            "synthetic coefficient",
        )
        coefficient = SyntheticMatchupFeatureCoefficient(
            feature_name=item["feature_name"],
            coefficient_ppm=item["coefficient_ppm"],
            contract_version=item["contract_version"],
        )
        if item != coefficient.to_mapping():
            raise SyntheticMatchupExperimentError(
                "synthetic coefficient differs from canonical replay"
            )
        coefficients.append(coefficient)
    try:
        parsed = SyntheticMatchupSimulationPolicy(
            seed_sha256=mapping["seed_sha256"],
            development_game_count=mapping["development_game_count"],
            evaluation_game_count=mapping["evaluation_game_count"],
            feature_coefficients=tuple(coefficients),
            game_duration_seconds=mapping["game_duration_seconds"],
            rating_center=mapping["rating_center"],
            rating_spread=mapping["rating_spread"],
            draw_probability_ppm=mapping["draw_probability_ppm"],
            minimum_outcome_probability_ppm=mapping[
                "minimum_outcome_probability_ppm"
            ],
            white_probability_advantage_ppm=mapping[
                "white_probability_advantage_ppm"
            ],
            rating_slope_ppm_per_100_points=mapping[
                "rating_slope_ppm_per_100_points"
            ],
            missing_rating_ppm=mapping["missing_rating_ppm"],
            missing_history_ppm=mapping["missing_history_ppm"],
            schedule_policy=mapping["schedule_policy"],
            event_clock_policy=mapping["event_clock_policy"],
            outcome_sampler=mapping["outcome_sampler"],
            contract_version=mapping["contract_version"],
        )
    except (DomainValidationError, TypeError, ValueError, OverflowError) as exc:
        raise SyntheticMatchupExperimentError("synthetic policy fields are invalid") from exc
    if mapping != parsed.to_mapping():
        raise SyntheticMatchupExperimentError("synthetic policy differs from canonical replay")
    return parsed


def parse_synthetic_matchup_experiment_corpus(
    value: object,
) -> SyntheticMatchupExperimentCorpus:
    mapping = _exact_dict(
        value,
        {
            "claim_boundary",
            "contract_version",
            "corpus_id",
            "coverage",
            "player_truths",
            "prospective_seal",
            "readiness",
            "rows",
            "simulation_policy",
        },
        "synthetic matchup corpus",
    )
    raw_rows = mapping["rows"]
    if type(raw_rows) is not list or len(raw_rows) > MAX_SYNTHETIC_MATCHUP_ROWS:
        raise SyntheticMatchupExperimentError("synthetic corpus rows exceed their preflight bound")
    try:
        parsed = build_synthetic_matchup_experiment_corpus(
            parse_prospective_matchup_experiment_seal(mapping["prospective_seal"]),
            parse_synthetic_matchup_simulation_policy(mapping["simulation_policy"]),
        )
    except (DomainValidationError, TypeError, ValueError, OverflowError) as exc:
        raise SyntheticMatchupExperimentError("synthetic corpus fields are invalid") from exc
    if mapping != parsed.to_mapping():
        raise SyntheticMatchupExperimentError(
            "synthetic corpus differs from complete deterministic replay"
        )
    return parsed


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise SyntheticMatchupExperimentError(f"duplicate JSON key is forbidden: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> object:
    raise SyntheticMatchupExperimentError(f"non-finite JSON constant is forbidden: {value}")


def _parse_integer(value: str) -> int:
    if len(value.lstrip("-")) > 18:
        raise SyntheticMatchupExperimentError("JSON integer exceeds its digit bound")
    parsed = int(value)
    if not -(10**15) <= parsed <= 10**15:
        raise SyntheticMatchupExperimentError("JSON integer exceeds its value bound")
    return parsed


def _reject_float(value: str) -> float:
    raise SyntheticMatchupExperimentError(
        f"JSON floating point values are forbidden: {value}"
    )


def _bounded_json(value: object, *, depth: int = 0) -> None:
    if depth > MAX_SYNTHETIC_MATCHUP_JSON_DEPTH:
        raise SyntheticMatchupExperimentError("synthetic JSON exceeds its depth bound")
    if value is None or type(value) in {bool, int}:
        return
    if isinstance(value, str):
        if len(value.encode("utf-8")) > MAX_SYNTHETIC_MATCHUP_TEXT_BYTES:
            raise SyntheticMatchupExperimentError("synthetic JSON contains oversized text")
        return
    if type(value) is list:
        if len(value) > MAX_SYNTHETIC_MATCHUP_ROWS * 4:
            raise SyntheticMatchupExperimentError("synthetic JSON contains an oversized list")
        for item in value:
            _bounded_json(item, depth=depth + 1)
        return
    if type(value) is dict:
        if len(value) > MAX_SYNTHETIC_MATCHUP_ROWS * 4:
            raise SyntheticMatchupExperimentError("synthetic JSON contains an oversized object")
        for key, item in value.items():
            _text(key, "JSON key", maximum=256)
            _bounded_json(item, depth=depth + 1)
        return
    raise SyntheticMatchupExperimentError("synthetic JSON contains a non-JSON value")


def _load_strict_json(data: bytes, *, maximum: int) -> object:
    if type(data) is not bytes or not 1 <= len(data) <= maximum:
        raise SyntheticMatchupExperimentError("synthetic JSON bytes exceed their bound")
    if not data.endswith(b"\n") or data.endswith(b"\n\n"):
        raise SyntheticMatchupExperimentError("synthetic JSON requires exactly one trailing LF")
    try:
        value = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_strict_object,
            parse_constant=_reject_constant,
            parse_int=_parse_integer,
            parse_float=_reject_float,
        )
    except SyntheticMatchupExperimentError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise SyntheticMatchupExperimentError("synthetic JSON is not strict and bounded") from exc
    _bounded_json(value)
    return value


def validate_synthetic_matchup_simulation_policy_bytes(
    data: bytes,
) -> SyntheticMatchupSimulationPolicy:
    parsed = parse_synthetic_matchup_simulation_policy(
        _load_strict_json(data, maximum=MAX_SYNTHETIC_MATCHUP_POLICY_BYTES)
    )
    if data != render_synthetic_matchup_simulation_policy_bytes(parsed):
        raise SyntheticMatchupExperimentError("synthetic policy bytes are not canonical")
    return parsed


def validate_synthetic_matchup_experiment_corpus_bytes(
    data: bytes,
) -> SyntheticMatchupExperimentCorpus:
    parsed = parse_synthetic_matchup_experiment_corpus(
        _load_strict_json(data, maximum=MAX_SYNTHETIC_MATCHUP_CORPUS_BYTES)
    )
    if data != render_synthetic_matchup_experiment_corpus_bytes(parsed):
        raise SyntheticMatchupExperimentError("synthetic corpus bytes are not canonical")
    return parsed


def load_synthetic_matchup_simulation_policy(
    path: Path,
) -> SyntheticMatchupSimulationPolicy:
    """Load one direct, single-link, mode-0600 canonical simulation policy."""

    parent_fd: int | None = None
    try:
        parent_fd = _open_direct_parent(path)
        raw, _metadata = _read_direct_at(
            parent_fd,
            path,
            maximum=MAX_SYNTHETIC_MATCHUP_POLICY_BYTES,
        )
        return validate_synthetic_matchup_simulation_policy_bytes(raw)
    except SyntheticMatchupExperimentError:
        raise
    except (OSError, SelectiveGameReportPublicationError) as exc:
        raise SyntheticMatchupExperimentError(
            "synthetic policy cannot be loaded as a direct private file"
        ) from exc
    finally:
        if parent_fd is not None:
            os.close(parent_fd)


__all__ = [
    "MAX_SYNTHETIC_MATCHUP_CORPUS_BYTES",
    "MAX_SYNTHETIC_MATCHUP_POLICY_BYTES",
    "MAX_SYNTHETIC_MATCHUP_ROWS",
    "SYNTHETIC_MATCHUP_CORPUS_VERSION",
    "SYNTHETIC_MATCHUP_SIMULATION_POLICY_VERSION",
    "SyntheticMatchupCoverageAudit",
    "SyntheticMatchupCoverageSlice",
    "SyntheticMatchupExperimentCorpus",
    "SyntheticMatchupExperimentError",
    "SyntheticMatchupExperimentResult",
    "SyntheticMatchupFeatureCoefficient",
    "SyntheticMatchupFeatureValue",
    "SyntheticMatchupPlayerTruth",
    "SyntheticMatchupRow",
    "SyntheticMatchupSimulationPolicy",
    "build_synthetic_matchup_experiment_corpus",
    "build_synthetic_matchup_experiment_result",
    "default_synthetic_matchup_simulation_policy",
    "load_synthetic_matchup_simulation_policy",
    "parse_synthetic_matchup_experiment_corpus",
    "parse_synthetic_matchup_simulation_policy",
    "render_synthetic_matchup_experiment_corpus_bytes",
    "render_synthetic_matchup_simulation_policy_bytes",
    "validate_synthetic_matchup_experiment_corpus",
    "validate_synthetic_matchup_experiment_corpus_bytes",
    "validate_synthetic_matchup_simulation_policy_bytes",
]
