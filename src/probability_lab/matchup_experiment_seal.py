"""Source-free prospective policy seal for the chess matchup experiment.

This boundary freezes *what a later experiment is allowed to do*.  It does not
read a candidate inventory, acquire a source, construct a training row, fit a
model, inspect an evaluation outcome, or score a matchup.  Content addressing
proves the exact local policy bytes only; it does not prove when a human chose
the policy or that evaluation evidence was inaccessible at that time.

Every public identifier, mapping, renderer, loader, and result revalidates the
complete retained policy graph.  The optional writer publishes only the
canonical seal through the existing direct, single-link, mode-0600,
create-or-exact-reuse boundary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import re
from typing import Final, Iterable, Mapping

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.chesscom import CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION
from probability_lab.domain import (
    DomainValidationError,
    parse_utc_text,
    require_utc,
    utc_text,
)
from probability_lab.matchup_calibration import (
    MATCHUP_CALIBRATION_FEATURE_FORMULA_ID,
)
from probability_lab.player_profiles import NORMALIZED_CONTROL_POLICY
from probability_lab.pregame_ratings import (
    CHESSCOM_RATING_SOURCE_AUTHORITY_ID,
    chesscom_normalized_control_id,
    chesscom_rating_competition_context_id,
    chesscom_rating_pool_id,
)
from probability_lab.selective_game_report_publication import (
    SelectiveGameReportPublicationError,
    _open_direct_parent,
    _read_direct_at,
    _write_direct_canonical_bytes,
)


CHESS_MATCHUP_ESTIMAND_POLICY_VERSION: Final = "chess-matchup-estimand-policy-v1"
MATCHUP_ACQUISITION_SCHEDULE_POLICY_VERSION: Final = (
    "chess-matchup-acquisition-schedule-policy-v1"
)
MATCHUP_ACQUISITION_UNIT_VERSION: Final = "chess-matchup-acquisition-unit-v1"
MATCHUP_FEATURE_POLICY_VERSION: Final = "chess-matchup-feature-policy-v1"
MATCHUP_DEPENDENCE_EVALUATION_POLICY_VERSION: Final = (
    "chess-matchup-dependence-evaluation-policy-v1"
)
PROSPECTIVE_MATCHUP_EXPERIMENT_SEAL_VERSION: Final = (
    "chess-prospective-matchup-seal-v1"
)
PROSPECTIVE_MATCHUP_EXPERIMENT_RESULT_VERSION: Final = (
    "chess-prospective-matchup-seal-result-v1"
)
PROSPECTIVE_MATCHUP_EXPERIMENT_BUILDER_VERSION: Final = (
    "prospective-matchup-experiment-seal-builder-v1"
)

MAX_MATCHUP_SEAL_PLAYERS: Final = 256
MAX_MATCHUP_ACQUISITION_UNITS: Final = 4_096
MAX_MATCHUP_FEATURES: Final = 32
MAX_MATCHUP_SEAL_JSON_DEPTH: Final = 24
MAX_MATCHUP_SEAL_TEXT_BYTES: Final = 4_096
MAX_MATCHUP_EXPERIMENT_SEAL_BYTES: Final = 1024 * 1024

SUPPORTED_MATCHUP_FEATURE_NAMES: Final = tuple(
    sorted(
        (
            "pregame_is_white",
            "prior_h2h_score_shrunk",
            "prior_h2h_weight",
            "prior_same_class_count_log1p",
            "prior_same_class_missed_win_rate",
            "prior_same_class_score_mean",
            "prior_same_class_severe_error_rate",
            "prior_same_class_wdl_loss_mean",
        )
    )
)

_SEMANTIC_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*:[0-9a-f]{64}\Z")
_PLAYER_RE = re.compile(r"[^\s\x00]{1,256}\Z")
_MONTH_RE = re.compile(r"(20[0-9]{2}|21[0-9]{2}|2200)-(0[1-9]|1[0-2])\Z")
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_ACQUISITION_PURPOSES = {
    "evaluation-label-capture",
    "pregame-evidence-snapshot",
}


class MatchupExperimentSealError(DomainValidationError):
    """A prospective experiment policy cannot support a public claim."""


def _text(value: object, field_name: str, *, maximum: int = MAX_MATCHUP_SEAL_TEXT_BYTES) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or "\x00" in value
        or len(value.encode("utf-8")) > maximum
    ):
        raise MatchupExperimentSealError(f"{field_name} must be bounded canonical text")
    return value


def _semantic_id(value: object, field_name: str, *, prefix: str | None = None) -> str:
    clean = _text(value, field_name, maximum=320)
    if _SEMANTIC_ID_RE.fullmatch(clean) is None:
        raise MatchupExperimentSealError(f"{field_name} must be a semantic identifier")
    if prefix is not None and not clean.startswith(prefix + ":"):
        raise MatchupExperimentSealError(f"{field_name} has an unsupported identity namespace")
    return clean


def _player(value: object, field_name: str) -> str:
    clean = _text(value, field_name, maximum=256)
    if clean != clean.casefold() or _PLAYER_RE.fullmatch(clean) is None:
        raise MatchupExperimentSealError(f"{field_name} must be a casefolded player ID")
    return clean


def _integer(value: object, field_name: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise MatchupExperimentSealError(
            f"{field_name} must be an integer from {minimum} to {maximum}"
        )
    return value


def _canonical_text_tuple(
    value: object,
    field_name: str,
    *,
    minimum: int = 0,
    maximum: int,
    validator=_text,
) -> tuple[str, ...]:
    if type(value) is not tuple or not minimum <= len(value) <= maximum:
        raise MatchupExperimentSealError(f"{field_name} must be a bounded tuple")
    converted = tuple(validator(item, f"{field_name} item") for item in value)
    if converted != tuple(sorted(set(converted))):
        raise MatchupExperimentSealError(f"{field_name} must be sorted and unique")
    return converted


def _canonical_decimal_text(value: object, field_name: str) -> str:
    clean = _text(value, field_name, maximum=32)
    if "e" in clean.casefold() or clean.startswith(("+", "-")):
        raise MatchupExperimentSealError(f"{field_name} must be plain positive decimal text")
    try:
        number = Decimal(clean)
    except InvalidOperation as exc:
        raise MatchupExperimentSealError(f"{field_name} must be decimal text") from exc
    if not number.is_finite() or number <= 0:
        raise MatchupExperimentSealError(f"{field_name} must be positive and finite")
    canonical = format(number, "f")
    if "." in canonical:
        canonical = canonical.rstrip("0").rstrip(".")
    if clean != canonical:
        raise MatchupExperimentSealError(f"{field_name} must use canonical decimal text")
    return clean


def _validate_instance(value: object, expected: type, label: str) -> None:
    try:
        if type(value) is not expected:
            raise MatchupExperimentSealError(f"{label} must be an exact typed value")
        value.__post_init__()  # type: ignore[attr-defined]
    except MatchupExperimentSealError:
        raise
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise MatchupExperimentSealError(f"{label} is structurally forged") from exc


def _identified(prefix: str, key: str, content: Mapping[str, object]) -> dict[str, object]:
    return {key: semantic_id(prefix, content), **content}


def _next_utc_month_start(value: datetime) -> datetime:
    if value.month == 12:
        return datetime(value.year + 1, 1, 1, tzinfo=timezone.utc)
    return datetime(value.year, value.month + 1, 1, tzinfo=timezone.utc)


def _is_utc_month_start(value: datetime) -> bool:
    return value == datetime(value.year, value.month, 1, tzinfo=timezone.utc)


@dataclass(frozen=True, slots=True)
class ChessMatchupEstimandPolicy:
    """Exact future-game population and target orientation, without labels."""

    player_ids: tuple[str, ...]
    development_start_utc: datetime
    development_end_utc: datetime
    evaluation_start_utc: datetime
    evaluation_end_utc: datetime
    time_class: str
    time_control: str
    platform: str = "chesscom"
    environment: str = "online"
    rules: str = "chess"
    rated: bool = True
    outcome_classes: tuple[str, ...] = ("white_win", "draw", "black_win")
    contract_version: str = CHESS_MATCHUP_ESTIMAND_POLICY_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != CHESS_MATCHUP_ESTIMAND_POLICY_VERSION:
            raise MatchupExperimentSealError("estimand policy version is unsupported")
        players = _canonical_text_tuple(
            self.player_ids,
            "estimand player_ids",
            minimum=2,
            maximum=MAX_MATCHUP_SEAL_PLAYERS,
            validator=_player,
        )
        for name in (
            "development_start_utc",
            "development_end_utc",
            "evaluation_start_utc",
            "evaluation_end_utc",
        ):
            require_utc(getattr(self, name), name)
        if not self.development_start_utc < self.development_end_utc:
            raise MatchupExperimentSealError("development window must be nonempty")
        if not self.evaluation_start_utc < self.evaluation_end_utc:
            raise MatchupExperimentSealError("evaluation window must be nonempty")
        if self.development_end_utc > self.evaluation_start_utc:
            raise MatchupExperimentSealError("development and evaluation windows overlap")
        if (
            not _is_utc_month_start(self.development_start_utc)
            or not _is_utc_month_start(self.evaluation_start_utc)
            or self.development_end_utc != self.evaluation_start_utc
            or _next_utc_month_start(self.development_start_utc)
            != self.development_end_utc
            or _next_utc_month_start(self.evaluation_start_utc)
            != self.evaluation_end_utc
        ):
            raise MatchupExperimentSealError(
                "v1 requires consecutive full UTC development and evaluation months"
            )
        time_class = _text(self.time_class, "time_class", maximum=64)
        time_control = _text(self.time_control, "time_control", maximum=256)
        if time_class != time_class.casefold():
            raise MatchupExperimentSealError("time_class must be casefolded")
        if self.platform != "chesscom" or self.environment != "online":
            raise MatchupExperimentSealError("v1 estimand supports Chess.com online play only")
        if self.rules != "chess" or type(self.rated) is not bool or not self.rated:
            raise MatchupExperimentSealError("v1 estimand supports rated standard chess only")
        if self.outcome_classes != ("white_win", "draw", "black_win"):
            raise MatchupExperimentSealError("estimand outcome classes or orientation changed")
        try:
            chesscom_normalized_control_id(
                time_class=time_class,
                time_control=time_control,
            )
        except DomainValidationError as exc:
            raise MatchupExperimentSealError("estimand control is invalid") from exc
        object.__setattr__(self, "player_ids", players)

    @property
    def normalized_control_id(self) -> str:
        _validate_instance(self, ChessMatchupEstimandPolicy, "estimand policy")
        return chesscom_normalized_control_id(
            time_class=self.time_class,
            time_control=self.time_control,
        )

    def _unchecked_mapping(self) -> dict[str, object]:
        normalized_control_id = chesscom_normalized_control_id(
            time_class=self.time_class,
            time_control=self.time_control,
        )
        return {
            "contract_version": self.contract_version,
            "development_end_utc": utc_text(self.development_end_utc),
            "development_start_utc": utc_text(self.development_start_utc),
            "environment": self.environment,
            "evaluation_end_utc": utc_text(self.evaluation_end_utc),
            "evaluation_start_utc": utc_text(self.evaluation_start_utc),
            "interval_semantics": "half-open-event-start-utc-v1",
            "normalized_control_id": normalized_control_id,
            "observation_unit": "stable-source-game",
            "outcome_classes": list(self.outcome_classes),
            "platform": self.platform,
            "player_ids": list(self.player_ids),
            "rated": self.rated,
            "rating_scope": {
                "competition_context_id": chesscom_rating_competition_context_id(
                    rules=self.rules,
                    rated=self.rated,
                ),
                "normalized_control_id": normalized_control_id,
                "normalized_control_policy_id": NORMALIZED_CONTROL_POLICY,
                "rating_pool_id": chesscom_rating_pool_id(self.time_class),
                "source_authority_id": CHESSCOM_RATING_SOURCE_AUTHORITY_ID,
            },
            "rules": self.rules,
            "side_orientation": "white-is-side-a-v1",
            "target_population": "future-games-between-sealed-player-ids-v1",
            "time_class": self.time_class,
            "time_control": self.time_control,
        }

    @property
    def policy_id(self) -> str:
        _validate_instance(self, ChessMatchupEstimandPolicy, "estimand policy")
        return semantic_id(CHESS_MATCHUP_ESTIMAND_POLICY_VERSION, self._unchecked_mapping())

    def to_mapping(self) -> dict[str, object]:
        _validate_instance(self, ChessMatchupEstimandPolicy, "estimand policy")
        return _identified(
            CHESS_MATCHUP_ESTIMAND_POLICY_VERSION,
            "policy_id",
            self._unchecked_mapping(),
        )


@dataclass(frozen=True, slots=True)
class MatchupAcquisitionUnit:
    """One exact future Chess.com player-month retrieval intent."""

    player_id: str
    month: str
    scheduled_retrieval_at_utc: datetime
    purpose: str
    contract_version: str = MATCHUP_ACQUISITION_UNIT_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != MATCHUP_ACQUISITION_UNIT_VERSION:
            raise MatchupExperimentSealError("acquisition unit version is unsupported")
        _player(self.player_id, "acquisition unit player_id")
        month = _text(self.month, "acquisition unit month", maximum=7)
        if _MONTH_RE.fullmatch(month) is None:
            raise MatchupExperimentSealError("acquisition unit month must be YYYY-MM")
        require_utc(
            self.scheduled_retrieval_at_utc,
            "acquisition unit scheduled_retrieval_at_utc",
        )
        if self.purpose not in _ACQUISITION_PURPOSES:
            raise MatchupExperimentSealError("acquisition unit purpose is unsupported")

    def _unchecked_mapping(self) -> dict[str, object]:
        return {
            "contract_version": self.contract_version,
            "month": self.month,
            "player_id": self.player_id,
            "purpose": self.purpose,
            "scheduled_retrieval_at_utc": utc_text(self.scheduled_retrieval_at_utc),
        }

    @property
    def unit_id(self) -> str:
        _validate_instance(self, MatchupAcquisitionUnit, "acquisition unit")
        return semantic_id(MATCHUP_ACQUISITION_UNIT_VERSION, self._unchecked_mapping())

    def to_mapping(self) -> dict[str, object]:
        _validate_instance(self, MatchupAcquisitionUnit, "acquisition unit")
        return _identified(
            MATCHUP_ACQUISITION_UNIT_VERSION,
            "unit_id",
            self._unchecked_mapping(),
        )


def _acquisition_sort_key(
    value: MatchupAcquisitionUnit,
) -> tuple[datetime, str, str, str, str]:
    return (
        value.scheduled_retrieval_at_utc,
        value.player_id,
        value.month,
        value.purpose,
        value.unit_id,
    )


@dataclass(frozen=True, slots=True)
class MatchupAcquisitionSchedulePolicy:
    """Deterministic retrieval schedule; it grants no execution permission."""

    units: tuple[MatchupAcquisitionUnit, ...]
    source_contract_version: str = CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION
    exact_bundle_resolution_policy: str = "existing-exact-bundle-resolver-required-v1"
    correction_policy: str = "new-explicit-bundle-selection-required-v1"
    missed_slot_policy: str = "record-missed-never-backdate-availability-v1"
    network_execution_authorized: bool = False
    source_write_authorized: bool = False
    contract_version: str = MATCHUP_ACQUISITION_SCHEDULE_POLICY_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != MATCHUP_ACQUISITION_SCHEDULE_POLICY_VERSION:
            raise MatchupExperimentSealError("acquisition schedule version is unsupported")
        if type(self.units) is not tuple or not 1 <= len(self.units) <= MAX_MATCHUP_ACQUISITION_UNITS:
            raise MatchupExperimentSealError("acquisition units must be a bounded tuple")
        if not all(type(item) is MatchupAcquisitionUnit for item in self.units):
            raise MatchupExperimentSealError("acquisition schedule contains an invalid unit")
        for item in self.units:
            _validate_instance(item, MatchupAcquisitionUnit, "acquisition unit")
        ordered = tuple(sorted(self.units, key=_acquisition_sort_key))
        if self.units != ordered or len({item.unit_id for item in self.units}) != len(self.units):
            raise MatchupExperimentSealError("acquisition units must be canonical and unique")
        if self.source_contract_version != CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION:
            raise MatchupExperimentSealError("acquisition source contract is unsupported")
        if self.exact_bundle_resolution_policy != "existing-exact-bundle-resolver-required-v1":
            raise MatchupExperimentSealError("exact bundle resolution policy is unsupported")
        if self.correction_policy != "new-explicit-bundle-selection-required-v1":
            raise MatchupExperimentSealError("correction policy is unsupported")
        if self.missed_slot_policy != "record-missed-never-backdate-availability-v1":
            raise MatchupExperimentSealError("missed-slot policy is unsupported")
        if type(self.network_execution_authorized) is not bool or self.network_execution_authorized:
            raise MatchupExperimentSealError("seal cannot authorize network execution")
        if type(self.source_write_authorized) is not bool or self.source_write_authorized:
            raise MatchupExperimentSealError("seal cannot authorize source writes")

    def _unchecked_mapping(self) -> dict[str, object]:
        return {
            "contract_version": self.contract_version,
            "correction_policy": self.correction_policy,
            "exact_bundle_resolution_policy": self.exact_bundle_resolution_policy,
            "missed_slot_policy": self.missed_slot_policy,
            "network_execution_authorized": self.network_execution_authorized,
            "source_contract_version": self.source_contract_version,
            "source_write_authorized": self.source_write_authorized,
            "unit_count": len(self.units),
            "units": [item.to_mapping() for item in self.units],
        }

    @property
    def policy_id(self) -> str:
        _validate_instance(self, MatchupAcquisitionSchedulePolicy, "acquisition schedule")
        return semantic_id(
            MATCHUP_ACQUISITION_SCHEDULE_POLICY_VERSION,
            self._unchecked_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        _validate_instance(self, MatchupAcquisitionSchedulePolicy, "acquisition schedule")
        return _identified(
            MATCHUP_ACQUISITION_SCHEDULE_POLICY_VERSION,
            "policy_id",
            self._unchecked_mapping(),
        )


@dataclass(frozen=True, slots=True)
class MatchupFeaturePolicy:
    """Pregame-only baseline and one bounded enrichment family."""

    feature_names: tuple[str, ...] = SUPPORTED_MATCHUP_FEATURE_NAMES
    minimum_history_games_per_side: int = 10
    minimum_feature_availability_ppm: int = 800_000
    ridge_penalties: tuple[str, ...] = ("0.1", "1", "10")
    maximum_fit_count: int = 3
    baseline_rating_scale_milli: int = 400_000
    baseline_white_advantage_milli: int = 35_000
    baseline_draw_parameter_millionths: int = 600_000
    baseline_model_family: str = "davidson-elo-v1"
    enrichment_model_family: str = "multinomial-logit-rating-offset-ridge-v1"
    baseline_missing_policy: str = "refuse-forecast-without-operational-pregame-ratings-v1"
    enrichment_missing_policy: str = "rating-only-baseline-fallback-v1"
    rating_evidence_clock: str = "source-only-operational-strictly-before-target-start-v1"
    history_evidence_clock: str = "complete-derived-operational-strictly-before-target-start-v1"
    target_game_exclusion_policy: str = "exclude-target-and-same-time-or-future-evidence-v1"
    feature_formula_id: str = MATCHUP_CALIBRATION_FEATURE_FORMULA_ID
    contract_version: str = MATCHUP_FEATURE_POLICY_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != MATCHUP_FEATURE_POLICY_VERSION:
            raise MatchupExperimentSealError("feature policy version is unsupported")
        names = _canonical_text_tuple(
            self.feature_names,
            "feature_names",
            minimum=1,
            maximum=MAX_MATCHUP_FEATURES,
        )
        if not set(names) <= set(SUPPORTED_MATCHUP_FEATURE_NAMES):
            raise MatchupExperimentSealError("feature policy names an unsupported feature")
        _integer(
            self.minimum_history_games_per_side,
            "minimum_history_games_per_side",
            minimum=1,
            maximum=10_000,
        )
        _integer(
            self.minimum_feature_availability_ppm,
            "minimum_feature_availability_ppm",
            minimum=1,
            maximum=1_000_000,
        )
        if type(self.ridge_penalties) is not tuple or not 1 <= len(self.ridge_penalties) <= 16:
            raise MatchupExperimentSealError("ridge_penalties must be a bounded tuple")
        penalties = tuple(
            _canonical_decimal_text(item, "ridge penalty") for item in self.ridge_penalties
        )
        if len(set(penalties)) != len(penalties) or tuple(
            sorted(penalties, key=Decimal)
        ) != penalties:
            raise MatchupExperimentSealError("ridge penalties must be numerically sorted and unique")
        if self.maximum_fit_count != len(penalties) or self.maximum_fit_count > 3:
            raise MatchupExperimentSealError("v1 enrichment policy permits at most three fixed fits")
        _integer(
            self.baseline_rating_scale_milli,
            "baseline_rating_scale_milli",
            minimum=1,
            maximum=100_000_000,
        )
        _integer(
            self.baseline_white_advantage_milli,
            "baseline_white_advantage_milli",
            minimum=-10_000_000,
            maximum=10_000_000,
        )
        _integer(
            self.baseline_draw_parameter_millionths,
            "baseline_draw_parameter_millionths",
            minimum=0,
            maximum=100_000_000,
        )
        fixed = {
            "baseline_model_family": "davidson-elo-v1",
            "enrichment_model_family": "multinomial-logit-rating-offset-ridge-v1",
            "baseline_missing_policy": "refuse-forecast-without-operational-pregame-ratings-v1",
            "enrichment_missing_policy": "rating-only-baseline-fallback-v1",
            "rating_evidence_clock": "source-only-operational-strictly-before-target-start-v1",
            "history_evidence_clock": "complete-derived-operational-strictly-before-target-start-v1",
            "target_game_exclusion_policy": "exclude-target-and-same-time-or-future-evidence-v1",
            "feature_formula_id": MATCHUP_CALIBRATION_FEATURE_FORMULA_ID,
        }
        for name, expected in fixed.items():
            if getattr(self, name) != expected:
                raise MatchupExperimentSealError(f"{name} is unsupported")
        object.__setattr__(self, "feature_names", names)
        object.__setattr__(self, "ridge_penalties", penalties)

    @property
    def feature_vocabulary_id(self) -> str:
        _validate_instance(self, MatchupFeaturePolicy, "feature policy")
        return semantic_id(
            "matchup-sealed-feature-vocabulary-v1",
            {"feature_names": list(self.feature_names)},
        )

    def _unchecked_mapping(self) -> dict[str, object]:
        baseline_parameters = {
            "draw_parameter_millionths": self.baseline_draw_parameter_millionths,
            "rating_scale_milli": self.baseline_rating_scale_milli,
            "white_advantage_milli": self.baseline_white_advantage_milli,
        }
        return {
            "baseline_config_id": semantic_id(
                "sealed-davidson-elo-config-v1",
                baseline_parameters,
            ),
            "baseline_missing_policy": self.baseline_missing_policy,
            "baseline_model_family": self.baseline_model_family,
            "baseline_parameters": baseline_parameters,
            "contract_version": self.contract_version,
            "enrichment_missing_policy": self.enrichment_missing_policy,
            "enrichment_model_family": self.enrichment_model_family,
            "feature_formula_id": self.feature_formula_id,
            "feature_names": list(self.feature_names),
            "feature_vocabulary_id": semantic_id(
                "matchup-sealed-feature-vocabulary-v1",
                {"feature_names": list(self.feature_names)},
            ),
            "history_evidence_clock": self.history_evidence_clock,
            "maximum_fit_count": self.maximum_fit_count,
            "minimum_feature_availability_ppm": self.minimum_feature_availability_ppm,
            "minimum_history_games_per_side": self.minimum_history_games_per_side,
            "model_selection_scope": "development-window-only-v1",
            "rating_evidence_clock": self.rating_evidence_clock,
            "ridge_penalties": list(self.ridge_penalties),
            "target_game_exclusion_policy": self.target_game_exclusion_policy,
        }

    @property
    def policy_id(self) -> str:
        _validate_instance(self, MatchupFeaturePolicy, "feature policy")
        return semantic_id(MATCHUP_FEATURE_POLICY_VERSION, self._unchecked_mapping())

    def to_mapping(self) -> dict[str, object]:
        _validate_instance(self, MatchupFeaturePolicy, "feature policy")
        return _identified(
            MATCHUP_FEATURE_POLICY_VERSION,
            "policy_id",
            self._unchecked_mapping(),
        )


@dataclass(frozen=True, slots=True)
class MatchupDependenceEvaluationPolicy:
    """Fixed dependence-aware evaluation and planning-readiness thresholds."""

    minimum_distinct_players: int = 32
    minimum_distinct_pairs: int = 40
    minimum_event_days: int = 8
    max_player_game_share_ppm: int = 500_000
    max_pair_game_share_ppm: int = 100_000
    bootstrap_block_days: tuple[int, ...] = (1, 3, 7)
    bootstrap_replicates: int = 10_000
    alpha_ppm: int = 50_000
    target_power_ppm: int = 800_000
    minimum_mean_log_loss_improvement_micro_nats: int = 10_000
    primary_metric: str = "paired-multiclass-log-loss-difference-v1"
    secondary_metrics: tuple[str, ...] = (
        "forecast-coverage-v1",
        "multiclass-brier-score-v1",
        "reliability-diagram-v1",
    )
    primary_uncertainty_method: str = "dyadic-cluster-robust-loss-difference-v1"
    sensitivity_method: str = "paired-utc-day-block-bootstrap-v1"
    influence_checks: tuple[str, ...] = (
        "leave-one-player-out-v1",
        "leave-one-unordered-pair-out-v1",
    )
    contract_version: str = MATCHUP_DEPENDENCE_EVALUATION_POLICY_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != MATCHUP_DEPENDENCE_EVALUATION_POLICY_VERSION:
            raise MatchupExperimentSealError("dependence evaluation version is unsupported")
        for name, maximum in (
            ("minimum_distinct_players", MAX_MATCHUP_SEAL_PLAYERS),
            ("minimum_distinct_pairs", 100_000),
            ("minimum_event_days", 10_000),
        ):
            _integer(getattr(self, name), name, minimum=1, maximum=maximum)
        for name in (
            "max_player_game_share_ppm",
            "max_pair_game_share_ppm",
            "alpha_ppm",
            "target_power_ppm",
        ):
            _integer(getattr(self, name), name, minimum=1, maximum=1_000_000)
        _integer(
            self.minimum_mean_log_loss_improvement_micro_nats,
            "minimum_mean_log_loss_improvement_micro_nats",
            minimum=1,
            maximum=10_000_000,
        )
        if (
            type(self.bootstrap_block_days) is not tuple
            or not 1 <= len(self.bootstrap_block_days) <= 32
            or any(
                isinstance(item, bool) or not isinstance(item, int) or not 1 <= item <= 366
                for item in self.bootstrap_block_days
            )
            or self.bootstrap_block_days != tuple(sorted(set(self.bootstrap_block_days)))
        ):
            raise MatchupExperimentSealError("bootstrap block days must be canonical")
        _integer(
            self.bootstrap_replicates,
            "bootstrap_replicates",
            minimum=1_000,
            maximum=100_000,
        )
        if self.primary_metric != "paired-multiclass-log-loss-difference-v1":
            raise MatchupExperimentSealError("primary metric is unsupported")
        secondary = _canonical_text_tuple(
            self.secondary_metrics,
            "secondary_metrics",
            minimum=1,
            maximum=16,
        )
        if secondary != (
            "forecast-coverage-v1",
            "multiclass-brier-score-v1",
            "reliability-diagram-v1",
        ):
            raise MatchupExperimentSealError("secondary metric policy is unsupported")
        if self.primary_uncertainty_method != "dyadic-cluster-robust-loss-difference-v1":
            raise MatchupExperimentSealError("primary uncertainty method is unsupported")
        if self.sensitivity_method != "paired-utc-day-block-bootstrap-v1":
            raise MatchupExperimentSealError("sensitivity method is unsupported")
        influence = _canonical_text_tuple(
            self.influence_checks,
            "influence_checks",
            minimum=1,
            maximum=16,
        )
        if influence != (
            "leave-one-player-out-v1",
            "leave-one-unordered-pair-out-v1",
        ):
            raise MatchupExperimentSealError("influence checks are unsupported")
        object.__setattr__(self, "secondary_metrics", secondary)
        object.__setattr__(self, "influence_checks", influence)

    def _unchecked_mapping(self) -> dict[str, object]:
        return {
            "alpha_ppm": self.alpha_ppm,
            "bootstrap_block_days": list(self.bootstrap_block_days),
            "bootstrap_replicates": self.bootstrap_replicates,
            "contract_version": self.contract_version,
            "effective_sample_size_method": "not-estimated-at-seal-boundary",
            "influence_checks": list(self.influence_checks),
            "max_pair_game_share_ppm": self.max_pair_game_share_ppm,
            "max_player_game_share_ppm": self.max_player_game_share_ppm,
            "minimum_distinct_pairs": self.minimum_distinct_pairs,
            "minimum_distinct_players": self.minimum_distinct_players,
            "minimum_event_days": self.minimum_event_days,
            "minimum_mean_log_loss_improvement_micro_nats": (
                self.minimum_mean_log_loss_improvement_micro_nats
            ),
            "multiplicity_policy": "one-primary-comparison-v1",
            "primary_metric": self.primary_metric,
            "primary_uncertainty_method": self.primary_uncertainty_method,
            "raw_n_is_effective_n": False,
            "secondary_metrics": list(self.secondary_metrics),
            "sensitivity_method": self.sensitivity_method,
            "stopping_rule": "fixed-window-no-outcome-dependent-extension-v1",
            "target_power_ppm": self.target_power_ppm,
        }

    @property
    def policy_id(self) -> str:
        _validate_instance(
            self,
            MatchupDependenceEvaluationPolicy,
            "dependence evaluation policy",
        )
        return semantic_id(
            MATCHUP_DEPENDENCE_EVALUATION_POLICY_VERSION,
            self._unchecked_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        _validate_instance(
            self,
            MatchupDependenceEvaluationPolicy,
            "dependence evaluation policy",
        )
        return _identified(
            MATCHUP_DEPENDENCE_EVALUATION_POLICY_VERSION,
            "policy_id",
            self._unchecked_mapping(),
        )


def _month_start(value: str) -> datetime:
    year_text, month_text = value.split("-", 1)
    return datetime(int(year_text), int(month_text), 1, tzinfo=timezone.utc)


@dataclass(frozen=True, slots=True)
class ProspectiveMatchupExperimentSeal:
    """Content-addressed local policy graph with deliberately bounded claims."""

    planning_inventory_id: str
    planning_partition_spec_id: str
    declared_at_utc: datetime
    estimand: ChessMatchupEstimandPolicy
    acquisition_schedule: MatchupAcquisitionSchedulePolicy
    feature_policy: MatchupFeaturePolicy
    dependence_evaluation_policy: MatchupDependenceEvaluationPolicy
    contract_version: str = PROSPECTIVE_MATCHUP_EXPERIMENT_SEAL_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != PROSPECTIVE_MATCHUP_EXPERIMENT_SEAL_VERSION:
            raise MatchupExperimentSealError("prospective seal version is unsupported")
        _semantic_id(
            self.planning_inventory_id,
            "planning_inventory_id",
            prefix="chess-game-candidate-inventory-v1",
        )
        _semantic_id(
            self.planning_partition_spec_id,
            "planning_partition_spec_id",
            prefix="cohort-candidate-partition-spec-v1",
        )
        require_utc(self.declared_at_utc, "declared_at_utc")
        _validate_instance(self.estimand, ChessMatchupEstimandPolicy, "estimand policy")
        _validate_instance(
            self.acquisition_schedule,
            MatchupAcquisitionSchedulePolicy,
            "acquisition schedule",
        )
        _validate_instance(self.feature_policy, MatchupFeaturePolicy, "feature policy")
        _validate_instance(
            self.dependence_evaluation_policy,
            MatchupDependenceEvaluationPolicy,
            "dependence evaluation policy",
        )
        if self.declared_at_utc >= self.estimand.evaluation_start_utc:
            raise MatchupExperimentSealError(
                "declared seal time must be strictly before evaluation start"
            )
        players = set(self.estimand.player_ids)
        development_month = self.estimand.development_start_utc.strftime("%Y-%m")
        evaluation_month = self.estimand.evaluation_start_utc.strftime("%Y-%m")
        unit_players = {item.player_id for item in self.acquisition_schedule.units}
        if unit_players != players:
            raise MatchupExperimentSealError(
                "acquisition schedule must cover exactly the sealed player universe"
            )
        pre_evaluation_snapshots: set[str] = set()
        label_captures: set[str] = set()
        for unit in self.acquisition_schedule.units:
            if _month_start(unit.month) > unit.scheduled_retrieval_at_utc:
                raise MatchupExperimentSealError(
                    "acquisition schedule cannot retrieve a future player-month"
                )
            if unit.purpose == "pregame-evidence-snapshot":
                if unit.scheduled_retrieval_at_utc >= self.estimand.evaluation_end_utc:
                    raise MatchupExperimentSealError(
                        "pregame evidence snapshot must precede evaluation end"
                    )
                if (
                    unit.month == development_month
                    and unit.scheduled_retrieval_at_utc
                    < self.estimand.evaluation_start_utc
                ):
                    pre_evaluation_snapshots.add(unit.player_id)
            else:
                if unit.scheduled_retrieval_at_utc < self.estimand.evaluation_end_utc:
                    raise MatchupExperimentSealError(
                        "evaluation label capture cannot precede evaluation end"
                    )
                if unit.month != evaluation_month:
                    raise MatchupExperimentSealError(
                        "evaluation label capture must name the exact evaluation month"
                    )
                label_captures.add(unit.player_id)
        if pre_evaluation_snapshots != players:
            raise MatchupExperimentSealError(
                "every sealed player needs a pre-evaluation evidence snapshot"
            )
        if label_captures != players:
            raise MatchupExperimentSealError(
                "every sealed player needs a post-window evaluation label capture"
            )

    @property
    def blockers(self) -> tuple[str, ...]:
        _validate_instance(self, ProspectiveMatchupExperimentSeal, "prospective seal")
        return self._unchecked_blockers()

    def _unchecked_blockers(self) -> tuple[str, ...]:
        blockers = {
            "acquisition_execution_receipt_not_bound",
            "dyadic_estimator_result_not_bound",
            "effective_sample_size_not_estimated",
            "evaluation_evidence_access_controls_not_independently_verified",
            "external_timestamp_attestation_not_bound",
            "model_fit_artifact_not_bound",
            "outcome_blind_policy_choice_not_externally_attested",
            "power_simulation_receipt_not_bound",
            "sealed_holdout_partition_not_bound",
            "source_inventory_origin_not_replayed_at_source_free_boundary",
        }
        player_count = len(self.estimand.player_ids)
        if player_count < self.dependence_evaluation_policy.minimum_distinct_players:
            blockers.add("sealed_player_universe_below_minimum_distinct_players")
        if (
            player_count * (player_count - 1) // 2
            < self.dependence_evaluation_policy.minimum_distinct_pairs
        ):
            blockers.add("sealed_player_universe_cannot_reach_minimum_distinct_pairs")
        return tuple(sorted(blockers))

    def _unchecked_mapping(self) -> dict[str, object]:
        blockers = list(self._unchecked_blockers())
        return {
            "acquisition_schedule": self.acquisition_schedule.to_mapping(),
            "builder_version": PROSPECTIVE_MATCHUP_EXPERIMENT_BUILDER_VERSION,
            "claim_boundary": {
                "coefficients_retained": False,
                "content_addressing_proves_policy_bytes_only": True,
                "evaluation_outcomes_retained": False,
                "external_timestamp_attestation_bound": False,
                "fit_artifact_retained": False,
                "holdout_evidence_retained": False,
                "matchup_score_retained": False,
                "network_execution_receipt_retained": False,
                "outcome_blind_human_choice_authenticated": False,
                "prospective_timing_status": "declared-not-authenticated",
                "source_write_receipt_retained": False,
                "source_inventory_origin_authenticated": False,
                "training_rows_retained": False,
            },
            "contract_version": self.contract_version,
            "declared_at_utc": utc_text(self.declared_at_utc),
            "dependence_evaluation_policy": self.dependence_evaluation_policy.to_mapping(),
            "estimand": self.estimand.to_mapping(),
            "feature_policy": self.feature_policy.to_mapping(),
            "governance": {
                "amendment_policy": "new-content-addressed-seal-before-evaluation-start-v1",
                "fide_identity_inference_authorized": False,
                "postseal_model_or_policy_change_authorized": False,
                "repeated_evaluation_authorized": False,
                "cross_control_generalization_authorized": False,
                "outcome_dependent_extension_authorized": False,
            },
            "planning_inputs": {
                "inventory_id": self.planning_inventory_id,
                "inventory_origin_status": "caller-asserted-id-not-replayed-here",
                "partition_spec_id": self.planning_partition_spec_id,
                "partition_origin_status": "caller-asserted-id-not-replayed-here",
            },
            "readiness": {
                "blockers": blockers,
                "policy_graph_complete": True,
                "raw_n_claimed_as_effective_n": False,
                "status": "planning-only",
            },
        }

    @property
    def seal_id(self) -> str:
        validate_prospective_matchup_experiment_seal(self)
        return semantic_id(
            PROSPECTIVE_MATCHUP_EXPERIMENT_SEAL_VERSION,
            self._unchecked_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        validate_prospective_matchup_experiment_seal(self)
        return _identified(
            PROSPECTIVE_MATCHUP_EXPERIMENT_SEAL_VERSION,
            "seal_id",
            self._unchecked_mapping(),
        )


def validate_prospective_matchup_experiment_seal(
    value: ProspectiveMatchupExperimentSeal,
) -> None:
    _validate_instance(value, ProspectiveMatchupExperimentSeal, "prospective seal")


def canonical_matchup_experiment_seal_filename(
    value: ProspectiveMatchupExperimentSeal,
) -> str:
    validate_prospective_matchup_experiment_seal(value)
    return f"prospective-matchup-experiment-seal-{value.seal_id.rsplit(':', 1)[1]}.json"


def render_prospective_matchup_experiment_seal_bytes(
    value: ProspectiveMatchupExperimentSeal,
) -> bytes:
    validate_prospective_matchup_experiment_seal(value)
    raw = (canonical_json(value.to_mapping()) + "\n").encode("utf-8")
    if not 1 <= len(raw) <= MAX_MATCHUP_EXPERIMENT_SEAL_BYTES:
        raise MatchupExperimentSealError("prospective seal exceeds its byte bound")
    return raw


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise MatchupExperimentSealError(f"duplicate JSON key is forbidden: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> object:
    raise MatchupExperimentSealError(f"non-finite JSON constant is forbidden: {value}")


def _parse_integer(value: str) -> int:
    if len(value.lstrip("-")) > 18:
        raise MatchupExperimentSealError("JSON integer exceeds its digit bound")
    parsed = int(value)
    if not -(10**15) <= parsed <= 10**15:
        raise MatchupExperimentSealError("JSON integer exceeds its value bound")
    return parsed


def _reject_float(value: str) -> float:
    raise MatchupExperimentSealError(
        f"JSON floating point values are forbidden; use scaled integers or text: {value}"
    )


def _bounded_json(value: object, *, depth: int = 0) -> None:
    if depth > MAX_MATCHUP_SEAL_JSON_DEPTH:
        raise MatchupExperimentSealError("prospective seal exceeds its JSON depth bound")
    if value is None or type(value) in {bool, int}:
        return
    if isinstance(value, str):
        if len(value.encode("utf-8")) > MAX_MATCHUP_SEAL_TEXT_BYTES:
            raise MatchupExperimentSealError("prospective seal contains oversized text")
        return
    if type(value) is list:
        if len(value) > MAX_MATCHUP_ACQUISITION_UNITS * 4:
            raise MatchupExperimentSealError("prospective seal contains an oversized list")
        for item in value:
            _bounded_json(item, depth=depth + 1)
        return
    if type(value) is dict:
        if len(value) > MAX_MATCHUP_ACQUISITION_UNITS * 4:
            raise MatchupExperimentSealError("prospective seal contains an oversized object")
        for key, item in value.items():
            _text(key, "JSON key", maximum=256)
            _bounded_json(item, depth=depth + 1)
        return
    raise MatchupExperimentSealError("prospective seal contains a non-JSON value")


def _exact_dict(value: object, keys: set[str], field_name: str) -> dict[str, object]:
    if type(value) is not dict or set(value) != keys:
        raise MatchupExperimentSealError(f"{field_name} has an unsupported schema")
    return value


def _parse_estimand(value: object) -> ChessMatchupEstimandPolicy:
    mapping = _exact_dict(
        value,
        {
            "contract_version",
            "development_end_utc",
            "development_start_utc",
            "environment",
            "evaluation_end_utc",
            "evaluation_start_utc",
            "interval_semantics",
            "normalized_control_id",
            "observation_unit",
            "outcome_classes",
            "platform",
            "player_ids",
            "policy_id",
            "rated",
            "rating_scope",
            "rules",
            "side_orientation",
            "target_population",
            "time_class",
            "time_control",
        },
        "estimand policy",
    )
    players = mapping["player_ids"]
    outcomes = mapping["outcome_classes"]
    if type(players) is not list or type(outcomes) is not list:
        raise MatchupExperimentSealError("estimand collections must be JSON lists")
    try:
        parsed = ChessMatchupEstimandPolicy(
            player_ids=tuple(players),
            development_start_utc=parse_utc_text(
                mapping["development_start_utc"], "development_start_utc"
            ),
            development_end_utc=parse_utc_text(
                mapping["development_end_utc"], "development_end_utc"
            ),
            evaluation_start_utc=parse_utc_text(
                mapping["evaluation_start_utc"], "evaluation_start_utc"
            ),
            evaluation_end_utc=parse_utc_text(
                mapping["evaluation_end_utc"], "evaluation_end_utc"
            ),
            time_class=mapping["time_class"],
            time_control=mapping["time_control"],
            platform=mapping["platform"],
            environment=mapping["environment"],
            rules=mapping["rules"],
            rated=mapping["rated"],
            outcome_classes=tuple(outcomes),
            contract_version=mapping["contract_version"],
        )
    except (DomainValidationError, TypeError, ValueError, OverflowError) as exc:
        raise MatchupExperimentSealError("estimand policy fields are invalid") from exc
    if mapping != parsed.to_mapping():
        raise MatchupExperimentSealError("estimand policy differs from canonical replay")
    return parsed


def _parse_unit(value: object) -> MatchupAcquisitionUnit:
    mapping = _exact_dict(
        value,
        {
            "contract_version",
            "month",
            "player_id",
            "purpose",
            "scheduled_retrieval_at_utc",
            "unit_id",
        },
        "acquisition unit",
    )
    try:
        parsed = MatchupAcquisitionUnit(
            player_id=mapping["player_id"],
            month=mapping["month"],
            scheduled_retrieval_at_utc=parse_utc_text(
                mapping["scheduled_retrieval_at_utc"],
                "scheduled_retrieval_at_utc",
            ),
            purpose=mapping["purpose"],
            contract_version=mapping["contract_version"],
        )
    except (DomainValidationError, TypeError, ValueError, OverflowError) as exc:
        raise MatchupExperimentSealError("acquisition unit fields are invalid") from exc
    if mapping != parsed.to_mapping():
        raise MatchupExperimentSealError("acquisition unit differs from canonical replay")
    return parsed


def _parse_schedule(value: object) -> MatchupAcquisitionSchedulePolicy:
    mapping = _exact_dict(
        value,
        {
            "contract_version",
            "correction_policy",
            "exact_bundle_resolution_policy",
            "missed_slot_policy",
            "network_execution_authorized",
            "policy_id",
            "source_contract_version",
            "source_write_authorized",
            "unit_count",
            "units",
        },
        "acquisition schedule",
    )
    raw_units = mapping["units"]
    if type(raw_units) is not list or len(raw_units) > MAX_MATCHUP_ACQUISITION_UNITS:
        raise MatchupExperimentSealError("acquisition schedule units are invalid")
    try:
        parsed = MatchupAcquisitionSchedulePolicy(
            units=tuple(_parse_unit(item) for item in raw_units),
            source_contract_version=mapping["source_contract_version"],
            exact_bundle_resolution_policy=mapping["exact_bundle_resolution_policy"],
            correction_policy=mapping["correction_policy"],
            missed_slot_policy=mapping["missed_slot_policy"],
            network_execution_authorized=mapping["network_execution_authorized"],
            source_write_authorized=mapping["source_write_authorized"],
            contract_version=mapping["contract_version"],
        )
    except (DomainValidationError, TypeError, ValueError, OverflowError) as exc:
        raise MatchupExperimentSealError("acquisition schedule fields are invalid") from exc
    if mapping != parsed.to_mapping():
        raise MatchupExperimentSealError("acquisition schedule differs from canonical replay")
    return parsed


def _parse_feature_policy(value: object) -> MatchupFeaturePolicy:
    mapping = _exact_dict(
        value,
        {
            "baseline_config_id",
            "baseline_missing_policy",
            "baseline_model_family",
            "baseline_parameters",
            "contract_version",
            "enrichment_missing_policy",
            "enrichment_model_family",
            "feature_formula_id",
            "feature_names",
            "feature_vocabulary_id",
            "history_evidence_clock",
            "maximum_fit_count",
            "minimum_feature_availability_ppm",
            "minimum_history_games_per_side",
            "model_selection_scope",
            "policy_id",
            "rating_evidence_clock",
            "ridge_penalties",
            "target_game_exclusion_policy",
        },
        "feature policy",
    )
    names = mapping["feature_names"]
    penalties = mapping["ridge_penalties"]
    parameters = _exact_dict(
        mapping["baseline_parameters"],
        {
            "draw_parameter_millionths",
            "rating_scale_milli",
            "white_advantage_milli",
        },
        "baseline parameters",
    )
    if type(names) is not list or type(penalties) is not list:
        raise MatchupExperimentSealError("feature policy collections must be JSON lists")
    try:
        parsed = MatchupFeaturePolicy(
            feature_names=tuple(names),
            minimum_history_games_per_side=mapping["minimum_history_games_per_side"],
            minimum_feature_availability_ppm=mapping[
                "minimum_feature_availability_ppm"
            ],
            ridge_penalties=tuple(penalties),
            maximum_fit_count=mapping["maximum_fit_count"],
            baseline_rating_scale_milli=parameters["rating_scale_milli"],
            baseline_white_advantage_milli=parameters["white_advantage_milli"],
            baseline_draw_parameter_millionths=parameters[
                "draw_parameter_millionths"
            ],
            baseline_model_family=mapping["baseline_model_family"],
            enrichment_model_family=mapping["enrichment_model_family"],
            baseline_missing_policy=mapping["baseline_missing_policy"],
            enrichment_missing_policy=mapping["enrichment_missing_policy"],
            rating_evidence_clock=mapping["rating_evidence_clock"],
            history_evidence_clock=mapping["history_evidence_clock"],
            target_game_exclusion_policy=mapping["target_game_exclusion_policy"],
            feature_formula_id=mapping["feature_formula_id"],
            contract_version=mapping["contract_version"],
        )
    except (DomainValidationError, TypeError, ValueError, OverflowError) as exc:
        raise MatchupExperimentSealError("feature policy fields are invalid") from exc
    if mapping != parsed.to_mapping():
        raise MatchupExperimentSealError("feature policy differs from canonical replay")
    return parsed


def _parse_dependence(value: object) -> MatchupDependenceEvaluationPolicy:
    mapping = _exact_dict(
        value,
        {
            "alpha_ppm",
            "bootstrap_block_days",
            "bootstrap_replicates",
            "contract_version",
            "effective_sample_size_method",
            "influence_checks",
            "max_pair_game_share_ppm",
            "max_player_game_share_ppm",
            "minimum_distinct_pairs",
            "minimum_distinct_players",
            "minimum_event_days",
            "minimum_mean_log_loss_improvement_micro_nats",
            "multiplicity_policy",
            "policy_id",
            "primary_metric",
            "primary_uncertainty_method",
            "raw_n_is_effective_n",
            "secondary_metrics",
            "sensitivity_method",
            "stopping_rule",
            "target_power_ppm",
        },
        "dependence evaluation policy",
    )
    block_days = mapping["bootstrap_block_days"]
    secondary = mapping["secondary_metrics"]
    influence = mapping["influence_checks"]
    if type(block_days) is not list or type(secondary) is not list or type(influence) is not list:
        raise MatchupExperimentSealError("dependence policy collections must be JSON lists")
    try:
        parsed = MatchupDependenceEvaluationPolicy(
            minimum_distinct_players=mapping["minimum_distinct_players"],
            minimum_distinct_pairs=mapping["minimum_distinct_pairs"],
            minimum_event_days=mapping["minimum_event_days"],
            max_player_game_share_ppm=mapping["max_player_game_share_ppm"],
            max_pair_game_share_ppm=mapping["max_pair_game_share_ppm"],
            bootstrap_block_days=tuple(block_days),
            bootstrap_replicates=mapping["bootstrap_replicates"],
            alpha_ppm=mapping["alpha_ppm"],
            target_power_ppm=mapping["target_power_ppm"],
            minimum_mean_log_loss_improvement_micro_nats=mapping[
                "minimum_mean_log_loss_improvement_micro_nats"
            ],
            primary_metric=mapping["primary_metric"],
            secondary_metrics=tuple(secondary),
            primary_uncertainty_method=mapping["primary_uncertainty_method"],
            sensitivity_method=mapping["sensitivity_method"],
            influence_checks=tuple(influence),
            contract_version=mapping["contract_version"],
        )
    except (DomainValidationError, TypeError, ValueError, OverflowError) as exc:
        raise MatchupExperimentSealError("dependence policy fields are invalid") from exc
    if mapping != parsed.to_mapping():
        raise MatchupExperimentSealError("dependence policy differs from canonical replay")
    return parsed


def parse_prospective_matchup_experiment_seal(
    value: object,
) -> ProspectiveMatchupExperimentSeal:
    """Parse one exact canonical mapping and replay every derived policy claim."""

    mapping = _exact_dict(
        value,
        {
            "acquisition_schedule",
            "builder_version",
            "claim_boundary",
            "contract_version",
            "declared_at_utc",
            "dependence_evaluation_policy",
            "estimand",
            "feature_policy",
            "governance",
            "planning_inputs",
            "readiness",
            "seal_id",
        },
        "prospective matchup experiment seal",
    )
    planning = _exact_dict(
        mapping["planning_inputs"],
        {
            "inventory_id",
            "inventory_origin_status",
            "partition_origin_status",
            "partition_spec_id",
        },
        "planning inputs",
    )
    try:
        parsed = ProspectiveMatchupExperimentSeal(
            planning_inventory_id=planning["inventory_id"],
            planning_partition_spec_id=planning["partition_spec_id"],
            declared_at_utc=parse_utc_text(mapping["declared_at_utc"], "declared_at_utc"),
            estimand=_parse_estimand(mapping["estimand"]),
            acquisition_schedule=_parse_schedule(mapping["acquisition_schedule"]),
            feature_policy=_parse_feature_policy(mapping["feature_policy"]),
            dependence_evaluation_policy=_parse_dependence(
                mapping["dependence_evaluation_policy"]
            ),
            contract_version=mapping["contract_version"],
        )
    except (DomainValidationError, TypeError, ValueError, OverflowError) as exc:
        raise MatchupExperimentSealError("prospective seal fields are invalid") from exc
    if mapping != parsed.to_mapping():
        raise MatchupExperimentSealError("prospective seal differs from complete canonical replay")
    return parsed


def validate_prospective_matchup_experiment_seal_bytes(
    data: bytes,
) -> ProspectiveMatchupExperimentSeal:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_MATCHUP_EXPERIMENT_SEAL_BYTES:
        raise MatchupExperimentSealError("prospective seal bytes exceed their bound")
    if not data.endswith(b"\n") or data.endswith(b"\n\n"):
        raise MatchupExperimentSealError("prospective seal requires exactly one trailing LF")
    try:
        decoded = data.decode("utf-8")
        value = json.loads(
            decoded,
            object_pairs_hook=_strict_object,
            parse_constant=_reject_constant,
            parse_int=_parse_integer,
            parse_float=_reject_float,
        )
    except MatchupExperimentSealError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise MatchupExperimentSealError("prospective seal is not strict bounded JSON") from exc
    _bounded_json(value)
    parsed = parse_prospective_matchup_experiment_seal(value)
    expected = render_prospective_matchup_experiment_seal_bytes(parsed)
    if data != expected:
        raise MatchupExperimentSealError("prospective seal bytes are not canonical")
    return parsed


def load_prospective_matchup_experiment_seal(
    path: Path,
) -> ProspectiveMatchupExperimentSeal:
    """Load one direct single-link mode-0600 canonical seal."""

    parent_fd: int | None = None
    try:
        parent_fd = _open_direct_parent(path)
        raw, _metadata = _read_direct_at(
            parent_fd,
            path,
            maximum=MAX_MATCHUP_EXPERIMENT_SEAL_BYTES,
        )
        return validate_prospective_matchup_experiment_seal_bytes(raw)
    except MatchupExperimentSealError:
        raise
    except (OSError, SelectiveGameReportPublicationError) as exc:
        raise MatchupExperimentSealError(
            "prospective seal cannot be loaded as a direct private file"
        ) from exc
    finally:
        if parent_fd is not None:
            os.close(parent_fd)


@dataclass(frozen=True, slots=True)
class _MatchupExperimentSealWriteOutcome:
    path: Path
    sha256: str
    byte_count: int


def _write_prospective_matchup_experiment_seal(
    path: Path,
    value: ProspectiveMatchupExperimentSeal,
    *,
    expected_parent_identity: tuple[int, int] | None,
) -> _MatchupExperimentSealWriteOutcome:
    validate_prospective_matchup_experiment_seal(value)
    expected_name = canonical_matchup_experiment_seal_filename(value)
    if not isinstance(path, Path) or path.name != expected_name:
        raise MatchupExperimentSealError("prospective seal output filename is not canonical")
    raw = render_prospective_matchup_experiment_seal_bytes(value)
    try:
        outcome = _write_direct_canonical_bytes(
            path,
            raw,
            maximum=MAX_MATCHUP_EXPERIMENT_SEAL_BYTES,
            expected_parent_identity=expected_parent_identity,
        )
    except SelectiveGameReportPublicationError as exc:
        raise MatchupExperimentSealError("prospective seal publication failed") from exc
    return _MatchupExperimentSealWriteOutcome(
        path=outcome.path,
        sha256=outcome.sha256,
        byte_count=outcome.byte_count,
    )


def write_prospective_matchup_experiment_seal(
    path: Path,
    value: ProspectiveMatchupExperimentSeal,
) -> _MatchupExperimentSealWriteOutcome:
    """Create or exactly reuse the canonical seal; return no durable history claim."""

    return _write_prospective_matchup_experiment_seal(
        path,
        value,
        expected_parent_identity=None,
    )


def validate_prospective_matchup_experiment_seal_file(
    path: Path,
    *,
    expected: ProspectiveMatchupExperimentSeal,
) -> bytes:
    """Prove that a current direct private file is the exact replayed seal."""

    raw = render_prospective_matchup_experiment_seal_bytes(expected)
    try:
        parent_fd = _open_direct_parent(path)
        try:
            observed, _metadata = _read_direct_at(
                parent_fd,
                path,
                maximum=MAX_MATCHUP_EXPERIMENT_SEAL_BYTES,
            )
        finally:
            os.close(parent_fd)
    except (OSError, SelectiveGameReportPublicationError) as exc:
        raise MatchupExperimentSealError("published seal lost its direct binding") from exc
    if observed != raw:
        raise MatchupExperimentSealError("published file differs from canonical seal bytes")
    loaded = validate_prospective_matchup_experiment_seal_bytes(observed)
    if loaded.to_mapping() != expected.to_mapping():
        raise MatchupExperimentSealError("published file is not the expected seal")
    return observed


@dataclass(frozen=True, slots=True)
class ProspectiveMatchupExperimentSealResult:
    """Path-private dry/write result which replays policy and current file bytes."""

    seal: ProspectiveMatchupExperimentSeal
    output_path: Path = field(repr=False, compare=False)
    write_output: bool = False

    def __post_init__(self) -> None:
        validate_prospective_matchup_experiment_seal(self.seal)
        if (
            not isinstance(self.output_path, Path)
            or not self.output_path.is_absolute()
            or self.output_path != self.output_path.resolve(strict=False)
            or self.output_path.name != canonical_matchup_experiment_seal_filename(self.seal)
        ):
            raise MatchupExperimentSealError("seal result output path is not canonical")
        if type(self.write_output) is not bool:
            raise MatchupExperimentSealError("seal result write_output must be boolean")
        if self.write_output:
            validate_prospective_matchup_experiment_seal_file(
                self.output_path,
                expected=self.seal,
            )

    def _validate_public(self) -> None:
        _validate_instance(
            self,
            ProspectiveMatchupExperimentSealResult,
            "prospective seal result",
        )

    def _unchecked_mapping(self) -> dict[str, object]:
        raw = render_prospective_matchup_experiment_seal_bytes(self.seal)
        return {
            "mode": "verified-publication" if self.write_output else "dry-run-read-only",
            "output": {
                "byte_count": len(raw),
                "file_name": self.output_path.name,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "status": "verified-present" if self.write_output else "not-requested",
                "write_requested": self.write_output,
            },
            "workflow_claim_boundary": {
                "engine_evidence_retained": False,
                "fit_artifact_retained": False,
                "holdout_evidence_retained": False,
                "matchup_score_retained": False,
                "network_execution_receipt_retained": False,
                "output_write_requested": self.write_output,
                "source_write_receipt_retained": False,
                "training_rows_retained": False,
            },
            "seal": self.seal.to_mapping(),
            "workflow_version": PROSPECTIVE_MATCHUP_EXPERIMENT_RESULT_VERSION,
        }

    @property
    def result_id(self) -> str:
        self._validate_public()
        return semantic_id(
            PROSPECTIVE_MATCHUP_EXPERIMENT_RESULT_VERSION,
            self._unchecked_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        self._validate_public()
        content = self._unchecked_mapping()
        return {
            "result_id": semantic_id(
                PROSPECTIVE_MATCHUP_EXPERIMENT_RESULT_VERSION,
                content,
            ),
            **content,
        }


def build_prospective_matchup_experiment_seal_result(
    value: ProspectiveMatchupExperimentSeal,
    output_directory: Path,
    *,
    write_output: bool = False,
) -> ProspectiveMatchupExperimentSealResult:
    """Dry-plan or publish exactly one seal; no scientific execution occurs."""

    validate_prospective_matchup_experiment_seal(value)
    if type(write_output) is not bool:
        raise MatchupExperimentSealError("write_output must be boolean")
    if (
        not isinstance(output_directory, Path)
        or not output_directory.is_absolute()
        or output_directory != output_directory.resolve(strict=False)
    ):
        raise MatchupExperimentSealError("output directory must be absolute and canonical")
    output_path = output_directory / canonical_matchup_experiment_seal_filename(value)
    parent_fd: int | None = None
    try:
        parent_fd = _open_direct_parent(output_path)
    except (OSError, SelectiveGameReportPublicationError) as exc:
        raise MatchupExperimentSealError("output directory is not direct and available") from exc
    try:
        assert parent_fd is not None
        parent_metadata = os.fstat(parent_fd)
        parent_identity = (parent_metadata.st_dev, parent_metadata.st_ino)
        if write_output:
            raw = render_prospective_matchup_experiment_seal_bytes(value)
            outcome = _write_prospective_matchup_experiment_seal(
                output_path,
                value,
                expected_parent_identity=parent_identity,
            )
            if (
                outcome.path != output_path
                or outcome.sha256 != hashlib.sha256(raw).hexdigest()
                or outcome.byte_count != len(raw)
            ):
                raise MatchupExperimentSealError("seal writer outcome is inconsistent")
        result = ProspectiveMatchupExperimentSealResult(
            seal=value,
            output_path=output_path,
            write_output=write_output,
        )
        rebound_fd = _open_direct_parent(output_path)
        try:
            rebound = os.fstat(rebound_fd)
            if (rebound.st_dev, rebound.st_ino) != parent_identity:
                raise MatchupExperimentSealError(
                    "seal output directory was rebound during the workflow"
                )
        finally:
            os.close(rebound_fd)
        return result
    except (OSError, SelectiveGameReportPublicationError) as exc:
        raise MatchupExperimentSealError("seal output directory lost its binding") from exc
    finally:
        if parent_fd is not None:
            os.close(parent_fd)


def canonicalize_matchup_acquisition_units(
    values: Iterable[MatchupAcquisitionUnit],
) -> tuple[MatchupAcquisitionUnit, ...]:
    """Canonicalize caller iteration order before strict DTO construction."""

    try:
        units = tuple(islice(iter(values), MAX_MATCHUP_ACQUISITION_UNITS + 1))
    except (TypeError, MemoryError) as exc:
        raise MatchupExperimentSealError("acquisition units are not bounded iterable values") from exc
    if len(units) > MAX_MATCHUP_ACQUISITION_UNITS:
        raise MatchupExperimentSealError("acquisition unit count exceeds its preflight bound")
    if not all(type(item) is MatchupAcquisitionUnit for item in units):
        raise MatchupExperimentSealError("acquisition units contain an invalid value")
    return tuple(sorted(units, key=_acquisition_sort_key))


def canonicalize_matchup_player_ids(values: Iterable[str]) -> tuple[str, ...]:
    """Canonicalize exact Chess.com handle IDs without inferring real identity."""

    try:
        players = tuple(islice(iter(values), MAX_MATCHUP_SEAL_PLAYERS + 1))
    except (TypeError, MemoryError) as exc:
        raise MatchupExperimentSealError("player IDs are not bounded iterable values") from exc
    if len(players) > MAX_MATCHUP_SEAL_PLAYERS:
        raise MatchupExperimentSealError("player count exceeds its preflight bound")
    converted = tuple(_player(item, "player ID") for item in players)
    if len(set(converted)) != len(converted):
        raise MatchupExperimentSealError("player IDs contain a duplicate")
    return tuple(sorted(converted))


__all__ = [
    "CHESS_MATCHUP_ESTIMAND_POLICY_VERSION",
    "MATCHUP_ACQUISITION_SCHEDULE_POLICY_VERSION",
    "MATCHUP_DEPENDENCE_EVALUATION_POLICY_VERSION",
    "MATCHUP_FEATURE_POLICY_VERSION",
    "MAX_MATCHUP_EXPERIMENT_SEAL_BYTES",
    "PROSPECTIVE_MATCHUP_EXPERIMENT_SEAL_VERSION",
    "ChessMatchupEstimandPolicy",
    "MatchupAcquisitionSchedulePolicy",
    "MatchupAcquisitionUnit",
    "MatchupDependenceEvaluationPolicy",
    "MatchupExperimentSealError",
    "MatchupFeaturePolicy",
    "ProspectiveMatchupExperimentSeal",
    "ProspectiveMatchupExperimentSealResult",
    "build_prospective_matchup_experiment_seal_result",
    "canonical_matchup_experiment_seal_filename",
    "canonicalize_matchup_acquisition_units",
    "canonicalize_matchup_player_ids",
    "load_prospective_matchup_experiment_seal",
    "parse_prospective_matchup_experiment_seal",
    "render_prospective_matchup_experiment_seal_bytes",
    "validate_prospective_matchup_experiment_seal",
    "validate_prospective_matchup_experiment_seal_bytes",
    "validate_prospective_matchup_experiment_seal_file",
    "write_prospective_matchup_experiment_seal",
]
