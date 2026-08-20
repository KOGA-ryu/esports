"""Source-validated chronological rows for matchup calibration research.

This module turns reciprocal, independently verified player-profile artifacts
into one canonical pregame row per shared game.  It owns the time semantics:
retrospective reconstruction is kept separate from operational replay, target
game facts never enter either pregame snapshot, and White is always side A.

Feature arithmetic is delegated to the coefficient-free kernel shared with
``matchup_scoring``.  This module does not fit coefficients or score a future
matchup.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import Enum
import hashlib
import math
import os
from pathlib import Path
import re
import secrets
import stat
from types import MappingProxyType
from typing import Iterable, Mapping

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.domain import (
    DomainValidationError,
    Outcome,
    WdlProbabilities,
    require_utc,
    utc_text,
)
from probability_lab.matchup_calibration import (
    MATCHUP_CALIBRATION_FEATURE_FORMULA_ID,
    MAX_CALIBRATION_EXAMPLES,
    MAX_CALIBRATION_FEATURES,
    MatchupCalibrationContext,
    MatchupCalibrationDevelopmentDataset,
    MatchupCalibrationDevelopmentRow,
    MatchupCalibrationFeatureDefinition,
    MatchupCalibrationHoldout,
    MatchupCalibrationReadinessPolicy,
)
from probability_lab.player_profiles import (
    NORMALIZED_CONTROL_POLICY,
    OpeningEvidence,
    OpeningStatus,
    PlayerProfileConfig,
    PlayerProfileObservation,
    PlayerProfileSnapshot,
    PlayerProfileTarget,
    ProfileColor,
    ProfileOutcome,
    RatingEvidence,
    compile_player_profile,
)
from probability_lab.pregame_ratings import (
    CompactPregameRatingResolution,
    RatingAvailabilityPolicy,
    RatingScope,
    pregame_rating_context_id,
)
from probability_lab.profile_evidence import (
    PlayerProfileEvidenceArtifact,
    ProfilePerformanceReplayEntry,
)


MATCHUP_TRAINING_CONTRACT_VERSION = "matchup-chronological-dataset-v1"
MATCHUP_TRAINING_ROW_CONTRACT_VERSION = "matchup-chronological-row-v1"
MATCHUP_TRAINING_POLICY_VERSION = "matchup-training-policy-v1"
MATCHUP_TRAINING_CODE_VERSION = "matchup-training-builder-v2"
MATCHUP_TRAINING_CLAIM_BOUNDARY_VERSION = (
    "chronological-research-rows-are-not-validated-forecasts-v1"
)
MATCHUP_TRAINING_TARGET_OPENING_REASON = "pregame-opening-unavailable"
MATCHUP_TRAINING_TARGET_OPENING_POLICY = "always-missing-pregame-opening-v1"
MATCHUP_TRAINING_SIDE_ORIENTATION = "white-is-side-a-v1"

MAX_MATCHUP_TRAINING_SOURCE_ARTIFACTS = 64
MAX_MATCHUP_TRAINING_CANDIDATES = MAX_CALIBRATION_EXAMPLES
MAX_MATCHUP_TRAINING_ROWS = MAX_CALIBRATION_EXAMPLES
MAX_MATCHUP_TRAINING_FEATURE_CELLS = (
    MAX_MATCHUP_TRAINING_ROWS * MAX_CALIBRATION_FEATURES
)
MAX_MATCHUP_TRAINING_WORK = 5_000_000
MAX_MATCHUP_TRAINING_ARTIFACT_BYTES = 64 * 1024 * 1024
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@/-]{0,255}")
_PLAYER_ID = re.compile(r"[^\s]{1,256}")


class MatchupTrainingError(DomainValidationError):
    """Chronological training evidence is incomplete or contradictory."""


class MatchupChronologyMode(str, Enum):
    RETROSPECTIVE_RESEARCH = "retrospective-reconstructed-research-v1"
    OPERATIONAL_REPLAY = "operational-source-replay-v1"

    @property
    def rating_policy(self) -> RatingAvailabilityPolicy:
        return (
            RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED
            if self is MatchupChronologyMode.RETROSPECTIVE_RESEARCH
            else RatingAvailabilityPolicy.OPERATIONAL_SOURCE
        )


class MatchupDatasetPurpose(str, Enum):
    DEVELOPMENT = "development"
    SEALED_HOLDOUT = "sealed_holdout"


class MatchupTrainingWriteStatus(str, Enum):
    CREATED = "created"
    REUSED = "reused"


def _identifier(value: object, field_name: str) -> str:
    if not isinstance(value, str) or _IDENTIFIER.fullmatch(value) is None:
        raise MatchupTrainingError(f"{field_name} must be an exact identifier")
    return value


def _player_id(value: object, field_name: str) -> str:
    if (
        not isinstance(value, str)
        or value != value.strip().casefold()
        or _PLAYER_ID.fullmatch(value) is None
    ):
        raise MatchupTrainingError(f"{field_name} must be a casefolded player ID")
    return value


def _count(value: object, field_name: str, *, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= maximum:
        raise MatchupTrainingError(
            f"{field_name} must be an integer from zero to {maximum}"
        )
    return value


def _finite(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MatchupTrainingError(f"{field_name} must be a finite number")
    try:
        converted = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise MatchupTrainingError(f"{field_name} must be a finite number") from exc
    if not math.isfinite(converted):
        raise MatchupTrainingError(f"{field_name} must be a finite number")
    return converted


def _typed_tuple(
    value: object,
    field_name: str,
    expected: type,
    *,
    maximum: int,
) -> tuple:
    if type(value) is not tuple:
        raise MatchupTrainingError(f"{field_name} must be an immutable tuple")
    if len(value) > maximum or any(not isinstance(item, expected) for item in value):
        raise MatchupTrainingError(
            f"{field_name} must contain at most {maximum} {expected.__name__} values"
        )
    return value


def _canonical_ids(value: object, field_name: str, *, maximum: int) -> tuple[str, ...]:
    items = _typed_tuple(value, field_name, str, maximum=maximum)
    normalized = tuple(_identifier(item, f"{field_name} item") for item in items)
    if normalized != tuple(sorted(set(normalized))):
        raise MatchupTrainingError(f"{field_name} must be sorted and unique")
    return normalized


def _freeze_feature_values(
    value: Mapping[str, float],
    *,
    expected_names: tuple[str, ...],
) -> Mapping[str, float]:
    if not isinstance(value, Mapping) or set(value) != set(expected_names):
        raise MatchupTrainingError("feature values must exactly cover declared features")
    result: dict[str, float] = {}
    for name in expected_names:
        _identifier(name, "feature name")
        converted = _finite(value[name], f"feature value {name}")
        if abs(converted) > 1_000.0:
            raise MatchupTrainingError("feature value exceeds its defensive bound")
        result[name] = converted
    return MappingProxyType(result)


@dataclass(frozen=True, slots=True)
class MatchupTrainingWindow:
    start_utc: datetime
    end_utc: datetime
    purpose: MatchupDatasetPurpose

    def __post_init__(self) -> None:
        require_utc(self.start_utc, "training window start_utc")
        require_utc(self.end_utc, "training window end_utc")
        if self.start_utc >= self.end_utc:
            raise MatchupTrainingError("training window must have positive duration")
        if not isinstance(self.purpose, MatchupDatasetPurpose):
            raise MatchupTrainingError("training window purpose must be typed")

    @property
    def window_id(self) -> str:
        return semantic_id("matchup-training-window-v1", self.to_mapping())

    def contains_start(self, value: datetime) -> bool:
        require_utc(value, "candidate event_start_utc")
        return self.start_utc <= value < self.end_utc

    def admits_label(self, value: datetime) -> bool:
        require_utc(value, "candidate label_available_at_utc")
        return value < self.end_utc

    def to_mapping(self) -> dict[str, str]:
        return {
            "end_utc": utc_text(self.end_utc),
            "purpose": self.purpose.value,
            "start_utc": utc_text(self.start_utc),
        }


@dataclass(frozen=True, slots=True)
class MatchupTrainingBounds:
    max_source_artifacts: int = MAX_MATCHUP_TRAINING_SOURCE_ARTIFACTS
    max_candidate_events: int = MAX_MATCHUP_TRAINING_CANDIDATES
    max_rows: int = MAX_MATCHUP_TRAINING_ROWS
    max_feature_cells: int = MAX_MATCHUP_TRAINING_FEATURE_CELLS
    max_total_work: int = MAX_MATCHUP_TRAINING_WORK
    max_artifact_bytes: int = MAX_MATCHUP_TRAINING_ARTIFACT_BYTES

    def __post_init__(self) -> None:
        caps = {
            "max_source_artifacts": MAX_MATCHUP_TRAINING_SOURCE_ARTIFACTS,
            "max_candidate_events": MAX_MATCHUP_TRAINING_CANDIDATES,
            "max_rows": MAX_MATCHUP_TRAINING_ROWS,
            "max_feature_cells": MAX_MATCHUP_TRAINING_FEATURE_CELLS,
            "max_total_work": MAX_MATCHUP_TRAINING_WORK,
            "max_artifact_bytes": MAX_MATCHUP_TRAINING_ARTIFACT_BYTES,
        }
        for name, cap in caps.items():
            value = _count(getattr(self, name), name, maximum=cap)
            if value == 0:
                raise MatchupTrainingError(f"{name} must be positive")

    def to_mapping(self) -> dict[str, int]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True, slots=True)
class MatchupTrainingPolicy:
    chronology_mode: MatchupChronologyMode
    window: MatchupTrainingWindow
    rating_scope: RatingScope
    feature_formula_id: str = MATCHUP_CALIBRATION_FEATURE_FORMULA_ID
    target_opening_policy: str = MATCHUP_TRAINING_TARGET_OPENING_POLICY
    side_orientation: str = MATCHUP_TRAINING_SIDE_ORIENTATION
    policy_version: str = MATCHUP_TRAINING_POLICY_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.chronology_mode, MatchupChronologyMode):
            raise MatchupTrainingError("chronology_mode must be MatchupChronologyMode")
        if not isinstance(self.window, MatchupTrainingWindow):
            raise MatchupTrainingError("window must be MatchupTrainingWindow")
        if not isinstance(self.rating_scope, RatingScope):
            raise MatchupTrainingError("rating_scope must be RatingScope")
        if self.feature_formula_id != MATCHUP_CALIBRATION_FEATURE_FORMULA_ID:
            raise MatchupTrainingError("feature formula is unsupported")
        if self.target_opening_policy != MATCHUP_TRAINING_TARGET_OPENING_POLICY:
            raise MatchupTrainingError("target opening policy is unsupported")
        if self.side_orientation != MATCHUP_TRAINING_SIDE_ORIENTATION:
            raise MatchupTrainingError("side orientation is unsupported")
        if self.policy_version != MATCHUP_TRAINING_POLICY_VERSION:
            raise MatchupTrainingError("training policy version is unsupported")

    @property
    def normalized_control_id(self) -> str:
        return self.rating_scope.normalized_control_id

    @property
    def rating_context_id(self) -> str:
        return pregame_rating_context_id(
            self.rating_scope,
            self.chronology_mode.rating_policy,
        )

    @property
    def policy_id(self) -> str:
        return semantic_id("matchup-training-policy-v1", self.to_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {
            "chronology_mode": self.chronology_mode.value,
            "feature_formula_id": self.feature_formula_id,
            "policy_version": self.policy_version,
            "rating_context_id": self.rating_context_id,
            "rating_scope": self.rating_scope.to_mapping(),
            "side_orientation": self.side_orientation,
            "target_opening_policy": self.target_opening_policy,
            "window": {"window_id": self.window.window_id, **self.window.to_mapping()},
        }


@dataclass(frozen=True, slots=True)
class MatchupObservationViewReceipt:
    chronology_mode: MatchupChronologyMode
    source_profile_artifact_id: str
    source_observation_id: str
    source_profile_lineage_id: str
    viewed_observation_id: str
    actual_observed_at_utc: datetime
    admitted_observed_at_utc: datetime
    rating_resolution_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.chronology_mode, MatchupChronologyMode):
            raise MatchupTrainingError("observation view chronology mode must be typed")
        for name in (
            "source_profile_artifact_id",
            "source_observation_id",
            "source_profile_lineage_id",
            "viewed_observation_id",
        ):
            object.__setattr__(self, name, _identifier(getattr(self, name), name))
        require_utc(self.actual_observed_at_utc, "actual_observed_at_utc")
        require_utc(self.admitted_observed_at_utc, "admitted_observed_at_utc")
        if (
            self.chronology_mode is MatchupChronologyMode.OPERATIONAL_REPLAY
            and self.admitted_observed_at_utc != self.actual_observed_at_utc
        ):
            raise MatchupTrainingError("operational view must retain actual availability")
        resolutions = _canonical_ids(
            self.rating_resolution_ids,
            "rating_resolution_ids",
            maximum=2,
        )
        if len(resolutions) != 2:
            raise MatchupTrainingError("observation view requires two rating resolutions")
        object.__setattr__(self, "rating_resolution_ids", resolutions)

    @property
    def view_id(self) -> str:
        return semantic_id("matchup-observation-availability-view-v1", self.to_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {
            "actual_observed_at_utc": utc_text(self.actual_observed_at_utc),
            "admitted_observed_at_utc": utc_text(self.admitted_observed_at_utc),
            "chronology_mode": self.chronology_mode.value,
            "rating_resolution_ids": list(self.rating_resolution_ids),
            "source_observation_id": self.source_observation_id,
            "source_profile_artifact_id": self.source_profile_artifact_id,
            "source_profile_lineage_id": self.source_profile_lineage_id,
            "viewed_observation_id": self.viewed_observation_id,
        }


@dataclass(frozen=True, slots=True)
class MatchupRowSideReceipt:
    player_id: str
    color: ProfileColor
    source_profile_artifact_id: str
    source_profile_batch_id: str
    source_profile_selection_id: str
    source_rated_partition_id: str
    target_replay_entry_id: str
    target_observation_id: str
    target_rating_resolution_id: str
    target_rating_evidence_id: str
    target_rating_value: float
    profile_snapshot_id: str
    eligible_observation_ids: tuple[str, ...]
    eligible_observation_view_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "player_id", _player_id(self.player_id, "player_id"))
        if not isinstance(self.color, ProfileColor):
            raise MatchupTrainingError("row side color must be ProfileColor")
        for name in (
            "source_profile_artifact_id", "source_profile_batch_id",
            "source_profile_selection_id", "source_rated_partition_id",
            "target_replay_entry_id", "target_observation_id",
            "target_rating_resolution_id", "target_rating_evidence_id",
            "profile_snapshot_id",
        ):
            object.__setattr__(self, name, _identifier(getattr(self, name), name))
        rating = _finite(self.target_rating_value, "target_rating_value")
        if not 0.0 < rating <= 100_000.0:
            raise MatchupTrainingError("target rating is outside its bound")
        observations = _canonical_ids(
            self.eligible_observation_ids,
            "eligible_observation_ids",
            maximum=MAX_MATCHUP_TRAINING_CANDIDATES,
        )
        views = _canonical_ids(
            self.eligible_observation_view_ids,
            "eligible_observation_view_ids",
            maximum=MAX_MATCHUP_TRAINING_CANDIDATES,
        )
        if len(observations) != len(views):
            raise MatchupTrainingError("eligible observations and availability views differ")
        object.__setattr__(self, "target_rating_value", rating)
        object.__setattr__(self, "eligible_observation_ids", observations)
        object.__setattr__(self, "eligible_observation_view_ids", views)

    @property
    def receipt_id(self) -> str:
        return semantic_id("matchup-training-row-side-receipt-v1", self.to_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {
            "color": self.color.value,
            "eligible_observation_ids": list(self.eligible_observation_ids),
            "eligible_observation_view_ids": list(self.eligible_observation_view_ids),
            "player_id": self.player_id,
            "profile_snapshot_id": self.profile_snapshot_id,
            "source_profile_artifact_id": self.source_profile_artifact_id,
            "source_profile_batch_id": self.source_profile_batch_id,
            "source_profile_selection_id": self.source_profile_selection_id,
            "source_rated_partition_id": self.source_rated_partition_id,
            "target_observation_id": self.target_observation_id,
            "target_rating_evidence_id": self.target_rating_evidence_id,
            "target_rating_resolution_id": self.target_rating_resolution_id,
            "target_rating_value": self.target_rating_value,
            "target_replay_entry_id": self.target_replay_entry_id,
        }


@dataclass(frozen=True, slots=True)
class MatchupRowFeatureReceipt:
    metric_name: str
    metric_definition_id: str
    value: float
    status: str
    kernel_feature_receipt_id: str
    component_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "metric_name", _identifier(self.metric_name, "metric_name"))
        object.__setattr__(
            self,
            "metric_definition_id",
            _identifier(self.metric_definition_id, "metric_definition_id"),
        )
        object.__setattr__(
            self,
            "kernel_feature_receipt_id",
            _identifier(self.kernel_feature_receipt_id, "kernel_feature_receipt_id"),
        )
        converted = _finite(self.value, "feature receipt value")
        if abs(converted) > 1_000.0:
            raise MatchupTrainingError("feature receipt value exceeds its bound")
        if self.status not in {"observed", "no_paired_evidence"}:
            raise MatchupTrainingError("feature receipt status is unsupported")
        components = _canonical_ids(
            self.component_ids,
            "feature component_ids",
            maximum=MAX_MATCHUP_TRAINING_CANDIDATES,
        )
        if (not components) != (self.status == "no_paired_evidence"):
            raise MatchupTrainingError("feature status disagrees with its components")
        if self.status == "no_paired_evidence" and converted != 0.0:
            raise MatchupTrainingError(
                "no-paired-evidence feature receipt must retain exact zero"
            )
        object.__setattr__(self, "value", converted)
        object.__setattr__(self, "component_ids", components)

    @property
    def receipt_id(self) -> str:
        return semantic_id("matchup-training-feature-receipt-v1", self.to_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {
            "component_ids": list(self.component_ids),
            "kernel_feature_receipt_id": self.kernel_feature_receipt_id,
            "metric_definition_id": self.metric_definition_id,
            "metric_name": self.metric_name,
            "status": self.status,
            "value": self.value,
        }


@dataclass(frozen=True, slots=True)
class ChronologicalMatchupRow:
    contract_version: str
    chronology_mode: MatchupChronologyMode
    policy_id: str
    context_id: str
    profile_config_id: str
    source_game_id: str
    event_id: str
    event_start_utc: datetime
    outcome_observed_at_utc: datetime
    feature_freeze_at_utc: datetime
    outcome: Outcome
    baseline_probabilities: WdlProbabilities
    side_a: MatchupRowSideReceipt
    side_b: MatchupRowSideReceipt
    feature_formula_id: str
    feature_kernel_id: str
    feature_receipts: tuple[MatchupRowFeatureReceipt, ...]
    opening_path_audit_ids: tuple[str, ...]
    feature_kernel_work: int

    def __post_init__(self) -> None:
        if self.contract_version != MATCHUP_TRAINING_ROW_CONTRACT_VERSION:
            raise MatchupTrainingError("training row contract is unsupported")
        if not isinstance(self.chronology_mode, MatchupChronologyMode):
            raise MatchupTrainingError("training row chronology mode must be typed")
        for name in (
            "policy_id", "context_id", "profile_config_id", "source_game_id",
            "event_id", "feature_kernel_id",
        ):
            object.__setattr__(self, name, _identifier(getattr(self, name), name))
        require_utc(self.event_start_utc, "row event_start_utc")
        require_utc(self.outcome_observed_at_utc, "row outcome_observed_at_utc")
        require_utc(self.feature_freeze_at_utc, "row feature_freeze_at_utc")
        if self.feature_freeze_at_utc != self.event_start_utc:
            raise MatchupTrainingError("row features must freeze exactly at event start")
        if self.outcome_observed_at_utc <= self.event_start_utc:
            raise MatchupTrainingError("row outcome must resolve after event start")
        if not isinstance(self.outcome, Outcome):
            raise MatchupTrainingError("row outcome must be Outcome")
        if not isinstance(self.baseline_probabilities, WdlProbabilities):
            raise MatchupTrainingError("row baseline must be WdlProbabilities")
        if not isinstance(self.side_a, MatchupRowSideReceipt) or not isinstance(
            self.side_b, MatchupRowSideReceipt
        ):
            raise MatchupTrainingError("row sides must be typed receipts")
        if (
            self.side_a.color is not ProfileColor.WHITE
            or self.side_b.color is not ProfileColor.BLACK
            or self.side_a.player_id == self.side_b.player_id
        ):
            raise MatchupTrainingError("training rows require White as side A")
        if self.feature_formula_id != MATCHUP_CALIBRATION_FEATURE_FORMULA_ID:
            raise MatchupTrainingError("row feature formula is unsupported")
        receipts = _typed_tuple(
            self.feature_receipts,
            "feature_receipts",
            MatchupRowFeatureReceipt,
            maximum=MAX_CALIBRATION_FEATURES,
        )
        if (
            not receipts
            or receipts != tuple(sorted(receipts, key=lambda item: item.metric_name))
            or len({item.metric_name for item in receipts}) != len(receipts)
        ):
            raise MatchupTrainingError("row feature receipts must be nonempty and canonical")
        opening_ids = _canonical_ids(
            self.opening_path_audit_ids,
            "opening_path_audit_ids",
            maximum=MAX_MATCHUP_TRAINING_CANDIDATES,
        )
        work = _count(
            self.feature_kernel_work,
            "feature_kernel_work",
            maximum=MAX_MATCHUP_TRAINING_WORK,
        )
        object.__setattr__(self, "feature_receipts", receipts)
        object.__setattr__(self, "opening_path_audit_ids", opening_ids)
        object.__setattr__(self, "feature_kernel_work", work)

    @property
    def feature_values(self) -> Mapping[str, float]:
        return MappingProxyType(
            {item.metric_name: item.value for item in self.feature_receipts}
        )

    @property
    def feature_evidence_ids(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    self.feature_kernel_id,
                    *(item.receipt_id for item in self.feature_receipts),
                    *self.opening_path_audit_ids,
                }
            )
        )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "baseline_probabilities": {
                "draw": self.baseline_probabilities.draw,
                "side_a_win": self.baseline_probabilities.side_a_win,
                "side_b_win": self.baseline_probabilities.side_b_win,
            },
            "chronology_mode": self.chronology_mode.value,
            "context_id": self.context_id,
            "contract_version": self.contract_version,
            "event_id": self.event_id,
            "event_start_utc": utc_text(self.event_start_utc),
            "feature_evidence_ids": list(self.feature_evidence_ids),
            "feature_formula_id": self.feature_formula_id,
            "feature_freeze_at_utc": utc_text(self.feature_freeze_at_utc),
            "feature_kernel_id": self.feature_kernel_id,
            "feature_kernel_work": self.feature_kernel_work,
            "feature_receipts": [item.to_mapping() for item in self.feature_receipts],
            "feature_values": dict(self.feature_values),
            "opening_path_audit_ids": list(self.opening_path_audit_ids),
            "outcome": self.outcome.value,
            "outcome_observed_at_utc": utc_text(self.outcome_observed_at_utc),
            "policy_id": self.policy_id,
            "profile_config_id": self.profile_config_id,
            "side_a": {"receipt_id": self.side_a.receipt_id, **self.side_a.to_mapping()},
            "side_b": {"receipt_id": self.side_b.receipt_id, **self.side_b.to_mapping()},
            "source_game_id": self.source_game_id,
        }

    @property
    def row_id(self) -> str:
        return semantic_id("matchup-chronological-row-v1", self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {"row_id": self.row_id, **self._content_mapping()}

    def to_calibration_row(self) -> MatchupCalibrationDevelopmentRow:
        return MatchupCalibrationDevelopmentRow(
            event_id=self.event_id,
            event_start_utc=self.event_start_utc,
            outcome_observed_at_utc=self.outcome_observed_at_utc,
            side_a_player_id=self.side_a.player_id,
            side_b_player_id=self.side_b.player_id,
            side_a_profile_snapshot_id=self.side_a.profile_snapshot_id,
            side_b_profile_snapshot_id=self.side_b.profile_snapshot_id,
            side_a_source_profile_artifact_id=self.side_a.source_profile_artifact_id,
            side_b_source_profile_artifact_id=self.side_b.source_profile_artifact_id,
            outcome=self.outcome,
            baseline_probabilities=self.baseline_probabilities,
            feature_values=dict(self.feature_values),
            feature_evidence_ids=self.feature_evidence_ids,
        )


@dataclass(frozen=True, slots=True)
class MatchupCandidateAudit:
    source_game_id: str
    event_id: str
    event_start_utc: datetime
    game_end_utc: datetime
    label_available_at_utc: datetime
    white_player_id: str
    black_player_id: str
    source_profile_artifact_ids: tuple[str, ...]
    replay_entry_ids: tuple[str, ...]
    target_observation_ids: tuple[str, ...]
    blockers: tuple[str, ...]
    row_id: str | None

    def __post_init__(self) -> None:
        for name in ("source_game_id", "event_id"):
            object.__setattr__(self, name, _identifier(getattr(self, name), name))
        require_utc(self.event_start_utc, "candidate event_start_utc")
        require_utc(self.game_end_utc, "candidate game_end_utc")
        require_utc(self.label_available_at_utc, "candidate label_available_at_utc")
        if not self.event_start_utc < self.game_end_utc <= self.label_available_at_utc:
            raise MatchupTrainingError("candidate event/label chronology is invalid")
        object.__setattr__(
            self, "white_player_id", _player_id(self.white_player_id, "white_player_id")
        )
        object.__setattr__(
            self, "black_player_id", _player_id(self.black_player_id, "black_player_id")
        )
        if self.white_player_id == self.black_player_id:
            raise MatchupTrainingError("candidate participants must differ")
        for name in (
            "source_profile_artifact_ids",
            "replay_entry_ids",
            "target_observation_ids",
        ):
            values = _canonical_ids(getattr(self, name), name, maximum=2)
            if len(values) != 2:
                raise MatchupTrainingError(f"candidate {name} requires two IDs")
            object.__setattr__(self, name, values)
        blockers = _canonical_ids(self.blockers, "candidate blockers", maximum=16)
        if self.row_id is None:
            if not blockers:
                raise MatchupTrainingError("blocked candidate requires a blocker")
        else:
            object.__setattr__(self, "row_id", _identifier(self.row_id, "row_id"))
            if blockers:
                raise MatchupTrainingError("admitted candidate cannot carry blockers")
        object.__setattr__(self, "blockers", blockers)

    @property
    def status(self) -> str:
        return "admitted" if self.row_id is not None else "blocked"

    @property
    def audit_id(self) -> str:
        return semantic_id("matchup-training-candidate-audit-v1", self.to_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {
            "black_player_id": self.black_player_id,
            "blockers": list(self.blockers),
            "event_id": self.event_id,
            "event_start_utc": utc_text(self.event_start_utc),
            "game_end_utc": utc_text(self.game_end_utc),
            "label_available_at_utc": utc_text(self.label_available_at_utc),
            "replay_entry_ids": list(self.replay_entry_ids),
            "row_id": self.row_id,
            "source_game_id": self.source_game_id,
            "source_profile_artifact_ids": list(self.source_profile_artifact_ids),
            "status": self.status,
            "target_observation_ids": list(self.target_observation_ids),
            "white_player_id": self.white_player_id,
        }


@dataclass(frozen=True, slots=True)
class MatchupTrainingReadiness:
    candidate_count: int
    admitted_row_count: int
    blocked_candidate_count: int
    side_a_win_count: int
    draw_count: int
    side_b_win_count: int
    blockers: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in (
            "candidate_count", "admitted_row_count", "blocked_candidate_count",
            "side_a_win_count", "draw_count", "side_b_win_count",
        ):
            object.__setattr__(
                self,
                name,
                _count(getattr(self, name), name, maximum=MAX_MATCHUP_TRAINING_ROWS),
            )
        if self.admitted_row_count + self.blocked_candidate_count != self.candidate_count:
            raise MatchupTrainingError("readiness counts do not partition candidates")
        if (
            self.side_a_win_count + self.draw_count + self.side_b_win_count
            != self.admitted_row_count
        ):
            raise MatchupTrainingError("readiness outcome counts do not partition rows")
        blockers = _canonical_ids(self.blockers, "readiness blockers", maximum=64)
        if self.admitted_row_count == 0 and "no-admitted-chronological-rows" not in blockers:
            raise MatchupTrainingError("empty dataset requires its row blocker")
        if self.admitted_row_count > 0 and "no-admitted-chronological-rows" in blockers:
            raise MatchupTrainingError("nonempty dataset cannot carry its empty-row blocker")
        object.__setattr__(self, "blockers", blockers)

    @property
    def status(self) -> str:
        return "blocked" if self.admitted_row_count == 0 else "rows_constructed"

    def to_mapping(self) -> dict[str, object]:
        return {
            "admitted_row_count": self.admitted_row_count,
            "blocked_candidate_count": self.blocked_candidate_count,
            "blockers": list(self.blockers),
            "candidate_count": self.candidate_count,
            "outcome_counts": {
                Outcome.DRAW.value: self.draw_count,
                Outcome.SIDE_A_WIN.value: self.side_a_win_count,
                Outcome.SIDE_B_WIN.value: self.side_b_win_count,
            },
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class ChronologicalMatchupDataset:
    contract_version: str
    construction_code_version: str
    policy: MatchupTrainingPolicy
    bounds: MatchupTrainingBounds
    context: MatchupCalibrationContext
    profile_config: PlayerProfileConfig
    features: tuple[MatchupCalibrationFeatureDefinition, ...]
    source_profile_artifacts: tuple[PlayerProfileEvidenceArtifact, ...] = field(
        repr=False
    )
    observation_views: tuple[MatchupObservationViewReceipt, ...]
    candidate_audits: tuple[MatchupCandidateAudit, ...]
    rows: tuple[ChronologicalMatchupRow, ...]
    construction_work: int

    def __post_init__(self) -> None:
        if self.contract_version != MATCHUP_TRAINING_CONTRACT_VERSION:
            raise MatchupTrainingError("chronological dataset contract is unsupported")
        if self.construction_code_version != MATCHUP_TRAINING_CODE_VERSION:
            raise MatchupTrainingError("chronological dataset code version is unsupported")
        if not isinstance(self.policy, MatchupTrainingPolicy):
            raise MatchupTrainingError("dataset policy must be typed")
        if not isinstance(self.bounds, MatchupTrainingBounds):
            raise MatchupTrainingError("dataset bounds must be typed")
        if not isinstance(self.context, MatchupCalibrationContext):
            raise MatchupTrainingError("dataset context must be typed")
        if not isinstance(self.profile_config, PlayerProfileConfig):
            raise MatchupTrainingError("dataset profile config must be typed")
        _validate_policy_bindings(self.policy, self.profile_config, self.context)
        features = _typed_tuple(
            self.features,
            "dataset features",
            MatchupCalibrationFeatureDefinition,
            maximum=MAX_CALIBRATION_FEATURES,
        )
        if (
            not features
            or features != tuple(sorted(features, key=lambda item: item.metric_name))
            or len({item.metric_name for item in features}) != len(features)
        ):
            raise MatchupTrainingError("dataset features must be nonempty and canonical")
        sources = _typed_tuple(
            self.source_profile_artifacts,
            "source_profile_artifacts",
            PlayerProfileEvidenceArtifact,
            maximum=self.bounds.max_source_artifacts,
        )
        if len(sources) < 2:
            raise MatchupTrainingError("dataset requires at least two profile artifacts")
        source_ids = tuple(item.artifact_id for item in sources)
        subjects = tuple(item.profile_batch.selection.tracked_username for item in sources)
        if source_ids != tuple(sorted(set(source_ids))) or len(set(subjects)) != len(subjects):
            raise MatchupTrainingError("dataset sources must be canonical with unique subjects")
        views = _typed_tuple(
            self.observation_views,
            "observation_views",
            MatchupObservationViewReceipt,
            maximum=MAX_MATCHUP_TRAINING_CANDIDATES * 2,
        )
        if views != tuple(sorted(views, key=lambda item: item.view_id)) or len(
            {item.view_id for item in views}
        ) != len(views):
            raise MatchupTrainingError("observation views must be canonical")
        audits = _typed_tuple(
            self.candidate_audits,
            "candidate_audits",
            MatchupCandidateAudit,
            maximum=self.bounds.max_candidate_events,
        )
        if audits != tuple(
            sorted(audits, key=lambda item: (item.event_start_utc, item.event_id))
        ) or len({item.event_id for item in audits}) != len(audits):
            raise MatchupTrainingError("candidate audits must be canonical and unique")
        rows = _typed_tuple(
            self.rows,
            "chronological rows",
            ChronologicalMatchupRow,
            maximum=self.bounds.max_rows,
        )
        if rows != tuple(
            sorted(rows, key=lambda item: (item.event_start_utc, item.event_id))
        ) or len({item.event_id for item in rows}) != len(rows):
            raise MatchupTrainingError("dataset rows must be canonical and unique")
        admitted = {item.row_id for item in audits if item.row_id is not None}
        if admitted != {item.row_id for item in rows}:
            raise MatchupTrainingError("candidate audits do not exactly partition admitted rows")
        expected_names = tuple(item.metric_name for item in features)
        for row in rows:
            if (
                row.chronology_mode is not self.policy.chronology_mode
                or row.policy_id != self.policy.policy_id
                or row.context_id != _context_id(self.context)
                or row.profile_config_id != self.profile_config.config_id
                or not self.policy.window.contains_start(row.event_start_utc)
                or not self.policy.window.admits_label(row.outcome_observed_at_utc)
            ):
                raise MatchupTrainingError("row differs from its dataset policy or context")
            _freeze_feature_values(row.feature_values, expected_names=expected_names)
        feature_cells = len(rows) * len(features)
        if feature_cells > self.bounds.max_feature_cells:
            raise MatchupTrainingError("dataset feature cells exceed their bound")
        work = _count(
            self.construction_work,
            "construction_work",
            maximum=self.bounds.max_total_work,
        )
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "source_profile_artifacts", sources)
        object.__setattr__(self, "observation_views", views)
        object.__setattr__(self, "candidate_audits", audits)
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "construction_work", work)

    @property
    def source_profile_artifact_ids(self) -> tuple[str, ...]:
        return tuple(item.artifact_id for item in self.source_profile_artifacts)

    @property
    def source_profile_selection_ids(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                item.profile_batch.selection.selection_id
                for item in self.source_profile_artifacts
            )
        )

    @property
    def readiness(self) -> MatchupTrainingReadiness:
        blockers = {
            blocker for audit in self.candidate_audits for blocker in audit.blockers
        }
        if not self.candidate_audits:
            blockers.add("no-reciprocal-candidates")
        if not self.rows:
            blockers.add("no-admitted-chronological-rows")
        return MatchupTrainingReadiness(
            candidate_count=len(self.candidate_audits),
            admitted_row_count=len(self.rows),
            blocked_candidate_count=len(self.candidate_audits) - len(self.rows),
            side_a_win_count=sum(
                item.outcome is Outcome.SIDE_A_WIN for item in self.rows
            ),
            draw_count=sum(item.outcome is Outcome.DRAW for item in self.rows),
            side_b_win_count=sum(
                item.outcome is Outcome.SIDE_B_WIN for item in self.rows
            ),
            blockers=tuple(sorted(blockers)),
        )

    def _content_mapping(self) -> dict[str, object]:
        outcome_counts = {
            outcome.value: sum(item.outcome is outcome for item in self.rows)
            for outcome in Outcome
        }
        observed_feature_cells = sum(
            receipt.status == "observed"
            for row in self.rows
            for receipt in row.feature_receipts
        )
        no_paired_evidence_feature_cells = sum(
            receipt.status == "no_paired_evidence"
            for row in self.rows
            for receipt in row.feature_receipts
        )
        fully_observed_rows = sum(
            all(receipt.status == "observed" for receipt in row.feature_receipts)
            for row in self.rows
        )
        blocker_counts: dict[str, int] = {}
        for audit in self.candidate_audits:
            for blocker in audit.blockers:
                blocker_counts[blocker] = blocker_counts.get(blocker, 0) + 1
        return {
            "bounds": self.bounds.to_mapping(),
            "candidate_audits": [
                {"audit_id": item.audit_id, **item.to_mapping()}
                for item in self.candidate_audits
            ],
            "claim_boundary": {
                "calibrated_matchup_probability_available": False,
                "claim_boundary_version": MATCHUP_TRAINING_CLAIM_BOUNDARY_VERSION,
                "canonical_publication_requires_exact_source_replay": True,
                "content_addressing_authenticates_external_origin": False,
                "holdout_validation_performed": False,
                "operational_availability_policy_applied": (
                    self.policy.chronology_mode
                    is MatchupChronologyMode.OPERATIONAL_REPLAY
                ),
                "retrospective_reconstruction_only": (
                    self.policy.chronology_mode
                    is MatchupChronologyMode.RETROSPECTIVE_RESEARCH
                ),
            },
            "construction_code_version": self.construction_code_version,
            "construction_work": self.construction_work,
            "context": self.context.to_mapping(),
            "context_id": _context_id(self.context),
            "contract_version": self.contract_version,
            "counts": {
                "admitted_rows": len(self.rows),
                "blocked_candidates": len(self.candidate_audits) - len(self.rows),
                "candidate_events": len(self.candidate_audits),
                "feature_cells": len(self.rows) * len(self.features),
                "fully_observed_rows": fully_observed_rows,
                "incomplete_feature_rows": len(self.rows) - fully_observed_rows,
                "no_paired_evidence_feature_cells": (
                    no_paired_evidence_feature_cells
                ),
                "observation_views": len(self.observation_views),
                "observed_feature_cells": observed_feature_cells,
                "outcomes": outcome_counts,
            },
            "features": [item.to_mapping() for item in self.features],
            "observation_view_ids": [item.view_id for item in self.observation_views],
            "policy": {"policy_id": self.policy.policy_id, **self.policy.to_mapping()},
            "profile_config": {
                "config_id": self.profile_config.config_id,
                **self.profile_config.to_mapping(),
            },
            "readiness": self.readiness.to_mapping(),
            "rows": [item.to_mapping() for item in self.rows],
            "source_profile_artifact_ids": list(self.source_profile_artifact_ids),
            "source_profile_selection_ids": list(self.source_profile_selection_ids),
            "summary_blocker_counts": dict(sorted(blocker_counts.items())),
        }

    @property
    def dataset_id(self) -> str:
        return semantic_id("matchup-chronological-dataset-v1", self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {"dataset_id": self.dataset_id, **self._content_mapping()}

    def to_calibration_development_dataset(
        self,
        *,
        holdout: MatchupCalibrationHoldout,
        readiness_policy: MatchupCalibrationReadinessPolicy,
    ) -> MatchupCalibrationDevelopmentDataset:
        validate_chronological_matchup_dataset(self)
        if self.policy.window.purpose is not MatchupDatasetPurpose.DEVELOPMENT:
            raise MatchupTrainingError("only a development partition may be fitted")
        if any(
            receipt.status != "observed"
            for row in self.rows
            for receipt in row.feature_receipts
        ):
            raise MatchupTrainingError(
                "calibration conversion requires paired observed evidence for every feature"
            )
        return MatchupCalibrationDevelopmentDataset(
            context=self.context,
            features=self.features,
            source_profile_artifact_ids=self.source_profile_artifact_ids,
            development_window_start_utc=self.policy.window.start_utc,
            development_window_end_utc=self.policy.window.end_utc,
            holdout=holdout,
            readiness_policy=readiness_policy,
            rows=tuple(item.to_calibration_row() for item in self.rows),
        )


@dataclass(frozen=True, slots=True)
class MatchupTrainingWriteResult:
    status: MatchupTrainingWriteStatus
    path: Path
    dataset_id: str
    sha256: str
    byte_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.status, MatchupTrainingWriteStatus):
            raise MatchupTrainingError("write result status must be typed")
        if not isinstance(self.path, Path) or not self.path.is_absolute():
            raise MatchupTrainingError("write result path must be absolute")
        if self.path != self.path.resolve(strict=False):
            raise MatchupTrainingError("write result path must be canonical and direct")
        object.__setattr__(self, "dataset_id", _identifier(self.dataset_id, "dataset_id"))
        if not isinstance(self.sha256, str) or re.fullmatch(r"[0-9a-f]{64}", self.sha256) is None:
            raise MatchupTrainingError("write result sha256 is malformed")
        byte_count = _count(
            self.byte_count,
            "byte_count",
            maximum=MAX_MATCHUP_TRAINING_ARTIFACT_BYTES,
        )
        if byte_count == 0:
            raise MatchupTrainingError("write result byte_count must be positive")


def _context_id(context: MatchupCalibrationContext) -> str:
    return semantic_id("matchup-calibration-context-v1", context.to_mapping())


def _validate_policy_bindings(
    policy: MatchupTrainingPolicy,
    profile_config: PlayerProfileConfig,
    context: MatchupCalibrationContext,
) -> None:
    scope = policy.rating_scope
    if (
        profile_config.config_id != context.profile_config_id
        or profile_config.metric_vocabulary_id != context.metric_vocabulary_id
        or profile_config.source_authority_id != context.source_authority_id
        or profile_config.environment is not context.environment
        or profile_config.competition_context_id != context.competition_context_id
        or profile_config.rated is not context.rated
        or profile_config.normalized_control_policy_id
        != context.normalized_control_policy_id
        or profile_config.rating_authority_id != context.rating_authority_id
        or profile_config.rating_pool_id != context.rating_pool_id
        or profile_config.rating_context_id != context.rating_context_id
        or profile_config.opening_vocabulary_id != context.opening_vocabulary_id
        or profile_config.opening_corpus_id != context.opening_corpus_id
        or profile_config.opening_classifier_id != context.opening_classifier_id
    ):
        raise MatchupTrainingError("training context differs from exact profile config")
    if (
        profile_config.rating_authority_id != scope.source_authority_id
        or profile_config.rating_pool_id != scope.rating_pool_id
        or profile_config.rating_context_id != policy.rating_context_id
        or profile_config.environment is not scope.environment
        or profile_config.normalized_control_policy_id
        != scope.normalized_control_policy_id
        or scope.normalized_control_policy_id != NORMALIZED_CONTROL_POLICY
    ):
        raise MatchupTrainingError("training policy rating scope differs from profile config")
    if getattr(context, "normalized_control_id", None) != policy.normalized_control_id:
        raise MatchupTrainingError(
            "training context and policy must bind one exact normalized control"
        )


def _validate_features(
    features: tuple[MatchupCalibrationFeatureDefinition, ...],
    profile_config: PlayerProfileConfig,
) -> tuple[MatchupCalibrationFeatureDefinition, ...]:
    values = _typed_tuple(
        features,
        "features",
        MatchupCalibrationFeatureDefinition,
        maximum=MAX_CALIBRATION_FEATURES,
    )
    if (
        not values
        or values != tuple(sorted(values, key=lambda item: item.metric_name))
        or len({item.metric_name for item in values}) != len(values)
    ):
        raise MatchupTrainingError("features must be nonempty and canonical")
    for item in values:
        spec = profile_config.metric_spec(item.metric_name)
        if (
            item.metric_name == "score"
            or spec is None
            or spec.definition_id != item.metric_definition_id
            or item.feature_formula_id != MATCHUP_CALIBRATION_FEATURE_FORMULA_ID
        ):
            raise MatchupTrainingError(
                "feature definitions differ from exact non-score profile metrics"
            )
    return values


def _reciprocal_outcome(first: ProfileOutcome, second: ProfileOutcome) -> bool:
    return (
        (first is ProfileOutcome.WIN and second is ProfileOutcome.LOSS)
        or (first is ProfileOutcome.LOSS and second is ProfileOutcome.WIN)
        or (first is ProfileOutcome.DRAW and second is ProfileOutcome.DRAW)
    )


def _rating_fact_rows(
    artifact: PlayerProfileEvidenceArtifact,
    source_game_id: str,
) -> tuple[tuple[object, ...], ...]:
    rows = []
    for item in artifact.rating_observations.observations:
        if item.source_game_id != source_game_id:
            continue
        rows.append(
            (
                item.subject_player_id,
                item.opponent_player_id,
                item.subject_color,
                item.value,
                item.game_start_utc,
                item.game_end_utc,
                item.time_class,
                item.time_control,
                item.rules,
                item.rated,
                canonical_json(item.scope.to_mapping()),
            )
        )
    return tuple(sorted(rows))


@dataclass(frozen=True, slots=True)
class _Candidate:
    source_game_id: str
    event_id: str
    white_artifact: PlayerProfileEvidenceArtifact
    black_artifact: PlayerProfileEvidenceArtifact
    white_replay: ProfilePerformanceReplayEntry
    black_replay: ProfilePerformanceReplayEntry
    white_observation: PlayerProfileObservation
    black_observation: PlayerProfileObservation
    label_available_at_utc: datetime


@dataclass(frozen=True, slots=True)
class _ArtifactViews:
    artifact: PlayerProfileEvidenceArtifact
    observations: tuple[PlayerProfileObservation, ...]
    receipts_by_observation_id: Mapping[str, MatchupObservationViewReceipt]
    resolution_by_key: Mapping[tuple[str, str], CompactPregameRatingResolution]


def _profile_observation_by_game(
    artifact: PlayerProfileEvidenceArtifact,
) -> dict[str, PlayerProfileObservation]:
    event_to_game = {
        semantic_id("chess-game-event-v1", {"source_game_id": item.source_game_id}):
        item.source_game_id
        for item in artifact.performance_replay
    }
    result: dict[str, PlayerProfileObservation] = {}
    for observation in artifact.profile_batch.observations:
        try:
            game_id = event_to_game[observation.event_id]
        except KeyError as exc:
            raise MatchupTrainingError(
                "profile observation is absent from performance replay"
            ) from exc
        if game_id in result:
            raise MatchupTrainingError("profile artifact repeats a source game observation")
        result[game_id] = observation
    return result


def _reconcile_candidates(
    artifacts: tuple[PlayerProfileEvidenceArtifact, ...],
    mode: MatchupChronologyMode,
    bounds: MatchupTrainingBounds,
) -> tuple[_Candidate, ...]:
    replay_by_artifact = {
        item.artifact_id: {entry.source_game_id: entry for entry in item.performance_replay}
        for item in artifacts
    }
    observations_by_artifact = {
        item.artifact_id: _profile_observation_by_game(item) for item in artifacts
    }
    appearances: dict[str, list[PlayerProfileEvidenceArtifact]] = {}
    for artifact in artifacts:
        for game_id in replay_by_artifact[artifact.artifact_id]:
            appearances.setdefault(game_id, []).append(artifact)
    if len(appearances) > bounds.max_candidate_events * max(2, len(artifacts)):
        raise MatchupTrainingError("source-game inventory exceeds its explicit bound")
    candidates: list[_Candidate] = []
    for game_id in sorted(appearances):
        owners = appearances[game_id]
        if len(owners) == 1:
            continue
        if len(owners) != 2:
            raise MatchupTrainingError("one source game appears in more than two player corpora")
        first, second = owners
        first_replay = replay_by_artifact[first.artifact_id][game_id]
        second_replay = replay_by_artifact[second.artifact_id][game_id]
        replay_fields = (
            "source_game_id", "engine_config_id", "event_start_utc", "game_end_utc",
            "white_player_id", "black_player_id", "rated",
        )
        if any(
            getattr(first_replay, name) != getattr(second_replay, name)
            for name in replay_fields
        ):
            raise MatchupTrainingError(
                "shared source game replay facts disagree across profile artifacts"
            )
        first_observation = observations_by_artifact[first.artifact_id].get(game_id)
        second_observation = observations_by_artifact[second.artifact_id].get(game_id)
        if (first_observation is None) != (second_observation is None):
            raise MatchupTrainingError("shared source game has inconsistent profile admission")
        if first_observation is None or second_observation is None:
            continue
        if (
            first_observation.event_id != second_observation.event_id
            or first_observation.event_start_utc != second_observation.event_start_utc
            or first_observation.player_id != second_observation.opponent_id
            or first_observation.opponent_id != second_observation.player_id
            or first_observation.color is not second_observation.color.opposite
            or not _reciprocal_outcome(first_observation.outcome, second_observation.outcome)
            or first_observation.environment is not second_observation.environment
            or first_observation.competition_context_id
            != second_observation.competition_context_id
            or first_observation.rated is not second_observation.rated
            or first_observation.normalized_control_policy_id
            != second_observation.normalized_control_policy_id
            or first_observation.normalized_control_id
            != second_observation.normalized_control_id
            or first_observation.opening != second_observation.opening
        ):
            raise MatchupTrainingError(
                "shared source game profile facts are not reciprocal"
            )
        if _rating_fact_rows(first, game_id) != _rating_fact_rows(second, game_id):
            raise MatchupTrainingError(
                "shared source game rating facts disagree across profile artifacts"
            )
        subject_first = first.profile_batch.selection.tracked_username
        subject_second = second.profile_batch.selection.tracked_username
        subjects = {subject_first: first, subject_second: second}
        try:
            white_artifact = subjects[first_replay.white_player_id]
            black_artifact = subjects[first_replay.black_player_id]
        except KeyError as exc:
            raise MatchupTrainingError(
                "shared game artifacts do not match its exact participants"
            ) from exc
        white_replay = replay_by_artifact[white_artifact.artifact_id][game_id]
        black_replay = replay_by_artifact[black_artifact.artifact_id][game_id]
        white_observation = observations_by_artifact[white_artifact.artifact_id][game_id]
        black_observation = observations_by_artifact[black_artifact.artifact_id][game_id]
        if (
            white_observation.color is not ProfileColor.WHITE
            or black_observation.color is not ProfileColor.BLACK
        ):
            raise MatchupTrainingError("reconciled candidate colors disagree with replay")
        label_available = (
            white_replay.game_end_utc
            if mode is MatchupChronologyMode.RETROSPECTIVE_RESEARCH
            else max(
                white_observation.observed_at_utc,
                black_observation.observed_at_utc,
            )
        )
        candidates.append(
            _Candidate(
                source_game_id=game_id,
                event_id=white_observation.event_id,
                white_artifact=white_artifact,
                black_artifact=black_artifact,
                white_replay=white_replay,
                black_replay=black_replay,
                white_observation=white_observation,
                black_observation=black_observation,
                label_available_at_utc=label_available,
            )
        )
        if len(candidates) > bounds.max_candidate_events:
            raise MatchupTrainingError("reciprocal candidates exceed their bound")
    return tuple(
        sorted(candidates, key=lambda item: (item.white_replay.event_start_utc, item.event_id))
    )


def _selected_walk_forward(
    artifact: PlayerProfileEvidenceArtifact,
    mode: MatchupChronologyMode,
):
    return (
        artifact.retrospective_ratings
        if mode is MatchupChronologyMode.RETROSPECTIVE_RESEARCH
        else artifact.operational_ratings
    )


def _compatible_profile_rating(
    evidence: RatingEvidence | None,
    observation: PlayerProfileObservation,
    config: PlayerProfileConfig,
) -> RatingEvidence | None:
    if evidence is None:
        return None
    if (
        evidence.source_authority_id != config.rating_authority_id
        or evidence.rating_pool_id != config.rating_pool_id
        or evidence.competition_context_id != config.rating_context_id
        or evidence.normalized_control_policy_id
        != config.normalized_control_policy_id
        or evidence.normalized_control_id != observation.normalized_control_id
    ):
        return None
    return evidence


def _build_artifact_views(
    artifact: PlayerProfileEvidenceArtifact,
    *,
    mode: MatchupChronologyMode,
    profile_config: PlayerProfileConfig,
) -> _ArtifactViews:
    batch = _selected_walk_forward(artifact, mode)
    resolutions = {
        (item.target.source_game_id, item.target.subject_player_id): item
        for item in batch.resolutions
    }
    replay_by_event = {
        semantic_id("chess-game-event-v1", {"source_game_id": item.source_game_id}): item
        for item in artifact.performance_replay
    }
    lineage_by_game = {
        item.source_game_id: item for item in artifact.profile_batch.lineage
    }
    viewed: list[PlayerProfileObservation] = []
    receipts: dict[str, MatchupObservationViewReceipt] = {}
    for observation in artifact.profile_batch.observations:
        try:
            replay = replay_by_event[observation.event_id]
            player_resolution = resolutions[(replay.source_game_id, observation.player_id)]
            opponent_resolution = resolutions[(replay.source_game_id, observation.opponent_id)]
            lineage = lineage_by_game[replay.source_game_id]
        except KeyError as exc:
            raise MatchupTrainingError(
                "profile observation lacks replay, rating, or lineage coverage"
            ) from exc
        admitted = (
            replay.game_end_utc
            if mode is MatchupChronologyMode.RETROSPECTIVE_RESEARCH
            else observation.observed_at_utc
        )
        item = replace(
            observation,
            observed_at_utc=admitted,
            player_rating_evidence=_compatible_profile_rating(
                player_resolution.evidence,
                observation,
                profile_config,
            ),
            opponent_rating_evidence=_compatible_profile_rating(
                opponent_resolution.evidence,
                observation,
                profile_config,
            ),
        )
        receipt = MatchupObservationViewReceipt(
            chronology_mode=mode,
            source_profile_artifact_id=artifact.artifact_id,
            source_observation_id=observation.observation_id,
            source_profile_lineage_id=lineage.lineage_id,
            viewed_observation_id=item.observation_id,
            actual_observed_at_utc=observation.observed_at_utc,
            admitted_observed_at_utc=admitted,
            rating_resolution_ids=tuple(
                sorted(
                    (player_resolution.resolution_id, opponent_resolution.resolution_id)
                )
            ),
        )
        viewed.append(item)
        receipts[item.observation_id] = receipt
    return _ArtifactViews(
        artifact=artifact,
        observations=tuple(
            sorted(
                viewed,
                key=lambda item: (
                    item.event_start_utc,
                    item.observed_at_utc,
                    item.event_id,
                    item.observation_id,
                ),
            )
        ),
        receipts_by_observation_id=MappingProxyType(receipts),
        resolution_by_key=MappingProxyType(resolutions),
    )


def _target_rating_is_exact(
    resolution: CompactPregameRatingResolution,
    *,
    player_id: str,
    candidate: _Candidate,
    policy: MatchupTrainingPolicy,
    config: PlayerProfileConfig,
) -> bool:
    evidence = resolution.evidence
    return bool(
        resolution.target.source_game_id == candidate.source_game_id
        and resolution.target.subject_player_id == player_id
        and resolution.target.event_start_utc == candidate.white_replay.event_start_utc
        and resolution.target.scope == policy.rating_scope
        and resolution.availability_policy is policy.chronology_mode.rating_policy
        and evidence is not None
        and evidence.subject_player_id == player_id
        and evidence.source_authority_id == config.rating_authority_id
        and evidence.rating_pool_id == config.rating_pool_id
        and evidence.competition_context_id == config.rating_context_id
        and evidence.normalized_control_policy_id
        == config.normalized_control_policy_id
        and evidence.normalized_control_id == policy.normalized_control_id
        and evidence.as_of_utc < candidate.white_replay.event_start_utc
    )


def _target(
    candidate: _Candidate,
    *,
    color: ProfileColor,
    policy: MatchupTrainingPolicy,
    profile_config: PlayerProfileConfig,
    white_rating: RatingEvidence,
    black_rating: RatingEvidence,
) -> PlayerProfileTarget:
    is_white = color is ProfileColor.WHITE
    player_id = (
        candidate.white_replay.white_player_id
        if is_white
        else candidate.white_replay.black_player_id
    )
    opponent_id = (
        candidate.white_replay.black_player_id
        if is_white
        else candidate.white_replay.white_player_id
    )
    vocabulary = candidate.white_artifact.profile_batch.vocabulary
    return PlayerProfileTarget(
        target_id=semantic_id(
            "matchup-training-profile-target-v1",
            {
                "color": color.value,
                "event_id": candidate.event_id,
                "player_id": player_id,
                "policy_id": policy.policy_id,
            },
        ),
        event_id=candidate.event_id,
        source_authority_id=profile_config.source_authority_id,
        player_id=player_id,
        opponent_id=opponent_id,
        event_start_utc=candidate.white_replay.event_start_utc,
        environment=profile_config.environment,
        competition_context_id=profile_config.competition_context_id,
        rated=profile_config.rated,
        normalized_control_policy_id=profile_config.normalized_control_policy_id,
        normalized_control_id=policy.normalized_control_id,
        color=color,
        opening=OpeningEvidence(
            status=OpeningStatus.MISSING,
            opening_vocabulary_id=vocabulary.opening_vocabulary_id,
            opening_corpus_id=vocabulary.opening_corpus_id,
            opening_classifier_id=vocabulary.opening_classifier_id,
            reason=MATCHUP_TRAINING_TARGET_OPENING_REASON,
        ),
        player_rating_evidence=white_rating if is_white else black_rating,
        opponent_rating_evidence=black_rating if is_white else white_rating,
    )


def _outcome_from_white(value: ProfileOutcome) -> Outcome:
    return {
        ProfileOutcome.WIN: Outcome.SIDE_A_WIN,
        ProfileOutcome.DRAW: Outcome.DRAW,
        ProfileOutcome.LOSS: Outcome.SIDE_B_WIN,
    }[value]


def _row_side_receipt(
    *,
    color: ProfileColor,
    artifact: PlayerProfileEvidenceArtifact,
    replay: ProfilePerformanceReplayEntry,
    target_observation: PlayerProfileObservation,
    rating_resolution: CompactPregameRatingResolution,
    snapshot: PlayerProfileSnapshot,
    views: _ArtifactViews,
) -> MatchupRowSideReceipt:
    evidence = rating_resolution.evidence
    if evidence is None:
        raise MatchupTrainingError("admitted row lost target rating evidence")
    view_ids = tuple(
        sorted(
            views.receipts_by_observation_id[item].view_id
            for item in snapshot.eligible_observation_ids
        )
    )
    return MatchupRowSideReceipt(
        player_id=snapshot.player_id,
        color=color,
        source_profile_artifact_id=artifact.artifact_id,
        source_profile_batch_id=artifact.profile_batch.batch_id,
        source_profile_selection_id=artifact.profile_batch.selection.selection_id,
        source_rated_partition_id=artifact.profile_batch.rated_partition.partition_id,
        target_replay_entry_id=replay.replay_entry_id,
        target_observation_id=target_observation.observation_id,
        target_rating_resolution_id=rating_resolution.resolution_id,
        target_rating_evidence_id=evidence.evidence_id,
        target_rating_value=evidence.value,
        profile_snapshot_id=snapshot.snapshot_id,
        eligible_observation_ids=snapshot.eligible_observation_ids,
        eligible_observation_view_ids=view_ids,
    )


def _bounded_artifacts(
    values: Iterable[PlayerProfileEvidenceArtifact],
    bounds: MatchupTrainingBounds,
) -> tuple[PlayerProfileEvidenceArtifact, ...]:
    if isinstance(values, (str, bytes, bytearray)):
        raise MatchupTrainingError("source artifacts must be an iterable of typed artifacts")
    try:
        iterator = iter(values)
    except TypeError as exc:
        raise MatchupTrainingError("source artifacts must be iterable") from exc
    items: list[PlayerProfileEvidenceArtifact] = []
    for item in iterator:
        if len(items) >= bounds.max_source_artifacts:
            raise MatchupTrainingError("source artifacts exceed their selected bound")
        if not isinstance(item, PlayerProfileEvidenceArtifact):
            raise MatchupTrainingError("source artifacts must be profile evidence artifacts")
        items.append(item)
    ordered = tuple(sorted(items, key=lambda item: item.artifact_id))
    if len(ordered) < 2:
        raise MatchupTrainingError("at least two source profile artifacts are required")
    if len({item.artifact_id for item in ordered}) != len(ordered):
        raise MatchupTrainingError("source artifacts repeat an artifact identity")
    subjects = tuple(item.profile_batch.selection.tracked_username for item in ordered)
    if len(set(subjects)) != len(subjects):
        raise MatchupTrainingError("v1 requires exactly one artifact per tracked subject")
    return ordered


def _validate_source_family(
    artifacts: tuple[PlayerProfileEvidenceArtifact, ...],
    profile_config: PlayerProfileConfig,
) -> None:
    vocabulary = artifacts[0].profile_batch.vocabulary
    for artifact in artifacts:
        batch = artifact.profile_batch
        if (
            batch.vocabulary != vocabulary
            or batch.vocabulary.metric_vocabulary_id
            != profile_config.metric_vocabulary_id
            or batch.vocabulary.opening_vocabulary_id
            != profile_config.opening_vocabulary_id
            or batch.vocabulary.opening_corpus_id != profile_config.opening_corpus_id
            or batch.vocabulary.opening_classifier_id
            != profile_config.opening_classifier_id
            or batch.selection.expected_rated is not profile_config.rated
        ):
            raise MatchupTrainingError(
                "source artifacts do not share the exact profile family"
            )
        if any(
            observation.source_authority_id != profile_config.source_authority_id
            or observation.environment is not profile_config.environment
            or observation.competition_context_id
            != profile_config.competition_context_id
            or observation.rated is not profile_config.rated
            or observation.normalized_control_policy_id
            != profile_config.normalized_control_policy_id
            for observation in batch.observations
        ):
            raise MatchupTrainingError("source profile observations differ from config")


def _profile_compile_work(
    candidates: tuple[_Candidate, ...],
    views: Mapping[str, _ArtifactViews],
    profile_config: PlayerProfileConfig,
    policy: MatchupTrainingPolicy,
) -> int:
    measurement_cells = sum(
        max(1, len(item.phases)) for item in profile_config.metric_specs
    )
    factor = max(
        1,
        3 * len(profile_config.all_metric_specs) + 3 * measurement_cells,
    )
    return sum(
        (
            len(views[item.white_artifact.artifact_id].observations)
            + len(views[item.black_artifact.artifact_id].observations)
        )
        * factor
        for item in candidates
        if not _candidate_static_blockers(item, policy, profile_config)
    )


def _candidate_static_blockers(
    candidate: _Candidate,
    policy: MatchupTrainingPolicy,
    profile_config: PlayerProfileConfig,
) -> set[str]:
    blockers: set[str] = set()
    start = candidate.white_replay.event_start_utc
    if not policy.window.contains_start(start):
        blockers.add("outside-frozen-window")
    if not policy.window.admits_label(candidate.label_available_at_utc):
        blockers.add("label-not-available-before-window-end")
    observation = candidate.white_observation
    if (
        observation.normalized_control_id != policy.normalized_control_id
        or observation.normalized_control_policy_id
        != policy.rating_scope.normalized_control_policy_id
        or observation.environment is not policy.rating_scope.environment
        or observation.environment is not profile_config.environment
        or observation.rated is not profile_config.rated
    ):
        blockers.add("exact-target-context-mismatch")
    return blockers


def build_chronological_matchup_dataset(
    source_profile_artifacts: Iterable[PlayerProfileEvidenceArtifact],
    *,
    profile_config: PlayerProfileConfig,
    features: tuple[MatchupCalibrationFeatureDefinition, ...],
    context: MatchupCalibrationContext,
    policy: MatchupTrainingPolicy,
    bounds: MatchupTrainingBounds = MatchupTrainingBounds(),
) -> ChronologicalMatchupDataset:
    """Build exact chronological rows from reciprocal frozen profile corpora."""

    if not isinstance(bounds, MatchupTrainingBounds):
        raise MatchupTrainingError("bounds must be MatchupTrainingBounds")
    if not isinstance(profile_config, PlayerProfileConfig):
        raise MatchupTrainingError("profile_config must be PlayerProfileConfig")
    if not isinstance(context, MatchupCalibrationContext):
        raise MatchupTrainingError("context must be MatchupCalibrationContext")
    if not isinstance(policy, MatchupTrainingPolicy):
        raise MatchupTrainingError("policy must be MatchupTrainingPolicy")
    _validate_policy_bindings(policy, profile_config, context)
    declared_features = _validate_features(features, profile_config)
    artifacts = _bounded_artifacts(source_profile_artifacts, bounds)
    _validate_source_family(artifacts, profile_config)
    candidates = _reconcile_candidates(artifacts, policy.chronology_mode, bounds)
    if len(candidates) * len(declared_features) > bounds.max_feature_cells:
        raise MatchupTrainingError("projected feature cells exceed their bound")
    artifact_views = {
        artifact.artifact_id: _build_artifact_views(
            artifact,
            mode=policy.chronology_mode,
            profile_config=profile_config,
        )
        for artifact in artifacts
    }
    observation_views = tuple(
        sorted(
            (
                receipt
                for item in artifact_views.values()
                for receipt in item.receipts_by_observation_id.values()
            ),
            key=lambda item: item.view_id,
        )
    )
    if len(observation_views) > bounds.max_total_work:
        raise MatchupTrainingError("observation availability views exceed work bound")
    compile_work = _profile_compile_work(
        candidates,
        artifact_views,
        profile_config,
        policy,
    )
    construction_work = len(observation_views) + compile_work
    if construction_work > bounds.max_total_work:
        raise MatchupTrainingError("profile compilation exceeds training work bound")

    # Imported here so the source contract can be imported independently while
    # the shared scorer/kernel module is upgraded atomically.
    try:
        from probability_lab.matchup_calibration import (
            rating_only_probabilities_for_context,
        )
        from probability_lab.matchup_features import build_matchup_feature_kernel
    except ImportError as exc:  # pragma: no cover - integration guard
        raise MatchupTrainingError("shared matchup feature kernel is unavailable") from exc

    rows: list[ChronologicalMatchupRow] = []
    audits: list[MatchupCandidateAudit] = []
    for candidate in candidates:
        white_views = artifact_views[candidate.white_artifact.artifact_id]
        black_views = artifact_views[candidate.black_artifact.artifact_id]
        white_player = candidate.white_replay.white_player_id
        black_player = candidate.white_replay.black_player_id
        try:
            white_resolution = white_views.resolution_by_key[
                (candidate.source_game_id, white_player)
            ]
            black_resolution = black_views.resolution_by_key[
                (candidate.source_game_id, black_player)
            ]
        except KeyError as exc:
            raise MatchupTrainingError(
                "candidate is absent from policy-specific rating walk-forward"
            ) from exc
        blockers = _candidate_static_blockers(candidate, policy, profile_config)
        if not _target_rating_is_exact(
            white_resolution,
            player_id=white_player,
            candidate=candidate,
            policy=policy,
            config=profile_config,
        ):
            reason = (
                "unknown"
                if white_resolution.missing_reason is None
                else white_resolution.missing_reason.value
            )
            blockers.add(f"white-pregame-rating-{reason}")
        if not _target_rating_is_exact(
            black_resolution,
            player_id=black_player,
            candidate=candidate,
            policy=policy,
            config=profile_config,
        ):
            reason = (
                "unknown"
                if black_resolution.missing_reason is None
                else black_resolution.missing_reason.value
            )
            blockers.add(f"black-pregame-rating-{reason}")

        row: ChronologicalMatchupRow | None = None
        if not blockers:
            white_rating = white_resolution.evidence
            black_rating = black_resolution.evidence
            if white_rating is None or black_rating is None:
                raise MatchupTrainingError("complete rating gate lost typed evidence")
            white_target = _target(
                candidate,
                color=ProfileColor.WHITE,
                policy=policy,
                profile_config=profile_config,
                white_rating=white_rating,
                black_rating=black_rating,
            )
            black_target = _target(
                candidate,
                color=ProfileColor.BLACK,
                policy=policy,
                profile_config=profile_config,
                white_rating=white_rating,
                black_rating=black_rating,
            )
            white_snapshot = compile_player_profile(
                white_views.observations,
                white_target,
                profile_config,
            )
            black_snapshot = compile_player_profile(
                black_views.observations,
                black_target,
                profile_config,
            )
            if not white_snapshot.eligible_observation_ids:
                blockers.add("white-no-strictly-prior-profile-history")
            if not black_snapshot.eligible_observation_ids:
                blockers.add("black-no-strictly-prior-profile-history")
            if not blockers:
                kernel = build_matchup_feature_kernel(
                    white_snapshot,
                    black_snapshot,
                    declared_features,
                    opening_prior_strength=context.opening_prior_strength,
                    max_work=context.max_scoring_work,
                )
                if (
                    kernel.feature_formula_id
                    != MATCHUP_CALIBRATION_FEATURE_FORMULA_ID
                    or kernel.normalized_control_id != policy.normalized_control_id
                    or kernel.side_a_profile_snapshot_id != white_snapshot.snapshot_id
                    or kernel.side_b_profile_snapshot_id != black_snapshot.snapshot_id
                    or kernel.profile_config_id != profile_config.config_id
                ):
                    raise MatchupTrainingError("shared feature kernel lost exact bindings")
                feature_receipts: list[MatchupRowFeatureReceipt] = []
                definitions = {item.metric_name: item for item in declared_features}
                for item in kernel.features:
                    definition = definitions.get(item.metric_name)
                    status = (
                        item.status.value
                        if isinstance(item.status, Enum)
                        else str(item.status)
                    )
                    if (
                        definition is None
                        or item.metric_definition_id != definition.metric_definition_id
                        or item.component_count != len(item.component_ids)
                    ):
                        raise MatchupTrainingError(
                            "shared feature receipt differs from declared feature"
                        )
                    feature_receipts.append(
                        MatchupRowFeatureReceipt(
                            metric_name=item.metric_name,
                            metric_definition_id=item.metric_definition_id,
                            value=item.value,
                            status=status,
                            kernel_feature_receipt_id=item.receipt_id,
                            component_ids=item.component_ids,
                        )
                    )
                feature_receipts_tuple = tuple(
                    sorted(feature_receipts, key=lambda item: item.metric_name)
                )
                expected_values = _freeze_feature_values(
                    kernel.feature_values,
                    expected_names=tuple(
                        item.metric_name for item in declared_features
                    ),
                )
                if dict(expected_values) != {
                    item.metric_name: item.value for item in feature_receipts_tuple
                }:
                    raise MatchupTrainingError(
                        "shared feature values disagree with exact receipts"
                    )
                construction_work += kernel.work + kernel.lineage_work
                if construction_work > bounds.max_total_work:
                    raise MatchupTrainingError("feature kernels exceed training work bound")
                baseline = rating_only_probabilities_for_context(
                    white_rating.value,
                    black_rating.value,
                    context,
                )
                row = ChronologicalMatchupRow(
                    contract_version=MATCHUP_TRAINING_ROW_CONTRACT_VERSION,
                    chronology_mode=policy.chronology_mode,
                    policy_id=policy.policy_id,
                    context_id=_context_id(context),
                    profile_config_id=profile_config.config_id,
                    source_game_id=candidate.source_game_id,
                    event_id=candidate.event_id,
                    event_start_utc=candidate.white_replay.event_start_utc,
                    outcome_observed_at_utc=candidate.label_available_at_utc,
                    feature_freeze_at_utc=candidate.white_replay.event_start_utc,
                    outcome=_outcome_from_white(candidate.white_observation.outcome),
                    baseline_probabilities=baseline,
                    side_a=_row_side_receipt(
                        color=ProfileColor.WHITE,
                        artifact=candidate.white_artifact,
                        replay=candidate.white_replay,
                        target_observation=candidate.white_observation,
                        rating_resolution=white_resolution,
                        snapshot=white_snapshot,
                        views=white_views,
                    ),
                    side_b=_row_side_receipt(
                        color=ProfileColor.BLACK,
                        artifact=candidate.black_artifact,
                        replay=candidate.black_replay,
                        target_observation=candidate.black_observation,
                        rating_resolution=black_resolution,
                        snapshot=black_snapshot,
                        views=black_views,
                    ),
                    feature_formula_id=MATCHUP_CALIBRATION_FEATURE_FORMULA_ID,
                    feature_kernel_id=kernel.kernel_id,
                    feature_receipts=feature_receipts_tuple,
                    opening_path_audit_ids=tuple(
                        sorted(set(kernel.opening_path_audit_ids))
                    ),
                    feature_kernel_work=kernel.work,
                )
                rows.append(row)
                if len(rows) > bounds.max_rows:
                    raise MatchupTrainingError("admitted rows exceed their bound")

        audits.append(
            MatchupCandidateAudit(
                source_game_id=candidate.source_game_id,
                event_id=candidate.event_id,
                event_start_utc=candidate.white_replay.event_start_utc,
                game_end_utc=candidate.white_replay.game_end_utc,
                label_available_at_utc=candidate.label_available_at_utc,
                white_player_id=white_player,
                black_player_id=black_player,
                source_profile_artifact_ids=tuple(
                    sorted(
                        (
                            candidate.white_artifact.artifact_id,
                            candidate.black_artifact.artifact_id,
                        )
                    )
                ),
                replay_entry_ids=tuple(
                    sorted(
                        (
                            candidate.white_replay.replay_entry_id,
                            candidate.black_replay.replay_entry_id,
                        )
                    )
                ),
                target_observation_ids=tuple(
                    sorted(
                        (
                            candidate.white_observation.observation_id,
                            candidate.black_observation.observation_id,
                        )
                    )
                ),
                blockers=tuple(sorted(blockers)),
                row_id=None if row is None else row.row_id,
            )
        )

    dataset = ChronologicalMatchupDataset(
        contract_version=MATCHUP_TRAINING_CONTRACT_VERSION,
        construction_code_version=MATCHUP_TRAINING_CODE_VERSION,
        policy=policy,
        bounds=bounds,
        context=context,
        profile_config=profile_config,
        features=declared_features,
        source_profile_artifacts=artifacts,
        observation_views=observation_views,
        candidate_audits=tuple(audits),
        rows=tuple(rows),
        construction_work=construction_work,
    )
    # Enforce the selected compact publication bound before accepting the graph.
    raw = canonical_json(dataset.to_mapping()).encode("utf-8") + b"\n"
    if len(raw) > bounds.max_artifact_bytes:
        raise MatchupTrainingError("chronological dataset exceeds selected byte bound")
    return dataset


def validate_chronological_matchup_dataset(
    dataset: ChronologicalMatchupDataset,
) -> None:
    """Rebuild every row and receipt from the retained exact source artifacts."""

    if not isinstance(dataset, ChronologicalMatchupDataset):
        raise MatchupTrainingError("dataset must be ChronologicalMatchupDataset")
    rebuilt = build_chronological_matchup_dataset(
        dataset.source_profile_artifacts,
        profile_config=dataset.profile_config,
        features=dataset.features,
        context=dataset.context,
        policy=dataset.policy,
        bounds=dataset.bounds,
    )
    if rebuilt != dataset:
        raise MatchupTrainingError(
            "chronological dataset differs from deterministic source reconstruction"
        )


def render_chronological_matchup_dataset_bytes(
    dataset: ChronologicalMatchupDataset,
) -> bytes:
    validate_chronological_matchup_dataset(dataset)
    rendered = canonical_json(dataset.to_mapping()).encode("utf-8") + b"\n"
    if (
        len(rendered) > dataset.bounds.max_artifact_bytes
        or len(rendered) > MAX_MATCHUP_TRAINING_ARTIFACT_BYTES
    ):
        raise MatchupTrainingError("chronological dataset exceeds serialization bound")
    return rendered


def validate_chronological_matchup_dataset_bytes(
    data: bytes,
    *,
    source_profile_artifacts: Iterable[PlayerProfileEvidenceArtifact],
    profile_config: PlayerProfileConfig,
    features: tuple[MatchupCalibrationFeatureDefinition, ...],
    context: MatchupCalibrationContext,
    policy: MatchupTrainingPolicy,
    bounds: MatchupTrainingBounds = MatchupTrainingBounds(),
) -> ChronologicalMatchupDataset:
    if (
        not isinstance(data, bytes)
        or not data
        or len(data) > bounds.max_artifact_bytes
        or len(data) > MAX_MATCHUP_TRAINING_ARTIFACT_BYTES
    ):
        raise MatchupTrainingError("chronological dataset bytes exceed their bound")
    rebuilt = build_chronological_matchup_dataset(
        source_profile_artifacts,
        profile_config=profile_config,
        features=features,
        context=context,
        policy=policy,
        bounds=bounds,
    )
    expected = render_chronological_matchup_dataset_bytes(rebuilt)
    if data != expected:
        raise MatchupTrainingError(
            "chronological dataset bytes differ from exact source reconstruction"
        )
    return rebuilt


def _open_direct_parent(path: Path, *, label: str) -> int:
    if not isinstance(path, Path) or not path.is_absolute():
        raise MatchupTrainingError(f"{label} path must be absolute")
    if path != path.resolve(strict=False):
        raise MatchupTrainingError(f"{label} path must be canonical and direct")
    if not path.name:
        raise MatchupTrainingError(f"{label} path must name a file")
    try:
        expected_parent = os.lstat(path.parent)
    except OSError as exc:
        raise MatchupTrainingError(f"{label} parent is unavailable") from exc
    if stat.S_ISLNK(expected_parent.st_mode) or not stat.S_ISDIR(expected_parent.st_mode):
        raise MatchupTrainingError(f"{label} parent must be a direct directory")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        descriptor = os.open(path.anchor, flags)
        for component in path.parent.parts[1:]:
            try:
                child = os.open(component, flags, dir_fd=descriptor)
            except BaseException:
                os.close(descriptor)
                raise
            os.close(descriptor)
            descriptor = child
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISDIR(metadata.st_mode)
            or metadata.st_dev != expected_parent.st_dev
            or metadata.st_ino != expected_parent.st_ino
        ):
            os.close(descriptor)
            raise MatchupTrainingError(f"{label} parent was rebound while opening")
        return descriptor
    except MatchupTrainingError:
        raise
    except OSError as exc:
        raise MatchupTrainingError(f"{label} parent cannot be opened directly") from exc


def _binding_matches(
    path: Path,
    *,
    parent_descriptor: int,
    file_metadata: os.stat_result,
    label: str,
) -> bool:
    rebound_parent = _open_direct_parent(path, label=label)
    try:
        original_parent = os.fstat(parent_descriptor)
        current_parent = os.fstat(rebound_parent)
        if (
            current_parent.st_dev != original_parent.st_dev
            or current_parent.st_ino != original_parent.st_ino
        ):
            return False
        try:
            rebound = os.stat(
                path.name,
                dir_fd=rebound_parent,
                follow_symlinks=False,
            )
        except OSError:
            return False
        return (
            stat.S_ISREG(rebound.st_mode)
            and rebound.st_dev == file_metadata.st_dev
            and rebound.st_ino == file_metadata.st_ino
            and rebound.st_mode == file_metadata.st_mode
            and rebound.st_size == file_metadata.st_size
            and rebound.st_mtime_ns == file_metadata.st_mtime_ns
        )
    finally:
        os.close(rebound_parent)


def _read_direct_dataset_at(
    parent_descriptor: int,
    name: str,
    *,
    maximum: int,
) -> tuple[bytes, os.stat_result]:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(name, flags, dir_fd=parent_descriptor)
    except OSError as exc:
        raise MatchupTrainingError("dataset artifact cannot be opened directly") from exc
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or stat.S_IMODE(before.st_mode) != 0o600:
            raise MatchupTrainingError(
                "dataset artifact must be a direct mode-0600 regular file"
            )
        if not 1 <= before.st_size <= maximum:
            raise MatchupTrainingError("dataset artifact size is outside its bound")
        chunks: list[bytes] = []
        remaining = maximum + 1
        while remaining:
            chunk = os.read(descriptor, min(64 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
        if (
            len(raw) != before.st_size
            or after.st_dev != before.st_dev
            or after.st_ino != before.st_ino
            or after.st_mode != before.st_mode
            or after.st_size != before.st_size
            or after.st_mtime_ns != before.st_mtime_ns
        ):
            raise MatchupTrainingError("dataset artifact changed while being read")
        return raw, after
    finally:
        os.close(descriptor)


def _existing_dataset_at(
    parent_descriptor: int,
    name: str,
    *,
    maximum: int,
) -> tuple[bytes, os.stat_result] | None:
    try:
        return _read_direct_dataset_at(parent_descriptor, name, maximum=maximum)
    except MatchupTrainingError as exc:
        try:
            os.stat(name, dir_fd=parent_descriptor, follow_symlinks=False)
        except FileNotFoundError:
            return None
        except OSError:
            raise exc
        raise


def _unlink_created_file(
    parent_descriptor: int,
    name: str,
    expected: os.stat_result,
) -> None:
    try:
        current = os.stat(name, dir_fd=parent_descriptor, follow_symlinks=False)
    except FileNotFoundError:
        return
    if current.st_dev == expected.st_dev and current.st_ino == expected.st_ino:
        os.unlink(name, dir_fd=parent_descriptor)
        os.fsync(parent_descriptor)


def write_chronological_matchup_dataset(
    path: Path,
    dataset: ChronologicalMatchupDataset,
) -> MatchupTrainingWriteResult:
    """Crash-safe create or exact reuse of one private canonical dataset."""

    rendered = render_chronological_matchup_dataset_bytes(dataset)
    digest = hashlib.sha256(rendered).hexdigest()
    maximum = min(dataset.bounds.max_artifact_bytes, MAX_MATCHUP_TRAINING_ARTIFACT_BYTES)
    parent_descriptor = _open_direct_parent(path, label="training dataset output")
    temporary: str | None = None
    staging_descriptor: int | None = None
    created_metadata: os.stat_result | None = None
    status_value: MatchupTrainingWriteStatus
    try:
        existing = _existing_dataset_at(
            parent_descriptor,
            path.name,
            maximum=maximum,
        )
        if existing is not None:
            existing_raw, existing_metadata = existing
            if existing_raw != rendered:
                raise MatchupTrainingError(
                    "training dataset path already contains different bytes"
                )
            if not _binding_matches(
                path,
                parent_descriptor=parent_descriptor,
                file_metadata=existing_metadata,
                label="existing training dataset",
            ):
                raise MatchupTrainingError("existing training dataset pathname was rebound")
            return MatchupTrainingWriteResult(
                status=MatchupTrainingWriteStatus.REUSED,
                path=path,
                dataset_id=dataset.dataset_id,
                sha256=digest,
                byte_count=len(rendered),
            )

        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        for _ in range(32):
            candidate = f".{path.name}.{secrets.token_hex(16)}.tmp"
            try:
                staging_descriptor = os.open(
                    candidate,
                    flags,
                    0o600,
                    dir_fd=parent_descriptor,
                )
            except FileExistsError:
                continue
            temporary = candidate
            break
        else:
            raise MatchupTrainingError("cannot allocate a unique dataset staging file")
        try:
            view = memoryview(rendered)
            written = 0
            while written < len(view):
                count = os.write(staging_descriptor, view[written:])
                if count <= 0:
                    raise MatchupTrainingError("dataset staging write did not progress")
                written += count
            os.fsync(staging_descriptor)
            staged_metadata = os.fstat(staging_descriptor)
        except BaseException:
            os.close(staging_descriptor)
            staging_descriptor = None
            raise
        try:
            os.link(
                temporary,
                path.name,
                src_dir_fd=parent_descriptor,
                dst_dir_fd=parent_descriptor,
                follow_symlinks=False,
            )
        except FileExistsError:
            concurrent = _existing_dataset_at(
                parent_descriptor,
                path.name,
                maximum=maximum,
            )
            if concurrent is None or concurrent[0] != rendered:
                raise MatchupTrainingError("concurrent dataset publication conflicts")
            status_value = MatchupTrainingWriteStatus.REUSED
        else:
            created_metadata = os.stat(
                path.name,
                dir_fd=parent_descriptor,
                follow_symlinks=False,
            )
            current_staged = os.fstat(staging_descriptor)
            if (
                created_metadata.st_dev != staged_metadata.st_dev
                or created_metadata.st_ino != staged_metadata.st_ino
                or stat.S_IMODE(created_metadata.st_mode) != 0o600
                or created_metadata.st_size != len(rendered)
                or current_staged.st_mode != staged_metadata.st_mode
                or current_staged.st_size != staged_metadata.st_size
                or current_staged.st_mtime_ns != staged_metadata.st_mtime_ns
                or created_metadata.st_mtime_ns != staged_metadata.st_mtime_ns
            ):
                raise MatchupTrainingError("dataset publication changed its staged inode")
            status_value = MatchupTrainingWriteStatus.CREATED
        os.unlink(temporary, dir_fd=parent_descriptor)
        temporary = None
        os.fsync(parent_descriptor)
        published = _existing_dataset_at(
            parent_descriptor,
            path.name,
            maximum=maximum,
        )
        if published is None or published[0] != rendered:
            raise MatchupTrainingError("published dataset failed exact verification")
        if not _binding_matches(
            path,
            parent_descriptor=parent_descriptor,
            file_metadata=published[1],
            label="published training dataset",
        ):
            if created_metadata is not None:
                _unlink_created_file(parent_descriptor, path.name, created_metadata)
            raise MatchupTrainingError("dataset output parent or pathname was rebound")
    except BaseException:
        if created_metadata is not None:
            _unlink_created_file(parent_descriptor, path.name, created_metadata)
        raise
    finally:
        if staging_descriptor is not None:
            os.close(staging_descriptor)
        if temporary is not None:
            try:
                os.unlink(temporary, dir_fd=parent_descriptor)
            except FileNotFoundError:
                pass
        os.close(parent_descriptor)
    return MatchupTrainingWriteResult(
        status=status_value,
        path=path,
        dataset_id=dataset.dataset_id,
        sha256=digest,
        byte_count=len(rendered),
    )


__all__ = [
    "MATCHUP_TRAINING_CLAIM_BOUNDARY_VERSION",
    "MATCHUP_TRAINING_CODE_VERSION",
    "MATCHUP_TRAINING_CONTRACT_VERSION",
    "MATCHUP_TRAINING_POLICY_VERSION",
    "MATCHUP_TRAINING_ROW_CONTRACT_VERSION",
    "MATCHUP_TRAINING_SIDE_ORIENTATION",
    "MATCHUP_TRAINING_TARGET_OPENING_POLICY",
    "MATCHUP_TRAINING_TARGET_OPENING_REASON",
    "MAX_MATCHUP_TRAINING_ARTIFACT_BYTES",
    "MAX_MATCHUP_TRAINING_CANDIDATES",
    "MAX_MATCHUP_TRAINING_FEATURE_CELLS",
    "MAX_MATCHUP_TRAINING_ROWS",
    "MAX_MATCHUP_TRAINING_SOURCE_ARTIFACTS",
    "MAX_MATCHUP_TRAINING_WORK",
    "ChronologicalMatchupDataset",
    "ChronologicalMatchupRow",
    "MatchupCandidateAudit",
    "MatchupChronologyMode",
    "MatchupDatasetPurpose",
    "MatchupObservationViewReceipt",
    "MatchupRowFeatureReceipt",
    "MatchupRowSideReceipt",
    "MatchupTrainingBounds",
    "MatchupTrainingError",
    "MatchupTrainingPolicy",
    "MatchupTrainingReadiness",
    "MatchupTrainingWindow",
    "MatchupTrainingWriteResult",
    "MatchupTrainingWriteStatus",
    "build_chronological_matchup_dataset",
    "render_chronological_matchup_dataset_bytes",
    "validate_chronological_matchup_dataset",
    "validate_chronological_matchup_dataset_bytes",
    "write_chronological_matchup_dataset",
]
