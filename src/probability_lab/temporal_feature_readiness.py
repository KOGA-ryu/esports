"""Outcome-blind temporal feature-readiness audit over the canonical store.

This boundary answers a structural question only: which player-relative
decision histories are strictly prior and observable under retrospective and
operational clocks?  It does not construct feature vectors or training rows,
inspect outcomes, estimate effective sample size, fit, score, or split data.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
from pathlib import Path
import re
import sqlite3
from typing import Final

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.chronological_features import (
    FEATURE_COMPILER_VERSION,
    ROLLING_WINDOWS,
)
from probability_lab.domain import (
    DomainValidationError,
    parse_utc_text,
    require_utc,
    utc_text,
)
from probability_lab.temporal_evidence_store import (
    DEFAULT_TEMPORAL_EVIDENCE_STORE_POLICY,
    TEMPORAL_EVIDENCE_STORE_PLAN_VERSION,
    TemporalEvidenceStoreError,
    TemporalEvidenceStorePlan,
    TemporalEvidenceStorePolicy,
    _build_store_plan_and_bytes,
    render_temporal_evidence_store_bytes,
)


TEMPORAL_FEATURE_READINESS_POLICY_VERSION: Final = (
    "chess-temporal-feature-readiness-policy-v1"
)
TEMPORAL_FEATURE_READINESS_AUDIT_VERSION: Final = (
    "chess-temporal-feature-readiness-audit-v1"
)

MAX_READINESS_GAMES: Final = 4_000
MAX_READINESS_DECISIONS: Final = 100_000
MAX_READINESS_PLAYERS: Final = 8_000
MAX_READINESS_CONTROLS: Final = 128
MAX_READINESS_BYTES: Final = 16 * 1024 * 1024

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*:[0-9a-f]{64}$")


class TemporalFeatureReadinessError(DomainValidationError):
    """The temporal feature-readiness claim cannot be authenticated."""


def _integer(value: object, label: str, *, minimum: int, maximum: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not minimum <= value <= maximum
    ):
        raise TemporalFeatureReadinessError(
            f"{label} must be an integer from {minimum} to {maximum}"
        )
    return value


def _text(value: object, label: str, *, maximum: int = 1_024) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or "\x00" in value
        or len(value.encode("utf-8")) > maximum
    ):
        raise TemporalFeatureReadinessError(f"{label} must be bounded canonical text")
    return value


def _identifier(value: object, label: str, *, prefix: str | None = None) -> str:
    result = _text(value, label)
    if _ID_RE.fullmatch(result) is None or (
        prefix is not None and not result.startswith(prefix + ":")
    ):
        raise TemporalFeatureReadinessError(f"{label} is malformed")
    return result


def _ppm(numerator: int, denominator: int) -> int:
    return 0 if denominator == 0 else numerator * 1_000_000 // denominator


def _canonical_text_tuple(
    values: object,
    label: str,
    *,
    maximum: int,
) -> tuple[str, ...]:
    if type(values) is not tuple or len(values) > maximum:
        raise TemporalFeatureReadinessError(f"{label} must be a bounded tuple")
    checked = tuple(_text(item, f"{label} item") for item in values)
    if checked != tuple(sorted(set(checked))):
        raise TemporalFeatureReadinessError(f"{label} must be sorted and unique")
    return checked


@dataclass(frozen=True, slots=True)
class TemporalFeatureReadinessPolicy:
    """Exact structural history policy aligned with the v1 feature compiler."""

    source_store_policy_id: str = DEFAULT_TEMPORAL_EVIDENCE_STORE_POLICY.policy_id
    feature_compiler_version: str = FEATURE_COMPILER_VERSION
    rolling_game_windows: tuple[int, ...] = ROLLING_WINDOWS
    same_control_color_history_limit: int = 200
    same_opponent_history_limit: int = 200
    maximum_games: int = 400
    maximum_decisions: int = MAX_READINESS_DECISIONS
    maximum_players: int = 800
    maximum_controls: int = 64
    retrospective_clock_rule: str = "prior-game-end-strictly-before-target-start-v1"
    operational_clock_rule: str = (
        "prior-game-end-and-complete-lineage-availability-strictly-before-target-start-v1"
    )
    equality_rule: str = "equal-and-future-excluded-v1"
    contract_version: str = TEMPORAL_FEATURE_READINESS_POLICY_VERSION

    def __post_init__(self) -> None:
        _identifier(
            self.source_store_policy_id,
            "readiness source-store policy ID",
            prefix="chess-temporal-evidence-store-policy-v1",
        )
        if self.source_store_policy_id != DEFAULT_TEMPORAL_EVIDENCE_STORE_POLICY.policy_id:
            raise TemporalFeatureReadinessError(
                "readiness source-store policy is unsupported"
            )
        if self.feature_compiler_version != FEATURE_COMPILER_VERSION:
            raise TemporalFeatureReadinessError(
                "readiness feature compiler version is unsupported"
            )
        if self.rolling_game_windows != ROLLING_WINDOWS:
            raise TemporalFeatureReadinessError(
                "readiness rolling windows must be exactly (10, 50, 200)"
            )
        for name, maximum in (
            ("same_control_color_history_limit", MAX_READINESS_GAMES),
            ("same_opponent_history_limit", MAX_READINESS_GAMES),
            ("maximum_games", MAX_READINESS_GAMES),
            ("maximum_decisions", MAX_READINESS_DECISIONS),
            ("maximum_players", MAX_READINESS_PLAYERS),
            ("maximum_controls", MAX_READINESS_CONTROLS),
        ):
            _integer(getattr(self, name), name, minimum=1, maximum=maximum)
        fixed = {
            "retrospective_clock_rule": (
                "prior-game-end-strictly-before-target-start-v1"
            ),
            "operational_clock_rule": (
                "prior-game-end-and-complete-lineage-availability-strictly-before-target-start-v1"
            ),
            "equality_rule": "equal-and-future-excluded-v1",
        }
        for name, expected in fixed.items():
            if getattr(self, name) != expected:
                raise TemporalFeatureReadinessError(f"{name} is unsupported")
        if self.contract_version != TEMPORAL_FEATURE_READINESS_POLICY_VERSION:
            raise TemporalFeatureReadinessError("readiness policy is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "contract_version": self.contract_version,
            "equality_rule": self.equality_rule,
            "feature_compiler_version": self.feature_compiler_version,
            "maximum_controls": self.maximum_controls,
            "maximum_decisions": self.maximum_decisions,
            "maximum_games": self.maximum_games,
            "maximum_players": self.maximum_players,
            "operational_clock_rule": self.operational_clock_rule,
            "retrospective_clock_rule": self.retrospective_clock_rule,
            "rolling_game_windows": list(self.rolling_game_windows),
            "same_control_color_history_limit": (
                self.same_control_color_history_limit
            ),
            "same_opponent_history_limit": self.same_opponent_history_limit,
            "source_store_policy_id": self.source_store_policy_id,
        }

    def _validated_content_mapping(self) -> dict[str, object]:
        try:
            self.__post_init__()
            return self._content_mapping()
        except TemporalFeatureReadinessError:
            raise
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise TemporalFeatureReadinessError(
                "readiness policy object is structurally invalid"
            ) from exc

    @property
    def policy_id(self) -> str:
        return semantic_id(
            TEMPORAL_FEATURE_READINESS_POLICY_VERSION,
            self._validated_content_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        content = self._validated_content_mapping()
        return {
            "policy_id": semantic_id(
                TEMPORAL_FEATURE_READINESS_POLICY_VERSION,
                content,
            ),
            **content,
        }


DEFAULT_TEMPORAL_FEATURE_READINESS_POLICY = TemporalFeatureReadinessPolicy()


@dataclass(frozen=True, slots=True)
class _Count:
    key: str
    count: int

    def __post_init__(self) -> None:
        _text(self.key, "readiness count key")
        _integer(self.count, "readiness count", minimum=0, maximum=MAX_READINESS_DECISIONS)

    def _mapping(self) -> dict[str, object]:
        self.__post_init__()
        return {"count": self.count, "key": self.key}


def _validate_counts(
    values: object,
    label: str,
    *,
    maximum: int,
    expected_sum: int | None = None,
) -> tuple[_Count, ...]:
    if type(values) is not tuple or len(values) > maximum:
        raise TemporalFeatureReadinessError(f"{label} must be a bounded tuple")
    if any(type(item) is not _Count for item in values):
        raise TemporalFeatureReadinessError(f"{label} must contain exact count DTOs")
    for item in values:
        item.__post_init__()
    if values != tuple(sorted(values, key=lambda item: item.key)) or len(
        {item.key for item in values}
    ) != len(values):
        raise TemporalFeatureReadinessError(f"{label} must be canonical")
    if expected_sum is not None and sum(item.count for item in values) != expected_sum:
        raise TemporalFeatureReadinessError(f"{label} does not conserve its total")
    return values


@dataclass(frozen=True, slots=True)
class _PlayerCoverage:
    player_id: str
    game_count: int
    decision_count: int
    elapsed_observed_count: int
    elapsed_missing_count: int
    complete_clock_triplet_count: int
    forced_decision_count: int
    color_game_counts: tuple[_Count, ...]
    control_game_counts: tuple[_Count, ...]
    phase_decision_counts: tuple[_Count, ...]

    def __post_init__(self) -> None:
        _text(self.player_id, "readiness player ID")
        _integer(self.game_count, "player game count", minimum=1, maximum=MAX_READINESS_GAMES)
        _integer(
            self.decision_count,
            "player decision count",
            minimum=1,
            maximum=MAX_READINESS_DECISIONS,
        )
        for name in (
            "elapsed_observed_count",
            "elapsed_missing_count",
            "complete_clock_triplet_count",
            "forced_decision_count",
        ):
            _integer(
                getattr(self, name),
                f"player {name}",
                minimum=0,
                maximum=self.decision_count,
            )
        if self.elapsed_observed_count + self.elapsed_missing_count != self.decision_count:
            raise TemporalFeatureReadinessError(
                "player elapsed coverage does not partition"
            )
        if self.complete_clock_triplet_count > self.elapsed_observed_count:
            raise TemporalFeatureReadinessError(
                "player complete clocks exceed observed elapsed evidence"
            )
        _validate_counts(
            self.color_game_counts,
            "player color counts",
            maximum=2,
            expected_sum=self.game_count,
        )
        _validate_counts(
            self.control_game_counts,
            "player control counts",
            maximum=MAX_READINESS_CONTROLS,
            expected_sum=self.game_count,
        )
        _validate_counts(
            self.phase_decision_counts,
            "player phase counts",
            maximum=3,
            expected_sum=self.decision_count,
        )

    def _mapping(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "color_game_counts": [item._mapping() for item in self.color_game_counts],
            "complete_clock_triplet_count": self.complete_clock_triplet_count,
            "control_game_counts": [
                item._mapping() for item in self.control_game_counts
            ],
            "decision_count": self.decision_count,
            "elapsed_missing_count": self.elapsed_missing_count,
            "elapsed_observed_count": self.elapsed_observed_count,
            "forced_decision_count": self.forced_decision_count,
            "game_count": self.game_count,
            "phase_decision_counts": [
                item._mapping() for item in self.phase_decision_counts
            ],
            "player_id": self.player_id,
        }


@dataclass(frozen=True, slots=True)
class _ControlCoverage:
    normalized_control_id: str
    game_count: int
    player_count: int
    decision_count: int
    elapsed_observed_count: int
    elapsed_missing_count: int
    color_decision_counts: tuple[_Count, ...]
    phase_decision_counts: tuple[_Count, ...]

    def __post_init__(self) -> None:
        _text(self.normalized_control_id, "readiness normalized control ID")
        _integer(self.game_count, "control game count", minimum=1, maximum=MAX_READINESS_GAMES)
        _integer(self.player_count, "control player count", minimum=2, maximum=MAX_READINESS_PLAYERS)
        _integer(
            self.decision_count,
            "control decision count",
            minimum=2,
            maximum=MAX_READINESS_DECISIONS,
        )
        _integer(
            self.elapsed_observed_count,
            "control observed elapsed count",
            minimum=0,
            maximum=self.decision_count,
        )
        _integer(
            self.elapsed_missing_count,
            "control missing elapsed count",
            minimum=0,
            maximum=self.decision_count,
        )
        if self.elapsed_observed_count + self.elapsed_missing_count != self.decision_count:
            raise TemporalFeatureReadinessError(
                "control elapsed coverage does not partition"
            )
        _validate_counts(
            self.color_decision_counts,
            "control color counts",
            maximum=2,
            expected_sum=self.decision_count,
        )
        _validate_counts(
            self.phase_decision_counts,
            "control phase counts",
            maximum=3,
            expected_sum=self.decision_count,
        )

    def _mapping(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "color_decision_counts": [
                item._mapping() for item in self.color_decision_counts
            ],
            "decision_count": self.decision_count,
            "elapsed_missing_count": self.elapsed_missing_count,
            "elapsed_observed_count": self.elapsed_observed_count,
            "game_count": self.game_count,
            "normalized_control_id": self.normalized_control_id,
            "phase_decision_counts": [
                item._mapping() for item in self.phase_decision_counts
            ],
            "player_count": self.player_count,
        }


@dataclass(frozen=True, slots=True)
class _PairCoverage:
    unordered_pair_id: str
    players: tuple[str, str]
    game_count: int

    def __post_init__(self) -> None:
        _identifier(
            self.unordered_pair_id,
            "readiness unordered-pair ID",
            prefix="candidate-unordered-player-pair-v1",
        )
        if (
            type(self.players) is not tuple
            or len(self.players) != 2
            or self.players != tuple(sorted(set(self.players)))
        ):
            raise TemporalFeatureReadinessError(
                "readiness pair players must be two canonical IDs"
            )
        for player in self.players:
            _text(player, "readiness pair player")
        expected = semantic_id(
            "candidate-unordered-player-pair-v1",
            {"players": list(self.players)},
        )
        if self.unordered_pair_id != expected:
            raise TemporalFeatureReadinessError("readiness pair ID is not exact")
        _integer(self.game_count, "pair game count", minimum=1, maximum=MAX_READINESS_GAMES)

    def _mapping(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "game_count": self.game_count,
            "players": list(self.players),
            "unordered_pair_id": self.unordered_pair_id,
        }


@dataclass(frozen=True, slots=True)
class _WindowReadiness:
    game_window: int
    retrospective_all_history_target_side_count: int
    retrospective_same_control_color_target_side_count: int
    operational_all_history_target_side_count: int
    operational_same_control_color_target_side_count: int

    def validate(self, *, target_side_count: int) -> None:
        _integer(
            self.game_window,
            "readiness game window",
            minimum=1,
            maximum=MAX_READINESS_DECISIONS,
        )
        for name in (
            "retrospective_all_history_target_side_count",
            "retrospective_same_control_color_target_side_count",
            "operational_all_history_target_side_count",
            "operational_same_control_color_target_side_count",
        ):
            _integer(
                getattr(self, name),
                f"window {name}",
                minimum=0,
                maximum=target_side_count,
            )
        if (
            self.retrospective_same_control_color_target_side_count
            > self.retrospective_all_history_target_side_count
            or self.operational_same_control_color_target_side_count
            > self.operational_all_history_target_side_count
            or self.operational_all_history_target_side_count
            > self.retrospective_all_history_target_side_count
            or self.operational_same_control_color_target_side_count
            > self.retrospective_same_control_color_target_side_count
        ):
            raise TemporalFeatureReadinessError(
                "window readiness subsets are inconsistent"
            )

    def _mapping(self, *, target_side_count: int) -> dict[str, object]:
        self.validate(target_side_count=target_side_count)
        return {
            "game_window": self.game_window,
            "operational_all_history_target_side_count": (
                self.operational_all_history_target_side_count
            ),
            "operational_same_control_color_target_side_count": (
                self.operational_same_control_color_target_side_count
            ),
            "retrospective_all_history_target_side_count": (
                self.retrospective_all_history_target_side_count
            ),
            "retrospective_same_control_color_target_side_count": (
                self.retrospective_same_control_color_target_side_count
            ),
        }


@dataclass(frozen=True, slots=True)
class TemporalFeatureReadinessAudit:
    source_store_id: str
    source_store_plan_id: str
    source_store_sha256: str
    source_store_bytes: int
    policy: TemporalFeatureReadinessPolicy
    lineage_count: int
    game_count: int
    decision_count: int
    target_side_count: int
    elapsed_observed_count: int
    elapsed_missing_count: int
    complete_clock_triplet_count: int
    chronology_start_utc: datetime
    chronology_end_utc: datetime
    retrospective_seen_prior_target_side_count: int
    retrospective_same_control_color_prior_target_side_count: int
    operational_seen_prior_target_side_count: int
    operational_same_control_color_prior_target_side_count: int
    retrospective_same_control_color_limit_target_side_count: int
    operational_same_control_color_limit_target_side_count: int
    retrospective_same_opponent_limit_target_side_count: int
    operational_same_opponent_limit_target_side_count: int
    player_coverages: tuple[_PlayerCoverage, ...]
    control_coverages: tuple[_ControlCoverage, ...]
    pair_coverages: tuple[_PairCoverage, ...]
    event_day_game_counts: tuple[_Count, ...]
    window_readiness: tuple[_WindowReadiness, ...]
    largest_player_game_count: int
    largest_pair_game_count: int
    player_game_hhi_ppm: int
    pair_game_hhi_ppm: int
    blockers: tuple[str, ...]
    source_store_plan: TemporalEvidenceStorePlan = field(repr=False, compare=False)
    contract_version: str = TEMPORAL_FEATURE_READINESS_AUDIT_VERSION

    def __post_init__(self) -> None:
        _identifier(
            self.source_store_id,
            "readiness source-store ID",
            prefix="chess-temporal-evidence-store-v1",
        )
        _identifier(
            self.source_store_plan_id,
            "readiness source-store plan ID",
            prefix=TEMPORAL_EVIDENCE_STORE_PLAN_VERSION,
        )
        if not isinstance(self.source_store_sha256, str) or re.fullmatch(
            r"[0-9a-f]{64}", self.source_store_sha256
        ) is None:
            raise TemporalFeatureReadinessError("readiness store SHA-256 is malformed")
        if type(self.policy) is not TemporalFeatureReadinessPolicy:
            raise TemporalFeatureReadinessError("readiness policy must be exact typed")
        self.policy.__post_init__()
        if type(self.source_store_plan) is not TemporalEvidenceStorePlan:
            raise TemporalFeatureReadinessError("readiness source plan must be exact typed")
        self.source_store_plan.__post_init__()
        expected_plan_content = self.source_store_plan._unchecked_content_mapping()
        expected_plan_id = semantic_id(
            TEMPORAL_EVIDENCE_STORE_PLAN_VERSION,
            expected_plan_content,
        )
        if (
            self.source_store_id != self.source_store_plan._store_id_value
            or self.source_store_plan_id != expected_plan_id
            or self.source_store_sha256 != self.source_store_plan.expected_file_sha256
            or self.source_store_bytes != self.source_store_plan.expected_file_bytes
            or self.policy.source_store_policy_id
            != self.source_store_plan.store_policy.policy_id
        ):
            raise TemporalFeatureReadinessError(
                "readiness source-store receipt is not exact"
            )
        for name, expected, maximum in (
            (
                "lineage_count",
                self.source_store_plan.lineage_count,
                self.source_store_plan.store_policy.maximum_lineages,
            ),
            ("game_count", self.source_store_plan.game_count, self.policy.maximum_games),
            ("decision_count", self.source_store_plan.decision_count, self.policy.maximum_decisions),
            ("target_side_count", 2 * self.source_store_plan.game_count, 2 * self.policy.maximum_games),
            ("elapsed_observed_count", self.source_store_plan.elapsed_observed_count, self.policy.maximum_decisions),
            ("elapsed_missing_count", self.source_store_plan.elapsed_missing_count, self.policy.maximum_decisions),
            ("complete_clock_triplet_count", self.source_store_plan.complete_clock_triplet_count, self.policy.maximum_decisions),
        ):
            _integer(getattr(self, name), name, minimum=0, maximum=maximum)
            if getattr(self, name) != expected:
                raise TemporalFeatureReadinessError(f"readiness {name} differs from store")
        start = require_utc(self.chronology_start_utc, "chronology_start_utc")
        end = require_utc(self.chronology_end_utc, "chronology_end_utc")
        if start > end:
            raise TemporalFeatureReadinessError("readiness chronology is reversed")
        for name in (
            "retrospective_seen_prior_target_side_count",
            "retrospective_same_control_color_prior_target_side_count",
            "operational_seen_prior_target_side_count",
            "operational_same_control_color_prior_target_side_count",
            "retrospective_same_control_color_limit_target_side_count",
            "operational_same_control_color_limit_target_side_count",
            "retrospective_same_opponent_limit_target_side_count",
            "operational_same_opponent_limit_target_side_count",
        ):
            _integer(
                getattr(self, name),
                name,
                minimum=0,
                maximum=self.target_side_count,
            )
        if (
            self.retrospective_same_control_color_prior_target_side_count
            > self.retrospective_seen_prior_target_side_count
            or self.operational_same_control_color_prior_target_side_count
            > self.operational_seen_prior_target_side_count
            or self.operational_seen_prior_target_side_count
            > self.retrospective_seen_prior_target_side_count
            or self.operational_same_control_color_prior_target_side_count
            > self.retrospective_same_control_color_prior_target_side_count
            or self.retrospective_same_control_color_limit_target_side_count
            > self.retrospective_same_control_color_prior_target_side_count
            or self.operational_same_control_color_limit_target_side_count
            > self.operational_same_control_color_prior_target_side_count
            or self.operational_same_control_color_limit_target_side_count
            > self.retrospective_same_control_color_limit_target_side_count
            or self.operational_same_opponent_limit_target_side_count
            > self.retrospective_same_opponent_limit_target_side_count
        ):
            raise TemporalFeatureReadinessError(
                "readiness chronology subsets are inconsistent"
            )
        if type(self.player_coverages) is not tuple or not (
            2 <= len(self.player_coverages) <= self.policy.maximum_players
        ) or any(type(item) is not _PlayerCoverage for item in self.player_coverages):
            raise TemporalFeatureReadinessError("readiness player coverage is invalid")
        for item in self.player_coverages:
            item.__post_init__()
        if self.player_coverages != tuple(
            sorted(self.player_coverages, key=lambda item: item.player_id)
        ) or len({item.player_id for item in self.player_coverages}) != len(
            self.player_coverages
        ):
            raise TemporalFeatureReadinessError("readiness players are not canonical")
        if type(self.control_coverages) is not tuple or not (
            1 <= len(self.control_coverages) <= self.policy.maximum_controls
        ) or any(type(item) is not _ControlCoverage for item in self.control_coverages):
            raise TemporalFeatureReadinessError("readiness control coverage is invalid")
        for item in self.control_coverages:
            item.__post_init__()
        if self.control_coverages != tuple(
            sorted(self.control_coverages, key=lambda item: item.normalized_control_id)
        ) or len({item.normalized_control_id for item in self.control_coverages}) != len(
            self.control_coverages
        ):
            raise TemporalFeatureReadinessError("readiness controls are not canonical")
        if type(self.pair_coverages) is not tuple or not (
            1 <= len(self.pair_coverages) <= self.game_count
        ) or any(type(item) is not _PairCoverage for item in self.pair_coverages):
            raise TemporalFeatureReadinessError("readiness pair coverage is invalid")
        for item in self.pair_coverages:
            item.__post_init__()
        if self.pair_coverages != tuple(
            sorted(self.pair_coverages, key=lambda item: item.unordered_pair_id)
        ) or len({item.unordered_pair_id for item in self.pair_coverages}) != len(
            self.pair_coverages
        ):
            raise TemporalFeatureReadinessError("readiness pairs are not canonical")
        _validate_counts(
            self.event_day_game_counts,
            "readiness event-day counts",
            maximum=self.game_count,
            expected_sum=self.game_count,
        )
        if sum(item.game_count for item in self.player_coverages) != 2 * self.game_count:
            raise TemporalFeatureReadinessError("readiness player games do not conserve")
        if sum(item.decision_count for item in self.player_coverages) != self.decision_count:
            raise TemporalFeatureReadinessError("readiness player decisions do not conserve")
        if (
            sum(item.elapsed_observed_count for item in self.player_coverages)
            != self.elapsed_observed_count
            or sum(item.elapsed_missing_count for item in self.player_coverages)
            != self.elapsed_missing_count
            or sum(item.complete_clock_triplet_count for item in self.player_coverages)
            != self.complete_clock_triplet_count
        ):
            raise TemporalFeatureReadinessError(
                "readiness player clock coverage does not conserve"
            )
        if sum(item.game_count for item in self.control_coverages) != self.game_count:
            raise TemporalFeatureReadinessError("readiness control games do not conserve")
        if sum(item.decision_count for item in self.control_coverages) != self.decision_count:
            raise TemporalFeatureReadinessError("readiness control decisions do not conserve")
        if (
            sum(item.elapsed_observed_count for item in self.control_coverages)
            != self.elapsed_observed_count
            or sum(item.elapsed_missing_count for item in self.control_coverages)
            != self.elapsed_missing_count
        ):
            raise TemporalFeatureReadinessError(
                "readiness control clock coverage does not conserve"
            )
        if sum(item.game_count for item in self.pair_coverages) != self.game_count:
            raise TemporalFeatureReadinessError("readiness pair games do not conserve")
        if type(self.window_readiness) is not tuple or tuple(
            item.game_window for item in self.window_readiness
            if type(item) is _WindowReadiness
        ) != self.policy.rolling_game_windows or any(
            type(item) is not _WindowReadiness for item in self.window_readiness
        ):
            raise TemporalFeatureReadinessError("readiness windows are not exact")
        for item in self.window_readiness:
            item.validate(target_side_count=self.target_side_count)
        for previous, current in zip(self.window_readiness, self.window_readiness[1:]):
            for name in (
                "retrospective_all_history_target_side_count",
                "retrospective_same_control_color_target_side_count",
                "operational_all_history_target_side_count",
                "operational_same_control_color_target_side_count",
            ):
                if getattr(current, name) > getattr(previous, name):
                    raise TemporalFeatureReadinessError(
                        "larger readiness window has more eligible target sides"
                    )
        expected_largest_player = max(item.game_count for item in self.player_coverages)
        expected_largest_pair = max(item.game_count for item in self.pair_coverages)
        expected_player_hhi = _ppm(
            sum(item.game_count * item.game_count for item in self.player_coverages),
            (2 * self.game_count) ** 2,
        )
        expected_pair_hhi = _ppm(
            sum(item.game_count * item.game_count for item in self.pair_coverages),
            self.game_count**2,
        )
        if (
            self.largest_player_game_count != expected_largest_player
            or self.largest_pair_game_count != expected_largest_pair
            or self.player_game_hhi_ppm != expected_player_hhi
            or self.pair_game_hhi_ppm != expected_pair_hhi
        ):
            raise TemporalFeatureReadinessError(
                "readiness concentration is not exactly recomputed"
            )
        _canonical_text_tuple(self.blockers, "readiness blockers", maximum=64)
        if (
            (self.operational_seen_prior_target_side_count == 0)
            != ("operational_evidence_unavailable" in self.blockers)
        ):
            raise TemporalFeatureReadinessError(
                "readiness operational blocker is inconsistent"
            )
        if self.contract_version != TEMPORAL_FEATURE_READINESS_AUDIT_VERSION:
            raise TemporalFeatureReadinessError("readiness audit is unsupported")

    def _unchecked_content_mapping(self) -> dict[str, object]:
        return {
            "blockers": list(self.blockers),
            "claim_boundary": {
                "effective_sample_size_status": "not_estimated",
                "feature_rows_constructed": False,
                "fit_unlock": False,
                "game_outcomes_read": False,
                "holdout_consumed": False,
                "independence_claim": False,
                "move_quality_values_read": False,
                "operational_and_retrospective_clocks_separate": True,
                "probabilities_emitted": False,
                "raw_decision_count_is_effective_sample_size": False,
                "split_ready": False,
            },
            "concentration": {
                "event_day_count": len(self.event_day_game_counts),
                "largest_pair_game_count": self.largest_pair_game_count,
                "largest_pair_game_share_ppm": _ppm(
                    self.largest_pair_game_count,
                    self.game_count,
                ),
                "largest_player_exposure_share_ppm": _ppm(
                    self.largest_player_game_count,
                    2 * self.game_count,
                ),
                "largest_player_game_count": self.largest_player_game_count,
                "largest_player_game_share_ppm": _ppm(
                    self.largest_player_game_count,
                    self.game_count,
                ),
                "pair_game_hhi_ppm": self.pair_game_hhi_ppm,
                "player_game_hhi_ppm": self.player_game_hhi_ppm,
                "unique_pair_count": len(self.pair_coverages),
                "unique_player_count": len(self.player_coverages),
            },
            "contract_version": self.contract_version,
            "coverage": {
                "complete_clock_triplet_count": self.complete_clock_triplet_count,
                "control_coverages": [
                    item._mapping() for item in self.control_coverages
                ],
                "decision_count": self.decision_count,
                "elapsed_missing_count": self.elapsed_missing_count,
                "elapsed_observed_count": self.elapsed_observed_count,
                "event_day_game_counts": [
                    item._mapping() for item in self.event_day_game_counts
                ],
                "game_count": self.game_count,
                "lineage_count": self.lineage_count,
                "pair_coverages": [item._mapping() for item in self.pair_coverages],
                "player_coverages": [
                    item._mapping() for item in self.player_coverages
                ],
                "target_side_count": self.target_side_count,
            },
            "chronology": {
                "end_utc": utc_text(self.chronology_end_utc),
                "operational_same_control_color_prior_target_side_count": (
                    self.operational_same_control_color_prior_target_side_count
                ),
                "operational_same_control_color_limit_target_side_count": (
                    self.operational_same_control_color_limit_target_side_count
                ),
                "operational_same_opponent_limit_target_side_count": (
                    self.operational_same_opponent_limit_target_side_count
                ),
                "operational_seen_prior_target_side_count": (
                    self.operational_seen_prior_target_side_count
                ),
                "retrospective_same_control_color_prior_target_side_count": (
                    self.retrospective_same_control_color_prior_target_side_count
                ),
                "retrospective_same_control_color_limit_target_side_count": (
                    self.retrospective_same_control_color_limit_target_side_count
                ),
                "retrospective_same_opponent_limit_target_side_count": (
                    self.retrospective_same_opponent_limit_target_side_count
                ),
                "retrospective_seen_prior_target_side_count": (
                    self.retrospective_seen_prior_target_side_count
                ),
                "start_utc": utc_text(self.chronology_start_utc),
                "strictly_prior_rule": self.policy.retrospective_clock_rule,
                "window_readiness": [
                    item._mapping(target_side_count=self.target_side_count)
                    for item in self.window_readiness
                ],
            },
            "policy": self.policy.to_mapping(),
            "source_store": {
                "byte_count": self.source_store_bytes,
                "plan_id": self.source_store_plan_id,
                "sha256": self.source_store_sha256,
                "store_id": self.source_store_id,
            },
        }

    def _validated_content_mapping(self) -> dict[str, object]:
        try:
            self.__post_init__()
            rebuilt = _build_temporal_feature_readiness_audit(
                self.source_store_plan,
                policy=self.policy,
            )
            current = self._unchecked_content_mapping()
            expected = rebuilt._unchecked_content_mapping()
            if current != expected:
                raise TemporalFeatureReadinessError(
                    "readiness audit differs from complete source-store replay"
                )
            return current
        except TemporalFeatureReadinessError:
            raise
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise TemporalFeatureReadinessError(
                "readiness audit object is structurally invalid"
            ) from exc

    @property
    def audit_id(self) -> str:
        return semantic_id(
            TEMPORAL_FEATURE_READINESS_AUDIT_VERSION,
            self._validated_content_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        content = self._validated_content_mapping()
        return {
            "audit_id": semantic_id(
                TEMPORAL_FEATURE_READINESS_AUDIT_VERSION,
                content,
            ),
            **content,
        }


@dataclass(frozen=True, slots=True)
class _PlayerSlice:
    player_id: str
    opponent_id: str
    color: str
    decision_count: int
    elapsed_observed_count: int
    elapsed_missing_count: int
    complete_clock_triplet_count: int
    forced_decision_count: int
    phase_counts: tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class _Game:
    source_game_id: str
    event_start_utc: datetime
    game_end_utc: datetime
    complete_evidence_available_at_utc: datetime
    normalized_control_id: str
    white_player_id: str
    black_player_id: str
    slices: tuple[_PlayerSlice, _PlayerSlice]


class _HistoryState:
    __slots__ = ("context_games", "games", "opponent_games")

    def __init__(self) -> None:
        self.games = 0
        self.context_games: Counter[tuple[str, str]] = Counter()
        self.opponent_games: Counter[str] = Counter()

    def add(self, game: _Game, side: _PlayerSlice) -> None:
        self.games += 1
        self.context_games[(game.normalized_control_id, side.color)] += 1
        self.opponent_games[side.opponent_id] += 1


def _count_tuple(values: Counter[str]) -> tuple[_Count, ...]:
    return tuple(_Count(key=key, count=count) for key, count in sorted(values.items()))


def _earliest_complete_lineage_availability(
    values: tuple[tuple[datetime, datetime], ...],
) -> datetime:
    if not values:
        raise TemporalFeatureReadinessError(
            "readiness game has no retained lineage availability"
        )
    return min(max(authenticated, move) for authenticated, move in values)


def _load_games(
    raw: bytes,
    plan: TemporalEvidenceStorePlan,
    policy: TemporalFeatureReadinessPolicy,
) -> tuple[_Game, ...]:
    if (
        not isinstance(raw, bytes)
        or len(raw) != plan.expected_file_bytes
        or hashlib.sha256(raw).hexdigest() != plan.expected_file_sha256
    ):
        raise TemporalFeatureReadinessError(
            "readiness store bytes do not match the authenticated plan"
        )
    if plan.game_count > policy.maximum_games:
        raise TemporalFeatureReadinessError("readiness games exceed policy")
    if plan.decision_count > policy.maximum_decisions:
        raise TemporalFeatureReadinessError("readiness decisions exceed policy")
    with closing(sqlite3.connect(":memory:")) as connection:
        connection.row_factory = sqlite3.Row
        try:
            connection.deserialize(raw)
            connection.execute("PRAGMA query_only = ON")
            meta = connection.execute(
                "SELECT store_id, lineage_count, game_count, decision_count "
                "FROM temporal_store_meta_v1 WHERE singleton = 1"
            ).fetchone()
        except sqlite3.Error as exc:
            raise TemporalFeatureReadinessError(
                "readiness store cannot be queried safely"
            ) from exc
        if (
            meta is None
            or str(meta["store_id"]) != plan._store_id_value
            or int(meta["lineage_count"]) != plan.lineage_count
            or int(meta["game_count"]) != plan.game_count
            or int(meta["decision_count"]) != plan.decision_count
        ):
            raise TemporalFeatureReadinessError(
                "readiness store metadata differs from its plan"
            )
        game_rows = connection.execute(
            "SELECT source_game_id, event_start_utc, game_end_utc, "
            "normalized_control_id, white_player_id, black_player_id, "
            "decision_count "
            "FROM temporal_games_v1 ORDER BY event_start_utc, source_game_id"
        ).fetchall()
        lineage_rows = connection.execute(
            "SELECT source_game_id, authenticated_temporal_available_at_utc, "
            "move_evidence_available_at_utc FROM temporal_lineages_v1 "
            "ORDER BY source_game_id, binding_id"
        ).fetchall()
        decision_rows = connection.execute(
            "SELECT source_game_id, player_id, opponent_id, player_color, "
            "position_phase, forcedness_status, decision_start_clock_ms, "
            "clock_remaining_after_move_ms, elapsed_move_ms "
            "FROM temporal_decisions_v1 ORDER BY source_game_id, ply"
        ).fetchall()
    if (
        len(game_rows) != plan.game_count
        or len(lineage_rows) != plan.lineage_count
        or len(decision_rows) != plan.decision_count
    ):
        raise TemporalFeatureReadinessError("readiness store row counts are not exact")
    lineage_availability: defaultdict[
        str,
        list[tuple[datetime, datetime]],
    ] = defaultdict(list)
    for row in lineage_rows:
        lineage_availability[str(row["source_game_id"])].append(
            (
                parse_utc_text(
                    str(row["authenticated_temporal_available_at_utc"]),
                    "authenticated_temporal_available_at_utc",
                ),
                parse_utc_text(
                    str(row["move_evidence_available_at_utc"]),
                    "move_evidence_available_at_utc",
                ),
            )
        )
    if len(lineage_availability) != plan.game_count:
        raise TemporalFeatureReadinessError(
            "readiness lineage availability does not cover every game"
        )
    accumulators: dict[tuple[str, str], dict[str, object]] = {}
    for row in decision_rows:
        source_game_id = str(row["source_game_id"])
        player_id = str(row["player_id"])
        key = (source_game_id, player_id)
        accumulator = accumulators.setdefault(
            key,
            {
                "opponent_id": str(row["opponent_id"]),
                "color": str(row["player_color"]),
                "decision_count": 0,
                "elapsed_observed_count": 0,
                "elapsed_missing_count": 0,
                "complete_clock_triplet_count": 0,
                "forced_decision_count": 0,
                "phase_counts": Counter(),
            },
        )
        if (
            accumulator["opponent_id"] != str(row["opponent_id"])
            or accumulator["color"] != str(row["player_color"])
        ):
            raise TemporalFeatureReadinessError(
                "readiness decision participant facts conflict"
            )
        accumulator["decision_count"] = int(accumulator["decision_count"]) + 1
        observed = row["elapsed_move_ms"] is not None
        accumulator[
            "elapsed_observed_count" if observed else "elapsed_missing_count"
        ] = int(
            accumulator[
                "elapsed_observed_count" if observed else "elapsed_missing_count"
            ]
        ) + 1
        if (
            row["decision_start_clock_ms"] is not None
            and row["clock_remaining_after_move_ms"] is not None
            and row["elapsed_move_ms"] is not None
        ):
            accumulator["complete_clock_triplet_count"] = int(
                accumulator["complete_clock_triplet_count"]
            ) + 1
        if str(row["forcedness_status"]) == "forced-single-legal-move":
            accumulator["forced_decision_count"] = int(
                accumulator["forced_decision_count"]
            ) + 1
        phase_counts = accumulator["phase_counts"]
        if not isinstance(phase_counts, Counter):
            raise TemporalFeatureReadinessError("readiness phase accumulator is invalid")
        phase_counts[str(row["position_phase"])] += 1
    games: list[_Game] = []
    for row in game_rows:
        source_game_id = str(row["source_game_id"])
        white = str(row["white_player_id"])
        black = str(row["black_player_id"])
        slices: list[_PlayerSlice] = []
        for player_id, opponent_id, color in (
            (white, black, "white"),
            (black, white, "black"),
        ):
            accumulator = accumulators.get((source_game_id, player_id))
            if accumulator is None:
                raise TemporalFeatureReadinessError(
                    "readiness game is missing one player decision slice"
                )
            phase_counts = accumulator["phase_counts"]
            if (
                accumulator["opponent_id"] != opponent_id
                or accumulator["color"] != color
                or not isinstance(phase_counts, Counter)
            ):
                raise TemporalFeatureReadinessError(
                    "readiness game/player slice is inconsistent"
                )
            slices.append(
                _PlayerSlice(
                    player_id=player_id,
                    opponent_id=opponent_id,
                    color=color,
                    decision_count=int(accumulator["decision_count"]),
                    elapsed_observed_count=int(
                        accumulator["elapsed_observed_count"]
                    ),
                    elapsed_missing_count=int(accumulator["elapsed_missing_count"]),
                    complete_clock_triplet_count=int(
                        accumulator["complete_clock_triplet_count"]
                    ),
                    forced_decision_count=int(accumulator["forced_decision_count"]),
                    phase_counts=tuple(sorted(phase_counts.items())),
                )
            )
        if sum(item.decision_count for item in slices) != int(row["decision_count"]):
            raise TemporalFeatureReadinessError(
                "readiness game decision count does not conserve"
            )
        games.append(
            _Game(
                source_game_id=source_game_id,
                event_start_utc=parse_utc_text(
                    str(row["event_start_utc"]),
                    "event_start_utc",
                ),
                game_end_utc=parse_utc_text(str(row["game_end_utc"]), "game_end_utc"),
                complete_evidence_available_at_utc=(
                    _earliest_complete_lineage_availability(
                        tuple(lineage_availability[source_game_id])
                    )
                ),
                normalized_control_id=str(row["normalized_control_id"]),
                white_player_id=white,
                black_player_id=black,
                slices=(slices[0], slices[1]),
            )
        )
    return tuple(sorted(games, key=lambda item: (item.event_start_utc, item.source_game_id)))


def _history_receipts(
    games: tuple[_Game, ...],
    policy: TemporalFeatureReadinessPolicy,
) -> tuple[
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    tuple[_WindowReadiness, ...],
]:
    targets = tuple(
        sorted(games, key=lambda item: (item.event_start_utc, item.source_game_id))
    )
    retrospective_events = tuple(
        sorted(targets, key=lambda item: (item.game_end_utc, item.source_game_id))
    )
    operational_events = tuple(
        sorted(
            targets,
            key=lambda item: (
                max(item.game_end_utc, item.complete_evidence_available_at_utc),
                item.source_game_id,
            ),
        )
    )
    retrospective: defaultdict[str, _HistoryState] = defaultdict(_HistoryState)
    operational: defaultdict[str, _HistoryState] = defaultdict(_HistoryState)
    retrospective_index = 0
    operational_index = 0
    retrospective_seen = 0
    retrospective_context_seen = 0
    operational_seen = 0
    operational_context_seen = 0
    retrospective_context_limit = 0
    operational_context_limit = 0
    retrospective_opponent_limit = 0
    operational_opponent_limit = 0
    window_values = {
        window: {
            "retrospective_all": 0,
            "retrospective_context": 0,
            "operational_all": 0,
            "operational_context": 0,
        }
        for window in policy.rolling_game_windows
    }

    def add_game(states: defaultdict[str, _HistoryState], game: _Game) -> None:
        for side in game.slices:
            states[side.player_id].add(game, side)

    for target in targets:
        while (
            retrospective_index < len(retrospective_events)
            and retrospective_events[retrospective_index].game_end_utc
            < target.event_start_utc
        ):
            add_game(retrospective, retrospective_events[retrospective_index])
            retrospective_index += 1
        while operational_index < len(operational_events):
            prior = operational_events[operational_index]
            available_at = max(
                prior.game_end_utc,
                prior.complete_evidence_available_at_utc,
            )
            if available_at >= target.event_start_utc:
                break
            add_game(operational, prior)
            operational_index += 1
        for side in target.slices:
            retrospective_state = retrospective.get(side.player_id)
            operational_state = operational.get(side.player_id)
            context = (target.normalized_control_id, side.color)
            if retrospective_state is not None and retrospective_state.games:
                retrospective_seen += 1
                if retrospective_state.context_games[context] > 0:
                    retrospective_context_seen += 1
                if (
                    retrospective_state.context_games[context]
                    >= policy.same_control_color_history_limit
                ):
                    retrospective_context_limit += 1
                if (
                    retrospective_state.opponent_games[side.opponent_id]
                    >= policy.same_opponent_history_limit
                ):
                    retrospective_opponent_limit += 1
            if operational_state is not None and operational_state.games:
                operational_seen += 1
                if operational_state.context_games[context] > 0:
                    operational_context_seen += 1
                if (
                    operational_state.context_games[context]
                    >= policy.same_control_color_history_limit
                ):
                    operational_context_limit += 1
                if (
                    operational_state.opponent_games[side.opponent_id]
                    >= policy.same_opponent_history_limit
                ):
                    operational_opponent_limit += 1
            for window, counts in window_values.items():
                if retrospective_state is not None:
                    if retrospective_state.games >= window:
                        counts["retrospective_all"] += 1
                    if retrospective_state.context_games[context] >= window:
                        counts["retrospective_context"] += 1
                if operational_state is not None:
                    if operational_state.games >= window:
                        counts["operational_all"] += 1
                    if operational_state.context_games[context] >= window:
                        counts["operational_context"] += 1
    return (
        retrospective_seen,
        retrospective_context_seen,
        operational_seen,
        operational_context_seen,
        retrospective_context_limit,
        operational_context_limit,
        retrospective_opponent_limit,
        operational_opponent_limit,
        tuple(
            _WindowReadiness(
                game_window=window,
                retrospective_all_history_target_side_count=values[
                    "retrospective_all"
                ],
                retrospective_same_control_color_target_side_count=values[
                    "retrospective_context"
                ],
                operational_all_history_target_side_count=values["operational_all"],
                operational_same_control_color_target_side_count=values[
                    "operational_context"
                ],
            )
            for window, values in sorted(window_values.items())
        ),
    )


def _coverage_receipts(
    games: tuple[_Game, ...],
) -> tuple[
    tuple[_PlayerCoverage, ...],
    tuple[_ControlCoverage, ...],
    tuple[_PairCoverage, ...],
    tuple[_Count, ...],
]:
    players: dict[str, dict[str, object]] = {}
    controls: dict[str, dict[str, object]] = {}
    pairs: Counter[tuple[str, str]] = Counter()
    event_days: Counter[str] = Counter()
    for game in games:
        event_days[game.event_start_utc.date().isoformat()] += 1
        pair = tuple(sorted((game.white_player_id, game.black_player_id)))
        pairs[pair] += 1
        control = controls.setdefault(
            game.normalized_control_id,
            {
                "games": 0,
                "players": set(),
                "decisions": 0,
                "observed": 0,
                "missing": 0,
                "colors": Counter(),
                "phases": Counter(),
            },
        )
        control["games"] = int(control["games"]) + 1
        for side in game.slices:
            player = players.setdefault(
                side.player_id,
                {
                    "games": 0,
                    "decisions": 0,
                    "observed": 0,
                    "missing": 0,
                    "complete": 0,
                    "forced": 0,
                    "colors": Counter(),
                    "controls": Counter(),
                    "phases": Counter(),
                },
            )
            player["games"] = int(player["games"]) + 1
            player["decisions"] = int(player["decisions"]) + side.decision_count
            player["observed"] = int(player["observed"]) + side.elapsed_observed_count
            player["missing"] = int(player["missing"]) + side.elapsed_missing_count
            player["complete"] = int(player["complete"]) + side.complete_clock_triplet_count
            player["forced"] = int(player["forced"]) + side.forced_decision_count
            for key, counter_key in (
                (side.color, "colors"),
                (game.normalized_control_id, "controls"),
            ):
                counter = player[counter_key]
                if not isinstance(counter, Counter):
                    raise TemporalFeatureReadinessError(
                        "readiness player accumulator is invalid"
                    )
                counter[key] += 1
            phases = player["phases"]
            if not isinstance(phases, Counter):
                raise TemporalFeatureReadinessError(
                    "readiness player phase accumulator is invalid"
                )
            for phase, count in side.phase_counts:
                phases[phase] += count
            control_players = control["players"]
            control_colors = control["colors"]
            control_phases = control["phases"]
            if (
                not isinstance(control_players, set)
                or not isinstance(control_colors, Counter)
                or not isinstance(control_phases, Counter)
            ):
                raise TemporalFeatureReadinessError(
                    "readiness control accumulator is invalid"
                )
            control_players.add(side.player_id)
            control["decisions"] = int(control["decisions"]) + side.decision_count
            control["observed"] = int(control["observed"]) + side.elapsed_observed_count
            control["missing"] = int(control["missing"]) + side.elapsed_missing_count
            control_colors[side.color] += side.decision_count
            for phase, count in side.phase_counts:
                control_phases[phase] += count
    player_receipts: list[_PlayerCoverage] = []
    for player_id, values in sorted(players.items()):
        colors = values["colors"]
        player_controls = values["controls"]
        phases = values["phases"]
        if not all(isinstance(item, Counter) for item in (colors, player_controls, phases)):
            raise TemporalFeatureReadinessError("readiness player counts are invalid")
        player_receipts.append(
            _PlayerCoverage(
                player_id=player_id,
                game_count=int(values["games"]),
                decision_count=int(values["decisions"]),
                elapsed_observed_count=int(values["observed"]),
                elapsed_missing_count=int(values["missing"]),
                complete_clock_triplet_count=int(values["complete"]),
                forced_decision_count=int(values["forced"]),
                color_game_counts=_count_tuple(colors),
                control_game_counts=_count_tuple(player_controls),
                phase_decision_counts=_count_tuple(phases),
            )
        )
    control_receipts: list[_ControlCoverage] = []
    for control_id, values in sorted(controls.items()):
        control_players = values["players"]
        colors = values["colors"]
        phases = values["phases"]
        if (
            not isinstance(control_players, set)
            or not isinstance(colors, Counter)
            or not isinstance(phases, Counter)
        ):
            raise TemporalFeatureReadinessError("readiness control counts are invalid")
        control_receipts.append(
            _ControlCoverage(
                normalized_control_id=control_id,
                game_count=int(values["games"]),
                player_count=len(control_players),
                decision_count=int(values["decisions"]),
                elapsed_observed_count=int(values["observed"]),
                elapsed_missing_count=int(values["missing"]),
                color_decision_counts=_count_tuple(colors),
                phase_decision_counts=_count_tuple(phases),
            )
        )
    pair_receipts = tuple(
        _PairCoverage(
            unordered_pair_id=semantic_id(
                "candidate-unordered-player-pair-v1",
                {"players": list(pair)},
            ),
            players=pair,
            game_count=count,
        )
        for pair, count in sorted(
            pairs.items(),
            key=lambda item: semantic_id(
                "candidate-unordered-player-pair-v1",
                {"players": list(item[0])},
            ),
        )
    )
    return (
        tuple(player_receipts),
        tuple(control_receipts),
        pair_receipts,
        _count_tuple(event_days),
    )


def _audit_from_verified_store(
    plan: TemporalEvidenceStorePlan,
    raw: bytes,
    *,
    policy: TemporalFeatureReadinessPolicy,
) -> TemporalFeatureReadinessAudit:
    if type(plan) is not TemporalEvidenceStorePlan:
        raise TemporalFeatureReadinessError("readiness requires an exact store plan")
    if type(policy) is not TemporalFeatureReadinessPolicy:
        raise TemporalFeatureReadinessError("readiness requires an exact policy")
    policy.__post_init__()
    plan.__post_init__()
    if plan.store_policy.policy_id != policy.source_store_policy_id:
        raise TemporalFeatureReadinessError("readiness/store policies disagree")
    games = _load_games(raw, plan, policy)
    if len(games) != plan.game_count:
        raise TemporalFeatureReadinessError("readiness game projection is incomplete")
    players, controls, pairs, event_days = _coverage_receipts(games)
    if len(players) > policy.maximum_players or len(controls) > policy.maximum_controls:
        raise TemporalFeatureReadinessError("readiness dimensions exceed policy")
    (
        retrospective_seen,
        retrospective_context_seen,
        operational_seen,
        operational_context_seen,
        retrospective_context_limit,
        operational_context_limit,
        retrospective_opponent_limit,
        operational_opponent_limit,
        windows,
    ) = _history_receipts(games, policy)
    blockers = {
        "dependence_policy_not_frozen",
        "effective_sample_size_not_estimated",
        "feature_transformations_not_frozen",
        "outcome_balance_unassessed",
        "player_relative_normalization_not_frozen",
        "sealed_holdout_partition_not_bound",
        "training_rows_not_constructed",
    }
    if operational_seen == 0:
        blockers.add("operational_evidence_unavailable")
    plan_content = plan._unchecked_content_mapping()
    return TemporalFeatureReadinessAudit(
        source_store_id=plan._store_id_value,
        source_store_plan_id=semantic_id(
            TEMPORAL_EVIDENCE_STORE_PLAN_VERSION,
            plan_content,
        ),
        source_store_sha256=plan.expected_file_sha256,
        source_store_bytes=plan.expected_file_bytes,
        policy=policy,
        lineage_count=plan.lineage_count,
        game_count=plan.game_count,
        decision_count=plan.decision_count,
        target_side_count=2 * plan.game_count,
        elapsed_observed_count=plan.elapsed_observed_count,
        elapsed_missing_count=plan.elapsed_missing_count,
        complete_clock_triplet_count=plan.complete_clock_triplet_count,
        chronology_start_utc=min(item.event_start_utc for item in games),
        chronology_end_utc=max(item.game_end_utc for item in games),
        retrospective_seen_prior_target_side_count=retrospective_seen,
        retrospective_same_control_color_prior_target_side_count=(
            retrospective_context_seen
        ),
        operational_seen_prior_target_side_count=operational_seen,
        operational_same_control_color_prior_target_side_count=(
            operational_context_seen
        ),
        retrospective_same_control_color_limit_target_side_count=(
            retrospective_context_limit
        ),
        operational_same_control_color_limit_target_side_count=(
            operational_context_limit
        ),
        retrospective_same_opponent_limit_target_side_count=(
            retrospective_opponent_limit
        ),
        operational_same_opponent_limit_target_side_count=(
            operational_opponent_limit
        ),
        player_coverages=players,
        control_coverages=controls,
        pair_coverages=pairs,
        event_day_game_counts=event_days,
        window_readiness=windows,
        largest_player_game_count=max(item.game_count for item in players),
        largest_pair_game_count=max(item.game_count for item in pairs),
        player_game_hhi_ppm=_ppm(
            sum(item.game_count * item.game_count for item in players),
            (2 * len(games)) ** 2,
        ),
        pair_game_hhi_ppm=_ppm(
            sum(item.game_count * item.game_count for item in pairs),
            len(games) ** 2,
        ),
        blockers=tuple(sorted(blockers)),
        source_store_plan=plan,
    )


def _preflight_plan(
    plan: TemporalEvidenceStorePlan,
    policy: TemporalFeatureReadinessPolicy,
) -> None:
    if type(plan) is not TemporalEvidenceStorePlan:
        raise TemporalFeatureReadinessError("readiness source plan must be exact typed")
    if type(policy) is not TemporalFeatureReadinessPolicy:
        raise TemporalFeatureReadinessError("readiness policy must be exact typed")
    policy.__post_init__()
    plan.__post_init__()
    if plan.game_count > policy.maximum_games:
        raise TemporalFeatureReadinessError(
            "readiness game bound fails before source replay"
        )
    if plan.decision_count > policy.maximum_decisions:
        raise TemporalFeatureReadinessError(
            "readiness decision bound fails before source replay"
        )


def _build_temporal_feature_readiness_audit(
    plan: TemporalEvidenceStorePlan,
    *,
    policy: TemporalFeatureReadinessPolicy,
) -> TemporalFeatureReadinessAudit:
    _preflight_plan(plan, policy)
    try:
        raw = render_temporal_evidence_store_bytes(plan)
    except TemporalEvidenceStoreError as exc:
        raise TemporalFeatureReadinessError(
            "readiness source-store replay failed"
        ) from exc
    return _audit_from_verified_store(plan, raw, policy=policy)


def build_temporal_feature_readiness_audit(
    plan: TemporalEvidenceStorePlan,
    *,
    policy: TemporalFeatureReadinessPolicy = DEFAULT_TEMPORAL_FEATURE_READINESS_POLICY,
) -> TemporalFeatureReadinessAudit:
    """Replay one typed store plan and audit strictly-prior feature readiness."""

    return _build_temporal_feature_readiness_audit(plan, policy=policy)


def build_cohort_temporal_feature_readiness_from_file(
    manifest_path: Path,
    work_directory: Path,
    *,
    store_policy: TemporalEvidenceStorePolicy = DEFAULT_TEMPORAL_EVIDENCE_STORE_POLICY,
    policy: TemporalFeatureReadinessPolicy = DEFAULT_TEMPORAL_FEATURE_READINESS_POLICY,
) -> TemporalFeatureReadinessAudit:
    """Perform one source/store replay without publishing a store or audit file."""

    if type(policy) is not TemporalFeatureReadinessPolicy:
        raise TemporalFeatureReadinessError("readiness policy must be exact typed")
    policy.__post_init__()
    if type(store_policy) is not TemporalEvidenceStorePolicy:
        raise TemporalFeatureReadinessError("readiness store policy must be exact typed")
    if store_policy.policy_id != policy.source_store_policy_id:
        raise TemporalFeatureReadinessError("readiness/store policies disagree")
    try:
        plan, raw = _build_store_plan_and_bytes(
            manifest_path,
            work_directory,
            policy=store_policy,
        )
    except TemporalEvidenceStoreError as exc:
        raise TemporalFeatureReadinessError(
            "readiness source-store build failed"
        ) from exc
    _preflight_plan(plan, policy)
    return _audit_from_verified_store(plan, raw, policy=policy)


def _build_cohort_temporal_feature_readiness_projection_from_file(
    manifest_path: Path,
    work_directory: Path,
    *,
    policy: TemporalFeatureReadinessPolicy = DEFAULT_TEMPORAL_FEATURE_READINESS_POLICY,
) -> dict[str, object]:
    """Private one-build CLI projection; accepts no caller-supplied audit DTO."""

    audit = build_cohort_temporal_feature_readiness_from_file(
        manifest_path,
        work_directory,
        policy=policy,
    )
    content = audit._unchecked_content_mapping()
    return {
        "audit_id": semantic_id(TEMPORAL_FEATURE_READINESS_AUDIT_VERSION, content),
        **content,
    }


def render_temporal_feature_readiness_bytes(
    audit: TemporalFeatureReadinessAudit,
) -> bytes:
    """Render canonical JSON only after complete source/store replay."""

    if type(audit) is not TemporalFeatureReadinessAudit:
        raise TemporalFeatureReadinessError("readiness render requires exact typed audit")
    try:
        content = audit._validated_content_mapping()
        payload = {
            "audit_id": semantic_id(TEMPORAL_FEATURE_READINESS_AUDIT_VERSION, content),
            **content,
        }
        raw = (canonical_json(payload) + "\n").encode("utf-8")
    except TemporalFeatureReadinessError:
        raise
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise TemporalFeatureReadinessError(
            "readiness render object is structurally invalid"
        ) from exc
    if not 1 <= len(raw) <= MAX_READINESS_BYTES:
        raise TemporalFeatureReadinessError("readiness canonical bytes exceed bounds")
    return raw


def validate_temporal_feature_readiness_bytes(
    raw: bytes,
    audit: TemporalFeatureReadinessAudit,
) -> None:
    """Require exact canonical bytes from the authenticated typed audit."""

    if not isinstance(raw, bytes) or not 1 <= len(raw) <= MAX_READINESS_BYTES:
        raise TemporalFeatureReadinessError("readiness bytes are invalid")
    expected = render_temporal_feature_readiness_bytes(audit)
    if raw != expected:
        raise TemporalFeatureReadinessError(
            "readiness bytes differ from complete source-store replay"
        )


def validate_temporal_feature_readiness_audit(
    audit: TemporalFeatureReadinessAudit,
) -> None:
    if type(audit) is not TemporalFeatureReadinessAudit:
        raise TemporalFeatureReadinessError("readiness validation requires exact typed audit")
    audit._validated_content_mapping()


__all__ = [
    "DEFAULT_TEMPORAL_FEATURE_READINESS_POLICY",
    "TEMPORAL_FEATURE_READINESS_AUDIT_VERSION",
    "TEMPORAL_FEATURE_READINESS_POLICY_VERSION",
    "TemporalFeatureReadinessAudit",
    "TemporalFeatureReadinessError",
    "TemporalFeatureReadinessPolicy",
    "build_cohort_temporal_feature_readiness_from_file",
    "build_temporal_feature_readiness_audit",
    "render_temporal_feature_readiness_bytes",
    "validate_temporal_feature_readiness_audit",
    "validate_temporal_feature_readiness_bytes",
]
