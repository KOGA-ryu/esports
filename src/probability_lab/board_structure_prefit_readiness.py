"""Outcome-blind structural gate before BoardStructure feature design.

The gate freezes dependence and future uncertainty choices, then evaluates an
already-built chronological split diagnostic against explicit structural
thresholds.  It does not estimate uncertainty, effective sample size, power,
or predictive value and can never authorize fitting by itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from probability_lab import board_structure_split_readiness as split_readiness
from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.cohort_source_universe_v2 import CohortSourceChunkPlanV2
from probability_lab.domain import DomainValidationError


BOARD_STRUCTURE_PREFIT_POLICY_VERSION = (
    "chess-board-structure-prefit-policy-v1"
)
BOARD_STRUCTURE_PREFIT_DISPLAY_SCHEMA = (
    "chess-board-structure-prefit-readiness-display-v1"
)
PPM = 1_000_000


class BoardStructurePrefitReadinessError(DomainValidationError):
    """The pre-fit policy or structural diagnostic is inconsistent."""


def _exact_int(
    value: object,
    label: str,
    *,
    minimum: int,
    maximum: int,
) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise BoardStructurePrefitReadinessError(f"{label} is invalid")
    return value


def _share_ppm(numerator: int, denominator: int) -> int:
    if denominator <= 0 or not 0 <= numerator <= denominator:
        raise BoardStructurePrefitReadinessError("share inputs are invalid")
    return (numerator * PPM + denominator // 2) // denominator


@dataclass(frozen=True, slots=True)
class BoardStructurePrefitPolicy:
    """Explicit planning thresholds and unexecuted uncertainty methods."""

    minimum_development_game_count: int = 1_000
    minimum_evaluation_game_count: int = 250
    minimum_development_distinct_player_count: int = 32
    minimum_evaluation_distinct_player_count: int = 32
    minimum_development_distinct_pair_count: int = 40
    minimum_evaluation_distinct_pair_count: int = 40
    minimum_development_utc_day_count: int = 8
    minimum_evaluation_utc_day_count: int = 8
    maximum_complete_player_game_share_ppm: int = 500_000
    maximum_development_player_game_share_ppm: int = 500_000
    maximum_development_pair_game_share_ppm: int = 100_000
    maximum_evaluation_player_game_share_ppm: int = 500_000
    maximum_evaluation_pair_game_share_ppm: int = 100_000
    minimum_evaluation_seen_player_game_share_ppm: int = 500_000
    minimum_evaluation_both_players_seen_game_share_ppm: int = 400_000
    minimum_evaluation_seen_pair_game_share_ppm: int = 100_000
    minimum_evaluation_retrospective_any_history_share_ppm: int = 500_000
    minimum_evaluation_retrospective_complete_history_share_ppm: int = 400_000
    minimum_evaluation_operational_any_history_share_ppm: int = 400_000
    minimum_evaluation_operational_complete_history_share_ppm: int = 200_000
    required_history_window_size: int = 10
    bootstrap_block_days: tuple[int, ...] = (1, 3, 7)
    bootstrap_replicates: int = 10_000
    primary_uncertainty_method: str = (
        "dyadic-cluster-robust-loss-difference-v1"
    )
    sensitivity_method: str = "paired-utc-day-block-bootstrap-v1"
    small_cluster_policy: str = "block-inferential-claims-v1"
    contract_version: str = BOARD_STRUCTURE_PREFIT_POLICY_VERSION

    def __post_init__(self) -> None:
        if (
            type(self.contract_version) is not str
            or self.contract_version != BOARD_STRUCTURE_PREFIT_POLICY_VERSION
        ):
            raise BoardStructurePrefitReadinessError(
                "pre-fit policy version is unsupported"
            )
        for name in (
            "minimum_development_game_count",
            "minimum_evaluation_game_count",
            "minimum_development_distinct_player_count",
            "minimum_evaluation_distinct_player_count",
            "minimum_development_distinct_pair_count",
            "minimum_evaluation_distinct_pair_count",
            "minimum_development_utc_day_count",
            "minimum_evaluation_utc_day_count",
        ):
            _exact_int(getattr(self, name), name, minimum=1, maximum=100_000)
        for name in (
            "minimum_evaluation_seen_player_game_share_ppm",
            "minimum_evaluation_both_players_seen_game_share_ppm",
            "minimum_evaluation_seen_pair_game_share_ppm",
            "minimum_evaluation_retrospective_any_history_share_ppm",
            "minimum_evaluation_retrospective_complete_history_share_ppm",
            "minimum_evaluation_operational_any_history_share_ppm",
            "minimum_evaluation_operational_complete_history_share_ppm",
        ):
            _exact_int(getattr(self, name), name, minimum=0, maximum=PPM)
        for name in (
            "maximum_complete_player_game_share_ppm",
            "maximum_development_player_game_share_ppm",
            "maximum_development_pair_game_share_ppm",
            "maximum_evaluation_player_game_share_ppm",
            "maximum_evaluation_pair_game_share_ppm",
        ):
            _exact_int(getattr(self, name), name, minimum=1, maximum=PPM)
        _exact_int(
            self.required_history_window_size,
            "required_history_window_size",
            minimum=1,
            maximum=10_000,
        )
        if self.required_history_window_size != 10:
            raise BoardStructurePrefitReadinessError(
                "pre-fit policy requires the frozen 10-game history window"
            )
        if (
            type(self.bootstrap_block_days) is not tuple
            or not self.bootstrap_block_days
            or any(
                type(item) is not int or not 1 <= item <= 366
                for item in self.bootstrap_block_days
            )
            or self.bootstrap_block_days
            != tuple(sorted(set(self.bootstrap_block_days)))
            or max(self.bootstrap_block_days)
            >= self.minimum_evaluation_utc_day_count
        ):
            raise BoardStructurePrefitReadinessError(
                "bootstrap block days are invalid for the evaluation-day minimum"
            )
        _exact_int(
            self.bootstrap_replicates,
            "bootstrap_replicates",
            minimum=1_000,
            maximum=100_000,
        )
        for value, expected, label in (
            (
                self.primary_uncertainty_method,
                "dyadic-cluster-robust-loss-difference-v1",
                "primary uncertainty method",
            ),
            (
                self.sensitivity_method,
                "paired-utc-day-block-bootstrap-v1",
                "sensitivity method",
            ),
            (
                self.small_cluster_policy,
                "block-inferential-claims-v1",
                "small-cluster policy",
            ),
        ):
            if type(value) is not str or value != expected:
                raise BoardStructurePrefitReadinessError(f"{label} is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "bootstrap_block_days": list(self.bootstrap_block_days),
            "bootstrap_replicates": self.bootstrap_replicates,
            "contract_version": self.contract_version,
            "effective_sample_size_method": "not-estimated-before-fitted-statistic-v1",
            "maximum_complete_player_game_share_ppm": (
                self.maximum_complete_player_game_share_ppm
            ),
            "maximum_development_pair_game_share_ppm": (
                self.maximum_development_pair_game_share_ppm
            ),
            "maximum_development_player_game_share_ppm": (
                self.maximum_development_player_game_share_ppm
            ),
            "maximum_evaluation_pair_game_share_ppm": (
                self.maximum_evaluation_pair_game_share_ppm
            ),
            "maximum_evaluation_player_game_share_ppm": (
                self.maximum_evaluation_player_game_share_ppm
            ),
            "minimum_development_distinct_pair_count": (
                self.minimum_development_distinct_pair_count
            ),
            "minimum_development_distinct_player_count": (
                self.minimum_development_distinct_player_count
            ),
            "minimum_development_game_count": self.minimum_development_game_count,
            "minimum_development_utc_day_count": (
                self.minimum_development_utc_day_count
            ),
            "minimum_evaluation_both_players_seen_game_share_ppm": (
                self.minimum_evaluation_both_players_seen_game_share_ppm
            ),
            "minimum_evaluation_distinct_pair_count": (
                self.minimum_evaluation_distinct_pair_count
            ),
            "minimum_evaluation_distinct_player_count": (
                self.minimum_evaluation_distinct_player_count
            ),
            "minimum_evaluation_game_count": self.minimum_evaluation_game_count,
            "minimum_evaluation_operational_any_history_share_ppm": (
                self.minimum_evaluation_operational_any_history_share_ppm
            ),
            "minimum_evaluation_operational_complete_history_share_ppm": (
                self.minimum_evaluation_operational_complete_history_share_ppm
            ),
            "minimum_evaluation_retrospective_any_history_share_ppm": (
                self.minimum_evaluation_retrospective_any_history_share_ppm
            ),
            "minimum_evaluation_retrospective_complete_history_share_ppm": (
                self.minimum_evaluation_retrospective_complete_history_share_ppm
            ),
            "minimum_evaluation_seen_pair_game_share_ppm": (
                self.minimum_evaluation_seen_pair_game_share_ppm
            ),
            "minimum_evaluation_seen_player_game_share_ppm": (
                self.minimum_evaluation_seen_player_game_share_ppm
            ),
            "minimum_evaluation_utc_day_count": self.minimum_evaluation_utc_day_count,
            "observation_unit": "stable-source-game",
            "player_cluster_membership": ["white_player_id", "black_player_id"],
            "primary_uncertainty_method": self.primary_uncertainty_method,
            "raw_n_is_effective_n": False,
            "required_history_window_size": self.required_history_window_size,
            "sensitivity_method": self.sensitivity_method,
            "small_cluster_policy": self.small_cluster_policy,
            "stopping_rule": "fixed-window-no-outcome-dependent-extension-v1",
            "time_block": "utc-event-day",
            "influence_checks": [
                "leave-one-player-out-v1",
                "leave-one-unordered-pair-out-v1",
            ],
        }

    @property
    def policy_id(self) -> str:
        self.__post_init__()
        return semantic_id(self.contract_version, self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        content = self._content_mapping()
        return {"policy_id": self.policy_id, **content}


DEFAULT_BOARD_STRUCTURE_PREFIT_POLICY = BoardStructurePrefitPolicy()
DEFAULT_BOARD_STRUCTURE_PREFIT_SPLIT_POLICY = (
    split_readiness.BoardStructureSplitDiagnosticPolicy(
        evaluation_utc_day_count=8,
        embargo_utc_day_count=1,
        history_window_size=10,
    )
)


@dataclass(frozen=True, slots=True)
class StructuralThresholdCheck:
    check_code: str
    scope: str
    comparison: str
    observed_value: int
    threshold_value: int
    passed: bool

    def to_mapping(self) -> dict[str, object]:
        return {
            "check_code": self.check_code,
            "comparison": self.comparison,
            "observed_value": self.observed_value,
            "passed": self.passed,
            "scope": self.scope,
            "threshold_value": self.threshold_value,
        }


@dataclass(frozen=True, slots=True)
class BoardStructurePrefitReadiness:
    policy: BoardStructurePrefitPolicy
    split_readiness: split_readiness.BoardStructureSplitReadinessSummary
    threshold_checks: tuple[StructuralThresholdCheck, ...]
    failed_threshold_codes: tuple[str, ...]
    blockers: tuple[str, ...]
    structural_threshold_status: str
    recommended_next_action: str

    def to_mapping(self) -> dict[str, object]:
        return {
            "blockers": list(self.blockers),
            "claim_boundary": {
                "dependence_and_uncertainty_policy_declared": True,
                "dependence_or_uncertainty_estimator_executed": False,
                "effective_sample_size_estimated": False,
                "feature_qualification_or_transformation": False,
                "fit_probability_or_score": False,
                "outcome_or_rating_used": False,
                "policy_external_timestamp_attested": False,
                "raw_n_is_effective_n": False,
                "sealed_holdout_bound": False,
                "structural_thresholds_are_power_or_significance_claims": False,
            },
            "display_schema": BOARD_STRUCTURE_PREFIT_DISPLAY_SCHEMA,
            "failed_threshold_codes": list(self.failed_threshold_codes),
            "fit_authorized": False,
            "policy": self.policy.to_mapping(),
            "recommended_next_action": self.recommended_next_action,
            "split_readiness": self.split_readiness.to_mapping(),
            "structural_threshold_status": self.structural_threshold_status,
            "threshold_checks": [item.to_mapping() for item in self.threshold_checks],
        }


def _check(
    code: str,
    scope: str,
    comparison: str,
    observed: int,
    threshold: int,
) -> StructuralThresholdCheck:
    if comparison == "at_least":
        passed = observed >= threshold
    elif comparison == "at_most":
        passed = observed <= threshold
    else:
        raise BoardStructurePrefitReadinessError(
            "threshold comparison is unsupported"
        )
    return StructuralThresholdCheck(
        check_code=code,
        scope=scope,
        comparison=comparison,
        observed_value=observed,
        threshold_value=threshold,
        passed=passed,
    )


def _validate_split_summary(
    value: split_readiness.BoardStructureSplitReadinessSummary,
    policy: BoardStructurePrefitPolicy,
) -> None:
    if type(value) is not split_readiness.BoardStructureSplitReadinessSummary:
        raise BoardStructurePrefitReadinessError(
            "pre-fit evaluation requires an exact split-readiness summary"
        )
    try:
        split = value.split_diagnostic
        complete = value.complete_population
        development = split.development_population
        embargo = split.embargo_population
        evaluation = split.evaluation_population
        if (
            split.diagnostic_status
            != "structural-diagnostic-only-not-fit-authorized"
            or split.policy.history_window_size != policy.required_history_window_size
            or complete.game_count
            != development.game_count + embargo.game_count + evaluation.game_count
            or complete.player_game_count != 2 * complete.game_count
            or development.player_game_count != 2 * development.game_count
            or evaluation.player_game_count != 2 * evaluation.game_count
            or len(split.development_utc_days)
            != development.utc_day_concentration.distinct_cluster_count
            or len(split.evaluation_utc_days)
            != evaluation.utc_day_concentration.distinct_cluster_count
            or split.evaluation_retrospective_history.target_player_game_count
            != evaluation.player_game_count
            or split.evaluation_operational_history.target_player_game_count
            != evaluation.player_game_count
            or len(split.metric_readiness) != 39
        ):
            raise BoardStructurePrefitReadinessError(
                "split-readiness summary does not conserve"
            )
        for share in (
            complete.largest_player_game_share_ppm,
            development.largest_player_game_share_ppm,
            development.pair_concentration.largest_cluster_share_ppm,
            evaluation.largest_player_game_share_ppm,
            evaluation.pair_concentration.largest_cluster_share_ppm,
        ):
            if type(share) is not int or not 0 <= share <= PPM:
                raise BoardStructurePrefitReadinessError(
                    "split concentration share is invalid"
                )
        overlap = split.overlap
        if (
            overlap.evaluation_player_game_seen_in_development_share_ppm
            != _share_ppm(
                overlap.evaluation_player_game_seen_in_development_count,
                evaluation.player_game_count,
            )
            or overlap.evaluation_game_both_players_seen_in_development_share_ppm
            != _share_ppm(
                overlap.evaluation_game_both_players_seen_in_development_count,
                evaluation.game_count,
            )
            or overlap.evaluation_game_pair_seen_in_development_share_ppm
            != _share_ppm(
                overlap.evaluation_game_pair_seen_in_development_count,
                evaluation.game_count,
            )
        ):
            raise BoardStructurePrefitReadinessError(
                "split overlap shares do not conserve"
            )
    except BoardStructurePrefitReadinessError:
        raise
    except (AttributeError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise BoardStructurePrefitReadinessError(
            "split-readiness summary is structurally invalid"
        ) from exc


def evaluate_board_structure_prefit_readiness(
    value: split_readiness.BoardStructureSplitReadinessSummary,
    *,
    policy: BoardStructurePrefitPolicy = DEFAULT_BOARD_STRUCTURE_PREFIT_POLICY,
) -> BoardStructurePrefitReadiness:
    """Apply the frozen structural policy without outcomes or model fitting."""

    if type(policy) is not BoardStructurePrefitPolicy:
        raise BoardStructurePrefitReadinessError("pre-fit policy type is invalid")
    policy.__post_init__()
    _validate_split_summary(value, policy)
    split = value.split_diagnostic
    complete = value.complete_population
    development = split.development_population
    evaluation = split.evaluation_population
    overlap = split.overlap
    retrospective = split.evaluation_retrospective_history
    operational = split.evaluation_operational_history

    checks = (
        _check(
            "development_game_count_below_policy",
            "development",
            "at_least",
            development.game_count,
            policy.minimum_development_game_count,
        ),
        _check(
            "evaluation_game_count_below_policy",
            "evaluation",
            "at_least",
            evaluation.game_count,
            policy.minimum_evaluation_game_count,
        ),
        _check(
            "development_distinct_player_count_below_policy",
            "development",
            "at_least",
            development.player_concentration.distinct_cluster_count,
            policy.minimum_development_distinct_player_count,
        ),
        _check(
            "evaluation_distinct_player_count_below_policy",
            "evaluation",
            "at_least",
            evaluation.player_concentration.distinct_cluster_count,
            policy.minimum_evaluation_distinct_player_count,
        ),
        _check(
            "development_distinct_pair_count_below_policy",
            "development",
            "at_least",
            development.pair_concentration.distinct_cluster_count,
            policy.minimum_development_distinct_pair_count,
        ),
        _check(
            "evaluation_distinct_pair_count_below_policy",
            "evaluation",
            "at_least",
            evaluation.pair_concentration.distinct_cluster_count,
            policy.minimum_evaluation_distinct_pair_count,
        ),
        _check(
            "development_utc_day_count_below_policy",
            "development",
            "at_least",
            len(split.development_utc_days),
            policy.minimum_development_utc_day_count,
        ),
        _check(
            "evaluation_utc_day_count_below_policy",
            "evaluation",
            "at_least",
            len(split.evaluation_utc_days),
            policy.minimum_evaluation_utc_day_count,
        ),
        _check(
            "complete_player_game_share_exceeds_policy",
            "complete",
            "at_most",
            complete.largest_player_game_share_ppm,
            policy.maximum_complete_player_game_share_ppm,
        ),
        _check(
            "development_player_game_share_exceeds_policy",
            "development",
            "at_most",
            development.largest_player_game_share_ppm,
            policy.maximum_development_player_game_share_ppm,
        ),
        _check(
            "development_pair_game_share_exceeds_policy",
            "development",
            "at_most",
            development.pair_concentration.largest_cluster_share_ppm,
            policy.maximum_development_pair_game_share_ppm,
        ),
        _check(
            "evaluation_player_game_share_exceeds_policy",
            "evaluation",
            "at_most",
            evaluation.largest_player_game_share_ppm,
            policy.maximum_evaluation_player_game_share_ppm,
        ),
        _check(
            "evaluation_pair_game_share_exceeds_policy",
            "evaluation",
            "at_most",
            evaluation.pair_concentration.largest_cluster_share_ppm,
            policy.maximum_evaluation_pair_game_share_ppm,
        ),
        _check(
            "evaluation_seen_player_game_share_below_policy",
            "evaluation_overlap",
            "at_least",
            overlap.evaluation_player_game_seen_in_development_share_ppm or 0,
            policy.minimum_evaluation_seen_player_game_share_ppm,
        ),
        _check(
            "evaluation_both_players_seen_game_share_below_policy",
            "evaluation_overlap",
            "at_least",
            overlap.evaluation_game_both_players_seen_in_development_share_ppm or 0,
            policy.minimum_evaluation_both_players_seen_game_share_ppm,
        ),
        _check(
            "evaluation_seen_pair_game_share_below_policy",
            "evaluation_overlap",
            "at_least",
            overlap.evaluation_game_pair_seen_in_development_share_ppm or 0,
            policy.minimum_evaluation_seen_pair_game_share_ppm,
        ),
        _check(
            "evaluation_retrospective_any_history_share_below_policy",
            "evaluation_retrospective_history",
            "at_least",
            _share_ppm(
                retrospective.any_history_target_player_game_count,
                retrospective.target_player_game_count,
            ),
            policy.minimum_evaluation_retrospective_any_history_share_ppm,
        ),
        _check(
            "evaluation_retrospective_complete_history_share_below_policy",
            "evaluation_retrospective_history",
            "at_least",
            _share_ppm(
                retrospective.complete_window_target_player_game_count,
                retrospective.target_player_game_count,
            ),
            policy.minimum_evaluation_retrospective_complete_history_share_ppm,
        ),
        _check(
            "evaluation_operational_any_history_share_below_policy",
            "evaluation_operational_history",
            "at_least",
            _share_ppm(
                operational.any_history_target_player_game_count,
                operational.target_player_game_count,
            ),
            policy.minimum_evaluation_operational_any_history_share_ppm,
        ),
        _check(
            "evaluation_operational_complete_history_share_below_policy",
            "evaluation_operational_history",
            "at_least",
            _share_ppm(
                operational.complete_window_target_player_game_count,
                operational.target_player_game_count,
            ),
            policy.minimum_evaluation_operational_complete_history_share_ppm,
        ),
    )
    failed = tuple(item.check_code for item in checks if not item.passed)
    blockers = tuple(
        sorted(
            {
                *failed,
                "effective_sample_size_not_estimated",
                "feature_transformations_not_frozen",
                "sealed_holdout_partition_not_bound",
                "uncertainty_methods_declared_not_executed",
            }
        )
    )
    if failed:
        status = "blocked-structural-thresholds-not-met"
        if any("utc_day_count" in item for item in failed):
            required_days = (
                policy.minimum_development_utc_day_count
                + policy.minimum_evaluation_utc_day_count
                + len(split.embargo_utc_days)
            )
            if complete.utc_day_concentration.distinct_cluster_count >= required_days:
                next_action = (
                    "rebuild-outcome-blind-split-with-policy-compatible-day-windows-v1"
                )
            else:
                next_action = "expand-outcome-blind-source-chronology-v1"
        else:
            next_action = "expand-outcome-blind-player-pair-history-coverage-v1"
    else:
        status = "structural-thresholds-met-not-fit-authorized"
        next_action = "design-development-only-feature-transformations-v1"
    return BoardStructurePrefitReadiness(
        policy=policy,
        split_readiness=value,
        threshold_checks=checks,
        failed_threshold_codes=failed,
        blockers=blockers,
        structural_threshold_status=status,
        recommended_next_action=next_action,
    )


def build_board_structure_prefit_readiness_from_file(
    manifest_path: Path,
    *,
    source_plan: CohortSourceChunkPlanV2,
    split_policy: split_readiness.BoardStructureSplitDiagnosticPolicy = (
        DEFAULT_BOARD_STRUCTURE_PREFIT_SPLIT_POLICY
    ),
    policy: BoardStructurePrefitPolicy = DEFAULT_BOARD_STRUCTURE_PREFIT_POLICY,
) -> BoardStructurePrefitReadiness:
    """Replay the complete corpus once and evaluate the structural policy."""

    try:
        summary = split_readiness.build_board_structure_split_readiness_from_file(
            manifest_path,
            source_plan=source_plan,
            policy=split_policy,
        )
        return evaluate_board_structure_prefit_readiness(summary, policy=policy)
    except BoardStructurePrefitReadinessError:
        raise
    except (AttributeError, DomainValidationError, OSError, TypeError, ValueError) as exc:
        raise BoardStructurePrefitReadinessError(
            "BoardStructure pre-fit readiness build failed"
        ) from exc


def render_board_structure_prefit_readiness_for_display(
    value: BoardStructurePrefitReadiness,
) -> str:
    if type(value) is not BoardStructurePrefitReadiness:
        raise BoardStructurePrefitReadinessError(
            "pre-fit readiness value is invalid"
        )
    return canonical_json(value.to_mapping()) + "\n"


__all__ = [
    "BOARD_STRUCTURE_PREFIT_DISPLAY_SCHEMA",
    "BOARD_STRUCTURE_PREFIT_POLICY_VERSION",
    "BoardStructurePrefitPolicy",
    "BoardStructurePrefitReadiness",
    "BoardStructurePrefitReadinessError",
    "DEFAULT_BOARD_STRUCTURE_PREFIT_POLICY",
    "DEFAULT_BOARD_STRUCTURE_PREFIT_SPLIT_POLICY",
    "StructuralThresholdCheck",
    "build_board_structure_prefit_readiness_from_file",
    "evaluate_board_structure_prefit_readiness",
    "render_board_structure_prefit_readiness_for_display",
]
