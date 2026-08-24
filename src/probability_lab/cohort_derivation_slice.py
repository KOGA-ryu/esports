"""One-unit deterministic derivation over an authenticated cohort work plan.

The public plan is replay-safe and dry-run by default.  Explicit execution may
write only the selected analysis clone through the existing append-only
``run_analysis_pipeline`` boundary.  It returns a freshly replayed current work
plan, not a durable historical writer receipt.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Final, Mapping

from probability_lab.analysis_pipeline import (
    AnalysisPipelineResult,
    run_analysis_pipeline,
)
from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.candidate_expansion_source_binding import (
    CandidateExpansionSourceBindingPolicy,
)
from probability_lab.cohort import CohortManifest
from probability_lab.cohort_analysis_work_plan import (
    DEFAULT_COHORT_ANALYSIS_WORK_POLICY,
    CohortAnalysisWorkPlan,
    CohortAnalysisWorkPolicy,
    CohortDerivationRunAudit,
    CohortPlayerAnalysisWork,
    _build_cohort_analysis_work_plan_from_validated_production,
    build_cohort_analysis_work_plan_from_frozen_inputs,
    validate_cohort_analysis_work_plan,
)
from probability_lab.cohort_performance_slices import (
    CohortPerformanceSliceError,
    _slice_workspace_binding,
    _snapshot_cohort_analysis_store_origins_unchecked,
)
from probability_lab.domain import DomainValidationError
from probability_lab.move_vocabulary import DEFAULT_MOVE_VOCABULARY
from probability_lab.opening_classification import load_bundled_lichess_openings
from probability_lab.performance import MAX_PERFORMANCE_BATCH_GAMES
from probability_lab.performance_replay import (
    MAX_REPLAY_GAMES,
    MAX_REPLAY_POSITIONS,
    MAX_REPLAY_RUN_IDS,
    PerformanceReplayBounds,
)


COHORT_DERIVATION_SLICE_POLICY_VERSION: Final = (
    "chess-cohort-derivation-slice-policy-v2"
)
COHORT_DERIVATION_SLICE_PLAN_VERSION: Final = (
    "chess-cohort-derivation-slice-plan-v2"
)
MAX_COHORT_DERIVATION_SLICE_BYTES: Final = 2 * 1024 * 1024
DEFAULT_MAX_DERIVATION_RUNS_PER_SLICE: Final = 4
DEFAULT_MAX_DERIVATION_GAMES_PER_SLICE: Final = MAX_PERFORMANCE_BATCH_GAMES * 2
DEFAULT_MAX_DERIVATION_POSITIONS_PER_SLICE: Final = 20_000


class CohortDerivationSliceError(DomainValidationError):
    """One derivation slice cannot prove its exact read/write boundary."""


def _text(value: object, name: str, *, maximum: int = 512) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or len(value.encode("utf-8")) > maximum
    ):
        raise CohortDerivationSliceError(f"{name} is invalid")
    return value


def _canonical_ids(value: object, name: str, *, maximum: int) -> tuple[str, ...]:
    if type(value) is not tuple or len(value) > maximum:
        raise CohortDerivationSliceError(f"{name} exceeds its bound")
    rows = tuple(_text(item, f"{name} item") for item in value)
    if rows != tuple(sorted(set(rows))):
        raise CohortDerivationSliceError(f"{name} is not canonical and unique")
    return rows


def _ordered_unique_ids(
    value: object,
    name: str,
    *,
    maximum: int,
) -> tuple[str, ...]:
    if type(value) is not tuple or len(value) > maximum:
        raise CohortDerivationSliceError(f"{name} exceeds its bound")
    rows = tuple(_text(item, f"{name} item") for item in value)
    if len(rows) != len(set(rows)):
        raise CohortDerivationSliceError(f"{name} contains duplicates")
    return rows


@dataclass(frozen=True, slots=True)
class CohortDerivationSlicePolicy:
    """Exact selector and whole-run execution bounds for one ranked player."""

    exact_username: str | None = None
    max_runs_per_invocation: int = DEFAULT_MAX_DERIVATION_RUNS_PER_SLICE
    max_games_per_invocation: int = DEFAULT_MAX_DERIVATION_GAMES_PER_SLICE
    max_positions_per_invocation: int = DEFAULT_MAX_DERIVATION_POSITIONS_PER_SLICE
    max_plan_bytes: int = MAX_COHORT_DERIVATION_SLICE_BYTES
    contract_version: str = COHORT_DERIVATION_SLICE_POLICY_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != COHORT_DERIVATION_SLICE_POLICY_VERSION:
            raise CohortDerivationSliceError("derivation slice policy is unsupported")
        if self.exact_username is not None and (
            _text(self.exact_username, "exact derivation username", maximum=128)
            != self.exact_username.casefold()
            or any(item.isspace() for item in self.exact_username)
        ):
            raise CohortDerivationSliceError(
                "exact derivation username is not canonical"
            )
        for value, name, maximum in (
            (
                self.max_runs_per_invocation,
                "derivation run cap",
                MAX_REPLAY_RUN_IDS,
            ),
            (
                self.max_games_per_invocation,
                "derivation game cap",
                MAX_REPLAY_GAMES,
            ),
            (
                self.max_positions_per_invocation,
                "derivation position cap",
                MAX_REPLAY_POSITIONS,
            ),
        ):
            if type(value) is not int or not 1 <= value <= maximum:
                raise CohortDerivationSliceError(f"{name} is invalid")
        if (
            type(self.max_plan_bytes) is not int
            or not 64 * 1024
            <= self.max_plan_bytes
            <= MAX_COHORT_DERIVATION_SLICE_BYTES
        ):
            raise CohortDerivationSliceError(
                "derivation slice byte bound is invalid"
            )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "automatic_execution": False,
            "contract_version": self.contract_version,
            "execution_unit": "bounded-prefix-of-whole-persisted-runs-v1",
            "exact_username": self.exact_username,
            "max_games_per_invocation": self.max_games_per_invocation,
            "max_plan_bytes": self.max_plan_bytes,
            "max_positions_per_invocation": self.max_positions_per_invocation,
            "max_runs_per_invocation": self.max_runs_per_invocation,
            "selection_order": (
                "existing-player-rank-then-bundle-offset-run-id-v2"
            ),
            "unit_count": 1,
        }

    @property
    def policy_id(self) -> str:
        try:
            self.__post_init__()
        except CohortDerivationSliceError:
            raise
        except (AttributeError, TypeError, ValueError) as exc:
            raise CohortDerivationSliceError(
                "derivation slice policy is structurally invalid"
            ) from exc
        return semantic_id(self.contract_version, self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {"policy_id": self.policy_id, **self._content_mapping()}


DEFAULT_COHORT_DERIVATION_SLICE_POLICY: Final = CohortDerivationSlicePolicy()


@dataclass(frozen=True, slots=True)
class CohortDerivationPermissions:
    """Separate authority for append-only move/classification writes."""

    allow_derived_writes: bool = False

    def __post_init__(self) -> None:
        if type(self.allow_derived_writes) is not bool:
            raise CohortDerivationSliceError(
                "derived-write permission is invalid"
            )


def _player_work_id(player: CohortPlayerAnalysisWork) -> str:
    player.__post_init__()
    return semantic_id("chess-cohort-player-analysis-work-v1", player._mapping())


def _selected_players(
    work_plan: CohortAnalysisWorkPlan,
) -> tuple[CohortPlayerAnalysisWork, ...]:
    selected = tuple(
        sorted(
            (
                item
                for item in work_plan.players
                if item.selection_status == "selected-derivation"
            ),
            key=lambda item: item.selection_rank or 0,
        )
    )
    if selected and tuple(item.selection_rank for item in selected) != tuple(
        range(1, len(selected) + 1)
    ):
        raise CohortDerivationSliceError(
            "work plan selected derivation ranks are not contiguous"
        )
    return selected


def _choose_player(
    work_plan: CohortAnalysisWorkPlan,
    policy: CohortDerivationSlicePolicy,
) -> CohortPlayerAnalysisWork | None:
    selected = _selected_players(work_plan)
    if policy.exact_username is None:
        return selected[0] if selected else None
    matching = tuple(
        item for item in selected if item.username == policy.exact_username
    )
    if len(matching) != 1:
        raise CohortDerivationSliceError(
            "exact username is not one selected derivation unit"
        )
    return matching[0]


def _required_run_audits(
    player: CohortPlayerAnalysisWork,
) -> tuple[CohortDerivationRunAudit, ...]:
    return tuple(
        sorted(
            (
                item
                for item in player.run_audits
                if item.status == "derivation-required"
            ),
            key=lambda item: (
                item.bundle_id,
                item.requested_game_offset,
                item.run_id,
            ),
        )
    )


@dataclass(frozen=True, slots=True)
class _DerivationRunPrefix:
    run_ids: tuple[str, ...]
    game_ids: tuple[str, ...]
    position_count: int
    transition_count: int
    remaining_run_count: int
    remaining_game_count: int


def _bounded_run_prefix(
    player: CohortPlayerAnalysisWork,
    policy: CohortDerivationSlicePolicy,
) -> _DerivationRunPrefix:
    required = _required_run_audits(player)
    selected: list[CohortDerivationRunAudit] = []
    game_count = 0
    position_count = 0
    for audit in required:
        next_game_count = game_count + len(audit.source_game_ids)
        next_position_count = position_count + audit.position_count
        if (
            len(selected) + 1 > policy.max_runs_per_invocation
            or next_game_count > policy.max_games_per_invocation
            or next_position_count > policy.max_positions_per_invocation
        ):
            break
        selected.append(audit)
        game_count = next_game_count
        position_count = next_position_count
    if required and not selected:
        first = required[0]
        raise CohortDerivationSliceError(
            "first required whole run exceeds derivation slice policy bounds: "
            f"games={len(first.source_game_ids)}, "
            f"positions={first.position_count}"
        )
    selected_ids = {item.run_id for item in selected}
    selected_games = tuple(
        sorted(game_id for item in selected for game_id in item.source_game_ids)
    )
    remaining = tuple(item for item in required if item.run_id not in selected_ids)
    return _DerivationRunPrefix(
        run_ids=tuple(item.run_id for item in selected),
        game_ids=selected_games,
        position_count=sum(item.position_count for item in selected),
        transition_count=sum(item.transition_count for item in selected),
        remaining_run_count=len(remaining),
        remaining_game_count=sum(len(item.source_game_ids) for item in remaining),
    )


@dataclass(frozen=True, slots=True)
class CohortDerivationSlicePlan:
    """One exact no-execution unit selected from a replayed master work plan."""

    work_plan: CohortAnalysisWorkPlan = field(repr=False, compare=False)
    policy: CohortDerivationSlicePolicy
    status: str
    selected_username: str | None
    selected_player_work_id: str | None
    selected_run_ids: tuple[str, ...]
    selected_game_ids: tuple[str, ...]
    selected_position_count: int
    selected_transition_count: int
    remaining_run_count: int
    remaining_game_count: int
    contract_version: str = COHORT_DERIVATION_SLICE_PLAN_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != COHORT_DERIVATION_SLICE_PLAN_VERSION:
            raise CohortDerivationSliceError("derivation slice plan is unsupported")
        if not isinstance(self.work_plan, CohortAnalysisWorkPlan):
            raise CohortDerivationSliceError(
                "derivation slice source work plan is not typed"
            )
        try:
            self.work_plan.__post_init__()
        except (AttributeError, DomainValidationError, TypeError, ValueError) as exc:
            raise CohortDerivationSliceError(
                "derivation slice source work plan is structurally invalid"
            ) from exc
        if not isinstance(self.policy, CohortDerivationSlicePolicy):
            raise CohortDerivationSliceError("derivation slice policy is not typed")
        self.policy.__post_init__()
        if self.status not in {"no-selected-derivation", "selected-derivation"}:
            raise CohortDerivationSliceError("derivation slice status is unsupported")
        _ordered_unique_ids(
            self.selected_run_ids,
            "selected derivation run IDs",
            maximum=self.policy.max_runs_per_invocation,
        )
        _canonical_ids(
            self.selected_game_ids,
            "selected derivation game IDs",
            maximum=self.policy.max_games_per_invocation,
        )
        for value, name, maximum in (
            (
                self.selected_position_count,
                "selected derivation position count",
                self.policy.max_positions_per_invocation,
            ),
            (
                self.selected_transition_count,
                "selected derivation transition count",
                self.policy.max_positions_per_invocation,
            ),
            (
                self.remaining_run_count,
                "remaining derivation run count",
                MAX_REPLAY_RUN_IDS,
            ),
            (
                self.remaining_game_count,
                "remaining derivation game count",
                self.work_plan.policy.max_derivation_games_per_unit,
            ),
        ):
            if type(value) is not int or not 0 <= value <= maximum:
                raise CohortDerivationSliceError(f"{name} is invalid")
        selected = _choose_player(self.work_plan, self.policy)
        if selected is None:
            if (
                self.status != "no-selected-derivation"
                or self.selected_username is not None
                or self.selected_player_work_id is not None
                or self.selected_run_ids
                or self.selected_game_ids
                or self.selected_position_count
                or self.selected_transition_count
                or self.remaining_run_count
                or self.remaining_game_count
            ):
                raise CohortDerivationSliceError(
                    "empty derivation slice claims selected work"
                )
            return
        prefix = _bounded_run_prefix(selected, self.policy)
        if (
            self.status != "selected-derivation"
            or self.selected_username != selected.username
            or self.selected_player_work_id != _player_work_id(selected)
            or self.selected_run_ids != prefix.run_ids
            or self.selected_game_ids != prefix.game_ids
            or self.selected_position_count != prefix.position_count
            or self.selected_transition_count != prefix.transition_count
            or self.remaining_run_count != prefix.remaining_run_count
            or self.remaining_game_count != prefix.remaining_game_count
            or not self.selected_run_ids
            or not self.selected_game_ids
        ):
            raise CohortDerivationSliceError(
                "derivation slice differs from the selected player work"
            )

    def _content_mapping(self) -> dict[str, object]:
        run_mappings: list[dict[str, object]] = []
        if self.selected_username is not None:
            player = next(
                item
                for item in self.work_plan.players
                if item.username == self.selected_username
            )
            by_run_id = {item.run_id: item for item in player.run_audits}
            run_mappings = [
                {
                    "bundle_id": by_run_id[run_id].bundle_id,
                    "game_count": len(by_run_id[run_id].source_game_ids),
                    "game_ids": list(by_run_id[run_id].source_game_ids),
                    "position_count": by_run_id[run_id].position_count,
                    "requested_game_offset": (
                        by_run_id[run_id].requested_game_offset
                    ),
                    "requested_max_games": by_run_id[run_id].requested_max_games,
                    "run_id": run_id,
                    "transition_count": by_run_id[run_id].transition_count,
                }
                for run_id in self.selected_run_ids
            ]
        return {
            "contract_version": self.contract_version,
            "policy": self.policy.to_mapping(),
            "selection": {
                "game_count": len(self.selected_game_ids),
                "game_ids": list(self.selected_game_ids),
                "player_work_id": self.selected_player_work_id,
                "position_count": self.selected_position_count,
                "remaining_game_count": self.remaining_game_count,
                "remaining_run_count": self.remaining_run_count,
                "run_count": len(self.selected_run_ids),
                "run_ids": list(self.selected_run_ids),
                "runs": run_mappings,
                "status": self.status,
                "transition_count": self.selected_transition_count,
                "username": self.selected_username,
                "whole_run_prefix": True,
            },
            "source_work_plan_id": self.work_plan._unchecked_plan_id,
        }

    @property
    def _unchecked_plan_id(self) -> str:
        return semantic_id(self.contract_version, self._content_mapping())

    def _unchecked_mapping(self) -> dict[str, object]:
        return {
            "claim_boundary": {
                "analysis_clone_writes": 0,
                "derived_pipeline_executed": False,
                "engine_invoked": False,
                "fitting_or_scoring": False,
                "holdout_consumed": False,
                "network_requests": 0,
                "source_replay_required_for_public_emission": True,
            },
            "plan_id": self._unchecked_plan_id,
            **self._content_mapping(),
        }

    @property
    def plan_id(self) -> str:
        rebuilt = validate_cohort_derivation_slice_plan(self)
        return rebuilt._unchecked_plan_id

    def to_mapping(self) -> dict[str, object]:
        rebuilt = validate_cohort_derivation_slice_plan(self)
        return rebuilt._unchecked_mapping()


def _build_cohort_derivation_slice_plan_from_validated_work_plan(
    work_plan: CohortAnalysisWorkPlan,
    policy: CohortDerivationSlicePolicy,
) -> CohortDerivationSlicePlan:
    work_plan.__post_init__()
    policy.__post_init__()
    selected = _choose_player(work_plan, policy)
    prefix = (
        _DerivationRunPrefix((), (), 0, 0, 0, 0)
        if selected is None
        else _bounded_run_prefix(selected, policy)
    )
    plan = CohortDerivationSlicePlan(
        work_plan=work_plan,
        policy=policy,
        status=(
            "no-selected-derivation"
            if selected is None
            else "selected-derivation"
        ),
        selected_username=None if selected is None else selected.username,
        selected_player_work_id=(
            None if selected is None else _player_work_id(selected)
        ),
        selected_run_ids=prefix.run_ids,
        selected_game_ids=prefix.game_ids,
        selected_position_count=prefix.position_count,
        selected_transition_count=prefix.transition_count,
        remaining_run_count=prefix.remaining_run_count,
        remaining_game_count=prefix.remaining_game_count,
    )
    raw = (canonical_json(plan._unchecked_mapping()) + "\n").encode("utf-8")
    if len(raw) > policy.max_plan_bytes:
        raise CohortDerivationSliceError(
            "derivation slice plan exceeds its byte bound"
        )
    return plan


def build_cohort_derivation_slice_plan(
    work_plan: CohortAnalysisWorkPlan,
    *,
    policy: CohortDerivationSlicePolicy = DEFAULT_COHORT_DERIVATION_SLICE_POLICY,
) -> CohortDerivationSlicePlan:
    """Replay the master work plan and select at most one existing unit."""

    if not isinstance(policy, CohortDerivationSlicePolicy):
        raise CohortDerivationSliceError("derivation slice policy is not typed")
    try:
        policy.__post_init__()
    except CohortDerivationSliceError:
        raise
    except (AttributeError, TypeError, ValueError) as exc:
        raise CohortDerivationSliceError(
            "derivation slice policy preflight failed"
        ) from exc
    try:
        rebuilt = validate_cohort_analysis_work_plan(work_plan)
    except (AttributeError, DomainValidationError, OSError, TypeError, ValueError) as exc:
        raise CohortDerivationSliceError(
            "derivation slice source work replay failed"
        ) from exc
    return _build_cohort_derivation_slice_plan_from_validated_work_plan(
        rebuilt,
        policy,
    )


def validate_cohort_derivation_slice_plan(
    value: CohortDerivationSlicePlan,
) -> CohortDerivationSlicePlan:
    """Fail closed unless the current master plan selects the same exact unit."""

    if not isinstance(value, CohortDerivationSlicePlan):
        raise CohortDerivationSliceError("derivation slice plan is not typed")
    try:
        value.__post_init__()
        work_plan = validate_cohort_analysis_work_plan(value.work_plan)
        rebuilt = _build_cohort_derivation_slice_plan_from_validated_work_plan(
            work_plan,
            value.policy,
        )
    except CohortDerivationSliceError:
        raise
    except (AttributeError, DomainValidationError, OSError, TypeError, ValueError) as exc:
        raise CohortDerivationSliceError(
            "derivation slice complete replay failed"
        ) from exc
    if rebuilt._content_mapping() != value._content_mapping():
        raise CohortDerivationSliceError(
            "derivation slice differs from complete work replay"
        )
    return rebuilt


def render_cohort_derivation_slice_plan_bytes(
    value: CohortDerivationSlicePlan,
) -> bytes:
    rebuilt = validate_cohort_derivation_slice_plan(value)
    raw = (canonical_json(rebuilt._unchecked_mapping()) + "\n").encode("utf-8")
    if len(raw) > rebuilt.policy.max_plan_bytes:
        raise CohortDerivationSliceError(
            "derivation slice plan exceeds its byte bound"
        )
    return raw


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


_WorkspaceBinding = tuple[tuple[Path, bool, bool, tuple[int, ...]], ...]


def _workspace_change_is_target_only(
    before: _WorkspaceBinding,
    after: _WorkspaceBinding,
    target_store: Path,
) -> bool:
    if len(before) != len(after):
        return False
    target_count = 0
    for prior, current in zip(before, after):
        if prior[:3] != current[:3]:
            return False
        path = prior[0]
        if path == target_store:
            target_count += 1
            if not prior[1] or not prior[2]:
                return False
            prior_metadata = prior[3]
            current_metadata = current[3]
            if (
                len(prior_metadata) != 7
                or len(current_metadata) != 7
                or prior_metadata[:4] != current_metadata[:4]
            ):
                return False
        elif prior != current:
            return False
    return target_count == 1


def _player_evidence_shape(player: CohortPlayerAnalysisWork) -> tuple[object, ...]:
    return (
        player.username,
        player.source_plan_ids,
        player.selected_game_ids,
        player.performance_complete_game_ids,
        player.performance_pending_game_ids,
        player.missing_move_game_ids,
        player.missing_classification_game_ids,
        player.validated_derived_game_ids,
        player.derivation_work_game_ids,
        player.provenance_deferred_game_ids,
        tuple(item._mapping() for item in player.run_audits),
    )


def _assert_pipeline_result(
    outcome: AnalysisPipelineResult,
    plan: CohortDerivationSlicePlan,
) -> None:
    if not isinstance(outcome, AnalysisPipelineResult):
        raise CohortDerivationSliceError(
            "derivation pipeline result is not typed"
        )
    try:
        outcome.__post_init__()
    except (AttributeError, DomainValidationError, TypeError, ValueError) as exc:
        raise CohortDerivationSliceError(
            "derivation pipeline result is structurally invalid"
        ) from exc
    manifest = plan.work_plan.production_result.slice_result.slice_plan.analysis_manifest
    if (
        outcome.requested_run_ids != plan.selected_run_ids
        or outcome.opening_corpus_id != manifest.analysis.opening_corpus_id
        or outcome.move_vocabulary_id != manifest.analysis.move_vocabulary_id
    ):
        raise CohortDerivationSliceError(
            "derivation pipeline result differs from frozen selection"
        )
    selected = next(
        item
        for item in plan.work_plan.players
        if item.username == plan.selected_username
    )
    selected_run_ids = set(plan.selected_run_ids)
    expected = {
        (audit.run_id, game_id)
        for audit in selected.run_audits
        if audit.run_id in selected_run_ids
        for game_id in audit.source_game_ids
    }
    observed = {(item.source_run_id, item.source_game_id) for item in outcome.games}
    if observed != expected or len(observed) != len(outcome.games):
        raise CohortDerivationSliceError(
            "derivation pipeline games differ from selected run coverage"
        )


def _pipeline_failure_diagnostics(outcome: AnalysisPipelineResult) -> str:
    failures = sorted(
        (
            item.source_run_id,
            item.source_game_id,
            layer.layer,
            layer.error_type or "Exception",
            layer.error_message or "analysis layer failed",
        )
        for item in outcome.games
        for layer in (item.move_vocabulary, item.chess_classification)
        if layer.status == "error"
    )
    shown = failures[:8]
    detail = ", ".join(
        f"{run_id}/{game_id}/{layer} [{error_type}: {error_message}]"
        for run_id, game_id, layer, error_type, error_message in shown
    )
    if len(failures) > len(shown):
        detail += f", plus {len(failures) - len(shown)} more"
    return detail or "unidentified-layer"


def _assert_final_work_plan(
    before: CohortAnalysisWorkPlan,
    after: CohortAnalysisWorkPlan,
    plan: CohortDerivationSlicePlan,
) -> None:
    before_by_name = {item.username: item for item in before.players}
    after_by_name = {item.username: item for item in after.players}
    if set(before_by_name) != set(after_by_name):
        raise CohortDerivationSliceError(
            "derivation changed the analysis player universe"
        )
    target = plan.selected_username
    assert target is not None
    for username in sorted(before_by_name):
        if username == target:
            continue
        if _player_evidence_shape(before_by_name[username]) != _player_evidence_shape(
            after_by_name[username]
        ):
            raise CohortDerivationSliceError(
                "derivation changed a non-target player evidence state"
            )
    prior = before_by_name[target]
    current = after_by_name[target]
    selected_game_ids = set(plan.selected_game_ids)
    selected_run_ids = set(plan.selected_run_ids)
    prior_audits = {item.run_id: item for item in prior.run_audits}
    current_audits = {item.run_id: item for item in current.run_audits}
    if (
        current.source_plan_ids != prior.source_plan_ids
        or current.selected_game_ids != prior.selected_game_ids
        or current.performance_complete_game_ids
        != prior.performance_complete_game_ids
        or current.performance_pending_game_ids != prior.performance_pending_game_ids
        or current.provenance_deferred_game_ids
        != prior.provenance_deferred_game_ids
        or set(current.missing_move_game_ids)
        != set(prior.missing_move_game_ids) - selected_game_ids
        or set(current.missing_classification_game_ids)
        != set(prior.missing_classification_game_ids) - selected_game_ids
        or set(current.derivation_work_game_ids)
        != set(prior.derivation_work_game_ids) - selected_game_ids
        or set(current.validated_derived_game_ids)
        != set(prior.validated_derived_game_ids) | selected_game_ids
        or set(current_audits) != set(prior_audits)
    ):
        raise CohortDerivationSliceError(
            "derivation target coverage differs from the exact selected prefix"
        )
    for run_id in sorted(prior_audits):
        old = prior_audits[run_id]
        new = current_audits[run_id]
        if run_id not in selected_run_ids:
            if new._mapping() != old._mapping():
                raise CohortDerivationSliceError(
                    "derivation changed an unselected target run"
                )
            continue
        if (
            new.run_id != old.run_id
            or new.bundle_id != old.bundle_id
            or new.source_game_ids != old.source_game_ids
            or new.requested_game_offset != old.requested_game_offset
            or new.requested_max_games != old.requested_max_games
            or new.position_count != old.position_count
            or new.transition_count != old.transition_count
            or new.status != "validated-derived"
            or new.missing_move_game_ids
            or new.missing_classification_game_ids
        ):
            raise CohortDerivationSliceError(
                "selected derivation run did not become fully source-validated"
            )


def _execute_validated_cohort_derivation_slice(
    plan: CohortDerivationSlicePlan,
    permissions: CohortDerivationPermissions,
    *,
    clock: Callable[[], datetime] = _utc_now,
) -> CohortAnalysisWorkPlan:
    plan.__post_init__()
    permissions.__post_init__()
    if not permissions.allow_derived_writes or plan.status == "no-selected-derivation":
        return plan.work_plan
    if not callable(clock):
        raise CohortDerivationSliceError("derivation clock is not callable")
    work_plan = plan.work_plan
    performance_slice = work_plan.production_result.slice_result.slice_plan
    manifest = performance_slice.analysis_manifest
    target_player = next(
        item for item in manifest.players if item.username == plan.selected_username
    )
    opening_book = load_bundled_lichess_openings()
    move_vocabulary = DEFAULT_MOVE_VOCABULARY
    if (
        opening_book.corpus_id != manifest.analysis.opening_corpus_id
        or move_vocabulary.vocabulary_id != manifest.analysis.move_vocabulary_id
    ):
        raise CohortDerivationSliceError(
            "bundled derivation policies differ from the analysis manifest"
        )
    try:
        origin_before = _snapshot_cohort_analysis_store_origins_unchecked(
            performance_slice.clone_plan
        )
        if origin_before != work_plan.production_result.origins_after:
            raise CohortDerivationSliceError(
                "origin stores differ from the replayed work plan"
            )
        workspace_before = _slice_workspace_binding(performance_slice)
    except CohortDerivationSliceError:
        raise
    except (CohortPerformanceSliceError, OSError, TypeError, ValueError) as exc:
        raise CohortDerivationSliceError(
            "derivation precondition snapshot failed"
        ) from exc

    primary_failure: Exception | None = None
    outcome: AnalysisPipelineResult | None = None
    try:
        outcome = run_analysis_pipeline(
            target_player.store_path,
            run_ids=plan.selected_run_ids,
            opening_book=opening_book,
            move_vocabulary=move_vocabulary,
            clock=clock,
            replay_bounds=PerformanceReplayBounds(
                max_games=len(plan.selected_game_ids),
                max_positions=plan.selected_position_count,
                max_transitions=plan.selected_transition_count,
            ),
        )
    except Exception as exc:
        primary_failure = exc

    postcondition_failure: Exception | None = None
    try:
        origin_after = _snapshot_cohort_analysis_store_origins_unchecked(
            performance_slice.clone_plan
        )
        workspace_after = _slice_workspace_binding(performance_slice)
        if origin_before != origin_after:
            raise CohortDerivationSliceError(
                "origin stores changed during derivation"
            )
        if not _workspace_change_is_target_only(
            workspace_before,
            workspace_after,
            target_player.store_path,
        ):
            raise CohortDerivationSliceError(
                "derivation changed a non-target workspace file or target identity"
            )
    except Exception as exc:
        postcondition_failure = exc

    if postcondition_failure is not None:
        if primary_failure is not None:
            failures = ExceptionGroup(
                "derivation operation and postcondition failures",
                [primary_failure, postcondition_failure],
            )
            raise CohortDerivationSliceError(
                "derivation operation and postcondition failed"
            ) from failures
        raise CohortDerivationSliceError(
            "derivation workspace postcondition failed"
        ) from postcondition_failure
    if primary_failure is not None:
        raise CohortDerivationSliceError(
            "derivation operation failed; rebuild current work state"
        ) from primary_failure
    if outcome is None:
        raise CohortDerivationSliceError(
            "derivation operation produced no result"
        )
    _assert_pipeline_result(outcome, plan)
    if outcome.error_games:
        raise CohortDerivationSliceError(
            "derivation slice made partial progress; failed layers: "
            f"{_pipeline_failure_diagnostics(outcome)}; rebuild current work state"
        )

    try:
        final_work_plan = _build_cohort_analysis_work_plan_from_validated_production(
            work_plan.production_result,
            work_plan.policy,
        )
    except (DomainValidationError, OSError, TypeError, ValueError) as exc:
        raise CohortDerivationSliceError(
            "derivation final work replay failed"
        ) from exc
    _assert_final_work_plan(work_plan, final_work_plan, plan)
    return final_work_plan


def execute_cohort_derivation_slice(
    plan: CohortDerivationSlicePlan,
    *,
    permissions: CohortDerivationPermissions = CohortDerivationPermissions(),
) -> CohortAnalysisWorkPlan:
    """Dry-run by default; explicit writes return only the verified current plan."""

    if not isinstance(permissions, CohortDerivationPermissions):
        raise CohortDerivationSliceError("derivation permissions are not typed")
    try:
        permissions.__post_init__()
    except CohortDerivationSliceError:
        raise
    except (AttributeError, TypeError, ValueError) as exc:
        raise CohortDerivationSliceError(
            "derivation permissions are structurally invalid"
        ) from exc
    try:
        rebuilt = validate_cohort_derivation_slice_plan(plan)
    except (AttributeError, DomainValidationError, OSError, TypeError, ValueError) as exc:
        raise CohortDerivationSliceError(
            "derivation execution plan replay failed"
        ) from exc
    return _execute_validated_cohort_derivation_slice(
        rebuilt,
        permissions,
    )


def _run_cohort_derivation_slice_mapping_from_frozen_inputs(
    base_manifest: CohortManifest,
    binding_policy: CandidateExpansionSourceBindingPolicy,
    operator_store_bindings: Mapping[str, Path],
    clone_root: Path,
    *,
    exact_username: str | None = None,
    max_runs_per_invocation: int = DEFAULT_MAX_DERIVATION_RUNS_PER_SLICE,
    max_games_per_invocation: int = DEFAULT_MAX_DERIVATION_GAMES_PER_SLICE,
    max_positions_per_invocation: int = DEFAULT_MAX_DERIVATION_POSITIONS_PER_SLICE,
    allow_derived_writes: bool = False,
    work_policy: CohortAnalysisWorkPolicy = DEFAULT_COHORT_ANALYSIS_WORK_POLICY,
) -> Mapping[str, object]:
    """Private same-call CLI orchestration without duplicate public replay."""

    policy = CohortDerivationSlicePolicy(
        exact_username=exact_username,
        max_runs_per_invocation=max_runs_per_invocation,
        max_games_per_invocation=max_games_per_invocation,
        max_positions_per_invocation=max_positions_per_invocation,
    )
    work_plan = build_cohort_analysis_work_plan_from_frozen_inputs(
        base_manifest,
        binding_policy,
        operator_store_bindings,
        clone_root,
        policy=work_policy,
    )
    slice_plan = _build_cohort_derivation_slice_plan_from_validated_work_plan(
        work_plan,
        policy,
    )
    if not allow_derived_writes:
        return {
            "mode": "dry-run-read-only",
            "write_permission_requested": False,
            "slice_plan": slice_plan._unchecked_mapping(),
        }
    final_work_plan = _execute_validated_cohort_derivation_slice(
        slice_plan,
        CohortDerivationPermissions(allow_derived_writes=True),
    )
    return {
        "current_work_plan": final_work_plan._unchecked_mapping(),
        "durable_historical_writer_outcome_published": False,
        "mode": (
            "verified-current-no-selected-derivation"
            if slice_plan.status == "no-selected-derivation"
            else "verified-current-work-plan"
        ),
        "requested_selection": {
            "game_count": len(slice_plan.selected_game_ids),
            "position_count": slice_plan.selected_position_count,
            "remaining_game_count": slice_plan.remaining_game_count,
            "remaining_run_count": slice_plan.remaining_run_count,
            "run_count": len(slice_plan.selected_run_ids),
            "transition_count": slice_plan.selected_transition_count,
            "username": slice_plan.selected_username,
        },
        "write_permission_requested": True,
    }


__all__ = [
    "COHORT_DERIVATION_SLICE_PLAN_VERSION",
    "COHORT_DERIVATION_SLICE_POLICY_VERSION",
    "DEFAULT_MAX_DERIVATION_GAMES_PER_SLICE",
    "DEFAULT_MAX_DERIVATION_POSITIONS_PER_SLICE",
    "DEFAULT_MAX_DERIVATION_RUNS_PER_SLICE",
    "DEFAULT_COHORT_DERIVATION_SLICE_POLICY",
    "CohortDerivationPermissions",
    "CohortDerivationSliceError",
    "CohortDerivationSlicePlan",
    "CohortDerivationSlicePolicy",
    "build_cohort_derivation_slice_plan",
    "execute_cohort_derivation_slice",
    "render_cohort_derivation_slice_plan_bytes",
    "validate_cohort_derivation_slice_plan",
]
