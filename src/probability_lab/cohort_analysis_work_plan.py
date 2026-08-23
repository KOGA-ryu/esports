"""Replay-safe, derivation-first planning for an expanded chess cohort.

The planner consumes a dry-run :mod:`cohort_performance_production` receipt,
audits the current analysis copies, and emits exact deterministic work units.
It never runs Stockfish, derives evidence, writes SQLite, acquires a source,
fits a model, scores a matchup, or consumes a holdout.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Final, Mapping

from probability_lab import cohort_performance_production as production_module
from probability_lab import cohort_performance_routing as routing_module
from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.candidate_expansion_source_binding import (
    CandidateExpansionSourceBindingPolicy,
)
from probability_lab.cohort import (
    MAX_COHORT_PLAYERS,
    CohortError,
    CohortManifest,
    CohortPlayer,
    _provenance_run_ids,
)
from probability_lab.cohort_expanded_sources import (
    ExpandedCohortError,
    _derived_row_game_ids_by_run,
)
from probability_lab.cohort_performance_production import (
    CohortPerformanceProductionSlicePermissions,
    CohortPerformanceProductionSliceResult,
    validate_cohort_performance_production_slice_result,
)
from probability_lab.cohort_performance_routing import CohortPerformancePlan
from probability_lab.cohort_performance_slices import (
    MAX_SLICE_WINDOWS,
    CohortPerformanceSliceError,
    _slice_workspace_binding,
)
from probability_lab.descriptive_analysis import (
    MAX_DESCRIPTIVE_GROUPS,
    MAX_DESCRIPTIVE_MOVES,
    MAX_DESCRIPTIVE_OPENING_ROWS,
    MAX_DESCRIPTIVE_POSITIONS,
    DescriptiveAnalysisBounds,
    DescriptiveAnalysisError,
    build_descriptive_report,
)
from probability_lab.domain import DomainValidationError
from probability_lab.performance import (
    MAX_PERFORMANCE_BATCH_GAMES,
    MAX_PERFORMANCE_GAME_OFFSET,
)
from probability_lab.performance_replay import (
    MAX_REPLAY_GAMES,
    MAX_REPLAY_POSITIONS,
    MAX_REPLAY_TRANSITIONS,
    PerformanceReplayBounds,
    read_persisted_performance_runs,
)
from probability_lab.performance_run_contracts import (
    PERFORMANCE_RUN_ID_RE,
    PERFORMANCE_RUN_V1_NAMESPACE,
    PERFORMANCE_RUN_V2_NAMESPACE,
)


COHORT_ANALYSIS_WORK_POLICY_VERSION: Final = (
    "chess-cohort-analysis-work-policy-v1"
)
COHORT_ANALYSIS_WORK_PLAN_VERSION: Final = "chess-cohort-analysis-work-plan-v2"
MAX_DERIVATION_PLAYER_UNITS: Final = MAX_COHORT_PLAYERS
MAX_DERIVATION_GAMES_PER_UNIT: Final = MAX_REPLAY_GAMES
MAX_COHORT_ANALYSIS_WORK_PLAN_BYTES: Final = 8 * 1024 * 1024

_GAME_ID_RE = re.compile(r"^chesscom-game-v1:[0-9a-f]{64}$")


class CohortAnalysisWorkPlanError(DomainValidationError):
    """The clone state cannot support a truthful, bounded work plan."""


def _text(value: object, name: str, *, maximum: int = 512) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or len(value.encode("utf-8")) > maximum
    ):
        raise CohortAnalysisWorkPlanError(f"{name} is invalid")
    return value


def _identity(value: object, name: str) -> str:
    text = _text(value, name)
    if ":" not in text or len(text.rsplit(":", 1)[-1]) != 64:
        raise CohortAnalysisWorkPlanError(f"{name} is malformed")
    if any(item not in "0123456789abcdef" for item in text.rsplit(":", 1)[-1]):
        raise CohortAnalysisWorkPlanError(f"{name} is malformed")
    return text


def _canonical_ids(
    value: object,
    name: str,
    *,
    maximum: int = MAX_REPLAY_GAMES,
    pattern: re.Pattern[str] | None = None,
) -> tuple[str, ...]:
    if type(value) is not tuple or len(value) > maximum:
        raise CohortAnalysisWorkPlanError(f"{name} exceeds its bound")
    rows = tuple(_text(item, f"{name} item") for item in value)
    if rows != tuple(sorted(set(rows))):
        raise CohortAnalysisWorkPlanError(f"{name} is not canonical and unique")
    if pattern is not None and any(pattern.fullmatch(item) is None for item in rows):
        raise CohortAnalysisWorkPlanError(f"{name} contains a malformed identity")
    return rows


def _count(value: object, name: str, *, maximum: int) -> int:
    if type(value) is not int or not 0 <= value <= maximum:
        raise CohortAnalysisWorkPlanError(f"{name} is outside its bound")
    return value


@dataclass(frozen=True, slots=True)
class CohortAnalysisWorkPolicy:
    """Frozen scientific and operational choices for one planning pass."""

    max_derivation_player_units: int = 4
    max_derivation_games_per_unit: int = 1_000
    max_engine_windows: int = MAX_SLICE_WINDOWS
    max_plan_bytes: int = MAX_COHORT_ANALYSIS_WORK_PLAN_BYTES
    contract_version: str = COHORT_ANALYSIS_WORK_POLICY_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != COHORT_ANALYSIS_WORK_POLICY_VERSION:
            raise CohortAnalysisWorkPlanError("analysis work policy is unsupported")
        if (
            type(self.max_derivation_player_units) is not int
            or not 1
            <= self.max_derivation_player_units
            <= MAX_DERIVATION_PLAYER_UNITS
        ):
            raise CohortAnalysisWorkPlanError(
                "derivation player-unit cap is invalid"
            )
        if (
            type(self.max_derivation_games_per_unit) is not int
            or not 1
            <= self.max_derivation_games_per_unit
            <= MAX_DERIVATION_GAMES_PER_UNIT
        ):
            raise CohortAnalysisWorkPlanError(
                "derivation game-unit cap is invalid"
            )
        if (
            type(self.max_engine_windows) is not int
            or not 1 <= self.max_engine_windows <= MAX_SLICE_WINDOWS
        ):
            raise CohortAnalysisWorkPlanError("engine window cap is invalid")
        if (
            type(self.max_plan_bytes) is not int
            or not 64 * 1024
            <= self.max_plan_bytes
            <= MAX_COHORT_ANALYSIS_WORK_PLAN_BYTES
        ):
            raise CohortAnalysisWorkPlanError("analysis work plan byte cap is invalid")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "automatic_execution": False,
            "contract_version": self.contract_version,
            "derivation_selection_order": (
                "derivation-work-game-count-then-canonical-username-v1"
            ),
            "max_derivation_games_per_unit": self.max_derivation_games_per_unit,
            "max_derivation_player_units": self.max_derivation_player_units,
            "max_engine_windows": self.max_engine_windows,
            "max_plan_bytes": self.max_plan_bytes,
            "stage_order": [
                "deterministic-move-classification-derivation",
                "performance-engine-windows",
                "expanded-candidate-inventory-rebuild",
            ],
        }

    @property
    def policy_id(self) -> str:
        try:
            self.__post_init__()
        except CohortAnalysisWorkPlanError:
            raise
        except (AttributeError, TypeError, ValueError) as exc:
            raise CohortAnalysisWorkPlanError(
                "analysis work policy is structurally invalid"
            ) from exc
        return semantic_id(self.contract_version, self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {"policy_id": self.policy_id, **self._content_mapping()}


DEFAULT_COHORT_ANALYSIS_WORK_POLICY: Final = CohortAnalysisWorkPolicy()


@dataclass(frozen=True, slots=True)
class CohortDerivationRunAudit:
    """Exact persisted run coverage and its deterministic derivation state."""

    run_id: str
    bundle_id: str
    source_game_ids: tuple[str, ...]
    missing_move_game_ids: tuple[str, ...]
    missing_classification_game_ids: tuple[str, ...]
    status: str
    requested_game_offset: int
    requested_max_games: int
    position_count: int
    transition_count: int

    def __post_init__(self) -> None:
        _identity(self.run_id, "derivation run ID")
        if PERFORMANCE_RUN_ID_RE.fullmatch(self.run_id) is None:
            raise CohortAnalysisWorkPlanError("derivation run ID is unsupported")
        _identity(self.bundle_id, "derivation run bundle ID")
        games = _canonical_ids(
            self.source_game_ids,
            "derivation run games",
            pattern=_GAME_ID_RE,
        )
        if not games:
            raise CohortAnalysisWorkPlanError("derivation run cannot be empty")
        if (
            type(self.requested_game_offset) is not int
            or not 0
            <= self.requested_game_offset
            <= MAX_PERFORMANCE_GAME_OFFSET
        ):
            raise CohortAnalysisWorkPlanError(
                "derivation run game offset is invalid"
            )
        if (
            type(self.requested_max_games) is not int
            or not len(games)
            <= self.requested_max_games
            <= MAX_PERFORMANCE_BATCH_GAMES
        ):
            raise CohortAnalysisWorkPlanError(
                "derivation run requested game bound is invalid"
            )
        if (
            type(self.position_count) is not int
            or not len(games) <= self.position_count <= MAX_REPLAY_POSITIONS
            or type(self.transition_count) is not int
            or not len(games) <= self.transition_count <= MAX_REPLAY_TRANSITIONS
            or self.position_count != self.transition_count + len(games)
        ):
            raise CohortAnalysisWorkPlanError(
                "derivation run replay counts are invalid"
            )
        missing_move = set(
            _canonical_ids(
                self.missing_move_game_ids,
                "derivation run missing move games",
                pattern=_GAME_ID_RE,
            )
        )
        missing_classification = set(
            _canonical_ids(
                self.missing_classification_game_ids,
                "derivation run missing classification games",
                pattern=_GAME_ID_RE,
            )
        )
        if not missing_move <= set(games) or not missing_classification <= set(games):
            raise CohortAnalysisWorkPlanError(
                "derivation missing coverage is outside its run"
            )
        expected = (
            "derivation-required"
            if missing_move or missing_classification
            else "validated-derived"
        )
        if self.status != expected:
            raise CohortAnalysisWorkPlanError(
                "derivation run status differs from exact coverage"
            )

    def _mapping(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "bundle_id": self.bundle_id,
            "game_count": len(self.source_game_ids),
            "missing_classification_game_ids": list(
                self.missing_classification_game_ids
            ),
            "missing_move_game_ids": list(self.missing_move_game_ids),
            "position_count": self.position_count,
            "requested_game_offset": self.requested_game_offset,
            "requested_max_games": self.requested_max_games,
            "run_id": self.run_id,
            "source_game_ids": list(self.source_game_ids),
            "status": self.status,
            "transition_count": self.transition_count,
        }


_PLAYER_SELECTION_STATUSES: Final = {
    "blocked-performance-provenance",
    "deferred-derivation-game-bound",
    "deferred-derivation-policy-cap",
    "not-required",
    "selected-derivation",
}


@dataclass(frozen=True, slots=True)
class CohortPlayerAnalysisWork:
    """One canonical player's clone coverage and selected workflow state."""

    username: str
    source_plan_ids: tuple[str, ...]
    selected_game_ids: tuple[str, ...]
    performance_complete_game_ids: tuple[str, ...]
    performance_pending_game_ids: tuple[str, ...]
    missing_move_game_ids: tuple[str, ...]
    missing_classification_game_ids: tuple[str, ...]
    validated_derived_game_ids: tuple[str, ...]
    derivation_work_game_ids: tuple[str, ...]
    provenance_deferred_game_ids: tuple[str, ...]
    run_audits: tuple[CohortDerivationRunAudit, ...]
    selection_status: str
    selection_rank: int | None
    blockers: tuple[str, ...]

    def __post_init__(self) -> None:
        _text(self.username, "analysis work username")
        source_plan_ids = _canonical_ids(
            self.source_plan_ids,
            "analysis work source plan IDs",
            maximum=64,
        )
        if not source_plan_ids or any(
            not item.startswith("chess-cohort-routed-performance-source-plan-v2:")
            for item in source_plan_ids
        ):
            raise CohortAnalysisWorkPlanError(
                "analysis work source-plan lineage is invalid"
            )
        values = {
            name: set(
                _canonical_ids(
                    getattr(self, name),
                    f"analysis work {name}",
                    pattern=_GAME_ID_RE,
                )
            )
            for name in (
                "selected_game_ids",
                "performance_complete_game_ids",
                "performance_pending_game_ids",
                "missing_move_game_ids",
                "missing_classification_game_ids",
                "validated_derived_game_ids",
                "derivation_work_game_ids",
                "provenance_deferred_game_ids",
            )
        }
        selected = values["selected_game_ids"]
        complete = values["performance_complete_game_ids"]
        pending = values["performance_pending_game_ids"]
        validated = values["validated_derived_game_ids"]
        work = values["derivation_work_game_ids"]
        deferred = values["provenance_deferred_game_ids"]
        if complete | pending != selected or complete & pending:
            raise CohortAnalysisWorkPlanError(
                "analysis work performance partition is invalid"
            )
        if validated | work | deferred != complete or any(
            left & right
            for left, right in (
                (validated, work),
                (validated, deferred),
                (work, deferred),
            )
        ):
            raise CohortAnalysisWorkPlanError(
                "analysis work derived partition is invalid"
            )
        if not values["missing_move_game_ids"] <= work or not values[
            "missing_classification_game_ids"
        ] <= work:
            raise CohortAnalysisWorkPlanError(
                "analysis work missing rows are outside selected run coverage"
            )
        if (
            type(self.run_audits) is not tuple
            or len(self.run_audits) > 64
            or any(
                not isinstance(item, CohortDerivationRunAudit)
                for item in self.run_audits
            )
        ):
            raise CohortAnalysisWorkPlanError("analysis run audits are invalid")
        for item in self.run_audits:
            item.__post_init__()
        if self.run_audits != tuple(sorted(self.run_audits, key=lambda item: item.run_id)):
            raise CohortAnalysisWorkPlanError("analysis run audits are not canonical")
        run_games = [
            game_id for item in self.run_audits for game_id in item.source_game_ids
        ]
        if deferred:
            if self.run_audits or deferred != complete:
                raise CohortAnalysisWorkPlanError(
                    "provenance-deferred coverage cannot claim exact runs"
                )
        elif set(run_games) != complete or len(run_games) != len(set(run_games)):
            raise CohortAnalysisWorkPlanError(
                "analysis run audits do not conserve completed games"
            )
        expected_work = {
            game_id
            for item in self.run_audits
            if item.status == "derivation-required"
            for game_id in item.source_game_ids
        }
        expected_validated = {
            game_id
            for item in self.run_audits
            if item.status == "validated-derived"
            for game_id in item.source_game_ids
        }
        if expected_work != work or expected_validated != validated:
            raise CohortAnalysisWorkPlanError(
                "analysis run statuses differ from player coverage"
            )
        if self.selection_status not in _PLAYER_SELECTION_STATUSES:
            raise CohortAnalysisWorkPlanError("analysis player selection is unsupported")
        if self.selection_status == "selected-derivation":
            if type(self.selection_rank) is not int or self.selection_rank < 1 or not work:
                raise CohortAnalysisWorkPlanError(
                    "selected derivation player has no canonical rank"
                )
        elif self.selection_rank is not None:
            raise CohortAnalysisWorkPlanError(
                "unselected derivation player cannot claim a rank"
            )
        if self.selection_status == "blocked-performance-provenance" and not deferred:
            raise CohortAnalysisWorkPlanError(
                "provenance-blocked player has no deferred coverage"
            )
        if self.selection_status == "not-required" and (work or deferred):
            raise CohortAnalysisWorkPlanError(
                "no-work player retains unresolved derived coverage"
            )
        _canonical_ids(self.blockers, "analysis player blockers", maximum=16)

    def _mapping(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "blockers": list(self.blockers),
            "coverage": {
                "derivation_work_game_ids": list(self.derivation_work_game_ids),
                "missing_classification_game_ids": list(
                    self.missing_classification_game_ids
                ),
                "missing_move_game_ids": list(self.missing_move_game_ids),
                "performance_complete_game_ids": list(
                    self.performance_complete_game_ids
                ),
                "performance_pending_game_ids": list(
                    self.performance_pending_game_ids
                ),
                "provenance_deferred_game_ids": list(
                    self.provenance_deferred_game_ids
                ),
                "selected_game_ids": list(self.selected_game_ids),
                "validated_derived_game_ids": list(
                    self.validated_derived_game_ids
                ),
            },
            "counts": {
                "derivation_work_games": len(self.derivation_work_game_ids),
                "missing_classification_games": len(
                    self.missing_classification_game_ids
                ),
                "missing_move_games": len(self.missing_move_game_ids),
                "performance_complete_games": len(
                    self.performance_complete_game_ids
                ),
                "performance_pending_games": len(
                    self.performance_pending_game_ids
                ),
                "provenance_deferred_games": len(
                    self.provenance_deferred_game_ids
                ),
                "selected_games": len(self.selected_game_ids),
                "validated_derived_games": len(self.validated_derived_game_ids),
            },
            "run_audits": [item._mapping() for item in self.run_audits],
            "selection_rank": self.selection_rank,
            "selection_status": self.selection_status,
            "source_plan_ids": list(self.source_plan_ids),
            "username": self.username,
        }


@dataclass(frozen=True, slots=True)
class CohortEngineWindowWork:
    """One exact existing pending performance window; never an execution grant."""

    rank: int
    username: str
    month: str
    bundle_id: str
    game_offset: int
    window_id: str
    persistence_route: str
    pending_game_ids: tuple[str, ...]
    requested_positions_upper_bound: int
    queue_status: str

    def __post_init__(self) -> None:
        if type(self.rank) is not int or not 1 <= self.rank <= MAX_SLICE_WINDOWS:
            raise CohortAnalysisWorkPlanError("engine queue rank is invalid")
        for value, name in (
            (self.username, "engine window username"),
            (self.month, "engine window month"),
            (self.bundle_id, "engine window bundle"),
            (self.window_id, "engine window ID"),
            (self.persistence_route, "engine persistence route"),
        ):
            _text(value, name)
        if type(self.game_offset) is not int or self.game_offset < 0:
            raise CohortAnalysisWorkPlanError("engine game offset is invalid")
        if (
            type(self.pending_game_ids) is not tuple
            or not self.pending_game_ids
            or len(self.pending_game_ids) > 100
            or len(set(self.pending_game_ids)) != len(self.pending_game_ids)
            or any(_GAME_ID_RE.fullmatch(item) is None for item in self.pending_game_ids)
        ):
            raise CohortAnalysisWorkPlanError("engine pending games are invalid")
        if (
            type(self.requested_positions_upper_bound) is not int
            or self.requested_positions_upper_bound < 2
        ):
            raise CohortAnalysisWorkPlanError("engine position bound is invalid")
        if self.queue_status not in {
            "blocked-by-performance-provenance",
            "queued-after-deterministic-derivation",
            "ready-for-separate-engine-authorization",
        }:
            raise CohortAnalysisWorkPlanError("engine queue status is unsupported")

    def _mapping(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "bundle_id": self.bundle_id,
            "game_offset": self.game_offset,
            "month": self.month,
            "pending_game_ids": list(self.pending_game_ids),
            "persistence_route": self.persistence_route,
            "queue_status": self.queue_status,
            "rank": self.rank,
            "requested_positions_upper_bound": self.requested_positions_upper_bound,
            "username": self.username,
            "window_id": self.window_id,
        }


@dataclass(frozen=True, slots=True)
class _PlayerReplay:
    username: str
    source_plan_ids: tuple[str, ...]
    selected_game_ids: tuple[str, ...]
    performance_complete_game_ids: tuple[str, ...]
    performance_pending_game_ids: tuple[str, ...]
    missing_move_game_ids: tuple[str, ...]
    missing_classification_game_ids: tuple[str, ...]
    validated_derived_game_ids: tuple[str, ...]
    derivation_work_game_ids: tuple[str, ...]
    provenance_deferred_game_ids: tuple[str, ...]
    run_audits: tuple[CohortDerivationRunAudit, ...]
    provenance_blocked: bool


def _source_rows_for_player(
    performance_plan: CohortPerformancePlan,
    username: str,
) -> tuple[object, ...]:
    return tuple(item for item in performance_plan.sources if item.username == username)


def _performance_partition(
    performance_plan: CohortPerformancePlan,
    username: str,
) -> tuple[tuple[object, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    sources = _source_rows_for_player(performance_plan, username)
    if not sources:
        raise CohortAnalysisWorkPlanError("analysis player has no routed source")
    selected_rows = tuple(
        game_id
        for source in sources
        for window in source.windows
        for game_id in window.selected_game_ids
    )
    pending_rows = tuple(
        game_id
        for source in sources
        for window in source.windows
        for game_id in window.pending_game_ids
    )
    if len(selected_rows) != len(set(selected_rows)) or len(pending_rows) != len(
        set(pending_rows)
    ):
        raise CohortAnalysisWorkPlanError(
            "analysis player performance coverage repeats a game"
        )
    selected = tuple(sorted(selected_rows))
    pending = tuple(sorted(pending_rows))
    if not set(pending) <= set(selected):
        raise CohortAnalysisWorkPlanError(
            "analysis player pending coverage is outside selection"
        )
    complete = tuple(sorted(set(selected) - set(pending)))
    return sources, selected, complete, pending


def _expected_run_versions(sources: tuple[object, ...]) -> dict[str, int]:
    output: dict[str, int] = {}
    for source in sources:
        namespace = source.route.run_namespace
        if namespace == PERFORMANCE_RUN_V1_NAMESPACE:
            version = 1
        elif namespace == PERFORMANCE_RUN_V2_NAMESPACE:
            version = 2
        else:
            raise CohortAnalysisWorkPlanError(
                "analysis source names an unsupported run namespace"
            )
        if source.bundle_id in output and output[source.bundle_id] != version:
            raise CohortAnalysisWorkPlanError(
                "analysis source repeats a bundle with conflicting run policy"
            )
        output[source.bundle_id] = version
    return output


def _provenance_blocked_replay(
    *,
    username: str,
    source_plan_ids: tuple[str, ...],
    selected: tuple[str, ...],
    complete: tuple[str, ...],
    pending: tuple[str, ...],
) -> _PlayerReplay:
    return _PlayerReplay(
        username=username,
        source_plan_ids=source_plan_ids,
        selected_game_ids=selected,
        performance_complete_game_ids=complete,
        performance_pending_game_ids=pending,
        missing_move_game_ids=(),
        missing_classification_game_ids=(),
        validated_derived_game_ids=(),
        derivation_work_game_ids=(),
        provenance_deferred_game_ids=complete,
        run_audits=(),
        provenance_blocked=bool(complete),
    )


def _audit_analysis_player(
    manifest: CohortManifest,
    performance_plan: CohortPerformancePlan,
    player: CohortPlayer,
) -> _PlayerReplay:
    sources, selected, complete, pending = _performance_partition(
        performance_plan,
        player.username,
    )
    source_plan_ids = tuple(
        sorted(source._unchecked_source_plan_id for source in sources)
    )
    if not complete:
        return _provenance_blocked_replay(
            username=player.username,
            source_plan_ids=source_plan_ids,
            selected=selected,
            complete=complete,
            pending=pending,
        )
    try:
        run_ids = _provenance_run_ids(
            manifest,
            player,
            expected_run_versions=_expected_run_versions(sources),
        )
        if not run_ids:
            raise CohortError("completed games have no authoritative run")
        persisted = read_persisted_performance_runs(
            player.store_path,
            run_ids=run_ids,
            bounds=PerformanceReplayBounds(
                max_games=max(1, len(complete)),
                max_positions=MAX_REPLAY_POSITIONS,
                max_transitions=MAX_REPLAY_TRANSITIONS,
            ),
        )
    except (CohortError, DomainValidationError, OSError, TypeError, ValueError):
        return _provenance_blocked_replay(
            username=player.username,
            source_plan_ids=source_plan_ids,
            selected=selected,
            complete=complete,
            pending=pending,
        )
    run_game_ids = {
        run.run_id: tuple(sorted(item.game.source_game_id for item in run.games))
        for run in persisted
    }
    persisted_by_run_id = {run.run_id: run for run in persisted}
    replayed_rows = tuple(
        game_id for run_id in sorted(run_game_ids) for game_id in run_game_ids[run_id]
    )
    if (
        set(run_game_ids) != set(run_ids)
        or len(replayed_rows) != len(set(replayed_rows))
        or set(replayed_rows) != set(complete)
    ):
        return _provenance_blocked_replay(
            username=player.username,
            source_plan_ids=source_plan_ids,
            selected=selected,
            complete=complete,
            pending=pending,
        )
    try:
        move_by_run, classification_by_run = _derived_row_game_ids_by_run(
            manifest,
            player,
            run_ids,
            maximum=max(1, len(complete)),
        )
    except (ExpandedCohortError, DomainValidationError, OSError, TypeError, ValueError) as exc:
        raise CohortAnalysisWorkPlanError(
            "analysis clone derived coverage cannot be audited"
        ) from exc
    audits: list[CohortDerivationRunAudit] = []
    fully_derived_run_ids: list[str] = []
    for run_id in run_ids:
        persisted_run = persisted_by_run_id[run_id]
        games = set(run_game_ids[run_id])
        moves = set(move_by_run.get(run_id, ()))
        classifications = set(classification_by_run.get(run_id, ()))
        if not moves <= games or not classifications <= games:
            raise CohortAnalysisWorkPlanError(
                "derived row coverage is outside its persisted run"
            )
        missing_move = tuple(sorted(games - moves))
        missing_classification = tuple(sorted(games - classifications))
        status = (
            "derivation-required"
            if missing_move or missing_classification
            else "validated-derived"
        )
        if status == "validated-derived":
            fully_derived_run_ids.append(run_id)
        audits.append(
            CohortDerivationRunAudit(
                run_id=run_id,
                bundle_id=persisted_run.bundle_id,
                source_game_ids=tuple(sorted(games)),
                missing_move_game_ids=missing_move,
                missing_classification_game_ids=missing_classification,
                status=status,
                requested_game_offset=persisted_run.requested_game_offset,
                requested_max_games=persisted_run.requested_max_games,
                position_count=sum(
                    len(item.positions) for item in persisted_run.games
                ),
                transition_count=sum(
                    len(item.transitions) for item in persisted_run.games
                ),
            )
        )
    expected_validated = tuple(
        sorted(
            game_id
            for audit in audits
            if audit.status == "validated-derived"
            for game_id in audit.source_game_ids
        )
    )
    if fully_derived_run_ids:
        try:
            report = build_descriptive_report(
                player.store_path,
                source_run_ids=tuple(fully_derived_run_ids),
                tracked_username=player.username,
                vocabulary_id=manifest.analysis.move_vocabulary_id,
                opening_corpus_id=manifest.analysis.opening_corpus_id,
                bounds=DescriptiveAnalysisBounds(
                    max_runs=len(fully_derived_run_ids),
                    max_games=max(
                        len(expected_validated),
                        manifest.analysis.minimum_group_games,
                    ),
                    max_moves=MAX_DESCRIPTIVE_MOVES,
                    max_positions=MAX_DESCRIPTIVE_POSITIONS,
                    max_opening_rows=MAX_DESCRIPTIVE_OPENING_ROWS,
                    max_groups=MAX_DESCRIPTIVE_GROUPS,
                    minimum_group_games=manifest.analysis.minimum_group_games,
                    minimum_group_moves=manifest.analysis.minimum_group_moves,
                ),
            )
        except DescriptiveAnalysisError as exc:
            raise CohortAnalysisWorkPlanError(
                "analysis clone derived rows failed complete typed replay"
            ) from exc
        observed_validated = tuple(
            sorted(item.source_game_id for item in report.lineage)
        )
        if (
            report.source_run_ids != tuple(fully_derived_run_ids)
            or observed_validated != expected_validated
        ):
            raise CohortAnalysisWorkPlanError(
                "analysis clone report differs from exact run coverage"
            )
    derivation_work = tuple(
        sorted(
            game_id
            for audit in audits
            if audit.status == "derivation-required"
            for game_id in audit.source_game_ids
        )
    )
    missing_move = tuple(
        sorted(game_id for audit in audits for game_id in audit.missing_move_game_ids)
    )
    missing_classification = tuple(
        sorted(
            game_id
            for audit in audits
            for game_id in audit.missing_classification_game_ids
        )
    )
    return _PlayerReplay(
        username=player.username,
        source_plan_ids=source_plan_ids,
        selected_game_ids=selected,
        performance_complete_game_ids=complete,
        performance_pending_game_ids=pending,
        missing_move_game_ids=missing_move,
        missing_classification_game_ids=missing_classification,
        validated_derived_game_ids=expected_validated,
        derivation_work_game_ids=derivation_work,
        provenance_deferred_game_ids=(),
        run_audits=tuple(sorted(audits, key=lambda item: item.run_id)),
        provenance_blocked=False,
    )


def _selected_player_rows(
    replays: tuple[_PlayerReplay, ...],
    policy: CohortAnalysisWorkPolicy,
) -> tuple[CohortPlayerAnalysisWork, ...]:
    eligible = tuple(
        sorted(
            (
                item
                for item in replays
                if item.derivation_work_game_ids
                and len(item.derivation_work_game_ids)
                <= policy.max_derivation_games_per_unit
            ),
            key=lambda item: (len(item.derivation_work_game_ids), item.username),
        )
    )
    selected = eligible[: policy.max_derivation_player_units]
    selected_ranks = {item.username: index + 1 for index, item in enumerate(selected)}
    rows: list[CohortPlayerAnalysisWork] = []
    for item in sorted(replays, key=lambda value: value.username):
        blockers: list[str] = []
        rank = selected_ranks.get(item.username)
        if item.provenance_blocked:
            status = "blocked-performance-provenance"
            blockers.append("performance_provenance_ambiguous_or_incomplete")
        elif not item.derivation_work_game_ids:
            status = "not-required"
        elif len(item.derivation_work_game_ids) > policy.max_derivation_games_per_unit:
            status = "deferred-derivation-game-bound"
            blockers.append("derivation_player_unit_game_bound_exceeded")
        elif rank is not None:
            status = "selected-derivation"
            blockers.append("deterministic_derivation_execution_not_authorized")
        else:
            status = "deferred-derivation-policy-cap"
            blockers.append("derivation_player_unit_policy_cap_reached")
        if item.performance_pending_game_ids:
            blockers.append("performance_engine_execution_not_authorized")
        rows.append(
            CohortPlayerAnalysisWork(
                username=item.username,
                source_plan_ids=item.source_plan_ids,
                selected_game_ids=item.selected_game_ids,
                performance_complete_game_ids=item.performance_complete_game_ids,
                performance_pending_game_ids=item.performance_pending_game_ids,
                missing_move_game_ids=item.missing_move_game_ids,
                missing_classification_game_ids=item.missing_classification_game_ids,
                validated_derived_game_ids=item.validated_derived_game_ids,
                derivation_work_game_ids=item.derivation_work_game_ids,
                provenance_deferred_game_ids=item.provenance_deferred_game_ids,
                run_audits=item.run_audits,
                selection_status=status,
                selection_rank=rank,
                blockers=tuple(sorted(blockers)),
            )
        )
    return tuple(rows)


def _expected_engine_queue_status(
    players: tuple[CohortPlayerAnalysisWork, ...],
) -> str:
    if any(item.derivation_work_game_ids for item in players):
        return "queued-after-deterministic-derivation"
    if any(item.provenance_deferred_game_ids for item in players):
        return "blocked-by-performance-provenance"
    return "ready-for-separate-engine-authorization"


def _engine_rows(
    production_result: CohortPerformanceProductionSliceResult,
    players: tuple[CohortPlayerAnalysisWork, ...],
) -> tuple[CohortEngineWindowWork, ...]:
    queue_status = _expected_engine_queue_status(players)
    return tuple(
        CohortEngineWindowWork(
            rank=index + 1,
            username=item.username,
            month=item.month,
            bundle_id=item.bundle_id,
            game_offset=item.game_offset,
            window_id=item.window_id,
            persistence_route=item.persistence_route,
            pending_game_ids=item.pending_game_ids,
            requested_positions_upper_bound=item.requested_positions_upper_bound,
            queue_status=queue_status,
        )
        for index, item in enumerate(
            production_result.slice_result.slice_plan.windows
        )
    )


def _recommended_stage(players: tuple[CohortPlayerAnalysisWork, ...]) -> str:
    if any(item.selection_status == "selected-derivation" for item in players):
        return "deterministic-move-classification-derivation"
    if any(item.derivation_work_game_ids for item in players):
        return "derivation-blocked-by-policy"
    if any(item.provenance_deferred_game_ids for item in players):
        return "blocked-performance-provenance"
    if any(item.performance_pending_game_ids for item in players):
        return "performance-engine-windows"
    return "analysis-evidence-complete"


def _plan_blockers(players: tuple[CohortPlayerAnalysisWork, ...]) -> tuple[str, ...]:
    blockers = {"automatic_execution_not_authorized"}
    if any(item.derivation_work_game_ids for item in players):
        blockers.add("deterministic_derivation_execution_not_authorized")
    if any(item.performance_pending_game_ids for item in players):
        blockers.add("performance_engine_execution_not_authorized")
    if any(item.provenance_deferred_game_ids for item in players):
        blockers.add("performance_provenance_ambiguous_or_incomplete")
    if any(
        item.selection_status == "deferred-derivation-policy-cap"
        for item in players
    ):
        blockers.add("derivation_player_unit_policy_cap_reached")
    if any(
        item.selection_status == "deferred-derivation-game-bound"
        for item in players
    ):
        blockers.add("derivation_player_unit_game_bound_exceeded")
    if any(
        item.performance_pending_game_ids
        or item.derivation_work_game_ids
        or item.provenance_deferred_game_ids
        for item in players
    ):
        blockers.add("expanded_candidate_inventory_rebuild_pending")
    else:
        blockers.add("expanded_candidate_inventory_rebuild_not_in_scope")
    return tuple(sorted(blockers))


@dataclass(frozen=True, slots=True)
class CohortAnalysisWorkPlan:
    """Validated, portable, exact work inventory over one analysis clone state."""

    production_result: CohortPerformanceProductionSliceResult = field(
        repr=False,
        compare=False,
    )
    policy: CohortAnalysisWorkPolicy
    players: tuple[CohortPlayerAnalysisWork, ...]
    engine_windows: tuple[CohortEngineWindowWork, ...]
    recommended_stage: str
    blockers: tuple[str, ...]
    contract_version: str = COHORT_ANALYSIS_WORK_PLAN_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != COHORT_ANALYSIS_WORK_PLAN_VERSION:
            raise CohortAnalysisWorkPlanError("analysis work plan is unsupported")
        if not isinstance(
            self.production_result,
            CohortPerformanceProductionSliceResult,
        ):
            raise CohortAnalysisWorkPlanError(
                "analysis work plan production receipt is not typed"
            )
        try:
            self.production_result.__post_init__()
        except (AttributeError, DomainValidationError, TypeError, ValueError) as exc:
            raise CohortAnalysisWorkPlanError(
                "analysis work production receipt is structurally invalid"
            ) from exc
        if (
            self.production_result.engine_write_permission_requested
            or self.production_result.slice_result.mode != "dry-run-read-only"
        ):
            raise CohortAnalysisWorkPlanError(
                "analysis work planning requires a dry read-only production receipt"
            )
        if not isinstance(self.policy, CohortAnalysisWorkPolicy):
            raise CohortAnalysisWorkPlanError("analysis work policy is not typed")
        self.policy.__post_init__()
        if (
            type(self.players) is not tuple
            or not 1 <= len(self.players) <= MAX_COHORT_PLAYERS
            or any(not isinstance(item, CohortPlayerAnalysisWork) for item in self.players)
        ):
            raise CohortAnalysisWorkPlanError("analysis work players are invalid")
        for item in self.players:
            item.__post_init__()
        if self.players != tuple(sorted(self.players, key=lambda item: item.username)):
            raise CohortAnalysisWorkPlanError("analysis work players are not canonical")
        performance_plan = self.production_result.slice_result.slice_plan.performance_plan
        manifest = self.production_result.slice_result.slice_plan.analysis_manifest
        if tuple(item.username for item in self.players) != tuple(
            item.username for item in manifest.players
        ):
            raise CohortAnalysisWorkPlanError(
                "analysis work players differ from analysis manifest"
            )
        for item in self.players:
            sources, selected, complete, pending = _performance_partition(
                performance_plan,
                item.username,
            )
            if (
                item.source_plan_ids
                != tuple(sorted(source._unchecked_source_plan_id for source in sources))
                or item.selected_game_ids != selected
                or item.performance_complete_game_ids != complete
                or item.performance_pending_game_ids != pending
            ):
                raise CohortAnalysisWorkPlanError(
                    "analysis work player differs from retained performance plan"
                )
        eligible = tuple(
            sorted(
                (
                    item
                    for item in self.players
                    if item.derivation_work_game_ids
                    and len(item.derivation_work_game_ids)
                    <= self.policy.max_derivation_games_per_unit
                ),
                key=lambda item: (len(item.derivation_work_game_ids), item.username),
            )
        )
        selected = eligible[: self.policy.max_derivation_player_units]
        expected_ranks = {
            item.username: index + 1 for index, item in enumerate(selected)
        }
        for item in self.players:
            if item.username in expected_ranks:
                expected_status = "selected-derivation"
            elif item.provenance_deferred_game_ids:
                expected_status = "blocked-performance-provenance"
            elif not item.derivation_work_game_ids:
                expected_status = "not-required"
            elif len(item.derivation_work_game_ids) > (
                self.policy.max_derivation_games_per_unit
            ):
                expected_status = "deferred-derivation-game-bound"
            else:
                expected_status = "deferred-derivation-policy-cap"
            if (
                item.selection_status != expected_status
                or item.selection_rank != expected_ranks.get(item.username)
            ):
                raise CohortAnalysisWorkPlanError(
                    "analysis player selection differs from policy"
                )
        if (
            type(self.engine_windows) is not tuple
            or len(self.engine_windows) > self.policy.max_engine_windows
            or any(
                not isinstance(item, CohortEngineWindowWork)
                for item in self.engine_windows
            )
        ):
            raise CohortAnalysisWorkPlanError("analysis engine queue is invalid")
        for item in self.engine_windows:
            item.__post_init__()
        source_windows = self.production_result.slice_result.slice_plan.windows
        if len(source_windows) != len(self.engine_windows):
            raise CohortAnalysisWorkPlanError(
                "analysis engine queue differs from slice selection"
            )
        expected_queue = _expected_engine_queue_status(self.players)
        for index, (work, source) in enumerate(zip(self.engine_windows, source_windows)):
            if work._mapping() != CohortEngineWindowWork(
                rank=index + 1,
                username=source.username,
                month=source.month,
                bundle_id=source.bundle_id,
                game_offset=source.game_offset,
                window_id=source.window_id,
                persistence_route=source.persistence_route,
                pending_game_ids=source.pending_game_ids,
                requested_positions_upper_bound=(
                    source.requested_positions_upper_bound
                ),
                queue_status=expected_queue,
            )._mapping():
                raise CohortAnalysisWorkPlanError(
                    "analysis engine queue differs from retained window"
                )
        if self.recommended_stage != _recommended_stage(self.players):
            raise CohortAnalysisWorkPlanError(
                "analysis recommended stage differs from coverage"
            )
        _canonical_ids(self.blockers, "analysis work blockers", maximum=16)
        if self.blockers != _plan_blockers(self.players):
            raise CohortAnalysisWorkPlanError(
                "analysis work blockers differ from coverage"
            )

    def _coverage_mapping(self) -> dict[str, object]:
        selected_entries = sum(len(item.selected_game_ids) for item in self.players)
        selected_unique = {
            game_id for item in self.players for game_id in item.selected_game_ids
        }
        selected_derivation = tuple(
            item
            for item in self.players
            if item.selection_status == "selected-derivation"
        )
        current_validated = sum(
            len(item.validated_derived_game_ids) for item in self.players
        )
        selected_derivation_entries = sum(
            len(item.derivation_work_game_ids) for item in selected_derivation
        )
        selected_derivation_ids = {
            game_id
            for item in selected_derivation
            for game_id in item.derivation_work_game_ids
        }
        current_validated_ids = {
            game_id
            for item in self.players
            for game_id in item.validated_derived_game_ids
        }
        before = {
            "classification_missing_player_game_entries": sum(
                len(item.missing_classification_game_ids) for item in self.players
            ),
            "derivation_work_player_game_entries": sum(
                len(item.derivation_work_game_ids) for item in self.players
            ),
            "move_missing_player_game_entries": sum(
                len(item.missing_move_game_ids) for item in self.players
            ),
            "performance_complete_player_game_entries": sum(
                len(item.performance_complete_game_ids) for item in self.players
            ),
            "performance_pending_player_game_entries": sum(
                len(item.performance_pending_game_ids) for item in self.players
            ),
            "provenance_deferred_player_game_entries": sum(
                len(item.provenance_deferred_game_ids) for item in self.players
            ),
            "selected_player_game_entries": selected_entries,
            "selected_unique_source_games": len(selected_unique),
            "validated_derived_player_game_entries": current_validated,
        }
        conditional = {
            "condition": (
                "all selected run derivations persist without error and pass "
                "complete typed replay"
            ),
            "performance_pending_player_game_entries": before[
                "performance_pending_player_game_entries"
            ],
            "selected_derivation_player_game_entries": selected_derivation_entries,
            "selected_derivation_unique_source_games": len(selected_derivation_ids),
            "validated_derived_player_game_entries": (
                current_validated + selected_derivation_entries
            ),
            "validated_derived_unique_source_games": len(
                current_validated_ids | selected_derivation_ids
            ),
        }
        largest = max(
            self.players,
            key=lambda item: (len(item.selected_game_ids), item.username),
        )
        largest_derivation = max(
            self.players,
            key=lambda item: (len(item.derivation_work_game_ids), item.username),
        )
        return {
            "before": before,
            "concentration": {
                "largest_derivation_player": largest_derivation.username,
                "largest_derivation_player_game_entries": len(
                    largest_derivation.derivation_work_game_ids
                ),
                "largest_selected_player": largest.username,
                "largest_selected_player_game_entries": len(largest.selected_game_ids),
                "largest_selected_player_share_millionths": (
                    0
                    if selected_entries == 0
                    else len(largest.selected_game_ids) * 1_000_000 // selected_entries
                ),
                "player_game_entries_are_independent": False,
                "raw_game_count_is_effective_sample_size": False,
            },
            "conditional_after_selected_derivation": conditional,
        }

    def _content_mapping(self) -> dict[str, object]:
        performance_plan = self.production_result.slice_result.slice_plan.performance_plan
        manifest = self.production_result.slice_result.slice_plan.analysis_manifest
        return {
            "blockers": list(self.blockers),
            "contract_version": self.contract_version,
            "coverage": self._coverage_mapping(),
            "engine_windows": [item._mapping() for item in self.engine_windows],
            "players": [item._mapping() for item in self.players],
            "policy": self.policy.to_mapping(),
            "recommended_stage": self.recommended_stage,
            "source_receipts": {
                "engine_config_id": manifest.engine.contract.config_id,
                "expanded_source_contract_id": (
                    self.production_result.source_contract._unchecked_contract_id
                ),
                "move_vocabulary_id": manifest.analysis.move_vocabulary_id,
                "opening_corpus_id": manifest.analysis.opening_corpus_id,
                "performance_routing_policy_id": performance_plan.policy.policy_id,
                "source_plan_ids": [
                    item._unchecked_source_plan_id for item in performance_plan.sources
                ],
            },
        }

    @property
    def _unchecked_plan_id(self) -> str:
        return semantic_id(self.contract_version, self._content_mapping())

    def _unchecked_mapping(self) -> dict[str, object]:
        return {
            "claim_boundary": {
                "analysis_clone_paths_published": False,
                "analysis_clone_writes": 0,
                "automatic_execution_authorized": False,
                "candidate_inventory_rebuilt": False,
                "derivation_executed": False,
                "engine_invoked": False,
                "fitting_or_scoring": False,
                "holdout_consumed": False,
                "network_requests": 0,
                "outcomes_used_for_ranking_or_stopping": False,
                "projected_completion_is_observed_evidence": False,
                "source_replay_required_for_public_emission": True,
                "training_rows_created": False,
            },
            "plan_id": self._unchecked_plan_id,
            **self._content_mapping(),
        }

    @property
    def plan_id(self) -> str:
        validate_cohort_analysis_work_plan(self)
        return self._unchecked_plan_id

    def to_mapping(self) -> dict[str, object]:
        rebuilt = validate_cohort_analysis_work_plan(self)
        return rebuilt._unchecked_mapping()


def _build_cohort_analysis_work_plan_from_validated_production(
    production_result: CohortPerformanceProductionSliceResult,
    policy: CohortAnalysisWorkPolicy,
) -> CohortAnalysisWorkPlan:
    """Build after the caller has established the complete production replay."""

    production_result.__post_init__()
    policy.__post_init__()
    if (
        production_result.engine_write_permission_requested
        or production_result.slice_result.mode != "dry-run-read-only"
    ):
        raise CohortAnalysisWorkPlanError(
            "analysis work planning accepts only a dry read-only production result"
        )
    slice_plan = production_result.slice_result.slice_plan
    if slice_plan.slice_policy.max_windows_per_invocation != policy.max_engine_windows:
        raise CohortAnalysisWorkPlanError(
            "analysis work engine-window policy differs from production selection"
        )
    try:
        workspace_before = _slice_workspace_binding(slice_plan)
        replays = tuple(
            _audit_analysis_player(
                slice_plan.analysis_manifest,
                slice_plan.performance_plan,
                player,
            )
            for player in slice_plan.analysis_manifest.players
        )
        workspace_after = _slice_workspace_binding(slice_plan)
    except CohortAnalysisWorkPlanError:
        raise
    except (CohortPerformanceSliceError, DomainValidationError, OSError, TypeError, ValueError) as exc:
        raise CohortAnalysisWorkPlanError(
            "analysis work clone replay failed"
        ) from exc
    if workspace_before != workspace_after:
        raise CohortAnalysisWorkPlanError(
            "analysis clone workspace changed during work planning"
        )
    players = _selected_player_rows(replays, policy)
    engine_windows = _engine_rows(production_result, players)
    if any(item.performance_pending_game_ids for item in players) and not engine_windows:
        raise CohortAnalysisWorkPlanError(
            "performance-pending coverage produced no bounded engine window"
        )
    plan = CohortAnalysisWorkPlan(
        production_result=production_result,
        policy=policy,
        players=players,
        engine_windows=engine_windows,
        recommended_stage=_recommended_stage(players),
        blockers=_plan_blockers(players),
    )
    raw = (canonical_json(plan._unchecked_mapping()) + "\n").encode("utf-8")
    if len(raw) > policy.max_plan_bytes:
        raise CohortAnalysisWorkPlanError("analysis work plan exceeds its byte bound")
    return plan


def build_cohort_analysis_work_plan(
    production_result: CohortPerformanceProductionSliceResult,
    *,
    policy: CohortAnalysisWorkPolicy = DEFAULT_COHORT_ANALYSIS_WORK_POLICY,
) -> CohortAnalysisWorkPlan:
    """Replay an authenticated dry production result into exact planned work."""

    if not isinstance(policy, CohortAnalysisWorkPolicy):
        raise CohortAnalysisWorkPlanError("analysis work policy is not typed")
    try:
        policy.__post_init__()
    except CohortAnalysisWorkPlanError:
        raise
    except (AttributeError, TypeError, ValueError) as exc:
        raise CohortAnalysisWorkPlanError(
            "analysis work policy preflight failed"
        ) from exc
    try:
        validated = validate_cohort_performance_production_slice_result(
            production_result
        )
    except (DomainValidationError, AttributeError, TypeError, ValueError) as exc:
        raise CohortAnalysisWorkPlanError(
            "analysis work input production replay failed"
        ) from exc
    return _build_cohort_analysis_work_plan_from_validated_production(
        validated,
        policy,
    )


def validate_cohort_analysis_work_plan(
    value: CohortAnalysisWorkPlan,
) -> CohortAnalysisWorkPlan:
    """Fail closed unless the retained production, clone, and policy replay."""

    if not isinstance(value, CohortAnalysisWorkPlan):
        raise CohortAnalysisWorkPlanError("analysis work plan is not typed")
    try:
        value.__post_init__()
        production_result = validate_cohort_performance_production_slice_result(
            value.production_result
        )
        rebuilt = _build_cohort_analysis_work_plan_from_validated_production(
            production_result,
            value.policy,
        )
    except CohortAnalysisWorkPlanError:
        raise
    except (AttributeError, DomainValidationError, OSError, TypeError, ValueError) as exc:
        raise CohortAnalysisWorkPlanError(
            "analysis work plan complete replay failed"
        ) from exc
    if rebuilt._content_mapping() != value._content_mapping():
        raise CohortAnalysisWorkPlanError(
            "analysis work plan differs from complete clone replay"
        )
    return rebuilt


def render_cohort_analysis_work_plan_bytes(value: CohortAnalysisWorkPlan) -> bytes:
    """Render canonical bytes only after the complete public replay boundary."""

    rebuilt = validate_cohort_analysis_work_plan(value)
    raw = (canonical_json(rebuilt._unchecked_mapping()) + "\n").encode("utf-8")
    if len(raw) > rebuilt.policy.max_plan_bytes:
        raise CohortAnalysisWorkPlanError("analysis work plan exceeds its byte bound")
    return raw


def _fresh_production_result(
    base_manifest: CohortManifest,
    binding_policy: CandidateExpansionSourceBindingPolicy,
    operator_store_bindings: Mapping[str, Path],
    clone_root: Path,
    policy: CohortAnalysisWorkPolicy,
) -> CohortPerformanceProductionSliceResult:
    with production_module._capture_production_results() as captured:
        result = production_module.run_cohort_performance_production_slice_from_frozen_inputs(
            base_manifest,
            binding_policy,
            operator_store_bindings,
            clone_root,
            max_windows=policy.max_engine_windows,
            permissions=CohortPerformanceProductionSlicePermissions(
                allow_engine_writes=False
            ),
        )
    matching = tuple(item for item in captured if item.result is result)
    if len(matching) != 1:
        raise CohortAnalysisWorkPlanError(
            "analysis work input did not emit one fresh production witness"
        )
    return result


def build_cohort_analysis_work_plan_from_frozen_inputs(
    base_manifest: CohortManifest,
    binding_policy: CandidateExpansionSourceBindingPolicy,
    operator_store_bindings: Mapping[str, Path],
    clone_root: Path,
    *,
    policy: CohortAnalysisWorkPolicy = DEFAULT_COHORT_ANALYSIS_WORK_POLICY,
) -> CohortAnalysisWorkPlan:
    """Rebuild all frozen inputs once, then audit the existing analysis copies."""

    if not isinstance(policy, CohortAnalysisWorkPolicy):
        raise CohortAnalysisWorkPlanError("analysis work policy is not typed")
    try:
        policy.__post_init__()
    except CohortAnalysisWorkPlanError:
        raise
    except (AttributeError, TypeError, ValueError) as exc:
        raise CohortAnalysisWorkPlanError(
            "analysis work policy preflight failed"
        ) from exc
    try:
        with routing_module._reuse_validated_performance_source_replays():
            result = _fresh_production_result(
                base_manifest,
                binding_policy,
                operator_store_bindings,
                clone_root,
                policy,
            )
            return _build_cohort_analysis_work_plan_from_validated_production(
                result,
                policy,
            )
    except CohortAnalysisWorkPlanError:
        raise
    except (DomainValidationError, OSError, TypeError, ValueError) as exc:
        raise CohortAnalysisWorkPlanError(
            "analysis work scoped source replay failed"
        ) from exc


def _build_cohort_analysis_work_plan_mapping_from_frozen_inputs(
    base_manifest: CohortManifest,
    binding_policy: CandidateExpansionSourceBindingPolicy,
    operator_store_bindings: Mapping[str, Path],
    clone_root: Path,
    *,
    policy: CohortAnalysisWorkPolicy = DEFAULT_COHORT_ANALYSIS_WORK_POLICY,
) -> Mapping[str, object]:
    """Private same-call CLI projection without a redundant full replay."""

    plan = build_cohort_analysis_work_plan_from_frozen_inputs(
        base_manifest,
        binding_policy,
        operator_store_bindings,
        clone_root,
        policy=policy,
    )
    return plan._unchecked_mapping()


__all__ = [
    "COHORT_ANALYSIS_WORK_PLAN_VERSION",
    "COHORT_ANALYSIS_WORK_POLICY_VERSION",
    "DEFAULT_COHORT_ANALYSIS_WORK_POLICY",
    "CohortAnalysisWorkPlan",
    "CohortAnalysisWorkPlanError",
    "CohortAnalysisWorkPolicy",
    "CohortDerivationRunAudit",
    "CohortEngineWindowWork",
    "CohortPlayerAnalysisWork",
    "build_cohort_analysis_work_plan",
    "build_cohort_analysis_work_plan_from_frozen_inputs",
    "render_cohort_analysis_work_plan_bytes",
    "validate_cohort_analysis_work_plan",
]
