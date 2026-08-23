"""Source-replayed routing for cohort performance persistence.

This additive boundary leaves the legacy cohort manifest and plan untouched.
It resolves every exact manifest source through the registered source adapter,
then routes strict-compatible full-month sources to the legacy v1 writer and
routes overlap/exclusion full-month sources plus standard subsets to the
source-replayed v2 writer. Planning is read-only; engine work requires a
separate explicit permission.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Final, Iterator, Protocol

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.chesscom_bundle_contracts import (
    CHESSCOM_LEGACY_FULL_MONTH_REPLAY_V1,
    CHESSCOM_STANDARD_SUBSET_REPLAY_V1,
    chesscom_bundle_contract_registry_id,
)
from probability_lab.cohort import (
    CohortBatchWindow,
    CohortManifest,
    CohortPlan,
    CohortPlayerPlan,
    CohortSource,
    load_cohort_manifest,
)
from probability_lab.domain import DomainValidationError, utc_text
from probability_lab.performance import (
    DEFAULT_WDL_LOSS_THRESHOLDS,
    DEFAULT_WINNING_EXPECTATION,
    MAX_PERFORMANCE_BATCH_GAMES,
    MAX_PERFORMANCE_BATCH_POSITIONS,
    CompleteStockfishPerformanceEngine,
    PerformanceSourceExclusion,
    PerformanceSourceSelector,
    ValidatedPerformanceGame,
    ValidatedPerformanceSourceBundle,
    _performance_source_database_generation,
    _performance_source_generation,
    _read_validated_performance_source_bundle_with_inventory_receipt,
)
from probability_lab.performance_evidence import (
    PerformanceRecordResult,
    PerformanceSourceRecordResult,
    _plan_performance_batch_from_validated_source,
    _plan_performance_source_batch_from_validated_receipt,
    plan_performance_batch,
    plan_performance_source_batch,
    run_performance_batch,
    run_performance_source_batch,
)
from probability_lab.performance_persistence_contracts import (
    DEFAULT_PERFORMANCE_PERSISTENCE_POLICY_V2,
    PERFORMANCE_SOURCE_RECEIPT_VERSION,
    PerformancePersistencePolicyV2,
    build_performance_source_persistence_receipt,
)
from probability_lab.performance_run_contracts import (
    PERFORMANCE_RUN_ID_RE,
    PERFORMANCE_RUN_V1_NAMESPACE,
    PERFORMANCE_RUN_V2_NAMESPACE,
)
from probability_lab.performance_replay import read_persisted_performance_runs
from probability_lab.stockfish import StockfishConfig


COHORT_PERFORMANCE_ROUTING_POLICY_VERSION: Final = (
    "chess-cohort-performance-routing-policy-v2"
)
COHORT_PERFORMANCE_PLAN_VERSION: Final = (
    "chess-cohort-performance-routing-plan-v2"
)
COHORT_PERFORMANCE_PLAN_ARTIFACT_VERSION: Final = (
    "chess-cohort-performance-routing-plan-artifact-v2"
)
LEGACY_PERFORMANCE_PERSISTENCE_V1: Final = "legacy-performance-persistence-v1"
SOURCE_REPLAYED_PERFORMANCE_PERSISTENCE_V2: Final = (
    "source-replayed-performance-persistence-v2"
)
LEGACY_STRICT_BATCH_COMPATIBLE_V1: Final = (
    "legacy-strict-batch-compatible-v1"
)
LEGACY_SOURCE_REPLAY_REQUIRED_V1: Final = (
    "legacy-overlap-or-typed-exclusion-v1"
)
STANDARD_SUBSET_SOURCE_REPLAY_REQUIRED_V1: Final = (
    "standard-subset-source-replay-v1"
)
MAX_COHORT_ROUTING_SOURCES: Final = 384
MAX_COHORT_ROUTING_WINDOWS: Final = 1_280
MAX_COHORT_ROUTING_PLAN_BYTES: Final = 16 * 1024 * 1024


class CohortPerformanceRoutingError(DomainValidationError):
    """A cohort source cannot be deterministically routed or replayed."""


_StoreGeneration = tuple[int, int, int, int, int, int, int]
_SourceReplayGeneration = tuple[
    _StoreGeneration,
    _StoreGeneration,
    _StoreGeneration,
]
_SourceGenerationKey = tuple[Path, str, str]
_SourceReplayKey = tuple[
    Path,
    str,
    int,
    int,
    str,
    str,
    str,
    str,
    str,
    str,
    str,
    int,
]


def _source_store_generation(path: Path) -> _StoreGeneration:
    """Return one direct, owner-bound, sidecar-free source DB generation."""

    try:
        return _performance_source_database_generation(path)
    except (DomainValidationError, OSError, TypeError, ValueError) as exc:
        raise CohortPerformanceRoutingError(
            "scoped source replay store generation is invalid"
        ) from exc


def _source_replay_generation(
    path: Path,
    source: CohortSource,
) -> _SourceReplayGeneration:
    """Bind the store plus exact JSON and PGN raw observations."""

    return _source_replay_generation_from_hashes(
        path,
        json_content_hash=source.json_content_hash,
        pgn_content_hash=source.pgn_content_hash,
    )


def _source_replay_generation_from_hashes(
    path: Path,
    *,
    json_content_hash: str,
    pgn_content_hash: str,
) -> _SourceReplayGeneration:
    """Bind one exact source generation from its retained raw hashes."""

    try:
        return _performance_source_generation(
            path,
            json_content_hash=json_content_hash,
            pgn_content_hash=pgn_content_hash,
        )
    except (DomainValidationError, OSError, TypeError, ValueError) as exc:
        raise CohortPerformanceRoutingError(
            "scoped source replay evidence generation is invalid"
        ) from exc


def _source_generation_key(
    path: Path,
    source: CohortSource,
) -> _SourceGenerationKey:
    return path, source.json_content_hash, source.pgn_content_hash


def _source_replay_key(
    store_path: Path,
    username: str,
    source: CohortSource,
) -> _SourceReplayKey:
    return (
        store_path,
        username,
        source.year,
        source.month,
        source.bundle_id,
        source.json_acquisition_id,
        source.pgn_acquisition_id,
        source.json_content_hash,
        source.pgn_content_hash,
        source.json_retrieved_at_utc,
        source.pgn_retrieved_at_utc,
        source.game_count,
    )


@dataclass(frozen=True, slots=True)
class _ScopedSourceReplayEntry:
    generation: _SourceReplayGeneration
    source: ValidatedPerformanceSourceBundle


@dataclass(slots=True)
class _ScopedSourceReplayPool:
    """Bounded, lexical reuse of exact source replays; never a public receipt."""

    entries: dict[_SourceReplayKey, _ScopedSourceReplayEntry] = field(
        default_factory=dict
    )
    generations: dict[_SourceGenerationKey, _SourceReplayGeneration] = field(
        default_factory=dict
    )
    generation_sources: dict[_SourceGenerationKey, CohortSource] = field(
        default_factory=dict
    )
    hit_count: int = 0
    miss_count: int = 0

    def observe_generation(
        self,
        path: Path,
        source: CohortSource,
    ) -> _SourceReplayGeneration:
        generation_key = _source_generation_key(path, source)
        current = _source_replay_generation(path, source)
        expected = self.generations.get(generation_key)
        if expected is None:
            if len(self.generations) >= MAX_COHORT_ROUTING_SOURCES * 2:
                raise CohortPerformanceRoutingError(
                    "scoped source replay store count exceeds its bound"
                )
            self.generations[generation_key] = current
            self.generation_sources[generation_key] = source
        elif current != expected:
            raise CohortPerformanceRoutingError(
                "source store changed during scoped authenticated replay reuse"
            )
        return current

    def verify_exit(self) -> None:
        if len(self.entries) > MAX_COHORT_ROUTING_SOURCES * 2:
            raise CohortPerformanceRoutingError(
                "scoped source replay entry count exceeds its bound"
            )
        if set(self.generation_sources) != set(self.generations):
            raise CohortPerformanceRoutingError(
                "scoped source replay generation sources are inconsistent"
            )
        for generation_key, expected in sorted(
            self.generations.items(),
            key=lambda item: tuple(str(value) for value in item[0]),
        ):
            path = generation_key[0]
            if _source_replay_generation(
                path,
                self.generation_sources[generation_key],
            ) != expected:
                raise CohortPerformanceRoutingError(
                    "source store changed before scoped replay release"
                )


_SCOPED_SOURCE_REPLAY_POOL: ContextVar[_ScopedSourceReplayPool | None] = (
    ContextVar("cohort_scoped_source_replay_pool", default=None)
)


@contextmanager
def _reuse_validated_performance_source_replays() -> Iterator[
    _ScopedSourceReplayPool
]:
    """Reuse exact bundle DTOs only inside one fully checked call stack.

    Public builders and validators never open this scope. The frozen-input
    work-plan orchestrator uses it to avoid reparsing identical PGNs while the
    direct store generation remains unchanged. Every observed store is checked
    again on release, including when the operation itself fails.
    """

    if _SCOPED_SOURCE_REPLAY_POOL.get() is not None:
        raise CohortPerformanceRoutingError(
            "scoped source replay reuse cannot be nested"
        )
    pool = _ScopedSourceReplayPool()
    token = _SCOPED_SOURCE_REPLAY_POOL.set(pool)
    try:
        try:
            yield pool
        except Exception as primary:
            try:
                pool.verify_exit()
            except Exception as postcondition:
                failures = ExceptionGroup(
                    "source replay operation and release checks failed",
                    [primary, postcondition],
                )
                raise CohortPerformanceRoutingError(
                    "scoped source replay operation and release failed"
                ) from failures
            raise
        else:
            try:
                pool.verify_exit()
            except Exception as postcondition:
                raise CohortPerformanceRoutingError(
                    "scoped source replay release failed"
                ) from postcondition
    finally:
        _SCOPED_SOURCE_REPLAY_POOL.reset(token)


@dataclass(frozen=True, slots=True)
class CohortPerformanceRoute:
    """One exact source-strategy to persistence-writer decision."""

    source_replay_strategy: str
    selection_condition: str
    persistence_route: str
    run_namespace: str

    def __post_init__(self) -> None:
        expected = {
            (
                CHESSCOM_LEGACY_FULL_MONTH_REPLAY_V1,
                LEGACY_STRICT_BATCH_COMPATIBLE_V1,
            ): (
                LEGACY_PERFORMANCE_PERSISTENCE_V1,
                PERFORMANCE_RUN_V1_NAMESPACE,
            ),
            (
                CHESSCOM_LEGACY_FULL_MONTH_REPLAY_V1,
                LEGACY_SOURCE_REPLAY_REQUIRED_V1,
            ): (
                SOURCE_REPLAYED_PERFORMANCE_PERSISTENCE_V2,
                PERFORMANCE_RUN_V2_NAMESPACE,
            ),
            (
                CHESSCOM_STANDARD_SUBSET_REPLAY_V1,
                STANDARD_SUBSET_SOURCE_REPLAY_REQUIRED_V1,
            ): (
                SOURCE_REPLAYED_PERFORMANCE_PERSISTENCE_V2,
                PERFORMANCE_RUN_V2_NAMESPACE,
            ),
        }
        if expected.get(
            (self.source_replay_strategy, self.selection_condition)
        ) != (
            self.persistence_route,
            self.run_namespace,
        ):
            raise CohortPerformanceRoutingError(
                "cohort performance route is not a frozen policy decision"
            )

    def _unchecked_mapping(self) -> dict[str, object]:
        return {
            "persistence_route": self.persistence_route,
            "run_namespace": self.run_namespace,
            "selection_condition": self.selection_condition,
            "source_replay_strategy": self.source_replay_strategy,
        }

    @property
    def route_id(self) -> str:
        self.__post_init__()
        return semantic_id(
            "chess-cohort-performance-route-v2",
            self._unchecked_mapping(),
        )


_FROZEN_ROUTES: Final = tuple(
    sorted(
        (
            CohortPerformanceRoute(
                source_replay_strategy=CHESSCOM_LEGACY_FULL_MONTH_REPLAY_V1,
                selection_condition=LEGACY_STRICT_BATCH_COMPATIBLE_V1,
                persistence_route=LEGACY_PERFORMANCE_PERSISTENCE_V1,
                run_namespace=PERFORMANCE_RUN_V1_NAMESPACE,
            ),
            CohortPerformanceRoute(
                source_replay_strategy=CHESSCOM_LEGACY_FULL_MONTH_REPLAY_V1,
                selection_condition=LEGACY_SOURCE_REPLAY_REQUIRED_V1,
                persistence_route=SOURCE_REPLAYED_PERFORMANCE_PERSISTENCE_V2,
                run_namespace=PERFORMANCE_RUN_V2_NAMESPACE,
            ),
            CohortPerformanceRoute(
                source_replay_strategy=CHESSCOM_STANDARD_SUBSET_REPLAY_V1,
                selection_condition=STANDARD_SUBSET_SOURCE_REPLAY_REQUIRED_V1,
                persistence_route=SOURCE_REPLAYED_PERFORMANCE_PERSISTENCE_V2,
                run_namespace=PERFORMANCE_RUN_V2_NAMESPACE,
            ),
        ),
        key=lambda item: (
            item.source_replay_strategy,
            item.selection_condition,
        ),
    )
)


@dataclass(frozen=True, slots=True)
class CohortPerformanceRoutingPolicy:
    """The complete immutable scientific/operational routing table."""

    contract_version: str = COHORT_PERFORMANCE_ROUTING_POLICY_VERSION
    source_registry_id: str = chesscom_bundle_contract_registry_id()
    v2_persistence_policy: PerformancePersistencePolicyV2 = (
        DEFAULT_PERFORMANCE_PERSISTENCE_POLICY_V2
    )
    routes: tuple[CohortPerformanceRoute, ...] = _FROZEN_ROUTES

    def __post_init__(self) -> None:
        if self.contract_version != COHORT_PERFORMANCE_ROUTING_POLICY_VERSION:
            raise CohortPerformanceRoutingError(
                "cohort performance routing contract is unsupported"
            )
        if self.source_registry_id != chesscom_bundle_contract_registry_id():
            raise CohortPerformanceRoutingError(
                "cohort performance routing registry differs from the frozen registry"
            )
        if not isinstance(self.v2_persistence_policy, PerformancePersistencePolicyV2):
            raise CohortPerformanceRoutingError(
                "cohort performance routing v2 policy is not typed"
            )
        self.v2_persistence_policy.__post_init__()
        if not isinstance(self.routes, tuple) or self.routes != _FROZEN_ROUTES:
            raise CohortPerformanceRoutingError(
                "cohort performance routing table differs from the frozen table"
            )
        for route in self.routes:
            if not isinstance(route, CohortPerformanceRoute):
                raise CohortPerformanceRoutingError(
                    "cohort performance route is not typed"
                )
            route.__post_init__()

    def _unchecked_mapping(self) -> dict[str, object]:
        return {
            "contract_version": self.contract_version,
            "routes": [
                {"route_id": item.route_id, **item._unchecked_mapping()}
                for item in self.routes
            ],
            "source_registry_id": self.source_registry_id,
            "v2_persistence_policy_id": self.v2_persistence_policy.policy_id,
        }

    @property
    def policy_id(self) -> str:
        self.__post_init__()
        return semantic_id(
            COHORT_PERFORMANCE_ROUTING_POLICY_VERSION,
            self._unchecked_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        self.__post_init__()
        mapping = self._unchecked_mapping()
        return {
            "policy_id": semantic_id(
                COHORT_PERFORMANCE_ROUTING_POLICY_VERSION, mapping
            ),
            **mapping,
        }

    def route_for(self, source_replay_strategy: str) -> CohortPerformanceRoute:
        """Return the direct route for one registered source strategy.

        Legacy bundles that need source replay are selected through
        :meth:`route_for_source`, after their exact source facts are known.
        """

        self.__post_init__()
        expected_condition = {
            CHESSCOM_LEGACY_FULL_MONTH_REPLAY_V1: (
                LEGACY_STRICT_BATCH_COMPATIBLE_V1
            ),
            CHESSCOM_STANDARD_SUBSET_REPLAY_V1: (
                STANDARD_SUBSET_SOURCE_REPLAY_REQUIRED_V1
            ),
        }.get(source_replay_strategy)
        matches = tuple(
            item
            for item in self.routes
            if (
                item.source_replay_strategy == source_replay_strategy
                and item.selection_condition == expected_condition
            )
        )
        if len(matches) != 1:
            raise CohortPerformanceRoutingError(
                "source replay strategy has no exact persistence route"
            )
        return matches[0]

    def route_for_source(
        self,
        source: ValidatedPerformanceSourceBundle,
    ) -> CohortPerformanceRoute:
        """Resolve one route from replayed, outcome-independent source facts."""

        self.__post_init__()
        if not isinstance(source, ValidatedPerformanceSourceBundle):
            raise CohortPerformanceRoutingError(
                "cohort performance routing requires a typed source bundle"
            )
        source.__post_init__()
        strategy = source.contract.source_replay_strategy
        if strategy == CHESSCOM_LEGACY_FULL_MONTH_REPLAY_V1:
            condition = (
                LEGACY_SOURCE_REPLAY_REQUIRED_V1
                if source.exclusions or source.chronology_overlap_pair_count
                else LEGACY_STRICT_BATCH_COMPATIBLE_V1
            )
        elif strategy == CHESSCOM_STANDARD_SUBSET_REPLAY_V1:
            condition = STANDARD_SUBSET_SOURCE_REPLAY_REQUIRED_V1
        else:
            raise CohortPerformanceRoutingError(
                "source replay strategy has no exact persistence route"
            )
        matches = tuple(
            item
            for item in self.routes
            if (
                item.source_replay_strategy == strategy
                and item.selection_condition == condition
            )
        )
        if len(matches) != 1:
            raise CohortPerformanceRoutingError(
                "source facts have no exact persistence route"
            )
        return matches[0]


DEFAULT_COHORT_PERFORMANCE_ROUTING_POLICY: Final = (
    CohortPerformanceRoutingPolicy()
)


@dataclass(frozen=True, slots=True)
class CohortPerformanceExclusion:
    source_game_id: str
    reason_code: str
    start_time_utc: str
    end_time_utc: str

    def __post_init__(self) -> None:
        if not all(
            isinstance(item, str) and item
            for item in (
                self.source_game_id,
                self.reason_code,
                self.start_time_utc,
                self.end_time_utc,
            )
        ):
            raise CohortPerformanceRoutingError(
                "cohort performance exclusion is malformed"
            )

    def _unchecked_mapping(self) -> dict[str, object]:
        return {
            "end_time_utc": self.end_time_utc,
            "reason_code": self.reason_code,
            "source_game_id": self.source_game_id,
            "start_time_utc": self.start_time_utc,
        }


@dataclass(frozen=True, slots=True)
class CohortPerformanceWindowPlan:
    username: str
    bundle_id: str
    route_id: str
    persistence_route: str
    game_offset: int
    max_games: int
    selected_game_ids: tuple[str, ...]
    pending_game_ids: tuple[str, ...]
    requested_positions: int

    def __post_init__(self) -> None:
        if not all(
            isinstance(item, str) and item
            for item in (
                self.username,
                self.bundle_id,
                self.route_id,
                self.persistence_route,
            )
        ):
            raise CohortPerformanceRoutingError(
                "cohort performance window lineage is malformed"
            )
        if (
            type(self.game_offset) is not int
            or self.game_offset < 0
            or type(self.max_games) is not int
            or not 1 <= self.max_games <= MAX_PERFORMANCE_BATCH_GAMES
            or type(self.requested_positions) is not int
            or not 2
            <= self.requested_positions
            <= MAX_PERFORMANCE_BATCH_POSITIONS
        ):
            raise CohortPerformanceRoutingError(
                "cohort performance window bounds are invalid"
            )
        if (
            not isinstance(self.selected_game_ids, tuple)
            or len(self.selected_game_ids) != self.max_games
            or len(set(self.selected_game_ids)) != len(self.selected_game_ids)
            or not all(
                isinstance(item, str) and item for item in self.selected_game_ids
            )
        ):
            raise CohortPerformanceRoutingError(
                "cohort performance window selection is invalid"
            )
        if (
            not isinstance(self.pending_game_ids, tuple)
            or len(set(self.pending_game_ids)) != len(self.pending_game_ids)
            or self.pending_game_ids
            != tuple(
                item
                for item in self.selected_game_ids
                if item in set(self.pending_game_ids)
            )
        ):
            raise CohortPerformanceRoutingError(
                "cohort performance pending selection is invalid"
            )

    def _unchecked_selection_mapping(self) -> dict[str, object]:
        return {
            "bundle_id": self.bundle_id,
            "game_offset": self.game_offset,
            "max_games": self.max_games,
            "persistence_route": self.persistence_route,
            "requested_positions": self.requested_positions,
            "route_id": self.route_id,
            "selected_game_ids": list(self.selected_game_ids),
            "username": self.username,
        }

    @property
    def _unchecked_window_id(self) -> str:
        return semantic_id(
            "chess-cohort-routed-performance-window-v1",
            self._unchecked_selection_mapping(),
        )

    def _unchecked_mapping(self) -> dict[str, object]:
        return {
            **self._unchecked_selection_mapping(),
            "pending_game_ids": list(self.pending_game_ids),
            "window_id": self._unchecked_window_id,
        }


@dataclass(frozen=True, slots=True)
class CohortPerformanceSourcePlan:
    username: str
    month: str
    bundle_id: str
    json_acquisition_id: str
    pgn_acquisition_id: str
    source_contract_id: str
    source_replay_strategy: str
    source_replay_receipt_id: str
    route: CohortPerformanceRoute
    admitted_standard_game_count: int
    selected_game_count: int
    excluded_game_count: int
    quarantined_source_game_count: int
    chronology_overlap_pair_count: int
    exclusions: tuple[CohortPerformanceExclusion, ...]
    windows: tuple[CohortPerformanceWindowPlan, ...]

    def __post_init__(self) -> None:
        if not all(
            isinstance(item, str) and item
            for item in (
                self.username,
                self.month,
                self.bundle_id,
                self.json_acquisition_id,
                self.pgn_acquisition_id,
                self.source_contract_id,
                self.source_replay_strategy,
                self.source_replay_receipt_id,
            )
        ):
            raise CohortPerformanceRoutingError(
                "cohort performance source lineage is malformed"
            )
        if not self.source_replay_receipt_id.startswith(
            f"{PERFORMANCE_SOURCE_RECEIPT_VERSION}:"
        ):
            raise CohortPerformanceRoutingError(
                "cohort performance source receipt identity is malformed"
            )
        if not isinstance(self.route, CohortPerformanceRoute):
            raise CohortPerformanceRoutingError(
                "cohort performance source route is not typed"
            )
        self.route.__post_init__()
        if self.route.source_replay_strategy != self.source_replay_strategy:
            raise CohortPerformanceRoutingError(
                "cohort performance source route and replay strategy differ"
            )
        counts = (
            self.admitted_standard_game_count,
            self.selected_game_count,
            self.excluded_game_count,
            self.quarantined_source_game_count,
            self.chronology_overlap_pair_count,
        )
        if any(type(value) is not int or value < 0 for value in counts):
            raise CohortPerformanceRoutingError(
                "cohort performance source coverage is invalid"
            )
        if (
            self.selected_game_count + self.excluded_game_count
            != self.admitted_standard_game_count
        ):
            raise CohortPerformanceRoutingError(
                "cohort performance source adaptation is not conserved"
            )
        if self.source_replay_strategy == CHESSCOM_LEGACY_FULL_MONTH_REPLAY_V1:
            expected_condition = (
                LEGACY_SOURCE_REPLAY_REQUIRED_V1
                if self.excluded_game_count or self.chronology_overlap_pair_count
                else LEGACY_STRICT_BATCH_COMPATIBLE_V1
            )
        elif self.source_replay_strategy == CHESSCOM_STANDARD_SUBSET_REPLAY_V1:
            expected_condition = STANDARD_SUBSET_SOURCE_REPLAY_REQUIRED_V1
        else:
            raise CohortPerformanceRoutingError(
                "cohort performance source replay strategy is unsupported"
            )
        if self.route.selection_condition != expected_condition:
            raise CohortPerformanceRoutingError(
                "cohort performance route differs from exact source adaptation facts"
            )
        if not isinstance(self.exclusions, tuple) or any(
            not isinstance(item, CohortPerformanceExclusion)
            for item in self.exclusions
        ):
            raise CohortPerformanceRoutingError(
                "cohort performance exclusions are not typed"
            )
        for item in self.exclusions:
            item.__post_init__()
        if len(self.exclusions) != self.excluded_game_count or len(
            {item.source_game_id for item in self.exclusions}
        ) != len(self.exclusions):
            raise CohortPerformanceRoutingError(
                "cohort performance exclusion coverage is inconsistent"
            )
        if not isinstance(self.windows, tuple) or any(
            not isinstance(item, CohortPerformanceWindowPlan)
            for item in self.windows
        ):
            raise CohortPerformanceRoutingError(
                "cohort performance windows are not typed"
            )
        selected_ids: list[str] = []
        expected_offset = 0
        for item in self.windows:
            item.__post_init__()
            if (
                item.username != self.username
                or item.bundle_id != self.bundle_id
                or item.route_id != self.route.route_id
                or item.persistence_route != self.route.persistence_route
                or item.game_offset != expected_offset
            ):
                raise CohortPerformanceRoutingError(
                    "cohort performance window differs from its source"
                )
            selected_ids.extend(item.selected_game_ids)
            expected_offset += item.max_games
        if len(selected_ids) != self.selected_game_count or len(
            set(selected_ids)
        ) != len(selected_ids):
            raise CohortPerformanceRoutingError(
                "cohort performance source window coverage is inconsistent"
            )
        if set(selected_ids) & {
            item.source_game_id for item in self.exclusions
        }:
            raise CohortPerformanceRoutingError(
                "selected and excluded cohort source games overlap"
            )

    def _unchecked_selection_mapping(self) -> dict[str, object]:
        return {
            "admitted_standard_game_count": self.admitted_standard_game_count,
            "bundle_id": self.bundle_id,
            "chronology_overlap_pair_count": self.chronology_overlap_pair_count,
            "excluded_game_count": self.excluded_game_count,
            "exclusions": [item._unchecked_mapping() for item in self.exclusions],
            "json_acquisition_id": self.json_acquisition_id,
            "month": self.month,
            "pgn_acquisition_id": self.pgn_acquisition_id,
            "quarantined_source_game_count": self.quarantined_source_game_count,
            "route_id": self.route.route_id,
            "route_selection_condition": self.route.selection_condition,
            "selected_game_count": self.selected_game_count,
            "source_contract_id": self.source_contract_id,
            "source_replay_receipt_id": self.source_replay_receipt_id,
            "source_replay_strategy": self.source_replay_strategy,
            "username": self.username,
            "window_ids": [item._unchecked_window_id for item in self.windows],
        }

    @property
    def _unchecked_source_plan_id(self) -> str:
        return semantic_id(
            "chess-cohort-routed-performance-source-plan-v2",
            self._unchecked_selection_mapping(),
        )

    def _unchecked_mapping(self) -> dict[str, object]:
        return {
            **self._unchecked_selection_mapping(),
            "persistence_route": self.route.persistence_route,
            "run_namespace": self.route.run_namespace,
            "source_plan_id": self._unchecked_source_plan_id,
            "windows": [item._unchecked_mapping() for item in self.windows],
        }


@dataclass(frozen=True, slots=True)
class CohortPerformancePlan:
    """Current read-only routing snapshot; public emission replays its sources."""

    manifest: CohortManifest
    policy: CohortPerformanceRoutingPolicy
    sources: tuple[CohortPerformanceSourcePlan, ...]
    declared_game_count: int
    selected_game_count: int
    excluded_game_count: int
    pending_game_count: int
    total_positions: int

    def __post_init__(self) -> None:
        _validate_manifest_structure(self.manifest)
        if not isinstance(self.policy, CohortPerformanceRoutingPolicy):
            raise CohortPerformanceRoutingError(
                "cohort performance plan policy is not typed"
            )
        self.policy.__post_init__()
        if not isinstance(self.sources, tuple) or not 1 <= len(
            self.sources
        ) <= MAX_COHORT_ROUTING_SOURCES:
            raise CohortPerformanceRoutingError(
                "cohort performance source-plan count is outside the bound"
            )
        for source in self.sources:
            if not isinstance(source, CohortPerformanceSourcePlan):
                raise CohortPerformanceRoutingError(
                    "cohort performance source plan is not typed"
                )
            source.__post_init__()
        source_keys = tuple(
            (item.username, item.month, item.bundle_id) for item in self.sources
        )
        if source_keys != tuple(sorted(source_keys)) or len(set(source_keys)) != len(
            source_keys
        ):
            raise CohortPerformanceRoutingError(
                "cohort performance source plans are not canonical and unique"
            )
        windows = tuple(
            window for source in self.sources for window in source.windows
        )
        if len(windows) > MAX_COHORT_ROUTING_WINDOWS:
            raise CohortPerformanceRoutingError(
                "cohort performance windows exceed the artifact bound"
            )
        counts = (
            self.declared_game_count,
            self.selected_game_count,
            self.excluded_game_count,
            self.pending_game_count,
            self.total_positions,
        )
        if any(type(value) is not int or value < 0 for value in counts):
            raise CohortPerformanceRoutingError(
                "cohort performance aggregate coverage is invalid"
            )
        if (
            self.declared_game_count
            != self.selected_game_count + self.excluded_game_count
            or self.declared_game_count
            != sum(item.admitted_standard_game_count for item in self.sources)
            or self.selected_game_count
            != sum(item.selected_game_count for item in self.sources)
            or self.excluded_game_count
            != sum(item.excluded_game_count for item in self.sources)
            or self.pending_game_count
            != sum(len(item.pending_game_ids) for item in windows)
            or self.total_positions
            != sum(item.requested_positions for item in windows)
        ):
            raise CohortPerformanceRoutingError(
                "cohort performance aggregate coverage is inconsistent"
            )
        if self.declared_game_count > self.manifest.analysis.max_total_games:
            raise CohortPerformanceRoutingError(
                "cohort performance games exceed the manifest bound"
            )
        if self.total_positions > self.manifest.analysis.max_total_positions:
            raise CohortPerformanceRoutingError(
                "cohort performance positions exceed the manifest bound"
            )

    def _unchecked_plan_mapping(self) -> dict[str, object]:
        return {
            "declared_game_count": self.declared_game_count,
            "excluded_game_count": self.excluded_game_count,
            "manifest_id": self.manifest.manifest_id,
            "policy_id": self.policy.policy_id,
            "selected_game_count": self.selected_game_count,
            "source_plan_ids": [
                item._unchecked_source_plan_id for item in self.sources
            ],
            "total_positions": self.total_positions,
        }

    @property
    def _unchecked_plan_id(self) -> str:
        return semantic_id(
            COHORT_PERFORMANCE_PLAN_VERSION,
            self._unchecked_plan_mapping(),
        )

    def _unchecked_artifact_mapping(self) -> dict[str, object]:
        return {
            **self._unchecked_plan_mapping(),
            "pending_game_count": self.pending_game_count,
            "sources": [item._unchecked_mapping() for item in self.sources],
        }

    @property
    def _unchecked_artifact_id(self) -> str:
        return semantic_id(
            COHORT_PERFORMANCE_PLAN_ARTIFACT_VERSION,
            self._unchecked_artifact_mapping(),
        )

    def _unchecked_mapping(self) -> dict[str, object]:
        return {
            "artifact_id": self._unchecked_artifact_id,
            "claim_boundary": {
                "database_writes": False,
                "engine_invoked": False,
                "fitting_or_scoring": False,
                "frozen_manifest_file_authenticated": False,
                "typed_manifest_and_store_source_replay_validated": True,
            },
            "plan_id": self._unchecked_plan_id,
            "policy": self.policy.to_mapping(),
            **self._unchecked_artifact_mapping(),
        }

    @property
    def plan_id(self) -> str:
        validate_cohort_performance_plan(self)
        return self._unchecked_plan_id

    @property
    def artifact_id(self) -> str:
        validate_cohort_performance_plan(self)
        return self._unchecked_artifact_id

    def to_mapping(self) -> dict[str, object]:
        validate_cohort_performance_plan(self)
        return self._unchecked_mapping()


def _validate_manifest_structure(manifest: object) -> None:
    if not isinstance(manifest, CohortManifest):
        raise CohortPerformanceRoutingError(
            "cohort performance routing requires a typed manifest"
        )
    try:
        manifest.__post_init__()
        manifest.engine.__post_init__()
        manifest.analysis.__post_init__()
        for player in manifest.players:
            player.__post_init__()
            for source in player.sources:
                source.__post_init__()
    except (AttributeError, TypeError, DomainValidationError) as exc:
        raise CohortPerformanceRoutingError(
            "cohort performance manifest structure is invalid"
        ) from exc


def _replay_source_uncached(
    *, store_path: Path, username: str, source: CohortSource
) -> ValidatedPerformanceSourceBundle:
    try:
        replayed, inventory_receipt = (
            _read_validated_performance_source_bundle_with_inventory_receipt(
                store_path,
                username=username,
                acquisition_id=None,
                source_selector=PerformanceSourceSelector(
                    bundle_id=source.bundle_id
                ),
            )
        )
    except DomainValidationError as exc:
        raise CohortPerformanceRoutingError(
            f"cohort source replay failed for {username} {source.month_key}"
        ) from exc
    if (
        replayed.username,
        replayed.year,
        replayed.month,
        replayed.bundle_id,
        replayed.json_acquisition_id,
        replayed.pgn_acquisition_id,
        replayed.admitted_standard_game_count,
    ) != (
        username,
        source.year,
        source.month,
        source.bundle_id,
        source.json_acquisition_id,
        source.pgn_acquisition_id,
        source.game_count,
    ):
        raise CohortPerformanceRoutingError(
            "cohort source replay differs from the frozen manifest lineage"
        )
    if (
        inventory_receipt.username,
        inventory_receipt.year,
        inventory_receipt.month,
        inventory_receipt.bundle_id,
        inventory_receipt.json_acquisition_id,
        inventory_receipt.pgn_acquisition_id,
        inventory_receipt.json_content_hash,
        inventory_receipt.pgn_content_hash,
        utc_text(inventory_receipt.json_retrieved_at_utc),
        utc_text(inventory_receipt.pgn_retrieved_at_utc),
        inventory_receipt.game_count,
    ) != (
        username,
        source.year,
        source.month,
        source.bundle_id,
        source.json_acquisition_id,
        source.pgn_acquisition_id,
        source.json_content_hash,
        source.pgn_content_hash,
        source.json_retrieved_at_utc,
        source.pgn_retrieved_at_utc,
        source.game_count,
    ):
        raise CohortPerformanceRoutingError(
            "cohort source metadata differs from the exact trusted inventory"
        )
    return replayed


def _replay_source(
    *, store_path: Path, username: str, source: CohortSource
) -> ValidatedPerformanceSourceBundle:
    """Replay one source, with optional exact-generation lexical reuse."""

    pool = _SCOPED_SOURCE_REPLAY_POOL.get()
    if pool is None:
        return _replay_source_uncached(
            store_path=store_path,
            username=username,
            source=source,
        )
    key = _source_replay_key(store_path, username, source)
    generation = pool.observe_generation(store_path, source)
    cached = pool.entries.get(key)
    if cached is not None:
        if cached.generation != generation:
            raise CohortPerformanceRoutingError(
                "cached source replay differs from its store generation"
            )
        pool.hit_count += 1
        return cached.source
    if len(pool.entries) >= MAX_COHORT_ROUTING_SOURCES * 2:
        raise CohortPerformanceRoutingError(
            "scoped source replay entry count exceeds its bound"
        )
    replayed = _replay_source_uncached(
        store_path=store_path,
        username=username,
        source=source,
    )
    after = pool.observe_generation(store_path, source)
    if after != generation:
        raise CohortPerformanceRoutingError(
            "source store changed while populating scoped replay"
        )
    pool.entries[key] = _ScopedSourceReplayEntry(
        generation=generation,
        source=replayed,
    )
    pool.miss_count += 1
    return replayed


def _pack_games(
    games: tuple[ValidatedPerformanceGame, ...], *, batch_games: int
) -> tuple[tuple[int, tuple[ValidatedPerformanceGame, ...], int], ...]:
    output: list[tuple[int, tuple[ValidatedPerformanceGame, ...], int]] = []
    start = 0
    while start < len(games):
        count = 0
        positions = 0
        while start + count < len(games) and count < batch_games:
            candidate_positions = len(games[start + count].uci_game.moves) + 1
            if candidate_positions > MAX_PERFORMANCE_BATCH_POSITIONS:
                raise CohortPerformanceRoutingError(
                    "one cohort game exceeds the performance-position bound"
                )
            if count and positions + candidate_positions > MAX_PERFORMANCE_BATCH_POSITIONS:
                break
            positions += candidate_positions
            count += 1
        if count == 0:
            raise CohortPerformanceRoutingError(
                "cohort performance window packing made no progress"
            )
        output.append((start, games[start : start + count], positions))
        start += count
    return tuple(output)


def _exclusion(item: PerformanceSourceExclusion) -> CohortPerformanceExclusion:
    item.__post_init__()
    return CohortPerformanceExclusion(
        source_game_id=item.source_game_id,
        reason_code=item.reason_code,
        start_time_utc=utc_text(item.start_time_utc),
        end_time_utc=utc_text(item.end_time_utc),
    )


def build_cohort_performance_plan(
    manifest: CohortManifest,
    *,
    policy: CohortPerformanceRoutingPolicy = (
        DEFAULT_COHORT_PERFORMANCE_ROUTING_POLICY
    ),
) -> CohortPerformancePlan:
    """Replay exact manifest sources and create a read-only routed plan."""

    _validate_manifest_structure(manifest)
    if not isinstance(policy, CohortPerformanceRoutingPolicy):
        raise CohortPerformanceRoutingError(
            "cohort performance routing policy is not typed"
        )
    policy.__post_init__()
    source_count = sum(len(player.sources) for player in manifest.players)
    if not 1 <= source_count <= MAX_COHORT_ROUTING_SOURCES:
        raise CohortPerformanceRoutingError(
            "cohort performance source count is outside the bound"
        )

    source_plans: list[CohortPerformanceSourcePlan] = []
    total_positions = 0
    player_window_counts: dict[str, int] = {}
    player_game_ids: dict[str, set[str]] = {
        player.username: set() for player in manifest.players
    }
    for player in manifest.players:
        for source in player.sources:
            replayed = _replay_source(
                store_path=player.store_path,
                username=player.username,
                source=source,
            )
            route = policy.route_for_source(replayed)
            receipt = build_performance_source_persistence_receipt(
                replayed,
                policy=policy.v2_persistence_policy,
            )
            windows: list[CohortPerformanceWindowPlan] = []
            for offset, selected, positions in _pack_games(
                replayed.games,
                batch_games=manifest.analysis.batch_games,
            ):
                selected_ids = tuple(item.source_game_id for item in selected)
                if set(selected_ids) & player_game_ids[player.username]:
                    raise CohortPerformanceRoutingError(
                        "one cohort player repeats a selected source game"
                    )
                player_game_ids[player.username].update(selected_ids)
                if route.persistence_route == LEGACY_PERFORMANCE_PERSISTENCE_V1:
                    batch = _plan_performance_batch_from_validated_source(
                        player.store_path,
                        source=replayed,
                        engine_contract=manifest.engine.contract,
                        game_offset=offset,
                        max_games=len(selected),
                    )
                elif (
                    route.persistence_route
                    == SOURCE_REPLAYED_PERFORMANCE_PERSISTENCE_V2
                ):
                    batch = _plan_performance_source_batch_from_validated_receipt(
                        player.store_path,
                        source_receipt=receipt,
                        engine_contract=manifest.engine.contract,
                        game_offset=offset,
                        max_games=len(selected),
                    )
                    if batch.source_receipt != receipt:
                        raise CohortPerformanceRoutingError(
                            "v2 planner source receipt differs from routing replay"
                        )
                else:
                    raise CohortPerformanceRoutingError(
                        "cohort performance route is not executable"
                    )
                if batch.selected_games != selected:
                    raise CohortPerformanceRoutingError(
                        "routed performance selection differs from source replay"
                    )
                windows.append(
                    CohortPerformanceWindowPlan(
                        username=player.username,
                        bundle_id=source.bundle_id,
                        route_id=route.route_id,
                        persistence_route=route.persistence_route,
                        game_offset=offset,
                        max_games=len(selected),
                        selected_game_ids=selected_ids,
                        pending_game_ids=tuple(
                            item.source_game_id for item in batch.pending_games
                        ),
                        requested_positions=positions,
                    )
                )
                total_positions += positions
            player_window_counts[player.username] = (
                player_window_counts.get(player.username, 0) + len(windows)
            )
            if (
                player_window_counts[player.username]
                > manifest.analysis.max_runs_per_player
            ):
                raise CohortPerformanceRoutingError(
                    "routed performance windows exceed max_runs_per_player"
                )
            source_plans.append(
                CohortPerformanceSourcePlan(
                    username=player.username,
                    month=source.month_key,
                    bundle_id=source.bundle_id,
                    json_acquisition_id=source.json_acquisition_id,
                    pgn_acquisition_id=source.pgn_acquisition_id,
                    source_contract_id=replayed.contract.contract_id,
                    source_replay_strategy=(
                        replayed.contract.source_replay_strategy
                    ),
                    source_replay_receipt_id=receipt.receipt_id,
                    route=route,
                    admitted_standard_game_count=(
                        replayed.admitted_standard_game_count
                    ),
                    selected_game_count=len(replayed.games),
                    excluded_game_count=len(replayed.exclusions),
                    quarantined_source_game_count=(
                        replayed.quarantined_source_game_count
                    ),
                    chronology_overlap_pair_count=(
                        replayed.chronology_overlap_pair_count
                    ),
                    exclusions=tuple(_exclusion(item) for item in replayed.exclusions),
                    windows=tuple(windows),
                )
            )

    source_tuple = tuple(
        sorted(
            source_plans,
            key=lambda item: (item.username, item.month, item.bundle_id),
        )
    )
    plan = CohortPerformancePlan(
        manifest=manifest,
        policy=policy,
        sources=source_tuple,
        declared_game_count=sum(
            item.admitted_standard_game_count for item in source_tuple
        ),
        selected_game_count=sum(item.selected_game_count for item in source_tuple),
        excluded_game_count=sum(item.excluded_game_count for item in source_tuple),
        pending_game_count=sum(
            len(window.pending_game_ids)
            for item in source_tuple
            for window in item.windows
        ),
        total_positions=total_positions,
    )
    raw = (canonical_json(plan._unchecked_mapping()) + "\n").encode("utf-8")
    if len(raw) > MAX_COHORT_ROUTING_PLAN_BYTES:
        raise CohortPerformanceRoutingError(
            "cohort performance routing plan exceeds its artifact byte bound"
        )
    return plan


def validate_cohort_performance_plan(plan: CohortPerformancePlan) -> None:
    """Completely rebuild one public plan from its retained manifest and policy."""

    if not isinstance(plan, CohortPerformancePlan):
        raise CohortPerformanceRoutingError(
            "cohort performance plan is not typed"
        )
    try:
        plan.__post_init__()
        replayed = build_cohort_performance_plan(plan.manifest, policy=plan.policy)
    except (AttributeError, TypeError, DomainValidationError) as exc:
        raise CohortPerformanceRoutingError(
            "cohort performance plan source replay failed"
        ) from exc
    if replayed != plan:
        raise CohortPerformanceRoutingError(
            "cohort performance plan differs from complete source replay"
        )


def render_cohort_performance_plan_bytes(plan: CohortPerformancePlan) -> bytes:
    validate_cohort_performance_plan(plan)
    raw = (canonical_json(plan._unchecked_mapping()) + "\n").encode("utf-8")
    if len(raw) > MAX_COHORT_ROUTING_PLAN_BYTES:
        raise CohortPerformanceRoutingError(
            "cohort performance routing plan exceeds its artifact byte bound"
        )
    return raw


@dataclass(frozen=True, slots=True)
class CohortPerformanceExecutionPermissions:
    allow_engine_writes: bool = False

    def __post_init__(self) -> None:
        if type(self.allow_engine_writes) is not bool:
            raise CohortPerformanceRoutingError(
                "cohort performance execution permission must be boolean"
            )


class CohortPerformanceEngineContextFactory(Protocol):
    def __call__(
        self, config: StockfishConfig
    ) -> AbstractContextManager[CompleteStockfishPerformanceEngine]: ...


def _default_engine_factory(
    config: StockfishConfig,
    *,
    wdl_loss_thresholds: tuple[int, ...] = DEFAULT_WDL_LOSS_THRESHOLDS,
    winning_expectation_millionths: int = DEFAULT_WINNING_EXPECTATION,
) -> AbstractContextManager[CompleteStockfishPerformanceEngine]:
    return CompleteStockfishPerformanceEngine(
        config,
        wdl_loss_thresholds=wdl_loss_thresholds,
        winning_expectation_millionths=winning_expectation_millionths,
    )


@dataclass(frozen=True, slots=True)
class CohortPerformanceWindowExecution:
    """Immediate writer return; this is deliberately not a durable receipt."""

    username: str
    window_id: str
    persistence_route: str
    config_id: str
    run_id: str | None
    source_bundle_receipt_id: str | None
    selected_game_count: int
    analysed_game_count: int
    already_completed_count: int
    inserted_run: bool
    excluded_game_count: int
    chronology_overlap_pair_count: int
    inserted_positions: int
    inserted_transitions: int
    inserted_player_summaries: int

    def __post_init__(self) -> None:
        if not all(
            isinstance(item, str) and item
            for item in (
                self.username,
                self.window_id,
                self.persistence_route,
                self.config_id,
            )
        ):
            raise CohortPerformanceRoutingError(
                "cohort performance execution lineage is malformed"
            )
        counts = (
            self.selected_game_count,
            self.analysed_game_count,
            self.already_completed_count,
            self.excluded_game_count,
            self.chronology_overlap_pair_count,
            self.inserted_positions,
            self.inserted_transitions,
            self.inserted_player_summaries,
        )
        if any(type(item) is not int or item < 0 for item in counts):
            raise CohortPerformanceRoutingError(
                "cohort performance execution counts are invalid"
            )
        if (
            self.analysed_game_count + self.already_completed_count
            != self.selected_game_count
            or type(self.inserted_run) is not bool
        ):
            raise CohortPerformanceRoutingError(
                "cohort performance execution counts are inconsistent"
            )
        if self.run_id is not None and (
            not isinstance(self.run_id, str)
            or PERFORMANCE_RUN_ID_RE.fullmatch(self.run_id) is None
        ):
            raise CohortPerformanceRoutingError(
                "cohort performance execution run identity is malformed"
            )
        if self.persistence_route == LEGACY_PERFORMANCE_PERSISTENCE_V1:
            if (
                self.source_bundle_receipt_id is not None
                or self.run_id is not None
                and not self.run_id.startswith(f"{PERFORMANCE_RUN_V1_NAMESPACE}:")
            ):
                raise CohortPerformanceRoutingError(
                    "legacy cohort execution returned non-v1 lineage"
                )
        elif (
            self.persistence_route == SOURCE_REPLAYED_PERFORMANCE_PERSISTENCE_V2
        ):
            if (
                not isinstance(self.source_bundle_receipt_id, str)
                or not self.source_bundle_receipt_id.startswith(
                    f"{PERFORMANCE_SOURCE_RECEIPT_VERSION}:"
                )
                or self.run_id is not None
                and not self.run_id.startswith(f"{PERFORMANCE_RUN_V2_NAMESPACE}:")
            ):
                raise CohortPerformanceRoutingError(
                    "source-replayed cohort execution returned non-v2 lineage"
                )
        else:
            raise CohortPerformanceRoutingError(
                "cohort performance execution route is unsupported"
            )

    def _unchecked_mapping(self) -> dict[str, object]:
        return {
            "already_completed_count": self.already_completed_count,
            "analysed_game_count": self.analysed_game_count,
            "claim_boundary": (
                "persisted_run_replay_verified_without_creation_or_engine_claim"
            ),
            "chronology_overlap_pair_count": self.chronology_overlap_pair_count,
            "config_id": self.config_id,
            "excluded_game_count": self.excluded_game_count,
            "inserted_player_summaries": self.inserted_player_summaries,
            "inserted_positions": self.inserted_positions,
            "inserted_transitions": self.inserted_transitions,
            "persistence_route": self.persistence_route,
            "run_id": self.run_id,
            "selected_game_count": self.selected_game_count,
            "source_bundle_receipt_id": self.source_bundle_receipt_id,
            "username": self.username,
            "window_id": self.window_id,
        }


@dataclass(frozen=True, slots=True)
class CohortPerformanceExecutionResult:
    manifest: CohortManifest
    frozen_manifest_path: Path
    policy: CohortPerformanceRoutingPolicy
    plan: CohortPerformancePlan
    mode: str
    executions: tuple[CohortPerformanceWindowExecution, ...]

    def __post_init__(self) -> None:
        _validate_manifest_structure(self.manifest)
        if (
            not isinstance(self.frozen_manifest_path, Path)
            or not self.frozen_manifest_path.is_absolute()
        ):
            raise CohortPerformanceRoutingError(
                "cohort performance result manifest path is not absolute"
            )
        try:
            loaded = load_cohort_manifest(self.frozen_manifest_path)
        except DomainValidationError as exc:
            raise CohortPerformanceRoutingError(
                "cohort performance result cannot revalidate its frozen manifest"
            ) from exc
        if loaded != self.manifest or loaded.manifest_id != self.manifest.manifest_id:
            raise CohortPerformanceRoutingError(
                "cohort performance result manifest file differs from its manifest"
            )
        self.policy.__post_init__()
        validate_cohort_performance_plan(self.plan)
        if self.plan.manifest != self.manifest or self.plan.policy != self.policy:
            raise CohortPerformanceRoutingError(
                "cohort performance result plan lineage is inconsistent"
            )
        if self.mode not in {
            "dry-run-read-only",
            "verified-no-pending-after-explicit-request",
            "verified-persisted-runs-after-explicit-request",
        }:
            raise CohortPerformanceRoutingError(
                "cohort performance execution mode is unsupported"
            )
        if not isinstance(self.executions, tuple) or any(
            not isinstance(item, CohortPerformanceWindowExecution)
            for item in self.executions
        ):
            raise CohortPerformanceRoutingError(
                "cohort performance execution outcomes are not typed"
            )
        for item in self.executions:
            item.__post_init__()
        if self.mode in {
            "dry-run-read-only",
            "verified-no-pending-after-explicit-request",
        }:
            if self.executions:
                raise CohortPerformanceRoutingError(
                    "non-executing cohort result contains writer outcomes"
                )
        elif not self.executions:
            raise CohortPerformanceRoutingError(
                "executed cohort result has no writer outcomes"
            )
        if self.mode != "dry-run-read-only" and self.plan.pending_game_count:
            raise CohortPerformanceRoutingError(
                "explicit cohort performance execution left pending games"
            )
        window_by_id = {
            window._unchecked_window_id: window
            for source in self.plan.sources
            for window in source.windows
        }
        if len(window_by_id) != sum(
            len(source.windows) for source in self.plan.sources
        ):
            raise CohortPerformanceRoutingError(
                "cohort performance plan repeats a window identity"
            )
        seen: set[str] = set()
        for item in self.executions:
            window = window_by_id.get(item.window_id)
            if (
                window is None
                or item.window_id in seen
                or item.username != window.username
                or item.persistence_route != window.persistence_route
                or item.selected_game_count != len(window.selected_game_ids)
            ):
                raise CohortPerformanceRoutingError(
                    "cohort performance execution differs from its routed window"
                )
            if item.run_id is None:
                raise CohortPerformanceRoutingError(
                    "persisted-progress result has no replayable run identity"
                )
            player = next(
                value
                for value in self.manifest.players
                if value.username == item.username
            )
            try:
                persisted = read_persisted_performance_runs(
                    player.store_path,
                    run_ids=(item.run_id,),
                )[0]
            except (IndexError, DomainValidationError) as exc:
                raise CohortPerformanceRoutingError(
                    "cohort performance result cannot replay its persisted run"
                ) from exc
            persisted_game_ids = tuple(
                value.game.source_game_id for value in persisted.games
            )
            if (
                persisted.username != item.username
                or persisted.bundle_id != window.bundle_id
                or persisted.engine.config_id != item.config_id
                or persisted.engine != self.manifest.engine.contract
                or persisted.requested_game_offset != window.game_offset
                or persisted.requested_max_games != window.max_games
                or len(persisted_game_ids) != item.analysed_game_count
                or any(
                    game_id not in window.selected_game_ids
                    for game_id in persisted_game_ids
                )
            ):
                raise CohortPerformanceRoutingError(
                    "persisted performance run differs from its routed window"
                )
            if window.persistence_route == LEGACY_PERFORMANCE_PERSISTENCE_V1:
                if (
                    persisted.source_receipt is not None
                    or item.source_bundle_receipt_id is not None
                ):
                    raise CohortPerformanceRoutingError(
                        "legacy routed result has a v2 source receipt"
                    )
            else:
                if (
                    persisted.source_receipt is None
                    or item.source_bundle_receipt_id
                    != persisted.source_receipt.receipt_id
                ):
                    raise CohortPerformanceRoutingError(
                        "v2 routed result differs from its persisted source receipt"
                    )
            seen.add(item.window_id)

    def to_mapping(self) -> dict[str, object]:
        self.__post_init__()
        if self.mode == "dry-run-read-only":
            database_write_status = "not-requested"
        elif self.mode == "verified-no-pending-after-explicit-request":
            database_write_status = "no-pending-state-verified"
        else:
            database_write_status = "persisted-runs-replayed-and-verified"
        return {
            "database_write_status": database_write_status,
            "engine_invocation_claimed": False,
            "executions": [item._unchecked_mapping() for item in self.executions],
            "fitting_or_scoring": False,
            "frozen_manifest_file_authenticated": True,
            "manifest_id": self.manifest.manifest_id,
            "mode": self.mode,
            "plan": self.plan._unchecked_mapping(),
            "policy_id": self.policy.policy_id,
            "writer_invocation_claimed": False,
        }


def _execution(
    window: CohortPerformanceWindowPlan,
    result: PerformanceRecordResult | PerformanceSourceRecordResult,
) -> CohortPerformanceWindowExecution:
    source_receipt_id = (
        result.source_bundle_receipt_id
        if isinstance(result, PerformanceSourceRecordResult)
        else None
    )
    return CohortPerformanceWindowExecution(
        username=window.username,
        window_id=window._unchecked_window_id,
        persistence_route=window.persistence_route,
        config_id=result.config_id,
        run_id=result.run_id,
        source_bundle_receipt_id=source_receipt_id,
        selected_game_count=result.selected_game_count,
        analysed_game_count=result.analysed_game_count,
        already_completed_count=result.already_completed_count,
        inserted_run=result.inserted_run,
        excluded_game_count=(
            result.excluded_game_count
            if isinstance(result, PerformanceSourceRecordResult)
            else 0
        ),
        chronology_overlap_pair_count=(
            result.chronology_overlap_pair_count
            if isinstance(result, PerformanceSourceRecordResult)
            else 0
        ),
        inserted_positions=result.inserted_positions,
        inserted_transitions=result.inserted_transitions,
        inserted_player_summaries=result.inserted_player_summaries,
    )


def _cohort_plan_view_from_validated(
    performance_plan: CohortPerformancePlan,
) -> CohortPlan:
    """Project a freshly validated routed plan into legacy cohort plan shapes."""

    source_by_lineage = {
        (player.username, source.bundle_id): source
        for player in performance_plan.manifest.players
        for source in player.sources
    }
    routed_by_player: dict[str, list[CohortPerformanceSourcePlan]] = {}
    for source_plan in performance_plan.sources:
        routed_by_player.setdefault(source_plan.username, []).append(source_plan)
    players: list[CohortPlayerPlan] = []
    for player in performance_plan.manifest.players:
        windows: list[CohortBatchWindow] = []
        game_count = 0
        position_count = 0
        for source_plan in routed_by_player.get(player.username, []):
            source = source_by_lineage[(player.username, source_plan.bundle_id)]
            for window in source_plan.windows:
                windows.append(
                    CohortBatchWindow(
                        username=player.username,
                        source=source,
                        game_offset=window.game_offset,
                        max_games=window.max_games,
                        game_ids=window.selected_game_ids,
                        requested_positions=window.requested_positions,
                    )
                )
                game_count += window.max_games
                position_count += window.requested_positions
        players.append(
            CohortPlayerPlan(
                username=player.username,
                store_path=player.store_path,
                windows=tuple(windows),
                game_count=game_count,
                position_count=position_count,
            )
        )
    return CohortPlan(
        manifest_id=performance_plan.manifest.manifest_id,
        players=tuple(players),
        total_games=sum(item.game_count for item in players),
        total_positions=sum(item.position_count for item in players),
    )


def build_cohort_plan_view(
    performance_plan: CohortPerformancePlan,
) -> CohortPlan:
    """Return a source-replayed structural view for existing derived APIs."""

    validate_cohort_performance_plan(performance_plan)
    return _cohort_plan_view_from_validated(performance_plan)


def execute_cohort_performance(
    manifest: CohortManifest,
    *,
    frozen_manifest_path: Path,
    permissions: CohortPerformanceExecutionPermissions = (
        CohortPerformanceExecutionPermissions()
    ),
    policy: CohortPerformanceRoutingPolicy = (
        DEFAULT_COHORT_PERFORMANCE_ROUTING_POLICY
    ),
    engine_factory: CohortPerformanceEngineContextFactory = _default_engine_factory,
    clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> CohortPerformanceExecutionResult:
    """Dry-run or explicitly execute the exact v1/v2 routed performance plan."""

    _validate_manifest_structure(manifest)
    if not isinstance(permissions, CohortPerformanceExecutionPermissions):
        raise CohortPerformanceRoutingError(
            "cohort performance execution permissions are not typed"
        )
    permissions.__post_init__()
    loaded = load_cohort_manifest(frozen_manifest_path)
    if loaded != manifest or loaded.manifest_id != manifest.manifest_id:
        raise CohortPerformanceRoutingError(
            "frozen cohort manifest differs from performance execution input"
        )
    plan = build_cohort_performance_plan(manifest, policy=policy)
    if not permissions.allow_engine_writes:
        return CohortPerformanceExecutionResult(
            manifest=manifest,
            frozen_manifest_path=frozen_manifest_path,
            policy=policy,
            plan=plan,
            mode="dry-run-read-only",
            executions=(),
        )
    pending_windows = tuple(
        (source, window)
        for source in plan.sources
        for window in source.windows
        if window.pending_game_ids
    )
    if not pending_windows:
        return CohortPerformanceExecutionResult(
            manifest=manifest,
            frozen_manifest_path=frozen_manifest_path,
            policy=policy,
            plan=plan,
            mode="verified-no-pending-after-explicit-request",
            executions=(),
        )

    config = StockfishConfig(
        engine_path=Path(manifest.engine.contract.engine_resolved_path),
        node_limit=manifest.engine.contract.node_limit,
        hash_mebibytes=manifest.engine.contract.hash_mebibytes,
        timeout_seconds=manifest.engine.timeout_seconds,
    )
    engine_context = (
        _default_engine_factory(
            config,
            wdl_loss_thresholds=manifest.engine.contract.wdl_loss_thresholds,
            winning_expectation_millionths=(
                manifest.engine.contract.winning_expectation_millionths
            ),
        )
        if engine_factory is _default_engine_factory
        else engine_factory(config)
    )
    players = {item.username: item for item in manifest.players}
    sources = {
        (player.username, source.bundle_id): source
        for player in manifest.players
        for source in player.sources
    }
    outcomes: list[CohortPerformanceWindowExecution] = []
    with engine_context as engine:
        if engine.contract != manifest.engine.contract:
            raise CohortPerformanceRoutingError(
                "runtime engine contract differs from frozen cohort manifest"
            )
        for source_plan, window in pending_windows:
            player = players[window.username]
            source = sources[(window.username, window.bundle_id)]
            if (
                source_plan.route.persistence_route
                == LEGACY_PERFORMANCE_PERSISTENCE_V1
            ):
                result = run_performance_batch(
                    player.store_path,
                    username=player.username,
                    acquisition_id=source.json_acquisition_id,
                    source_selector=PerformanceSourceSelector(
                        bundle_id=source.bundle_id,
                        pgn_acquisition_id=source.pgn_acquisition_id,
                    ),
                    engine=engine,
                    clock=clock,
                    game_offset=window.game_offset,
                    max_games=window.max_games,
                )
            elif (
                source_plan.route.persistence_route
                == SOURCE_REPLAYED_PERFORMANCE_PERSISTENCE_V2
            ):
                result = run_performance_source_batch(
                    player.store_path,
                    username=player.username,
                    bundle_id=source.bundle_id,
                    engine=engine,
                    clock=clock,
                    game_offset=window.game_offset,
                    max_games=window.max_games,
                    policy=policy.v2_persistence_policy,
                )
            else:
                raise CohortPerformanceRoutingError(
                    "cohort performance execution route is unsupported"
                )
            if result.run_id is not None:
                outcomes.append(_execution(window, result))

    final_plan = build_cohort_performance_plan(manifest, policy=policy)
    return CohortPerformanceExecutionResult(
        manifest=manifest,
        frozen_manifest_path=frozen_manifest_path,
        policy=policy,
        plan=final_plan,
        mode=(
            "verified-persisted-runs-after-explicit-request"
            if outcomes
            else "verified-no-pending-after-explicit-request"
        ),
        executions=tuple(outcomes),
    )


__all__ = [
    "COHORT_PERFORMANCE_PLAN_ARTIFACT_VERSION",
    "COHORT_PERFORMANCE_PLAN_VERSION",
    "COHORT_PERFORMANCE_ROUTING_POLICY_VERSION",
    "DEFAULT_COHORT_PERFORMANCE_ROUTING_POLICY",
    "LEGACY_SOURCE_REPLAY_REQUIRED_V1",
    "LEGACY_STRICT_BATCH_COMPATIBLE_V1",
    "LEGACY_PERFORMANCE_PERSISTENCE_V1",
    "SOURCE_REPLAYED_PERFORMANCE_PERSISTENCE_V2",
    "STANDARD_SUBSET_SOURCE_REPLAY_REQUIRED_V1",
    "CohortPerformanceExecutionPermissions",
    "CohortPerformanceExecutionResult",
    "CohortPerformanceExclusion",
    "CohortPerformancePlan",
    "CohortPerformanceRoute",
    "CohortPerformanceRoutingError",
    "CohortPerformanceRoutingPolicy",
    "CohortPerformanceSourcePlan",
    "CohortPerformanceWindowExecution",
    "CohortPerformanceWindowPlan",
    "build_cohort_performance_plan",
    "build_cohort_plan_view",
    "execute_cohort_performance",
    "render_cohort_performance_plan_bytes",
    "validate_cohort_performance_plan",
]
