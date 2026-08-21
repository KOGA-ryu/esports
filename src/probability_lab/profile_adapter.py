"""Strict persisted-evidence adapter for chronological player profiles.

The adapter is intentionally downstream of the append-only performance, move,
and classification ledgers.  It never runs Stockfish, repairs evidence, chooses
the newest row, or writes to the source store.  A selected game is admitted
only after the existing whole-snapshot descriptive auditor has reconstructed
one exact engine, move vocabulary, and opening corpus lineage.
"""

from __future__ import annotations

from contextlib import closing, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import re
import sqlite3
from typing import Iterator, Sequence

from probability_lab.canonical import semantic_id
from probability_lab.chess_classification import (
    CHESS_POSITION_CLASSIFIER_VERSION,
    replay_uci_positions,
)
from probability_lab.classification_evidence import (
    CLASSIFICATION_EVIDENCE_INSERT_GUARD_MIGRATION_ID,
    CLASSIFICATION_EVIDENCE_MIGRATION_ID,
    GameClassificationEvidence,
    OpeningCorpusProvenance,
)
from probability_lab.descriptive_analysis import (
    MAX_DESCRIPTIVE_GROUPS,
    MAX_DESCRIPTIVE_OPENING_ROWS,
    MAX_DESCRIPTIVE_RUNS,
    DescriptiveAnalysisBounds,
    DescriptiveAnalysisError,
    DescriptiveAnalysisReport,
    EvidenceLineage,
    _bounded_fetch,
    _classification_from_rows,
    _group_rows,
    _move_evidence_from_rows,
    _require_regular_database_path,
    build_descriptive_report,
)
from probability_lab.domain import DomainValidationError, require_nonempty, require_utc, utc_text
from probability_lab.ledger import LedgerConflictError, LedgerNotFoundError
from probability_lab.move_evidence import (
    MOVE_EVIDENCE_INSERT_GUARD_MIGRATION_ID,
    MOVE_EVIDENCE_MIGRATION_ID,
)
from probability_lab.move_vocabulary import (
    MoveFactKind,
    MoveFactStatus,
    MoveGameEvidence,
    MoveSeverity,
)
from probability_lab.opening_classification import (
    OPENING_CLASSIFIER_VERSION,
    OpeningBook,
    OpeningRecord,
    classify_opening_positions,
)
from probability_lab.performance import (
    PERFORMANCE_ADAPTER_VERSION,
    PerformanceGameAnalysis,
    performance_game_fingerprint,
)
from probability_lab.performance_evidence import PERFORMANCE_MIGRATION_ID
from probability_lab.performance_replay import (
    MAX_REPLAY_GAMES,
    MAX_REPLAY_POSITIONS,
    MAX_REPLAY_TRANSITIONS,
    PerformanceReplayBounds,
    PersistedPerformanceRun,
    performance_analysis_digest,
    read_persisted_performance_runs,
)
from probability_lab.performance_run_contracts import PERFORMANCE_RUN_ID_RE
from probability_lab.player_profiles import (
    ARITHMETIC_MEAN_AGGREGATION,
    MEASUREMENT_FORMULA,
    MEASUREMENT_FORMULA_ID,
    NORMALIZED_CONTROL_POLICY,
    MeasurementStatus,
    OpeningEvidence,
    OpeningStatus,
    PlayEnvironment,
    PlayerProfileObservation,
    ProfileColor,
    ProfileMeasurement,
    ProfileMetricSpec,
    ProfileOutcome,
)


PROFILE_ADAPTER_CONTRACT_VERSION = "persisted-evidence-player-profile-adapter-v1"
PROFILE_METRIC_DEFINITION_VERSION = "stockfish-player-profile-metric-v1"
PROFILE_OPENING_PATH_POLICY_VERSION = "exact-classified-position-record-path-v1"
PROFILE_AVAILABILITY_POLICY_VERSION = "all-postgame-inputs-observed-v1"
PROFILE_RATED_PARTITION_CONTRACT_VERSION = "fully-verified-game-rated-partition-v2"
PROFILE_RATED_INCLUDED_STATUS = "included-rated-status-match"
PROFILE_RATED_EXCLUDED_STATUS = "excluded-rated-status-mismatch"
PROFILE_SOURCE_AUTHORITY_ID = semantic_id(
    "profile-source-authority-v1",
    {
        "performance_adapter_version": PERFORMANCE_ADAPTER_VERSION,
        "availability_policy_version": PROFILE_AVAILABILITY_POLICY_VERSION,
        "trust_scope": "strict-chesscom-v3-persisted-derived-evidence",
    },
)
PROFILE_COMPETITION_CONTEXT_ID = semantic_id(
    "competition-context-v1",
    {"environment": "online", "rules": "chess", "source": "chesscom"},
)

MAX_PROFILE_ADAPTER_GAMES = min(MAX_REPLAY_GAMES, 6_400)
MAX_PROFILE_ADAPTER_MOVES = min(MAX_REPLAY_TRANSITIONS, 500_000)
MAX_PROFILE_ADAPTER_POSITIONS = min(MAX_REPLAY_POSITIONS, 500_000)
MAX_PROFILE_ADAPTER_SQLITE_LENGTH = 4 * 1024 * 1024

_RUN_ID_RE = PERFORMANCE_RUN_ID_RE
_ENGINE_ID_RE = re.compile(r"^performance-engine-config-v1:[0-9a-f]{64}$")
_MOVE_VOCABULARY_ID_RE = re.compile(r"^move-vocabulary-v1:[0-9a-f]{64}$")
_OPENING_CORPUS_ID_RE = re.compile(r"^opening-corpus-v1:[0-9a-f]{64}$")
_GAME_ID_RE = re.compile(r"^chesscom-game-v1:[0-9a-f]{64}$")
_SELECTION_ID_RE = re.compile(r"^profile-adapter-selection-v1:[0-9a-f]{64}$")
_REPORT_ID_RE = re.compile(r"^descriptive-analysis-report-v1:[0-9a-f]{64}$")

_BUCKETS = (
    "board-opening",
    "board-middlegame",
    "board-endgame",
    "moves-1-10",
    "moves-11-20",
    "moves-21-40",
    "moves-41-plus",
)
_MOVE_METRICS = (
    "mean_wdl_loss",
    "inaccuracy_rate",
    "mistake_rate",
    "severe_error_rate",
    "best_move_agreement_rate",
    "missed_winning_advantage_rate",
    "missed_forced_mate_rate",
)
_OPPORTUNITY_METRICS = (
    "advantage_conversion_rate",
    "recovery_rate",
    "punishment_rate",
)
_REQUIRED_MIGRATIONS = frozenset(
    {
        PERFORMANCE_MIGRATION_ID,
        MOVE_EVIDENCE_MIGRATION_ID,
        MOVE_EVIDENCE_INSERT_GUARD_MIGRATION_ID,
        CLASSIFICATION_EVIDENCE_MIGRATION_ID,
        CLASSIFICATION_EVIDENCE_INSERT_GUARD_MIGRATION_ID,
    }
)


class ProfileAdapterError(LedgerConflictError):
    """Selected persisted evidence cannot produce one exact profile batch."""


def _positive_int(value: object, field_name: str, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
        raise ProfileAdapterError(f"{field_name} must be an integer from 1 to {maximum}")
    return value


def _exact_id(value: object, field_name: str, pattern: re.Pattern[str]) -> str:
    if not isinstance(value, str) or pattern.fullmatch(value) is None:
        raise ProfileAdapterError(f"{field_name} is malformed")
    return value


def _nonnegative_int(value: object, field_name: str, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= maximum:
        raise ProfileAdapterError(f"{field_name} must be an integer from 0 to {maximum}")
    return value


@dataclass(frozen=True, slots=True)
class ProfileAdapterBounds:
    """Caller-selected limits, each capped before evidence allocation."""

    max_runs: int
    max_games: int
    max_moves: int
    max_positions: int
    max_opening_rows: int
    max_groups: int

    def __post_init__(self) -> None:
        _positive_int(self.max_runs, "max_runs", MAX_DESCRIPTIVE_RUNS)
        _positive_int(self.max_games, "max_games", MAX_PROFILE_ADAPTER_GAMES)
        _positive_int(self.max_moves, "max_moves", MAX_PROFILE_ADAPTER_MOVES)
        _positive_int(self.max_positions, "max_positions", MAX_PROFILE_ADAPTER_POSITIONS)
        _positive_int(
            self.max_opening_rows,
            "max_opening_rows",
            MAX_DESCRIPTIVE_OPENING_ROWS,
        )
        _positive_int(self.max_groups, "max_groups", MAX_DESCRIPTIVE_GROUPS)

    def descriptive_bounds(self) -> DescriptiveAnalysisBounds:
        return DescriptiveAnalysisBounds(
            max_runs=self.max_runs,
            max_games=self.max_games,
            max_moves=self.max_moves,
            max_positions=self.max_positions,
            max_opening_rows=self.max_opening_rows,
            max_groups=self.max_groups,
            minimum_group_games=1,
            minimum_group_moves=1,
        )

    def replay_bounds(self) -> PerformanceReplayBounds:
        return PerformanceReplayBounds(
            max_games=self.max_games,
            max_positions=self.max_positions,
            max_transitions=self.max_moves,
        )


@dataclass(frozen=True, slots=True)
class ProfileAdapterSelection:
    """Exact caller pins; the adapter never substitutes a newer identity."""

    source_run_ids: tuple[str, ...]
    tracked_username: str
    expected_engine_config_id: str
    move_vocabulary_id: str
    opening_corpus_id: str
    expected_rated: bool

    def __post_init__(self) -> None:
        if type(self.source_run_ids) is not tuple or not self.source_run_ids:
            raise ProfileAdapterError("source_run_ids must be a non-empty immutable tuple")
        if len(self.source_run_ids) > MAX_DESCRIPTIVE_RUNS:
            raise ProfileAdapterError("source_run_ids exceed the fixed run bound")
        if tuple(sorted(self.source_run_ids)) != self.source_run_ids:
            raise ProfileAdapterError("source_run_ids must be in canonical sorted order")
        if len(set(self.source_run_ids)) != len(self.source_run_ids) or any(
            not isinstance(item, str) or _RUN_ID_RE.fullmatch(item) is None
            for item in self.source_run_ids
        ):
            raise ProfileAdapterError("source_run_ids contain a duplicate or malformed ID")
        tracked = require_nonempty(self.tracked_username, "tracked_username").strip().casefold()
        if tracked != self.tracked_username:
            raise ProfileAdapterError("tracked_username must be stripped and casefolded")
        if len(tracked) > 256 or re.fullmatch(r"[a-z0-9][a-z0-9_.-]{0,255}", tracked) is None:
            raise ProfileAdapterError("tracked_username is outside the profile identifier bound")
        _exact_id(
            self.expected_engine_config_id,
            "expected_engine_config_id",
            _ENGINE_ID_RE,
        )
        _exact_id(self.move_vocabulary_id, "move_vocabulary_id", _MOVE_VOCABULARY_ID_RE)
        _exact_id(self.opening_corpus_id, "opening_corpus_id", _OPENING_CORPUS_ID_RE)
        if type(self.expected_rated) is not bool:
            raise ProfileAdapterError("expected_rated must be boolean")

    @property
    def selection_id(self) -> str:
        return semantic_id(
            "profile-adapter-selection-v1",
            {
                "engine_config_id": self.expected_engine_config_id,
                "expected_rated": self.expected_rated,
                "move_vocabulary_id": self.move_vocabulary_id,
                "opening_corpus_id": self.opening_corpus_id,
                "source_run_ids": list(self.source_run_ids),
                "tracked_username": self.tracked_username,
            },
        )


@dataclass(frozen=True, slots=True)
class ProfileGameRatedPartitionEntry:
    """One verified game and its deterministic rated-context admission decision."""

    source_run_id: str
    source_game_id: str
    source_game_fingerprint: str
    verified_lineage_id: str
    rated: bool
    expected_rated: bool
    decision_status: str

    def __post_init__(self) -> None:
        _exact_id(self.source_run_id, "source_run_id", _RUN_ID_RE)
        _exact_id(self.source_game_id, "source_game_id", _GAME_ID_RE)
        if not isinstance(self.source_game_fingerprint, str) or re.fullmatch(
            r"[0-9a-f]{64}", self.source_game_fingerprint
        ) is None:
            raise ProfileAdapterError("source_game_fingerprint is malformed")
        if not isinstance(self.verified_lineage_id, str) or re.fullmatch(
            r"profile-evidence-lineage-v1:[0-9a-f]{64}", self.verified_lineage_id
        ) is None:
            raise ProfileAdapterError("verified_lineage_id is malformed")
        if type(self.rated) is not bool or type(self.expected_rated) is not bool:
            raise ProfileAdapterError("rated partition statuses must be boolean")
        expected_status = (
            PROFILE_RATED_INCLUDED_STATUS
            if self.rated is self.expected_rated
            else PROFILE_RATED_EXCLUDED_STATUS
        )
        if self.decision_status != expected_status:
            raise ProfileAdapterError(
                "rated partition decision disagrees with the verified game status"
            )

    @property
    def included(self) -> bool:
        return self.decision_status == PROFILE_RATED_INCLUDED_STATUS

    @property
    def entry_id(self) -> str:
        return semantic_id(
            "profile-rated-partition-entry-v2",
            {
                "contract_version": PROFILE_RATED_PARTITION_CONTRACT_VERSION,
                "decision_status": self.decision_status,
                "expected_rated": self.expected_rated,
                "rated": self.rated,
                "source_game_fingerprint": self.source_game_fingerprint,
                "source_game_id": self.source_game_id,
                "source_run_id": self.source_run_id,
                "verified_lineage_id": self.verified_lineage_id,
            },
        )

    def to_mapping(self) -> dict[str, object]:
        """Return the complete deterministic JSON-compatible public record."""

        return {
            "contract_version": PROFILE_RATED_PARTITION_CONTRACT_VERSION,
            "decision_status": self.decision_status,
            "entry_id": self.entry_id,
            "expected_rated": self.expected_rated,
            "included": self.included,
            "rated": self.rated,
            "source_game_fingerprint": self.source_game_fingerprint,
            "source_game_id": self.source_game_id,
            "source_run_id": self.source_run_id,
            "verified_lineage_id": self.verified_lineage_id,
        }


@dataclass(frozen=True, slots=True)
class ProfileGameRatedPartition:
    """Complete immutable include/exclude ledger for one verified run selection."""

    contract_version: str
    selection_id: str
    verification_report_id: str
    source_run_ids: tuple[str, ...]
    expected_rated: bool
    verified_game_count: int
    included_game_count: int
    excluded_game_count: int
    entries: tuple[ProfileGameRatedPartitionEntry, ...]

    def __post_init__(self) -> None:
        if self.contract_version != PROFILE_RATED_PARTITION_CONTRACT_VERSION:
            raise ProfileAdapterError("rated partition contract is unsupported")
        _exact_id(self.selection_id, "selection_id", _SELECTION_ID_RE)
        _exact_id(
            self.verification_report_id,
            "verification_report_id",
            _REPORT_ID_RE,
        )
        if type(self.source_run_ids) is not tuple or not self.source_run_ids:
            raise ProfileAdapterError("rated partition source_run_ids must be non-empty")
        if (
            any(
                not isinstance(item, str) or _RUN_ID_RE.fullmatch(item) is None
                for item in self.source_run_ids
            )
            or tuple(sorted(self.source_run_ids)) != self.source_run_ids
            or len(set(self.source_run_ids)) != len(self.source_run_ids)
        ):
            raise ProfileAdapterError(
                "rated partition source_run_ids must be canonical, unique, and exact"
            )
        if type(self.expected_rated) is not bool:
            raise ProfileAdapterError("rated partition expected_rated must be boolean")
        _positive_int(
            self.verified_game_count,
            "verified_game_count",
            MAX_PROFILE_ADAPTER_GAMES,
        )
        _nonnegative_int(
            self.included_game_count,
            "included_game_count",
            MAX_PROFILE_ADAPTER_GAMES,
        )
        _nonnegative_int(
            self.excluded_game_count,
            "excluded_game_count",
            MAX_PROFILE_ADAPTER_GAMES,
        )
        if type(self.entries) is not tuple or any(
            not isinstance(item, ProfileGameRatedPartitionEntry) for item in self.entries
        ):
            raise ProfileAdapterError("rated partition entries must be an immutable tuple")
        expected_order = tuple(
            sorted(self.entries, key=lambda item: (item.source_run_id, item.source_game_id))
        )
        if not self.entries or self.entries != expected_order:
            raise ProfileAdapterError("rated partition entries are not in canonical order")
        keys = tuple((item.source_run_id, item.source_game_id) for item in self.entries)
        game_ids = tuple(item.source_game_id for item in self.entries)
        if len(set(keys)) != len(keys) or len(set(game_ids)) != len(game_ids):
            raise ProfileAdapterError("rated partition repeats a verified game")
        if (
            any(
                item.source_run_id not in self.source_run_ids
                or item.expected_rated is not self.expected_rated
                for item in self.entries
            )
            or {item.source_run_id for item in self.entries} != set(self.source_run_ids)
        ):
            raise ProfileAdapterError("rated partition differs from its exact run selection")
        included = sum(item.included for item in self.entries)
        excluded = len(self.entries) - included
        if (
            self.verified_game_count != len(self.entries)
            or self.included_game_count != included
            or self.excluded_game_count != excluded
            or self.verified_game_count
            != self.included_game_count + self.excluded_game_count
        ):
            raise ProfileAdapterError("rated partition counts differ from its exact entries")

    @property
    def included_game_ids(self) -> tuple[str, ...]:
        return tuple(item.source_game_id for item in self.entries if item.included)

    @property
    def excluded_game_ids(self) -> tuple[str, ...]:
        return tuple(item.source_game_id for item in self.entries if not item.included)

    @property
    def partition_id(self) -> str:
        return semantic_id(
            "profile-game-rated-partition-v2",
            {
                "contract_version": self.contract_version,
                "entry_ids": [item.entry_id for item in self.entries],
                "excluded_game_count": self.excluded_game_count,
                "excluded_game_ids": list(self.excluded_game_ids),
                "expected_rated": self.expected_rated,
                "included_game_count": self.included_game_count,
                "included_game_ids": list(self.included_game_ids),
                "selection_id": self.selection_id,
                "source_run_ids": list(self.source_run_ids),
                "verification_report_id": self.verification_report_id,
                "verified_game_count": self.verified_game_count,
            },
        )

    def to_mapping(self) -> dict[str, object]:
        """Return the exact partition as a deterministic artifact payload."""

        return {
            "contract_version": self.contract_version,
            "entries": [item.to_mapping() for item in self.entries],
            "excluded_game_count": self.excluded_game_count,
            "excluded_game_ids": list(self.excluded_game_ids),
            "expected_rated": self.expected_rated,
            "included_game_count": self.included_game_count,
            "included_game_ids": list(self.included_game_ids),
            "partition_id": self.partition_id,
            "selection_id": self.selection_id,
            "source_run_ids": list(self.source_run_ids),
            "verification_report_id": self.verification_report_id,
            "verified_game_count": self.verified_game_count,
        }


@dataclass(frozen=True, slots=True)
class MetricStatusPolicy:
    metric_name: str
    observed_when: str
    not_applicable_reason: str | None
    missing_reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        require_nonempty(self.metric_name, "metric_name")
        require_nonempty(self.observed_when, "observed_when")
        if self.not_applicable_reason is not None:
            require_nonempty(self.not_applicable_reason, "not_applicable_reason")
        if type(self.missing_reasons) is not tuple or any(
            not isinstance(item, str) or not item for item in self.missing_reasons
        ):
            raise ProfileAdapterError("missing_reasons must be an immutable text tuple")
        if tuple(sorted(set(self.missing_reasons))) != self.missing_reasons:
            raise ProfileAdapterError("missing_reasons must be sorted and unique")


def _status_policies() -> tuple[MetricStatusPolicy, ...]:
    policies = [
        MetricStatusPolicy(
            metric_name=name,
            observed_when="bucket-has-player-moves-and-required-v1-facts",
            not_applicable_reason="bucket-has-no-player-moves",
            missing_reasons=(
                ("one-or-more-engine-best-moves-unavailable",)
                if name == "best_move_agreement_rate"
                else ()
            ),
        )
        for name in _MOVE_METRICS
    ]
    policies.extend(
        MetricStatusPolicy(
            metric_name=name,
            observed_when="opportunity-status-is-success-or-failure",
            not_applicable_reason="opportunity-not-triggered",
            missing_reasons=("source_fact_unavailable",),
        )
        for name in _OPPORTUNITY_METRICS
    )
    return tuple(policies)


def _spec_template_payloads() -> tuple[dict[str, object], ...]:
    rows: list[dict[str, object]] = []
    for name in _MOVE_METRICS:
        rows.append(
            {
                "aggregation": ARITHMETIC_MEAN_AGGREGATION,
                "definition_version": PROFILE_METRIC_DEFINITION_VERSION,
                "denominator_id": (
                    "player-moves-times-one-million"
                    if name == "mean_wdl_loss"
                    else "eligible-player-moves"
                ),
                "formula": MEASUREMENT_FORMULA,
                "formula_id": MEASUREMENT_FORMULA_ID,
                "higher_is_better": name == "best_move_agreement_rate",
                "lower_bound": 0.0,
                "name": name,
                "phases": list(_BUCKETS),
                "prior_mean": 0.5,
                "unit": (
                    "wdl-expectation-loss-share"
                    if name == "mean_wdl_loss"
                    else "events-per-eligible-move"
                ),
                "upper_bound": 1.0,
            }
        )
    for name in _OPPORTUNITY_METRICS:
        rows.append(
            {
                "aggregation": ARITHMETIC_MEAN_AGGREGATION,
                "definition_version": PROFILE_METRIC_DEFINITION_VERSION,
                "denominator_id": "eligible-player-games",
                "formula": MEASUREMENT_FORMULA,
                "formula_id": MEASUREMENT_FORMULA_ID,
                "higher_is_better": True,
                "lower_bound": 0.0,
                "name": name,
                "phases": [],
                "prior_mean": 0.5,
                "unit": "successes-per-eligible-game",
                "upper_bound": 1.0,
            }
        )
    return tuple(rows)


def _opening_vocabulary_id(opening_corpus_id: str) -> str:
    return semantic_id(
        "profile-opening-vocabulary-v1",
        {
            "classifier_version": OPENING_CLASSIFIER_VERSION,
            "corpus_id": opening_corpus_id,
            "path_policy_version": PROFILE_OPENING_PATH_POLICY_VERSION,
            "position_classifier_version": CHESS_POSITION_CLASSIFIER_VERSION,
            "statuses": {
                "ambiguous": "opening-classification-ambiguous",
                "classified": "exact-terminal-record-path",
                "unknown": "opening-classification-unknown",
            },
        },
    )


@dataclass(frozen=True, slots=True)
class ProfileMetricVocabulary:
    contract_version: str
    engine_config_id: str
    move_vocabulary_id: str
    opening_corpus_id: str
    opening_vocabulary_id: str
    opening_classifier_id: str
    position_classifier_id: str
    bucket_ids: tuple[str, ...]
    status_policies: tuple[MetricStatusPolicy, ...]
    metric_specs: tuple[ProfileMetricSpec, ...]
    metric_vocabulary_id: str

    def __post_init__(self) -> None:
        if self.contract_version != PROFILE_ADAPTER_CONTRACT_VERSION:
            raise ProfileAdapterError("profile metric vocabulary contract is unsupported")
        _exact_id(self.engine_config_id, "engine_config_id", _ENGINE_ID_RE)
        _exact_id(self.move_vocabulary_id, "move_vocabulary_id", _MOVE_VOCABULARY_ID_RE)
        _exact_id(self.opening_corpus_id, "opening_corpus_id", _OPENING_CORPUS_ID_RE)
        if self.opening_vocabulary_id != _opening_vocabulary_id(self.opening_corpus_id):
            raise ProfileAdapterError("opening vocabulary identity is inconsistent")
        if self.opening_classifier_id != OPENING_CLASSIFIER_VERSION:
            raise ProfileAdapterError("opening classifier identity is unsupported")
        if self.position_classifier_id != CHESS_POSITION_CLASSIFIER_VERSION:
            raise ProfileAdapterError("position classifier identity is unsupported")
        if self.bucket_ids != _BUCKETS:
            raise ProfileAdapterError("metric bucket vocabulary is unsupported")
        if self.status_policies != _status_policies():
            raise ProfileAdapterError("metric status policy is unsupported")
        expected_id = _metric_vocabulary_identity(
            self.engine_config_id,
            self.move_vocabulary_id,
            self.opening_corpus_id,
        )
        if self.metric_vocabulary_id != expected_id:
            raise ProfileAdapterError("metric vocabulary identity is inconsistent")
        expected_specs = _metric_specs(expected_id)
        if self.metric_specs != expected_specs:
            raise ProfileAdapterError("metric definitions differ from the versioned vocabulary")

    @property
    def vocabulary_id(self) -> str:
        return self.metric_vocabulary_id


def _metric_vocabulary_identity(
    engine_config_id: str,
    move_vocabulary_id: str,
    opening_corpus_id: str,
) -> str:
    return semantic_id(
        "profile-metric-vocabulary-v1",
        {
            "adapter_contract_version": PROFILE_ADAPTER_CONTRACT_VERSION,
            "availability_policy_version": PROFILE_AVAILABILITY_POLICY_VERSION,
            "bucket_ids": list(_BUCKETS),
            "engine_config_id": engine_config_id,
            "metric_templates": list(_spec_template_payloads()),
            "move_vocabulary_id": move_vocabulary_id,
            "opening_classifier_id": OPENING_CLASSIFIER_VERSION,
            "opening_corpus_id": opening_corpus_id,
            "opening_path_policy_version": PROFILE_OPENING_PATH_POLICY_VERSION,
            "position_classifier_id": CHESS_POSITION_CLASSIFIER_VERSION,
            "status_policies": [
                {
                    "metric_name": item.metric_name,
                    "missing_reasons": list(item.missing_reasons),
                    "not_applicable_reason": item.not_applicable_reason,
                    "observed_when": item.observed_when,
                }
                for item in _status_policies()
            ],
        },
    )


def _metric_specs(metric_vocabulary_id: str) -> tuple[ProfileMetricSpec, ...]:
    return tuple(
        ProfileMetricSpec(
            name=str(item["name"]),
            metric_vocabulary_id=metric_vocabulary_id,
            definition_version=str(item["definition_version"]),
            formula_id=str(item["formula_id"]),
            formula=str(item["formula"]),
            unit=str(item["unit"]),
            denominator_id=str(item["denominator_id"]),
            lower_bound=float(item["lower_bound"]),
            upper_bound=float(item["upper_bound"]),
            prior_mean=float(item["prior_mean"]),
            higher_is_better=bool(item["higher_is_better"]),
            phases=tuple(str(value) for value in item["phases"]),
            aggregation=str(item["aggregation"]),
        )
        for item in _spec_template_payloads()
    )


def build_profile_metric_vocabulary(
    *,
    engine_config_id: str,
    move_vocabulary_id: str,
    opening_corpus_id: str,
) -> ProfileMetricVocabulary:
    """Return the exact machine-readable v1 formulas and null policies."""

    _exact_id(engine_config_id, "engine_config_id", _ENGINE_ID_RE)
    _exact_id(move_vocabulary_id, "move_vocabulary_id", _MOVE_VOCABULARY_ID_RE)
    _exact_id(opening_corpus_id, "opening_corpus_id", _OPENING_CORPUS_ID_RE)
    vocabulary_id = _metric_vocabulary_identity(
        engine_config_id,
        move_vocabulary_id,
        opening_corpus_id,
    )
    return ProfileMetricVocabulary(
        contract_version=PROFILE_ADAPTER_CONTRACT_VERSION,
        engine_config_id=engine_config_id,
        move_vocabulary_id=move_vocabulary_id,
        opening_corpus_id=opening_corpus_id,
        opening_vocabulary_id=_opening_vocabulary_id(opening_corpus_id),
        opening_classifier_id=OPENING_CLASSIFIER_VERSION,
        position_classifier_id=CHESS_POSITION_CLASSIFIER_VERSION,
        bucket_ids=_BUCKETS,
        status_policies=_status_policies(),
        metric_specs=_metric_specs(vocabulary_id),
        metric_vocabulary_id=vocabulary_id,
    )


@dataclass(frozen=True, slots=True)
class ProfileEvidenceLineage:
    source_run_id: str
    engine_config_id: str
    source_game_id: str
    source_game_fingerprint: str
    move_evidence_id: str
    classification_evidence_id: str
    move_vocabulary_id: str
    opening_corpus_id: str
    metric_vocabulary_id: str
    game_end_utc: datetime
    json_source_retrieved_at_utc: datetime
    pgn_source_retrieved_at_utc: datetime
    performance_run_recorded_at_utc: datetime
    move_derived_at_utc: datetime
    classification_derived_at_utc: datetime
    observed_at_utc: datetime

    def __post_init__(self) -> None:
        _exact_id(self.source_run_id, "source_run_id", _RUN_ID_RE)
        _exact_id(self.engine_config_id, "engine_config_id", _ENGINE_ID_RE)
        if not isinstance(self.source_game_id, str) or _GAME_ID_RE.fullmatch(
            self.source_game_id
        ) is None:
            raise ProfileAdapterError("source_game_id is malformed")
        if not re.fullmatch(r"[0-9a-f]{64}", self.source_game_fingerprint):
            raise ProfileAdapterError("source_game_fingerprint is malformed")
        if not re.fullmatch(r"move-game-evidence-v1:[0-9a-f]{64}", self.move_evidence_id):
            raise ProfileAdapterError("move_evidence_id is malformed")
        if not re.fullmatch(
            r"game-classification-evidence-v1:[0-9a-f]{64}",
            self.classification_evidence_id,
        ):
            raise ProfileAdapterError("classification_evidence_id is malformed")
        _exact_id(self.move_vocabulary_id, "move_vocabulary_id", _MOVE_VOCABULARY_ID_RE)
        _exact_id(self.opening_corpus_id, "opening_corpus_id", _OPENING_CORPUS_ID_RE)
        if not re.fullmatch(
            r"profile-metric-vocabulary-v1:[0-9a-f]{64}",
            self.metric_vocabulary_id,
        ):
            raise ProfileAdapterError("metric_vocabulary_id is malformed")
        if self.metric_vocabulary_id != _metric_vocabulary_identity(
            self.engine_config_id,
            self.move_vocabulary_id,
            self.opening_corpus_id,
        ):
            raise ProfileAdapterError(
                "metric_vocabulary_id disagrees with its exact evidence configuration"
            )
        for value, name in (
            (self.game_end_utc, "game_end_utc"),
            (self.json_source_retrieved_at_utc, "json_source_retrieved_at_utc"),
            (self.pgn_source_retrieved_at_utc, "pgn_source_retrieved_at_utc"),
            (self.performance_run_recorded_at_utc, "performance_run_recorded_at_utc"),
            (self.move_derived_at_utc, "move_derived_at_utc"),
            (self.classification_derived_at_utc, "classification_derived_at_utc"),
            (self.observed_at_utc, "observed_at_utc"),
        ):
            require_utc(value, name)
        source_complete = max(
            self.game_end_utc,
            self.json_source_retrieved_at_utc,
            self.pgn_source_retrieved_at_utc,
        )
        if (
            self.performance_run_recorded_at_utc < source_complete
            or self.move_derived_at_utc
            < max(source_complete, self.performance_run_recorded_at_utc)
            or self.classification_derived_at_utc
            < max(source_complete, self.performance_run_recorded_at_utc)
        ):
            raise ProfileAdapterError(
                "derived evidence predates its source or performance run"
            )
        expected_observed = max(
            source_complete,
            self.performance_run_recorded_at_utc,
            self.move_derived_at_utc,
            self.classification_derived_at_utc,
        )
        if self.observed_at_utc != expected_observed:
            raise ProfileAdapterError("observed_at_utc is not the exact availability maximum")

    @property
    def lineage_id(self) -> str:
        return semantic_id(
            "profile-evidence-lineage-v1",
            {
                "classification_evidence_id": self.classification_evidence_id,
                "classification_derived_at_utc": utc_text(
                    self.classification_derived_at_utc
                ),
                "engine_config_id": self.engine_config_id,
                "game_end_utc": utc_text(self.game_end_utc),
                "json_source_retrieved_at_utc": utc_text(
                    self.json_source_retrieved_at_utc
                ),
                "metric_vocabulary_id": self.metric_vocabulary_id,
                "move_evidence_id": self.move_evidence_id,
                "move_derived_at_utc": utc_text(self.move_derived_at_utc),
                "move_vocabulary_id": self.move_vocabulary_id,
                "opening_corpus_id": self.opening_corpus_id,
                "performance_run_recorded_at_utc": utc_text(
                    self.performance_run_recorded_at_utc
                ),
                "pgn_source_retrieved_at_utc": utc_text(
                    self.pgn_source_retrieved_at_utc
                ),
                "profile_availability_policy_version": (
                    PROFILE_AVAILABILITY_POLICY_VERSION
                ),
                "source_game_fingerprint": self.source_game_fingerprint,
                "source_game_id": self.source_game_id,
                "source_run_id": self.source_run_id,
                "observed_at_utc": utc_text(self.observed_at_utc),
            },
        )

    def source_record_id(self, player_id: str) -> str:
        player = require_nonempty(player_id, "player_id")
        return semantic_id(
            "profile-source-record-v1",
            {
                "adapter_contract_version": PROFILE_ADAPTER_CONTRACT_VERSION,
                "lineage_id": self.lineage_id,
                "player_id": player,
            },
        )


def _event_id(source_game_id: str) -> str:
    return semantic_id("chess-game-event-v1", {"source_game_id": source_game_id})


def _source_record_id(lineage: ProfileEvidenceLineage, player_id: str) -> str:
    return lineage.source_record_id(player_id)


@dataclass(frozen=True, slots=True)
class ProfileObservationBatch:
    selection: ProfileAdapterSelection
    bounds: ProfileAdapterBounds
    vocabulary: ProfileMetricVocabulary
    rated_partition: ProfileGameRatedPartition
    verified_lineage: tuple[ProfileEvidenceLineage, ...]
    lineage: tuple[ProfileEvidenceLineage, ...]
    observations: tuple[PlayerProfileObservation, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.selection, ProfileAdapterSelection):
            raise ProfileAdapterError("batch selection is invalid")
        if not isinstance(self.bounds, ProfileAdapterBounds):
            raise ProfileAdapterError("batch bounds are invalid")
        if not isinstance(self.vocabulary, ProfileMetricVocabulary):
            raise ProfileAdapterError("batch vocabulary is invalid")
        if not isinstance(self.rated_partition, ProfileGameRatedPartition):
            raise ProfileAdapterError("batch rated partition is invalid")
        if self.vocabulary.engine_config_id != self.selection.expected_engine_config_id or (
            self.vocabulary.move_vocabulary_id != self.selection.move_vocabulary_id
            or self.vocabulary.opening_corpus_id != self.selection.opening_corpus_id
        ):
            raise ProfileAdapterError("batch vocabulary differs from its exact selection")
        if (
            self.rated_partition.selection_id != self.selection.selection_id
            or self.rated_partition.source_run_ids != self.selection.source_run_ids
            or self.rated_partition.expected_rated is not self.selection.expected_rated
        ):
            raise ProfileAdapterError("batch rated partition differs from its selection")
        if (
            type(self.verified_lineage) is not tuple
            or type(self.lineage) is not tuple
            or type(self.observations) is not tuple
        ):
            raise ProfileAdapterError("batch rows must be immutable tuples")
        if len(self.verified_lineage) != self.rated_partition.verified_game_count:
            raise ProfileAdapterError(
                "batch verified lineage count differs from its rated partition"
            )
        if len(self.lineage) != len(self.observations):
            raise ProfileAdapterError("batch must contain one lineage per observation")
        if len(self.lineage) != self.rated_partition.included_game_count:
            raise ProfileAdapterError(
                "batch admitted lineage count differs from its rated partition"
            )
        if len(self.observations) > self.bounds.max_games:
            raise ProfileAdapterError("batch observations exceed the embedded bound")
        if any(
            not isinstance(item, ProfileEvidenceLineage)
            for item in (*self.verified_lineage, *self.lineage)
        ):
            raise ProfileAdapterError("batch lineage contains an invalid row")
        if any(not isinstance(item, PlayerProfileObservation) for item in self.observations):
            raise ProfileAdapterError("batch observations contain an invalid row")
        expected_order = tuple(
            sorted(
                self.observations,
                key=lambda item: (item.event_start_utc, item.event_id, item.source_record_id),
            )
        )
        if self.observations != expected_order:
            raise ProfileAdapterError("batch observations are not chronological")
        verified_by_game = {
            item.source_game_id: item for item in self.verified_lineage
        }
        if (
            len(verified_by_game) != len(self.verified_lineage)
            or tuple(
                sorted(self.verified_lineage, key=lambda item: item.source_game_id)
            )
            != self.verified_lineage
            or {item.source_run_id for item in self.verified_lineage}
            != set(self.selection.source_run_ids)
        ):
            raise ProfileAdapterError(
                "batch verified lineage is not the exact canonical run selection"
            )
        lineage_by_game = {item.source_game_id: item for item in self.lineage}
        if len(lineage_by_game) != len(self.lineage):
            raise ProfileAdapterError("batch lineage repeats a source game")
        if tuple(sorted(self.lineage, key=lambda item: item.source_game_id)) != self.lineage:
            raise ProfileAdapterError("batch lineage is not in canonical game order")
        partition_by_game = {
            item.source_game_id: item for item in self.rated_partition.entries
        }
        if set(verified_by_game) != set(partition_by_game) or any(
            partition_by_game[game_id].source_run_id != row.source_run_id
            or partition_by_game[game_id].source_game_fingerprint
            != row.source_game_fingerprint
            or partition_by_game[game_id].verified_lineage_id != row.lineage_id
            for game_id, row in verified_by_game.items()
        ):
            raise ProfileAdapterError(
                "batch rated partition does not cover its complete verified lineage"
            )
        included_game_ids = {
            item.source_game_id
            for item in self.rated_partition.entries
            if item.included
        }
        if set(lineage_by_game) != included_game_ids:
            raise ProfileAdapterError(
                "batch lineage does not equal the rated partition inclusion set"
            )
        if any(
            verified_by_game[game_id] != row
            for game_id, row in lineage_by_game.items()
        ):
            raise ProfileAdapterError(
                "batch admitted lineage differs from its verified lineage"
            )
        if any(
            item.source_run_id not in self.selection.source_run_ids
            or item.engine_config_id != self.selection.expected_engine_config_id
            or item.move_vocabulary_id != self.selection.move_vocabulary_id
            or item.opening_corpus_id != self.selection.opening_corpus_id
            or item.metric_vocabulary_id != self.vocabulary.metric_vocabulary_id
            or partition_by_game[item.source_game_id].source_run_id != item.source_run_id
            or partition_by_game[item.source_game_id].source_game_fingerprint
            != item.source_game_fingerprint
            or partition_by_game[item.source_game_id].verified_lineage_id
            != item.lineage_id
            for item in self.lineage
        ):
            raise ProfileAdapterError("batch lineage differs from its exact selection")
        lineage_by_event = {
            _event_id(item.source_game_id): item for item in self.lineage
        }
        if len(lineage_by_event) != len(self.lineage):
            raise ProfileAdapterError("batch lineage event identities collide")
        observation_event_ids = tuple(item.event_id for item in self.observations)
        if (
            len(set(observation_event_ids)) != len(observation_event_ids)
            or set(observation_event_ids) != set(lineage_by_event)
        ):
            raise ProfileAdapterError(
                "batch observations must cover each selected canonical event exactly once"
            )
        for observation in self.observations:
            if observation.player_id != self.selection.tracked_username:
                raise ProfileAdapterError("batch observation belongs to another player")
            row = lineage_by_event.get(observation.event_id)
            if row is None:
                raise ProfileAdapterError("observation event does not resolve one lineage")
            if observation.source_record_id != _source_record_id(row, observation.player_id):
                raise ProfileAdapterError("observation source record identity is inconsistent")
            if (
                observation.source_authority_id != PROFILE_SOURCE_AUTHORITY_ID
                or observation.competition_context_id != PROFILE_COMPETITION_CONTEXT_ID
                or observation.environment is not PlayEnvironment.ONLINE
                or observation.rated is not self.selection.expected_rated
                or observation.normalized_control_policy_id != NORMALIZED_CONTROL_POLICY
                or observation.player_rating_evidence is not None
                or observation.opponent_rating_evidence is not None
                or observation.observed_at_utc != row.observed_at_utc
                or observation.opening.opening_vocabulary_id
                != self.vocabulary.opening_vocabulary_id
                or observation.opening.opening_corpus_id != self.vocabulary.opening_corpus_id
                or observation.opening.opening_classifier_id
                != self.vocabulary.opening_classifier_id
            ):
                raise ProfileAdapterError("observation context differs from the batch contract")
            expected_cells = {
                (spec.name, phase)
                for spec in self.vocabulary.metric_specs
                for phase in (spec.phases or (None,))
            }
            if {(item.metric_name, item.phase) for item in observation.measurements} != expected_cells:
                raise ProfileAdapterError("observation measurement cells are incomplete")

    @property
    def batch_id(self) -> str:
        return semantic_id(
            "profile-observation-batch-v1",
            {
                "bounds": {
                    "max_games": self.bounds.max_games,
                    "max_groups": self.bounds.max_groups,
                    "max_moves": self.bounds.max_moves,
                    "max_opening_rows": self.bounds.max_opening_rows,
                    "max_positions": self.bounds.max_positions,
                    "max_runs": self.bounds.max_runs,
                },
                "lineage_ids": [item.lineage_id for item in self.lineage],
                "observation_ids": [item.observation_id for item in self.observations],
                "rated_partition_id": self.rated_partition.partition_id,
                "selection_id": self.selection.selection_id,
                "verified_lineage_ids": [
                    item.lineage_id for item in self.verified_lineage
                ],
                "vocabulary_id": self.vocabulary.metric_vocabulary_id,
            },
        )


@dataclass(frozen=True, slots=True)
class _ProfileDerivedReplayEntry:
    """One private typed derived-evidence row retained from the bulk replay."""

    source_run_id: str
    source_game_id: str
    move: MoveGameEvidence
    classification: GameClassificationEvidence

    def __post_init__(self) -> None:
        if not isinstance(self.move, MoveGameEvidence) or not isinstance(
            self.classification, GameClassificationEvidence
        ):
            raise ProfileAdapterError("captured derived evidence must be typed")
        if (
            self.move.source_run_id != self.source_run_id
            or self.classification.source_run_id != self.source_run_id
            or self.move.source_game_id != self.source_game_id
            or self.classification.source_game_id != self.source_game_id
        ):
            raise ProfileAdapterError("captured derived evidence crosses lineage")


@dataclass(frozen=True, slots=True)
class _ProfileObservationReplayWitness:
    """Private same-call receipt for already-verified persisted source objects."""

    batch: ProfileObservationBatch
    runs: tuple[PersistedPerformanceRun, ...]
    derived: tuple[_ProfileDerivedReplayEntry, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.batch, ProfileObservationBatch):
            raise ProfileAdapterError("captured profile batch must be typed")
        if type(self.runs) is not tuple or any(
            not isinstance(item, PersistedPerformanceRun) for item in self.runs
        ):
            raise ProfileAdapterError("captured performance runs must be typed")
        if type(self.derived) is not tuple or any(
            not isinstance(item, _ProfileDerivedReplayEntry) for item in self.derived
        ):
            raise ProfileAdapterError("captured derived replay must be typed")
        if tuple(item.run_id for item in self.runs) != self.batch.selection.source_run_ids:
            raise ProfileAdapterError("captured runs differ from the profile selection")

        performance_keys = tuple(
            (run.run_id, analysis.game.source_game_id)
            for run in self.runs
            for analysis in run.games
        )
        derived_keys = tuple(
            (item.source_run_id, item.source_game_id) for item in self.derived
        )
        lineage_keys = tuple(
            (item.source_run_id, item.source_game_id)
            for item in self.batch.verified_lineage
        )
        if (
            len(set(performance_keys)) != len(performance_keys)
            or len(set(derived_keys)) != len(derived_keys)
            or set(performance_keys) != set(derived_keys)
            or set(performance_keys) != set(lineage_keys)
        ):
            raise ProfileAdapterError(
                "captured performance, derived, and profile replay differ"
            )
        lineage_by_key = {
            (item.source_run_id, item.source_game_id): item
            for item in self.batch.verified_lineage
        }
        if any(
            row.move.source_game_fingerprint
            != lineage_by_key[key].source_game_fingerprint
            or row.classification.source_game_fingerprint
            != lineage_by_key[key].source_game_fingerprint
            or row.move.source_engine_config_id
            != self.batch.selection.expected_engine_config_id
            or row.classification.source_engine_config_id
            != self.batch.selection.expected_engine_config_id
            or row.move.parameters.vocabulary_id
            != self.batch.selection.move_vocabulary_id
            or row.classification.corpus.corpus_id
            != self.batch.selection.opening_corpus_id
            for row in self.derived
            for key in ((row.source_run_id, row.source_game_id),)
        ):
            raise ProfileAdapterError("captured derived evidence differs from lineage")

    def derived_by_key(
        self,
    ) -> dict[tuple[str, str], tuple[MoveGameEvidence, GameClassificationEvidence]]:
        return {
            (item.source_run_id, item.source_game_id): (
                item.move,
                item.classification,
            )
            for item in self.derived
        }


_PROFILE_REPLAY_WITNESS_CAPTURE: ContextVar[
    list[_ProfileObservationReplayWitness] | None
] = ContextVar("profile_observation_replay_witness_capture", default=None)


def _record_profile_observation_replay_witness(
    *,
    batch: ProfileObservationBatch,
    runs: tuple[PersistedPerformanceRun, ...],
    derived: dict[
        tuple[str, str], tuple[MoveGameEvidence, GameClassificationEvidence]
    ],
) -> None:
    capture = _PROFILE_REPLAY_WITNESS_CAPTURE.get()
    if capture is None:
        return
    capture.append(
        _ProfileObservationReplayWitness(
            batch=batch,
            runs=runs,
            derived=tuple(
                _ProfileDerivedReplayEntry(
                    source_run_id=key[0],
                    source_game_id=key[1],
                    move=value[0],
                    classification=value[1],
                )
                for key, value in sorted(derived.items())
            ),
        )
    )


@contextmanager
def _capture_profile_observation_replay_witnesses() -> Iterator[
    list[_ProfileObservationReplayWitness]
]:
    """Capture already-verified source objects in one private lexical stack."""

    captured: list[_ProfileObservationReplayWitness] = []
    token = _PROFILE_REPLAY_WITNESS_CAPTURE.set(captured)
    try:
        yield captured
    finally:
        _PROFILE_REPLAY_WITNESS_CAPTURE.reset(token)


def _read_player_profile_observations_with_replay(
    database_path: Path,
    *,
    selection: ProfileAdapterSelection,
    opening_book: OpeningBook,
    bounds: ProfileAdapterBounds,
) -> tuple[ProfileObservationBatch, _ProfileObservationReplayWitness]:
    """Return one public-equivalent batch plus its same-call private replay."""

    with _capture_profile_observation_replay_witnesses() as captured:
        batch = read_player_profile_observations(
            database_path,
            selection=selection,
            opening_book=opening_book,
            bounds=bounds,
        )
        matching = tuple(item for item in captured if item.batch is batch)
        if len(matching) != 1:
            raise ProfileAdapterError(
                "profile adapter did not retain one exact lexical replay"
            )
        return batch, matching[0]


def _group_by_evidence_id(rows: Sequence[sqlite3.Row]) -> dict[str, list[sqlite3.Row]]:
    return _group_rows(rows)


def _index_opening_records(opening_book: OpeningBook) -> dict[str, OpeningRecord]:
    """Build the exact corpus lookup once, not once per selected game."""

    records = {item.record_id: item for item in opening_book.records}
    if len(records) != len(opening_book.records):
        raise ProfileAdapterError("opening book contains duplicate record identities")
    return records


def _verify_exact_book(
    evidence: GameClassificationEvidence,
    *,
    opening_book: OpeningBook,
    provenance: OpeningCorpusProvenance,
    records_by_id: dict[str, OpeningRecord],
) -> None:
    """Reproduce the public exact-book check using one batch-level index."""

    if evidence.corpus != provenance:
        raise ProfileAdapterError("classification differs from opening book provenance")
    positions = replay_uci_positions(
        evidence.moves,
        match_id=evidence.source_game_id,
        expected_fens=tuple(item.fen for item in evidence.positions),
    )
    expected_opening = classify_opening_positions(positions, book=opening_book)
    if positions != evidence.positions or expected_opening != evidence.opening:
        raise ProfileAdapterError("classification is not reproducible from opening book")
    required_ids = tuple(
        sorted(
            {
                record_id
                for path in expected_opening.path_matches
                for record_id in path.record_ids
            }
        )
    )
    try:
        expected_records = tuple(records_by_id[record_id] for record_id in required_ids)
    except KeyError as exc:
        raise ProfileAdapterError(
            "classification references a record absent from the opening book"
        ) from exc
    if expected_records != evidence.matched_records:
        raise ProfileAdapterError("classification record snapshots differ from opening book")


def _load_derived_evidence(
    database_path: Path,
    *,
    report: DescriptiveAnalysisReport,
    selection: ProfileAdapterSelection,
    opening_book: OpeningBook,
    opening_provenance: OpeningCorpusProvenance,
    opening_records_by_id: dict[str, OpeningRecord],
    bounds: ProfileAdapterBounds,
) -> dict[tuple[str, str], tuple[MoveGameEvidence, GameClassificationEvidence]]:
    """Reconstruct all derived rows in one bounded read-only transaction.

    The preceding report admission has already checked every selected cell and
    cross-layer row under one snapshot.  The v2 guards make those admitted rows
    immutable; this pass retains the typed objects needed by the adapter.
    """

    resolved = _require_regular_database_path(database_path)
    run_ids = selection.source_run_ids
    placeholders = ", ".join("?" for _ in run_ids)
    uri = resolved.as_uri() + "?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            connection.row_factory = sqlite3.Row
            current_limit = connection.getlimit(sqlite3.SQLITE_LIMIT_LENGTH)
            connection.setlimit(
                sqlite3.SQLITE_LIMIT_LENGTH,
                min(current_limit, MAX_PROFILE_ADAPTER_SQLITE_LENGTH),
            )
            connection.execute("PRAGMA query_only = ON")
            connection.execute("BEGIN")
            migration_placeholders = ", ".join("?" for _ in _REQUIRED_MIGRATIONS)
            migrations = {
                str(row[0])
                for row in connection.execute(
                    f"SELECT migration_id FROM schema_migrations WHERE migration_id IN ({migration_placeholders})",
                    tuple(sorted(_REQUIRED_MIGRATIONS)),
                ).fetchall()
            }
            if migrations != _REQUIRED_MIGRATIONS:
                raise ProfileAdapterError(
                    "profile adapter requires performance plus move/classification v1 and v2 guards"
                )

            move_headers = _bounded_fetch(
                connection,
                f"SELECT * FROM move_game_evidence_sets_v1 WHERE source_run_id IN ({placeholders}) AND vocabulary_id = ? ORDER BY source_run_id, source_game_id, evidence_id LIMIT ?",
                (*run_ids, selection.move_vocabulary_id),
                maximum=bounds.max_games,
                label="profile move evidence sets",
            )
            class_headers = _bounded_fetch(
                connection,
                f"SELECT * FROM game_classification_evidence_sets_v1 WHERE source_run_id IN ({placeholders}) AND opening_corpus_id = ? ORDER BY source_run_id, source_game_id, evidence_id LIMIT ?",
                (*run_ids, selection.opening_corpus_id),
                maximum=bounds.max_games,
                label="profile classification evidence sets",
            )
            vocabulary_row = connection.execute(
                "SELECT * FROM move_vocabulary_configs_v1 WHERE vocabulary_id = ?",
                (selection.move_vocabulary_id,),
            ).fetchone()
            corpus_row = connection.execute(
                "SELECT * FROM opening_corpus_provenance_v1 WHERE corpus_id = ?",
                (selection.opening_corpus_id,),
            ).fetchone()
            if vocabulary_row is None or corpus_row is None:
                raise ProfileAdapterError("selected vocabulary or corpus metadata is missing")

            move_position_rows = _bounded_fetch(
                connection,
                f"SELECT p.* FROM move_raw_positions_v1 AS p JOIN move_game_evidence_sets_v1 AS e ON e.evidence_id = p.evidence_id WHERE e.source_run_id IN ({placeholders}) AND e.vocabulary_id = ? ORDER BY p.evidence_id, p.position_index LIMIT ?",
                (*run_ids, selection.move_vocabulary_id),
                maximum=bounds.max_positions,
                label="profile move positions",
            )
            move_rows = _bounded_fetch(
                connection,
                f"SELECT m.* FROM move_raw_facts_v1 AS m JOIN move_game_evidence_sets_v1 AS e ON e.evidence_id = m.evidence_id WHERE e.source_run_id IN ({placeholders}) AND e.vocabulary_id = ? ORDER BY m.evidence_id, m.ply LIMIT ?",
                (*run_ids, selection.move_vocabulary_id),
                maximum=bounds.max_moves,
                label="profile move facts",
            )
            label_rows = _bounded_fetch(
                connection,
                f"SELECT l.* FROM move_derived_labels_v1 AS l JOIN move_game_evidence_sets_v1 AS e ON e.evidence_id = l.evidence_id WHERE e.source_run_id IN ({placeholders}) AND e.vocabulary_id = ? ORDER BY l.evidence_id, l.ply LIMIT ?",
                (*run_ids, selection.move_vocabulary_id),
                maximum=bounds.max_moves,
                label="profile move labels",
            )
            fact_rows = _bounded_fetch(
                connection,
                f"SELECT f.* FROM move_player_game_facts_v1 AS f JOIN move_game_evidence_sets_v1 AS e ON e.evidence_id = f.evidence_id WHERE e.source_run_id IN ({placeholders}) AND e.vocabulary_id = ? ORDER BY f.evidence_id, CASE f.player_color WHEN 'white' THEN 0 ELSE 1 END, CASE f.fact_kind WHEN 'advantage_conversion' THEN 0 WHEN 'recovery' THEN 1 ELSE 2 END LIMIT ?",
                (*run_ids, selection.move_vocabulary_id),
                maximum=bounds.max_games * 6,
                label="profile player-game facts",
            )
            class_position_rows = _bounded_fetch(
                connection,
                f"SELECT p.* FROM game_position_facts_v1 AS p JOIN game_classification_evidence_sets_v1 AS e ON e.evidence_id = p.evidence_id WHERE e.source_run_id IN ({placeholders}) AND e.opening_corpus_id = ? ORDER BY p.evidence_id, p.position_index LIMIT ?",
                (*run_ids, selection.opening_corpus_id),
                maximum=bounds.max_positions,
                label="profile classification positions",
            )
            path_rows = _bounded_fetch(
                connection,
                f"SELECT p.* FROM opening_path_matches_v1 AS p JOIN game_classification_evidence_sets_v1 AS e ON e.evidence_id = p.evidence_id WHERE e.source_run_id IN ({placeholders}) AND e.opening_corpus_id = ? ORDER BY p.evidence_id, p.path_ordinal LIMIT ?",
                (*run_ids, selection.opening_corpus_id),
                maximum=bounds.max_opening_rows,
                label="profile opening paths",
            )
            record_rows = _bounded_fetch(
                connection,
                f"SELECT r.* FROM opening_record_snapshots_v1 AS r JOIN game_classification_evidence_sets_v1 AS e ON e.evidence_id = r.evidence_id WHERE e.source_run_id IN ({placeholders}) AND e.opening_corpus_id = ? ORDER BY r.evidence_id, r.record_id LIMIT ?",
                (*run_ids, selection.opening_corpus_id),
                maximum=bounds.max_opening_rows,
                label="profile opening records",
            )

            expected = {
                (item.source_run_id, item.source_game_id): item for item in report.lineage
            }
            move_by_key: dict[tuple[str, str], sqlite3.Row] = {}
            class_by_key: dict[tuple[str, str], sqlite3.Row] = {}
            for header, output, label in (
                *((item, move_by_key, "move") for item in move_headers),
                *((item, class_by_key, "classification") for item in class_headers),
            ):
                key = (str(header["source_run_id"]), str(header["source_game_id"]))
                if key in output:
                    raise ProfileAdapterError(f"{label} evidence selection is ambiguous")
                output[key] = header
            if set(move_by_key) != set(expected) or set(class_by_key) != set(expected):
                raise ProfileAdapterError("derived evidence does not cover the exact report games")

            move_positions = _group_by_evidence_id(move_position_rows)
            moves = _group_by_evidence_id(move_rows)
            labels = _group_by_evidence_id(label_rows)
            facts = _group_by_evidence_id(fact_rows)
            class_positions = _group_by_evidence_id(class_position_rows)
            paths = _group_by_evidence_id(path_rows)
            records = _group_by_evidence_id(record_rows)
            output: dict[
                tuple[str, str], tuple[MoveGameEvidence, GameClassificationEvidence]
            ] = {}
            for key in sorted(expected):
                move_header = move_by_key[key]
                class_header = class_by_key[key]
                move_id = str(move_header["evidence_id"])
                class_id = str(class_header["evidence_id"])
                admitted = expected[key]
                if move_id != admitted.move_evidence_id or class_id != admitted.classification_evidence_id:
                    raise ProfileAdapterError("derived evidence changed after report admission")
                move = _move_evidence_from_rows(
                    move_header,
                    vocabulary_row,
                    tuple(move_positions.pop(move_id, ())),
                    tuple(moves.pop(move_id, ())),
                    tuple(labels.pop(move_id, ())),
                    tuple(facts.pop(move_id, ())),
                )
                classification = _classification_from_rows(
                    class_header,
                    corpus_row,
                    tuple(class_positions.pop(class_id, ())),
                    tuple(paths.pop(class_id, ())),
                    tuple(records.pop(class_id, ())),
                )
                _verify_exact_book(
                    classification,
                    opening_book=opening_book,
                    provenance=opening_provenance,
                    records_by_id=opening_records_by_id,
                )
                output[key] = (move, classification)
            if any(
                mapping
                for mapping in (
                    move_positions,
                    moves,
                    labels,
                    facts,
                    class_positions,
                    paths,
                    records,
                )
            ):
                raise ProfileAdapterError("derived child rows have unresolved lineage")
            connection.rollback()
            return output
    except (ProfileAdapterError, DescriptiveAnalysisError, LedgerNotFoundError):
        raise
    except sqlite3.Error as exc:
        raise ProfileAdapterError("profile evidence database is not readable") from exc
    except (DomainValidationError, KeyError, TypeError, ValueError) as exc:
        raise ProfileAdapterError("profile evidence contains invalid values") from exc


def _require_exact_lineage(
    *,
    run_id: str,
    analysis: PerformanceGameAnalysis,
    move: MoveGameEvidence,
    classification: GameClassificationEvidence,
    report_lineage: EvidenceLineage,
    selection: ProfileAdapterSelection,
) -> None:
    game = analysis.game
    expected_positions = tuple(
        (
            item.source_game_id,
            item.position_index,
            item.fen,
            item.side_to_move,
            item.score_kind,
            item.centipawns_white,
            item.mate_for_white,
            item.wdl_white,
            item.best_move_uci,
            item.depth,
            item.selective_depth,
            item.nodes,
            item.pv_uci,
            item.terminal,
        )
        for item in analysis.positions
    )
    move_positions = tuple(
        (
            item.source_game_id,
            item.position_index,
            item.fen,
            item.side_to_move,
            item.score_kind,
            item.centipawns_white,
            item.mate_for_white,
            item.wdl_white,
            item.best_move_uci,
            item.depth,
            item.selective_depth,
            item.nodes,
            item.pv_uci,
            item.terminal,
        )
        for item in move.positions
    )
    expected_transitions = tuple(
        (
            item.source_game_id,
            item.ply,
            item.played_move_uci,
            item.mover,
            item.expected_before_millionths,
            item.expected_after_millionths,
            item.wdl_loss_millionths,
            item.centipawn_loss,
            item.missed_winning_advantage,
            item.missed_forced_mate,
        )
        for item in analysis.transitions
    )
    move_transitions = tuple(
        (
            item.source_game_id,
            item.ply,
            item.played_move_uci,
            item.mover,
            item.expected_before_millionths,
            item.expected_after_millionths,
            item.wdl_loss_millionths,
            item.centipawn_loss,
            item.missed_winning_advantage,
            item.missed_forced_mate,
        )
        for item in move.moves
    )
    common = (
        run_id,
        selection.expected_engine_config_id,
        game.bundle_id,
        game.json_acquisition_id,
        game.pgn_acquisition_id,
        game.json_parser_version,
        game.pgn_parser_version,
        game.source_game_id,
        performance_game_fingerprint(game),
        game.white_username,
        game.black_username,
        game.result,
        game.end_time_utc,
        game.json_source_retrieved_at_utc,
        game.pgn_source_retrieved_at_utc,
    )
    move_common = (
        move.source_run_id,
        move.source_engine_config_id,
        move.source_bundle_id,
        move.json_acquisition_id,
        move.pgn_acquisition_id,
        move.json_parser_version,
        move.pgn_parser_version,
        move.source_game_id,
        move.source_game_fingerprint,
        move.white_username,
        move.black_username,
        move.result,
        move.game_end_utc,
        move.json_source_retrieved_at_utc,
        move.pgn_source_retrieved_at_utc,
    )
    class_common = (
        classification.source_run_id,
        classification.source_engine_config_id,
        classification.source_bundle_id,
        classification.json_acquisition_id,
        classification.pgn_acquisition_id,
        classification.json_parser_version,
        classification.pgn_parser_version,
        classification.source_game_id,
        classification.source_game_fingerprint,
        classification.white_username,
        classification.black_username,
        classification.result,
        classification.game_end_utc,
        classification.json_source_retrieved_at_utc,
        classification.pgn_source_retrieved_at_utc,
    )
    if (
        common != move_common
        or common != class_common
        or expected_positions != move_positions
        or expected_transitions != move_transitions
        or tuple(game.uci_game.moves) != classification.moves
        or len(classification.positions) != len(analysis.positions)
        or any(
            left.fen != right.fen or left.side_to_move != right.side_to_move
            for left, right in zip(analysis.positions, classification.positions, strict=True)
        )
        or performance_analysis_digest(analysis) != classification.source_performance_digest
        or move.parameters.vocabulary_id != selection.move_vocabulary_id
        or classification.corpus.corpus_id != selection.opening_corpus_id
        or move.evidence_id != report_lineage.move_evidence_id
        or classification.evidence_id != report_lineage.classification_evidence_id
        or report_lineage.source_run_id != run_id
        or report_lineage.source_game_id != game.source_game_id
        or report_lineage.engine_config_id != selection.expected_engine_config_id
        or report_lineage.source_game_fingerprint != performance_game_fingerprint(game)
        or report_lineage.vocabulary_id != selection.move_vocabulary_id
        or report_lineage.opening_corpus_id != selection.opening_corpus_id
    ):
        raise ProfileAdapterError("performance, move, classification, and report lineages differ")


def _bucket_ids(move_number: int, board_phase: str) -> tuple[str, str]:
    phase = f"board-{board_phase}"
    if phase not in _BUCKETS:
        raise ProfileAdapterError("classification phase is outside the metric vocabulary")
    if move_number <= 10:
        move_bucket = "moves-1-10"
    elif move_number <= 20:
        move_bucket = "moves-11-20"
    elif move_number <= 40:
        move_bucket = "moves-21-40"
    else:
        move_bucket = "moves-41-plus"
    return phase, move_bucket


def _closed_measurement(
    metric_name: str,
    phase: str | None,
    status: MeasurementStatus,
    reason: str,
) -> ProfileMeasurement:
    return ProfileMeasurement(
        metric_name=metric_name,
        phase=phase,
        status=status,
        reason=reason,
    )


def _move_measurements(
    move_evidence: MoveGameEvidence,
    classification: GameClassificationEvidence,
    color: str,
) -> tuple[ProfileMeasurement, ...]:
    by_bucket: dict[str, list[tuple[object, object, object]]] = {
        bucket: [] for bucket in _BUCKETS
    }
    for move, label in zip(move_evidence.moves, move_evidence.labels, strict=True):
        if move.mover != color:
            continue
        before_position = move_evidence.positions[move.ply - 1]
        classified_before = classification.positions[move.ply - 1]
        if before_position.fen != classified_before.fen:
            raise ProfileAdapterError("metric phase position differs from move evidence")
        for bucket in _bucket_ids(move.move_number, classified_before.phase):
            by_bucket[bucket].append((move, label, before_position))

    output: list[ProfileMeasurement] = []
    severity_by_metric = {
        "inaccuracy_rate": MoveSeverity.INACCURACY,
        "mistake_rate": MoveSeverity.MISTAKE,
        "severe_error_rate": MoveSeverity.SEVERE,
    }
    for bucket in _BUCKETS:
        rows = by_bucket[bucket]
        if not rows:
            output.extend(
                _closed_measurement(
                    name,
                    bucket,
                    MeasurementStatus.NOT_APPLICABLE,
                    "bucket-has-no-player-moves",
                )
                for name in _MOVE_METRICS
            )
            continue
        count = len(rows)
        loss_sum = sum(item[0].wdl_loss_millionths for item in rows)
        output.append(
            ProfileMeasurement(
                metric_name="mean_wdl_loss",
                phase=bucket,
                status=MeasurementStatus.OBSERVED,
                numerator=float(loss_sum),
                denominator=float(count * 1_000_000),
                value=loss_sum / (count * 1_000_000),
            )
        )
        for metric_name, severity in severity_by_metric.items():
            numerator = sum(item[1].severity is severity for item in rows)
            output.append(
                ProfileMeasurement(
                    metric_name=metric_name,
                    phase=bucket,
                    status=MeasurementStatus.OBSERVED,
                    numerator=float(numerator),
                    denominator=float(count),
                    value=numerator / count,
                )
            )
        for metric_name, attribute in (
            ("missed_winning_advantage_rate", "missed_winning_advantage"),
            ("missed_forced_mate_rate", "missed_forced_mate"),
        ):
            numerator = sum(bool(getattr(item[0], attribute)) for item in rows)
            output.append(
                ProfileMeasurement(
                    metric_name=metric_name,
                    phase=bucket,
                    status=MeasurementStatus.OBSERVED,
                    numerator=float(numerator),
                    denominator=float(count),
                    value=numerator / count,
                )
            )
        if any(item[2].best_move_uci is None for item in rows):
            output.append(
                _closed_measurement(
                    "best_move_agreement_rate",
                    bucket,
                    MeasurementStatus.MISSING,
                    "one-or-more-engine-best-moves-unavailable",
                )
            )
        else:
            agreements = sum(item[1].played_engine_best_move for item in rows)
            output.append(
                ProfileMeasurement(
                    metric_name="best_move_agreement_rate",
                    phase=bucket,
                    status=MeasurementStatus.OBSERVED,
                    numerator=float(agreements),
                    denominator=float(count),
                    value=agreements / count,
                )
            )
    return tuple(output)


def _opportunity_measurements(
    move_evidence: MoveGameEvidence,
    color: str,
) -> tuple[ProfileMeasurement, ...]:
    expected = {
        MoveFactKind.ADVANTAGE_CONVERSION: "advantage_conversion_rate",
        MoveFactKind.RECOVERY: "recovery_rate",
        MoveFactKind.PUNISHMENT: "punishment_rate",
    }
    facts = {
        item.fact_kind: item
        for item in move_evidence.player_facts
        if item.player_color == color
    }
    if set(facts) != set(expected):
        raise ProfileAdapterError("player opportunity facts are incomplete")
    output: list[ProfileMeasurement] = []
    for kind, metric_name in expected.items():
        fact = facts[kind]
        if fact.status in {MoveFactStatus.SUCCESS, MoveFactStatus.FAILURE}:
            numerator = 1.0 if fact.status is MoveFactStatus.SUCCESS else 0.0
            output.append(
                ProfileMeasurement(
                    metric_name=metric_name,
                    phase=None,
                    status=MeasurementStatus.OBSERVED,
                    numerator=numerator,
                    denominator=1.0,
                    value=numerator,
                )
            )
        elif fact.status is MoveFactStatus.NOT_APPLICABLE:
            output.append(
                _closed_measurement(
                    metric_name,
                    None,
                    MeasurementStatus.NOT_APPLICABLE,
                    "opportunity-not-triggered",
                )
            )
        elif fact.status is MoveFactStatus.MISSING:
            if fact.missing_reason is None:
                raise ProfileAdapterError("missing opportunity has no explicit reason")
            output.append(
                _closed_measurement(
                    metric_name,
                    None,
                    MeasurementStatus.MISSING,
                    fact.missing_reason.value,
                )
            )
        else:
            raise ProfileAdapterError("opportunity status is unsupported")
    return tuple(output)


def _opening_evidence(
    classification: GameClassificationEvidence,
    vocabulary: ProfileMetricVocabulary,
) -> OpeningEvidence:
    opening = classification.opening
    if opening.status == "classified":
        path = tuple(
            semantic_id(
                "profile-opening-path-node-v1",
                {
                    "position_id": item.position_id,
                    "record_ids": list(item.record_ids),
                },
            )
            for item in opening.path_matches
        )
        if len(path) != len(set(path)):
            raise ProfileAdapterError("classified opening path repeats a semantic node")
        return OpeningEvidence(
            status=OpeningStatus.CLASSIFIED,
            opening_vocabulary_id=vocabulary.opening_vocabulary_id,
            opening_corpus_id=vocabulary.opening_corpus_id,
            opening_classifier_id=vocabulary.opening_classifier_id,
            terminal_path=path,
        )
    if opening.status == "unknown":
        return OpeningEvidence(
            status=OpeningStatus.UNKNOWN,
            opening_vocabulary_id=vocabulary.opening_vocabulary_id,
            opening_corpus_id=vocabulary.opening_corpus_id,
            opening_classifier_id=vocabulary.opening_classifier_id,
            reason="opening-classification-unknown",
        )
    if opening.status == "ambiguous":
        return OpeningEvidence(
            status=OpeningStatus.AMBIGUOUS,
            opening_vocabulary_id=vocabulary.opening_vocabulary_id,
            opening_corpus_id=vocabulary.opening_corpus_id,
            opening_classifier_id=vocabulary.opening_classifier_id,
            reason="opening-classification-ambiguous",
        )
    raise ProfileAdapterError("opening classification status is unsupported")


def _outcome(result: str, color: str) -> ProfileOutcome:
    if result == "1/2-1/2":
        return ProfileOutcome.DRAW
    if (result == "1-0") == (color == "white"):
        return ProfileOutcome.WIN
    return ProfileOutcome.LOSS


def _observation(
    *,
    run_recorded_at_utc: datetime,
    analysis: PerformanceGameAnalysis,
    move: MoveGameEvidence,
    classification: GameClassificationEvidence,
    lineage: ProfileEvidenceLineage,
    selection: ProfileAdapterSelection,
    vocabulary: ProfileMetricVocabulary,
) -> PlayerProfileObservation:
    game = analysis.game
    white = game.white_username.casefold() == selection.tracked_username
    black = game.black_username.casefold() == selection.tracked_username
    if white == black:
        raise ProfileAdapterError("tracked player is not exactly one game participant")
    color_text = "white" if white else "black"
    opponent = game.black_username if white else game.white_username
    measurements = (
        *_move_measurements(move, classification, color_text),
        *_opportunity_measurements(move, color_text),
    )
    observed_at = max(
        game.end_time_utc,
        game.json_source_retrieved_at_utc,
        game.pgn_source_retrieved_at_utc,
        run_recorded_at_utc,
        move.derived_at_utc,
        classification.derived_at_utc,
    )
    normalized_control_id = semantic_id(
        "normalized-control-v1",
        {
            "policy": NORMALIZED_CONTROL_POLICY,
            "time_class": game.time_class,
            "time_control": game.time_control,
        },
    )
    return PlayerProfileObservation(
        source_record_id=_source_record_id(lineage, selection.tracked_username),
        event_id=_event_id(game.source_game_id),
        source_authority_id=PROFILE_SOURCE_AUTHORITY_ID,
        player_id=selection.tracked_username,
        opponent_id=opponent.casefold(),
        event_start_utc=game.start_time_utc,
        observed_at_utc=observed_at,
        environment=PlayEnvironment.ONLINE,
        competition_context_id=PROFILE_COMPETITION_CONTEXT_ID,
        rated=game.rated,
        normalized_control_policy_id=NORMALIZED_CONTROL_POLICY,
        normalized_control_id=normalized_control_id,
        color=ProfileColor.WHITE if white else ProfileColor.BLACK,
        outcome=_outcome(game.result, color_text),
        opening=_opening_evidence(classification, vocabulary),
        # The persisted Chess.com ratings are explicitly postgame observations.
        # They cannot satisfy RatingEvidence.as_of_utc <= event_start_utc.
        player_rating_evidence=None,
        opponent_rating_evidence=None,
        measurements=measurements,
    )


def read_player_profile_observations(
    database_path: Path,
    *,
    selection: ProfileAdapterSelection,
    opening_book: OpeningBook,
    bounds: ProfileAdapterBounds,
) -> ProfileObservationBatch:
    """Read one exact persisted selection and emit chronological observations.

    Every emitted row is postgame evidence.  Downstream profile compilation
    must retain its strict ``observed_at_utc < target.event_start_utc`` rule;
    consequently a target game's own outcome and derived metrics can never
    enter that target's pregame profile.
    """

    if not isinstance(selection, ProfileAdapterSelection):
        raise ProfileAdapterError("selection must be ProfileAdapterSelection")
    if not isinstance(bounds, ProfileAdapterBounds):
        raise ProfileAdapterError("bounds must be ProfileAdapterBounds")
    if not isinstance(opening_book, OpeningBook):
        raise ProfileAdapterError("opening_book must be the exact OpeningBook")
    if len(selection.source_run_ids) > bounds.max_runs:
        raise ProfileAdapterError("source run selection exceeds the adapter bound")
    opening_provenance = OpeningCorpusProvenance.from_book(opening_book)
    if opening_provenance.corpus_id != selection.opening_corpus_id:
        raise ProfileAdapterError("opening book differs from the selected corpus identity")
    opening_records_by_id = _index_opening_records(opening_book)

    # This is the admission authority: exact source rows, exact derived rows,
    # row hashes, v2 insert guards, one engine/vocabulary/corpus, and all cross-
    # layer deterministic relationships are checked in one read transaction.
    report = build_descriptive_report(
        database_path,
        source_run_ids=selection.source_run_ids,
        tracked_username=selection.tracked_username,
        vocabulary_id=selection.move_vocabulary_id,
        opening_corpus_id=selection.opening_corpus_id,
        bounds=bounds.descriptive_bounds(),
    )
    if report.engine_config_id != selection.expected_engine_config_id:
        raise ProfileAdapterError("selected runs use a different engine configuration")

    runs = read_persisted_performance_runs(
        database_path,
        run_ids=selection.source_run_ids,
        bounds=bounds.replay_bounds(),
    )
    performance: dict[tuple[str, str], tuple[datetime, PerformanceGameAnalysis]] = {}
    for run in runs:
        if (
            run.username.casefold() != selection.tracked_username
            or run.engine.config_id != selection.expected_engine_config_id
        ):
            raise ProfileAdapterError("performance run differs from the exact selection")
        for analysis in run.games:
            key = (run.run_id, analysis.game.source_game_id)
            if key in performance:
                raise ProfileAdapterError("performance selection repeats a game lineage")
            performance[key] = (run.recorded_at_utc, analysis)
    if len(performance) > bounds.max_games:
        raise ProfileAdapterError("performance games exceed the adapter bound")

    derived = _load_derived_evidence(
        database_path,
        report=report,
        selection=selection,
        opening_book=opening_book,
        opening_provenance=opening_provenance,
        opening_records_by_id=opening_records_by_id,
        bounds=bounds,
    )
    report_by_key = {
        (item.source_run_id, item.source_game_id): item for item in report.lineage
    }
    if set(performance) != set(derived) or set(performance) != set(report_by_key):
        raise ProfileAdapterError("performance and derived selections have different games")

    vocabulary = build_profile_metric_vocabulary(
        engine_config_id=selection.expected_engine_config_id,
        move_vocabulary_id=selection.move_vocabulary_id,
        opening_corpus_id=selection.opening_corpus_id,
    )

    # Verify the entire selected evidence set before applying the rated-context
    # partition.  In particular, an excluded game is never allowed to bypass
    # cross-layer replay, exact-book, digest, or semantic-identity checks.
    verified: list[
        tuple[
            tuple[str, str],
            datetime,
            PerformanceGameAnalysis,
            MoveGameEvidence,
            GameClassificationEvidence,
            ProfileEvidenceLineage,
            ProfileGameRatedPartitionEntry,
        ]
    ] = []
    seen_game_ids: set[str] = set()
    for key in sorted(performance):
        recorded_at, analysis = performance[key]
        move, classification = derived[key]
        admitted = report_by_key[key]
        _require_exact_lineage(
            run_id=key[0],
            analysis=analysis,
            move=move,
            classification=classification,
            report_lineage=admitted,
            selection=selection,
        )
        if key[1] in seen_game_ids:
            raise ProfileAdapterError(
                "performance selection repeats a source game across runs"
            )
        seen_game_ids.add(key[1])
        lineage = ProfileEvidenceLineage(
            source_run_id=key[0],
            engine_config_id=selection.expected_engine_config_id,
            source_game_id=key[1],
            source_game_fingerprint=move.source_game_fingerprint,
            move_evidence_id=move.evidence_id,
            classification_evidence_id=classification.evidence_id,
            move_vocabulary_id=selection.move_vocabulary_id,
            opening_corpus_id=selection.opening_corpus_id,
            metric_vocabulary_id=vocabulary.metric_vocabulary_id,
            game_end_utc=analysis.game.end_time_utc,
            json_source_retrieved_at_utc=(
                analysis.game.json_source_retrieved_at_utc
            ),
            pgn_source_retrieved_at_utc=(
                analysis.game.pgn_source_retrieved_at_utc
            ),
            performance_run_recorded_at_utc=recorded_at,
            move_derived_at_utc=move.derived_at_utc,
            classification_derived_at_utc=classification.derived_at_utc,
            observed_at_utc=max(
                analysis.game.end_time_utc,
                analysis.game.json_source_retrieved_at_utc,
                analysis.game.pgn_source_retrieved_at_utc,
                recorded_at,
                move.derived_at_utc,
                classification.derived_at_utc,
            ),
        )
        entry = ProfileGameRatedPartitionEntry(
            source_run_id=key[0],
            source_game_id=key[1],
            source_game_fingerprint=move.source_game_fingerprint,
            verified_lineage_id=lineage.lineage_id,
            rated=analysis.game.rated,
            expected_rated=selection.expected_rated,
            decision_status=(
                PROFILE_RATED_INCLUDED_STATUS
                if analysis.game.rated is selection.expected_rated
                else PROFILE_RATED_EXCLUDED_STATUS
            ),
        )
        verified.append(
            (key, recorded_at, analysis, move, classification, lineage, entry)
        )

    partition_entries = tuple(item[6] for item in verified)
    included_count = sum(item.included for item in partition_entries)
    rated_partition = ProfileGameRatedPartition(
        contract_version=PROFILE_RATED_PARTITION_CONTRACT_VERSION,
        selection_id=selection.selection_id,
        verification_report_id=report.report_id,
        source_run_ids=selection.source_run_ids,
        expected_rated=selection.expected_rated,
        verified_game_count=len(partition_entries),
        included_game_count=included_count,
        excluded_game_count=len(partition_entries) - included_count,
        entries=partition_entries,
    )

    lineages: list[ProfileEvidenceLineage] = []
    observations: list[PlayerProfileObservation] = []
    for key, recorded_at, analysis, move, classification, lineage, entry in verified:
        if not entry.included:
            continue
        lineages.append(lineage)
        observations.append(
            _observation(
                run_recorded_at_utc=recorded_at,
                analysis=analysis,
                move=move,
                classification=classification,
                lineage=lineage,
                selection=selection,
                vocabulary=vocabulary,
            )
        )
    batch = ProfileObservationBatch(
        selection=selection,
        bounds=bounds,
        vocabulary=vocabulary,
        rated_partition=rated_partition,
        verified_lineage=tuple(
            sorted((item[5] for item in verified), key=lambda item: item.source_game_id)
        ),
        lineage=tuple(sorted(lineages, key=lambda item: item.source_game_id)),
        observations=tuple(
            sorted(
                observations,
                key=lambda item: (item.event_start_utc, item.event_id, item.source_record_id),
            )
        ),
    )
    _record_profile_observation_replay_witness(
        batch=batch,
        runs=runs,
        derived=derived,
    )
    return batch


__all__ = [
    "MetricStatusPolicy",
    "PROFILE_AVAILABILITY_POLICY_VERSION",
    "PROFILE_ADAPTER_CONTRACT_VERSION",
    "PROFILE_COMPETITION_CONTEXT_ID",
    "PROFILE_METRIC_DEFINITION_VERSION",
    "PROFILE_OPENING_PATH_POLICY_VERSION",
    "PROFILE_RATED_EXCLUDED_STATUS",
    "PROFILE_RATED_INCLUDED_STATUS",
    "PROFILE_RATED_PARTITION_CONTRACT_VERSION",
    "PROFILE_SOURCE_AUTHORITY_ID",
    "ProfileAdapterBounds",
    "ProfileAdapterError",
    "ProfileAdapterSelection",
    "ProfileEvidenceLineage",
    "ProfileGameRatedPartition",
    "ProfileGameRatedPartitionEntry",
    "ProfileMetricVocabulary",
    "ProfileObservationBatch",
    "build_profile_metric_vocabulary",
    "read_player_profile_observations",
]
