"""Strict read-only descriptive summaries over persisted chess evidence.

This layer deliberately stops at audited observation.  It does not estimate a
future result, fit a model, or attach causal meaning to an association.  Every
reported value is derived from one exact move-vocabulary snapshot and one exact
board/opening-classification snapshot for each selected performance game.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import asdict, dataclass
from fractions import Fraction
from itertools import islice
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
from typing import Iterable, Sequence

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.chesscom import CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION
from probability_lab.chess_classification import (
    CHESS_POSITION_CLASSIFIER_VERSION,
    PositionFacts,
)
from probability_lab.classification_evidence import (
    CLASSIFICATION_EVIDENCE_CONTRACT_VERSION,
    CLASSIFICATION_EVIDENCE_INSERT_GUARD_MIGRATION_ID,
    CLASSIFICATION_EVIDENCE_MIGRATION_ID,
    ClassificationEvidenceError,
    GameClassificationEvidence,
    OpeningCorpusProvenance,
    _canonical_json as _classification_canonical_json,
    _check_hash as _check_classification_hash,
    _side_from_json,
)
from probability_lab.domain import parse_utc_text
from probability_lab.ledger import LedgerConflictError, LedgerNotFoundError
from probability_lab.move_evidence import (
    MOVE_EVIDENCE_INSERT_GUARD_MIGRATION_ID,
    MOVE_EVIDENCE_MIGRATION_ID,
    _check_hash as _check_move_hash,
)
from probability_lab.move_vocabulary import (
    MissingValueReason,
    MoveFactKind,
    MoveFactStatus,
    MoveGameEvidence,
    MoveLabel,
    MovePositionFact,
    MoveRawFact,
    MoveSeverity,
    MoveVocabularyParameters,
    PlayerGameFact,
)
from probability_lab.opening_classification import (
    OPENING_CLASSIFIER_VERSION,
    OpeningClassification,
    OpeningPathMatch,
    OpeningRecord,
)
from probability_lab.performance_evidence import PERFORMANCE_MIGRATION_ID
from probability_lab.performance import (
    PERFORMANCE_ADAPTER_VERSION,
    PerformanceGameAnalysis,
    derive_performance_game,
)
from probability_lab.performance_replay import (
    MAX_REPLAY_PV_CELL_BYTES,
    MAX_REPLAY_POSITIONS,
    MAX_REPLAY_SMALL_CELL_BYTES,
    PersistedPerformanceRun,
    PerformanceReplayBounds,
    _engine_from_row,
    _game_from_row,
    _position_from_row,
    _summary_from_row,
    _transition_from_row,
    _verify_row_hash as _verify_performance_row_hash,
    performance_analysis_digest,
    performance_row_content_hash,
    read_persisted_performance_runs,
)
from probability_lab.performance_run_contracts import (
    PERFORMANCE_RUN_ID_RE,
    performance_run_version,
)


DESCRIPTIVE_ANALYSIS_CONTRACT_VERSION = "descriptive-analysis-v1"
MAX_DESCRIPTIVE_RUNS = 64
MAX_DESCRIPTIVE_GAMES = 6_400
MAX_DESCRIPTIVE_MOVES = 500_000
MAX_DESCRIPTIVE_POSITIONS = 506_400
MAX_DESCRIPTIVE_OPENING_ROWS = 500_000
MAX_DESCRIPTIVE_GROUPS = 50_000
MAX_DESCRIPTIVE_TEXT_CELL_BYTES = MAX_REPLAY_SMALL_CELL_BYTES
MAX_DESCRIPTIVE_PV_CELL_BYTES = MAX_REPLAY_PV_CELL_BYTES
MAX_DESCRIPTIVE_FEN_CELL_BYTES = 512
MAX_DESCRIPTIVE_SQLITE_LENGTH = 4 * 1024 * 1024

_RUN_ID_RE = PERFORMANCE_RUN_ID_RE
_REQUIRED_MIGRATIONS = frozenset(
    {
        PERFORMANCE_MIGRATION_ID,
        MOVE_EVIDENCE_MIGRATION_ID,
        MOVE_EVIDENCE_INSERT_GUARD_MIGRATION_ID,
        CLASSIFICATION_EVIDENCE_MIGRATION_ID,
        CLASSIFICATION_EVIDENCE_INSERT_GUARD_MIGRATION_ID,
    }
)
_SEVERITIES = ("none", "inaccuracy", "mistake", "severe")
_FACT_KINDS = ("advantage_conversion", "recovery", "punishment")
_GAME_DIMENSIONS = (
    "opening",
    "opponent",
    "color",
    "time_class",
    "time_control",
    "opening_opponent",
    "opening_color",
    "opponent_color_time_class",
)
_MOVE_DIMENSIONS = ("phase", "severe_error_move_number_bucket")


class DescriptiveAnalysisError(LedgerConflictError):
    """Selected evidence cannot support one exact descriptive report."""


def _strict_nonnegative_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DescriptiveAnalysisError(f"{field_name} must be a non-negative integer")
    return value


def _strict_positive_int(value: object, field_name: str) -> int:
    value = _strict_nonnegative_int(value, field_name)
    if value < 1:
        raise DescriptiveAnalysisError(f"{field_name} must be a positive integer")
    return value


def _strict_bool_value(value: object, field_name: str) -> bool:
    if type(value) is not bool:
        raise DescriptiveAnalysisError(f"{field_name} must be boolean")
    return value


def _strict_text(value: object, field_name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise DescriptiveAnalysisError(f"{field_name} must be text")
    if len(value.encode("utf-8")) > MAX_DESCRIPTIVE_TEXT_CELL_BYTES:
        raise DescriptiveAnalysisError(f"{field_name} exceeds its text bound")
    return value


def _strict_tuple(value: object, field_name: str) -> tuple[object, ...]:
    if type(value) is not tuple:
        raise DescriptiveAnalysisError(f"{field_name} must be an immutable tuple")
    return value


def _require_id(value: object, field_name: str, prefix: str) -> str:
    value = _strict_text(value, field_name)
    if not re.fullmatch(re.escape(prefix) + r":[0-9a-f]{64}", value):
        raise DescriptiveAnalysisError(f"{field_name} is malformed")
    return value


@dataclass(frozen=True, slots=True)
class DescriptiveAnalysisBounds:
    """Caller-selected limits bounded again by non-configurable ceilings."""

    max_runs: int
    max_games: int
    max_moves: int
    max_positions: int
    max_opening_rows: int
    max_groups: int
    minimum_group_games: int = 1
    minimum_group_moves: int = 1

    def __post_init__(self) -> None:
        for value, name, hard_limit in (
            (self.max_runs, "max_runs", MAX_DESCRIPTIVE_RUNS),
            (self.max_games, "max_games", MAX_DESCRIPTIVE_GAMES),
            (self.max_moves, "max_moves", MAX_DESCRIPTIVE_MOVES),
            (self.max_positions, "max_positions", MAX_DESCRIPTIVE_POSITIONS),
            (
                self.max_opening_rows,
                "max_opening_rows",
                MAX_DESCRIPTIVE_OPENING_ROWS,
            ),
            (self.max_groups, "max_groups", MAX_DESCRIPTIVE_GROUPS),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not 1 <= value <= hard_limit
            ):
                raise DescriptiveAnalysisError(
                    f"{name} must be an integer from 1 to {hard_limit}"
                )
        for value, name, maximum in (
            (
                self.minimum_group_games,
                "minimum_group_games",
                self.max_games,
            ),
            (
                self.minimum_group_moves,
                "minimum_group_moves",
                self.max_moves,
            ),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not 1 <= value <= maximum
            ):
                raise DescriptiveAnalysisError(
                    f"{name} must be an integer from 1 to {maximum}"
                )


@dataclass(frozen=True, slots=True)
class SelectedEvidenceCounts:
    """Exact bounded row-selection cardinalities retained by the report."""

    runs: int
    games: int
    moves: int
    positions: int
    opening_rows: int
    groups: int

    def __post_init__(self) -> None:
        for value, name in (
            (self.runs, "selected runs"),
            (self.games, "selected games"),
            (self.moves, "selected moves"),
            (self.positions, "selected positions"),
            (self.groups, "selected groups"),
        ):
            _strict_positive_int(value, name)
        _strict_nonnegative_int(self.opening_rows, "selected opening rows")


@dataclass(frozen=True, slots=True)
class ExactRatio:
    """A reduced, exact ratio; never a binary floating-point approximation."""

    numerator: int
    denominator: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.numerator, bool)
            or not isinstance(self.numerator, int)
            or isinstance(self.denominator, bool)
            or not isinstance(self.denominator, int)
            or self.numerator < 0
            or self.denominator < 1
        ):
            raise DescriptiveAnalysisError("exact ratio values are invalid")
        reduced = Fraction(self.numerator, self.denominator)
        if (reduced.numerator, reduced.denominator) != (
            self.numerator,
            self.denominator,
        ):
            raise DescriptiveAnalysisError("exact ratio must be reduced")


def _ratio(numerator: int, denominator: int) -> ExactRatio | None:
    if denominator == 0:
        return None
    reduced = Fraction(numerator, denominator)
    return ExactRatio(reduced.numerator, reduced.denominator)


@dataclass(frozen=True, slots=True)
class CategoryCountRate:
    category: str
    count: int
    rate: ExactRatio | None

    def __post_init__(self) -> None:
        if self.category not in _SEVERITIES:
            raise DescriptiveAnalysisError("severity category is unsupported")
        _strict_nonnegative_int(self.count, "category count")
        if self.rate is not None and not isinstance(self.rate, ExactRatio):
            raise DescriptiveAnalysisError("category rate must be an ExactRatio or null")
        if self.rate is not None and self.rate.numerator > self.rate.denominator:
            raise DescriptiveAnalysisError("category rate exceeds one")


@dataclass(frozen=True, slots=True)
class OutcomeCounts:
    wins: int
    draws: int
    losses: int

    def __post_init__(self) -> None:
        for value, name in (
            (self.wins, "wins"),
            (self.draws, "draws"),
            (self.losses, "losses"),
        ):
            _strict_nonnegative_int(value, name)


@dataclass(frozen=True, slots=True)
class WdlLossValueCount:
    value_millionths: int
    count: int

    def __post_init__(self) -> None:
        value = _strict_nonnegative_int(
            self.value_millionths, "WDL histogram value"
        )
        if value > 1_000_000:
            raise DescriptiveAnalysisError("WDL histogram value exceeds one")
        _strict_positive_int(self.count, "WDL histogram count")


def _histogram_value_at_rank(
    histogram: Sequence[WdlLossValueCount], rank: int
) -> int:
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise DescriptiveAnalysisError("WDL histogram rank is invalid")
    observed = 0
    for item in histogram:
        observed += item.count
        if observed >= rank:
            return item.value_millionths
    raise DescriptiveAnalysisError("WDL histogram does not contain the requested rank")


@dataclass(frozen=True, slots=True)
class ExactWdlLossDistribution:
    count: int
    sum_millionths: int
    mean_millionths: ExactRatio
    median_millionths: ExactRatio
    p90_millionths: int
    histogram: tuple[WdlLossValueCount, ...]

    def __post_init__(self) -> None:
        count = _strict_positive_int(self.count, "WDL distribution count")
        total = _strict_nonnegative_int(self.sum_millionths, "WDL distribution sum")
        bins = _strict_tuple(self.histogram, "WDL distribution histogram")
        if (
            not bins
            or any(not isinstance(item, WdlLossValueCount) for item in bins)
            or tuple(sorted(bins, key=lambda item: item.value_millionths)) != bins
            or len({item.value_millionths for item in bins}) != len(bins)
        ):
            raise DescriptiveAnalysisError(
                "WDL distribution histogram must be sorted and unique"
            )
        if sum(item.count for item in bins) != count:
            raise DescriptiveAnalysisError("WDL distribution histogram count differs")
        if sum(item.value_millionths * item.count for item in bins) != total:
            raise DescriptiveAnalysisError("WDL distribution histogram sum differs")
        if total > count * 1_000_000:
            raise DescriptiveAnalysisError("WDL distribution sum exceeds its count")
        if (
            not isinstance(self.mean_millionths, ExactRatio)
            or self.mean_millionths != _ratio(total, count)
        ):
            raise DescriptiveAnalysisError("WDL distribution mean is inconsistent")
        lower = _histogram_value_at_rank(bins, (count + 1) // 2)
        upper = _histogram_value_at_rank(bins, count // 2 + 1)
        expected_median = _ratio(lower + upper, 2)
        if (
            not isinstance(self.median_millionths, ExactRatio)
            or self.median_millionths != expected_median
        ):
            raise DescriptiveAnalysisError("WDL distribution median is inconsistent")
        expected_p90 = _histogram_value_at_rank(bins, (9 * count + 9) // 10)
        if (
            isinstance(self.p90_millionths, bool)
            or not isinstance(self.p90_millionths, int)
            or self.p90_millionths != expected_p90
        ):
            raise DescriptiveAnalysisError("WDL distribution p90 is inconsistent")


@dataclass(frozen=True, slots=True)
class ValueCount:
    value: int
    count: int

    def __post_init__(self) -> None:
        _strict_positive_int(self.value, "distribution value")
        _strict_positive_int(self.count, "distribution count")


@dataclass(frozen=True, slots=True)
class FirstErrorDistribution:
    games_with_error: int
    games_without_error: int
    ply_counts: tuple[ValueCount, ...]
    full_move_counts: tuple[ValueCount, ...]

    def __post_init__(self) -> None:
        _strict_nonnegative_int(self.games_with_error, "games_with_error")
        _strict_nonnegative_int(self.games_without_error, "games_without_error")
        _strict_tuple(self.ply_counts, "ply_counts")
        _strict_tuple(self.full_move_counts, "full_move_counts")
        for values, name in (
            (self.ply_counts, "ply_counts"),
            (self.full_move_counts, "full_move_counts"),
        ):
            if any(not isinstance(item, ValueCount) for item in values):
                raise DescriptiveAnalysisError(f"{name} contains an invalid row")
            if tuple(sorted(values, key=lambda item: item.value)) != values or len(
                {item.value for item in values}
            ) != len(values):
                raise DescriptiveAnalysisError(f"{name} must be sorted and unique")
            if sum(item.count for item in values) != self.games_with_error:
                raise DescriptiveAnalysisError(f"{name} does not cover error games")
        if any(item.value > 700 for item in self.ply_counts) or any(
            item.value > 350 for item in self.full_move_counts
        ):
            raise DescriptiveAnalysisError("first-error position exceeds game bounds")
        expected_full: dict[int, int] = {}
        for item in self.ply_counts:
            move_number = (item.value + 1) // 2
            expected_full[move_number] = expected_full.get(move_number, 0) + item.count
        if self.full_move_counts != tuple(
            ValueCount(value, expected_full[value]) for value in sorted(expected_full)
        ):
            raise DescriptiveAnalysisError("full-move errors disagree with ply errors")


@dataclass(frozen=True, slots=True)
class BestMoveAgreement:
    agreements: int
    disagreements: int
    missing_best_move: int
    agreement_rate: ExactRatio | None

    def __post_init__(self) -> None:
        for value, name in (
            (self.agreements, "agreements"),
            (self.disagreements, "disagreements"),
            (self.missing_best_move, "missing_best_move"),
        ):
            _strict_nonnegative_int(value, name)
        expected = _ratio(self.agreements, self.agreements + self.disagreements)
        if self.agreement_rate != expected:
            raise DescriptiveAnalysisError("best-move agreement rate is inconsistent")


@dataclass(frozen=True, slots=True)
class OpportunitySummary:
    fact_kind: str
    eligible: int
    successes: int
    failures: int
    not_applicable: int
    missing: int
    success_rate: ExactRatio | None

    def __post_init__(self) -> None:
        if self.fact_kind not in _FACT_KINDS:
            raise DescriptiveAnalysisError("opportunity fact kind is unsupported")
        for value, name in (
            (self.eligible, "eligible"),
            (self.successes, "successes"),
            (self.failures, "failures"),
            (self.not_applicable, "not_applicable"),
            (self.missing, "missing"),
        ):
            _strict_nonnegative_int(value, name)
        if self.eligible != self.successes + self.failures:
            raise DescriptiveAnalysisError("opportunity eligibility is inconsistent")
        if self.success_rate != _ratio(self.successes, self.eligible):
            raise DescriptiveAnalysisError("opportunity success rate is inconsistent")


@dataclass(frozen=True, slots=True)
class MissingValueCounts:
    wdl_loss_missing: int
    centipawn_loss_available: int
    non_centipawn_transitions: int
    best_move_missing: int

    def __post_init__(self) -> None:
        for value, name in (
            (self.wdl_loss_missing, "wdl_loss_missing"),
            (self.centipawn_loss_available, "centipawn_loss_available"),
            (self.non_centipawn_transitions, "non_centipawn_transitions"),
            (self.best_move_missing, "best_move_missing"),
        ):
            _strict_nonnegative_int(value, name)


def _validate_severity_partition(
    severity: object, move_count: int
) -> tuple[CategoryCountRate, ...]:
    values = _strict_tuple(severity, "severity")
    if (
        tuple(item.category for item in values if isinstance(item, CategoryCountRate))
        != _SEVERITIES
        or len(values) != len(_SEVERITIES)
        or any(not isinstance(item, CategoryCountRate) for item in values)
    ):
        raise DescriptiveAnalysisError("severity rows must use the exact vocabulary order")
    if sum(item.count for item in values) != move_count:
        raise DescriptiveAnalysisError("severity rows do not partition moves")
    if any(item.rate != _ratio(item.count, move_count) for item in values):
        raise DescriptiveAnalysisError("severity rates have inconsistent denominators")
    return values  # type: ignore[return-value]


def _validate_move_denominators(
    move_count: int,
    wdl_loss: object,
    best_move: object,
    missing: MissingValueCounts,
) -> None:
    if missing.wdl_loss_missing != 0:
        raise DescriptiveAnalysisError("persisted move evidence cannot have missing WDL loss")
    if (wdl_loss is None) != (move_count == 0):
        raise DescriptiveAnalysisError("WDL distribution denominator is inconsistent")
    if wdl_loss is not None and (
        not isinstance(wdl_loss, ExactWdlLossDistribution)
        or wdl_loss.count != move_count
    ):
        raise DescriptiveAnalysisError("WDL distribution does not cover moves")
    if not isinstance(best_move, BestMoveAgreement) or (
        best_move.agreements + best_move.disagreements + best_move.missing_best_move
        != move_count
    ):
        raise DescriptiveAnalysisError("best-move rows do not partition moves")
    if missing.best_move_missing != best_move.missing_best_move:
        raise DescriptiveAnalysisError("best-move missing counts differ")
    if missing.centipawn_loss_available + missing.non_centipawn_transitions != move_count:
        raise DescriptiveAnalysisError("centipawn availability does not partition moves")


@dataclass(frozen=True, slots=True)
class DescriptiveStatistics:
    game_count: int
    move_count: int
    outcomes: OutcomeCounts
    severity: tuple[CategoryCountRate, ...]
    wdl_loss: ExactWdlLossDistribution | None
    first_error: FirstErrorDistribution
    best_move: BestMoveAgreement
    opportunities: tuple[OpportunitySummary, ...]
    missing_values: MissingValueCounts

    def __post_init__(self) -> None:
        games = _strict_nonnegative_int(self.game_count, "game_count")
        moves = _strict_nonnegative_int(self.move_count, "move_count")
        if not isinstance(self.outcomes, OutcomeCounts) or (
            self.outcomes.wins + self.outcomes.draws + self.outcomes.losses != games
        ):
            raise DescriptiveAnalysisError("outcomes do not partition games")
        _validate_severity_partition(self.severity, moves)
        if not isinstance(self.missing_values, MissingValueCounts):
            raise DescriptiveAnalysisError("missing_values is invalid")
        _validate_move_denominators(
            moves, self.wdl_loss, self.best_move, self.missing_values
        )
        if not isinstance(self.first_error, FirstErrorDistribution) or (
            self.first_error.games_with_error + self.first_error.games_without_error
            != games
        ):
            raise DescriptiveAnalysisError("first-error rows do not partition games")
        _strict_tuple(self.opportunities, "opportunities")
        if (
            tuple(item.fact_kind for item in self.opportunities) != _FACT_KINDS
            or any(not isinstance(item, OpportunitySummary) for item in self.opportunities)
            or any(
                item.eligible + item.not_applicable + item.missing != games
                for item in self.opportunities
            )
        ):
            raise DescriptiveAnalysisError("opportunities do not partition games")


@dataclass(frozen=True, slots=True)
class MoveStatistics:
    game_count: int
    move_count: int
    severity: tuple[CategoryCountRate, ...]
    wdl_loss: ExactWdlLossDistribution | None
    best_move: BestMoveAgreement
    missing_values: MissingValueCounts

    def __post_init__(self) -> None:
        games = _strict_nonnegative_int(self.game_count, "game_count")
        moves = _strict_nonnegative_int(self.move_count, "move_count")
        if moves and not 1 <= games <= moves:
            raise DescriptiveAnalysisError("move statistics game count is invalid")
        if not moves and games:
            raise DescriptiveAnalysisError("empty move statistics cannot name games")
        _validate_severity_partition(self.severity, moves)
        if not isinstance(self.missing_values, MissingValueCounts):
            raise DescriptiveAnalysisError("missing_values is invalid")
        _validate_move_denominators(
            moves, self.wdl_loss, self.best_move, self.missing_values
        )


@dataclass(frozen=True, slots=True)
class EvidenceLineage:
    source_run_id: str
    engine_config_id: str
    source_game_id: str
    source_game_fingerprint: str
    move_evidence_id: str
    classification_evidence_id: str
    vocabulary_id: str
    opening_corpus_id: str

    def __post_init__(self) -> None:
        source_run_id = _strict_text(self.source_run_id, "source_run_id")
        if _RUN_ID_RE.fullmatch(source_run_id) is None:
            raise DescriptiveAnalysisError("source_run_id is malformed")
        _require_id(
            self.engine_config_id,
            "engine_config_id",
            "performance-engine-config-v1",
        )
        _strict_text(self.source_game_id, "source_game_id")
        fingerprint = _strict_text(
            self.source_game_fingerprint, "source_game_fingerprint"
        )
        if not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
            raise DescriptiveAnalysisError("source_game_fingerprint is malformed")
        _require_id(self.move_evidence_id, "move_evidence_id", "move-game-evidence-v1")
        _require_id(
            self.classification_evidence_id,
            "classification_evidence_id",
            "game-classification-evidence-v1",
        )
        _require_id(self.vocabulary_id, "vocabulary_id", "move-vocabulary-v1")
        _require_id(self.opening_corpus_id, "opening_corpus_id", "opening-corpus-v1")


@dataclass(frozen=True, slots=True)
class GroupKey:
    dimension: str
    values: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if self.dimension not in {*_GAME_DIMENSIONS, *_MOVE_DIMENSIONS}:
            raise DescriptiveAnalysisError("group dimension is unsupported")
        _strict_tuple(self.values, "group key values")
        for item in self.values:
            if type(item) is not tuple or len(item) != 2:
                raise DescriptiveAnalysisError("group key entries must be immutable pairs")
            _strict_text(item[0], "group key field")
            _strict_text(item[1], "group key value", allow_empty=True)
        fields = tuple(item[0] for item in self.values)
        expected_fields = {
            "opening": (
                "opening_status",
                "opening_eco",
                "opening_name",
                "opening_selected_position_id",
                "opening_matched_record_ids_json",
            ),
            "opponent": ("opponent_username_casefold",),
            "color": ("color",),
            "time_class": ("time_class",),
            "time_control": ("time_control",),
            "opening_opponent": (
                "opening_status",
                "opening_eco",
                "opening_name",
                "opening_selected_position_id",
                "opening_matched_record_ids_json",
                "opponent_username_casefold",
            ),
            "opening_color": (
                "opening_status",
                "opening_eco",
                "opening_name",
                "opening_selected_position_id",
                "opening_matched_record_ids_json",
                "color",
            ),
            "opponent_color_time_class": (
                "opponent_username_casefold",
                "color",
                "time_class",
            ),
            "phase": ("phase",),
            "severe_error_move_number_bucket": ("bucket",),
        }[self.dimension]
        if fields != expected_fields:
            raise DescriptiveAnalysisError("group key fields do not match its dimension")
        values = dict(self.values)
        if "opening_status" in values:
            if values["opening_status"] not in {"classified", "unknown", "ambiguous"}:
                raise DescriptiveAnalysisError("opening group status is unsupported")
            raw_ids = values["opening_matched_record_ids_json"]
            try:
                record_ids = json.loads(raw_ids)
            except (json.JSONDecodeError, RecursionError):
                raise DescriptiveAnalysisError("opening group record IDs are invalid") from None
            if (
                not isinstance(record_ids, list)
                or any(
                    not isinstance(item, str)
                    or not re.fullmatch(r"opening-record-v1:[0-9a-f]{64}", item)
                    for item in record_ids
                )
                or record_ids != sorted(set(record_ids))
                or canonical_json(record_ids) != raw_ids
            ):
                raise DescriptiveAnalysisError("opening group record IDs are inconsistent")
            if values["opening_status"] == "unknown":
                if any(
                    values[field]
                    for field in (
                        "opening_eco",
                        "opening_name",
                        "opening_selected_position_id",
                    )
                ) or record_ids:
                    raise DescriptiveAnalysisError("unknown opening group invents a label")
            else:
                if not values["opening_selected_position_id"] or not record_ids:
                    raise DescriptiveAnalysisError("matched opening group lacks terminal identity")
                if not re.fullmatch(
                    r"standard-position-epd-v1:[0-9a-f]{64}",
                    values["opening_selected_position_id"],
                ):
                    raise DescriptiveAnalysisError("opening terminal position ID is malformed")
                if values["opening_status"] == "classified" and (
                    not values["opening_eco"] or not values["opening_name"]
                ):
                    raise DescriptiveAnalysisError("classified opening group lacks its label")
                if values["opening_status"] == "ambiguous" and (
                    values["opening_eco"] or values["opening_name"]
                ):
                    raise DescriptiveAnalysisError("ambiguous opening group invents one label")
        if values.get("color") not in (None, "white", "black"):
            raise DescriptiveAnalysisError("group color is invalid")
        if values.get("phase") not in (None, "opening", "middlegame", "endgame"):
            raise DescriptiveAnalysisError("group phase is invalid")
        if values.get("bucket") not in (None, "01-10", "11-20", "21-30", "31-40", "41+"):
            raise DescriptiveAnalysisError("severe-error bucket is invalid")
        for field in (
            "opponent_username_casefold",
            "time_class",
            "time_control",
            "phase",
            "bucket",
        ):
            if field in values and not values[field]:
                raise DescriptiveAnalysisError(f"group {field} cannot be empty")
        if "opponent_username_casefold" in values and values[
            "opponent_username_casefold"
        ] != values["opponent_username_casefold"].casefold():
            raise DescriptiveAnalysisError("opponent group key is not normalized")


@dataclass(frozen=True, slots=True)
class MinimumCountDisclosure:
    observed_games: int
    required_games: int
    meets_game_minimum: bool
    observed_moves: int
    required_moves: int
    meets_move_minimum: bool

    def __post_init__(self) -> None:
        games = _strict_nonnegative_int(self.observed_games, "observed_games")
        required_games = _strict_positive_int(self.required_games, "required_games")
        moves = _strict_nonnegative_int(self.observed_moves, "observed_moves")
        required_moves = _strict_positive_int(self.required_moves, "required_moves")
        _strict_bool_value(self.meets_game_minimum, "meets_game_minimum")
        _strict_bool_value(self.meets_move_minimum, "meets_move_minimum")
        if self.meets_game_minimum != (games >= required_games) or self.meets_move_minimum != (
            moves >= required_moves
        ):
            raise DescriptiveAnalysisError("minimum-count disclosure is inconsistent")


def _validated_lineage_tuple(
    value: object, field_name: str
) -> tuple[EvidenceLineage, ...]:
    rows = _strict_tuple(value, field_name)
    if not rows or any(not isinstance(item, EvidenceLineage) for item in rows):
        raise DescriptiveAnalysisError(f"{field_name} must contain evidence lineage")
    if tuple(sorted(rows, key=_lineage_sort_key)) != rows or len(set(rows)) != len(rows):
        raise DescriptiveAnalysisError(f"{field_name} must be sorted and unique")
    lineage_keys = tuple((item.source_run_id, item.source_game_id) for item in rows)
    if len(set(lineage_keys)) != len(lineage_keys):
        raise DescriptiveAnalysisError(
            f"{field_name} contains a duplicate source run/game key"
        )
    return rows  # type: ignore[return-value]


def _validate_disclosure(
    disclosure: MinimumCountDisclosure, games: int, moves: int
) -> None:
    if disclosure.observed_games != games or disclosure.observed_moves != moves:
        raise DescriptiveAnalysisError("group disclosure counts differ from statistics")


@dataclass(frozen=True, slots=True)
class GameGroupSummary:
    key: GroupKey
    statistics: DescriptiveStatistics
    disclosure: MinimumCountDisclosure
    contributing_lineage: tuple[EvidenceLineage, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.key, GroupKey) or self.key.dimension not in _GAME_DIMENSIONS:
            raise DescriptiveAnalysisError("game group key is invalid")
        if not isinstance(self.statistics, DescriptiveStatistics) or not isinstance(
            self.disclosure, MinimumCountDisclosure
        ):
            raise DescriptiveAnalysisError("game group statistics are invalid")
        lineage = _validated_lineage_tuple(self.contributing_lineage, "game group lineage")
        if len(lineage) != self.statistics.game_count:
            raise DescriptiveAnalysisError("game group lineage count differs")
        _validate_disclosure(self.disclosure, self.statistics.game_count, self.statistics.move_count)


@dataclass(frozen=True, slots=True)
class MoveGroupSummary:
    key: GroupKey
    statistics: MoveStatistics
    disclosure: MinimumCountDisclosure
    contributing_lineage: tuple[EvidenceLineage, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.key, GroupKey) or self.key.dimension not in _MOVE_DIMENSIONS:
            raise DescriptiveAnalysisError("move group key is invalid")
        if not isinstance(self.statistics, MoveStatistics) or not isinstance(
            self.disclosure, MinimumCountDisclosure
        ):
            raise DescriptiveAnalysisError("move group statistics are invalid")
        lineage = _validated_lineage_tuple(self.contributing_lineage, "move group lineage")
        if len(lineage) != self.statistics.game_count:
            raise DescriptiveAnalysisError("move group lineage count differs")
        _validate_disclosure(self.disclosure, self.statistics.game_count, self.statistics.move_count)


@dataclass(frozen=True, slots=True)
class Definition:
    field: str
    meaning: str

    def __post_init__(self) -> None:
        _strict_text(self.field, "definition field")
        _strict_text(self.meaning, "definition meaning")


_DEFINITIONS = (
    Definition(
        "scope",
        "Retrospective descriptive observations only; no probability, prediction, or causal claim.",
    ),
    Definition(
        "trust scope",
        "Reconstructs complete preserved engine runs and authenticates move/classification digests; it does not re-open the original raw acquisition files.",
    ),
    Definition(
        "tracked perspective",
        "Results, losses, moves, and opportunity facts are always from the selected player's color.",
    ),
    Definition(
        "WDL loss",
        "Non-negative loss in Stockfish WDL expectation, stored as an exact immutable value/count histogram of mover-perspective millionths.",
    ),
    Definition(
        "mean and median",
        "Reduced exact rational millionths; null when there are no contributing moves.",
    ),
    Definition(
        "p90",
        "Nearest-rank 90th percentile: sorted rank ceil(0.90 * move_count).",
    ),
    Definition(
        "first qualifying error",
        "First tracked-player move in a game meeting the pinned vocabulary's first-error WDL-loss threshold.",
    ),
    Definition(
        "opening",
        "Deepest exact position and matched record identities from the pinned corpus; equal labels at different positions remain separate and unknown/ambiguous remain explicit.",
    ),
    Definition(
        "phase",
        "Deterministic board phase of the pre-move position at classification index ply - 1.",
    ),
    Definition(
        "severe-error bucket",
        "Full-move-number buckets 01-10, 11-20, 21-30, 31-40, and 41+ for severe tracked moves only.",
    ),
    Definition(
        "best-move agreement",
        "Played UCI move equals the engine best move on the pre-move position; missing best moves are excluded from the rate.",
    ),
    Definition(
        "opportunity eligibility",
        "Eligible equals success plus failure; not-applicable and missing are reported separately and never converted to zero success.",
    ),
    Definition(
        "minimum-count disclosure",
        "Observed game and move counts are compared with caller-selected disclosure minima; values are not silently hidden.",
    ),
    Definition(
        "selected counts",
        "Exact bounded cardinalities for runs, games, move-shaped evidence rows, position evidence rows, opening rows, and report groups.",
    ),
)

_V2_TRUST_SCOPE_DEFINITION = Definition(
    "trust scope",
    "Reconstructs complete preserved engine runs and authenticates move/classification digests; v2 runs additionally replay their retained raw-source receipt.",
)


def _definitions_for_runs(run_ids: tuple[str, ...]) -> tuple[Definition, ...]:
    if not any(performance_run_version(run_id) == 2 for run_id in run_ids):
        return _DEFINITIONS
    return tuple(
        _V2_TRUST_SCOPE_DEFINITION if item.field == "trust scope" else item
        for item in _DEFINITIONS
    )


@dataclass(frozen=True, slots=True)
class DescriptiveAnalysisReport:
    contract_version: str
    trust_scope: str
    tracked_username: str
    source_run_ids: tuple[str, ...]
    engine_config_id: str
    vocabulary_id: str
    opening_corpus_id: str
    bounds: DescriptiveAnalysisBounds
    selected_counts: SelectedEvidenceCounts
    definitions: tuple[Definition, ...]
    lineage: tuple[EvidenceLineage, ...]
    overall: DescriptiveStatistics
    game_groups: tuple[GameGroupSummary, ...]
    move_groups: tuple[MoveGroupSummary, ...]

    def __post_init__(self) -> None:
        if self.contract_version != DESCRIPTIVE_ANALYSIS_CONTRACT_VERSION:
            raise DescriptiveAnalysisError("descriptive report contract is unsupported")
        if self.trust_scope != "preserved-derived-evidence-only":
            raise DescriptiveAnalysisError("descriptive report trust scope is unsupported")
        tracked_username = _strict_text(self.tracked_username, "tracked_username")
        if tracked_username != tracked_username.strip().casefold():
            raise DescriptiveAnalysisError(
                "report tracked_username must be stripped and casefolded"
            )
        _require_id(
            self.engine_config_id,
            "engine_config_id",
            "performance-engine-config-v1",
        )
        _require_id(self.vocabulary_id, "vocabulary_id", "move-vocabulary-v1")
        _require_id(self.opening_corpus_id, "opening_corpus_id", "opening-corpus-v1")
        _strict_tuple(self.source_run_ids, "source_run_ids")
        if not self.source_run_ids or tuple(sorted(self.source_run_ids)) != self.source_run_ids:
            raise DescriptiveAnalysisError("report run IDs must be sorted and non-empty")
        if len(set(self.source_run_ids)) != len(self.source_run_ids) or any(
            not isinstance(item, str) or not _RUN_ID_RE.fullmatch(item)
            for item in self.source_run_ids
        ):
            raise DescriptiveAnalysisError("report run IDs are duplicated")
        if not isinstance(self.bounds, DescriptiveAnalysisBounds):
            raise DescriptiveAnalysisError("report bounds are invalid")
        if not isinstance(self.selected_counts, SelectedEvidenceCounts):
            raise DescriptiveAnalysisError("report selected counts are invalid")
        _strict_tuple(self.definitions, "definitions")
        if self.definitions != _definitions_for_runs(self.source_run_ids):
            raise DescriptiveAnalysisError("report definitions are not the pinned contract")
        lineage = _validated_lineage_tuple(self.lineage, "report lineage")
        if not isinstance(self.overall, DescriptiveStatistics) or self.overall.game_count != len(lineage):
            raise DescriptiveAnalysisError("report lineage does not cover every game")
        if (
            self.selected_counts.runs != len(self.source_run_ids)
            or self.selected_counts.games != len(lineage)
            or self.selected_counts.games != self.overall.game_count
            or self.selected_counts.moves < self.overall.move_count
        ):
            raise DescriptiveAnalysisError(
                "report selected counts differ from embedded summaries"
            )
        for observed, maximum, label in (
            (self.selected_counts.runs, self.bounds.max_runs, "runs"),
            (self.selected_counts.games, self.bounds.max_games, "games"),
            (self.selected_counts.moves, self.bounds.max_moves, "moves"),
            (
                self.selected_counts.positions,
                self.bounds.max_positions,
                "positions",
            ),
            (
                self.selected_counts.opening_rows,
                self.bounds.max_opening_rows,
                "opening rows",
            ),
            (self.selected_counts.groups, self.bounds.max_groups, "groups"),
        ):
            if observed > maximum:
                raise DescriptiveAnalysisError(
                    f"report selected {label} exceed the embedded bound"
                )
        lineage_set = set(lineage)
        if any(
            item.source_run_id not in self.source_run_ids
            or item.engine_config_id != self.engine_config_id
            or item.vocabulary_id != self.vocabulary_id
            or item.opening_corpus_id != self.opening_corpus_id
            for item in lineage
        ) or {item.source_run_id for item in lineage} != set(self.source_run_ids):
            raise DescriptiveAnalysisError("report lineage differs from exact selectors")
        _strict_tuple(self.game_groups, "game_groups")
        _strict_tuple(self.move_groups, "move_groups")
        if any(not isinstance(item, GameGroupSummary) for item in self.game_groups) or any(
            not isinstance(item, MoveGroupSummary) for item in self.move_groups
        ):
            raise DescriptiveAnalysisError("report groups contain invalid rows")
        if self.selected_counts.groups != len(self.game_groups) + len(self.move_groups):
            raise DescriptiveAnalysisError(
                "report selected group count differs from embedded groups"
            )
        if tuple(sorted(self.game_groups, key=lambda item: (item.key.dimension, item.key.values))) != self.game_groups or len(
            {item.key for item in self.game_groups}
        ) != len(self.game_groups):
            raise DescriptiveAnalysisError("game groups are not sorted and unique")
        if tuple(sorted(self.move_groups, key=lambda item: (item.key.dimension, item.key.values))) != self.move_groups or len(
            {item.key for item in self.move_groups}
        ) != len(self.move_groups):
            raise DescriptiveAnalysisError("move groups are not sorted and unique")
        for group in (*self.game_groups, *self.move_groups):
            if not set(group.contributing_lineage).issubset(lineage_set):
                raise DescriptiveAnalysisError("group lineage is outside report lineage")
            if (
                group.disclosure.required_games != self.bounds.minimum_group_games
                or group.disclosure.required_moves != self.bounds.minimum_group_moves
            ):
                raise DescriptiveAnalysisError("group disclosure uses different bounds")
        for dimension in _GAME_DIMENSIONS:
            groups = tuple(item for item in self.game_groups if item.key.dimension == dimension)
            if not groups or sum(item.statistics.game_count for item in groups) != self.overall.game_count:
                raise DescriptiveAnalysisError("game dimension does not partition report games")
            flattened = tuple(item for group in groups for item in group.contributing_lineage)
            if len(flattened) != len(set(flattened)) or set(flattened) != lineage_set:
                raise DescriptiveAnalysisError("game dimension lineage is not a partition")
            _validate_game_statistics_partition(groups, self.overall)
        phase_groups = tuple(item for item in self.move_groups if item.key.dimension == "phase")
        if not phase_groups or sum(item.statistics.move_count for item in phase_groups) != self.overall.move_count:
            raise DescriptiveAnalysisError("phase groups do not partition moves")
        _validate_move_statistics_partition(phase_groups, self.overall)
        severe_count = next(
            item.count for item in self.overall.severity if item.category == "severe"
        )
        severe_groups = tuple(
            item
            for item in self.move_groups
            if item.key.dimension == "severe_error_move_number_bucket"
        )
        if sum(item.statistics.move_count for item in severe_groups) != severe_count:
            raise DescriptiveAnalysisError("severe-error buckets do not partition severe moves")
        if any(
            next(
                category.count
                for category in group.statistics.severity
                if category.category == "severe"
            )
            != group.statistics.move_count
            for group in severe_groups
        ):
            raise DescriptiveAnalysisError("severe-error bucket contains non-severe moves")

    def identity_payload(self) -> dict[str, object]:
        return {
            "bounds": asdict(self.bounds),
            "contract_version": self.contract_version,
            "definitions": [asdict(item) for item in self.definitions],
            "engine_config_id": self.engine_config_id,
            "game_groups": [asdict(item) for item in self.game_groups],
            "lineage": [asdict(item) for item in self.lineage],
            "move_groups": [asdict(item) for item in self.move_groups],
            "opening_corpus_id": self.opening_corpus_id,
            "overall": asdict(self.overall),
            "selected_counts": asdict(self.selected_counts),
            "source_run_ids": list(self.source_run_ids),
            "tracked_username": self.tracked_username,
            "trust_scope": self.trust_scope,
            "vocabulary_id": self.vocabulary_id,
        }

    @property
    def report_id(self) -> str:
        return semantic_id("descriptive-analysis-report-v1", self.identity_payload())


def _sum_value_counts(rows: Iterable[ValueCount]) -> tuple[ValueCount, ...]:
    counts: dict[int, int] = {}
    for row in rows:
        counts[row.value] = counts.get(row.value, 0) + row.count
    return tuple(ValueCount(value, counts[value]) for value in sorted(counts))


def _merge_wdl_histograms(
    distributions: Iterable[ExactWdlLossDistribution],
) -> tuple[WdlLossValueCount, ...]:
    counts: dict[int, int] = {}
    for distribution in distributions:
        for item in distribution.histogram:
            counts[item.value_millionths] = (
                counts.get(item.value_millionths, 0) + item.count
            )
    return tuple(
        WdlLossValueCount(value, counts[value]) for value in sorted(counts)
    )


def _validate_game_statistics_partition(
    groups: Sequence[GameGroupSummary], overall: DescriptiveStatistics
) -> None:
    statistics = tuple(group.statistics for group in groups)
    if sum(item.move_count for item in statistics) != overall.move_count:
        raise DescriptiveAnalysisError("game-group moves do not partition overall moves")
    for field in ("wins", "draws", "losses"):
        if sum(getattr(item.outcomes, field) for item in statistics) != getattr(
            overall.outcomes, field
        ):
            raise DescriptiveAnalysisError("game-group outcomes differ from overall")
    for category in _SEVERITIES:
        if sum(
            next(row.count for row in item.severity if row.category == category)
            for item in statistics
        ) != next(row.count for row in overall.severity if row.category == category):
            raise DescriptiveAnalysisError("game-group severity differs from overall")
    distributions = tuple(
        item.wdl_loss for item in statistics if item.wdl_loss is not None
    )
    overall_histogram = () if overall.wdl_loss is None else overall.wdl_loss.histogram
    if _merge_wdl_histograms(distributions) != overall_histogram:
        raise DescriptiveAnalysisError("game-group WDL totals differ from overall")
    if sum(item.first_error.games_with_error for item in statistics) != overall.first_error.games_with_error or sum(
        item.first_error.games_without_error for item in statistics
    ) != overall.first_error.games_without_error:
        raise DescriptiveAnalysisError("game-group first-error totals differ")
    if _sum_value_counts(
        row for item in statistics for row in item.first_error.ply_counts
    ) != overall.first_error.ply_counts:
        raise DescriptiveAnalysisError("game-group first-error plies differ")
    for field in ("agreements", "disagreements", "missing_best_move"):
        if sum(getattr(item.best_move, field) for item in statistics) != getattr(
            overall.best_move, field
        ):
            raise DescriptiveAnalysisError("game-group best-move totals differ")
    for kind in _FACT_KINDS:
        expected = next(item for item in overall.opportunities if item.fact_kind == kind)
        parts = tuple(
            next(item for item in stats.opportunities if item.fact_kind == kind)
            for stats in statistics
        )
        for field in (
            "eligible",
            "successes",
            "failures",
            "not_applicable",
            "missing",
        ):
            if sum(getattr(item, field) for item in parts) != getattr(expected, field):
                raise DescriptiveAnalysisError("game-group opportunity totals differ")
    for field in (
        "wdl_loss_missing",
        "centipawn_loss_available",
        "non_centipawn_transitions",
        "best_move_missing",
    ):
        if sum(getattr(item.missing_values, field) for item in statistics) != getattr(
            overall.missing_values, field
        ):
            raise DescriptiveAnalysisError("game-group missingness totals differ")


def _validate_move_statistics_partition(
    groups: Sequence[MoveGroupSummary], overall: DescriptiveStatistics
) -> None:
    statistics = tuple(group.statistics for group in groups)
    for category in _SEVERITIES:
        if sum(
            next(row.count for row in item.severity if row.category == category)
            for item in statistics
        ) != next(row.count for row in overall.severity if row.category == category):
            raise DescriptiveAnalysisError("phase severity differs from overall")
    distributions = tuple(
        item.wdl_loss for item in statistics if item.wdl_loss is not None
    )
    overall_histogram = () if overall.wdl_loss is None else overall.wdl_loss.histogram
    if _merge_wdl_histograms(distributions) != overall_histogram:
        raise DescriptiveAnalysisError("phase WDL totals differ from overall")
    for field in ("agreements", "disagreements", "missing_best_move"):
        if sum(getattr(item.best_move, field) for item in statistics) != getattr(
            overall.best_move, field
        ):
            raise DescriptiveAnalysisError("phase best-move totals differ")
    for field in (
        "wdl_loss_missing",
        "centipawn_loss_available",
        "non_centipawn_transitions",
        "best_move_missing",
    ):
        if sum(getattr(item.missing_values, field) for item in statistics) != getattr(
            overall.missing_values, field
        ):
            raise DescriptiveAnalysisError("phase missingness totals differ")


@dataclass(frozen=True, slots=True)
class _PerformanceGameRow:
    run_id: str
    source_engine_config_id: str
    source_bundle_id: str
    json_acquisition_id: str
    pgn_acquisition_id: str
    json_parser_version: str
    pgn_parser_version: str
    source_game_id: str
    source_game_fingerprint: str
    white_username: str
    black_username: str
    result: str
    end_time_utc: str
    time_class: str
    time_control: str
    moves: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _GameDatum:
    performance: _PerformanceGameRow
    move_evidence: MoveGameEvidence
    classification: GameClassificationEvidence
    lineage: EvidenceLineage
    tracked_color: str
    opponent: str
    outcome: str


@dataclass(frozen=True, slots=True)
class _MoveDatum:
    game: _GameDatum
    move: MoveRawFact
    label: MoveLabel
    phase: str
    best_move_available: bool


def _strict_bool(value: object, field_name: str) -> bool:
    if type(value) is not int or value not in (0, 1):
        raise DescriptiveAnalysisError(f"{field_name} is not a stored boolean")
    return bool(value)


def _bounded_fetch(
    connection: sqlite3.Connection,
    sql: str,
    parameters: Sequence[object],
    *,
    maximum: int,
    label: str,
) -> list[sqlite3.Row]:
    rows = connection.execute(sql, (*parameters, maximum + 1)).fetchall()
    if len(rows) > maximum:
        raise DescriptiveAnalysisError(f"selected {label} exceed the hard bound")
    return rows


def _require_regular_database_path(database_path: object) -> Path:
    if not isinstance(database_path, Path):
        raise DescriptiveAnalysisError("database_path must be a Path")
    try:
        metadata = os.lstat(database_path)
    except OSError as exc:
        raise LedgerNotFoundError(
            f"descriptive analysis database does not exist: {database_path}"
        ) from exc
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
        raise DescriptiveAnalysisError(
            "descriptive analysis database must be a direct regular file"
        )
    try:
        return database_path.resolve(strict=True)
    except OSError as exc:
        raise DescriptiveAnalysisError("database path is not canonical") from exc


def _require_max_text_query(
    connection: sqlite3.Connection,
    *,
    sql: str,
    parameters: Sequence[object],
    maximum: int,
    label: str,
) -> None:
    row = connection.execute(sql, tuple(parameters)).fetchone()
    if row is not None and row[0] is not None and int(row[0]) > maximum:
        raise DescriptiveAnalysisError(f"{label} exceeds its text-cell bound")


def _require_columns_bounded(
    connection: sqlite3.Connection,
    *,
    table: str,
    columns: Sequence[tuple[str, int]],
    where: str,
    parameters: Sequence[object],
) -> None:
    for column, maximum in columns:
        _require_max_text_query(
            connection,
            sql=(
                f"SELECT max(length(CAST({column} AS BLOB))) "
                f"FROM {table} WHERE {where}"
            ),
            parameters=parameters,
            maximum=maximum,
            label=f"{table}.{column}",
        )


def _require_join_columns_bounded(
    connection: sqlite3.Connection,
    *,
    from_sql: str,
    columns: Sequence[tuple[str, int]],
    where: str,
    parameters: Sequence[object],
) -> None:
    for column, maximum in columns:
        _require_max_text_query(
            connection,
            sql=(
                f"SELECT max(length(CAST({column} AS BLOB))) "
                f"FROM {from_sql} WHERE {where}"
            ),
            parameters=parameters,
            maximum=maximum,
            label=column,
        )


def _require_json_array_count(
    connection: sqlite3.Connection,
    *,
    table: str,
    column: str,
    where: str,
    parameters: Sequence[object],
    minimum: int,
    maximum: int,
    label: str,
) -> None:
    row = connection.execute(
        f"SELECT min(json_array_length({column})), max(json_array_length({column})) "
        f"FROM {table} WHERE {where}",
        tuple(parameters),
    ).fetchone()
    if row is None or row[0] is None or row[1] is None:
        return
    if int(row[0]) < minimum or int(row[1]) > maximum:
        raise DescriptiveAnalysisError(f"{label} is outside {minimum}-{maximum}")


def _verify_performance_hash(
    row: sqlite3.Row, label: str, *, omit: Sequence[str] = ()
) -> None:
    values = {key: row[key] for key in row.keys() if key != "content_hash"}
    if str(row["content_hash"]) != performance_row_content_hash(values, omit=omit):
        raise DescriptiveAnalysisError(f"{label} content hash is inconsistent")


def _group_rows(
    rows: Iterable[sqlite3.Row], key_field: str = "evidence_id"
) -> dict[str, list[sqlite3.Row]]:
    output: dict[str, list[sqlite3.Row]] = {}
    for row in rows:
        output.setdefault(str(row[key_field]), []).append(row)
    return output


def _group_performance_rows(
    rows: Sequence[sqlite3.Row],
) -> dict[tuple[str, str], list[sqlite3.Row]]:
    output: dict[tuple[str, str], list[sqlite3.Row]] = {}
    for row in rows:
        output.setdefault(
            (str(row["run_id"]), str(row["source_game_id"])), []
        ).append(row)
    return output


def _reconstruct_preserved_performance(
    connection: sqlite3.Connection,
    *,
    run_ids: tuple[str, ...],
    run_rows: Sequence[sqlite3.Row],
    game_rows: Sequence[sqlite3.Row],
    bounds: DescriptiveAnalysisBounds,
    v2_source_replays: dict[str, PersistedPerformanceRun],
) -> tuple[
    str,
    dict[tuple[str, str], PerformanceGameAnalysis],
    dict[tuple[str, str], _PerformanceGameRow],
]:
    """Reconstruct every persisted engine row without leaving this snapshot."""

    placeholders = ", ".join("?" for _ in run_ids)
    run_by_id = {str(row["run_id"]): row for row in run_rows}
    config_ids = tuple(sorted({str(row["config_id"]) for row in run_rows}))
    if len(config_ids) != 1:
        raise DescriptiveAnalysisError(
            "descriptive report requires exactly one engine configuration"
        )
    engine_config_id = config_ids[0]
    _require_columns_bounded(
        connection,
        table="performance_engine_configs_v1",
        columns=tuple(
            (column, MAX_DESCRIPTIVE_TEXT_CELL_BYTES)
            for column in (
                "config_id",
                "contract_version",
                "adapter_version",
                "engine_name",
                "engine_author",
                "engine_binary_sha256",
                "engine_resolved_path",
                "wdl_loss_thresholds_json",
                "content_hash",
            )
        ),
        where="config_id = ?",
        parameters=(engine_config_id,),
    )
    config_rows = _bounded_fetch(
        connection,
        "SELECT * FROM performance_engine_configs_v1 WHERE config_id = ? LIMIT ?",
        (engine_config_id,),
        maximum=1,
        label="engine configurations",
    )
    if len(config_rows) != 1:
        raise DescriptiveAnalysisError("selected engine configuration is missing")
    engine = _engine_from_row(config_rows[0])

    acquisition_ids = tuple(
        sorted(
            {
                str(row[column])
                for row in run_rows
                for column in ("json_acquisition_id", "pgn_acquisition_id")
            }
        )
    )
    acquisition_placeholders = ", ".join("?" for _ in acquisition_ids)
    _require_columns_bounded(
        connection,
        table="source_observations_v2",
        columns=(("acquisition_id", MAX_DESCRIPTIVE_TEXT_CELL_BYTES), ("retrieved_at_utc", MAX_DESCRIPTIVE_TEXT_CELL_BYTES)),
        where=f"acquisition_id IN ({acquisition_placeholders})",
        parameters=acquisition_ids,
    )
    retrieval_rows = _bounded_fetch(
        connection,
        f"SELECT acquisition_id, retrieved_at_utc FROM source_observations_v2 WHERE acquisition_id IN ({acquisition_placeholders}) ORDER BY acquisition_id LIMIT ?",
        acquisition_ids,
        maximum=len(acquisition_ids),
        label="source retrieval timestamps",
    )
    retrievals = {
        str(row["acquisition_id"]): parse_utc_text(
            str(row["retrieved_at_utc"]), "retrieved_at_utc"
        )
        for row in retrieval_rows
    }
    if set(retrievals) != set(acquisition_ids):
        raise DescriptiveAnalysisError("a performance source retrieval is missing")

    declared_positions = sum(int(row["position_count"]) for row in run_rows)
    declared_transitions = sum(int(row["transition_count"]) for row in run_rows)
    if declared_positions > bounds.max_positions:
        raise DescriptiveAnalysisError("performance positions exceed the hard bound")
    if declared_transitions > bounds.max_moves:
        raise DescriptiveAnalysisError("performance transitions exceed the hard bound")

    _require_columns_bounded(
        connection,
        table="performance_positions_v1",
        columns=(
            ("source_game_id", MAX_DESCRIPTIVE_TEXT_CELL_BYTES),
            ("fen", MAX_DESCRIPTIVE_FEN_CELL_BYTES),
            ("side_to_move", MAX_DESCRIPTIVE_TEXT_CELL_BYTES),
            ("score_kind", MAX_DESCRIPTIVE_TEXT_CELL_BYTES),
            ("best_move_uci", MAX_DESCRIPTIVE_TEXT_CELL_BYTES),
            ("pv_uci", MAX_DESCRIPTIVE_PV_CELL_BYTES),
            ("content_hash", MAX_DESCRIPTIVE_TEXT_CELL_BYTES),
        ),
        where=f"run_id IN ({placeholders})",
        parameters=run_ids,
    )
    _require_columns_bounded(
        connection,
        table="performance_move_transitions_v1",
        columns=tuple(
            (column, MAX_DESCRIPTIVE_TEXT_CELL_BYTES)
            for column in (
                "source_game_id",
                "played_move_uci",
                "mover",
                "content_hash",
            )
        ),
        where=f"run_id IN ({placeholders})",
        parameters=run_ids,
    )
    _require_columns_bounded(
        connection,
        table="performance_player_game_aggregates_v1",
        columns=tuple(
            (column, MAX_DESCRIPTIVE_TEXT_CELL_BYTES)
            for column in (
                "source_game_id",
                "player_color",
                "player_username",
                "opponent_username",
                "wdl_loss_threshold_counts_json",
                "content_hash",
            )
        ),
        where=f"run_id IN ({placeholders})",
        parameters=run_ids,
    )
    _require_columns_bounded(
        connection,
        table="performance_completed_games_v1",
        columns=tuple(
            (column, MAX_DESCRIPTIVE_TEXT_CELL_BYTES)
            for column in ("config_id", "bundle_id", "source_game_id", "run_id", "content_hash")
        ),
        where=f"run_id IN ({placeholders})",
        parameters=run_ids,
    )

    position_rows = _bounded_fetch(
        connection,
        f"SELECT * FROM performance_positions_v1 WHERE run_id IN ({placeholders}) ORDER BY run_id, source_game_id, position_index LIMIT ?",
        run_ids,
        maximum=bounds.max_positions,
        label="performance positions",
    )
    transition_rows = _bounded_fetch(
        connection,
        f"SELECT * FROM performance_move_transitions_v1 WHERE run_id IN ({placeholders}) ORDER BY run_id, source_game_id, ply LIMIT ?",
        run_ids,
        maximum=bounds.max_moves,
        label="performance transitions",
    )
    summary_rows = _bounded_fetch(
        connection,
        f"SELECT * FROM performance_player_game_aggregates_v1 WHERE run_id IN ({placeholders}) ORDER BY run_id, source_game_id, CASE player_color WHEN 'white' THEN 0 ELSE 1 END LIMIT ?",
        run_ids,
        maximum=bounds.max_games * 2,
        label="performance player summaries",
    )
    completion_rows = _bounded_fetch(
        connection,
        f"SELECT * FROM performance_completed_games_v1 WHERE run_id IN ({placeholders}) ORDER BY run_id, source_game_id LIMIT ?",
        run_ids,
        maximum=bounds.max_games,
        label="performance completion rows",
    )

    games_by_run: dict[str, list[sqlite3.Row]] = {}
    for row in game_rows:
        games_by_run.setdefault(str(row["run_id"]), []).append(row)
    positions_by_game = _group_performance_rows(position_rows)
    transitions_by_game = _group_performance_rows(transition_rows)
    summaries_by_game = _group_performance_rows(summary_rows)
    completions_by_game = _group_performance_rows(completion_rows)
    analyses: dict[tuple[str, str], PerformanceGameAnalysis] = {}
    performance_rows: dict[tuple[str, str], _PerformanceGameRow] = {}

    for run_id in run_ids:
        run = run_by_id[run_id]
        run_analyses: list[PerformanceGameAnalysis] = []
        run_games = games_by_run.get(run_id, [])
        if len(run_games) != int(run["game_count"]):
            raise DescriptiveAnalysisError("performance run game count differs")
        for game_row in run_games:
            game = _game_from_row(game_row, run=run, retrievals=retrievals)
            if not 2 <= len(game.uci_game.moves) <= 700:
                raise DescriptiveAnalysisError("performance game move count is outside 2-700")
            key = (run_id, game.source_game_id)
            raw_positions = positions_by_game.pop(key, [])
            raw_transitions = transitions_by_game.pop(key, [])
            raw_summaries = summaries_by_game.pop(key, [])
            raw_completions = completions_by_game.pop(key, [])
            positions = tuple(_position_from_row(row) for row in raw_positions)
            transitions = tuple(_transition_from_row(row) for row in raw_transitions)
            summaries = tuple(_summary_from_row(row) for row in raw_summaries)
            if len(raw_completions) != 1:
                raise DescriptiveAnalysisError(
                    "performance game requires one exact completion row"
                )
            completion = raw_completions[0]
            _verify_performance_row_hash(
                completion, table="performance completion"
            )
            if (
                str(completion["config_id"]) != engine_config_id
                or str(completion["bundle_id"]) != str(run["bundle_id"])
                or str(completion["run_id"]) != run_id
                or str(completion["source_game_id"]) != game.source_game_id
            ):
                raise DescriptiveAnalysisError(
                    "performance completion lineage is inconsistent"
                )
            try:
                analysis = PerformanceGameAnalysis(
                    game=game,
                    positions=positions,
                    transitions=transitions,
                    player_summaries=summaries,
                )
                deterministic = derive_performance_game(
                    game,
                    positions,
                    thresholds=engine.wdl_loss_thresholds,
                    winning_expectation_millionths=(
                        engine.winning_expectation_millionths
                    ),
                )
            except Exception as exc:
                raise DescriptiveAnalysisError(
                    "preserved performance analysis is invalid"
                ) from exc
            if analysis != deterministic:
                raise DescriptiveAnalysisError(
                    "performance transitions or summaries are not deterministic"
                )
            if len(summaries) != 2 or any(
                len(item.wdl_loss_threshold_counts)
                != len(engine.wdl_loss_thresholds)
                for item in summaries
            ):
                raise DescriptiveAnalysisError(
                    "performance summary thresholds differ from engine config"
                )
            analyses[key] = analysis
            run_analyses.append(analysis)
            performance_rows[key] = _PerformanceGameRow(
                run_id=run_id,
                source_engine_config_id=engine_config_id,
                source_bundle_id=game.bundle_id,
                json_acquisition_id=game.json_acquisition_id,
                pgn_acquisition_id=game.pgn_acquisition_id,
                json_parser_version=game.json_parser_version,
                pgn_parser_version=game.pgn_parser_version,
                source_game_id=game.source_game_id,
                source_game_fingerprint=str(game_row["source_game_fingerprint"]),
                white_username=game.white_username,
                black_username=game.black_username,
                result=game.result,
                end_time_utc=str(game_row["end_time_utc"]),
                time_class=game.time_class,
                time_control=game.time_control,
                moves=game.uci_game.moves,
            )
        if sum(len(item.positions) for item in run_analyses) != int(
            run["position_count"]
        ) or sum(len(item.transitions) for item in run_analyses) != int(
            run["transition_count"]
        ):
            raise DescriptiveAnalysisError("performance run child counts differ")
        try:
            reconstructed_run = PersistedPerformanceRun(
                run_id=run_id,
                bundle_id=str(run["bundle_id"]),
                username=str(run["username"]),
                json_acquisition_id=str(run["json_acquisition_id"]),
                pgn_acquisition_id=str(run["pgn_acquisition_id"]),
                json_parser_version=str(run["json_parser_version"]),
                pgn_parser_version=str(run["pgn_parser_version"]),
                requested_game_offset=int(run["requested_game_offset"]),
                requested_max_games=int(run["requested_max_games"]),
                recorded_at_utc=parse_utc_text(
                    str(run["recorded_at_utc"]), "recorded_at_utc"
                ),
                engine=engine,
                games=tuple(run_analyses),
                source_receipt=(
                    v2_source_replays[run_id].source_receipt
                    if run_id in v2_source_replays
                    else None
                ),
            )
        except Exception as exc:
            raise DescriptiveAnalysisError(
                "performance run semantic identity is inconsistent"
            ) from exc
        if run_id in v2_source_replays and reconstructed_run != v2_source_replays[run_id]:
            raise DescriptiveAnalysisError(
                "v2 performance rows differ from complete source replay"
            )

    if positions_by_game or transitions_by_game or summaries_by_game or completions_by_game:
        raise DescriptiveAnalysisError(
            "performance children reference an unselected game"
        )
    return engine_config_id, analyses, performance_rows


def _move_evidence_from_rows(
    row: sqlite3.Row,
    vocabulary_row: sqlite3.Row,
    position_rows: Sequence[sqlite3.Row],
    move_rows: Sequence[sqlite3.Row],
    label_rows: Sequence[sqlite3.Row],
    fact_rows: Sequence[sqlite3.Row],
) -> MoveGameEvidence:
    _check_move_hash(row)
    _check_move_hash(vocabulary_row)
    for child in (*position_rows, *move_rows, *label_rows, *fact_rows):
        _check_move_hash(child)
    try:
        parameters = MoveVocabularyParameters(
            inaccuracy_loss_millionths=int(vocabulary_row["inaccuracy_loss_millionths"]),
            mistake_loss_millionths=int(vocabulary_row["mistake_loss_millionths"]),
            severe_loss_millionths=int(vocabulary_row["severe_loss_millionths"]),
            first_error_loss_millionths=int(vocabulary_row["first_error_loss_millionths"]),
            winning_expectation_millionths=int(vocabulary_row["winning_expectation_millionths"]),
            losing_expectation_millionths=int(vocabulary_row["losing_expectation_millionths"]),
            recovered_expectation_millionths=int(vocabulary_row["recovered_expectation_millionths"]),
            punishment_error_loss_millionths=int(vocabulary_row["punishment_error_loss_millionths"]),
            contract_version=str(vocabulary_row["contract_version"]),
            adapter_version=str(vocabulary_row["adapter_version"]),
        )
        if parameters.vocabulary_id != str(row["vocabulary_id"]):
            raise DescriptiveAnalysisError("move vocabulary semantic identity differs")
        positions: list[MovePositionFact] = []
        for expected_index, item in enumerate(position_rows):
            if int(item["position_index"]) != expected_index:
                raise DescriptiveAnalysisError("move positions are not contiguous")
            position = MovePositionFact(
                source_game_id=str(item["source_game_id"]),
                position_index=int(item["position_index"]),
                fen=str(item["fen"]),
                side_to_move=str(item["side_to_move"]),
                score_kind=str(item["score_kind"]),
                centipawns_white=(int(item["centipawns_white"]) if item["centipawns_white"] is not None else None),
                mate_for_white=(int(item["mate_for_white"]) if item["mate_for_white"] is not None else None),
                wdl_white=(int(item["wdl_white_win"]), int(item["wdl_draw"]), int(item["wdl_white_loss"])),
                best_move_uci=(str(item["best_move_uci"]) if item["best_move_uci"] is not None else None),
                depth=int(item["depth"]),
                selective_depth=int(item["selective_depth"]),
                nodes=int(item["nodes"]),
                pv_uci=str(item["pv_uci"]),
                terminal=_strict_bool(item["terminal"], "terminal"),
            )
            if position.position_fact_id != str(item["position_fact_id"]):
                raise DescriptiveAnalysisError("move position semantic identity differs")
            positions.append(position)
        moves: list[MoveRawFact] = []
        for expected_ply, item in enumerate(move_rows, start=1):
            if (
                int(item["ply"]) != expected_ply
                or int(item["before_position_index"]) != expected_ply - 1
                or int(item["after_position_index"]) != expected_ply
            ):
                raise DescriptiveAnalysisError("move facts are not contiguous")
            move = MoveRawFact(
                source_game_id=str(item["source_game_id"]),
                ply=int(item["ply"]),
                move_number=int(item["move_number"]),
                played_move_uci=str(item["played_move_uci"]),
                mover=str(item["mover"]),
                player_username=str(item["player_username"]),
                opponent_username=str(item["opponent_username"]),
                before_position_fact_id=str(item["before_position_fact_id"]),
                after_position_fact_id=str(item["after_position_fact_id"]),
                expected_before_millionths=int(item["expected_before_millionths"]),
                expected_after_millionths=int(item["expected_after_millionths"]),
                wdl_loss_millionths=int(item["wdl_loss_millionths"]),
                centipawn_loss=(int(item["centipawn_loss"]) if item["centipawn_loss"] is not None else None),
                centipawn_loss_missing_reason=(
                    MissingValueReason(str(item["centipawn_loss_missing_reason"]))
                    if item["centipawn_loss_missing_reason"] is not None
                    else None
                ),
                missed_winning_advantage=_strict_bool(item["missed_winning_advantage"], "missed_winning_advantage"),
                missed_forced_mate=_strict_bool(item["missed_forced_mate"], "missed_forced_mate"),
            )
            if move.move_fact_id != str(item["move_fact_id"]):
                raise DescriptiveAnalysisError("move fact semantic identity differs")
            moves.append(move)
        labels: list[MoveLabel] = []
        for expected_ply, item in enumerate(label_rows, start=1):
            if int(item["ply"]) != expected_ply:
                raise DescriptiveAnalysisError("move labels are not contiguous")
            label = MoveLabel(
                move_fact_id=str(item["move_fact_id"]),
                source_game_id=str(item["source_game_id"]),
                ply=int(item["ply"]),
                player_color=str(item["player_color"]),
                severity=MoveSeverity(str(item["severity"])),
                first_error_eligible=_strict_bool(item["first_error_eligible"], "first_error_eligible"),
                played_engine_best_move=_strict_bool(item["played_engine_best_move"], "played_engine_best_move"),
                vocabulary_id=str(item["vocabulary_id"]),
            )
            if label.label_id != str(item["label_id"]):
                raise DescriptiveAnalysisError("move label semantic identity differs")
            labels.append(label)
        facts: list[PlayerGameFact] = []
        for item in fact_rows:
            fact = PlayerGameFact(
                source_game_id=str(item["source_game_id"]),
                player_color=str(item["player_color"]),
                player_username=str(item["player_username"]),
                opponent_username=str(item["opponent_username"]),
                fact_kind=MoveFactKind(str(item["fact_kind"])),
                status=MoveFactStatus(str(item["status"])),
                trigger_position_index=(int(item["trigger_position_index"]) if item["trigger_position_index"] is not None else None),
                resolution_position_index=(int(item["resolution_position_index"]) if item["resolution_position_index"] is not None else None),
                trigger_expectation_millionths=(int(item["trigger_expectation_millionths"]) if item["trigger_expectation_millionths"] is not None else None),
                missing_reason=(MissingValueReason(str(item["missing_reason"])) if item["missing_reason"] is not None else None),
                vocabulary_id=str(item["vocabulary_id"]),
            )
            if fact.fact_id != str(item["fact_id"]):
                raise DescriptiveAnalysisError("player fact semantic identity differs")
            facts.append(fact)
        evidence = MoveGameEvidence(
            source_run_id=str(row["source_run_id"]),
            source_engine_config_id=str(row["source_engine_config_id"]),
            source_bundle_id=str(row["source_bundle_id"]),
            json_acquisition_id=str(row["json_acquisition_id"]),
            pgn_acquisition_id=str(row["pgn_acquisition_id"]),
            json_parser_version=str(row["json_parser_version"]),
            pgn_parser_version=str(row["pgn_parser_version"]),
            source_game_id=str(row["source_game_id"]),
            source_game_fingerprint=str(row["source_game_fingerprint"]),
            white_username=str(row["white_username"]),
            black_username=str(row["black_username"]),
            result=str(row["result"]),
            game_end_utc=parse_utc_text(str(row["game_end_utc"]), "game_end_utc"),
            json_source_retrieved_at_utc=parse_utc_text(str(row["json_source_retrieved_at_utc"]), "json_source_retrieved_at_utc"),
            pgn_source_retrieved_at_utc=parse_utc_text(str(row["pgn_source_retrieved_at_utc"]), "pgn_source_retrieved_at_utc"),
            derived_at_utc=parse_utc_text(str(row["derived_at_utc"]), "derived_at_utc"),
            parameters=parameters,
            positions=tuple(positions),
            moves=tuple(moves),
            labels=tuple(labels),
            player_facts=tuple(facts),
        )
    except DescriptiveAnalysisError:
        raise
    except Exception as exc:
        raise DescriptiveAnalysisError("stored move evidence is invalid") from exc
    if (
        evidence.evidence_id != str(row["evidence_id"])
        or int(row["position_count"]) != len(evidence.positions)
        or int(row["move_count"]) != len(evidence.moves)
    ):
        raise DescriptiveAnalysisError("move evidence aggregate identity differs")
    return evidence


def _classification_from_rows(
    row: sqlite3.Row,
    corpus_row: sqlite3.Row,
    position_rows: Sequence[sqlite3.Row],
    path_rows: Sequence[sqlite3.Row],
    record_rows: Sequence[sqlite3.Row],
) -> GameClassificationEvidence:
    _check_classification_hash(row, "classification evidence")
    _check_classification_hash(corpus_row, "opening corpus")
    for child in (*position_rows, *path_rows, *record_rows):
        _check_classification_hash(child, "classification child")
    try:
        corpus = OpeningCorpusProvenance(
            corpus_id=str(corpus_row["corpus_id"]),
            corpus_name=str(corpus_row["corpus_name"]),
            corpus_version=str(corpus_row["corpus_version"]),
            content_sha256=str(corpus_row["content_sha256"]),
            schema_version=str(corpus_row["schema_version"]),
            record_count=int(corpus_row["record_count"]),
            duplicate_row_count=int(corpus_row["duplicate_row_count"]),
        )
        moves_raw = _classification_canonical_json(row["moves_json"], "moves_json", list)
        if not 2 <= len(moves_raw) <= 700 or any(
            not isinstance(item, str) for item in moves_raw
        ):
            raise DescriptiveAnalysisError("classification moves contain non-text values")
        moves = tuple(moves_raw)
        positions: list[PositionFacts] = []
        for expected_index, item in enumerate(position_rows):
            if int(item["position_index"]) != expected_index:
                raise DescriptiveAnalysisError("classification positions are not contiguous")
            positions.append(
                PositionFacts(
                    match_id=str(item["source_game_id"]),
                    position_index=int(item["position_index"]),
                    position_id=str(item["position_id"]),
                    replay_state_id=str(item["replay_state_id"]),
                    position_key=str(item["position_key"]),
                    fen=str(item["fen"]),
                    side_to_move=str(item["side_to_move"]),
                    castling_rights=str(item["castling_rights"]),
                    en_passant_square=str(item["en_passant_square"]),
                    halfmove_clock=int(item["halfmove_clock"]),
                    fullmove_number=int(item["fullmove_number"]),
                    phase=str(item["phase"]),
                    phase_rule=str(item["phase_rule"]),
                    white=_side_from_json(item["white_facts_json"], "white_facts_json"),
                    black=_side_from_json(item["black_facts_json"], "black_facts_json"),
                )
            )
        paths: list[OpeningPathMatch] = []
        for expected_ordinal, item in enumerate(path_rows):
            if int(item["path_ordinal"]) != expected_ordinal:
                raise DescriptiveAnalysisError("opening path ordinals are not contiguous")
            record_ids = _classification_canonical_json(item["record_ids_json"], "record_ids_json", list)
            labels = _classification_canonical_json(item["labels_json"], "labels_json", list)
            paths.append(
                OpeningPathMatch(
                    game_position_index=int(item["game_position_index"]),
                    position_id=str(item["position_id"]),
                    epd=str(item["epd"]),
                    record_ids=tuple(record_ids),
                    labels=tuple(tuple(label) for label in labels),
                )
            )
        matched_ids = _classification_canonical_json(
            row["matched_record_ids_json"], "matched_record_ids_json", list
        )
        opening = OpeningClassification(
            classification_id=str(row["opening_classification_id"]),
            match_id=str(row["source_game_id"]),
            corpus_id=str(row["opening_corpus_id"]),
            classifier_version=str(row["opening_classifier_version"]),
            status=str(row["status"]),
            selected_game_position_index=(int(row["selected_game_position_index"]) if row["selected_game_position_index"] is not None else None),
            selected_position_id=(str(row["selected_position_id"]) if row["selected_position_id"] is not None else None),
            eco=(str(row["eco"]) if row["eco"] is not None else None),
            name=(str(row["name"]) if row["name"] is not None else None),
            matched_record_ids=tuple(matched_ids),
            path_matches=tuple(paths),
        )
        records = tuple(
            OpeningRecord(
                record_id=str(item["record_id"]),
                eco=str(item["eco"]),
                name=str(item["name"]),
                pgn=str(item["pgn"]),
                uci=tuple(_classification_canonical_json(item["uci_json"], "uci_json", list)),
                epd=str(item["epd"]),
                position_id=str(item["position_id"]),
                corpus_content_sha256=str(item["corpus_content_sha256"]),
                first_source_row=int(item["first_source_row"]),
            )
            for item in record_rows
        )
        evidence = GameClassificationEvidence(
            source_run_id=str(row["source_run_id"]),
            source_engine_config_id=str(row["source_engine_config_id"]),
            source_bundle_id=str(row["source_bundle_id"]),
            json_acquisition_id=str(row["json_acquisition_id"]),
            pgn_acquisition_id=str(row["pgn_acquisition_id"]),
            json_parser_version=str(row["json_parser_version"]),
            pgn_parser_version=str(row["pgn_parser_version"]),
            source_game_id=str(row["source_game_id"]),
            source_game_fingerprint=str(row["source_game_fingerprint"]),
            source_performance_digest=str(row["source_performance_digest"]),
            white_username=str(row["white_username"]),
            black_username=str(row["black_username"]),
            result=str(row["result"]),
            game_end_utc=parse_utc_text(str(row["game_end_utc"]), "game_end_utc"),
            json_source_retrieved_at_utc=parse_utc_text(str(row["json_source_retrieved_at_utc"]), "json_source_retrieved_at_utc"),
            pgn_source_retrieved_at_utc=parse_utc_text(str(row["pgn_source_retrieved_at_utc"]), "pgn_source_retrieved_at_utc"),
            derived_at_utc=parse_utc_text(str(row["derived_at_utc"]), "derived_at_utc"),
            moves=moves,
            corpus=corpus,
            positions=tuple(positions),
            opening=opening,
            matched_records=records,
        )
    except DescriptiveAnalysisError:
        raise
    except Exception as exc:
        raise DescriptiveAnalysisError("stored classification evidence is invalid") from exc
    if (
        evidence.evidence_id != str(row["evidence_id"])
        or str(row["contract_version"]) != CLASSIFICATION_EVIDENCE_CONTRACT_VERSION
        or str(row["position_classifier_version"]) != CHESS_POSITION_CLASSIFIER_VERSION
        or str(row["opening_classifier_version"]) != OPENING_CLASSIFIER_VERSION
        or int(row["position_count"]) != len(evidence.positions)
        or int(row["move_count"]) != len(evidence.moves)
    ):
        raise DescriptiveAnalysisError("classification aggregate identity differs")
    return evidence


def _lineage_sort_key(item: EvidenceLineage) -> tuple[str, str]:
    return (item.source_run_id, item.source_game_id)


def _moves_for_game(game: _GameDatum) -> tuple[_MoveDatum, ...]:
    output: list[_MoveDatum] = []
    labels = {label.ply: label for label in game.move_evidence.labels}
    for move in game.move_evidence.moves:
        if move.mover != game.tracked_color:
            continue
        label = labels[move.ply]
        before_position = game.move_evidence.positions[move.ply - 1]
        phase_position = game.classification.positions[move.ply - 1]
        output.append(
            _MoveDatum(
                game=game,
                move=move,
                label=label,
                phase=phase_position.phase,
                best_move_available=before_position.best_move_uci is not None,
            )
        )
    return tuple(output)


def _wdl_distribution(moves: Sequence[_MoveDatum]) -> ExactWdlLossDistribution | None:
    if not moves:
        return None
    value_counts: dict[int, int] = {}
    for item in moves:
        value = item.move.wdl_loss_millionths
        value_counts[value] = value_counts.get(value, 0) + 1
    histogram = tuple(
        WdlLossValueCount(value, value_counts[value])
        for value in sorted(value_counts)
    )
    count = sum(item.count for item in histogram)
    total = sum(item.value_millionths * item.count for item in histogram)
    lower = _histogram_value_at_rank(histogram, (count + 1) // 2)
    upper = _histogram_value_at_rank(histogram, count // 2 + 1)
    median = _ratio(lower + upper, 2)
    assert median is not None
    mean = _ratio(total, count)
    assert mean is not None
    rank = (9 * count + 9) // 10
    return ExactWdlLossDistribution(
        count=count,
        sum_millionths=total,
        mean_millionths=mean,
        median_millionths=median,
        p90_millionths=_histogram_value_at_rank(histogram, rank),
        histogram=histogram,
    )


def _severity(moves: Sequence[_MoveDatum]) -> tuple[CategoryCountRate, ...]:
    counts = {name: 0 for name in _SEVERITIES}
    for item in moves:
        counts[item.label.severity.value] += 1
    return tuple(
        CategoryCountRate(name, counts[name], _ratio(counts[name], len(moves)))
        for name in _SEVERITIES
    )


def _best_move(moves: Sequence[_MoveDatum]) -> BestMoveAgreement:
    agreements = sum(
        item.label.played_engine_best_move
        for item in moves
        if item.best_move_available
    )
    available = sum(item.best_move_available for item in moves)
    missing = len(moves) - available
    return BestMoveAgreement(
        agreements=agreements,
        disagreements=available - agreements,
        missing_best_move=missing,
        agreement_rate=_ratio(agreements, available),
    )


def _missing(moves: Sequence[_MoveDatum]) -> MissingValueCounts:
    non_centipawn = sum(item.move.centipawn_loss is None for item in moves)
    return MissingValueCounts(
        wdl_loss_missing=0,
        centipawn_loss_available=len(moves) - non_centipawn,
        non_centipawn_transitions=non_centipawn,
        best_move_missing=sum(not item.best_move_available for item in moves),
    )


def _opportunities(games: Sequence[_GameDatum]) -> tuple[OpportunitySummary, ...]:
    counts = {
        kind: {status: 0 for status in ("success", "failure", "not_applicable", "missing")}
        for kind in _FACT_KINDS
    }
    for game in games:
        facts = tuple(
            item
            for item in game.move_evidence.player_facts
            if item.player_color == game.tracked_color
        )
        if len(facts) != 3:
            raise DescriptiveAnalysisError("tracked opportunity facts are incomplete")
        for fact in facts:
            counts[fact.fact_kind.value][fact.status.value] += 1
    output: list[OpportunitySummary] = []
    for kind in _FACT_KINDS:
        values = counts[kind]
        eligible = values["success"] + values["failure"]
        output.append(
            OpportunitySummary(
                fact_kind=kind,
                eligible=eligible,
                successes=values["success"],
                failures=values["failure"],
                not_applicable=values["not_applicable"],
                missing=values["missing"],
                success_rate=_ratio(values["success"], eligible),
            )
        )
    return tuple(output)


def _first_errors(games: Sequence[_GameDatum]) -> FirstErrorDistribution:
    ply_counts: dict[int, int] = {}
    move_counts: dict[int, int] = {}
    without = 0
    for game in games:
        candidates = tuple(
            label
            for label in game.move_evidence.labels
            if label.player_color == game.tracked_color and label.first_error_eligible
        )
        if not candidates:
            without += 1
            continue
        if len(candidates) != 1:
            raise DescriptiveAnalysisError("a game has multiple first qualifying errors")
        ply = candidates[0].ply
        full_move = (ply + 1) // 2
        ply_counts[ply] = ply_counts.get(ply, 0) + 1
        move_counts[full_move] = move_counts.get(full_move, 0) + 1
    return FirstErrorDistribution(
        games_with_error=len(games) - without,
        games_without_error=without,
        ply_counts=tuple(ValueCount(value, ply_counts[value]) for value in sorted(ply_counts)),
        full_move_counts=tuple(ValueCount(value, move_counts[value]) for value in sorted(move_counts)),
    )


def _outcomes(games: Sequence[_GameDatum]) -> OutcomeCounts:
    return OutcomeCounts(
        wins=sum(game.outcome == "win" for game in games),
        draws=sum(game.outcome == "draw" for game in games),
        losses=sum(game.outcome == "loss" for game in games),
    )


def _descriptive_stats(games: Sequence[_GameDatum]) -> DescriptiveStatistics:
    moves = tuple(item for game in games for item in _moves_for_game(game))
    return DescriptiveStatistics(
        game_count=len(games),
        move_count=len(moves),
        outcomes=_outcomes(games),
        severity=_severity(moves),
        wdl_loss=_wdl_distribution(moves),
        first_error=_first_errors(games),
        best_move=_best_move(moves),
        opportunities=_opportunities(games),
        missing_values=_missing(moves),
    )


def _move_stats(moves: Sequence[_MoveDatum]) -> MoveStatistics:
    game_count = len({item.game.lineage.move_evidence_id for item in moves})
    return MoveStatistics(
        game_count=game_count,
        move_count=len(moves),
        severity=_severity(moves),
        wdl_loss=_wdl_distribution(moves),
        best_move=_best_move(moves),
        missing_values=_missing(moves),
    )


def _disclosure(
    games: int, moves: int, bounds: DescriptiveAnalysisBounds
) -> MinimumCountDisclosure:
    return MinimumCountDisclosure(
        observed_games=games,
        required_games=bounds.minimum_group_games,
        meets_game_minimum=games >= bounds.minimum_group_games,
        observed_moves=moves,
        required_moves=bounds.minimum_group_moves,
        meets_move_minimum=moves >= bounds.minimum_group_moves,
    )


def _severe_bucket(move_number: int) -> str:
    if move_number <= 10:
        return "01-10"
    if move_number <= 20:
        return "11-20"
    if move_number <= 30:
        return "21-30"
    if move_number <= 40:
        return "31-40"
    return "41+"


def _game_group_key(game: _GameDatum, dimension: str) -> GroupKey:
    opening = game.classification.opening
    opening_values = (
        ("opening_status", opening.status),
        ("opening_eco", opening.eco or ""),
        ("opening_name", opening.name or ""),
        ("opening_selected_position_id", opening.selected_position_id or ""),
        (
            "opening_matched_record_ids_json",
            canonical_json(list(opening.matched_record_ids)),
        ),
    )
    opponent_value = (("opponent_username_casefold", game.opponent.casefold()),)
    color_value = (("color", game.tracked_color),)
    time_class_value = (("time_class", game.performance.time_class),)
    if dimension == "opening":
        return GroupKey(dimension="opening", values=opening_values)
    if dimension == "opponent":
        return GroupKey("opponent", opponent_value)
    if dimension == "color":
        return GroupKey("color", color_value)
    if dimension == "time_class":
        return GroupKey("time_class", (("time_class", game.performance.time_class),))
    if dimension == "time_control":
        return GroupKey("time_control", (("time_control", game.performance.time_control),))
    if dimension == "opening_opponent":
        return GroupKey("opening_opponent", opening_values + opponent_value)
    if dimension == "opening_color":
        return GroupKey("opening_color", opening_values + color_value)
    if dimension == "opponent_color_time_class":
        return GroupKey(
            "opponent_color_time_class",
            opponent_value + color_value + time_class_value,
        )
    raise DescriptiveAnalysisError("unsupported game grouping dimension")


def _build_groups(
    games: Sequence[_GameDatum], bounds: DescriptiveAnalysisBounds
) -> tuple[tuple[GameGroupSummary, ...], tuple[MoveGroupSummary, ...]]:
    game_maps: dict[GroupKey, list[_GameDatum]] = {}
    for game in games:
        for dimension in (
            "opening",
            "opponent",
            "color",
            "time_class",
            "time_control",
            "opening_opponent",
            "opening_color",
            "opponent_color_time_class",
        ):
            game_maps.setdefault(_game_group_key(game, dimension), []).append(game)

    phase_maps: dict[GroupKey, list[_MoveDatum]] = {}
    bucket_maps: dict[GroupKey, list[_MoveDatum]] = {}
    for game in games:
        for move in _moves_for_game(game):
            phase_key = GroupKey("phase", (("phase", move.phase),))
            phase_maps.setdefault(phase_key, []).append(move)
            if move.label.severity is MoveSeverity.SEVERE:
                bucket_key = GroupKey(
                    "severe_error_move_number_bucket",
                    (("bucket", _severe_bucket(move.move.move_number)),),
                )
                bucket_maps.setdefault(bucket_key, []).append(move)
    if len(game_maps) + len(phase_maps) + len(bucket_maps) > bounds.max_groups:
        raise DescriptiveAnalysisError("descriptive subgroup count exceeds the hard bound")

    game_groups: list[GameGroupSummary] = []
    for key in sorted(game_maps, key=lambda item: (item.dimension, item.values)):
        members = tuple(game_maps[key])
        statistics = _descriptive_stats(members)
        lineage = tuple(sorted((item.lineage for item in members), key=_lineage_sort_key))
        game_groups.append(
            GameGroupSummary(
                key=key,
                statistics=statistics,
                disclosure=_disclosure(statistics.game_count, statistics.move_count, bounds),
                contributing_lineage=lineage,
            )
        )
    move_groups: list[MoveGroupSummary] = []
    combined = {**phase_maps, **bucket_maps}
    for key in sorted(combined, key=lambda item: (item.dimension, item.values)):
        members = tuple(combined[key])
        statistics = _move_stats(members)
        lineage = tuple(
            sorted(
                {item.game.lineage for item in members},
                key=_lineage_sort_key,
            )
        )
        move_groups.append(
            MoveGroupSummary(
                key=key,
                statistics=statistics,
                disclosure=_disclosure(statistics.game_count, statistics.move_count, bounds),
                contributing_lineage=lineage,
            )
        )
    return tuple(game_groups), tuple(move_groups)


def _validate_pair(
    performance: _PerformanceGameRow,
    performance_analysis: PerformanceGameAnalysis,
    engine_config_id: str,
    move: MoveGameEvidence,
    classification: GameClassificationEvidence,
    tracked_casefold: str,
) -> _GameDatum:
    common_move = (
        move.source_run_id,
        move.source_game_id,
        move.source_engine_config_id,
        move.source_bundle_id,
        move.json_acquisition_id,
        move.pgn_acquisition_id,
        move.json_parser_version,
        move.pgn_parser_version,
        move.source_game_fingerprint,
        move.white_username,
        move.black_username,
        move.result,
    )
    common_classification = (
        classification.source_run_id,
        classification.source_game_id,
        classification.source_engine_config_id,
        classification.source_bundle_id,
        classification.json_acquisition_id,
        classification.pgn_acquisition_id,
        classification.json_parser_version,
        classification.pgn_parser_version,
        classification.source_game_fingerprint,
        classification.white_username,
        classification.black_username,
        classification.result,
    )
    if common_move != common_classification:
        raise DescriptiveAnalysisError("move and classification lineages differ")
    source_game = performance_analysis.game
    expected_move_positions = tuple(
        MovePositionFact.from_performance(item)
        for item in performance_analysis.positions
    )
    transition_rows = tuple(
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
        for item in performance_analysis.transitions
    )
    move_transition_rows = tuple(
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
    if (
        performance.run_id != move.source_run_id
        or performance.source_engine_config_id != move.source_engine_config_id
        or performance.source_bundle_id != move.source_bundle_id
        or performance.json_acquisition_id != move.json_acquisition_id
        or performance.pgn_acquisition_id != move.pgn_acquisition_id
        or performance.json_parser_version != move.json_parser_version
        or performance.pgn_parser_version != move.pgn_parser_version
        or engine_config_id != move.source_engine_config_id
        or performance.source_game_id != move.source_game_id
        or performance.source_game_fingerprint != move.source_game_fingerprint
        or performance.white_username != move.white_username
        or performance.black_username != move.black_username
        or performance.result != move.result
        or parse_utc_text(performance.end_time_utc, "end_time_utc")
        != move.game_end_utc
        or source_game.json_source_retrieved_at_utc
        != move.json_source_retrieved_at_utc
        or source_game.pgn_source_retrieved_at_utc
        != move.pgn_source_retrieved_at_utc
        or performance.moves != tuple(item.played_move_uci for item in move.moves)
        or performance.moves != classification.moves
        or expected_move_positions != move.positions
        or transition_rows != move_transition_rows
        or performance_analysis_digest(performance_analysis)
        != classification.source_performance_digest
        or len(move.positions) != len(classification.positions)
        or any(
            move_position.fen != classified_position.fen
            or move_position.side_to_move != classified_position.side_to_move
            for move_position, classified_position in zip(
                move.positions, classification.positions, strict=True
            )
        )
    ):
        raise DescriptiveAnalysisError("derived evidence differs from its source game")
    white_match = performance.white_username.casefold() == tracked_casefold
    black_match = performance.black_username.casefold() == tracked_casefold
    if white_match == black_match:
        raise DescriptiveAnalysisError("tracked player is not exactly one game participant")
    color = "white" if white_match else "black"
    opponent = performance.black_username if white_match else performance.white_username
    if performance.result == "1/2-1/2":
        outcome = "draw"
    elif (performance.result == "1-0") == (color == "white"):
        outcome = "win"
    else:
        outcome = "loss"
    lineage = EvidenceLineage(
        source_run_id=move.source_run_id,
        engine_config_id=engine_config_id,
        source_game_id=move.source_game_id,
        source_game_fingerprint=move.source_game_fingerprint,
        move_evidence_id=move.evidence_id,
        classification_evidence_id=classification.evidence_id,
        vocabulary_id=move.parameters.vocabulary_id,
        opening_corpus_id=classification.corpus.corpus_id,
    )
    return _GameDatum(
        performance=performance,
        move_evidence=move,
        classification=classification,
        lineage=lineage,
        tracked_color=color,
        opponent=opponent,
        outcome=outcome,
    )


def build_descriptive_report(
    database_path: Path,
    *,
    source_run_ids: Sequence[str],
    tracked_username: str,
    vocabulary_id: str,
    opening_corpus_id: str,
    bounds: DescriptiveAnalysisBounds,
) -> DescriptiveAnalysisReport:
    """Build one immutable report from an exact read-only SQLite snapshot.

    The vocabulary and opening corpus are required selectors, rather than
    silently choosing the newest rows.  Every selected performance game must
    resolve to exactly one evidence set in each derived layer.
    """

    if not isinstance(bounds, DescriptiveAnalysisBounds):
        raise DescriptiveAnalysisError("bounds must be DescriptiveAnalysisBounds")
    resolved_database_path = _require_regular_database_path(database_path)
    tracked = _strict_text(tracked_username, "tracked_username").strip().casefold()
    vocabulary_id = _require_id(
        vocabulary_id, "vocabulary_id", "move-vocabulary-v1"
    )
    opening_corpus_id = _require_id(
        opening_corpus_id, "opening_corpus_id", "opening-corpus-v1"
    )
    if isinstance(source_run_ids, (str, bytes)):
        raise DescriptiveAnalysisError("source_run_ids must be a bounded ID sequence")
    try:
        requested = tuple(islice(iter(source_run_ids), bounds.max_runs + 1))
    except TypeError as exc:
        raise DescriptiveAnalysisError("source_run_ids must be iterable") from exc
    if not requested or len(requested) > bounds.max_runs:
        raise DescriptiveAnalysisError("source run selection exceeds the hard bound")
    if any(not isinstance(item, str) or not _RUN_ID_RE.fullmatch(item) for item in requested):
        raise DescriptiveAnalysisError("source run selection contains a malformed ID")
    if len(set(requested)) != len(requested):
        raise DescriptiveAnalysisError("source run selection contains duplicates")
    run_ids = tuple(sorted(requested))
    v2_run_ids = tuple(
        run_id for run_id in run_ids if performance_run_version(run_id) == 2
    )
    v2_source_replays: dict[str, PersistedPerformanceRun] = {}
    if v2_run_ids:
        try:
            replayed = read_persisted_performance_runs(
                resolved_database_path,
                run_ids=v2_run_ids,
                bounds=PerformanceReplayBounds(
                    max_games=bounds.max_games,
                    max_positions=min(bounds.max_positions, MAX_REPLAY_POSITIONS),
                    max_transitions=bounds.max_moves,
                ),
            )
        except LedgerConflictError as exc:
            raise DescriptiveAnalysisError(
                "v2 source runs failed complete retained-source replay"
            ) from exc
        v2_source_replays = {item.run_id: item for item in replayed}
    placeholders = ", ".join("?" for _ in run_ids)
    uri = resolved_database_path.as_uri() + "?mode=ro"

    try:
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            connection.row_factory = sqlite3.Row
            current_length_limit = connection.getlimit(sqlite3.SQLITE_LIMIT_LENGTH)
            connection.setlimit(
                sqlite3.SQLITE_LIMIT_LENGTH,
                min(current_length_limit, MAX_DESCRIPTIVE_SQLITE_LENGTH),
            )
            connection.execute("PRAGMA query_only = ON")
            connection.execute("BEGIN")
            migration_placeholders = ", ".join("?" for _ in _REQUIRED_MIGRATIONS)
            migration_rows = connection.execute(
                f"SELECT migration_id FROM schema_migrations WHERE migration_id IN ({migration_placeholders})",
                tuple(sorted(_REQUIRED_MIGRATIONS)),
            ).fetchall()
            if {str(row["migration_id"]) for row in migration_rows} != _REQUIRED_MIGRATIONS:
                raise DescriptiveAnalysisError(
                    "descriptive analysis requires performance plus v1 and v2 move/classification migrations"
                )

            _require_columns_bounded(
                connection,
                table="performance_analysis_runs_v1",
                columns=tuple(
                    (column, MAX_DESCRIPTIVE_TEXT_CELL_BYTES)
                    for column in (
                        "run_id",
                        "config_id",
                        "bundle_id",
                        "username",
                        "json_acquisition_id",
                        "pgn_acquisition_id",
                        "json_parser_version",
                        "pgn_parser_version",
                        "trust_contract_version",
                        "source_adapter_version",
                        "recorded_at_utc",
                        "content_hash",
                    )
                ),
                where=f"run_id IN ({placeholders})",
                parameters=run_ids,
            )
            run_rows = _bounded_fetch(
                connection,
                f"SELECT * FROM performance_analysis_runs_v1 WHERE run_id IN ({placeholders}) ORDER BY run_id LIMIT ?",
                run_ids,
                maximum=bounds.max_runs,
                label="performance runs",
            )
            if {str(row["run_id"]) for row in run_rows} != set(run_ids):
                raise LedgerNotFoundError("one or more exact performance runs were not found")
            for row in run_rows:
                _verify_performance_hash(row, "performance run", omit=("recorded_at_utc",))
                if str(row["username"]).casefold() != tracked:
                    raise DescriptiveAnalysisError("selected run belongs to another player")
                if (
                    performance_run_version(str(row["run_id"])) == 1
                    and str(row["trust_contract_version"])
                    != CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION
                ):
                    raise DescriptiveAnalysisError("performance run trust contract is unsupported")
                if str(row["source_adapter_version"]) != PERFORMANCE_ADAPTER_VERSION:
                    raise DescriptiveAnalysisError("performance run adapter is unsupported")

            game_count = int(
                connection.execute(
                    f"SELECT count(*) FROM performance_games_v1 WHERE run_id IN ({placeholders})",
                    run_ids,
                ).fetchone()[0]
            )
            if not 1 <= game_count <= bounds.max_games:
                raise DescriptiveAnalysisError("selected games exceed the hard bound")
            _require_columns_bounded(
                connection,
                table="performance_games_v1",
                columns=tuple(
                    (column, MAX_DESCRIPTIVE_TEXT_CELL_BYTES)
                    for column in (
                        "source_game_id",
                        "source_game_fingerprint",
                        "canonical_game_url",
                        "start_time_utc",
                        "end_time_utc",
                        "ratings_available_at_utc",
                        "start_time_source",
                        "rules",
                        "time_class",
                        "time_control",
                        "white_username",
                        "black_username",
                        "result",
                        "requested_player_color",
                        "moves_json",
                        "content_hash",
                    )
                ),
                where=f"run_id IN ({placeholders})",
                parameters=run_ids,
            )
            _require_json_array_count(
                connection,
                table="performance_games_v1",
                column="moves_json",
                where=f"run_id IN ({placeholders})",
                parameters=run_ids,
                minimum=2,
                maximum=700,
                label="performance moves_json ply count",
            )
            game_rows = _bounded_fetch(
                connection,
                f"SELECT * FROM performance_games_v1 WHERE run_id IN ({placeholders}) ORDER BY run_id, start_time_utc, end_time_utc, source_game_id LIMIT ?",
                run_ids,
                maximum=bounds.max_games,
                label="performance games",
            )
            seen_source_games: set[str] = set()
            for row in game_rows:
                source_game_id = str(row["source_game_id"])
                if source_game_id in seen_source_games:
                    raise DescriptiveAnalysisError(
                        "a source game appears in multiple selected run lineages"
                    )
                seen_source_games.add(source_game_id)
            (
                engine_config_id,
                performance_analyses,
                performance_games,
            ) = _reconstruct_preserved_performance(
                connection,
                run_ids=run_ids,
                run_rows=run_rows,
                game_rows=game_rows,
                bounds=bounds,
                v2_source_replays=v2_source_replays,
            )

            _require_columns_bounded(
                connection,
                table="move_game_evidence_sets_v1",
                columns=tuple(
                    (column, MAX_DESCRIPTIVE_TEXT_CELL_BYTES)
                    for column in (
                        "evidence_id",
                        "vocabulary_id",
                        "source_run_id",
                        "source_engine_config_id",
                        "source_bundle_id",
                        "json_acquisition_id",
                        "pgn_acquisition_id",
                        "json_parser_version",
                        "pgn_parser_version",
                        "source_game_id",
                        "source_game_fingerprint",
                        "white_username",
                        "black_username",
                        "result",
                        "game_end_utc",
                        "json_source_retrieved_at_utc",
                        "pgn_source_retrieved_at_utc",
                        "derived_at_utc",
                        "content_hash",
                    )
                ),
                where=f"source_run_id IN ({placeholders}) AND vocabulary_id = ?",
                parameters=(*run_ids, vocabulary_id),
            )
            _require_columns_bounded(
                connection,
                table="game_classification_evidence_sets_v1",
                columns=tuple(
                    (column, MAX_DESCRIPTIVE_TEXT_CELL_BYTES)
                    for column in (
                        "evidence_id",
                        "contract_version",
                        "source_run_id",
                        "source_engine_config_id",
                        "source_bundle_id",
                        "json_acquisition_id",
                        "pgn_acquisition_id",
                        "json_parser_version",
                        "pgn_parser_version",
                        "source_game_id",
                        "source_game_fingerprint",
                        "source_performance_digest",
                        "white_username",
                        "black_username",
                        "result",
                        "game_end_utc",
                        "json_source_retrieved_at_utc",
                        "pgn_source_retrieved_at_utc",
                        "derived_at_utc",
                        "moves_json",
                        "opening_corpus_id",
                        "position_classifier_version",
                        "opening_classifier_version",
                        "opening_classification_id",
                        "status",
                        "selected_position_id",
                        "eco",
                        "name",
                        "matched_record_ids_json",
                        "content_hash",
                    )
                ),
                where=f"source_run_id IN ({placeholders}) AND opening_corpus_id = ?",
                parameters=(*run_ids, opening_corpus_id),
            )
            _require_json_array_count(
                connection,
                table="game_classification_evidence_sets_v1",
                column="moves_json",
                where=f"source_run_id IN ({placeholders}) AND opening_corpus_id = ?",
                parameters=(*run_ids, opening_corpus_id),
                minimum=2,
                maximum=700,
                label="classification moves_json ply count",
            )
            move_headers = _bounded_fetch(
                connection,
                f"SELECT * FROM move_game_evidence_sets_v1 WHERE source_run_id IN ({placeholders}) AND vocabulary_id = ? ORDER BY source_run_id, source_game_id, evidence_id LIMIT ?",
                (*run_ids, vocabulary_id),
                maximum=bounds.max_games,
                label="move evidence sets",
            )
            class_headers = _bounded_fetch(
                connection,
                f"SELECT * FROM game_classification_evidence_sets_v1 WHERE source_run_id IN ({placeholders}) AND opening_corpus_id = ? ORDER BY source_run_id, source_game_id, evidence_id LIMIT ?",
                (*run_ids, opening_corpus_id),
                maximum=bounds.max_games,
                label="classification evidence sets",
            )
            def header_map(rows: Sequence[sqlite3.Row], label: str) -> dict[tuple[str, str], sqlite3.Row]:
                output: dict[tuple[str, str], sqlite3.Row] = {}
                for item in rows:
                    key = (str(item["source_run_id"]), str(item["source_game_id"]))
                    if key in output:
                        raise DescriptiveAnalysisError(f"{label} selection is ambiguous")
                    output[key] = item
                if set(output) != set(performance_games):
                    raise DescriptiveAnalysisError(f"{label} does not resolve exactly one row per game")
                return output
            move_header_by_game = header_map(move_headers, "move evidence")
            class_header_by_game = header_map(class_headers, "classification evidence")

            for item, label in (
                *((row, "move evidence") for row in move_headers),
                *((row, "classification evidence") for row in class_headers),
            ):
                move_count = int(item["move_count"])
                position_count = int(item["position_count"])
                if not 2 <= move_count <= 700 or position_count != move_count + 1:
                    raise DescriptiveAnalysisError(
                        f"{label} per-game row counts are outside the hard bound"
                    )

            move_total = sum(int(row["move_count"]) for row in move_headers)
            move_position_total = sum(int(row["position_count"]) for row in move_headers)
            class_position_total = sum(int(row["position_count"]) for row in class_headers)
            performance_position_total = sum(int(row["position_count"]) for row in run_rows)
            performance_transition_total = sum(int(row["transition_count"]) for row in run_rows)
            selected_move_count = performance_transition_total + move_total * 2
            selected_position_count = (
                performance_position_total
                + move_position_total
                + class_position_total
            )
            if selected_move_count > bounds.max_moves:
                raise DescriptiveAnalysisError("selected move-shaped rows exceed the hard bound")
            if selected_position_count > bounds.max_positions:
                raise DescriptiveAnalysisError("selected positions exceed the hard bound")

            opening_path_total = int(
                connection.execute(
                    f"SELECT count(*) FROM opening_path_matches_v1 AS p JOIN game_classification_evidence_sets_v1 AS e ON e.evidence_id = p.evidence_id WHERE e.source_run_id IN ({placeholders}) AND e.opening_corpus_id = ?",
                    (*run_ids, opening_corpus_id),
                ).fetchone()[0]
            )
            opening_record_total = int(
                connection.execute(
                    f"SELECT count(*) FROM opening_record_snapshots_v1 AS r JOIN game_classification_evidence_sets_v1 AS e ON e.evidence_id = r.evidence_id WHERE e.source_run_id IN ({placeholders}) AND e.opening_corpus_id = ?",
                    (*run_ids, opening_corpus_id),
                ).fetchone()[0]
            )
            selected_opening_row_count = opening_path_total + opening_record_total
            if selected_opening_row_count > bounds.max_opening_rows:
                raise DescriptiveAnalysisError("selected opening rows exceed the hard bound")

            _require_columns_bounded(
                connection,
                table="move_vocabulary_configs_v1",
                columns=tuple(
                    (column, MAX_DESCRIPTIVE_TEXT_CELL_BYTES)
                    for column in (
                        "vocabulary_id",
                        "contract_version",
                        "adapter_version",
                        "content_hash",
                    )
                ),
                where="vocabulary_id = ?",
                parameters=(vocabulary_id,),
            )
            _require_columns_bounded(
                connection,
                table="opening_corpus_provenance_v1",
                columns=tuple(
                    (column, MAX_DESCRIPTIVE_TEXT_CELL_BYTES)
                    for column in (
                        "corpus_id",
                        "corpus_name",
                        "corpus_version",
                        "content_sha256",
                        "schema_version",
                        "content_hash",
                    )
                ),
                where="corpus_id = ?",
                parameters=(opening_corpus_id,),
            )
            vocabulary_row = connection.execute(
                "SELECT * FROM move_vocabulary_configs_v1 WHERE vocabulary_id = ?",
                (vocabulary_id,),
            ).fetchone()
            corpus_row = connection.execute(
                "SELECT * FROM opening_corpus_provenance_v1 WHERE corpus_id = ?",
                (opening_corpus_id,),
            ).fetchone()
            if vocabulary_row is None or corpus_row is None:
                raise DescriptiveAnalysisError("selected vocabulary or corpus metadata is missing")

            move_join = (
                "move_raw_positions_v1 AS p JOIN move_game_evidence_sets_v1 AS e "
                "ON e.evidence_id = p.evidence_id"
            )
            move_where = (
                f"e.source_run_id IN ({placeholders}) AND e.vocabulary_id = ?"
            )
            _require_join_columns_bounded(
                connection,
                from_sql=move_join,
                columns=(
                    ("p.evidence_id", MAX_DESCRIPTIVE_TEXT_CELL_BYTES),
                    ("p.source_game_id", MAX_DESCRIPTIVE_TEXT_CELL_BYTES),
                    ("p.position_fact_id", MAX_DESCRIPTIVE_TEXT_CELL_BYTES),
                    ("p.fen", MAX_DESCRIPTIVE_FEN_CELL_BYTES),
                    ("p.side_to_move", MAX_DESCRIPTIVE_TEXT_CELL_BYTES),
                    ("p.score_kind", MAX_DESCRIPTIVE_TEXT_CELL_BYTES),
                    ("p.best_move_uci", MAX_DESCRIPTIVE_TEXT_CELL_BYTES),
                    ("p.pv_uci", MAX_DESCRIPTIVE_PV_CELL_BYTES),
                    ("p.content_hash", MAX_DESCRIPTIVE_TEXT_CELL_BYTES),
                ),
                where=move_where,
                parameters=(*run_ids, vocabulary_id),
            )
            _require_join_columns_bounded(
                connection,
                from_sql=(
                    "move_raw_facts_v1 AS m JOIN move_game_evidence_sets_v1 AS e "
                    "ON e.evidence_id = m.evidence_id"
                ),
                columns=tuple(
                    (f"m.{column}", MAX_DESCRIPTIVE_TEXT_CELL_BYTES)
                    for column in (
                        "evidence_id",
                        "source_game_id",
                        "move_fact_id",
                        "played_move_uci",
                        "mover",
                        "player_username",
                        "opponent_username",
                        "before_position_fact_id",
                        "after_position_fact_id",
                        "centipawn_loss_missing_reason",
                        "content_hash",
                    )
                ),
                where=move_where,
                parameters=(*run_ids, vocabulary_id),
            )
            _require_join_columns_bounded(
                connection,
                from_sql=(
                    "move_derived_labels_v1 AS l JOIN move_game_evidence_sets_v1 AS e "
                    "ON e.evidence_id = l.evidence_id"
                ),
                columns=tuple(
                    (f"l.{column}", MAX_DESCRIPTIVE_TEXT_CELL_BYTES)
                    for column in (
                        "evidence_id",
                        "source_game_id",
                        "label_id",
                        "move_fact_id",
                        "vocabulary_id",
                        "player_color",
                        "severity",
                        "content_hash",
                    )
                ),
                where=move_where,
                parameters=(*run_ids, vocabulary_id),
            )
            _require_join_columns_bounded(
                connection,
                from_sql=(
                    "move_player_game_facts_v1 AS f JOIN move_game_evidence_sets_v1 AS e "
                    "ON e.evidence_id = f.evidence_id"
                ),
                columns=tuple(
                    (f"f.{column}", MAX_DESCRIPTIVE_TEXT_CELL_BYTES)
                    for column in (
                        "evidence_id",
                        "source_game_id",
                        "player_color",
                        "player_username",
                        "opponent_username",
                        "fact_kind",
                        "fact_id",
                        "vocabulary_id",
                        "status",
                        "missing_reason",
                        "content_hash",
                    )
                ),
                where=move_where,
                parameters=(*run_ids, vocabulary_id),
            )

            class_where = (
                f"e.source_run_id IN ({placeholders}) AND e.opening_corpus_id = ?"
            )
            _require_join_columns_bounded(
                connection,
                from_sql=(
                    "game_position_facts_v1 AS p JOIN game_classification_evidence_sets_v1 AS e "
                    "ON e.evidence_id = p.evidence_id"
                ),
                columns=(
                    ("p.evidence_id", MAX_DESCRIPTIVE_TEXT_CELL_BYTES),
                    ("p.source_game_id", MAX_DESCRIPTIVE_TEXT_CELL_BYTES),
                    ("p.position_id", MAX_DESCRIPTIVE_TEXT_CELL_BYTES),
                    ("p.replay_state_id", MAX_DESCRIPTIVE_TEXT_CELL_BYTES),
                    ("p.position_key", MAX_DESCRIPTIVE_TEXT_CELL_BYTES),
                    ("p.fen", MAX_DESCRIPTIVE_FEN_CELL_BYTES),
                    ("p.side_to_move", MAX_DESCRIPTIVE_TEXT_CELL_BYTES),
                    ("p.castling_rights", MAX_DESCRIPTIVE_TEXT_CELL_BYTES),
                    ("p.en_passant_square", MAX_DESCRIPTIVE_TEXT_CELL_BYTES),
                    ("p.phase", MAX_DESCRIPTIVE_TEXT_CELL_BYTES),
                    ("p.phase_rule", MAX_DESCRIPTIVE_TEXT_CELL_BYTES),
                    ("p.white_facts_json", MAX_DESCRIPTIVE_TEXT_CELL_BYTES),
                    ("p.black_facts_json", MAX_DESCRIPTIVE_TEXT_CELL_BYTES),
                    ("p.content_hash", MAX_DESCRIPTIVE_TEXT_CELL_BYTES),
                ),
                where=class_where,
                parameters=(*run_ids, opening_corpus_id),
            )
            _require_join_columns_bounded(
                connection,
                from_sql=(
                    "opening_path_matches_v1 AS p JOIN game_classification_evidence_sets_v1 AS e "
                    "ON e.evidence_id = p.evidence_id"
                ),
                columns=tuple(
                    (f"p.{column}", MAX_DESCRIPTIVE_TEXT_CELL_BYTES)
                    for column in (
                        "evidence_id",
                        "position_id",
                        "epd",
                        "record_ids_json",
                        "labels_json",
                        "content_hash",
                    )
                ),
                where=class_where,
                parameters=(*run_ids, opening_corpus_id),
            )
            _require_join_columns_bounded(
                connection,
                from_sql=(
                    "opening_record_snapshots_v1 AS r JOIN game_classification_evidence_sets_v1 AS e "
                    "ON e.evidence_id = r.evidence_id"
                ),
                columns=tuple(
                    (f"r.{column}", MAX_DESCRIPTIVE_TEXT_CELL_BYTES)
                    for column in (
                        "evidence_id",
                        "record_id",
                        "eco",
                        "name",
                        "pgn",
                        "uci_json",
                        "epd",
                        "position_id",
                        "corpus_content_sha256",
                        "content_hash",
                    )
                ),
                where=class_where,
                parameters=(*run_ids, opening_corpus_id),
            )

            move_position_rows = _bounded_fetch(
                connection,
                f"SELECT p.* FROM move_raw_positions_v1 AS p JOIN move_game_evidence_sets_v1 AS e ON e.evidence_id = p.evidence_id WHERE e.source_run_id IN ({placeholders}) AND e.vocabulary_id = ? ORDER BY p.evidence_id, p.position_index LIMIT ?",
                (*run_ids, vocabulary_id),
                maximum=bounds.max_positions,
                label="move positions",
            )
            move_rows = _bounded_fetch(
                connection,
                f"SELECT m.* FROM move_raw_facts_v1 AS m JOIN move_game_evidence_sets_v1 AS e ON e.evidence_id = m.evidence_id WHERE e.source_run_id IN ({placeholders}) AND e.vocabulary_id = ? ORDER BY m.evidence_id, m.ply LIMIT ?",
                (*run_ids, vocabulary_id),
                maximum=bounds.max_moves,
                label="move facts",
            )
            label_rows = _bounded_fetch(
                connection,
                f"SELECT l.* FROM move_derived_labels_v1 AS l JOIN move_game_evidence_sets_v1 AS e ON e.evidence_id = l.evidence_id WHERE e.source_run_id IN ({placeholders}) AND e.vocabulary_id = ? ORDER BY l.evidence_id, l.ply LIMIT ?",
                (*run_ids, vocabulary_id),
                maximum=bounds.max_moves,
                label="move labels",
            )
            fact_rows = _bounded_fetch(
                connection,
                f"SELECT f.* FROM move_player_game_facts_v1 AS f JOIN move_game_evidence_sets_v1 AS e ON e.evidence_id = f.evidence_id WHERE e.source_run_id IN ({placeholders}) AND e.vocabulary_id = ? ORDER BY f.evidence_id, CASE f.player_color WHEN 'white' THEN 0 ELSE 1 END, CASE f.fact_kind WHEN 'advantage_conversion' THEN 0 WHEN 'recovery' THEN 1 ELSE 2 END LIMIT ?",
                (*run_ids, vocabulary_id),
                maximum=bounds.max_games * 6,
                label="player-game facts",
            )
            class_position_rows = _bounded_fetch(
                connection,
                f"SELECT p.* FROM game_position_facts_v1 AS p JOIN game_classification_evidence_sets_v1 AS e ON e.evidence_id = p.evidence_id WHERE e.source_run_id IN ({placeholders}) AND e.opening_corpus_id = ? ORDER BY p.evidence_id, p.position_index LIMIT ?",
                (*run_ids, opening_corpus_id),
                maximum=bounds.max_positions,
                label="classification positions",
            )
            path_rows = _bounded_fetch(
                connection,
                f"SELECT p.* FROM opening_path_matches_v1 AS p JOIN game_classification_evidence_sets_v1 AS e ON e.evidence_id = p.evidence_id WHERE e.source_run_id IN ({placeholders}) AND e.opening_corpus_id = ? ORDER BY p.evidence_id, p.path_ordinal LIMIT ?",
                (*run_ids, opening_corpus_id),
                maximum=bounds.max_opening_rows,
                label="opening paths",
            )
            record_rows = _bounded_fetch(
                connection,
                f"SELECT r.* FROM opening_record_snapshots_v1 AS r JOIN game_classification_evidence_sets_v1 AS e ON e.evidence_id = r.evidence_id WHERE e.source_run_id IN ({placeholders}) AND e.opening_corpus_id = ? ORDER BY r.evidence_id, r.record_id LIMIT ?",
                (*run_ids, opening_corpus_id),
                maximum=bounds.max_opening_rows,
                label="opening record snapshots",
            )

            move_positions_by_id = _group_rows(move_position_rows)
            moves_by_id = _group_rows(move_rows)
            labels_by_id = _group_rows(label_rows)
            facts_by_id = _group_rows(fact_rows)
            class_positions_by_id = _group_rows(class_position_rows)
            paths_by_id = _group_rows(path_rows)
            records_by_id = _group_rows(record_rows)

            games: list[_GameDatum] = []
            for key in sorted(performance_games):
                move_header = move_header_by_game[key]
                class_header = class_header_by_game[key]
                move_id = str(move_header["evidence_id"])
                class_id = str(class_header["evidence_id"])
                move_evidence = _move_evidence_from_rows(
                    move_header,
                    vocabulary_row,
                    tuple(move_positions_by_id.pop(move_id, ())),
                    tuple(moves_by_id.pop(move_id, ())),
                    tuple(labels_by_id.pop(move_id, ())),
                    tuple(facts_by_id.pop(move_id, ())),
                )
                classification = _classification_from_rows(
                    class_header,
                    corpus_row,
                    tuple(class_positions_by_id.pop(class_id, ())),
                    tuple(paths_by_id.pop(class_id, ())),
                    tuple(records_by_id.pop(class_id, ())),
                )
                games.append(
                    _validate_pair(
                        performance_games[key],
                        performance_analyses[key],
                        engine_config_id,
                        move_evidence,
                        classification,
                        tracked,
                    )
                )
            if any(
                mapping
                for mapping in (
                    move_positions_by_id,
                    moves_by_id,
                    labels_by_id,
                    facts_by_id,
                    class_positions_by_id,
                    paths_by_id,
                    records_by_id,
                )
            ):
                raise DescriptiveAnalysisError("selected child rows have unresolved evidence lineage")
            connection.rollback()
    except (LedgerNotFoundError, DescriptiveAnalysisError):
        raise
    except (ClassificationEvidenceError, LedgerConflictError) as exc:
        raise DescriptiveAnalysisError("selected evidence failed strict validation") from exc
    except sqlite3.Error as exc:
        raise DescriptiveAnalysisError("descriptive evidence database is not readable") from exc
    except (KeyError, TypeError, ValueError) as exc:
        raise DescriptiveAnalysisError("descriptive evidence contains invalid values") from exc

    if sum(len(_moves_for_game(game)) for game in games) > bounds.max_moves:
        raise DescriptiveAnalysisError("tracked-player moves exceed the hard bound")
    game_groups, move_groups = _build_groups(games, bounds)
    lineage = tuple(sorted((game.lineage for game in games), key=_lineage_sort_key))
    selected_counts = SelectedEvidenceCounts(
        runs=len(run_ids),
        games=len(lineage),
        moves=selected_move_count,
        positions=selected_position_count,
        opening_rows=selected_opening_row_count,
        groups=len(game_groups) + len(move_groups),
    )
    return DescriptiveAnalysisReport(
        contract_version=DESCRIPTIVE_ANALYSIS_CONTRACT_VERSION,
        trust_scope="preserved-derived-evidence-only",
        tracked_username=tracked,
        source_run_ids=run_ids,
        engine_config_id=engine_config_id,
        vocabulary_id=vocabulary_id,
        opening_corpus_id=opening_corpus_id,
        bounds=bounds,
        selected_counts=selected_counts,
        definitions=_definitions_for_runs(run_ids),
        lineage=lineage,
        overall=_descriptive_stats(games),
        game_groups=game_groups,
        move_groups=move_groups,
    )


__all__ = [
    "BestMoveAgreement",
    "CategoryCountRate",
    "DESCRIPTIVE_ANALYSIS_CONTRACT_VERSION",
    "Definition",
    "DescriptiveAnalysisBounds",
    "DescriptiveAnalysisError",
    "DescriptiveAnalysisReport",
    "DescriptiveStatistics",
    "EvidenceLineage",
    "ExactRatio",
    "ExactWdlLossDistribution",
    "FirstErrorDistribution",
    "GameGroupSummary",
    "GroupKey",
    "MinimumCountDisclosure",
    "MissingValueCounts",
    "MoveGroupSummary",
    "MoveStatistics",
    "OpportunitySummary",
    "OutcomeCounts",
    "SelectedEvidenceCounts",
    "ValueCount",
    "WdlLossValueCount",
    "build_descriptive_report",
]
