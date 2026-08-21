"""Canonical game-centered inventory for chronological chess research.

The public boundary in this module emits exactly one game per stable Chess.com
``source_game_id`` and exactly two typed player perspectives per game.  It is
an inventory and coverage audit only: it cannot construct calibration rows,
fit coefficients, consume a holdout, or score a matchup.

Every acquisition remains visible.  A duplicate stable game is collapsed only
after its source-neutral performance, move, player-fact, board, and opening
facts agree exactly.  Lineage-sensitive fingerprints, run IDs, retrieval
clocks, and derived-evidence IDs are retained rather than compared as neutral
facts.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import stat
from typing import Iterator, Mapping

from probability_lab.canonical import (
    _identified_canonical_json_bytes,
    canonical_json,
    semantic_id,
)
from probability_lab.runtime_metrics import record_content_mapping_materialization, runtime_operation
from probability_lab.classification_evidence import GameClassificationEvidence
from probability_lab.domain import DomainValidationError, require_utc, utc_text
from probability_lab.move_vocabulary import MoveGameEvidence, PlayerGameFact
from probability_lab.performance import (
    PerformanceGameAnalysis,
    PlayerGamePerformance,
    performance_game_fingerprint,
)
from probability_lab.performance_replay import (
    PersistedPerformanceRun,
    performance_analysis_digest,
)
from probability_lab.pregame_ratings import (
    CompactPregameRatingResolution,
    PregameRatingBounds,
    RatingAvailabilityPolicy,
    resolve_walk_forward_pregame_ratings,
)
from probability_lab.profile_adapter import (
    ProfileEvidenceLineage,
    ProfileGameRatedPartitionEntry,
)


CANDIDATE_INVENTORY_CONTRACT_VERSION = "chess-game-candidate-inventory-v1"
CANDIDATE_ENTRY_CONTRACT_VERSION = "chess-game-candidate-entry-v1"
CANDIDATE_PERSPECTIVE_CONTRACT_VERSION = "chess-candidate-perspective-v1"
CANDIDATE_CLAIM_BOUNDARY_VERSION = (
    "candidate-inventory-is-not-calibration-or-independent-sample-v1"
)
CANDIDATE_REPRESENTATIVE_POLICY = (
    "earliest-complete-operational-lineage-then-lineage-id-v1"
)
CANDIDATE_RETROSPECTIVE_CLOCK = "game-end-strictly-before-target-start-v1"
CANDIDATE_OPERATIONAL_CLOCK = (
    "complete-source-and-derived-evidence-strictly-before-target-start-v1"
)

MAX_CANDIDATE_ACQUISITIONS = 20_000
MAX_CANDIDATE_GAMES = 20_000
MAX_CANDIDATE_PERSPECTIVES = MAX_CANDIDATE_GAMES * 2
MAX_CANDIDATE_HISTORY_IDS = 2_000_000
MAX_CANDIDATE_ARTIFACT_BYTES = 128 * 1024 * 1024
MAX_CANDIDATE_JSON_DEPTH = 32

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*:[0-9a-f]{64}$")
_PLAYER_RE = re.compile(r"^[^\s]{1,256}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class CandidateInventoryError(DomainValidationError):
    """Candidate construction or replay cannot be trusted."""


class CandidateWriteStatus(str, Enum):
    CREATED = "created"
    REUSED = "reused"


def _identifier(value: object, field_name: str) -> str:
    if not isinstance(value, str) or _ID_RE.fullmatch(value) is None:
        raise CandidateInventoryError(f"{field_name} must be a content-addressed ID")
    return value


def _player(value: object, field_name: str) -> str:
    if (
        not isinstance(value, str)
        or value != value.strip().casefold()
        or _PLAYER_RE.fullmatch(value) is None
    ):
        raise CandidateInventoryError(f"{field_name} must be a casefolded player ID")
    return value


def _count(value: object, field_name: str, *, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= maximum:
        raise CandidateInventoryError(
            f"{field_name} must be an integer from zero to {maximum}"
        )
    return value


def _positive(value: object, field_name: str, *, maximum: int) -> int:
    result = _count(value, field_name, maximum=maximum)
    if result == 0:
        raise CandidateInventoryError(f"{field_name} must be positive")
    return result


def _finite(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CandidateInventoryError(f"{field_name} must be finite")
    result = float(value)
    if not math.isfinite(result):
        raise CandidateInventoryError(f"{field_name} must be finite")
    return result


def _typed_tuple(
    value: object,
    field_name: str,
    expected: type,
    *,
    maximum: int,
    nonempty: bool = False,
) -> tuple:
    if type(value) is not tuple:
        raise CandidateInventoryError(f"{field_name} must be an immutable tuple")
    if len(value) > maximum or (nonempty and not value):
        raise CandidateInventoryError(f"{field_name} exceeds its explicit bound")
    if any(not isinstance(item, expected) for item in value):
        raise CandidateInventoryError(f"{field_name} contains an invalid DTO")
    return value


def _canonical_ids(
    value: object,
    field_name: str,
    *,
    maximum: int,
) -> tuple[str, ...]:
    items = _typed_tuple(value, field_name, str, maximum=maximum)
    result = tuple(_identifier(item, f"{field_name} item") for item in items)
    if result != tuple(sorted(set(result))):
        raise CandidateInventoryError(f"{field_name} must be sorted and unique")
    return result


def _strict_bool(value: object, field_name: str) -> bool:
    if type(value) is not bool:
        raise CandidateInventoryError(f"{field_name} must be boolean")
    return value


def _identified_mapping(
    prefix: str,
    id_key: str,
    content: dict[str, object],
) -> dict[str, object]:
    """Attach a semantic ID without materializing the same content twice."""

    return {id_key: semantic_id(prefix, content), **content}


def _strict_json_value(
    value: object,
    field_name: str,
    *,
    depth: int = 0,
) -> None:
    """Reject values canonical_json alone would serialize too permissively."""

    if depth > MAX_CANDIDATE_JSON_DEPTH:
        raise CandidateInventoryError(f"{field_name} exceeds its JSON depth bound")
    if value is None or type(value) is bool:
        return
    if isinstance(value, int) and not isinstance(value, bool):
        if abs(value) > 10**18:
            raise CandidateInventoryError(f"{field_name} integer exceeds its bound")
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CandidateInventoryError(f"{field_name} contains a non-finite number")
        return
    if isinstance(value, str):
        if len(value.encode("utf-8")) > 64 * 1024:
            raise CandidateInventoryError(f"{field_name} contains oversize text")
        return
    if isinstance(value, Mapping):
        if len(value) > MAX_CANDIDATE_HISTORY_IDS:
            raise CandidateInventoryError(f"{field_name} mapping exceeds its bound")
        for key, member in value.items():
            if not isinstance(key, str) or len(key.encode("utf-8")) > 1024:
                raise CandidateInventoryError(f"{field_name} contains an invalid key")
            _strict_json_value(member, field_name, depth=depth + 1)
        return
    if isinstance(value, list):
        if len(value) > MAX_CANDIDATE_HISTORY_IDS:
            raise CandidateInventoryError(f"{field_name} list exceeds its bound")
        for member in value:
            _strict_json_value(member, field_name, depth=depth + 1)
        return
    raise CandidateInventoryError(f"{field_name} is not strict JSON data")


def _summary_mapping(value: PlayerGamePerformance) -> dict[str, object]:
    return {
        "max_centipawn_loss": value.max_centipawn_loss,
        "max_wdl_loss_millionths": value.max_wdl_loss_millionths,
        "mean_centipawn_loss": value.mean_centipawn_loss,
        "mean_wdl_loss_millionths": value.mean_wdl_loss_millionths,
        "missed_forced_mates": value.missed_forced_mates,
        "missed_winning_advantages": value.missed_winning_advantages,
        "move_count": value.move_count,
        "opponent_username": value.opponent_username.casefold(),
        "p90_wdl_loss_millionths": value.p90_wdl_loss_millionths,
        "player_color": value.player_color,
        "player_username": value.player_username.casefold(),
        "source_game_id": value.source_game_id,
        "wdl_loss_threshold_counts": list(value.wdl_loss_threshold_counts),
    }


def _player_fact_mapping(value: PlayerGameFact) -> dict[str, object]:
    return {
        "fact_id": value.fact_id,
        "fact_kind": value.fact_kind.value,
        "missing_reason": (
            None if value.missing_reason is None else value.missing_reason.value
        ),
        "opponent_username": value.opponent_username.casefold(),
        "player_color": value.player_color,
        "player_username": value.player_username.casefold(),
        "resolution_position_index": value.resolution_position_index,
        "source_game_id": value.source_game_id,
        "status": value.status.value,
        "trigger_expectation_millionths": value.trigger_expectation_millionths,
        "trigger_position_index": value.trigger_position_index,
        "vocabulary_id": value.vocabulary_id,
    }


def _opening_mapping(value: GameClassificationEvidence) -> dict[str, object]:
    opening = value.opening
    return {
        "classification_id": opening.classification_id,
        "classifier_version": opening.classifier_version,
        "corpus_id": opening.corpus_id,
        "eco": opening.eco,
        "matched_record_ids": list(opening.matched_record_ids),
        "name": opening.name,
        "path": [
            {
                "epd": item.epd,
                "game_position_index": item.game_position_index,
                "labels": [list(label) for label in item.labels],
                "position_id": item.position_id,
                "record_ids": list(item.record_ids),
            }
            for item in opening.path_matches
        ],
        "selected_game_position_index": opening.selected_game_position_index,
        "selected_position_id": opening.selected_position_id,
        "status": opening.status,
    }


def _neutral_game_mapping(value: PerformanceGameAnalysis) -> dict[str, object]:
    game = value.game
    return {
        "black_player_id": game.black_username.casefold(),
        "black_rating_postgame_observed": game.black_rating_postgame_observed,
        "canonical_game_url": game.canonical_game_url,
        "end_time_utc": utc_text(game.end_time_utc),
        "rated": game.rated,
        "result": game.result,
        "rules": game.rules,
        "source_game_id": game.source_game_id,
        "start_time_source": game.start_time_source,
        "start_time_utc": utc_text(game.start_time_utc),
        "time_class": game.time_class,
        "time_control": game.time_control,
        "uci_moves": list(game.uci_game.moves),
        "white_player_id": game.white_username.casefold(),
        "white_rating_postgame_observed": game.white_rating_postgame_observed,
    }


def _neutral_analysis_mapping(value: PerformanceGameAnalysis) -> dict[str, object]:
    return {
        "game": _neutral_game_mapping(value),
        "player_summaries": [_summary_mapping(item) for item in value.player_summaries],
        "positions": [
            {
                "best_move_uci": item.best_move_uci,
                "centipawns_white": item.centipawns_white,
                "depth": item.depth,
                "fen": item.fen,
                "mate_for_white": item.mate_for_white,
                "nodes": item.nodes,
                "position_index": item.position_index,
                "pv_uci": item.pv_uci,
                "score_kind": item.score_kind,
                "selective_depth": item.selective_depth,
                "side_to_move": item.side_to_move,
                "source_game_id": item.source_game_id,
                "terminal": item.terminal,
                "wdl_white": list(item.wdl_white),
            }
            for item in value.positions
        ],
        "transitions": [
            {
                "centipawn_loss": item.centipawn_loss,
                "expected_after_millionths": item.expected_after_millionths,
                "expected_before_millionths": item.expected_before_millionths,
                "missed_forced_mate": item.missed_forced_mate,
                "missed_winning_advantage": item.missed_winning_advantage,
                "mover": item.mover,
                "played_move_uci": item.played_move_uci,
                "ply": item.ply,
                "source_game_id": item.source_game_id,
                "wdl_loss_millionths": item.wdl_loss_millionths,
            }
            for item in value.transitions
        ],
    }


def _neutral_move_mapping(value: MoveGameEvidence) -> dict[str, object]:
    return {
        "black_player_id": value.black_username.casefold(),
        "labels": [
            {
                "first_error_eligible": item.first_error_eligible,
                "played_engine_best_move": item.played_engine_best_move,
                "player_color": item.player_color,
                "ply": item.ply,
                "severity": item.severity.value,
            }
            for item in value.labels
        ],
        "moves": [
            {
                "centipawn_loss": item.centipawn_loss,
                "expected_after_millionths": item.expected_after_millionths,
                "expected_before_millionths": item.expected_before_millionths,
                "mover": item.mover,
                "played_move_uci": item.played_move_uci,
                "ply": item.ply,
                "wdl_loss_millionths": item.wdl_loss_millionths,
            }
            for item in value.moves
        ],
        "parameters": value.parameters.identity_payload(),
        "player_facts": [_player_fact_mapping(item) for item in value.player_facts],
        "position_fact_ids": [item.position_fact_id for item in value.positions],
        "result": value.result,
        "source_game_id": value.source_game_id,
        "white_player_id": value.white_username.casefold(),
    }


def _neutral_classification_mapping(
    value: GameClassificationEvidence,
) -> dict[str, object]:
    return {
        "black_player_id": value.black_username.casefold(),
        "corpus": {
            "content_sha256": value.corpus.content_sha256,
            "corpus_id": value.corpus.corpus_id,
            "corpus_name": value.corpus.corpus_name,
            "corpus_version": value.corpus.corpus_version,
            "duplicate_row_count": value.corpus.duplicate_row_count,
            "record_count": value.corpus.record_count,
            "schema_version": value.corpus.schema_version,
        },
        "matched_record_ids": [item.record_id for item in value.matched_records],
        "moves": list(value.moves),
        "opening": _opening_mapping(value),
        "position_replay_ids": [item.replay_state_id for item in value.positions],
        "result": value.result,
        "source_game_id": value.source_game_id,
        "white_player_id": value.white_username.casefold(),
    }


@dataclass(frozen=True, slots=True)
class CandidateInventoryBounds:
    max_acquisitions: int = 400
    max_games: int = 400
    max_history_ids: int = 2_000_000
    max_artifact_bytes: int = MAX_CANDIDATE_ARTIFACT_BYTES

    def __post_init__(self) -> None:
        _positive(
            self.max_acquisitions,
            "max_acquisitions",
            maximum=MAX_CANDIDATE_ACQUISITIONS,
        )
        _positive(self.max_games, "max_games", maximum=MAX_CANDIDATE_GAMES)
        _positive(
            self.max_history_ids,
            "max_history_ids",
            maximum=MAX_CANDIDATE_HISTORY_IDS,
        )
        _positive(
            self.max_artifact_bytes,
            "max_artifact_bytes",
            maximum=MAX_CANDIDATE_ARTIFACT_BYTES,
        )

    @property
    def bounds_id(self) -> str:
        return semantic_id("candidate-inventory-bounds-v1", self.to_mapping())

    def to_mapping(self) -> dict[str, int]:
        return {
            "max_acquisitions": self.max_acquisitions,
            "max_artifact_bytes": self.max_artifact_bytes,
            "max_games": self.max_games,
            "max_history_ids": self.max_history_ids,
        }


@dataclass(frozen=True, slots=True)
class CandidateAcquisition:
    """One manifest-selected acquisition with all exact typed evidence."""

    manifest_id: str
    cohort_username: str
    # Runtime-only locator used by cohort orchestration.  It is intentionally
    # absent from equality, representation, lineage identity, and public JSON:
    # local filesystem placement is neither portable evidence nor provenance.
    store_path: Path = field(repr=False, compare=False)
    source_profile_artifact_id: str
    source_profile_batch_id: str
    source_profile_selection_id: str
    source_rated_partition_id: str
    run: PersistedPerformanceRun
    analysis: PerformanceGameAnalysis
    profile_lineage: ProfileEvidenceLineage
    rated_partition_entry: ProfileGameRatedPartitionEntry
    move: MoveGameEvidence
    classification: GameClassificationEvidence

    def __post_init__(self) -> None:
        _validate_acquisition(self)

    @property
    def operational_available_at_utc(self) -> datetime:
        game = self.analysis.game
        return max(
            game.end_time_utc,
            game.json_source_retrieved_at_utc,
            game.pgn_source_retrieved_at_utc,
            self.run.recorded_at_utc,
            self.move.derived_at_utc,
            self.classification.derived_at_utc,
        )

    @property
    def lineage_id(self) -> str:
        return semantic_id("candidate-acquisition-lineage-v1", self.to_mapping())

    def to_mapping(self) -> dict[str, object]:
        game = self.analysis.game
        return {
            "black_requested_perspective": game.player_color == "black",
            "bundle_id": game.bundle_id,
            "classification_derived_at_utc": utc_text(
                self.classification.derived_at_utc
            ),
            "classification_evidence_id": self.classification.evidence_id,
            "cohort_username": self.cohort_username,
            "engine_config_id": self.run.engine.config_id,
            "json_acquisition_id": game.json_acquisition_id,
            "json_parser_version": game.json_parser_version,
            "json_source_retrieved_at_utc": utc_text(
                game.json_source_retrieved_at_utc
            ),
            "manifest_id": self.manifest_id,
            "move_derived_at_utc": utc_text(self.move.derived_at_utc),
            "move_evidence_id": self.move.evidence_id,
            "operational_available_at_utc": utc_text(
                self.operational_available_at_utc
            ),
            "performance_run_recorded_at_utc": utc_text(self.run.recorded_at_utc),
            "performance_snapshot_id": performance_analysis_digest(self.analysis),
            "pgn_acquisition_id": game.pgn_acquisition_id,
            "pgn_parser_version": game.pgn_parser_version,
            "pgn_source_retrieved_at_utc": utc_text(
                game.pgn_source_retrieved_at_utc
            ),
            "profile_lineage_id": self.profile_lineage.lineage_id,
            "rated_partition_entry_id": self.rated_partition_entry.entry_id,
            "source_game_fingerprint": performance_game_fingerprint(game),
            "source_game_id": game.source_game_id,
            "source_profile_artifact_id": self.source_profile_artifact_id,
            "source_profile_batch_id": self.source_profile_batch_id,
            "source_profile_selection_id": self.source_profile_selection_id,
            "source_rated_partition_id": self.source_rated_partition_id,
            "source_run_id": self.run.run_id,
            "source_run_requested_game_offset": self.run.requested_game_offset,
            "source_run_requested_max_games": self.run.requested_max_games,
            "source_run_username": self.run.username.casefold(),
            "tracked_username": game.username.casefold(),
            "white_requested_perspective": game.player_color == "white",
        }


def _validate_acquisition(value: CandidateAcquisition) -> None:
    _identifier(value.manifest_id, "manifest_id")
    _player(value.cohort_username, "cohort_username")
    if (
        not isinstance(value.store_path, Path)
        or not value.store_path.is_absolute()
        or value.store_path != value.store_path.resolve(strict=False)
    ):
        raise CandidateInventoryError("store_path must be an absolute canonical path")
    for name in (
        "source_profile_artifact_id",
        "source_profile_batch_id",
        "source_profile_selection_id",
        "source_rated_partition_id",
    ):
        _identifier(getattr(value, name), name)
    if not isinstance(value.run, PersistedPerformanceRun):
        raise CandidateInventoryError("run must be PersistedPerformanceRun")
    if not isinstance(value.analysis, PerformanceGameAnalysis):
        raise CandidateInventoryError("analysis must be PerformanceGameAnalysis")
    if not isinstance(value.profile_lineage, ProfileEvidenceLineage):
        raise CandidateInventoryError("profile_lineage must be ProfileEvidenceLineage")
    if not isinstance(value.rated_partition_entry, ProfileGameRatedPartitionEntry):
        raise CandidateInventoryError(
            "rated_partition_entry must be ProfileGameRatedPartitionEntry"
        )
    if not isinstance(value.move, MoveGameEvidence):
        raise CandidateInventoryError("move must be MoveGameEvidence")
    if not isinstance(value.classification, GameClassificationEvidence):
        raise CandidateInventoryError(
            "classification must be GameClassificationEvidence"
        )
    try:
        value.run.engine.__post_init__()
        game = value.analysis.game
        game.__post_init__()
        if hasattr(game.uci_game, "__post_init__"):
            game.uci_game.__post_init__()
        for position in value.analysis.positions:
            position.__post_init__()
        for transition in value.analysis.transitions:
            transition.__post_init__()
        for summary in value.analysis.player_summaries:
            summary.__post_init__()
        value.analysis.__post_init__()
        value.run.__post_init__()
        value.profile_lineage.__post_init__()
        value.rated_partition_entry.__post_init__()
        value.move.parameters.__post_init__()
        for position in value.move.positions:
            position.__post_init__()
        for move in value.move.moves:
            move.__post_init__()
        for label in value.move.labels:
            label.__post_init__()
        for fact in value.move.player_facts:
            fact.__post_init__()
        value.move.__post_init__()
        value.classification.corpus.__post_init__()
        for position in value.classification.positions:
            position.__post_init__()
        for path in value.classification.opening.path_matches:
            path.__post_init__()
        value.classification.opening.__post_init__()
        for record in value.classification.matched_records:
            record.__post_init__()
        value.classification.__post_init__()
    except CandidateInventoryError:
        raise
    except Exception as exc:
        raise CandidateInventoryError(
            "acquisition contains a forged nested evidence DTO"
        ) from exc
    if value.analysis not in value.run.games:
        raise CandidateInventoryError("analysis is absent from its exact run")
    game = value.analysis.game
    fingerprint = performance_game_fingerprint(game)
    snapshot = performance_analysis_digest(value.analysis)
    if (
        value.cohort_username != value.run.username.casefold()
        or value.cohort_username != game.username.casefold()
        or value.run.run_id != value.profile_lineage.source_run_id
        or value.run.run_id != value.rated_partition_entry.source_run_id
        or value.run.run_id != value.move.source_run_id
        or value.run.run_id != value.classification.source_run_id
        or game.source_game_id != value.profile_lineage.source_game_id
        or game.source_game_id != value.rated_partition_entry.source_game_id
        or game.source_game_id != value.move.source_game_id
        or game.source_game_id != value.classification.source_game_id
        or fingerprint != value.profile_lineage.source_game_fingerprint
        or fingerprint != value.rated_partition_entry.source_game_fingerprint
        or fingerprint != value.move.source_game_fingerprint
        or fingerprint != value.classification.source_game_fingerprint
        or snapshot != value.classification.source_performance_digest
        or value.profile_lineage.move_evidence_id != value.move.evidence_id
        or value.profile_lineage.classification_evidence_id
        != value.classification.evidence_id
        or value.profile_lineage.lineage_id
        != value.rated_partition_entry.verified_lineage_id
        or value.run.engine.config_id != value.profile_lineage.engine_config_id
        or value.run.engine.config_id != value.move.source_engine_config_id
        or value.run.engine.config_id != value.classification.source_engine_config_id
        or game.rated is not value.rated_partition_entry.rated
    ):
        raise CandidateInventoryError(
            "acquisition performance/profile/derived lineage is inconsistent"
        )
    if (
        game.bundle_id != value.move.source_bundle_id
        or game.bundle_id != value.classification.source_bundle_id
        or game.json_acquisition_id != value.move.json_acquisition_id
        or game.json_acquisition_id != value.classification.json_acquisition_id
        or game.pgn_acquisition_id != value.move.pgn_acquisition_id
        or game.pgn_acquisition_id != value.classification.pgn_acquisition_id
        or game.white_username.casefold() != value.move.white_username.casefold()
        or game.white_username.casefold()
        != value.classification.white_username.casefold()
        or game.black_username.casefold() != value.move.black_username.casefold()
        or game.black_username.casefold()
        != value.classification.black_username.casefold()
        or game.result != value.move.result
        or game.result != value.classification.result
    ):
        raise CandidateInventoryError("acquisition source-neutral facts disagree")


@dataclass(frozen=True, slots=True)
class CandidatePerformanceSummary:
    player_id: str
    opponent_id: str
    color: str
    move_count: int
    mean_wdl_loss_millionths: float
    max_wdl_loss_millionths: int
    p90_wdl_loss_millionths: int
    mean_centipawn_loss: float | None
    max_centipawn_loss: int | None
    wdl_loss_threshold_counts: tuple[int, ...]
    missed_winning_advantages: int
    missed_forced_mates: int

    def __post_init__(self) -> None:
        _player(self.player_id, "summary player_id")
        _player(self.opponent_id, "summary opponent_id")
        if self.player_id == self.opponent_id:
            raise CandidateInventoryError("summary participants must differ")
        if self.color not in {"white", "black"}:
            raise CandidateInventoryError("summary color must be white or black")
        _positive(self.move_count, "summary move_count", maximum=700)
        _finite(self.mean_wdl_loss_millionths, "summary mean_wdl_loss_millionths")
        _count(
            self.max_wdl_loss_millionths,
            "summary max_wdl_loss_millionths",
            maximum=1_000_000,
        )
        _count(
            self.p90_wdl_loss_millionths,
            "summary p90_wdl_loss_millionths",
            maximum=1_000_000,
        )
        if self.mean_centipawn_loss is not None:
            _finite(self.mean_centipawn_loss, "summary mean_centipawn_loss")
        if self.max_centipawn_loss is not None:
            _count(
                self.max_centipawn_loss,
                "summary max_centipawn_loss",
                maximum=10_000_000,
            )
        if type(self.wdl_loss_threshold_counts) is not tuple or any(
            isinstance(item, bool)
            or not isinstance(item, int)
            or not 0 <= item <= self.move_count
            for item in self.wdl_loss_threshold_counts
        ):
            raise CandidateInventoryError("summary threshold counts are invalid")
        if not 1 <= len(self.wdl_loss_threshold_counts) <= 32:
            raise CandidateInventoryError("summary threshold counts exceed their bound")
        _count(
            self.missed_winning_advantages,
            "summary missed_winning_advantages",
            maximum=self.move_count,
        )
        _count(
            self.missed_forced_mates,
            "summary missed_forced_mates",
            maximum=self.move_count,
        )

    @classmethod
    def from_upstream(cls, value: PlayerGamePerformance) -> "CandidatePerformanceSummary":
        if not isinstance(value, PlayerGamePerformance):
            raise CandidateInventoryError("performance summary must be typed")
        return cls(
            player_id=value.player_username.casefold(),
            opponent_id=value.opponent_username.casefold(),
            color=value.player_color,
            move_count=value.move_count,
            mean_wdl_loss_millionths=value.mean_wdl_loss_millionths,
            max_wdl_loss_millionths=value.max_wdl_loss_millionths,
            p90_wdl_loss_millionths=value.p90_wdl_loss_millionths,
            mean_centipawn_loss=value.mean_centipawn_loss,
            max_centipawn_loss=value.max_centipawn_loss,
            wdl_loss_threshold_counts=value.wdl_loss_threshold_counts,
            missed_winning_advantages=value.missed_winning_advantages,
            missed_forced_mates=value.missed_forced_mates,
        )

    @property
    def summary_id(self) -> str:
        return semantic_id("candidate-performance-summary-v1", self.to_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {
            "color": self.color,
            "max_centipawn_loss": self.max_centipawn_loss,
            "max_wdl_loss_millionths": self.max_wdl_loss_millionths,
            "mean_centipawn_loss": self.mean_centipawn_loss,
            "mean_wdl_loss_millionths": self.mean_wdl_loss_millionths,
            "missed_forced_mates": self.missed_forced_mates,
            "missed_winning_advantages": self.missed_winning_advantages,
            "move_count": self.move_count,
            "opponent_id": self.opponent_id,
            "p90_wdl_loss_millionths": self.p90_wdl_loss_millionths,
            "player_id": self.player_id,
            "wdl_loss_threshold_counts": list(self.wdl_loss_threshold_counts),
        }


@dataclass(frozen=True, slots=True)
class CandidateFeatureObservability:
    feature_name: str
    status: str
    reason: str | None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.feature_name, str)
            or not self.feature_name
            or self.feature_name != self.feature_name.strip()
            or len(self.feature_name) > 256
        ):
            raise CandidateInventoryError("feature_name is invalid")
        if self.status not in {
            "observed",
            "success",
            "failure",
            "not_applicable",
            "missing",
            "classified",
            "ambiguous",
            "unknown",
        }:
            raise CandidateInventoryError("feature observability status is invalid")
        if self.reason is not None and (
            not isinstance(self.reason, str)
            or not self.reason
            or self.reason != self.reason.strip()
            or len(self.reason) > 256
        ):
            raise CandidateInventoryError("feature observability reason is invalid")

    @property
    def observability_id(self) -> str:
        return semantic_id("candidate-feature-observability-v1", self.to_mapping())

    @property
    def complete(self) -> bool:
        return self.status != "missing"

    def to_mapping(self) -> dict[str, object]:
        return {
            "feature_name": self.feature_name,
            "reason": self.reason,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class CandidateSideEvidence:
    source_game_id: str
    player_id: str
    opponent_id: str
    color: str
    outcome: str
    performance: CandidatePerformanceSummary
    move_position_fact_ids: tuple[str, ...]
    move_fact_ids: tuple[str, ...]
    move_label_ids: tuple[str, ...]
    player_fact_mappings: tuple[Mapping[str, object], ...]
    opening_mapping: Mapping[str, object]
    feature_observability: tuple[CandidateFeatureObservability, ...]

    def __post_init__(self) -> None:
        _identifier(self.source_game_id, "side source_game_id")
        _player(self.player_id, "side player_id")
        _player(self.opponent_id, "side opponent_id")
        if self.player_id == self.opponent_id:
            raise CandidateInventoryError("side participants must differ")
        if self.color not in {"white", "black"}:
            raise CandidateInventoryError("side color must be white or black")
        if self.outcome not in {"win", "draw", "loss"}:
            raise CandidateInventoryError("side outcome is invalid")
        if not isinstance(self.performance, CandidatePerformanceSummary):
            raise CandidateInventoryError("side performance must be typed")
        if (
            self.performance.player_id != self.player_id
            or self.performance.opponent_id != self.opponent_id
            or self.performance.color != self.color
        ):
            raise CandidateInventoryError("side performance identifies another player")
        for name in (
            "move_position_fact_ids",
            "move_fact_ids",
            "move_label_ids",
        ):
            _canonical_ids(getattr(self, name), name, maximum=700)
        if type(self.player_fact_mappings) is not tuple or len(
            self.player_fact_mappings
        ) != 3:
            raise CandidateInventoryError("side requires exactly three player facts")
        if any(not isinstance(item, Mapping) for item in self.player_fact_mappings):
            raise CandidateInventoryError("side player facts must be mappings")
        fact_ids = tuple(str(item.get("fact_id", "")) for item in self.player_fact_mappings)
        if fact_ids != tuple(sorted(set(fact_ids))) or any(
            _ID_RE.fullmatch(item) is None for item in fact_ids
        ):
            raise CandidateInventoryError("side player facts are not canonical")
        if not isinstance(self.opening_mapping, Mapping):
            raise CandidateInventoryError("side opening must be a mapping")
        observations = _typed_tuple(
            self.feature_observability,
            "feature_observability",
            CandidateFeatureObservability,
            maximum=32,
            nonempty=True,
        )
        names = tuple(item.feature_name for item in observations)
        if names != tuple(sorted(set(names))):
            raise CandidateInventoryError("feature observability must be canonical")
        # Force strict JSON now so deep/nonfinite nested mappings fail.
        try:
            content = self._content_mapping()
            _strict_json_value(content, "side evidence")
            canonical_json(content)
        except (TypeError, ValueError, OverflowError, RecursionError) as exc:
            raise CandidateInventoryError("side evidence is not canonical JSON") from exc

    @property
    def feature_complete(self) -> bool:
        return all(item.complete for item in self.feature_observability)

    @property
    def side_evidence_id(self) -> str:
        return semantic_id("candidate-side-evidence-v1", self._content_mapping())

    def _content_mapping(self) -> dict[str, object]:
        return {
            "color": self.color,
            "feature_observability": [
                _identified_mapping(
                    "candidate-feature-observability-v1",
                    "observability_id",
                    item.to_mapping(),
                )
                for item in self.feature_observability
            ],
            "move_fact_ids": list(self.move_fact_ids),
            "move_label_ids": list(self.move_label_ids),
            "move_position_fact_ids": list(self.move_position_fact_ids),
            "opening": dict(self.opening_mapping),
            "opponent_id": self.opponent_id,
            "outcome": self.outcome,
            "performance": _identified_mapping(
                "candidate-performance-summary-v1",
                "summary_id",
                self.performance.to_mapping(),
            ),
            "player_facts": [dict(item) for item in self.player_fact_mappings],
            "player_id": self.player_id,
            "source_game_id": self.source_game_id,
        }

    def to_mapping(self) -> dict[str, object]:
        content = self._content_mapping()
        return _identified_mapping(
            "candidate-side-evidence-v1",
            "side_evidence_id",
            content,
        )


def _outcome(result: str, color: str) -> str:
    if result == "1/2-1/2":
        return "draw"
    won = (result == "1-0" and color == "white") or (
        result == "0-1" and color == "black"
    )
    return "win" if won else "loss"


def _side_evidence(
    analysis: PerformanceGameAnalysis,
    move: MoveGameEvidence,
    classification: GameClassificationEvidence,
    color: str,
) -> CandidateSideEvidence:
    summary = next(item for item in analysis.player_summaries if item.player_color == color)
    facts = tuple(
        sorted(
            (item for item in move.player_facts if item.player_color == color),
            key=lambda item: item.fact_id,
        )
    )
    feature_rows = [
        CandidateFeatureObservability(
            feature_name="mean_centipawn_loss",
            status="observed" if summary.mean_centipawn_loss is not None else "missing",
            reason=(
                None
                if summary.mean_centipawn_loss is not None
                else "no-comparable-centipawn-transitions"
            ),
        ),
        CandidateFeatureObservability(
            feature_name="move_labels",
            status="observed",
            reason=None,
        ),
        CandidateFeatureObservability(
            feature_name="opening_classification",
            status=classification.opening.status,
            reason=None,
        ),
    ]
    for fact in facts:
        feature_rows.append(
            CandidateFeatureObservability(
                feature_name=f"player_fact:{fact.fact_kind.value}",
                status=fact.status.value,
                reason=(
                    None if fact.missing_reason is None else fact.missing_reason.value
                ),
            )
        )
    player_id = summary.player_username.casefold()
    opponent_id = summary.opponent_username.casefold()
    return CandidateSideEvidence(
        source_game_id=analysis.game.source_game_id,
        player_id=player_id,
        opponent_id=opponent_id,
        color=color,
        outcome=_outcome(analysis.game.result, color),
        performance=CandidatePerformanceSummary.from_upstream(summary),
        move_position_fact_ids=tuple(sorted(item.position_fact_id for item in move.positions)),
        move_fact_ids=tuple(
            sorted(item.move_fact_id for item in move.moves if item.mover == color)
        ),
        move_label_ids=tuple(
            sorted(item.label_id for item in move.labels if item.player_color == color)
        ),
        player_fact_mappings=tuple(_player_fact_mapping(item) for item in facts),
        opening_mapping=_opening_mapping(classification),
        feature_observability=tuple(
            sorted(feature_rows, key=lambda item: item.feature_name)
        ),
    )


@dataclass(frozen=True, slots=True)
class CandidatePriorHistory:
    clock: str
    player_id: str
    color: str
    normalized_control_id: str
    target_start_utc: datetime
    source_game_ids: tuple[str, ...]
    side_evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.clock not in {
            CANDIDATE_RETROSPECTIVE_CLOCK,
            CANDIDATE_OPERATIONAL_CLOCK,
        }:
            raise CandidateInventoryError("prior history clock is unsupported")
        _player(self.player_id, "history player_id")
        if self.color not in {"white", "black"}:
            raise CandidateInventoryError("history color must be white or black")
        _identifier(self.normalized_control_id, "history normalized_control_id")
        require_utc(self.target_start_utc, "history target_start_utc")
        game_ids = _canonical_ids(
            self.source_game_ids,
            "history source_game_ids",
            maximum=MAX_CANDIDATE_HISTORY_IDS,
        )
        evidence_ids = _canonical_ids(
            self.side_evidence_ids,
            "history side_evidence_ids",
            maximum=MAX_CANDIDATE_HISTORY_IDS,
        )
        if len(game_ids) != len(evidence_ids):
            raise CandidateInventoryError("history game/evidence counts differ")

    @property
    def count(self) -> int:
        return len(self.source_game_ids)

    @property
    def history_id(self) -> str:
        return semantic_id("candidate-prior-history-v1", self.to_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {
            "clock": self.clock,
            "color": self.color,
            "count": self.count,
            "normalized_control_id": self.normalized_control_id,
            "player_id": self.player_id,
            "side_evidence_ids": list(self.side_evidence_ids),
            "source_game_ids": list(self.source_game_ids),
            "target_start_utc": utc_text(self.target_start_utc),
        }


def _resolution_mapping(
    value: CompactPregameRatingResolution,
    *,
    evidence_acquisition_lineage_id: str | None,
) -> dict[str, object]:
    return {
        "audit_id": value.audit.audit_id,
        "evidence_acquisition_lineage_id": evidence_acquisition_lineage_id,
        "resolution_id": value.resolution_id,
        "target_id": value.target.target_id,
        **value.to_mapping(),
    }


@dataclass(frozen=True, slots=True)
class CandidatePerspective:
    side_evidence: CandidateSideEvidence
    retrospective_history: CandidatePriorHistory
    operational_history: CandidatePriorHistory
    retrospective_rating: CompactPregameRatingResolution | None
    operational_rating: CompactPregameRatingResolution | None
    retrospective_rating_evidence_acquisition_lineage_id: str | None = None
    operational_rating_evidence_acquisition_lineage_id: str | None = None
    rating_not_applicable_reason: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.side_evidence, CandidateSideEvidence):
            raise CandidateInventoryError("perspective side evidence must be typed")
        for name, history, clock in (
            (
                "retrospective_history",
                self.retrospective_history,
                CANDIDATE_RETROSPECTIVE_CLOCK,
            ),
            (
                "operational_history",
                self.operational_history,
                CANDIDATE_OPERATIONAL_CLOCK,
            ),
        ):
            if not isinstance(history, CandidatePriorHistory):
                raise CandidateInventoryError(f"{name} must be typed")
            if (
                history.clock != clock
                or history.player_id != self.side_evidence.player_id
                or history.color != self.side_evidence.color
            ):
                raise CandidateInventoryError(f"{name} identifies another perspective")
        for name, resolution, policy, acquisition_lineage_id in (
            (
                "retrospective_rating",
                self.retrospective_rating,
                RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED,
                self.retrospective_rating_evidence_acquisition_lineage_id,
            ),
            (
                "operational_rating",
                self.operational_rating,
                RatingAvailabilityPolicy.OPERATIONAL_SOURCE,
                self.operational_rating_evidence_acquisition_lineage_id,
            ),
        ):
            if resolution is None:
                if acquisition_lineage_id is not None:
                    raise CandidateInventoryError(
                        f"{name} absent resolution cannot name evidence acquisition"
                    )
                continue
            if not isinstance(resolution, CompactPregameRatingResolution):
                raise CandidateInventoryError(f"{name} must be typed or absent")
            if (
                resolution.availability_policy is not policy
                or resolution.target.source_game_id != self.side_evidence.source_game_id
                or resolution.target.subject_player_id != self.side_evidence.player_id
            ):
                raise CandidateInventoryError(f"{name} identifies another target")
            has_evidence = resolution.evidence is not None
            if has_evidence:
                _identifier(
                    acquisition_lineage_id,
                    f"{name} evidence acquisition lineage",
                )
            elif acquisition_lineage_id is not None:
                raise CandidateInventoryError(
                    f"{name} missing resolution cannot name evidence acquisition"
                )
        resolutions_absent = (
            self.retrospective_rating is None and self.operational_rating is None
        )
        if resolutions_absent:
            if self.rating_not_applicable_reason != "unrated-excluded-from-rating-corpus":
                raise CandidateInventoryError(
                    "absent policy ratings require the typed unrated reason"
                )
        elif (
            self.retrospective_rating is None
            or self.operational_rating is None
            or self.rating_not_applicable_reason is not None
        ):
            raise CandidateInventoryError(
                "rated perspective requires both policy resolutions and no fallback"
            )

    @property
    def perspective_id(self) -> str:
        return semantic_id("candidate-perspective-v1", self._content_mapping())

    def _content_mapping(self) -> dict[str, object]:
        return {
            "contract_version": CANDIDATE_PERSPECTIVE_CONTRACT_VERSION,
            "operational_history": _identified_mapping(
                "candidate-prior-history-v1",
                "history_id",
                self.operational_history.to_mapping(),
            ),
            "operational_rating": (
                {
                    "missing_reason": self.rating_not_applicable_reason,
                    "resolution": None,
                    "status": "not_applicable",
                }
                if self.operational_rating is None
                else _resolution_mapping(
                    self.operational_rating,
                    evidence_acquisition_lineage_id=(
                        self.operational_rating_evidence_acquisition_lineage_id
                    ),
                )
            ),
            "rating_not_applicable_reason": self.rating_not_applicable_reason,
            "retrospective_history": _identified_mapping(
                "candidate-prior-history-v1",
                "history_id",
                self.retrospective_history.to_mapping(),
            ),
            "retrospective_rating": (
                {
                    "missing_reason": self.rating_not_applicable_reason,
                    "resolution": None,
                    "status": "not_applicable",
                }
                if self.retrospective_rating is None
                else _resolution_mapping(
                    self.retrospective_rating,
                    evidence_acquisition_lineage_id=(
                        self.retrospective_rating_evidence_acquisition_lineage_id
                    ),
                )
            ),
            "side_evidence": self.side_evidence.to_mapping(),
        }

    def to_mapping(self) -> dict[str, object]:
        content = self._content_mapping()
        return _identified_mapping(
            "candidate-perspective-v1",
            "perspective_id",
            content,
        )


@dataclass(frozen=True, slots=True)
class CandidateTierAudit:
    rated_admitted: bool
    both_seen_strictly_prior: bool
    both_exact_control_pregame_ratings: bool
    both_same_control_same_color_histories: bool
    feature_coverage: bool
    retrospective_eligible: bool
    both_operational_pregame_ratings: bool
    both_operational_histories: bool
    operational_eligible: bool
    rejection_reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in (
            "rated_admitted",
            "both_seen_strictly_prior",
            "both_exact_control_pregame_ratings",
            "both_same_control_same_color_histories",
            "feature_coverage",
            "retrospective_eligible",
            "both_operational_pregame_ratings",
            "both_operational_histories",
            "operational_eligible",
        ):
            _strict_bool(getattr(self, name), name)
        expected_retrospective = (
            self.rated_admitted
            and self.both_seen_strictly_prior
            and self.both_exact_control_pregame_ratings
            and self.both_same_control_same_color_histories
        )
        expected_operational = (
            self.rated_admitted
            and self.both_seen_strictly_prior
            and self.both_operational_pregame_ratings
            and self.both_operational_histories
        )
        if self.retrospective_eligible is not expected_retrospective:
            raise CandidateInventoryError("retrospective tier arithmetic is inconsistent")
        if self.operational_eligible is not expected_operational:
            raise CandidateInventoryError("operational tier arithmetic is inconsistent")
        if not self.rated_admitted and (
            self.both_exact_control_pregame_ratings
            or self.both_operational_pregame_ratings
        ):
            raise CandidateInventoryError(
                "unrated games cannot claim policy-specific rating availability"
            )
        if type(self.rejection_reasons) is not tuple or any(
            not isinstance(item, str)
            or not item
            or item != item.strip()
            or len(item.encode("utf-8")) > 256
            for item in self.rejection_reasons
        ):
            raise CandidateInventoryError("rejection reasons must be immutable text")
        if len(self.rejection_reasons) > 16:
            raise CandidateInventoryError("rejection reasons exceed their bound")
        if self.rejection_reasons != tuple(sorted(set(self.rejection_reasons))):
            raise CandidateInventoryError("rejection reasons must be canonical")

    @property
    def tier_audit_id(self) -> str:
        return semantic_id("candidate-tier-audit-v1", self.to_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {
            "both_exact_control_pregame_ratings": (
                self.both_exact_control_pregame_ratings
            ),
            "both_operational_histories": self.both_operational_histories,
            "both_operational_pregame_ratings": (
                self.both_operational_pregame_ratings
            ),
            "both_same_control_same_color_histories": (
                self.both_same_control_same_color_histories
            ),
            "both_seen_strictly_prior": self.both_seen_strictly_prior,
            "feature_coverage": self.feature_coverage,
            "operational_eligible": self.operational_eligible,
            "rated_admitted": self.rated_admitted,
            "rejection_reasons": list(self.rejection_reasons),
            "retrospective_rating_check": _tier_rating_check_mapping(
                rated=self.rated_admitted,
                available=self.both_exact_control_pregame_ratings,
                missing_reason=(
                    "one-or-both-exact-control-pregame-ratings-missing"
                ),
            ),
            "retrospective_eligible": self.retrospective_eligible,
            "operational_rating_check": _tier_rating_check_mapping(
                rated=self.rated_admitted,
                available=self.both_operational_pregame_ratings,
                missing_reason=(
                    "one-or-both-operational-pregame-ratings-missing"
                ),
            ),
        }


@dataclass(frozen=True, slots=True)
class CandidateGameEntry:
    source_game_id: str
    source_game_facts_id: str
    canonical_game_url: str
    event_start_utc: datetime
    game_end_utc: datetime
    retrospective_label_available_at_utc: datetime
    operational_label_available_at_utc: datetime
    start_time_source: str
    white_player_id: str
    black_player_id: str
    white_rating_postgame_observed: int
    black_rating_postgame_observed: int
    result: str
    rated: bool
    rules: str
    time_class: str
    time_control: str
    normalized_control_id: str
    acquisition_lineages: tuple[CandidateAcquisition, ...]
    canonical_analysis_lineage_id: str
    perspectives: tuple[CandidatePerspective, CandidatePerspective]
    tiers: CandidateTierAudit

    def __post_init__(self) -> None:
        _identifier(self.source_game_id, "entry source_game_id")
        _identifier(self.source_game_facts_id, "entry source_game_facts_id")
        if (
            not isinstance(self.canonical_game_url, str)
            or not self.canonical_game_url.startswith("https://www.chess.com/game/")
            or self.canonical_game_url != self.canonical_game_url.strip()
        ):
            raise CandidateInventoryError("canonical game URL is invalid")
        for name in (
            "event_start_utc",
            "game_end_utc",
            "retrospective_label_available_at_utc",
            "operational_label_available_at_utc",
        ):
            require_utc(getattr(self, name), name)
        if not (
            self.event_start_utc < self.game_end_utc
            == self.retrospective_label_available_at_utc
            <= self.operational_label_available_at_utc
        ):
            raise CandidateInventoryError("entry label clocks are inconsistent")
        _player(self.white_player_id, "entry white_player_id")
        _player(self.black_player_id, "entry black_player_id")
        if self.white_player_id == self.black_player_id:
            raise CandidateInventoryError("entry participants must differ")
        for rating, name in (
            (self.white_rating_postgame_observed, "white postgame rating"),
            (self.black_rating_postgame_observed, "black postgame rating"),
        ):
            if isinstance(rating, bool) or not isinstance(rating, int) or not 1 <= rating <= 9999:
                raise CandidateInventoryError(f"{name} is invalid")
        if self.result not in {"1-0", "0-1", "1/2-1/2"}:
            raise CandidateInventoryError("entry result is unresolved")
        _strict_bool(self.rated, "entry rated")
        for name in ("start_time_source", "rules", "time_class", "time_control"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value or value != value.strip():
                raise CandidateInventoryError(f"entry {name} is invalid")
        _identifier(self.normalized_control_id, "entry normalized_control_id")
        lineages = _typed_tuple(
            self.acquisition_lineages,
            "acquisition_lineages",
            CandidateAcquisition,
            maximum=MAX_CANDIDATE_ACQUISITIONS,
            nonempty=True,
        )
        lineage_ids = tuple(item.lineage_id for item in lineages)
        if lineage_ids != tuple(sorted(set(lineage_ids))):
            raise CandidateInventoryError("entry acquisition lineages are not canonical")
        _identifier(
            self.canonical_analysis_lineage_id,
            "canonical_analysis_lineage_id",
        )
        if self.canonical_analysis_lineage_id not in lineage_ids:
            raise CandidateInventoryError("canonical analysis lineage is not retained")
        perspectives = _typed_tuple(
            self.perspectives,
            "perspectives",
            CandidatePerspective,
            maximum=2,
            nonempty=True,
        )
        if len(perspectives) != 2 or tuple(
            item.side_evidence.color for item in perspectives
        ) != ("white", "black"):
            raise CandidateInventoryError("entry requires White then Black perspectives")
        if (
            perspectives[0].side_evidence.player_id != self.white_player_id
            or perspectives[1].side_evidence.player_id != self.black_player_id
            or any(
                item.side_evidence.source_game_id != self.source_game_id
                for item in perspectives
            )
        ):
            raise CandidateInventoryError("entry perspectives identify another game")
        if not isinstance(self.tiers, CandidateTierAudit):
            raise CandidateInventoryError("entry tiers must be typed")

    @property
    def entry_id(self) -> str:
        return semantic_id("candidate-game-entry-v1", self._content_mapping())

    @property
    def unordered_pair_id(self) -> str:
        return semantic_id(
            "candidate-unordered-player-pair-v1",
            {"players": sorted((self.white_player_id, self.black_player_id))},
        )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "acquisition_lineages": [
                _identified_mapping(
                    "candidate-acquisition-lineage-v1",
                    "lineage_id",
                    item.to_mapping(),
                )
                for item in self.acquisition_lineages
            ],
            "black_player_id": self.black_player_id,
            "black_rating_postgame_observed": self.black_rating_postgame_observed,
            "canonical_analysis_lineage_id": self.canonical_analysis_lineage_id,
            "canonical_game_url": self.canonical_game_url,
            "contract_version": CANDIDATE_ENTRY_CONTRACT_VERSION,
            "event_start_utc": utc_text(self.event_start_utc),
            "game_end_utc": utc_text(self.game_end_utc),
            "normalized_control_id": self.normalized_control_id,
            "operational_label_available_at_utc": utc_text(
                self.operational_label_available_at_utc
            ),
            "perspectives": [item.to_mapping() for item in self.perspectives],
            "rated": self.rated,
            "result": self.result,
            "retrospective_label_available_at_utc": utc_text(
                self.retrospective_label_available_at_utc
            ),
            "rules": self.rules,
            "source_game_facts_id": self.source_game_facts_id,
            "source_game_id": self.source_game_id,
            "start_time_source": self.start_time_source,
            "tiers": _identified_mapping(
                "candidate-tier-audit-v1",
                "tier_audit_id",
                self.tiers.to_mapping(),
            ),
            "time_class": self.time_class,
            "time_control": self.time_control,
            "unordered_pair_id": self.unordered_pair_id,
            "white_player_id": self.white_player_id,
            "white_rating_postgame_observed": self.white_rating_postgame_observed,
        }

    def to_mapping(self) -> dict[str, object]:
        content = self._content_mapping()
        return _identified_mapping(
            "candidate-game-entry-v1",
            "entry_id",
            content,
        )


@dataclass(frozen=True, slots=True)
class CandidateCoverageAudit:
    tier_counts: Mapping[str, int]
    outcome_counts: Mapping[str, int]
    control_counts: Mapping[str, Mapping[str, object]]
    player_counts: Mapping[str, Mapping[str, int]]
    pair_counts: Mapping[str, Mapping[str, object]]
    feature_observability_counts: Mapping[str, Mapping[str, int]]
    concentration: Mapping[str, Mapping[str, object]]

    def __post_init__(self) -> None:
        for name in (
            "tier_counts",
            "outcome_counts",
            "control_counts",
            "player_counts",
            "pair_counts",
            "feature_observability_counts",
            "concentration",
        ):
            value = getattr(self, name)
            if not isinstance(value, Mapping):
                raise CandidateInventoryError(f"coverage {name} must be a mapping")
            if tuple(value) != tuple(sorted(value)):
                raise CandidateInventoryError(f"coverage {name} must be canonical")
        try:
            content = self._content_mapping()
            _strict_json_value(content, "coverage audit")
            raw = canonical_json(content).encode("utf-8")
        except (TypeError, ValueError, OverflowError, RecursionError) as exc:
            raise CandidateInventoryError("coverage audit is not finite canonical JSON") from exc
        if len(raw) > MAX_CANDIDATE_ARTIFACT_BYTES:
            raise CandidateInventoryError("coverage audit exceeds its byte bound")

    @property
    def coverage_audit_id(self) -> str:
        return semantic_id("candidate-coverage-audit-v1", self._content_mapping())

    def _content_mapping(self) -> dict[str, object]:
        return {
            "concentration": {key: dict(value) for key, value in self.concentration.items()},
            "control_counts": {
                key: dict(value) for key, value in self.control_counts.items()
            },
            "feature_observability_counts": {
                key: dict(value)
                for key, value in self.feature_observability_counts.items()
            },
            "outcome_counts": dict(self.outcome_counts),
            "pair_counts": {key: dict(value) for key, value in self.pair_counts.items()},
            "player_counts": {
                key: dict(value) for key, value in self.player_counts.items()
            },
            "tier_counts": dict(self.tier_counts),
        }

    def to_mapping(self) -> dict[str, object]:
        content = self._content_mapping()
        return _identified_mapping(
            "candidate-coverage-audit-v1",
            "coverage_audit_id",
            content,
        )


def _hhi(counts: tuple[int, ...]) -> float:
    total = sum(counts)
    if total == 0:
        return 0.0
    return sum((item / total) ** 2 for item in counts)


def _concentration(entries: tuple[CandidateGameEntry, ...]) -> dict[str, object]:
    player: dict[str, int] = {}
    pairs: dict[str, int] = {}
    for entry in entries:
        for name in (entry.white_player_id, entry.black_player_id):
            player[name] = player.get(name, 0) + 1
        pairs[entry.unordered_pair_id] = pairs.get(entry.unordered_pair_id, 0) + 1
    player_values = tuple(player.values())
    pair_values = tuple(pairs.values())
    player_total = sum(player_values)
    pair_total = sum(pair_values)
    return {
        "effective_sample_size_estimated": False,
        "independence_claimed": False,
        "largest_pair_game_count": max(pair_values, default=0),
        "largest_pair_share": (
            0.0 if pair_total == 0 else max(pair_values) / pair_total
        ),
        "largest_player_game_count": max(player_values, default=0),
        "largest_player_game_share": (
            0.0 if not entries else max(player_values, default=0) / len(entries)
        ),
        "largest_player_exposure_share": (
            0.0 if player_total == 0 else max(player_values) / player_total
        ),
        "pair_hhi": _hhi(pair_values),
        "player_exposure_hhi": _hhi(player_values),
        "raw_game_count": len(entries),
        "unique_pair_count": len(pairs),
        "unique_player_count": len(player),
    }


def _coverage(entries: tuple[CandidateGameEntry, ...]) -> CandidateCoverageAudit:
    tier_counts = {
        "unique_verified_games": len(entries),
        "rated_admitted": sum(item.tiers.rated_admitted for item in entries),
        # These legacy funnel names remain cumulative within rated admission.
        "both_seen_strictly_prior": sum(
            item.tiers.rated_admitted and item.tiers.both_seen_strictly_prior
            for item in entries
        ),
        "both_exact_control_pregame_ratings": sum(
            item.tiers.rated_admitted
            and item.tiers.both_seen_strictly_prior
            and item.tiers.both_exact_control_pregame_ratings
            for item in entries
        ),
        "both_same_control_same_color_histories": sum(
            item.tiers.rated_admitted
            and item.tiers.both_seen_strictly_prior
            and item.tiers.both_exact_control_pregame_ratings
            and item.tiers.both_same_control_same_color_histories
            for item in entries
        ),
        "feature_coverage": sum(item.tiers.feature_coverage for item in entries),
        "retrospective_eligible": sum(
            item.tiers.retrospective_eligible for item in entries
        ),
        "both_operational_pregame_ratings": sum(
            item.tiers.rated_admitted
            and item.tiers.both_operational_pregame_ratings
            for item in entries
        ),
        "both_operational_histories": sum(
            item.tiers.rated_admitted and item.tiers.both_operational_histories
            for item in entries
        ),
        "operational_eligible": sum(item.tiers.operational_eligible for item in entries),
        # Atomic facts are exposed separately from the cumulative rated funnel.
        "atomic_both_seen_strictly_prior": sum(
            item.tiers.both_seen_strictly_prior for item in entries
        ),
        "atomic_both_same_control_same_color_histories": sum(
            item.tiers.both_same_control_same_color_histories for item in entries
        ),
        "atomic_both_operational_histories": sum(
            item.tiers.both_operational_histories for item in entries
        ),
        "rating_policy_not_applicable_games": sum(
            not item.tiers.rated_admitted for item in entries
        ),
    }
    eligible = tuple(item for item in entries if item.tiers.retrospective_eligible)
    outcome_counts = {
        result: sum(item.result == result for item in eligible)
        for result in ("0-1", "1-0", "1/2-1/2")
    }
    controls: dict[str, dict[str, object]] = {}
    for entry in entries:
        key = f"{entry.time_class} {entry.time_control}"
        row = controls.setdefault(
            key,
            {
                "rated_admitted": 0,
                "retrospective_eligible": 0,
                "white_wins": 0,
                "draws": 0,
                "black_wins": 0,
            },
        )
        row["rated_admitted"] = int(row["rated_admitted"]) + int(
            entry.tiers.rated_admitted
        )
        if entry.tiers.retrospective_eligible:
            row["retrospective_eligible"] = int(row["retrospective_eligible"]) + 1
            outcome_key = {
                "1-0": "white_wins",
                "1/2-1/2": "draws",
                "0-1": "black_wins",
            }[entry.result]
            row[outcome_key] = int(row[outcome_key]) + 1
    players: dict[str, dict[str, int]] = {}
    pairs: dict[str, dict[str, object]] = {}
    features: dict[str, dict[str, int]] = {}
    for entry in entries:
        for perspective in entry.perspectives:
            name = perspective.side_evidence.player_id
            row = players.setdefault(
                name,
                {"rated_admitted": 0, "retrospective_eligible": 0},
            )
            row["rated_admitted"] += int(entry.tiers.rated_admitted)
            row["retrospective_eligible"] += int(
                entry.tiers.retrospective_eligible
            )
            for feature in perspective.side_evidence.feature_observability:
                feature_row = features.setdefault(feature.feature_name, {})
                feature_row[feature.status] = feature_row.get(feature.status, 0) + 1
        pair = pairs.setdefault(
            entry.unordered_pair_id,
            {
                "players": sorted((entry.white_player_id, entry.black_player_id)),
                "rated_admitted": 0,
                "retrospective_eligible": 0,
            },
        )
        pair["rated_admitted"] = int(pair["rated_admitted"]) + int(
            entry.tiers.rated_admitted
        )
        pair["retrospective_eligible"] = int(
            pair["retrospective_eligible"]
        ) + int(entry.tiers.retrospective_eligible)
    rated_entries = tuple(item for item in entries if item.tiers.rated_admitted)
    concentration = {
        "rated_universe": _concentration(rated_entries),
        "retrospective_eligible": _concentration(eligible),
    }
    return CandidateCoverageAudit(
        tier_counts=dict(sorted(tier_counts.items())),
        outcome_counts=dict(sorted(outcome_counts.items())),
        control_counts={key: controls[key] for key in sorted(controls)},
        player_counts={key: players[key] for key in sorted(players)},
        pair_counts={key: pairs[key] for key in sorted(pairs)},
        feature_observability_counts={
            key: dict(sorted(features[key].items())) for key in sorted(features)
        },
        concentration={key: concentration[key] for key in sorted(concentration)},
    )


@dataclass(frozen=True, slots=True)
class GameCandidateInventory:
    contract_version: str
    manifest_id: str
    source_profile_artifact_ids: tuple[str, ...]
    bounds: CandidateInventoryBounds
    entries: tuple[CandidateGameEntry, ...]
    coverage: CandidateCoverageAudit

    def _validate_structure(self) -> None:
        if self.contract_version != CANDIDATE_INVENTORY_CONTRACT_VERSION:
            raise CandidateInventoryError("candidate inventory contract is unsupported")
        _identifier(self.manifest_id, "inventory manifest_id")
        profile_ids = _canonical_ids(
            self.source_profile_artifact_ids,
            "source_profile_artifact_ids",
            maximum=MAX_CANDIDATE_ACQUISITIONS,
        )
        if not profile_ids:
            raise CandidateInventoryError("candidate inventory requires source profiles")
        if not isinstance(self.bounds, CandidateInventoryBounds):
            raise CandidateInventoryError("inventory bounds must be typed")
        entries = _typed_tuple(
            self.entries,
            "entries",
            CandidateGameEntry,
            maximum=self.bounds.max_games,
            nonempty=True,
        )
        expected = tuple(
            sorted(entries, key=lambda item: (item.event_start_utc, item.source_game_id))
        )
        if entries != expected:
            raise CandidateInventoryError("candidate entries are not canonical")
        if len({item.source_game_id for item in entries}) != len(entries):
            raise CandidateInventoryError("candidate inventory repeats a stable game")
        if not isinstance(self.coverage, CandidateCoverageAudit):
            raise CandidateInventoryError("candidate coverage must be typed")
        if self.coverage != _coverage(entries):
            raise CandidateInventoryError("candidate coverage is not the exact recomputation")

    def __post_init__(self) -> None:
        self._validate_structure()
        content = self._unchecked_content_mapping()
        _strict_json_value(content, "candidate inventory")
        inventory_id, raw = _identified_canonical_json_bytes(
            "chess-game-candidate-inventory-v1",
            "inventory_id",
            content,
        )
        if len(raw) > self.bounds.max_artifact_bytes:
            raise CandidateInventoryError("candidate artifact exceeds its byte bound")
        _record_built_inventory_witness(self, inventory_id, content, raw)

    @property
    def inventory_id(self) -> str:
        return _validate_game_candidate_inventory_replay(self).inventory_id

    @property
    def _unchecked_inventory_id(self) -> str:
        return semantic_id(
            "chess-game-candidate-inventory-v1",
            self._unchecked_content_mapping(),
        )

    def _unchecked_content_mapping(self) -> dict[str, object]:
        record_content_mapping_materialization()
        return {
            "bounds": _identified_mapping(
                "candidate-inventory-bounds-v1",
                "bounds_id",
                self.bounds.to_mapping(),
            ),
            "claim_boundary": {
                "calibration_rows_available": False,
                "candidate_rows_are_necessary_not_sufficient": True,
                "claim_boundary_version": CANDIDATE_CLAIM_BOUNDARY_VERSION,
                "coefficient_fitting_performed": False,
                "effective_sample_size_estimated": False,
                "holdout_consumed": False,
                "independence_claimed": False,
                "operational_clock": CANDIDATE_OPERATIONAL_CLOCK,
                "representative_policy": CANDIDATE_REPRESENTATIVE_POLICY,
                "retrospective_clock": CANDIDATE_RETROSPECTIVE_CLOCK,
                "scoring_performed": False,
                "target_feature_coverage_does_not_unlock_training": True,
            },
            "contract_version": self.contract_version,
            "coverage": self.coverage.to_mapping(),
            "entries": [item.to_mapping() for item in self.entries],
            "manifest_id": self.manifest_id,
            "source_profile_artifact_ids": list(self.source_profile_artifact_ids),
        }

    def to_mapping(self) -> dict[str, object]:
        witness = _validate_game_candidate_inventory_replay(self)
        return {"inventory_id": witness.inventory_id, **witness.content}

    def _unchecked_to_mapping(self) -> dict[str, object]:
        content = self._unchecked_content_mapping()
        return {
            "inventory_id": semantic_id(
                "chess-game-candidate-inventory-v1",
                content,
            ),
            **content,
        }


@dataclass(frozen=True, slots=True)
class _CapturedInventoryWitness:
    """Private same-call result of successful inventory construction."""

    inventory: GameCandidateInventory
    inventory_id: str
    content: Mapping[str, object]
    raw: bytes | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.inventory, GameCandidateInventory):
            raise CandidateInventoryError("captured inventory witness must be typed")
        _identifier(self.inventory_id, "captured inventory_id")
        if not isinstance(self.content, Mapping):
            raise CandidateInventoryError("captured inventory content must be a mapping")
        if self.raw is not None and (
            not isinstance(self.raw, bytes)
            or not self.raw.endswith(b"\n")
            or len(self.raw) > self.inventory.bounds.max_artifact_bytes
        ):
            raise CandidateInventoryError("captured inventory bytes are invalid")


_INVENTORY_WITNESS_CAPTURE: ContextVar[
    tuple[list[_CapturedInventoryWitness], bool] | None
] = ContextVar("candidate_inventory_witness_capture", default=None)


def _record_built_inventory_witness(
    inventory: GameCandidateInventory,
    inventory_id: str,
    content: Mapping[str, object],
    raw: bytes,
) -> None:
    capture = _INVENTORY_WITNESS_CAPTURE.get()
    if capture is not None:
        captured, include_raw = capture
        captured.append(
            _CapturedInventoryWitness(
                inventory=inventory,
                inventory_id=inventory_id,
                content=content,
                raw=raw if include_raw else None,
            )
        )


@contextmanager
def _capture_built_inventory_witnesses() -> Iterator[
    list[_CapturedInventoryWitness]
]:
    """Capture constructor work only within one private lexical call stack."""

    captured: list[_CapturedInventoryWitness] = []
    token = _INVENTORY_WITNESS_CAPTURE.set((captured, False))
    try:
        yield captured
    finally:
        _INVENTORY_WITNESS_CAPTURE.reset(token)


@contextmanager
def _capture_built_inventory_replay_witnesses() -> Iterator[
    list[_CapturedInventoryWitness]
]:
    """Capture canonical bytes for one complete private replay."""

    captured: list[_CapturedInventoryWitness] = []
    token = _INVENTORY_WITNESS_CAPTURE.set((captured, True))
    try:
        yield captured
    finally:
        _INVENTORY_WITNESS_CAPTURE.reset(token)


@dataclass(frozen=True, slots=True)
class _PriorSide:
    source_game_id: str
    player_id: str
    color: str
    normalized_control_id: str
    retrospective_available_at_utc: datetime
    operational_available_at_utc: datetime
    side_evidence_id: str


def _history(
    values: tuple[_PriorSide, ...],
    *,
    player_id: str,
    color: str,
    normalized_control_id: str,
    target_start_utc: datetime,
    operational: bool,
    maximum: int,
) -> CandidatePriorHistory:
    selected = tuple(
        item
        for item in values
        if item.player_id == player_id
        and item.color == color
        and item.normalized_control_id == normalized_control_id
        and (
            item.operational_available_at_utc
            if operational
            else item.retrospective_available_at_utc
        )
        < target_start_utc
    )
    if len(selected) > maximum:
        raise CandidateInventoryError("prior history exceeds its selected bound")
    return CandidatePriorHistory(
        clock=(
            CANDIDATE_OPERATIONAL_CLOCK
            if operational
            else CANDIDATE_RETROSPECTIVE_CLOCK
        ),
        player_id=player_id,
        color=color,
        normalized_control_id=normalized_control_id,
        target_start_utc=target_start_utc,
        source_game_ids=tuple(sorted(item.source_game_id for item in selected)),
        side_evidence_ids=tuple(sorted(item.side_evidence_id for item in selected)),
    )


def _neutral_agreement(values: tuple[CandidateAcquisition, ...]) -> None:
    first = values[0]
    expected = (
        canonical_json(_neutral_analysis_mapping(first.analysis)),
        canonical_json(_neutral_move_mapping(first.move)),
        canonical_json(_neutral_classification_mapping(first.classification)),
    )
    for value in values[1:]:
        observed = (
            canonical_json(_neutral_analysis_mapping(value.analysis)),
            canonical_json(_neutral_move_mapping(value.move)),
            canonical_json(_neutral_classification_mapping(value.classification)),
        )
        if observed != expected:
            raise CandidateInventoryError(
                "duplicate acquisitions contradict source-neutral or two-sided facts"
            )


def _source_rating_available_at_utc(value: CandidateAcquisition) -> datetime:
    game = value.analysis.game
    return max(
        game.end_time_utc,
        game.json_source_retrieved_at_utc,
        game.pgn_source_retrieved_at_utc,
    )


def _select_complete_evidence_representative(
    values: tuple[CandidateAcquisition, ...],
) -> CandidateAcquisition:
    return min(
        values,
        key=lambda item: (item.operational_available_at_utc, item.lineage_id),
    )


def _select_rating_source_representative(
    values: tuple[CandidateAcquisition, ...],
) -> CandidateAcquisition:
    """Select source-only rating availability independently of derived work."""

    return min(
        values,
        key=lambda item: (_source_rating_available_at_utc(item), item.lineage_id),
    )


def _rating_evidence_acquisition_lineage_id(
    resolution: CompactPregameRatingResolution | None,
    rating_lineage_by_game: Mapping[str, str],
) -> str | None:
    if resolution is None or resolution.lineage is None:
        return None
    source_game_id = resolution.lineage.observation.source_game_id
    try:
        return rating_lineage_by_game[source_game_id]
    except KeyError as exc:
        raise CandidateInventoryError(
            "rating evidence is absent from reconciled acquisition lineages"
        ) from exc


def _tier_rating_check_mapping(
    *,
    rated: bool,
    available: bool,
    missing_reason: str,
) -> dict[str, object]:
    if not rated:
        return {
            "reason": "unrated-excluded-from-rating-corpus",
            "status": "not_applicable",
        }
    if available:
        return {"reason": None, "status": "available"}
    return {"reason": missing_reason, "status": "missing"}


def _tier_reasons(
    *,
    rated: bool,
    seen: bool,
    ratings: bool,
    histories: bool,
    features: bool,
    operational_ratings: bool,
    operational_histories: bool,
) -> tuple[str, ...]:
    reasons = []
    if not rated:
        reasons.append("excluded-unrated")
    if not seen:
        reasons.append("participant-not-seen-strictly-prior")
    if rated and not ratings:
        reasons.append("missing-exact-control-pregame-rating")
    if not histories:
        reasons.append("missing-same-control-same-color-history")
    if not features:
        reasons.append("incomplete-target-feature-evidence")
    if rated and not operational_ratings:
        reasons.append("missing-operational-pregame-rating")
    if not operational_histories:
        reasons.append("missing-operational-same-control-same-color-history")
    return tuple(sorted(reasons))


def _tier_audit(
    *,
    rated: bool,
    seen: bool,
    ratings: bool,
    histories: bool,
    features: bool,
    operational_ratings: bool,
    operational_histories: bool,
) -> CandidateTierAudit:
    retrospective_ratings_available = rated and ratings
    operational_ratings_available = rated and operational_ratings
    return CandidateTierAudit(
        rated_admitted=rated,
        both_seen_strictly_prior=seen,
        both_exact_control_pregame_ratings=retrospective_ratings_available,
        both_same_control_same_color_histories=histories,
        feature_coverage=features,
        retrospective_eligible=(
            rated and seen and retrospective_ratings_available and histories
        ),
        both_operational_pregame_ratings=operational_ratings_available,
        both_operational_histories=operational_histories,
        operational_eligible=(
            rated
            and seen
            and operational_ratings_available
            and operational_histories
        ),
        rejection_reasons=_tier_reasons(
            rated=rated,
            seen=seen,
            ratings=retrospective_ratings_available,
            histories=histories,
            features=features,
            operational_ratings=operational_ratings_available,
            operational_histories=operational_histories,
        ),
    )


@runtime_operation("inventory_rebuild", "inventory_rebuilds")
def build_game_candidate_inventory(
    acquisitions: tuple[CandidateAcquisition, ...],
    *,
    manifest_id: str,
    bounds: CandidateInventoryBounds = CandidateInventoryBounds(),
) -> GameCandidateInventory:
    """Build one source-validated game inventory without calibration work.

    Input order is deliberately irrelevant.  Every acquisition is revalidated
    at this public boundary so a forged dataclass cannot rely on a skipped
    ``__post_init__`` call.
    """

    _identifier(manifest_id, "manifest_id")
    if not isinstance(bounds, CandidateInventoryBounds):
        raise CandidateInventoryError("bounds must be CandidateInventoryBounds")
    bounds.__post_init__()
    values = _typed_tuple(
        acquisitions,
        "acquisitions",
        CandidateAcquisition,
        maximum=bounds.max_acquisitions,
        nonempty=True,
    )
    for item in values:
        _validate_acquisition(item)
        if item.manifest_id != manifest_id:
            raise CandidateInventoryError("acquisition belongs to another manifest")
    return _derive_game_candidate_inventory_from_validated_acquisitions(
        values,
        manifest_id=manifest_id,
        bounds=bounds,
    )


def _derive_game_candidate_inventory_from_validated_acquisitions(
    values: tuple[CandidateAcquisition, ...],
    *,
    manifest_id: str,
    bounds: CandidateInventoryBounds,
) -> GameCandidateInventory:
    """Derive from acquisitions validated in this same private call stack."""

    lineage_ids = tuple(item.lineage_id for item in values)
    if len(set(lineage_ids)) != len(lineage_ids):
        raise CandidateInventoryError("candidate input repeats an acquisition lineage")
    grouped: dict[str, list[CandidateAcquisition]] = {}
    for item in values:
        grouped.setdefault(item.analysis.game.source_game_id, []).append(item)
    if len(grouped) > bounds.max_games:
        raise CandidateInventoryError("stable candidate games exceed their bound")

    prepared: list[
        tuple[
            tuple[CandidateAcquisition, ...],
            CandidateAcquisition,
            CandidateAcquisition,
            CandidateSideEvidence,
            CandidateSideEvidence,
            str,
            datetime,
        ]
    ] = []
    for source_game_id, group in grouped.items():
        lineages = tuple(sorted(group, key=lambda item: item.lineage_id))
        _neutral_agreement(lineages)
        representative = _select_complete_evidence_representative(lineages)
        rating_representative = _select_rating_source_representative(lineages)
        facts_id = semantic_id(
            "candidate-source-neutral-game-facts-v1",
            {
                "analysis": _neutral_analysis_mapping(representative.analysis),
                "classification": _neutral_classification_mapping(
                    representative.classification
                ),
                "move": _neutral_move_mapping(representative.move),
            },
        )
        white = _side_evidence(
            representative.analysis,
            representative.move,
            representative.classification,
            "white",
        )
        black = _side_evidence(
            representative.analysis,
            representative.move,
            representative.classification,
            "black",
        )
        earliest_operational = min(
            item.operational_available_at_utc for item in lineages
        )
        prepared.append(
            (
                lineages,
                representative,
                rating_representative,
                white,
                black,
                facts_id,
                earliest_operational,
            )
        )
    prepared.sort(
        key=lambda item: (
            item[1].analysis.game.start_time_utc,
            item[1].analysis.game.source_game_id,
        )
    )

    rated_analyses = tuple(
        item[2].analysis for item in prepared if item[2].analysis.game.rated
    )
    rating_bounds = PregameRatingBounds(
        max_games=bounds.max_games,
        max_observations=bounds.max_games * 2,
        max_targets=bounds.max_games * 2,
        max_candidate_checks=bounds.max_games * 6,
    )
    retrospective = resolve_walk_forward_pregame_ratings(
        rated_analyses,
        availability_policy=RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED,
        bounds=rating_bounds,
    )
    operational = resolve_walk_forward_pregame_ratings(
        rated_analyses,
        availability_policy=RatingAvailabilityPolicy.OPERATIONAL_SOURCE,
        bounds=rating_bounds,
    )
    retrospective_by_key = {
        (item.target.source_game_id, item.target.subject_player_id): item
        for item in retrospective.resolutions
    }
    operational_by_key = {
        (item.target.source_game_id, item.target.subject_player_id): item
        for item in operational.resolutions
    }
    rating_lineage_by_game = {
        rating_representative.analysis.game.source_game_id: (
            rating_representative.lineage_id
        )
        for _, _, rating_representative, _, _, _, _ in prepared
        if rating_representative.analysis.game.rated
    }

    prior_sides = tuple(
        _PriorSide(
            source_game_id=representative.analysis.game.source_game_id,
            player_id=side.player_id,
            color=side.color,
            normalized_control_id=retrospective_by_key[
                (representative.analysis.game.source_game_id, side.player_id)
            ].target.scope.normalized_control_id,
            retrospective_available_at_utc=representative.analysis.game.end_time_utc,
            operational_available_at_utc=earliest_operational,
            side_evidence_id=side.side_evidence_id,
        )
        for (
            _,
            representative,
            _,
            white,
            black,
            _,
            earliest_operational,
        ) in prepared
        if representative.analysis.game.rated
        for side in (white, black)
    )
    projected_history_scan_work = len(prepared) * 4 * len(prior_sides)
    if projected_history_scan_work > bounds.max_history_ids:
        raise CandidateInventoryError(
            "projected prior-history scan exceeds the aggregate work bound"
        )

    entries: list[CandidateGameEntry] = []
    aggregate_history_ids = 0
    for (
        lineages,
        representative,
        _,
        white,
        black,
        facts_id,
        earliest_operational,
    ) in prepared:
        game = representative.analysis.game
        if game.rated:
            white_retrospective = retrospective_by_key[(game.source_game_id, white.player_id)]
            black_retrospective = retrospective_by_key[(game.source_game_id, black.player_id)]
            white_operational = operational_by_key[(game.source_game_id, white.player_id)]
            black_operational = operational_by_key[(game.source_game_id, black.player_id)]
            normalized_control_id = white_retrospective.target.scope.normalized_control_id
        else:
            white_retrospective = black_retrospective = None
            white_operational = black_operational = None
            # The exact deterministic policy is still available from verified
            # source facts, but unrated games never enter the rating corpus.
            from probability_lab.pregame_ratings import chesscom_normalized_control_id

            normalized_control_id = chesscom_normalized_control_id(
                time_class=game.time_class,
                time_control=game.time_control,
            )
        white_r_history = _history(
            prior_sides,
            player_id=white.player_id,
            color="white",
            normalized_control_id=normalized_control_id,
            target_start_utc=game.start_time_utc,
            operational=False,
            maximum=bounds.max_history_ids,
        )
        black_r_history = _history(
            prior_sides,
            player_id=black.player_id,
            color="black",
            normalized_control_id=normalized_control_id,
            target_start_utc=game.start_time_utc,
            operational=False,
            maximum=bounds.max_history_ids,
        )
        white_o_history = _history(
            prior_sides,
            player_id=white.player_id,
            color="white",
            normalized_control_id=normalized_control_id,
            target_start_utc=game.start_time_utc,
            operational=True,
            maximum=bounds.max_history_ids,
        )
        black_o_history = _history(
            prior_sides,
            player_id=black.player_id,
            color="black",
            normalized_control_id=normalized_control_id,
            target_start_utc=game.start_time_utc,
            operational=True,
            maximum=bounds.max_history_ids,
        )
        aggregate_history_ids += 2 * sum(
            item.count
            for item in (
                white_r_history,
                black_r_history,
                white_o_history,
                black_o_history,
            )
        )
        if aggregate_history_ids > bounds.max_history_ids:
            raise CandidateInventoryError(
                "prior-history IDs exceed the aggregate artifact bound"
            )
        white_perspective = CandidatePerspective(
            side_evidence=white,
            retrospective_history=white_r_history,
            operational_history=white_o_history,
            retrospective_rating=white_retrospective,
            operational_rating=white_operational,
            retrospective_rating_evidence_acquisition_lineage_id=(
                _rating_evidence_acquisition_lineage_id(
                    white_retrospective,
                    rating_lineage_by_game,
                )
            ),
            operational_rating_evidence_acquisition_lineage_id=(
                _rating_evidence_acquisition_lineage_id(
                    white_operational,
                    rating_lineage_by_game,
                )
            ),
            rating_not_applicable_reason=(
                None if game.rated else "unrated-excluded-from-rating-corpus"
            ),
        )
        black_perspective = CandidatePerspective(
            side_evidence=black,
            retrospective_history=black_r_history,
            operational_history=black_o_history,
            retrospective_rating=black_retrospective,
            operational_rating=black_operational,
            retrospective_rating_evidence_acquisition_lineage_id=(
                _rating_evidence_acquisition_lineage_id(
                    black_retrospective,
                    rating_lineage_by_game,
                )
            ),
            operational_rating_evidence_acquisition_lineage_id=(
                _rating_evidence_acquisition_lineage_id(
                    black_operational,
                    rating_lineage_by_game,
                )
            ),
            rating_not_applicable_reason=(
                None if game.rated else "unrated-excluded-from-rating-corpus"
            ),
        )
        seen_white = any(
            item.player_id == white.player_id
            and item.retrospective_available_at_utc < game.start_time_utc
            for item in prior_sides
        )
        seen_black = any(
            item.player_id == black.player_id
            and item.retrospective_available_at_utc < game.start_time_utc
            for item in prior_sides
        )
        seen = seen_white and seen_black
        ratings = (
            white_retrospective is not None
            and black_retrospective is not None
            and white_retrospective.evidence is not None
            and black_retrospective.evidence is not None
        )
        histories = white_r_history.count > 0 and black_r_history.count > 0
        operational_ratings = (
            white_operational is not None
            and black_operational is not None
            and white_operational.evidence is not None
            and black_operational.evidence is not None
        )
        operational_histories = (
            white_o_history.count > 0 and black_o_history.count > 0
        )
        features = white.feature_complete and black.feature_complete
        tiers = _tier_audit(
            rated=game.rated,
            seen=seen,
            ratings=ratings,
            histories=histories,
            features=features,
            operational_ratings=operational_ratings,
            operational_histories=operational_histories,
        )
        entries.append(
            CandidateGameEntry(
                source_game_id=game.source_game_id,
                source_game_facts_id=facts_id,
                canonical_game_url=game.canonical_game_url,
                event_start_utc=game.start_time_utc,
                game_end_utc=game.end_time_utc,
                retrospective_label_available_at_utc=game.end_time_utc,
                operational_label_available_at_utc=earliest_operational,
                start_time_source=game.start_time_source,
                white_player_id=white.player_id,
                black_player_id=black.player_id,
                white_rating_postgame_observed=game.white_rating_postgame_observed,
                black_rating_postgame_observed=game.black_rating_postgame_observed,
                result=game.result,
                rated=game.rated,
                rules=game.rules,
                time_class=game.time_class,
                time_control=game.time_control,
                normalized_control_id=normalized_control_id,
                acquisition_lineages=lineages,
                canonical_analysis_lineage_id=representative.lineage_id,
                perspectives=(white_perspective, black_perspective),
                tiers=tiers,
            )
        )
    canonical_entries = tuple(
        sorted(entries, key=lambda item: (item.event_start_utc, item.source_game_id))
    )
    inventory = GameCandidateInventory(
        contract_version=CANDIDATE_INVENTORY_CONTRACT_VERSION,
        manifest_id=manifest_id,
        source_profile_artifact_ids=tuple(
            sorted({item.source_profile_artifact_id for item in values})
        ),
        bounds=bounds,
        entries=canonical_entries,
        coverage=_coverage(canonical_entries),
    )
    return inventory


@runtime_operation("inventory_rebuild", "inventory_rebuilds")
def _rebuild_game_candidate_inventory_from_validated_acquisitions(
    values: tuple[CandidateAcquisition, ...],
    *,
    manifest_id: str,
    bounds: CandidateInventoryBounds,
) -> GameCandidateInventory:
    return _derive_game_candidate_inventory_from_validated_acquisitions(
        values,
        manifest_id=manifest_id,
        bounds=bounds,
    )


def _validate_rating_resolution(value: CompactPregameRatingResolution) -> None:
    value.target.scope.__post_init__()
    value.target.__post_init__()
    value.audit.__post_init__()
    if value.evidence is not None:
        value.evidence.__post_init__()
    if value.lineage is not None:
        value.lineage.observation.scope.__post_init__()
        value.lineage.observation.__post_init__()
        value.lineage.__post_init__()
    value.__post_init__()


@runtime_operation("validate", "validate_calls")
def _validate_game_candidate_inventory_replay(
    value: GameCandidateInventory,
) -> _CapturedInventoryWitness:
    """Return one lexical witness after complete retained-source replay."""

    if not isinstance(value, GameCandidateInventory):
        raise CandidateInventoryError("candidate inventory must be typed")
    if not isinstance(value.bounds, CandidateInventoryBounds):
        raise CandidateInventoryError("candidate inventory bounds must be typed")
    value.bounds.__post_init__()
    value._validate_structure()
    acquisitions: list[CandidateAcquisition] = []
    for entry in value.entries:
        entry.__post_init__()
        entry.tiers.__post_init__()
        for lineage in entry.acquisition_lineages:
            _validate_acquisition(lineage)
            acquisitions.append(lineage)
        for perspective in entry.perspectives:
            perspective.__post_init__()
            perspective.retrospective_history.__post_init__()
            perspective.operational_history.__post_init__()
            perspective.side_evidence.performance.__post_init__()
            for observability in perspective.side_evidence.feature_observability:
                observability.__post_init__()
            perspective.side_evidence.__post_init__()
            for resolution in (
                perspective.retrospective_rating,
                perspective.operational_rating,
            ):
                if resolution is not None:
                    _validate_rating_resolution(resolution)
    value.coverage.__post_init__()
    with _capture_built_inventory_replay_witnesses() as captured:
        rebuilt = _rebuild_game_candidate_inventory_from_validated_acquisitions(
            tuple(acquisitions),
            manifest_id=value.manifest_id,
            bounds=value.bounds,
        )
    if value != rebuilt:
        raise CandidateInventoryError(
            "candidate inventory differs from complete retained-source replay"
        )
    matching = tuple(item for item in captured if item.inventory is rebuilt)
    if len(matching) != 1 or matching[0].raw is None:
        raise CandidateInventoryError(
            "candidate inventory replay did not emit one canonical witness"
        )
    witness = matching[0]
    mapping = {"inventory_id": witness.inventory_id, **witness.content}
    _strict_json_value(mapping, "candidate inventory")
    return witness


def validate_game_candidate_inventory(value: GameCandidateInventory) -> None:
    """Recursively revalidate and rebuild every claim from retained sources."""

    _validate_game_candidate_inventory_replay(value)


@runtime_operation("render", "render_calls")
def render_game_candidate_inventory_bytes(value: GameCandidateInventory) -> bytes:
    witness = _validate_game_candidate_inventory_replay(value)
    if witness.raw is None:
        raise CandidateInventoryError("candidate replay bytes are unavailable")
    return witness.raw


def _reject_constant(value: str) -> object:
    raise CandidateInventoryError(f"non-finite JSON value is forbidden: {value}")


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise CandidateInventoryError(f"duplicate JSON key is forbidden: {key}")
        result[key] = value
    return result


def _json_depth(value: object, depth: int = 0) -> int:
    if depth > MAX_CANDIDATE_JSON_DEPTH:
        raise CandidateInventoryError("candidate JSON exceeds its depth bound")
    if isinstance(value, Mapping):
        return max((_json_depth(item, depth + 1) for item in value.values()), default=depth)
    if isinstance(value, list):
        return max((_json_depth(item, depth + 1) for item in value), default=depth)
    return depth


def validate_game_candidate_inventory_bytes(
    raw: bytes,
    *,
    replayed: GameCandidateInventory,
) -> GameCandidateInventory:
    """Authenticate canonical bytes against a freshly source-replayed DTO."""

    if not isinstance(replayed, GameCandidateInventory):
        raise CandidateInventoryError("source replay must be a typed inventory")
    if not isinstance(replayed.bounds, CandidateInventoryBounds):
        raise CandidateInventoryError("source replay bounds must be typed")
    replayed.bounds.__post_init__()
    if not isinstance(raw, bytes) or not 1 <= len(raw) <= replayed.bounds.max_artifact_bytes:
        raise CandidateInventoryError("candidate artifact bytes exceed their bound")
    if not raw.endswith(b"\n"):
        raise CandidateInventoryError("candidate artifact requires one trailing LF")
    try:
        parsed = json.loads(
            raw,
            object_pairs_hook=_strict_object,
            parse_constant=_reject_constant,
        )
    except CandidateInventoryError:
        raise
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
        RecursionError,
        ValueError,
    ) as exc:
        raise CandidateInventoryError("candidate artifact is not strict JSON") from exc
    _json_depth(parsed)
    witness = _validate_game_candidate_inventory_replay(replayed)
    if witness.raw is None or raw != witness.raw:
        raise CandidateInventoryError(
            "candidate artifact differs from canonical source replay"
        )
    return replayed


@dataclass(frozen=True, slots=True)
class _CandidateWriteOutcome:
    status: CandidateWriteStatus
    path: Path
    inventory_id: str
    sha256: str
    byte_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.status, CandidateWriteStatus):
            raise CandidateInventoryError("write status must be typed")
        if (
            not isinstance(self.path, Path)
            or not self.path.is_absolute()
            or self.path != self.path.resolve(strict=False)
        ):
            raise CandidateInventoryError("write path must be absolute and canonical")
        _identifier(self.inventory_id, "write inventory_id")
        if not isinstance(self.sha256, str) or _SHA256_RE.fullmatch(self.sha256) is None:
            raise CandidateInventoryError("write sha256 is malformed")
        _positive(
            self.byte_count,
            "write byte_count",
            maximum=MAX_CANDIDATE_ARTIFACT_BYTES,
        )

def _open_direct_parent(path: Path) -> int:
    if not path.is_absolute() or path != path.resolve(strict=False):
        raise CandidateInventoryError("publication path must be absolute and canonical")
    parts = path.parent.parts
    if not parts or parts[0] != os.sep:
        raise CandidateInventoryError("publication parent must be absolute")
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(os.sep, flags)
    try:
        for component in parts[1:]:
            next_descriptor = os.open(component, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = next_descriptor
        return descriptor
    except Exception:
        os.close(descriptor)
        raise


def _binding_matches(path: Path, parent_fd: int, name: str, metadata: os.stat_result) -> bool:
    try:
        path_metadata = os.lstat(path)
        parent_metadata = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except OSError:
        return False
    expected = (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_mode,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )
    return (
        not stat.S_ISLNK(path_metadata.st_mode)
        and stat.S_ISREG(path_metadata.st_mode)
        and stat.S_IMODE(path_metadata.st_mode) == 0o600
        and stat.S_IMODE(parent_metadata.st_mode) == 0o600
        and (
            path_metadata.st_dev,
            path_metadata.st_ino,
            path_metadata.st_mode,
            path_metadata.st_size,
            path_metadata.st_mtime_ns,
            path_metadata.st_ctime_ns,
        )
        == expected
        and (
            parent_metadata.st_dev,
            parent_metadata.st_ino,
            parent_metadata.st_mode,
            parent_metadata.st_size,
            parent_metadata.st_mtime_ns,
            parent_metadata.st_ctime_ns,
        )
        == expected
    )


def _read_direct_at(parent_fd: int, path: Path, maximum: int) -> tuple[bytes, os.stat_result]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path.name, flags, dir_fd=parent_fd)
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or stat.S_IMODE(metadata.st_mode) != 0o600:
            raise CandidateInventoryError("existing candidate artifact must be direct mode 0600")
        chunks = bytearray()
        while len(chunks) <= maximum:
            piece = os.read(descriptor, min(1024 * 1024, maximum + 1 - len(chunks)))
            if not piece:
                break
            chunks.extend(piece)
        if len(chunks) > maximum:
            raise CandidateInventoryError("existing candidate artifact exceeds its bound")
        after = os.fstat(descriptor)
        if (
            (
                metadata.st_dev,
                metadata.st_ino,
                metadata.st_size,
                metadata.st_mtime_ns,
                metadata.st_ctime_ns,
                metadata.st_mode,
            )
            != (
                after.st_dev,
                after.st_ino,
                after.st_size,
                after.st_mtime_ns,
                after.st_ctime_ns,
                after.st_mode,
            )
            or not _binding_matches(path, parent_fd, path.name, after)
        ):
            raise CandidateInventoryError("candidate artifact changed during direct read")
        return bytes(chunks), after
    finally:
        os.close(descriptor)


def validate_candidate_publication_receipt(
    path: Path,
    *,
    expected_sha256: str,
    expected_byte_count: int,
    maximum: int = MAX_CANDIDATE_ARTIFACT_BYTES,
) -> bytes:
    """Revalidate one direct mode-0600 publication against its receipt."""

    if not isinstance(path, Path):
        raise CandidateInventoryError("publication receipt path must be typed")
    if not isinstance(expected_sha256, str) or _SHA256_RE.fullmatch(
        expected_sha256
    ) is None:
        raise CandidateInventoryError("publication receipt sha256 is malformed")
    _positive(maximum, "publication receipt maximum", maximum=MAX_CANDIDATE_ARTIFACT_BYTES)
    _positive(
        expected_byte_count,
        "publication receipt byte_count",
        maximum=maximum,
    )
    parent_fd: int | None = None
    try:
        parent_fd = _open_direct_parent(path)
        raw, metadata = _read_direct_at(parent_fd, path, maximum)
        if (
            len(raw) != expected_byte_count
            or hashlib.sha256(raw).hexdigest() != expected_sha256
        ):
            raise CandidateInventoryError(
                "candidate publication differs from its declared receipt"
            )
        if not _binding_matches(path, parent_fd, path.name, metadata):
            raise CandidateInventoryError(
                "candidate publication receipt lost its final pathname binding"
            )
        return raw
    except CandidateInventoryError:
        raise
    except OSError as exc:
        raise CandidateInventoryError(
            "candidate publication receipt path is not a verified direct file"
        ) from exc
    finally:
        if parent_fd is not None:
            os.close(parent_fd)


def _unlink_if_inode(parent_fd: int, name: str, metadata: os.stat_result) -> None:
    try:
        current = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    if (current.st_dev, current.st_ino) == (metadata.st_dev, metadata.st_ino):
        os.unlink(name, dir_fd=parent_fd)


def write_game_candidate_inventory(
    path: Path,
    value: GameCandidateInventory,
) -> _CandidateWriteOutcome:
    """Crash-safely create or exactly reuse one direct mode-0600 artifact."""

    raw = render_game_candidate_inventory_bytes(value)
    digest = hashlib.sha256(raw).hexdigest()
    parent_fd = _open_direct_parent(path)
    stage_name: str | None = None
    stage_metadata: os.stat_result | None = None
    published_owned_metadata: os.stat_result | None = None
    try:
        try:
            existing, existing_metadata = _read_direct_at(
                parent_fd,
                path,
                value.bounds.max_artifact_bytes,
            )
        except FileNotFoundError:
            existing = None
            existing_metadata = None
        if existing is not None:
            if existing != raw:
                raise CandidateInventoryError("candidate publication path has conflicting bytes")
            validate_game_candidate_inventory_bytes(existing, replayed=value)
            if existing_metadata is None or not _binding_matches(
                path,
                parent_fd,
                path.name,
                existing_metadata,
            ):
                raise CandidateInventoryError(
                    "candidate reuse lost its final pathname binding"
                )
            result = _CandidateWriteOutcome(
                status=CandidateWriteStatus.REUSED,
                path=path,
                inventory_id=value.inventory_id,
                sha256=digest,
                byte_count=len(raw),
            )
            return result

        for _ in range(32):
            candidate = f".{path.name}.{secrets.token_hex(16)}.tmp"
            try:
                descriptor = os.open(
                    candidate,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                    0o600,
                    dir_fd=parent_fd,
                )
            except FileExistsError:
                continue
            stage_name = candidate
            break
        else:
            raise CandidateInventoryError("unable to allocate bounded staging name")
        try:
            try:
                stage_metadata = os.fstat(descriptor)
            except OSError:
                # Retain a pathname identity for guarded cleanup even when the
                # descriptor metadata syscall itself fails.
                stage_metadata = os.stat(
                    stage_name,
                    dir_fd=parent_fd,
                    follow_symlinks=False,
                )
                raise
            if (
                not stat.S_ISREG(stage_metadata.st_mode)
                or stat.S_IMODE(stage_metadata.st_mode) != 0o600
                or stage_metadata.st_size != 0
            ):
                raise CandidateInventoryError("candidate staging inode is invalid")
            view = memoryview(raw)
            offset = 0
            while offset < len(raw):
                written = os.write(descriptor, view[offset:])
                if written <= 0:
                    raise CandidateInventoryError("candidate staging write made no progress")
                offset += written
            os.fsync(descriptor)
            completed_stage_metadata = os.fstat(descriptor)
            if (
                not stat.S_ISREG(completed_stage_metadata.st_mode)
                or stat.S_IMODE(completed_stage_metadata.st_mode) != 0o600
                or completed_stage_metadata.st_size != len(raw)
                or (completed_stage_metadata.st_dev, completed_stage_metadata.st_ino)
                != (stage_metadata.st_dev, stage_metadata.st_ino)
            ):
                raise CandidateInventoryError("candidate staging inode is invalid")
        finally:
            os.close(descriptor)
        try:
            os.link(
                stage_name,
                path.name,
                src_dir_fd=parent_fd,
                dst_dir_fd=parent_fd,
                follow_symlinks=False,
            )
            created = True
            published_owned_metadata = stage_metadata
        except FileExistsError:
            created = False
        if stage_name is None or stage_metadata is None:
            raise CandidateInventoryError("candidate staging state was lost")
        _unlink_if_inode(parent_fd, stage_name, stage_metadata)
        stage_name = None
        os.fsync(parent_fd)
        published, published_metadata = _read_direct_at(
            parent_fd,
            path,
            value.bounds.max_artifact_bytes,
        )
        if published != raw:
            raise CandidateInventoryError("candidate publication has conflicting bytes")
        validate_game_candidate_inventory_bytes(published, replayed=value)
        if not _binding_matches(path, parent_fd, path.name, published_metadata):
            raise CandidateInventoryError(
                "candidate publication lost its final pathname binding"
            )
        result = _CandidateWriteOutcome(
            status=(CandidateWriteStatus.CREATED if created else CandidateWriteStatus.REUSED),
            path=path,
            inventory_id=value.inventory_id,
            sha256=digest,
            byte_count=len(raw),
        )
        published_owned_metadata = None
        return result
    except OSError as exc:
        raise CandidateInventoryError("candidate publication failed") from exc
    finally:
        if stage_name is not None and stage_metadata is not None:
            _unlink_if_inode(parent_fd, stage_name, stage_metadata)
        if published_owned_metadata is not None:
            _unlink_if_inode(parent_fd, path.name, published_owned_metadata)
            os.fsync(parent_fd)
        os.close(parent_fd)
