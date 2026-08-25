"""Compact display projection for one selective chess analysis report.

The existing selective report is the source-replayed evidence object.  This
module deliberately does not create another evidence authority: it checks the
report's structural content address, then projects only the fields a game
review UI needs.  All coaching text is deterministic and derived from retained
engine/timing facts; no model or language service is involved.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import stat
from typing import Mapping, Sequence

from probability_lab.canonical import semantic_id
from probability_lab.chess_notation import ChessNotationError, replay_uci_notation
from probability_lab.domain import DomainValidationError
from probability_lab.selective_game_presentation import (
    SELECTIVE_GAME_PRESENTATION_VERSION,
)
from probability_lab.selective_game_report import (
    MAX_SELECTIVE_GAME_ANALYSIS_REPORT_BYTES,
    SELECTIVE_GAME_ANALYSIS_REPORT_VERSION,
    SelectiveGameAnalysisReport,
)


GAME_REVIEW_DISPLAY_VERSION = "chess-game-review-display-v1"
MAX_GAME_REVIEW_MOVES = 700
MAX_GAME_REVIEW_MOMENTS = 128


class GameReviewError(DomainValidationError):
    """A selective report cannot be projected into a coherent game review."""


def _object(value: object, label: str) -> dict[str, object]:
    if type(value) is not dict:
        raise GameReviewError(f"{label} must be an object")
    if any(type(key) is not str for key in value):
        raise GameReviewError(f"{label} keys must be strings")
    return value


def _array(value: object, label: str, maximum: int) -> list[object]:
    if type(value) is not list or len(value) > maximum:
        raise GameReviewError(f"{label} must be a bounded array")
    return value


def _text(value: object, label: str, *, maximum: int = 8_192) -> str:
    if type(value) is not str or not value or len(value.encode("utf-8")) > maximum:
        raise GameReviewError(f"{label} must be bounded non-empty text")
    return value


def _optional_text(value: object, label: str, *, maximum: int = 8_192) -> str | None:
    if value is None:
        return None
    return _text(value, label, maximum=maximum)


def _integer(
    value: object,
    label: str,
    *,
    minimum: int = -(10**12),
    maximum: int = 10**12,
) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise GameReviewError(f"{label} must be a bounded integer")
    return value


def _optional_integer(
    value: object,
    label: str,
    *,
    minimum: int = -(10**12),
    maximum: int = 10**12,
) -> int | None:
    if value is None:
        return None
    return _integer(value, label, minimum=minimum, maximum=maximum)


def _boolean(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise GameReviewError(f"{label} must be boolean")
    return value


def _string_array(value: object, label: str, maximum: int = 128) -> tuple[str, ...]:
    items = _array(value, label, maximum)
    return tuple(_text(item, f"{label} item", maximum=256) for item in items)


@dataclass(frozen=True, slots=True)
class GameReviewMove:
    ply: int
    move_number: int
    mover: str
    player_username: str
    san: str
    uci: str
    phase: str
    before_fen: str
    after_fen: str
    elapsed_move_ms: int | None
    elapsed_status: str
    decision_start_clock_ms: int | None
    clock_remaining_ms: int | None
    pressure_thresholds_met_ms: tuple[int, ...]
    piece: str
    capture: bool
    check: bool
    checkmate: bool
    castling: str | None
    selected_moment_indexes: tuple[int, ...]

    def to_mapping(self) -> dict[str, object]:
        return {
            "after_fen": self.after_fen,
            "before_fen": self.before_fen,
            "capture": self.capture,
            "castling": self.castling,
            "check": self.check,
            "checkmate": self.checkmate,
            "clock_remaining_ms": self.clock_remaining_ms,
            "decision_start_clock_ms": self.decision_start_clock_ms,
            "elapsed_move_ms": self.elapsed_move_ms,
            "elapsed_status": self.elapsed_status,
            "move_number": self.move_number,
            "mover": self.mover,
            "phase": self.phase,
            "piece": self.piece,
            "player_username": self.player_username,
            "ply": self.ply,
            "pressure_thresholds_met_ms": list(self.pressure_thresholds_met_ms),
            "san": self.san,
            "selected_moment_indexes": list(self.selected_moment_indexes),
            "uci": self.uci,
        }


@dataclass(frozen=True, slots=True)
class GameReviewTimingBucket:
    player_color: str
    phase: str
    decision_count: int
    elapsed_observed_count: int
    elapsed_missing_count: int
    observed_elapsed_sum_ms: int | None
    mean_observed_elapsed_ms: int | None
    maximum_observed_elapsed_ms: int | None

    def to_mapping(self) -> dict[str, object]:
        return {
            "decision_count": self.decision_count,
            "elapsed_missing_count": self.elapsed_missing_count,
            "elapsed_observed_count": self.elapsed_observed_count,
            "maximum_observed_elapsed_ms": self.maximum_observed_elapsed_ms,
            "mean_observed_elapsed_ms": self.mean_observed_elapsed_ms,
            "observed_elapsed_sum_ms": self.observed_elapsed_sum_ms,
            "phase": self.phase,
            "player_color": self.player_color,
        }


@dataclass(frozen=True, slots=True)
class GameReviewLongestMove:
    player_color: str
    player_username: str
    ply: int
    move_number: int
    san: str
    uci: str
    phase: str
    elapsed_move_ms: int

    def to_mapping(self) -> dict[str, object]:
        return {
            "elapsed_move_ms": self.elapsed_move_ms,
            "move_number": self.move_number,
            "phase": self.phase,
            "player_color": self.player_color,
            "player_username": self.player_username,
            "ply": self.ply,
            "san": self.san,
            "uci": self.uci,
        }


@dataclass(frozen=True, slots=True)
class GameReviewTiming:
    decision_count: int
    elapsed_observed_count: int
    elapsed_missing_count: int
    observed_elapsed_sum_ms: int | None
    by_player_and_phase: tuple[GameReviewTimingBucket, ...]
    longest_observed_by_player: tuple[GameReviewLongestMove, ...]

    def to_mapping(self) -> dict[str, object]:
        return {
            "by_player_and_phase": [
                item.to_mapping() for item in self.by_player_and_phase
            ],
            "clock_semantics": "server-accounted-not-cognitive-time",
            "decision_count": self.decision_count,
            "elapsed_missing_count": self.elapsed_missing_count,
            "elapsed_observed_count": self.elapsed_observed_count,
            "longest_observed_by_player": [
                item.to_mapping() for item in self.longest_observed_by_player
            ],
            "observed_elapsed_sum_ms": self.observed_elapsed_sum_ms,
        }


@dataclass(frozen=True, slots=True)
class GameReviewMoment:
    review_index: int
    ply: int
    move_number: int
    mover: str
    player_username: str
    phase: str
    played_san: str
    played_uci: str
    best_move_uci: str
    best_move_san: str | None
    status: str
    severity: str | None
    confidence: str
    centipawn_loss: int | None
    best_centipawns_mover: int | None
    played_centipawns_mover: int | None
    expectation_loss_millionths: int | None
    elapsed_move_ms: int | None
    title: str
    summary: str
    best_line_uci: tuple[str, ...]
    played_line_uci: tuple[str, ...]

    def to_mapping(self) -> dict[str, object]:
        return {
            "best_centipawns_mover": self.best_centipawns_mover,
            "best_line_uci": list(self.best_line_uci),
            "best_move_san": self.best_move_san,
            "best_move_uci": self.best_move_uci,
            "centipawn_loss": self.centipawn_loss,
            "confidence": self.confidence,
            "elapsed_move_ms": self.elapsed_move_ms,
            "expectation_loss_millionths": self.expectation_loss_millionths,
            "move_number": self.move_number,
            "mover": self.mover,
            "phase": self.phase,
            "played_centipawns_mover": self.played_centipawns_mover,
            "played_line_uci": list(self.played_line_uci),
            "played_san": self.played_san,
            "played_uci": self.played_uci,
            "player_username": self.player_username,
            "ply": self.ply,
            "review_index": self.review_index,
            "severity": self.severity,
            "status": self.status,
            "summary": self.summary,
            "title": self.title,
        }


@dataclass(frozen=True, slots=True)
class GameReview:
    source_report_id: str
    game: tuple[tuple[str, object], ...]
    opening: tuple[tuple[str, object], ...]
    outcome: tuple[tuple[str, object], ...]
    moves: tuple[GameReviewMove, ...]
    critical_moments: tuple[GameReviewMoment, ...]
    timing: GameReviewTiming

    def to_mapping(self) -> dict[str, object]:
        return {
            "claim_boundary": {
                "causal_or_intent_explanation": False,
                "complete_game_error_coverage": False,
                "display_projection_only": True,
                "engine_or_network_work_performed": False,
                "objective_chess_truth": False,
                "source_report_content_address_validated": True,
                "source_report_replay_reperformed": False,
                "unselected_moves_claimed_safe": False,
            },
            "critical_moments": [item.to_mapping() for item in self.critical_moments],
            "display_schema": GAME_REVIEW_DISPLAY_VERSION,
            "game": dict(self.game),
            "moves": [item.to_mapping() for item in self.moves],
            "opening": dict(self.opening),
            "outcome": dict(self.outcome),
            "source_report_id": self.source_report_id,
            "timing": self.timing.to_mapping(),
        }


def _centipawn_text(value: int | None) -> str | None:
    if value is None:
        return None
    sign = "-" if value < 0 else ""
    magnitude = abs(value)
    return f"{sign}{magnitude // 100}.{magnitude % 100:02d} pawns"


def _coach_text(
    *,
    status: str,
    player: str,
    played_san: str,
    best_label: str,
    centipawn_loss: int | None,
) -> tuple[str, str, str]:
    difference = _centipawn_text(centipawn_loss)
    comparison = (
        f" The engine comparison differed by {difference} from the mover's perspective."
        if difference is not None
        else ""
    )
    if status == "confirmed_severe_error":
        return (
            "Critical error",
            f"{player} played {played_san}; the engine strongly preferred {best_label}.{comparison}",
            "confirmed-under-engine-contract",
        )
    if status == "confirmed_missed_opportunity":
        return (
            "Missed opportunity",
            f"{player} played {played_san}, but {best_label} preserved the stronger engine line.{comparison}",
            "confirmed-under-engine-contract",
        )
    if status == "played_move_matches_best":
        return (
            "Engine's first choice",
            f"{played_san} matched the engine's first move at the configured search limits.",
            "played-matches-best",
        )
    if status == "ambiguous_engine_instability":
        return (
            "Unclear at this depth",
            f"The comparison around {played_san} was unstable across retained engine lines, so no firm mistake label is justified.",
            "ambiguous-engine-stability",
        )
    if status == "below_confirmation_threshold":
        return (
            "Small engine difference",
            f"The engine preferred {best_label} to {played_san}, but the difference did not reach the confirmation threshold.{comparison}",
            "below-policy-threshold",
        )
    return (
        "Selected engine moment",
        f"The selective engine policy retained {played_san} for review against {best_label}.{comparison}",
        "unclassified",
    )


def _best_move_san(
    moves: Sequence[GameReviewMove],
    *,
    source_game_id: str,
    ply: int,
    best_move_uci: str,
) -> str | None:
    played = moves[ply - 1]
    if played.uci == best_move_uci:
        return played.san
    candidate = [item.uci for item in moves[: ply - 1]] + [best_move_uci]
    if len(candidate) < 2:
        return None
    try:
        return replay_uci_notation(
            candidate,
            match_id=f"{source_game_id}:review-best:{ply}",
        )[-1].san
    except ChessNotationError as exc:
        raise GameReviewError(
            "selected best move is illegal in the retained mainline position"
        ) from exc


def _project_move(value: object, expected_ply: int) -> GameReviewMove:
    item = _object(value, "presentation move")
    if _integer(item.get("ply"), "move ply", minimum=1, maximum=700) != expected_ply:
        raise GameReviewError("presentation moves must have contiguous ply order")
    clock = _object(item.get("clock"), "move clock")
    mechanical = _object(item.get("mechanical"), "move mechanical facts")
    mover = _text(item.get("mover"), "move mover", maximum=8)
    if mover not in {"white", "black"}:
        raise GameReviewError("move mover must be white or black")
    pressure = tuple(
        _integer(value, "pressure threshold", minimum=0, maximum=86_400_000)
        for value in _array(
            clock.get("pressure_thresholds_met_ms"),
            "pressure thresholds",
            16,
        )
    )
    return GameReviewMove(
        ply=expected_ply,
        move_number=_integer(item.get("move_number"), "move number", minimum=1, maximum=350),
        mover=mover,
        player_username=_text(item.get("player_username"), "move player", maximum=256),
        san=_text(item.get("san"), "move SAN", maximum=32),
        uci=_text(item.get("uci"), "move UCI", maximum=5),
        phase=_text(item.get("phase"), "move phase", maximum=32),
        before_fen=_text(item.get("before_fen"), "before FEN", maximum=256),
        after_fen=_text(item.get("after_fen"), "after FEN", maximum=256),
        elapsed_move_ms=_optional_integer(
            clock.get("elapsed_move_ms"), "elapsed move", minimum=0, maximum=86_400_000
        ),
        elapsed_status=_text(clock.get("elapsed_status"), "elapsed status", maximum=128),
        decision_start_clock_ms=_optional_integer(
            clock.get("decision_start_clock_ms"),
            "decision start clock",
            minimum=0,
            maximum=86_400_000,
        ),
        clock_remaining_ms=_optional_integer(
            clock.get("clock_remaining_ms"),
            "clock remaining",
            minimum=0,
            maximum=86_400_000,
        ),
        pressure_thresholds_met_ms=pressure,
        piece=_text(mechanical.get("piece"), "moving piece", maximum=16),
        capture=_boolean(mechanical.get("capture"), "capture"),
        check=_boolean(mechanical.get("check"), "check"),
        checkmate=_boolean(mechanical.get("checkmate"), "checkmate"),
        castling=_optional_text(mechanical.get("castling"), "castling", maximum=16),
        selected_moment_indexes=(),
    )


def _timing_summary(moves: Sequence[GameReviewMove]) -> GameReviewTiming:
    groups: dict[tuple[str, str], list[GameReviewMove]] = defaultdict(list)
    for move in moves:
        groups[(move.mover, move.phase)].append(move)
    color_order = {"white": 0, "black": 1}
    phase_order = {"opening": 0, "middlegame": 1, "endgame": 2}
    buckets: list[GameReviewTimingBucket] = []
    for (color, phase), grouped in sorted(
        groups.items(),
        key=lambda item: (
            color_order.get(item[0][0], 99),
            phase_order.get(item[0][1], 99),
            item[0],
        ),
    ):
        observed = [
            item.elapsed_move_ms
            for item in grouped
            if item.elapsed_move_ms is not None
        ]
        total = sum(observed) if observed else None
        buckets.append(
            GameReviewTimingBucket(
                player_color=color,
                phase=phase,
                decision_count=len(grouped),
                elapsed_observed_count=len(observed),
                elapsed_missing_count=len(grouped) - len(observed),
                observed_elapsed_sum_ms=total,
                mean_observed_elapsed_ms=(
                    (total + len(observed) // 2) // len(observed)
                    if total is not None
                    else None
                ),
                maximum_observed_elapsed_ms=max(observed) if observed else None,
            )
        )
    longest: list[GameReviewLongestMove] = []
    for color in ("white", "black"):
        observed_moves = [
            item
            for item in moves
            if item.mover == color and item.elapsed_move_ms is not None
        ]
        if not observed_moves:
            continue
        selected = min(
            observed_moves,
            key=lambda item: (-int(item.elapsed_move_ms), item.ply),
        )
        longest.append(
            GameReviewLongestMove(
                player_color=color,
                player_username=selected.player_username,
                ply=selected.ply,
                move_number=selected.move_number,
                san=selected.san,
                uci=selected.uci,
                phase=selected.phase,
                elapsed_move_ms=int(selected.elapsed_move_ms),
            )
        )
    observed_values = [
        item.elapsed_move_ms for item in moves if item.elapsed_move_ms is not None
    ]
    return GameReviewTiming(
        decision_count=len(moves),
        elapsed_observed_count=len(observed_values),
        elapsed_missing_count=len(moves) - len(observed_values),
        observed_elapsed_sum_ms=(sum(observed_values) if observed_values else None),
        by_player_and_phase=tuple(buckets),
        longest_observed_by_player=tuple(longest),
    )


def _line_uci(value: object, label: str) -> tuple[str, ...]:
    if value is None:
        return ()
    line = _object(value, label)
    observation = _object(line.get("engine_observation"), f"{label} observation")
    return _string_array(observation.get("pv_uci"), f"{label} PV", maximum=64)


def _project_moment(
    value: object,
    *,
    review_index: int,
    moves: Sequence[GameReviewMove],
    source_game_id: str,
) -> tuple[GameReviewMoment, str, str]:
    item = _object(value, "selected moment")
    source_move = _object(item.get("source_move"), "selected source move")
    assessment = _object(item.get("assessment"), "selected assessment")
    occurrence = _object(item.get("occurrence"), "selected occurrence")
    ply = _integer(source_move.get("ply"), "selected ply", minimum=1, maximum=len(moves))
    move = moves[ply - 1]
    if not (
        source_move.get("uci") == move.uci
        and source_move.get("san") == move.san
        and source_move.get("mover") == move.mover
        and source_move.get("phase") == move.phase
        and source_move.get("before_fen") == move.before_fen
        and source_move.get("after_fen") == move.after_fen
        and assessment.get("ply") == ply
        and assessment.get("played_move_uci") == move.uci
        and occurrence.get("ply") == ply
        and occurrence.get("played_move_uci") == move.uci
    ):
        raise GameReviewError("selected moment differs from its retained source move")
    occurrence_id = _text(occurrence.get("occurrence_id"), "occurrence ID", maximum=256)
    assessment_id = _text(assessment.get("assessment_id"), "assessment ID", maximum=256)
    if (
        occurrence_id
        not in _string_array(
            source_move.get("selected_occurrence_ids"),
            "selected occurrence IDs",
        )
        or assessment_id
        not in _string_array(
            source_move.get("selected_assessment_ids"),
            "selected assessment IDs",
        )
    ):
        raise GameReviewError("selected moment is not attached to its source move")
    best_uci = _text(assessment.get("best_move_uci"), "best move UCI", maximum=5)
    best_san = _best_move_san(
        moves,
        source_game_id=source_game_id,
        ply=ply,
        best_move_uci=best_uci,
    )
    status = _text(assessment.get("status"), "assessment status", maximum=128)
    centipawn_loss = _optional_integer(
        assessment.get("centipawn_loss"),
        "centipawn loss",
        minimum=0,
        maximum=1_000_000,
    )
    title, summary, confidence = _coach_text(
        status=status,
        player=move.player_username,
        played_san=move.san,
        best_label=best_san or best_uci,
        centipawn_loss=centipawn_loss,
    )
    lines = _object(item.get("engine_lines"), "selected engine lines")
    alternatives = _array(lines.get("alternatives"), "alternative lines", 16)
    best_observation_id = _text(
        assessment.get("best_observation_id"),
        "best observation ID",
        maximum=256,
    )
    best_line: tuple[str, ...] = ()
    for alternative in alternatives:
        candidate = _object(alternative, "alternative line")
        observation = _object(
            candidate.get("engine_observation"), "alternative observation"
        )
        if observation.get("observation_id") == best_observation_id:
            best_line = _string_array(
                observation.get("pv_uci"), "best line PV", maximum=64
            )
            break
    if not best_line:
        raise GameReviewError("selected moment cannot resolve its best engine line")
    return (
        GameReviewMoment(
            review_index=review_index,
            ply=ply,
            move_number=move.move_number,
            mover=move.mover,
            player_username=move.player_username,
            phase=move.phase,
            played_san=move.san,
            played_uci=move.uci,
            best_move_uci=best_uci,
            best_move_san=best_san,
            status=status,
            severity=_optional_text(assessment.get("severity"), "severity", maximum=32),
            confidence=confidence,
            centipawn_loss=centipawn_loss,
            best_centipawns_mover=_optional_integer(
                assessment.get("best_centipawns_mover"),
                "best centipawns",
                minimum=-1_000_000,
                maximum=1_000_000,
            ),
            played_centipawns_mover=_optional_integer(
                assessment.get("played_centipawns_mover"),
                "played centipawns",
                minimum=-1_000_000,
                maximum=1_000_000,
            ),
            expectation_loss_millionths=_optional_integer(
                assessment.get("wdl_loss_millionths"),
                "expectation loss",
                minimum=0,
                maximum=1_000_000,
            ),
            elapsed_move_ms=move.elapsed_move_ms,
            title=title,
            summary=summary,
            best_line_uci=best_line,
            played_line_uci=_line_uci(lines.get("played_move"), "played line"),
        ),
        occurrence_id,
        assessment_id,
    )


def _outcome_mapping(
    game: Mapping[str, object], outcome_audit: Mapping[str, object]
) -> tuple[tuple[str, object], ...]:
    white = _object(game.get("white"), "white player")
    black = _object(game.get("black"), "black player")
    result = _text(game.get("result"), "game result", maximum=16)
    if result == "1-0":
        winner = _text(white.get("username"), "white username", maximum=256)
    elif result == "0-1":
        winner = _text(black.get("username"), "black username", maximum=256)
    elif result == "1/2-1/2":
        winner = None
    else:
        raise GameReviewError("game result is unsupported")
    termination = _object(
        outcome_audit.get("termination_observation"), "termination observation"
    )
    termination_status = _text(
        termination.get("status"), "termination status", maximum=64
    )
    claim = _optional_text(
        termination.get("claim_text"), "termination claim", maximum=256
    )
    if termination_status == "observed_checkmate" and winner is not None:
        summary = f"{winner} won by observed checkmate."
    elif winner is None:
        summary = "The game ended in a draw."
    elif claim is not None:
        summary = f"{winner} won; the source termination claim is {claim}."
    else:
        summary = f"{winner} won; the exact termination mechanism is unavailable."
    return (
        ("result", result),
        ("winner_username", winner),
        ("termination_status", termination_status),
        ("termination_claim", claim),
        ("summary", summary),
    )


def build_game_review_from_report_mapping(
    report: Mapping[str, object],
) -> GameReview:
    """Project one decoded Report v2 mapping without engine, network, or writes."""

    if type(report) is not dict:
        raise GameReviewError("report must be a plain JSON object")
    report_id = _text(report.get("report_id"), "report ID", maximum=256)
    if report.get("contract_version") != SELECTIVE_GAME_ANALYSIS_REPORT_VERSION:
        raise GameReviewError("report contract version is unsupported")
    content = {key: value for key, value in report.items() if key != "report_id"}
    if report_id != semantic_id(SELECTIVE_GAME_ANALYSIS_REPORT_VERSION, content):
        raise GameReviewError("report content address does not match its payload")
    context = _object(report.get("presentation_context"), "presentation context")
    if context.get("contract_version") != SELECTIVE_GAME_PRESENTATION_VERSION:
        raise GameReviewError("presentation contract version is unsupported")
    game = _object(context.get("game"), "game")
    source_game_id = _text(game.get("source_game_id"), "source game ID", maximum=256)
    raw_moves = _array(context.get("moves"), "presentation moves", MAX_GAME_REVIEW_MOVES)
    if not raw_moves:
        raise GameReviewError("game review requires at least one move")
    moves = tuple(
        _project_move(item, expected_ply)
        for expected_ply, item in enumerate(raw_moves, start=1)
    )
    raw_moments = _array(
        report.get("selected_moments"),
        "selected moments",
        MAX_GAME_REVIEW_MOMENTS,
    )
    if not raw_moments:
        raise GameReviewError("game review requires at least one selected moment")
    moments: list[GameReviewMoment] = []
    occurrences: set[str] = set()
    assessments: set[str] = set()
    indexes_by_ply: dict[int, list[int]] = defaultdict(list)
    for review_index, item in enumerate(raw_moments, start=1):
        moment, occurrence_id, assessment_id = _project_moment(
            item,
            review_index=review_index,
            moves=moves,
            source_game_id=source_game_id,
        )
        if occurrence_id in occurrences:
            raise GameReviewError("selected occurrence is duplicated")
        occurrences.add(occurrence_id)
        assessments.add(assessment_id)
        moments.append(moment)
        indexes_by_ply[moment.ply].append(review_index)
    attached_occurrences: set[str] = set()
    for item in raw_moves:
        mapped = _object(item, "presentation move")
        attached_occurrences.update(
            _string_array(
                mapped.get("selected_occurrence_ids"),
                "move selected occurrence IDs",
            )
        )
    if attached_occurrences != occurrences:
        raise GameReviewError("selected occurrence coverage differs from move attachments")
    moves = tuple(
        GameReviewMove(
            **{
                field_name: getattr(move, field_name)
                for field_name in GameReviewMove.__dataclass_fields__
                if field_name != "selected_moment_indexes"
            },
            selected_moment_indexes=tuple(indexes_by_ply.get(move.ply, ())),
        )
        for move in moves
    )
    audit = _object(report.get("audit"), "report audit")
    if (
        _integer(
            audit.get("selected_occurrence_count"),
            "selected occurrence count",
            minimum=1,
            maximum=MAX_GAME_REVIEW_MOMENTS,
        )
        != len(moments)
        or _integer(
            audit.get("unselected_mainline_move_count"),
            "unselected move count",
            minimum=0,
            maximum=MAX_GAME_REVIEW_MOVES,
        )
        != sum(not item.selected_moment_indexes for item in moves)
    ):
        raise GameReviewError("report audit does not conserve projected review rows")

    opening = _object(context.get("opening"), "opening")
    first_outside = _optional_integer(
        opening.get("first_ply_after_deepest_exact_match"),
        "first ply after opening",
        minimum=1,
        maximum=len(moves),
    )
    opening_projection: tuple[tuple[str, object], ...] = (
        ("eco", _optional_text(opening.get("eco"), "opening ECO", maximum=16)),
        ("name", _optional_text(opening.get("name"), "opening name", maximum=256)),
        ("status", _text(opening.get("status"), "opening status", maximum=64)),
        (
            "deepest_exact_match_position_index",
            _optional_integer(
                opening.get("deepest_exact_match_position_index"),
                "opening position index",
                minimum=0,
                maximum=len(moves),
            ),
        ),
        ("first_ply_after_book", first_outside),
        (
            "first_move_after_book_san",
            moves[first_outside - 1].san if first_outside is not None else None,
        ),
    )
    white = _object(game.get("white"), "white player")
    black = _object(game.get("black"), "black player")
    game_projection: tuple[tuple[str, object], ...] = (
        ("source_game_id", source_game_id),
        ("canonical_game_url", _text(game.get("canonical_game_url"), "game URL", maximum=2_048)),
        ("start_time_utc", _text(game.get("start_time_utc"), "start time", maximum=64)),
        ("end_time_utc", _text(game.get("end_time_utc"), "end time", maximum=64)),
        ("white_username", _text(white.get("username"), "white username", maximum=256)),
        ("black_username", _text(black.get("username"), "black username", maximum=256)),
        (
            "white_postgame_rating_observed",
            _optional_integer(
                white.get("postgame_rating_observed"),
                "white postgame rating",
                minimum=0,
                maximum=100_000,
            ),
        ),
        (
            "black_postgame_rating_observed",
            _optional_integer(
                black.get("postgame_rating_observed"),
                "black postgame rating",
                minimum=0,
                maximum=100_000,
            ),
        ),
        ("rated", _boolean(game.get("rated"), "rated")),
        ("rules", _text(game.get("rules"), "rules", maximum=64)),
        ("time_class", _text(game.get("time_class"), "time class", maximum=64)),
        ("time_control", _text(game.get("time_control"), "time control", maximum=64)),
        ("move_count", len(moves)),
        ("selected_moment_count", len(moments)),
    )
    outcome_audit = _object(context.get("outcome_audit"), "outcome audit")
    return GameReview(
        source_report_id=report_id,
        game=game_projection,
        opening=opening_projection,
        outcome=_outcome_mapping(game, outcome_audit),
        moves=moves,
        critical_moments=tuple(moments),
        timing=_timing_summary(moves),
    )


def build_game_review(report: SelectiveGameAnalysisReport) -> GameReview:
    """Project one typed report after its ordinary complete source replay."""

    if type(report) is not SelectiveGameAnalysisReport:
        raise GameReviewError("report must be SelectiveGameAnalysisReport")
    return build_game_review_from_report_mapping(report.to_mapping())


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    output: dict[str, object] = {}
    for key, value in pairs:
        if key in output:
            raise ValueError("duplicate JSON key")
        output[key] = value
    return output


def _reject_constant(value: str) -> object:
    raise ValueError(f"non-finite JSON value: {value}")


def load_game_review_from_report_file(path: str | Path) -> GameReview:
    """Read one existing canonical report file and project it without writes."""

    if not isinstance(path, (str, Path)):
        raise GameReviewError("report path must be text or Path")
    report_path = Path(path).expanduser()
    try:
        metadata = report_path.lstat()
    except OSError as exc:
        raise GameReviewError(f"report file is unavailable: {exc}") from exc
    if not stat.S_ISREG(metadata.st_mode) or report_path.is_symlink():
        raise GameReviewError("report path must be a direct regular file")
    if not 0 < metadata.st_size <= MAX_SELECTIVE_GAME_ANALYSIS_REPORT_BYTES:
        raise GameReviewError("report file is empty or oversized")
    try:
        raw = report_path.read_bytes()
        parsed = json.loads(
            raw,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise GameReviewError(f"report JSON is unreadable: {exc}") from exc
    if len(raw) != metadata.st_size or type(parsed) is not dict:
        raise GameReviewError("report file changed during read or is not an object")
    return build_game_review_from_report_mapping(parsed)


__all__ = [
    "GAME_REVIEW_DISPLAY_VERSION",
    "GameReview",
    "GameReviewError",
    "GameReviewLongestMove",
    "GameReviewMoment",
    "GameReviewMove",
    "GameReviewTiming",
    "GameReviewTimingBucket",
    "build_game_review",
    "build_game_review_from_report_mapping",
    "load_game_review_from_report_file",
]
