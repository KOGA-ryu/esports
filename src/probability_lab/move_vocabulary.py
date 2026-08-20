"""Versioned, deterministic vocabulary for retrospective chess move evidence.

This module is deliberately downstream of :mod:`probability_lab.performance`.
It does not run an engine, parse PGN, or reinterpret centipawn scores.  It
adapts a complete ``PerformanceGameAnalysis`` into immutable raw facts and
versioned labels from the mover's perspective.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
import re
from typing import Sequence

from probability_lab.canonical import semantic_id
from probability_lab.domain import require_nonempty, require_utc, utc_text
from probability_lab.performance import (
    PERFORMANCE_ADAPTER_VERSION,
    PERFORMANCE_CONTRACT_VERSION,
    PerformanceEngineContract,
    PerformanceEvidenceError,
    PerformanceGameAnalysis,
    PerformanceMoveTransition,
    PerformancePosition,
    derive_performance_game,
    performance_game_fingerprint,
)


MOVE_VOCABULARY_CONTRACT_VERSION = "chess-move-analysis-vocabulary-v1"
MOVE_VOCABULARY_ADAPTER_VERSION = "performance-game-to-move-vocabulary-v1"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$", re.ASCII)


class MoveVocabularyError(PerformanceEvidenceError):
    """A raw move fact or deterministic vocabulary label is inconsistent."""


class MoveSeverity(str, Enum):
    NONE = "none"
    INACCURACY = "inaccuracy"
    MISTAKE = "mistake"
    SEVERE = "severe"


class MoveFactKind(str, Enum):
    ADVANTAGE_CONVERSION = "advantage_conversion"
    RECOVERY = "recovery"
    PUNISHMENT = "punishment"


class MoveFactStatus(str, Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    NOT_APPLICABLE = "not_applicable"
    MISSING = "missing"


class MissingValueReason(str, Enum):
    """Closed vocabulary for nulls; null never means numeric zero."""

    NON_CENTIPAWN_TRANSITION = "non_centipawn_transition"
    SOURCE_FACT_UNAVAILABLE = "source_fact_unavailable"


def _bounded_millionths(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 1_000_000:
        raise MoveVocabularyError(f"{field_name} must be an integer in [0, 1000000]")
    return value


@dataclass(frozen=True, slots=True)
class MoveVocabularyParameters:
    """Frozen parameters for labels and player-game opportunity facts.

    The default error bands reuse the existing performance thresholds.  A new
    parameter set receives a new ``vocabulary_id``; old facts are never
    relabelled in place.
    """

    inaccuracy_loss_millionths: int = 25_000
    mistake_loss_millionths: int = 50_000
    severe_loss_millionths: int = 100_000
    first_error_loss_millionths: int = 100_000
    winning_expectation_millionths: int = 750_000
    losing_expectation_millionths: int = 250_000
    recovered_expectation_millionths: int = 500_000
    punishment_error_loss_millionths: int = 100_000
    contract_version: str = MOVE_VOCABULARY_CONTRACT_VERSION
    adapter_version: str = MOVE_VOCABULARY_ADAPTER_VERSION

    def __post_init__(self) -> None:
        for value, name in (
            (self.inaccuracy_loss_millionths, "inaccuracy_loss_millionths"),
            (self.mistake_loss_millionths, "mistake_loss_millionths"),
            (self.severe_loss_millionths, "severe_loss_millionths"),
            (self.first_error_loss_millionths, "first_error_loss_millionths"),
            (self.winning_expectation_millionths, "winning_expectation_millionths"),
            (self.losing_expectation_millionths, "losing_expectation_millionths"),
            (self.recovered_expectation_millionths, "recovered_expectation_millionths"),
            (
                self.punishment_error_loss_millionths,
                "punishment_error_loss_millionths",
            ),
        ):
            _bounded_millionths(value, name)
        if not (
            0
            < self.inaccuracy_loss_millionths
            < self.mistake_loss_millionths
            < self.severe_loss_millionths
            <= 1_000_000
        ):
            raise MoveVocabularyError("severity thresholds must be strictly increasing")
        if self.first_error_loss_millionths < self.inaccuracy_loss_millionths:
            raise MoveVocabularyError("first-error threshold is below the error vocabulary")
        if self.punishment_error_loss_millionths < self.inaccuracy_loss_millionths:
            raise MoveVocabularyError("punishment threshold is below the error vocabulary")
        if (
            self.losing_expectation_millionths
            + self.winning_expectation_millionths
            != 1_000_000
        ):
            raise MoveVocabularyError("winning and losing thresholds must be symmetric")
        if not (
            self.losing_expectation_millionths
            < self.recovered_expectation_millionths
            < self.winning_expectation_millionths
        ):
            raise MoveVocabularyError("recovery threshold must lie between losing and winning")
        if self.contract_version != MOVE_VOCABULARY_CONTRACT_VERSION:
            raise MoveVocabularyError("unsupported move-vocabulary contract version")
        if self.adapter_version != MOVE_VOCABULARY_ADAPTER_VERSION:
            raise MoveVocabularyError("unsupported move-vocabulary adapter version")

    def identity_payload(self) -> dict[str, object]:
        return {
            "adapter_version": self.adapter_version,
            "contract_version": self.contract_version,
            "first_error_loss_millionths": self.first_error_loss_millionths,
            "inaccuracy_loss_millionths": self.inaccuracy_loss_millionths,
            "losing_expectation_millionths": self.losing_expectation_millionths,
            "mistake_loss_millionths": self.mistake_loss_millionths,
            "punishment_error_loss_millionths": (
                self.punishment_error_loss_millionths
            ),
            "recovered_expectation_millionths": (
                self.recovered_expectation_millionths
            ),
            "severe_loss_millionths": self.severe_loss_millionths,
            "winning_expectation_millionths": self.winning_expectation_millionths,
        }

    @property
    def vocabulary_id(self) -> str:
        return semantic_id("move-vocabulary-v1", self.identity_payload())


DEFAULT_MOVE_VOCABULARY = MoveVocabularyParameters()


def classify_severity(
    wdl_loss_millionths: int,
    parameters: MoveVocabularyParameters = DEFAULT_MOVE_VOCABULARY,
) -> MoveSeverity:
    """Classify a non-negative mover-perspective WDL expectation loss."""

    loss = _bounded_millionths(wdl_loss_millionths, "wdl_loss_millionths")
    if loss >= parameters.severe_loss_millionths:
        return MoveSeverity.SEVERE
    if loss >= parameters.mistake_loss_millionths:
        return MoveSeverity.MISTAKE
    if loss >= parameters.inaccuracy_loss_millionths:
        return MoveSeverity.INACCURACY
    return MoveSeverity.NONE


def _position_payload(position: "MovePositionFact") -> dict[str, object]:
    return {
        "best_move_uci": position.best_move_uci,
        "centipawns_white": position.centipawns_white,
        "depth": position.depth,
        "fen": position.fen,
        "mate_for_white": position.mate_for_white,
        "nodes": position.nodes,
        "position_index": position.position_index,
        "pv_uci": position.pv_uci,
        "score_kind": position.score_kind,
        "selective_depth": position.selective_depth,
        "side_to_move": position.side_to_move,
        "source_game_id": position.source_game_id,
        "terminal": position.terminal,
        "wdl_white": list(position.wdl_white),
    }


@dataclass(frozen=True, slots=True)
class MovePositionFact:
    source_game_id: str
    position_index: int
    fen: str
    side_to_move: str
    score_kind: str
    centipawns_white: int | None
    mate_for_white: int | None
    wdl_white: tuple[int, int, int]
    best_move_uci: str | None
    depth: int
    selective_depth: int
    nodes: int
    pv_uci: str
    terminal: bool

    def __post_init__(self) -> None:
        if (
            isinstance(self.position_index, bool)
            or not isinstance(self.position_index, int)
            or self.position_index < 0
        ):
            raise MoveVocabularyError("position_index must be a non-negative integer")
        for value, name in (
            (self.centipawns_white, "centipawns_white"),
            (self.mate_for_white, "mate_for_white"),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int)
            ):
                raise MoveVocabularyError(f"{name} must be null or an exact integer")
        if not isinstance(self.wdl_white, tuple) or len(self.wdl_white) != 3 or any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in self.wdl_white
        ):
            raise MoveVocabularyError("position WDL values must be exact integers")
        for value, name in (
            (self.depth, "depth"),
            (self.selective_depth, "selective_depth"),
            (self.nodes, "nodes"),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise MoveVocabularyError(f"{name} must be an exact integer")
        if not isinstance(self.terminal, bool):
            raise MoveVocabularyError("terminal must be boolean")
        # Reuse the strict upstream type as the single validation authority.
        PerformancePosition(
            source_game_id=self.source_game_id,
            position_index=self.position_index,
            fen=self.fen,
            side_to_move=self.side_to_move,
            score_kind=self.score_kind,
            centipawns_white=self.centipawns_white,
            mate_for_white=self.mate_for_white,
            wdl_white=self.wdl_white,
            best_move_uci=self.best_move_uci,
            depth=self.depth,
            selective_depth=self.selective_depth,
            nodes=self.nodes,
            pv_uci=self.pv_uci,
            terminal=self.terminal,
        )

    @classmethod
    def from_performance(cls, value: PerformancePosition) -> "MovePositionFact":
        return cls(
            source_game_id=value.source_game_id,
            position_index=value.position_index,
            fen=value.fen,
            side_to_move=value.side_to_move,
            score_kind=value.score_kind,
            centipawns_white=value.centipawns_white,
            mate_for_white=value.mate_for_white,
            wdl_white=value.wdl_white,
            best_move_uci=value.best_move_uci,
            depth=value.depth,
            selective_depth=value.selective_depth,
            nodes=value.nodes,
            pv_uci=value.pv_uci,
            terminal=value.terminal,
        )

    @property
    def position_fact_id(self) -> str:
        return semantic_id("move-position-fact-v1", _position_payload(self))

    def expectation_for(self, color: str) -> int:
        if color not in {"white", "black"}:
            raise MoveVocabularyError("expectation color must be white or black")
        white_win, draw, white_loss = self.wdl_white
        wins = white_win if color == "white" else white_loss
        return (2 * wins + draw) * 500


@dataclass(frozen=True, slots=True)
class MoveRawFact:
    source_game_id: str
    ply: int
    move_number: int
    played_move_uci: str
    mover: str
    player_username: str
    opponent_username: str
    before_position_fact_id: str
    after_position_fact_id: str
    expected_before_millionths: int
    expected_after_millionths: int
    wdl_loss_millionths: int
    centipawn_loss: int | None
    centipawn_loss_missing_reason: MissingValueReason | None
    missed_winning_advantage: bool
    missed_forced_mate: bool

    def __post_init__(self) -> None:
        for value, name in (
            (self.source_game_id, "source_game_id"),
            (self.played_move_uci, "played_move_uci"),
            (self.player_username, "player_username"),
            (self.opponent_username, "opponent_username"),
            (self.before_position_fact_id, "before_position_fact_id"),
            (self.after_position_fact_id, "after_position_fact_id"),
        ):
            require_nonempty(value, name)
        if self.mover not in {"white", "black"}:
            raise MoveVocabularyError("raw move mover must be white or black")
        if self.player_username.casefold() == self.opponent_username.casefold():
            raise MoveVocabularyError("raw move player and opponent must differ")
        if (
            isinstance(self.ply, bool)
            or not isinstance(self.ply, int)
            or self.ply < 1
        ):
            raise MoveVocabularyError("raw move ply must be a positive integer")
        if (
            isinstance(self.move_number, bool)
            or not isinstance(self.move_number, int)
            or self.move_number != (self.ply + 1) // 2
        ):
            raise MoveVocabularyError("raw move number does not match ply")
        for value, name in (
            (self.expected_before_millionths, "expected_before_millionths"),
            (self.expected_after_millionths, "expected_after_millionths"),
            (self.wdl_loss_millionths, "wdl_loss_millionths"),
        ):
            _bounded_millionths(value, name)
        if self.wdl_loss_millionths != max(
            0, self.expected_before_millionths - self.expected_after_millionths
        ):
            raise MoveVocabularyError("raw WDL loss is not the mover-perspective drop")
        if self.centipawn_loss is None:
            if self.centipawn_loss_missing_reason is not MissingValueReason.NON_CENTIPAWN_TRANSITION:
                raise MoveVocabularyError("missing centipawn loss requires an explicit reason")
        else:
            if (
                isinstance(self.centipawn_loss, bool)
                or not isinstance(self.centipawn_loss, int)
                or self.centipawn_loss < 0
            ):
                raise MoveVocabularyError("centipawn loss must be non-negative")
            if self.centipawn_loss_missing_reason is not None:
                raise MoveVocabularyError("present centipawn loss cannot have a missing reason")
        if not isinstance(self.missed_winning_advantage, bool) or not isinstance(
            self.missed_forced_mate, bool
        ):
            raise MoveVocabularyError("missed-opportunity facts must be boolean")
        # This reuses the upstream transition authority for the UCI token,
        # mover, player-perspective loss, centipawn nullability, and flags.
        PerformanceMoveTransition(
            source_game_id=self.source_game_id,
            ply=self.ply,
            played_move_uci=self.played_move_uci,
            mover=self.mover,
            expected_before_millionths=self.expected_before_millionths,
            expected_after_millionths=self.expected_after_millionths,
            wdl_loss_millionths=self.wdl_loss_millionths,
            centipawn_loss=self.centipawn_loss,
            missed_winning_advantage=self.missed_winning_advantage,
            missed_forced_mate=self.missed_forced_mate,
        )

    @property
    def move_fact_id(self) -> str:
        return semantic_id(
            "move-raw-fact-v1",
            {
                "after_position_fact_id": self.after_position_fact_id,
                "before_position_fact_id": self.before_position_fact_id,
                "centipawn_loss": self.centipawn_loss,
                "centipawn_loss_missing_reason": (
                    self.centipawn_loss_missing_reason.value
                    if self.centipawn_loss_missing_reason
                    else None
                ),
                "expected_after_millionths": self.expected_after_millionths,
                "expected_before_millionths": self.expected_before_millionths,
                "missed_forced_mate": self.missed_forced_mate,
                "missed_winning_advantage": self.missed_winning_advantage,
                "move_number": self.move_number,
                "mover": self.mover,
                "opponent_username": self.opponent_username,
                "played_move_uci": self.played_move_uci,
                "player_username": self.player_username,
                "ply": self.ply,
                "source_game_id": self.source_game_id,
                "wdl_loss_millionths": self.wdl_loss_millionths,
            },
        )


@dataclass(frozen=True, slots=True)
class MoveLabel:
    move_fact_id: str
    source_game_id: str
    ply: int
    player_color: str
    severity: MoveSeverity
    first_error_eligible: bool
    played_engine_best_move: bool
    vocabulary_id: str

    def __post_init__(self) -> None:
        for value, name in (
            (self.move_fact_id, "move_fact_id"),
            (self.source_game_id, "source_game_id"),
            (self.vocabulary_id, "vocabulary_id"),
        ):
            require_nonempty(value, name)
        if (
            isinstance(self.ply, bool)
            or not isinstance(self.ply, int)
            or self.ply < 1
            or self.player_color not in {"white", "black"}
        ):
            raise MoveVocabularyError("move label identity is invalid")
        if not isinstance(self.severity, MoveSeverity):
            raise MoveVocabularyError("move label severity is invalid")
        if not isinstance(self.first_error_eligible, bool) or not isinstance(
            self.played_engine_best_move, bool
        ):
            raise MoveVocabularyError("move label flags must be boolean")

    @property
    def label_id(self) -> str:
        return semantic_id(
            "move-derived-label-v1",
            {
                "first_error_eligible": self.first_error_eligible,
                "move_fact_id": self.move_fact_id,
                "played_engine_best_move": self.played_engine_best_move,
                "player_color": self.player_color,
                "ply": self.ply,
                "severity": self.severity.value,
                "source_game_id": self.source_game_id,
                "vocabulary_id": self.vocabulary_id,
            },
        )


@dataclass(frozen=True, slots=True)
class PlayerGameFact:
    source_game_id: str
    player_color: str
    player_username: str
    opponent_username: str
    fact_kind: MoveFactKind
    status: MoveFactStatus
    trigger_position_index: int | None
    resolution_position_index: int | None
    trigger_expectation_millionths: int | None
    missing_reason: MissingValueReason | None
    vocabulary_id: str

    def __post_init__(self) -> None:
        for value, name in (
            (self.source_game_id, "source_game_id"),
            (self.player_username, "player_username"),
            (self.opponent_username, "opponent_username"),
            (self.vocabulary_id, "vocabulary_id"),
        ):
            require_nonempty(value, name)
        if self.player_color not in {"white", "black"}:
            raise MoveVocabularyError("player-game fact color is invalid")
        if self.player_username.casefold() == self.opponent_username.casefold():
            raise MoveVocabularyError("player-game fact players must differ")
        if not isinstance(self.fact_kind, MoveFactKind) or not isinstance(
            self.status, MoveFactStatus
        ):
            raise MoveVocabularyError("player-game fact vocabulary is invalid")
        for value, name in (
            (self.trigger_position_index, "trigger_position_index"),
            (self.resolution_position_index, "resolution_position_index"),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise MoveVocabularyError(f"{name} must be null or non-negative")
        if self.trigger_expectation_millionths is not None:
            _bounded_millionths(
                self.trigger_expectation_millionths,
                "trigger_expectation_millionths",
            )
        if self.status in {MoveFactStatus.SUCCESS, MoveFactStatus.FAILURE}:
            if (
                self.trigger_position_index is None
                or self.resolution_position_index is None
                or self.trigger_expectation_millionths is None
                or self.missing_reason is not None
            ):
                raise MoveVocabularyError("resolved fact requires trigger and resolution")
        elif self.status is MoveFactStatus.NOT_APPLICABLE:
            if any(
                value is not None
                for value in (
                    self.trigger_position_index,
                    self.resolution_position_index,
                    self.trigger_expectation_millionths,
                    self.missing_reason,
                )
            ):
                raise MoveVocabularyError("not-applicable fact cannot contain fake values")
        elif self.status is MoveFactStatus.MISSING:
            if self.missing_reason is None or any(
                value is not None
                for value in (
                    self.trigger_position_index,
                    self.resolution_position_index,
                    self.trigger_expectation_millionths,
                )
            ):
                raise MoveVocabularyError("missing fact requires only a missing reason")

    @property
    def fact_id(self) -> str:
        return semantic_id(
            "player-game-move-fact-v1",
            {
                "fact_kind": self.fact_kind.value,
                "missing_reason": self.missing_reason.value if self.missing_reason else None,
                "opponent_username": self.opponent_username,
                "player_color": self.player_color,
                "player_username": self.player_username,
                "resolution_position_index": self.resolution_position_index,
                "source_game_id": self.source_game_id,
                "status": self.status.value,
                "trigger_expectation_millionths": self.trigger_expectation_millionths,
                "trigger_position_index": self.trigger_position_index,
                "vocabulary_id": self.vocabulary_id,
            },
        )


def _player_won(result: str, color: str) -> bool:
    return (result == "1-0" and color == "white") or (
        result == "0-1" and color == "black"
    )


def _derived_labels(
    positions: Sequence[MovePositionFact],
    moves: Sequence[MoveRawFact],
    parameters: MoveVocabularyParameters,
) -> tuple[MoveLabel, ...]:
    first_seen = {"white": False, "black": False}
    output: list[MoveLabel] = []
    for move in moves:
        crosses = move.wdl_loss_millionths >= parameters.first_error_loss_millionths
        first = crosses and not first_seen[move.mover]
        if crosses:
            first_seen[move.mover] = True
        output.append(
            MoveLabel(
                move_fact_id=move.move_fact_id,
                source_game_id=move.source_game_id,
                ply=move.ply,
                player_color=move.mover,
                severity=classify_severity(move.wdl_loss_millionths, parameters),
                first_error_eligible=first,
                played_engine_best_move=(
                    positions[move.ply - 1].best_move_uci == move.played_move_uci
                ),
                vocabulary_id=parameters.vocabulary_id,
            )
        )
    return tuple(output)


def _not_applicable_fact(
    *,
    source_game_id: str,
    color: str,
    player: str,
    opponent: str,
    kind: MoveFactKind,
    vocabulary_id: str,
) -> PlayerGameFact:
    return PlayerGameFact(
        source_game_id=source_game_id,
        player_color=color,
        player_username=player,
        opponent_username=opponent,
        fact_kind=kind,
        status=MoveFactStatus.NOT_APPLICABLE,
        trigger_position_index=None,
        resolution_position_index=None,
        trigger_expectation_millionths=None,
        missing_reason=None,
        vocabulary_id=vocabulary_id,
    )


def _derived_player_facts(
    *,
    source_game_id: str,
    white_username: str,
    black_username: str,
    result: str,
    positions: Sequence[MovePositionFact],
    moves: Sequence[MoveRawFact],
    parameters: MoveVocabularyParameters,
) -> tuple[PlayerGameFact, ...]:
    output: list[PlayerGameFact] = []
    final_index = len(positions) - 1
    for color, player, opponent in (
        ("white", white_username, black_username),
        ("black", black_username, white_username),
    ):
        expectations = tuple(position.expectation_for(color) for position in positions)

        # A terminal mate/draw position is an outcome, not a pre-outcome
        # conversion opportunity.  A non-terminal final board (resignation,
        # timeout, or agreement) remains evaluated evidence and is eligible.
        conversion_candidates = tuple(
            index
            for index, position in enumerate(positions)
            if not position.terminal
            and expectations[index] >= parameters.winning_expectation_millionths
        )
        if conversion_candidates:
            trigger = conversion_candidates[0]
            output.append(
                PlayerGameFact(
                    source_game_id=source_game_id,
                    player_color=color,
                    player_username=player,
                    opponent_username=opponent,
                    fact_kind=MoveFactKind.ADVANTAGE_CONVERSION,
                    status=(
                        MoveFactStatus.SUCCESS
                        if _player_won(result, color)
                        else MoveFactStatus.FAILURE
                    ),
                    trigger_position_index=trigger,
                    resolution_position_index=final_index,
                    trigger_expectation_millionths=expectations[trigger],
                    missing_reason=None,
                    vocabulary_id=parameters.vocabulary_id,
                )
            )
        else:
            output.append(
                _not_applicable_fact(
                    source_game_id=source_game_id,
                    color=color,
                    player=player,
                    opponent=opponent,
                    kind=MoveFactKind.ADVANTAGE_CONVERSION,
                    vocabulary_id=parameters.vocabulary_id,
                )
            )

        losing_candidates = tuple(
            index
            for index, position in enumerate(positions)
            if not position.terminal
            and expectations[index] <= parameters.losing_expectation_millionths
        )
        if losing_candidates:
            trigger = losing_candidates[0]
            recovery = next(
                (
                    index
                    for index in range(trigger + 1, len(positions))
                    if expectations[index] >= parameters.recovered_expectation_millionths
                ),
                None,
            )
            output.append(
                PlayerGameFact(
                    source_game_id=source_game_id,
                    player_color=color,
                    player_username=player,
                    opponent_username=opponent,
                    fact_kind=MoveFactKind.RECOVERY,
                    status=(
                        MoveFactStatus.SUCCESS
                        if recovery is not None
                        else MoveFactStatus.FAILURE
                    ),
                    trigger_position_index=trigger,
                    resolution_position_index=(
                        recovery if recovery is not None else final_index
                    ),
                    trigger_expectation_millionths=expectations[trigger],
                    missing_reason=None,
                    vocabulary_id=parameters.vocabulary_id,
                )
            )
        else:
            output.append(
                _not_applicable_fact(
                    source_game_id=source_game_id,
                    color=color,
                    player=player,
                    opponent=opponent,
                    kind=MoveFactKind.RECOVERY,
                    vocabulary_id=parameters.vocabulary_id,
                )
            )

        punishment_trigger = next(
            (
                move.ply
                for move in moves
                if move.mover != color
                and move.wdl_loss_millionths
                >= parameters.punishment_error_loss_millionths
                and expectations[move.ply]
                >= parameters.winning_expectation_millionths
            ),
            None,
        )
        if punishment_trigger is not None:
            output.append(
                PlayerGameFact(
                    source_game_id=source_game_id,
                    player_color=color,
                    player_username=player,
                    opponent_username=opponent,
                    fact_kind=MoveFactKind.PUNISHMENT,
                    status=(
                        MoveFactStatus.SUCCESS
                        if _player_won(result, color)
                        else MoveFactStatus.FAILURE
                    ),
                    trigger_position_index=punishment_trigger,
                    resolution_position_index=final_index,
                    trigger_expectation_millionths=expectations[punishment_trigger],
                    missing_reason=None,
                    vocabulary_id=parameters.vocabulary_id,
                )
            )
        else:
            output.append(
                _not_applicable_fact(
                    source_game_id=source_game_id,
                    color=color,
                    player=player,
                    opponent=opponent,
                    kind=MoveFactKind.PUNISHMENT,
                    vocabulary_id=parameters.vocabulary_id,
                )
            )
    return tuple(output)


@dataclass(frozen=True, slots=True)
class MoveGameEvidence:
    source_run_id: str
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
    game_end_utc: datetime
    json_source_retrieved_at_utc: datetime
    pgn_source_retrieved_at_utc: datetime
    derived_at_utc: datetime
    parameters: MoveVocabularyParameters
    positions: tuple[MovePositionFact, ...]
    moves: tuple[MoveRawFact, ...]
    labels: tuple[MoveLabel, ...]
    player_facts: tuple[PlayerGameFact, ...]

    def __post_init__(self) -> None:
        for value, name in (
            (self.source_run_id, "source_run_id"),
            (self.source_engine_config_id, "source_engine_config_id"),
            (self.source_bundle_id, "source_bundle_id"),
            (self.json_acquisition_id, "json_acquisition_id"),
            (self.pgn_acquisition_id, "pgn_acquisition_id"),
            (self.json_parser_version, "json_parser_version"),
            (self.pgn_parser_version, "pgn_parser_version"),
            (self.source_game_id, "source_game_id"),
            (self.white_username, "white_username"),
            (self.black_username, "black_username"),
        ):
            require_nonempty(value, name)
        if not _SHA256_RE.fullmatch(self.source_game_fingerprint):
            raise MoveVocabularyError("source game fingerprint must be lowercase SHA-256")
        if self.result not in {"1-0", "0-1", "1/2-1/2"}:
            raise MoveVocabularyError("move evidence requires a resolved result")
        require_utc(self.game_end_utc, "game_end_utc")
        require_utc(self.json_source_retrieved_at_utc, "json_source_retrieved_at_utc")
        require_utc(self.pgn_source_retrieved_at_utc, "pgn_source_retrieved_at_utc")
        require_utc(self.derived_at_utc, "derived_at_utc")
        if self.derived_at_utc < max(
            self.game_end_utc,
            self.json_source_retrieved_at_utc,
            self.pgn_source_retrieved_at_utc,
        ):
            raise MoveVocabularyError(
                "derived move evidence predates game completion or source retrieval"
            )
        if not isinstance(self.parameters, MoveVocabularyParameters):
            raise MoveVocabularyError("parameters must be MoveVocabularyParameters")
        if len(self.positions) != len(self.moves) + 1 or not self.moves:
            raise MoveVocabularyError("move evidence must cover a complete non-empty game")
        if len(self.moves) > 700:
            raise MoveVocabularyError("move evidence exceeds the upstream 700-ply bound")
        if any(
            position.source_game_id != self.source_game_id
            or position.position_index != index
            for index, position in enumerate(self.positions)
        ):
            raise MoveVocabularyError("move-evidence positions are misaligned")
        for index, move in enumerate(self.moves, start=1):
            expected_color = "white" if index % 2 else "black"
            before, after = self.positions[index - 1], self.positions[index]
            expected_player = (
                self.white_username if expected_color == "white" else self.black_username
            )
            expected_opponent = (
                self.black_username if expected_color == "white" else self.white_username
            )
            if (
                move.source_game_id != self.source_game_id
                or move.ply != index
                or move.mover != expected_color
                or move.player_username != expected_player
                or move.opponent_username != expected_opponent
                or move.before_position_fact_id != before.position_fact_id
                or move.after_position_fact_id != after.position_fact_id
                or move.expected_before_millionths
                != before.expectation_for(expected_color)
                or move.expected_after_millionths != after.expectation_for(expected_color)
            ):
                raise MoveVocabularyError("move raw facts are not aligned to positions")
            # The upstream contract intentionally gives a terminal draw a
            # numeric centipawn score of zero.  Centipawn loss is therefore
            # available whenever both adjacent positions carry numeric
            # centipawn values, not only when both score_kind values are `cp`.
            comparable = (
                before.centipawns_white is not None
                and after.centipawns_white is not None
            )
            if comparable != (move.centipawn_loss is not None):
                raise MoveVocabularyError("centipawn availability contradicts score kinds")
        expected_labels = _derived_labels(self.positions, self.moves, self.parameters)
        if self.labels != expected_labels:
            raise MoveVocabularyError("move labels are not the deterministic derivation")
        expected_facts = _derived_player_facts(
            source_game_id=self.source_game_id,
            white_username=self.white_username,
            black_username=self.black_username,
            result=self.result,
            positions=self.positions,
            moves=self.moves,
            parameters=self.parameters,
        )
        if self.player_facts != expected_facts:
            raise MoveVocabularyError("player-game facts are not the deterministic derivation")

    @property
    def evidence_id(self) -> str:
        return semantic_id(
            "move-game-evidence-v1",
            {
                "adapter_version": MOVE_VOCABULARY_ADAPTER_VERSION,
                "game_fingerprint": self.source_game_fingerprint,
                "labels": [label.label_id for label in self.labels],
                "moves": [move.move_fact_id for move in self.moves],
                "performance_adapter_version": PERFORMANCE_ADAPTER_VERSION,
                "performance_contract_version": PERFORMANCE_CONTRACT_VERSION,
                "player_facts": [fact.fact_id for fact in self.player_facts],
                "positions": [position.position_fact_id for position in self.positions],
                "source_engine_config_id": self.source_engine_config_id,
                "source_game_id": self.source_game_id,
                "source_run_id": self.source_run_id,
                "vocabulary_id": self.parameters.vocabulary_id,
            },
        )

    def identity_payload(self) -> dict[str, object]:
        return {
            "adapter_version": MOVE_VOCABULARY_ADAPTER_VERSION,
            "derived_at_utc": utc_text(self.derived_at_utc),
            "evidence_id": self.evidence_id,
            "game_end_utc": utc_text(self.game_end_utc),
            "json_acquisition_id": self.json_acquisition_id,
            "json_parser_version": self.json_parser_version,
            "json_source_retrieved_at_utc": utc_text(
                self.json_source_retrieved_at_utc
            ),
            "pgn_acquisition_id": self.pgn_acquisition_id,
            "pgn_parser_version": self.pgn_parser_version,
            "pgn_source_retrieved_at_utc": utc_text(
                self.pgn_source_retrieved_at_utc
            ),
            "source_bundle_id": self.source_bundle_id,
            "source_engine_config_id": self.source_engine_config_id,
            "source_game_fingerprint": self.source_game_fingerprint,
            "source_game_id": self.source_game_id,
            "source_run_id": self.source_run_id,
            "vocabulary_id": self.parameters.vocabulary_id,
        }


def derive_move_game_evidence(
    analysis: PerformanceGameAnalysis,
    *,
    source_run_id: str,
    engine_contract: PerformanceEngineContract,
    derived_at_utc: datetime,
    vocabulary: MoveVocabularyParameters = DEFAULT_MOVE_VOCABULARY,
) -> MoveGameEvidence:
    """Adapt one complete, resolved performance analysis without engine work."""

    require_nonempty(source_run_id, "source_run_id")
    require_utc(derived_at_utc, "derived_at_utc")
    if not isinstance(analysis, PerformanceGameAnalysis):
        raise MoveVocabularyError("analysis must be PerformanceGameAnalysis")
    if not isinstance(engine_contract, PerformanceEngineContract):
        raise MoveVocabularyError("engine_contract must be PerformanceEngineContract")
    if not isinstance(vocabulary, MoveVocabularyParameters):
        raise MoveVocabularyError("vocabulary must be MoveVocabularyParameters")

    # Fail closed if the supplied upstream object is not the exact derivation
    # under the identified engine contract.
    reconstructed = derive_performance_game(
        analysis.game,
        analysis.positions,
        thresholds=engine_contract.wdl_loss_thresholds,
        winning_expectation_millionths=engine_contract.winning_expectation_millionths,
    )
    if reconstructed.transitions != analysis.transitions or (
        reconstructed.player_summaries != analysis.player_summaries
    ):
        raise MoveVocabularyError("performance analysis does not match its engine contract")
    game = analysis.game
    available_at = max(
        game.end_time_utc,
        game.json_source_retrieved_at_utc,
        game.pgn_source_retrieved_at_utc,
    )
    if derived_at_utc < available_at:
        raise MoveVocabularyError("move evidence predates its complete source observations")

    positions = tuple(MovePositionFact.from_performance(item) for item in analysis.positions)
    raw_moves: list[MoveRawFact] = []
    for transition in analysis.transitions:
        before = positions[transition.ply - 1]
        after = positions[transition.ply]
        player = game.white_username if transition.mover == "white" else game.black_username
        opponent = game.black_username if transition.mover == "white" else game.white_username
        raw_moves.append(
            MoveRawFact(
                source_game_id=transition.source_game_id,
                ply=transition.ply,
                move_number=(transition.ply + 1) // 2,
                played_move_uci=transition.played_move_uci,
                mover=transition.mover,
                player_username=player,
                opponent_username=opponent,
                before_position_fact_id=before.position_fact_id,
                after_position_fact_id=after.position_fact_id,
                expected_before_millionths=transition.expected_before_millionths,
                expected_after_millionths=transition.expected_after_millionths,
                wdl_loss_millionths=transition.wdl_loss_millionths,
                centipawn_loss=transition.centipawn_loss,
                centipawn_loss_missing_reason=(
                    MissingValueReason.NON_CENTIPAWN_TRANSITION
                    if transition.centipawn_loss is None
                    else None
                ),
                missed_winning_advantage=transition.missed_winning_advantage,
                missed_forced_mate=transition.missed_forced_mate,
            )
        )
    moves = tuple(raw_moves)
    labels = _derived_labels(positions, moves, vocabulary)
    facts = _derived_player_facts(
        source_game_id=game.source_game_id,
        white_username=game.white_username,
        black_username=game.black_username,
        result=game.result,
        positions=positions,
        moves=moves,
        parameters=vocabulary,
    )
    return MoveGameEvidence(
        source_run_id=source_run_id,
        source_engine_config_id=engine_contract.config_id,
        source_bundle_id=game.bundle_id,
        json_acquisition_id=game.json_acquisition_id,
        pgn_acquisition_id=game.pgn_acquisition_id,
        json_parser_version=game.json_parser_version,
        pgn_parser_version=game.pgn_parser_version,
        source_game_id=game.source_game_id,
        source_game_fingerprint=performance_game_fingerprint(game),
        white_username=game.white_username,
        black_username=game.black_username,
        result=game.result,
        game_end_utc=game.end_time_utc,
        json_source_retrieved_at_utc=game.json_source_retrieved_at_utc,
        pgn_source_retrieved_at_utc=game.pgn_source_retrieved_at_utc,
        derived_at_utc=derived_at_utc,
        parameters=vocabulary,
        positions=positions,
        moves=moves,
        labels=labels,
        player_facts=facts,
    )
