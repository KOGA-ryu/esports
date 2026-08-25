"""Deterministic mechanical explanations for selected game-review moments.

This module never evaluates a new position. It replays the already-published
played and best UCI lines, then describes only facts proven by legal board
geometry: captures, checks, mates, castling, promotion, forks, pins, material
conservation, opening-boundary context, and retained clock observations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from probability_lab.chess_notation import (
    ChessNotationError,
    NotationMove,
    replay_uci_notation,
)
from probability_lab.domain import DomainValidationError
from probability_lab.game_review import (
    GameReview,
    GameReviewError,
    GameReviewMoment,
    build_game_review_from_report_mapping,
)
from probability_lab.selective_game_report import SelectiveGameAnalysisReport


GAME_REVIEW_EXPLANATION_VERSION = "chess-game-review-mechanical-explanation-v1"
MAX_EXPLANATION_FACTS_PER_MOMENT = 16
PIECE_VALUES = {
    "p": 1,
    "n": 3,
    "b": 3,
    "r": 5,
    "q": 9,
    "k": 0,
}


class GameReviewExplanationError(DomainValidationError):
    """A retained review line cannot support a mechanical explanation."""


@dataclass(frozen=True, slots=True)
class GameReviewExplanationFact:
    code: str
    scope: str
    text: str
    values: tuple[tuple[str, object], ...] = ()

    def to_mapping(self) -> dict[str, object]:
        return {
            "code": self.code,
            "scope": self.scope,
            "text": self.text,
            "values": dict(self.values),
        }


@dataclass(frozen=True, slots=True)
class GameReviewMomentExplanation:
    review_index: int
    ply: int
    mechanical_fact_status: str
    comparison_status: str
    headline: str
    facts: tuple[GameReviewExplanationFact, ...]

    def to_mapping(self) -> dict[str, object]:
        return {
            "facts": [item.to_mapping() for item in self.facts],
            "headline": self.headline,
            "comparison_status": self.comparison_status,
            "mechanical_fact_status": self.mechanical_fact_status,
            "ply": self.ply,
            "review_index": self.review_index,
        }


@dataclass(frozen=True, slots=True)
class GameReviewExplanationSet:
    source_report_id: str
    source_game_id: str
    moments: tuple[GameReviewMomentExplanation, ...]

    def to_mapping(self) -> dict[str, object]:
        return {
            "claim_boundary": {
                "causal_or_intent_explanation": False,
                "engine_evaluation_recomputed": False,
                "line_is_forced_or_complete": False,
                "mechanical_board_facts_only": True,
                "new_engine_network_database_or_write_work": False,
                "objective_chess_truth": False,
                "published_selective_lines_only": True,
                "quiet_engine_preferences_fully_explained": False,
                "source_report_replay_reperformed": False,
            },
            "contract_version": GAME_REVIEW_EXPLANATION_VERSION,
            "moments": [item.to_mapping() for item in self.moments],
            "source_game_id": self.source_game_id,
            "source_report_id": self.source_report_id,
        }


def _material_balance(fen: str, mover: str) -> int:
    try:
        placement = fen.split()[0]
    except (AttributeError, IndexError):
        raise GameReviewExplanationError("line FEN is malformed") from None
    ranks = placement.split("/")
    if len(ranks) != 8:
        raise GameReviewExplanationError("line FEN has an invalid board")
    white = 0
    black = 0
    for rank in ranks:
        squares = 0
        for token in rank:
            if token.isdigit():
                squares += int(token)
                continue
            value = PIECE_VALUES.get(token.casefold())
            if value is None:
                raise GameReviewExplanationError("line FEN has an unknown piece")
            squares += 1
            if token.isupper():
                white += value
            else:
                black += value
        if squares != 8:
            raise GameReviewExplanationError("line FEN rank does not conserve squares")
    return white - black if mover == "white" else black - white


def _variation(
    review: GameReview,
    moment: GameReviewMoment,
    moves: Sequence[str],
    label: str,
) -> tuple[NotationMove, ...]:
    if not moves:
        raise GameReviewExplanationError(f"{label} line is empty")
    prefix = [item.uci for item in review.moves[: moment.ply - 1]]
    full = prefix + list(moves)
    if len(full) < 2:
        raise GameReviewExplanationError(
            "a one-ply first-move line cannot use the full-game notation seam"
        )
    try:
        notation = replay_uci_notation(
            full,
            match_id=(
                f"{dict(review.game)['source_game_id']}:explanation:"
                f"{moment.review_index}:{label}"
            ),
        )
    except ChessNotationError as exc:
        raise GameReviewExplanationError(f"{label} line is illegal: {exc}") from exc
    selected = notation[len(prefix) :]
    if not selected or selected[0].before_fen != review.moves[moment.ply - 1].before_fen:
        raise GameReviewExplanationError(f"{label} line differs from the review root")
    return selected


def _fact(
    code: str,
    scope: str,
    text: str,
    **values: object,
) -> GameReviewExplanationFact:
    return GameReviewExplanationFact(
        code=code,
        scope=scope,
        text=text,
        values=tuple(sorted(values.items())),
    )


def _move_facts(
    move: NotationMove,
    *,
    scope: str,
    label: str,
) -> list[GameReviewExplanationFact]:
    facts: list[GameReviewExplanationFact] = []
    if move.capture:
        points = PIECE_VALUES[str(move.captured_piece)[0]]
        facts.append(
            _fact(
                f"{scope}_capture",
                scope,
                f"{label} {move.san} captures a {move.captured_piece} immediately.",
                captured_piece=move.captured_piece,
                captured_material_points=points,
                san=move.san,
                uci=move.uci,
            )
        )
    if move.checkmate:
        facts.append(
            _fact(
                f"{scope}_checkmate",
                scope,
                f"{label} {move.san} delivers checkmate on the replayed board.",
                san=move.san,
                uci=move.uci,
            )
        )
    elif move.check:
        facts.append(
            _fact(
                f"{scope}_check",
                scope,
                f"{label} {move.san} gives check.",
                san=move.san,
                uci=move.uci,
            )
        )
    if move.castling is not None:
        facts.append(
            _fact(
                f"{scope}_castling",
                scope,
                f"{label} {move.san} castles {move.castling}.",
                castling=move.castling,
                san=move.san,
            )
        )
    if move.promotion_piece is not None:
        facts.append(
            _fact(
                f"{scope}_promotion",
                scope,
                f"{label} {move.san} promotes the pawn to a {move.promotion_piece}.",
                promotion_piece=move.promotion_piece,
                san=move.san,
            )
        )
    for motif in move.motifs:
        if motif.kind == "geometric_fork":
            targets = ", ".join(
                f"{target.piece} on {target.square}" for target in motif.targets
            )
            text = (
                f"{label} {move.san} creates a geometric fork of {targets}."
            )
        else:
            pinned, king = motif.targets
            text = (
                f"{label} {move.san} pins the {pinned.piece} on {pinned.square} "
                f"to the king on {king.square}."
            )
        facts.append(
            _fact(
                f"{scope}_{motif.kind}",
                scope,
                text,
                attacker_piece=motif.attacker_piece,
                attacker_square=motif.attacker_square,
                motif_id=motif.motif_id,
                target_squares=[target.square for target in motif.targets],
            )
        )
    return facts


def _context_facts(
    review: GameReview,
    moment: GameReviewMoment,
) -> list[GameReviewExplanationFact]:
    facts: list[GameReviewExplanationFact] = []
    opening = dict(review.opening)
    if opening.get("first_ply_after_book") == moment.ply:
        facts.append(
            _fact(
                "first_move_after_exact_opening_match",
                "context",
                "This was the first move after the deepest exact opening-book match.",
                opening_eco=opening.get("eco"),
                opening_name=opening.get("name"),
                ply=moment.ply,
            )
        )
    for longest in review.timing.longest_observed_by_player:
        if longest.ply == moment.ply:
            facts.append(
                _fact(
                    "longest_observed_server_move",
                    "context",
                    (
                        f"This was {longest.player_username}'s longest observed "
                        f"server-accounted move in the game ({longest.elapsed_move_ms} ms)."
                    ),
                    elapsed_move_ms=longest.elapsed_move_ms,
                    player_color=longest.player_color,
                    ply=moment.ply,
                )
            )
    return facts


def _moment_explanation(
    review: GameReview,
    moment: GameReviewMoment,
) -> GameReviewMomentExplanation:
    if not moment.best_line_uci or moment.best_line_uci[0] != moment.best_move_uci:
        raise GameReviewExplanationError("best line does not start with the best move")
    played_moves = moment.played_line_uci or (moment.played_uci,)
    if played_moves[0] != moment.played_uci:
        raise GameReviewExplanationError("played line does not start with the played move")
    best_line = _variation(review, moment, moment.best_line_uci, "best")
    played_line = _variation(review, moment, played_moves, "played")
    played_source = review.moves[moment.ply - 1]
    if not (
        played_line[0].uci == played_source.uci
        and played_line[0].san == played_source.san
        and played_line[0].after_fen == played_source.after_fen
    ):
        raise GameReviewExplanationError("played line differs from the retained mainline")

    facts: list[GameReviewExplanationFact] = []
    if moment.status == "ambiguous_engine_instability":
        facts.append(
            _fact(
                "engine_comparison_unstable",
                "policy",
                "The retained engine comparison was unstable, so no firm mistake mechanism is claimed.",
                status=moment.status,
            )
        )
    elif moment.status == "below_confirmation_threshold":
        facts.append(
            _fact(
                "engine_difference_below_threshold",
                "policy",
                "The retained difference did not reach the confirmation threshold.",
                status=moment.status,
            )
        )

    best_move_facts = _move_facts(best_line[0], scope="best_move", label="The preferred move")
    played_move_facts = _move_facts(
        played_line[0], scope="played_move", label="The played move"
    )
    facts.extend(best_move_facts)
    facts.extend(played_move_facts)

    comparison_plies = min(len(best_line), len(played_line))
    root_balance = _material_balance(best_line[0].before_fen, moment.mover)
    best_balance = _material_balance(
        best_line[comparison_plies - 1].after_fen, moment.mover
    )
    played_balance = _material_balance(
        played_line[comparison_plies - 1].after_fen, moment.mover
    )
    advantage = best_balance - played_balance
    if advantage > 0:
        facts.append(
            _fact(
                "retained_line_material_advantage",
                "comparison",
                (
                    f"After {comparison_plies} compared plies, the retained best line "
                    f"is {advantage} material point{'s' if advantage != 1 else ''} "
                    f"better for {moment.player_username} than the retained played line."
                ),
                best_line_material_balance=best_balance,
                compared_plies=comparison_plies,
                material_point_difference=advantage,
                played_line_material_balance=played_balance,
                root_material_balance=root_balance,
            )
        )
        if best_balance >= root_balance and played_balance < root_balance:
            facts.append(
                _fact(
                    "best_line_avoids_material_loss",
                    "comparison",
                    "The retained best line avoids the material loss shown in the retained played line.",
                    best_line_change=best_balance - root_balance,
                    played_line_change=played_balance - root_balance,
                )
            )

    facts.extend(_context_facts(review, moment))
    if len(facts) > MAX_EXPLANATION_FACTS_PER_MOMENT:
        raise GameReviewExplanationError("moment explanation exceeds its fact cap")

    codes = {item.code for item in facts}
    mechanical_facts_observed = any(
        item.scope in {"best_move", "played_move", "comparison"}
        for item in facts
    )
    mechanical_fact_status = (
        "observed" if mechanical_facts_observed else "not_observed"
    )
    if moment.status == "ambiguous_engine_instability":
        comparison_status = "ambiguous_engine_stability"
        headline = (
            "Mechanical facts are visible, but the engine comparison is unstable."
            if mechanical_facts_observed
            else "The retained comparison is unstable and no firm mechanical explanation is supported."
        )
    elif moment.status == "below_confirmation_threshold":
        comparison_status = "below_policy_threshold"
        headline = (
            "Mechanical facts are visible, but the engine difference is below the confirmation threshold."
            if mechanical_facts_observed
            else "The retained difference is below threshold and no firm mechanical explanation is supported."
        )
    elif moment.status == "played_move_matches_best":
        comparison_status = "played_move_matches_best"
        headline = "The played move matches the engine's first line; listed mechanics are descriptive."
    elif moment.status in {
        "confirmed_severe_error",
        "confirmed_missed_opportunity",
    }:
        comparison_status = "confirmed_under_engine_contract"
        if "best_move_checkmate" in codes:
            headline = "The preferred move delivers checkmate."
        elif any(code.startswith("best_move_geometric_fork") for code in codes):
            headline = "The preferred move creates a geometric fork."
        elif any(code.startswith("best_move_absolute_pin") for code in codes):
            headline = "The preferred move creates an absolute pin."
        elif "best_move_capture" in codes and advantage > 0:
            headline = "The preferred move captures material and keeps the stronger retained line."
        elif "best_move_capture" in codes:
            headline = "The preferred move makes an immediate capture."
        elif "retained_line_material_advantage" in codes:
            headline = "The retained best line preserves more material."
        elif "best_move_check" in codes:
            headline = "The preferred move gives check."
        else:
            headline = "No single mechanical cause is established by the retained lines."
    else:
        comparison_status = "unclassified"
        headline = "No single mechanical cause is established by the retained lines."

    return GameReviewMomentExplanation(
        review_index=moment.review_index,
        ply=moment.ply,
        mechanical_fact_status=mechanical_fact_status,
        comparison_status=comparison_status,
        headline=headline,
        facts=tuple(facts),
    )


def build_game_review_explanations_from_report_mapping(
    report: Mapping[str, object],
) -> GameReviewExplanationSet:
    """Explain every selected moment from one structurally addressed report."""

    try:
        review = build_game_review_from_report_mapping(report)
        moments = tuple(
            _moment_explanation(review, moment) for moment in review.critical_moments
        )
    except GameReviewExplanationError:
        raise
    except (GameReviewError, ChessNotationError) as exc:
        raise GameReviewExplanationError(f"cannot explain game review: {exc}") from exc
    if len(moments) != len(review.critical_moments):
        raise GameReviewExplanationError("explanation coverage is incomplete")
    return GameReviewExplanationSet(
        source_report_id=review.source_report_id,
        source_game_id=str(dict(review.game)["source_game_id"]),
        moments=moments,
    )


def build_game_review_explanations(
    report: SelectiveGameAnalysisReport,
) -> GameReviewExplanationSet:
    """Explain one typed report after its ordinary source replay."""

    if type(report) is not SelectiveGameAnalysisReport:
        raise GameReviewExplanationError(
            "report must be SelectiveGameAnalysisReport"
        )
    return build_game_review_explanations_from_report_mapping(report.to_mapping())


__all__ = [
    "GAME_REVIEW_EXPLANATION_VERSION",
    "GameReviewExplanationError",
    "GameReviewExplanationFact",
    "GameReviewExplanationSet",
    "GameReviewMomentExplanation",
    "build_game_review_explanations",
    "build_game_review_explanations_from_report_mapping",
]
