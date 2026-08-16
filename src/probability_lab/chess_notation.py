"""Strict standard-chess notation and mechanical move facts.

This module is deliberately descriptive, not evaluative.  It legally replays
an existing UCI mainline, emits SAN, and records only facts that can be proved
from board geometry.  It never assigns intent, tactical soundness, or quality.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
import re
from typing import Iterable, Sequence

from probability_lab.canonical import semantic_id
from probability_lab.chess_classification import (
    MAX_CLASSIFICATION_PLIES,
    ChessClassificationError,
    PositionFacts,
    _apply_legal_move,
    _initial_state,
    _is_attacked,
    _king_square,
    _opponent,
    _piece_side,
    _square,
    _square_text,
    replay_uci_positions,
)
from probability_lab.domain import DomainValidationError, require_nonempty
from probability_lab.san import SanReplayError, san_game_to_uci
from probability_lab.stockfish import UciGame


CHESS_NOTATION_VERSION = "strict-uci-to-san-v1"
MECHANICAL_MOTIF_VERSION = "mechanical-move-geometry-v1"
_UCI_RE = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$", re.ASCII)
_POSITION_ID_RE = re.compile(r"^standard-position-epd-v1:[0-9a-f]{64}$")
_REPLAY_ID_RE = re.compile(r"^standard-replay-state-v1:[0-9a-f]{64}$")
_PIECE_NAMES = {
    "P": "pawn",
    "N": "knight",
    "B": "bishop",
    "R": "rook",
    "Q": "queen",
    "K": "king",
}
_SLIDING_DIRECTIONS = {
    "B": ((1, 1), (1, -1), (-1, 1), (-1, -1)),
    "R": ((1, 0), (-1, 0), (0, 1), (0, -1)),
    "Q": (
        (1, 1),
        (1, -1),
        (-1, 1),
        (-1, -1),
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
    ),
}


class ChessNotationError(DomainValidationError):
    """A notation or mechanical-fact contract was violated."""


def _strict_int(value: int, name: str, minimum: int, maximum: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not minimum <= value <= maximum
    ):
        raise ChessNotationError(f"{name} must be an integer from {minimum} to {maximum}")
    return value


def _piece_name(piece: str) -> str:
    try:
        return _PIECE_NAMES[piece.upper()]
    except KeyError:
        raise ChessNotationError("board contains an unsupported piece") from None


@dataclass(frozen=True, slots=True)
class MotifTarget:
    piece: str
    square: str

    def __post_init__(self) -> None:
        if self.piece not in set(_PIECE_NAMES.values()):
            raise ChessNotationError("motif target piece is invalid")
        if not re.fullmatch(r"[a-h][1-8]", self.square):
            raise ChessNotationError("motif target square is invalid")

    @property
    def target_id(self) -> str:
        return semantic_id(
            "mechanical-motif-target-v1",
            {"piece": self.piece, "square": self.square},
        )

    def identity_payload(self) -> dict[str, str]:
        return {"piece": self.piece, "square": self.square}


@dataclass(frozen=True, slots=True)
class MechanicalMotif:
    kind: str
    attacker_piece: str
    attacker_square: str
    targets: tuple[MotifTarget, ...]
    authority: str = "mechanical_geometry"
    vocabulary_version: str = MECHANICAL_MOTIF_VERSION

    def __post_init__(self) -> None:
        if self.kind not in {"geometric_fork", "absolute_pin"}:
            raise ChessNotationError("mechanical motif kind is unsupported")
        if self.attacker_piece not in set(_PIECE_NAMES.values()):
            raise ChessNotationError("motif attacker piece is invalid")
        if not re.fullmatch(r"[a-h][1-8]", self.attacker_square):
            raise ChessNotationError("motif attacker square is invalid")
        if not isinstance(self.targets, tuple):
            raise ChessNotationError("motif targets must be an immutable tuple")
        if self.kind == "geometric_fork" and len(self.targets) < 2:
            raise ChessNotationError("geometric fork requires at least two targets")
        if self.kind == "absolute_pin" and len(self.targets) != 2:
            raise ChessNotationError("absolute pin requires interposed piece and king")
        if len(self.targets) > 16 or len({item.square for item in self.targets}) != len(
            self.targets
        ):
            raise ChessNotationError("motif targets are duplicated or excessive")
        if tuple(sorted(self.targets, key=lambda item: item.square)) != self.targets:
            raise ChessNotationError("motif targets must be sorted by square")
        if self.authority != "mechanical_geometry":
            raise ChessNotationError("motif authority must remain mechanical geometry")
        if self.vocabulary_version != MECHANICAL_MOTIF_VERSION:
            raise ChessNotationError("mechanical motif vocabulary is unsupported")

    @property
    def motif_id(self) -> str:
        return semantic_id(
            "mechanical-motif-v1",
            {
                "attacker_piece": self.attacker_piece,
                "attacker_square": self.attacker_square,
                "authority": self.authority,
                "kind": self.kind,
                "targets": [item.identity_payload() for item in self.targets],
                "vocabulary_version": self.vocabulary_version,
            },
        )

    def identity_payload(self) -> dict[str, object]:
        return {
            "attacker_piece": self.attacker_piece,
            "attacker_square": self.attacker_square,
            "authority": self.authority,
            "kind": self.kind,
            "motif_id": self.motif_id,
            "targets": [item.identity_payload() for item in self.targets],
            "vocabulary_version": self.vocabulary_version,
        }


@dataclass(frozen=True, slots=True)
class NotationMove:
    match_id: str
    ply: int
    move_number: int
    mover: str
    uci: str
    san: str
    piece: str
    origin: str
    target: str
    captured_piece: str | None
    capture: bool
    en_passant: bool
    check: bool
    checkmate: bool
    castling: str | None
    promotion_piece: str | None
    before_fen: str
    after_fen: str
    before_position_id: str
    after_position_id: str
    before_replay_state_id: str
    after_replay_state_id: str
    motifs: tuple[MechanicalMotif, ...]
    notation_version: str = CHESS_NOTATION_VERSION

    def __post_init__(self) -> None:
        require_nonempty(self.match_id, "match_id")
        _strict_int(self.ply, "ply", 1, MAX_CLASSIFICATION_PLIES)
        _strict_int(self.move_number, "move_number", 1, 351)
        if self.move_number != (self.ply + 1) // 2:
            raise ChessNotationError("move number disagrees with ply")
        expected_mover = "white" if self.ply % 2 else "black"
        if self.mover != expected_mover:
            raise ChessNotationError("notation mover disagrees with ply")
        if not _UCI_RE.fullmatch(self.uci):
            raise ChessNotationError("notation UCI is malformed")
        if not isinstance(self.san, str) or not 1 <= len(self.san) <= 20:
            raise ChessNotationError("notation SAN is missing or excessive")
        if self.piece not in set(_PIECE_NAMES.values()):
            raise ChessNotationError("notation moving piece is invalid")
        for value, name in ((self.origin, "origin"), (self.target, "target")):
            if not re.fullmatch(r"[a-h][1-8]", value):
                raise ChessNotationError(f"notation {name} square is invalid")
        if self.captured_piece is not None and self.captured_piece not in set(
            _PIECE_NAMES.values()
        ):
            raise ChessNotationError("captured piece is invalid")
        if self.capture != (self.captured_piece is not None):
            raise ChessNotationError("capture flag disagrees with captured piece")
        if self.en_passant and not (self.capture and self.piece == "pawn"):
            raise ChessNotationError("en-passant fact is inconsistent")
        if self.checkmate and not self.check:
            raise ChessNotationError("checkmate must also be check")
        if self.castling not in {None, "kingside", "queenside"}:
            raise ChessNotationError("castling fact is invalid")
        if self.castling is not None and self.piece != "king":
            raise ChessNotationError("only a king move may castle")
        if self.promotion_piece not in {None, "queen", "rook", "bishop", "knight"}:
            raise ChessNotationError("promotion piece is invalid")
        if self.promotion_piece is not None and self.piece != "pawn":
            raise ChessNotationError("only a pawn may promote")
        for value, name in ((self.before_fen, "before_fen"), (self.after_fen, "after_fen")):
            if not isinstance(value, str) or not 1 <= len(value) <= 160:
                raise ChessNotationError(f"{name} is missing or excessive")
        for value, pattern, name in (
            (self.before_position_id, _POSITION_ID_RE, "before_position_id"),
            (self.after_position_id, _POSITION_ID_RE, "after_position_id"),
            (self.before_replay_state_id, _REPLAY_ID_RE, "before_replay_state_id"),
            (self.after_replay_state_id, _REPLAY_ID_RE, "after_replay_state_id"),
        ):
            if not pattern.fullmatch(value):
                raise ChessNotationError(f"{name} is malformed")
        if not isinstance(self.motifs, tuple) or len(self.motifs) > 16:
            raise ChessNotationError("notation motifs must be a bounded tuple")
        if tuple(sorted(self.motifs, key=lambda item: item.motif_id)) != self.motifs:
            raise ChessNotationError("notation motifs must be sorted by identity")
        if len({item.motif_id for item in self.motifs}) != len(self.motifs):
            raise ChessNotationError("notation motifs are duplicated")
        if self.notation_version != CHESS_NOTATION_VERSION:
            raise ChessNotationError("notation version is unsupported")

    @property
    def notation_id(self) -> str:
        return semantic_id(
            "notation-move-v1",
            {
                "after_fen": self.after_fen,
                "after_position_id": self.after_position_id,
                "after_replay_state_id": self.after_replay_state_id,
                "before_fen": self.before_fen,
                "before_position_id": self.before_position_id,
                "before_replay_state_id": self.before_replay_state_id,
                "capture": self.capture,
                "captured_piece": self.captured_piece,
                "castling": self.castling,
                "check": self.check,
                "checkmate": self.checkmate,
                "en_passant": self.en_passant,
                "match_id": self.match_id,
                "motif_ids": [item.motif_id for item in self.motifs],
                "move_number": self.move_number,
                "mover": self.mover,
                "notation_version": self.notation_version,
                "piece": self.piece,
                "ply": self.ply,
                "promotion_piece": self.promotion_piece,
                "origin": self.origin,
                "san": self.san,
                "target": self.target,
                "uci": self.uci,
            },
        )

    def identity_payload(self) -> dict[str, object]:
        return {
            "after_fen": self.after_fen,
            "after_position_id": self.after_position_id,
            "after_replay_state_id": self.after_replay_state_id,
            "before_fen": self.before_fen,
            "before_position_id": self.before_position_id,
            "before_replay_state_id": self.before_replay_state_id,
            "capture": self.capture,
            "captured_piece": self.captured_piece,
            "castling": self.castling,
            "check": self.check,
            "checkmate": self.checkmate,
            "en_passant": self.en_passant,
            "match_id": self.match_id,
            "motifs": [item.identity_payload() for item in self.motifs],
            "move_number": self.move_number,
            "mover": self.mover,
            "notation_id": self.notation_id,
            "notation_version": self.notation_version,
            "origin": self.origin,
            "piece": self.piece,
            "ply": self.ply,
            "promotion_piece": self.promotion_piece,
            "san": self.san,
            "target": self.target,
            "uci": self.uci,
        }


def _captured_piece(state, uci: str) -> tuple[str | None, bool]:
    origin = _square(uci[:2])
    target = _square(uci[2:4])
    piece = state.board[origin]
    captured = state.board.get(target)
    en_passant = False
    if piece.upper() == "P" and origin[0] != target[0] and captured is None:
        direction = 1 if state.side == "white" else -1
        captured = state.board.get((target[0], target[1] - direction))
        en_passant = captured is not None
    return (_piece_name(captured) if captured is not None else None, en_passant)


def _legal_alternative_origins(state, uci: str, *, ply: int) -> tuple[str, ...]:
    origin_text, target_text = uci[:2], uci[2:4]
    origin = _square(origin_text)
    piece = state.board[origin]
    if piece.upper() == "P":
        return ()
    output: list[str] = []
    for square, candidate_piece in sorted(state.board.items()):
        if square == origin or candidate_piece != piece:
            continue
        candidate = _square_text(square) + target_text
        try:
            _apply_legal_move(state, candidate, ply=ply)
        except ChessClassificationError:
            continue
        output.append(_square_text(square))
    return tuple(output)


def _has_legal_move(state, *, ply: int) -> bool:
    for origin, piece in tuple(state.board.items()):
        if _piece_side(piece) != state.side:
            continue
        for file_index in range(8):
            for rank_index in range(8):
                target = (file_index, rank_index)
                if target == origin:
                    continue
                base = _square_text(origin) + _square_text(target)
                promotions = ("q", "r", "b", "n") if (
                    piece.upper() == "P" and rank_index in {0, 7}
                ) else ("",)
                for promotion in promotions:
                    try:
                        _apply_legal_move(state, base + promotion, ply=ply)
                    except ChessClassificationError:
                        continue
                    return True
    return False


def _san_for_move(state, after, uci: str, *, ply: int) -> tuple[str, bool, bool, str | None]:
    origin_text, target_text = uci[:2], uci[2:4]
    origin, target = _square(origin_text), _square(target_text)
    piece = state.board[origin]
    letter = piece.upper()
    captured_piece, _ = _captured_piece(state, uci)
    capture = captured_piece is not None
    castling: str | None = None
    if letter == "K" and abs(origin[0] - target[0]) == 2:
        castling = "kingside" if target[0] == 6 else "queenside"
        san = "O-O" if castling == "kingside" else "O-O-O"
    elif letter == "P":
        san = (origin_text[0] + "x" if capture else "") + target_text
        if len(uci) == 5:
            san += "=" + uci[4].upper()
    else:
        alternatives = _legal_alternative_origins(state, uci, ply=ply)
        disambiguation = ""
        if alternatives:
            same_file = any(item[0] == origin_text[0] for item in alternatives)
            same_rank = any(item[1] == origin_text[1] for item in alternatives)
            if not same_file:
                disambiguation = origin_text[0]
            elif not same_rank:
                disambiguation = origin_text[1]
            else:
                disambiguation = origin_text
        san = letter + disambiguation + ("x" if capture else "") + target_text
    check = _is_attacked(
        after.board,
        _king_square(after.board, after.side),
        state.side,
    )
    checkmate = check and not _has_legal_move(after, ply=ply + 1)
    if checkmate:
        san += "#"
    elif check:
        san += "+"
    return san, check, checkmate, castling


def _attacked_targets(board: dict[tuple[int, int], str], square, piece: str, side: str):
    targets: list[MotifTarget] = []
    letter = piece.upper()
    candidates: list[tuple[int, int]] = []
    if letter == "P":
        direction = 1 if side == "white" else -1
        candidates = [(square[0] - 1, square[1] + direction), (square[0] + 1, square[1] + direction)]
    elif letter == "N":
        candidates = [
            (square[0] + file_delta, square[1] + rank_delta)
            for file_delta, rank_delta in (
                (1, 2), (2, 1), (-1, 2), (-2, 1),
                (1, -2), (2, -1), (-1, -2), (-2, -1),
            )
        ]
    elif letter == "K":
        candidates = [
            (square[0] + file_delta, square[1] + rank_delta)
            for file_delta in (-1, 0, 1)
            for rank_delta in (-1, 0, 1)
            if file_delta or rank_delta
        ]
    else:
        for file_step, rank_step in _SLIDING_DIRECTIONS.get(letter, ()):
            current = (square[0] + file_step, square[1] + rank_step)
            while 0 <= current[0] < 8 and 0 <= current[1] < 8:
                candidate = board.get(current)
                if candidate is not None:
                    if _piece_side(candidate) != side:
                        candidates.append(current)
                    break
                current = (current[0] + file_step, current[1] + rank_step)
    for candidate in candidates:
        if not (0 <= candidate[0] < 8 and 0 <= candidate[1] < 8):
            continue
        target_piece = board.get(candidate)
        if (
            target_piece is not None
            and _piece_side(target_piece) != side
            and target_piece.upper() != "P"
        ):
            targets.append(MotifTarget(_piece_name(target_piece), _square_text(candidate)))
    return tuple(sorted(targets, key=lambda item: item.square))


def _pin_motifs(after, target, piece: str, *, ply: int) -> tuple[MechanicalMotif, ...]:
    letter = piece.upper()
    if letter not in _SLIDING_DIRECTIONS:
        return ()
    side = _piece_side(piece)
    output: list[MechanicalMotif] = []
    for file_step, rank_step in _SLIDING_DIRECTIONS[letter]:
        current = (target[0] + file_step, target[1] + rank_step)
        interposer: tuple[tuple[int, int], str] | None = None
        while 0 <= current[0] < 8 and 0 <= current[1] < 8:
            found = after.board.get(current)
            if found is not None:
                if _piece_side(found) == side:
                    break
                if interposer is None:
                    if found.upper() == "K":
                        break
                    interposer = (current, found)
                else:
                    if found.upper() == "K":
                        capture = _square_text(target) + _square_text(interposer[0])
                        probe = after.clone()
                        probe.side = side
                        try:
                            _apply_legal_move(probe, capture, ply=ply + 1)
                        except ChessClassificationError:
                            pass
                        else:
                            targets = tuple(
                                sorted(
                                    (
                                        MotifTarget(_piece_name(interposer[1]), _square_text(interposer[0])),
                                        MotifTarget("king", _square_text(current)),
                                    ),
                                    key=lambda item: item.square,
                                )
                            )
                            output.append(
                                MechanicalMotif(
                                    kind="absolute_pin",
                                    attacker_piece=_piece_name(piece),
                                    attacker_square=_square_text(target),
                                    targets=targets,
                                )
                            )
                    break
            current = (current[0] + file_step, current[1] + rank_step)
    return tuple(output)


def _motifs(after, target, piece: str, *, ply: int) -> tuple[MechanicalMotif, ...]:
    output: list[MechanicalMotif] = []
    targets = _attacked_targets(after.board, target, piece, _piece_side(piece))
    if len(targets) >= 2:
        output.append(
            MechanicalMotif(
                kind="geometric_fork",
                attacker_piece=_piece_name(piece),
                attacker_square=_square_text(target),
                targets=targets,
            )
        )
    output.extend(_pin_motifs(after, target, piece, ply=ply))
    return tuple(sorted(output, key=lambda item: item.motif_id))


def replay_uci_notation(
    moves: Iterable[str],
    *,
    match_id: str,
    expected_fens: Sequence[str] | None = None,
) -> tuple[NotationMove, ...]:
    """Legally replay 2..700 UCI plies into SAN and mechanical facts."""

    match_id = require_nonempty(match_id, "match_id")
    if isinstance(moves, (str, bytes)):
        raise ChessNotationError("moves must be an iterable of UCI tokens")
    try:
        values = tuple(islice(iter(moves), MAX_CLASSIFICATION_PLIES + 1))
    except TypeError as exc:
        raise ChessNotationError("moves must be an iterable of UCI tokens") from exc
    if not 2 <= len(values) <= MAX_CLASSIFICATION_PLIES:
        raise ChessNotationError("notation requires between 2 and 700 plies")
    if any(not isinstance(item, str) or not _UCI_RE.fullmatch(item) for item in values):
        raise ChessNotationError("moves contain a malformed UCI token")
    try:
        positions = replay_uci_positions(
            values,
            match_id=match_id,
            expected_fens=expected_fens,
        )
    except ChessClassificationError as exc:
        raise ChessNotationError(str(exc)) from exc

    state = _initial_state()
    output: list[NotationMove] = []
    san_tokens: list[str] = []
    for ply, uci in enumerate(values, start=1):
        origin, target = _square(uci[:2]), _square(uci[2:4])
        piece_token = state.board.get(origin)
        if piece_token is None:
            raise ChessNotationError(f"ply {ply}: moving piece is absent")
        captured_piece, en_passant = _captured_piece(state, uci)
        try:
            after = _apply_legal_move(state, uci, ply=ply)
        except ChessClassificationError as exc:
            raise ChessNotationError(str(exc)) from exc
        san, check, checkmate, castling = _san_for_move(state, after, uci, ply=ply)
        san_tokens.append(san)
        promoted_token = after.board.get(target)
        promotion_piece = _piece_name(promoted_token) if len(uci) == 5 else None
        output.append(
            NotationMove(
                match_id=match_id,
                ply=ply,
                move_number=(ply + 1) // 2,
                mover=state.side,
                uci=uci,
                san=san,
                piece=_piece_name(piece_token),
                origin=uci[:2],
                target=uci[2:4],
                captured_piece=captured_piece,
                capture=captured_piece is not None,
                en_passant=en_passant,
                check=check,
                checkmate=checkmate,
                castling=castling,
                promotion_piece=promotion_piece,
                before_fen=positions[ply - 1].fen,
                after_fen=positions[ply].fen,
                before_position_id=positions[ply - 1].position_id,
                after_position_id=positions[ply].position_id,
                before_replay_state_id=positions[ply - 1].replay_state_id,
                after_replay_state_id=positions[ply].replay_state_id,
                motifs=_motifs(after, target, after.board[target], ply=ply),
            )
        )
        state = after
    try:
        if san_game_to_uci(tuple(san_tokens)) != values:
            raise ChessNotationError("generated SAN did not round-trip to the UCI mainline")
    except SanReplayError as exc:
        raise ChessNotationError("generated SAN failed strict round-trip") from exc
    return tuple(output)


def notation_for_uci_game(
    game: UciGame, *, expected_fens: Sequence[str] | None = None
) -> tuple[NotationMove, ...]:
    if not isinstance(game, UciGame):
        raise ChessNotationError("game must be UciGame")
    return replay_uci_notation(
        game.moves,
        match_id=game.match_id,
        expected_fens=expected_fens,
    )


__all__ = [
    "CHESS_NOTATION_VERSION",
    "MECHANICAL_MOTIF_VERSION",
    "ChessNotationError",
    "MechanicalMotif",
    "MotifTarget",
    "NotationMove",
    "notation_for_uci_game",
    "replay_uci_notation",
]
