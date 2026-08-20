"""Strict dependency-free SAN replay into UCI coordinate moves."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable

from probability_lab.domain import DomainValidationError


SAN_CONVERTER_VERSION = "strict-san-to-uci-v1"
_SAN_RE = re.compile(
    r"^(?P<piece>[KQRBN])?(?P<file>[a-h])?(?P<rank>[1-8])?"
    r"(?P<capture>x)?(?P<target>[a-h][1-8])(?:=(?P<promotion>[QRBN]))?$"
)
_FILES = "abcdefgh"
_RANKS = "12345678"
Square = tuple[int, int]


class SanReplayError(DomainValidationError):
    """A SAN token could not be resolved to one legal move."""


def _square(text: str) -> Square:
    return (_FILES.index(text[0]), _RANKS.index(text[1]))


def _square_text(square: Square) -> str:
    return _FILES[square[0]] + _RANKS[square[1]]


def _side_piece(letter: str, side: str) -> str:
    return letter if side == "white" else letter.lower()


def _piece_side(piece: str) -> str:
    return "white" if piece.isupper() else "black"


def _initial_board() -> dict[Square, str]:
    board: dict[Square, str] = {}
    for file_index, piece in enumerate("RNBQKBNR"):
        board[(file_index, 0)] = piece
        board[(file_index, 1)] = "P"
        board[(file_index, 6)] = "p"
        board[(file_index, 7)] = piece.lower()
    return board


@dataclass(slots=True)
class _State:
    board: dict[Square, str]
    side: str = "white"
    castling: set[str] | None = None
    en_passant: Square | None = None

    def __post_init__(self) -> None:
        if self.castling is None:
            self.castling = set("KQkq")

    def clone(self) -> "_State":
        return _State(dict(self.board), self.side, set(self.castling or ()), self.en_passant)


def _path_clear(board: dict[Square, str], origin: Square, target: Square) -> bool:
    delta_file = target[0] - origin[0]
    delta_rank = target[1] - origin[1]
    step_file = 0 if delta_file == 0 else (1 if delta_file > 0 else -1)
    step_rank = 0 if delta_rank == 0 else (1 if delta_rank > 0 else -1)
    square = (origin[0] + step_file, origin[1] + step_rank)
    while square != target:
        if square in board:
            return False
        square = (square[0] + step_file, square[1] + step_rank)
    return True


def _piece_reaches(
    board: dict[Square, str], piece: str, origin: Square, target: Square
) -> bool:
    delta_file = abs(target[0] - origin[0])
    delta_rank = abs(target[1] - origin[1])
    letter = piece.upper()
    if letter == "N":
        return (delta_file, delta_rank) in {(1, 2), (2, 1)}
    if letter == "K":
        return max(delta_file, delta_rank) == 1
    if letter == "B":
        return delta_file == delta_rank and delta_file > 0 and _path_clear(board, origin, target)
    if letter == "R":
        return (
            ((delta_file == 0) != (delta_rank == 0))
            and _path_clear(board, origin, target)
        )
    if letter == "Q":
        straight = (delta_file == 0) != (delta_rank == 0)
        diagonal = delta_file == delta_rank and delta_file > 0
        return (straight or diagonal) and _path_clear(board, origin, target)
    return False


def _is_attacked(board: dict[Square, str], target: Square, by_side: str) -> bool:
    pawn = _side_piece("P", by_side)
    pawn_direction = 1 if by_side == "white" else -1
    for file_delta in (-1, 1):
        origin = (target[0] - file_delta, target[1] - pawn_direction)
        if board.get(origin) == pawn:
            return True
    knight = _side_piece("N", by_side)
    for file_delta, rank_delta in (
        (1, 2),
        (2, 1),
        (-1, 2),
        (-2, 1),
        (1, -2),
        (2, -1),
        (-1, -2),
        (-2, -1),
    ):
        if board.get((target[0] + file_delta, target[1] + rank_delta)) == knight:
            return True
    king = _side_piece("K", by_side)
    for file_delta in (-1, 0, 1):
        for rank_delta in (-1, 0, 1):
            if (file_delta or rank_delta) and board.get(
                (target[0] + file_delta, target[1] + rank_delta)
            ) == king:
                return True
    for file_delta, rank_delta, attackers in (
        (1, 0, "RQ"),
        (-1, 0, "RQ"),
        (0, 1, "RQ"),
        (0, -1, "RQ"),
        (1, 1, "BQ"),
        (1, -1, "BQ"),
        (-1, 1, "BQ"),
        (-1, -1, "BQ"),
    ):
        square = (target[0] + file_delta, target[1] + rank_delta)
        while 0 <= square[0] < 8 and 0 <= square[1] < 8:
            piece = board.get(square)
            if piece is not None:
                if _piece_side(piece) == by_side and piece.upper() in attackers:
                    return True
                break
            square = (square[0] + file_delta, square[1] + rank_delta)
    return False


def _king_square(board: dict[Square, str], side: str) -> Square:
    king = _side_piece("K", side)
    squares = [square for square, piece in board.items() if piece == king]
    if len(squares) != 1:
        raise SanReplayError("replayed board does not contain exactly one king per side")
    return squares[0]


def _remove_castling_for_square(castling: set[str], square: Square) -> None:
    for corner, right in (
        ((0, 0), "Q"),
        ((7, 0), "K"),
        ((0, 7), "q"),
        ((7, 7), "k"),
    ):
        if square == corner:
            castling.discard(right)


def _apply(
    state: _State,
    origin: Square,
    target: Square,
    *,
    promotion: str | None = None,
    castle_rook: tuple[Square, Square] | None = None,
) -> _State:
    result = state.clone()
    piece = result.board.pop(origin)
    captured = result.board.get(target)
    if piece.upper() == "P" and target == state.en_passant and captured is None:
        direction = 1 if state.side == "white" else -1
        result.board.pop((target[0], target[1] - direction), None)
    if captured is not None:
        _remove_castling_for_square(result.castling or set(), target)
    result.board[target] = _side_piece(promotion, state.side) if promotion else piece
    if castle_rook is not None:
        rook_origin, rook_target = castle_rook
        result.board[rook_target] = result.board.pop(rook_origin)
    if piece.upper() == "K":
        for right in ("K", "Q") if state.side == "white" else ("k", "q"):
            (result.castling or set()).discard(right)
    if piece.upper() == "R":
        _remove_castling_for_square(result.castling or set(), origin)
    result.en_passant = None
    if piece.upper() == "P" and abs(target[1] - origin[1]) == 2:
        result.en_passant = (origin[0], (origin[1] + target[1]) // 2)
    result.side = "black" if state.side == "white" else "white"
    return result


def _legal_after(state: _State, candidate: _State) -> bool:
    return not _is_attacked(
        candidate.board,
        _king_square(candidate.board, state.side),
        "black" if state.side == "white" else "white",
    )


def _castle(state: _State, queenside: bool) -> tuple[str, _State]:
    rank = 0 if state.side == "white" else 7
    right = ("Q" if queenside else "K") if state.side == "white" else (
        "q" if queenside else "k"
    )
    if right not in (state.castling or set()):
        raise SanReplayError("SAN castle is unavailable in the replayed position")
    king_origin = (4, rank)
    rook_origin = ((0 if queenside else 7), rank)
    king_target = ((2 if queenside else 6), rank)
    rook_target = ((3 if queenside else 5), rank)
    expected_king = _side_piece("K", state.side)
    expected_rook = _side_piece("R", state.side)
    if state.board.get(king_origin) != expected_king or state.board.get(rook_origin) != expected_rook:
        raise SanReplayError("SAN castle pieces are not on their expected squares")
    empty_files = (1, 2, 3) if queenside else (5, 6)
    if any((file_index, rank) in state.board for file_index in empty_files):
        raise SanReplayError("SAN castle path is blocked")
    opponent = "black" if state.side == "white" else "white"
    transit = (3, rank) if queenside else (5, rank)
    if any(_is_attacked(state.board, square, opponent) for square in (king_origin, transit)):
        raise SanReplayError("SAN castle crosses an attacked square")
    candidate = _apply(
        state,
        king_origin,
        king_target,
        castle_rook=(rook_origin, rook_target),
    )
    if not _legal_after(state, candidate):
        raise SanReplayError("SAN castle leaves the king in check")
    return _square_text(king_origin) + _square_text(king_target), candidate


def _pawn_candidate(
    state: _State,
    origin: Square,
    target: Square,
    *,
    capture: bool,
) -> bool:
    direction = 1 if state.side == "white" else -1
    delta_file = target[0] - origin[0]
    delta_rank = target[1] - origin[1]
    target_piece = state.board.get(target)
    if capture:
        return (
            abs(delta_file) == 1
            and delta_rank == direction
            and (
                (target_piece is not None and _piece_side(target_piece) != state.side)
                or (target == state.en_passant and target_piece is None)
            )
        )
    if delta_file != 0 or target_piece is not None:
        return False
    if delta_rank == direction:
        return True
    home_rank = 1 if state.side == "white" else 6
    intermediate = (origin[0], origin[1] + direction)
    return (
        origin[1] == home_rank
        and delta_rank == 2 * direction
        and intermediate not in state.board
    )


def _resolve_standard(state: _State, token: str) -> tuple[str, _State]:
    match = _SAN_RE.fullmatch(token)
    if match is None:
        raise SanReplayError(f"unsupported SAN token: {token}")
    piece_letter = match.group("piece") or "P"
    disambiguation_file = match.group("file")
    disambiguation_rank = match.group("rank")
    capture = match.group("capture") is not None
    target = _square(match.group("target"))
    promotion = match.group("promotion")
    if piece_letter == "P":
        if capture and disambiguation_file is None:
            raise SanReplayError("SAN pawn capture omitted its origin file")
        if not capture and (disambiguation_file or disambiguation_rank):
            raise SanReplayError("SAN pawn push contains invalid disambiguation")
    elif promotion is not None:
        raise SanReplayError("only a pawn may promote")
    target_piece = state.board.get(target)
    if target_piece is not None and _piece_side(target_piece) == state.side:
        raise SanReplayError("SAN target contains a friendly piece")
    candidates: list[tuple[Square, _State]] = []
    expected_piece = _side_piece(piece_letter, state.side)
    for origin, piece in sorted(state.board.items()):
        if piece != expected_piece:
            continue
        if disambiguation_file is not None and origin[0] != _FILES.index(disambiguation_file):
            continue
        if disambiguation_rank is not None and origin[1] != _RANKS.index(disambiguation_rank):
            continue
        if piece_letter == "P":
            if not _pawn_candidate(state, origin, target, capture=capture):
                continue
            final_rank = 7 if state.side == "white" else 0
            if (target[1] == final_rank) != (promotion is not None):
                continue
        else:
            if capture != (target_piece is not None):
                continue
            if not _piece_reaches(state.board, piece, origin, target):
                continue
        candidate = _apply(state, origin, target, promotion=promotion)
        if _legal_after(state, candidate):
            candidates.append((origin, candidate))
    if len(candidates) != 1:
        raise SanReplayError(
            f"SAN token resolved to {len(candidates)} legal moves instead of one: {token}"
        )
    origin, candidate = candidates[0]
    uci = _square_text(origin) + _square_text(target)
    if promotion is not None:
        uci += promotion.lower()
    return uci, candidate


def san_game_to_uci(tokens: Iterable[str]) -> tuple[str, ...]:
    moves = tuple(tokens)
    if not 2 <= len(moves) <= 700:
        raise SanReplayError("SAN game must contain between 2 and 700 plies")
    state = _State(_initial_board())
    converted: list[str] = []
    for ply, raw_token in enumerate(moves, start=1):
        if not isinstance(raw_token, str) or not raw_token:
            raise SanReplayError(f"ply {ply}: SAN token must be non-empty text")
        token = raw_token
        while token and token[-1] in "+#":
            token = token[:-1]
        normalized = token.replace("0", "O")
        if normalized in {"O-O", "O-O-O"}:
            uci, candidate = _castle(state, normalized == "O-O-O")
        else:
            uci, candidate = _resolve_standard(state, normalized)
        claimed_check = raw_token.endswith(("+", "#"))
        opponent = candidate.side
        actual_check = _is_attacked(
            candidate.board,
            _king_square(candidate.board, opponent),
            state.side,
        )
        if claimed_check != actual_check:
            raise SanReplayError(f"ply {ply}: SAN check marker does not match the board")
        converted.append(uci)
        state = candidate
    return tuple(converted)
