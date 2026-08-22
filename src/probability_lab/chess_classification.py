"""Deterministic standard-chess replay and board-position vocabulary.

This module deliberately does not evaluate chess positions.  It converts a
validated UCI mainline into reproducible board facts which later profile and
probability layers can aggregate without invoking Stockfish or a network
source.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
import re
from typing import TYPE_CHECKING, Iterable, Sequence

from probability_lab.canonical import semantic_id
from probability_lab.domain import DomainValidationError, require_nonempty
from probability_lab.stockfish import UciGame

if TYPE_CHECKING:
    from probability_lab.performance import PerformanceGameAnalysis


CHESS_POSITION_CLASSIFIER_VERSION = "standard-board-facts-v1"
CHESS_POSITION_ID_VERSION = "standard-position-epd-v1"
CHESS_REPLAY_STATE_ID_VERSION = "standard-replay-state-v1"
MAX_CLASSIFICATION_PLIES = 700
MAX_FEN_TEXT = 160
MAX_STANDARD_LEGAL_MOVES = 218

_FILES = "abcdefgh"
_RANKS = "12345678"
_UCI_RE = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$")
_PIECE_VALUES = {"P": 1, "N": 3, "B": 3, "R": 5, "Q": 9, "K": 0}
_COUNT_FIELDS = ("pawns", "knights", "bishops", "rooks", "queens")

Square = tuple[int, int]


class ChessClassificationError(DomainValidationError):
    """A UCI mainline or aligned position stream violated the contract."""


def _positive_bounded_integer(value: int, field_name: str, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= maximum:
        raise ChessClassificationError(
            f"{field_name} must be an integer from 0 to {maximum}"
        )
    return value


@dataclass(frozen=True, slots=True)
class SidePositionFacts:
    """Mechanical board facts from one side's perspective."""

    side: str
    king_square: str
    pawns: int
    knights: int
    bishops: int
    rooks: int
    queens: int
    material_points: int
    non_pawn_material_points: int
    doubled_pawn_excess: int
    isolated_pawns: int
    passed_pawns: int
    pawn_islands: int
    king_pawn_shield: int
    friendly_pawnless_king_files: int
    king_in_check: bool
    castling_status: str

    def __post_init__(self) -> None:
        if self.side not in {"white", "black"}:
            raise ChessClassificationError("side facts require white or black")
        if not re.fullmatch(r"[a-h][1-8]", self.king_square):
            raise ChessClassificationError("king_square must be an algebraic square")
        for name in _COUNT_FIELDS:
            maximum = 8 if name == "pawns" else 10
            _positive_bounded_integer(getattr(self, name), name, maximum)
        _positive_bounded_integer(self.material_points, "material_points", 103)
        _positive_bounded_integer(
            self.non_pawn_material_points, "non_pawn_material_points", 95
        )
        for name, maximum in (
            ("doubled_pawn_excess", 7),
            ("isolated_pawns", 8),
            ("passed_pawns", 8),
            ("pawn_islands", 8),
            ("king_pawn_shield", 3),
            ("friendly_pawnless_king_files", 3),
        ):
            _positive_bounded_integer(getattr(self, name), name, maximum)
        if not isinstance(self.king_in_check, bool):
            raise ChessClassificationError("king_in_check must be boolean")
        if self.castling_status not in {
            "both_available",
            "kingside_available",
            "queenside_available",
            "no_rights",
            "castled_kingside",
            "castled_queenside",
        }:
            raise ChessClassificationError("castling_status is unsupported")


@dataclass(frozen=True, slots=True)
class PositionFacts:
    """Facts for one legally replayed position, including the initial board."""

    match_id: str
    position_index: int
    position_id: str
    replay_state_id: str
    position_key: str
    fen: str
    side_to_move: str
    castling_rights: str
    en_passant_square: str
    halfmove_clock: int
    fullmove_number: int
    phase: str
    phase_rule: str
    white: SidePositionFacts
    black: SidePositionFacts

    def __post_init__(self) -> None:
        require_nonempty(self.match_id, "match_id")
        _positive_bounded_integer(
            self.position_index, "position_index", MAX_CLASSIFICATION_PLIES
        )
        for value, prefix, field_name in (
            (self.position_id, f"{CHESS_POSITION_ID_VERSION}:", "position_id"),
            (
                self.replay_state_id,
                f"{CHESS_REPLAY_STATE_ID_VERSION}:",
                "replay_state_id",
            ),
        ):
            if not isinstance(value, str) or not re.fullmatch(
                re.escape(prefix) + r"[0-9a-f]{64}", value
            ):
                raise ChessClassificationError(f"{field_name} is malformed")
        if not isinstance(self.position_key, str) or len(self.position_key.split()) != 4:
            raise ChessClassificationError("position_key must be a four-field EPD")
        if not isinstance(self.fen, str) or not 1 <= len(self.fen) <= MAX_FEN_TEXT:
            raise ChessClassificationError("fen is missing or too long")
        if self.side_to_move not in {"white", "black"}:
            raise ChessClassificationError("side_to_move must be white or black")
        if self.castling_rights != "-" and (
            not self.castling_rights
            or any(right not in "KQkq" for right in self.castling_rights)
            or self.castling_rights != "".join(
                right for right in "KQkq" if right in self.castling_rights
            )
        ):
            raise ChessClassificationError("castling_rights are malformed")
        if self.en_passant_square != "-" and not re.fullmatch(
            r"[a-h][36]", self.en_passant_square
        ):
            raise ChessClassificationError("en_passant_square is malformed")
        if self.en_passant_square != "-":
            expected_rank = "6" if self.side_to_move == "white" else "3"
            if self.en_passant_square[1] != expected_rank:
                raise ChessClassificationError(
                    "en_passant_square rank disagrees with side to move"
                )
            if self.halfmove_clock != 0:
                raise ChessClassificationError(
                    "an en-passant position must have a zero halfmove clock"
                )
        _positive_bounded_integer(self.halfmove_clock, "halfmove_clock", 700)
        if (
            isinstance(self.fullmove_number, bool)
            or not isinstance(self.fullmove_number, int)
            or not 1 <= self.fullmove_number <= 351
        ):
            raise ChessClassificationError("fullmove_number is outside its bound")
        if self.phase not in {"opening", "middlegame", "endgame"}:
            raise ChessClassificationError("phase is unsupported")
        require_nonempty(self.phase_rule, "phase_rule")
        if self.white.side != "white" or self.black.side != "black":
            raise ChessClassificationError("side facts are assigned to the wrong color")
        _validate_position_facts_content(self)


@dataclass(slots=True)
class _BoardState:
    board: dict[Square, str]
    side: str
    castling: set[str]
    en_passant: Square | None
    halfmove_clock: int
    fullmove_number: int
    white_castled: str | None = None
    black_castled: str | None = None

    def clone(self) -> "_BoardState":
        return _BoardState(
            board=dict(self.board),
            side=self.side,
            castling=set(self.castling),
            en_passant=self.en_passant,
            halfmove_clock=self.halfmove_clock,
            fullmove_number=self.fullmove_number,
            white_castled=self.white_castled,
            black_castled=self.black_castled,
        )


def _initial_state() -> _BoardState:
    board: dict[Square, str] = {}
    for file_index, piece in enumerate("RNBQKBNR"):
        board[(file_index, 0)] = piece
        board[(file_index, 1)] = "P"
        board[(file_index, 6)] = "p"
        board[(file_index, 7)] = piece.lower()
    return _BoardState(board, "white", set("KQkq"), None, 0, 1)


def _square(text: str) -> Square:
    return (_FILES.index(text[0]), _RANKS.index(text[1]))


def _square_text(square: Square) -> str:
    return _FILES[square[0]] + _RANKS[square[1]]


def _piece_side(piece: str) -> str:
    return "white" if piece.isupper() else "black"


def _side_piece(letter: str, side: str) -> str:
    return letter if side == "white" else letter.lower()


def _opponent(side: str) -> str:
    return "black" if side == "white" else "white"


def _path_clear(board: dict[Square, str], origin: Square, target: Square) -> bool:
    file_delta = target[0] - origin[0]
    rank_delta = target[1] - origin[1]
    file_step = 0 if file_delta == 0 else (1 if file_delta > 0 else -1)
    rank_step = 0 if rank_delta == 0 else (1 if rank_delta > 0 else -1)
    current = (origin[0] + file_step, origin[1] + rank_step)
    while current != target:
        if current in board:
            return False
        current = (current[0] + file_step, current[1] + rank_step)
    return True


def _piece_reaches(
    board: dict[Square, str], piece: str, origin: Square, target: Square
) -> bool:
    file_delta = abs(target[0] - origin[0])
    rank_delta = abs(target[1] - origin[1])
    letter = piece.upper()
    if letter == "N":
        return (file_delta, rank_delta) in {(1, 2), (2, 1)}
    if letter == "K":
        return max(file_delta, rank_delta) == 1
    if letter == "B":
        return file_delta == rank_delta and file_delta > 0 and _path_clear(
            board, origin, target
        )
    if letter == "R":
        return ((file_delta == 0) != (rank_delta == 0)) and _path_clear(
            board, origin, target
        )
    if letter == "Q":
        straight = (file_delta == 0) != (rank_delta == 0)
        diagonal = file_delta == rank_delta and file_delta > 0
        return (straight or diagonal) and _path_clear(board, origin, target)
    return False


def _king_square(board: dict[Square, str], side: str) -> Square:
    king = _side_piece("K", side)
    squares = [square for square, piece in board.items() if piece == king]
    if len(squares) != 1:
        raise ChessClassificationError("board must contain exactly one king per side")
    return squares[0]


def _is_attacked(board: dict[Square, str], target: Square, by_side: str) -> bool:
    pawn = _side_piece("P", by_side)
    direction = 1 if by_side == "white" else -1
    for file_delta in (-1, 1):
        if board.get((target[0] - file_delta, target[1] - direction)) == pawn:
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
        current = (target[0] + file_delta, target[1] + rank_delta)
        while 0 <= current[0] < 8 and 0 <= current[1] < 8:
            piece = board.get(current)
            if piece is not None:
                if _piece_side(piece) == by_side and piece.upper() in attackers:
                    return True
                break
            current = (current[0] + file_delta, current[1] + rank_delta)
    return False


def _remove_rook_right(castling: set[str], square: Square) -> None:
    for corner, right in (
        ((0, 0), "Q"),
        ((7, 0), "K"),
        ((0, 7), "q"),
        ((7, 7), "k"),
    ):
        if square == corner:
            castling.discard(right)


def _apply_legal_move(state: _BoardState, raw_move: str, *, ply: int) -> _BoardState:
    if not isinstance(raw_move, str) or not _UCI_RE.fullmatch(raw_move):
        raise ChessClassificationError(f"ply {ply}: invalid UCI move token")
    origin = _square(raw_move[:2])
    target = _square(raw_move[2:4])
    promotion = raw_move[4:] or None
    if origin == target:
        raise ChessClassificationError(f"ply {ply}: origin and target are identical")
    piece = state.board.get(origin)
    if piece is None or _piece_side(piece) != state.side:
        raise ChessClassificationError(f"ply {ply}: origin has no moving-side piece")
    target_piece = state.board.get(target)
    if target_piece is not None and _piece_side(target_piece) == state.side:
        raise ChessClassificationError(f"ply {ply}: target contains a friendly piece")
    if target_piece is not None and target_piece.upper() == "K":
        raise ChessClassificationError(f"ply {ply}: a king cannot be captured")

    letter = piece.upper()
    file_delta = target[0] - origin[0]
    rank_delta = target[1] - origin[1]
    is_capture = target_piece is not None
    en_passant_capture: Square | None = None
    castle_rook: tuple[Square, Square, str] | None = None

    if letter == "P":
        direction = 1 if state.side == "white" else -1
        home_rank = 1 if state.side == "white" else 6
        final_rank = 7 if state.side == "white" else 0
        if file_delta == 0 and target_piece is None:
            if rank_delta == direction:
                pass
            elif (
                origin[1] == home_rank
                and rank_delta == 2 * direction
                and (origin[0], origin[1] + direction) not in state.board
            ):
                pass
            else:
                raise ChessClassificationError(f"ply {ply}: illegal pawn push")
        elif abs(file_delta) == 1 and rank_delta == direction:
            if target_piece is None:
                if target != state.en_passant:
                    raise ChessClassificationError(f"ply {ply}: illegal pawn capture")
                en_passant_capture = (target[0], target[1] - direction)
                expected = _side_piece("P", _opponent(state.side))
                if state.board.get(en_passant_capture) != expected:
                    raise ChessClassificationError(
                        f"ply {ply}: en-passant target has no capturable pawn"
                    )
                is_capture = True
        else:
            raise ChessClassificationError(f"ply {ply}: illegal pawn move")
        if (target[1] == final_rank) != (promotion is not None):
            raise ChessClassificationError(f"ply {ply}: pawn promotion marker mismatch")
    else:
        if promotion is not None:
            raise ChessClassificationError(f"ply {ply}: only pawns may promote")
        if letter == "K" and origin in {(4, 0), (4, 7)} and abs(file_delta) == 2:
            rank = 0 if state.side == "white" else 7
            if target[1] != rank or target[0] not in {2, 6}:
                raise ChessClassificationError(f"ply {ply}: illegal castle target")
            queenside = target[0] == 2
            right = (
                ("Q" if queenside else "K")
                if state.side == "white"
                else ("q" if queenside else "k")
            )
            if right not in state.castling:
                raise ChessClassificationError(f"ply {ply}: castling right is unavailable")
            rook_origin = ((0 if queenside else 7), rank)
            rook_target = ((3 if queenside else 5), rank)
            if state.board.get(rook_origin) != _side_piece("R", state.side):
                raise ChessClassificationError(f"ply {ply}: castling rook is unavailable")
            empty_files = (1, 2, 3) if queenside else (5, 6)
            if any((file_index, rank) in state.board for file_index in empty_files):
                raise ChessClassificationError(f"ply {ply}: castling path is blocked")
            opponent = _opponent(state.side)
            transit = (3 if queenside else 5, rank)
            if any(
                _is_attacked(state.board, square, opponent)
                for square in (origin, transit)
            ):
                raise ChessClassificationError(
                    f"ply {ply}: castling begins in or crosses check"
                )
            castle_rook = (rook_origin, rook_target, "queenside" if queenside else "kingside")
        elif not _piece_reaches(state.board, piece, origin, target):
            raise ChessClassificationError(f"ply {ply}: piece cannot reach target")

    result = state.clone()
    result.board.pop(origin)
    if en_passant_capture is not None:
        result.board.pop(en_passant_capture)
    if target_piece is not None:
        result.board.pop(target)
        _remove_rook_right(result.castling, target)
    result.board[target] = _side_piece(promotion.upper(), state.side) if promotion else piece
    if castle_rook is not None:
        rook_origin, rook_target, castle_side = castle_rook
        result.board[rook_target] = result.board.pop(rook_origin)
        if state.side == "white":
            result.white_castled = castle_side
        else:
            result.black_castled = castle_side
    if letter == "K":
        for right in (("K", "Q") if state.side == "white" else ("k", "q")):
            result.castling.discard(right)
    elif letter == "R":
        _remove_rook_right(result.castling, origin)

    result.en_passant = None
    if letter == "P" and abs(rank_delta) == 2:
        result.en_passant = (origin[0], (origin[1] + target[1]) // 2)
    result.halfmove_clock = 0 if letter == "P" or is_capture else state.halfmove_clock + 1
    if state.side == "black":
        result.fullmove_number += 1
    moving_side = state.side
    result.side = _opponent(state.side)
    if _is_attacked(result.board, _king_square(result.board, moving_side), result.side):
        raise ChessClassificationError(f"ply {ply}: move leaves its king in check")
    _king_square(result.board, result.side)
    return result


def _piece_placement(board: dict[Square, str]) -> str:
    ranks: list[str] = []
    for rank in range(7, -1, -1):
        run = 0
        output: list[str] = []
        for file_index in range(8):
            piece = board.get((file_index, rank))
            if piece is None:
                run += 1
            else:
                if run:
                    output.append(str(run))
                    run = 0
                output.append(piece)
        if run:
            output.append(str(run))
        ranks.append("".join(output))
    return "/".join(ranks)


def _castling_text(castling: set[str]) -> str:
    text = "".join(right for right in "KQkq" if right in castling)
    return text or "-"


def _legal_en_passant_text(state: _BoardState) -> str:
    """Return EPD's legal-only en-passant field.

    The serialized Stockfish-compatible FEN and EPD/opening identity retain a
    double-push target only when the side to move has a legal en-passant
    capture.  The internal state still keeps the raw target so the next move
    can be validated.  This matches chess position equivalence and lets
    different move orders converge safely.
    """

    target = state.en_passant
    if target is None:
        return "-"
    direction = 1 if state.side == "white" else -1
    origin_rank = target[1] - direction
    for origin_file in (target[0] - 1, target[0] + 1):
        if not 0 <= origin_file < 8:
            continue
        origin = (origin_file, origin_rank)
        if state.board.get(origin) != _side_piece("P", state.side):
            continue
        move = _square_text(origin) + _square_text(target)
        try:
            _apply_legal_move(state, move, ply=0)
        except ChessClassificationError:
            continue
        return _square_text(target)
    return "-"


def _fen_and_position_key(state: _BoardState) -> tuple[str, str]:
    placement = _piece_placement(state.board)
    side = "w" if state.side == "white" else "b"
    castling = _castling_text(state.castling)
    legal_en_passant = _legal_en_passant_text(state)
    fen = (
        f"{placement} {side} {castling} {legal_en_passant} "
        f"{state.halfmove_clock} {state.fullmove_number}"
    )
    position_key = f"{placement} {side} {castling} {legal_en_passant}"
    return fen, position_key


def _pawn_facts(
    board: dict[Square, str], side: str, king: Square
) -> tuple[int, int, int, int, int, int]:
    pawn = _side_piece("P", side)
    opponent_pawn = _side_piece("P", _opponent(side))
    pawns = sorted(square for square, piece in board.items() if piece == pawn)
    counts_by_file = [sum(square[0] == file_index for square in pawns) for file_index in range(8)]
    doubled_excess = sum(max(0, count - 1) for count in counts_by_file)
    isolated = sum(
        1
        for file_index, _rank in pawns
        if not any(
            0 <= adjacent < 8 and counts_by_file[adjacent]
            for adjacent in (file_index - 1, file_index + 1)
        )
    )
    passed = 0
    for file_index, rank in pawns:
        blocking_files = {candidate for candidate in (file_index - 1, file_index, file_index + 1) if 0 <= candidate < 8}
        enemy_ahead = any(
            piece == opponent_pawn
            and square[0] in blocking_files
            and ((square[1] > rank) if side == "white" else (square[1] < rank))
            for square, piece in board.items()
        )
        if not enemy_ahead:
            passed += 1
    occupied_files = [index for index, count in enumerate(counts_by_file) if count]
    islands = sum(
        1 for index in occupied_files if index == 0 or counts_by_file[index - 1] == 0
    )
    shield_rank = king[1] + (1 if side == "white" else -1)
    shield = 0
    if 0 <= shield_rank < 8:
        shield = sum(
            board.get((file_index, shield_rank)) == pawn
            for file_index in range(max(0, king[0] - 1), min(7, king[0] + 1) + 1)
        )
    king_files = range(max(0, king[0] - 1), min(7, king[0] + 1) + 1)
    pawnless = sum(counts_by_file[file_index] == 0 for file_index in king_files)
    return doubled_excess, isolated, passed, islands, shield, pawnless


def _castling_status(state: _BoardState, side: str) -> str:
    castled = state.white_castled if side == "white" else state.black_castled
    if castled is not None:
        return f"castled_{castled}"
    kingside = "K" if side == "white" else "k"
    queenside = "Q" if side == "white" else "q"
    if kingside in state.castling and queenside in state.castling:
        return "both_available"
    if kingside in state.castling:
        return "kingside_available"
    if queenside in state.castling:
        return "queenside_available"
    return "no_rights"


def _side_facts(state: _BoardState, side: str) -> SidePositionFacts:
    pieces = [piece for piece in state.board.values() if _piece_side(piece) == side]
    counts = {letter: sum(piece.upper() == letter for piece in pieces) for letter in _PIECE_VALUES}
    king = _king_square(state.board, side)
    doubled, isolated, passed, islands, shield, pawnless = _pawn_facts(
        state.board, side, king
    )
    material = sum(_PIECE_VALUES[piece.upper()] for piece in pieces)
    non_pawn = sum(
        _PIECE_VALUES[piece.upper()] for piece in pieces if piece.upper() not in {"P", "K"}
    )
    return SidePositionFacts(
        side=side,
        king_square=_square_text(king),
        pawns=counts["P"],
        knights=counts["N"],
        bishops=counts["B"],
        rooks=counts["R"],
        queens=counts["Q"],
        material_points=material,
        non_pawn_material_points=non_pawn,
        doubled_pawn_excess=doubled,
        isolated_pawns=isolated,
        passed_pawns=passed,
        pawn_islands=islands,
        king_pawn_shield=shield,
        friendly_pawnless_king_files=pawnless,
        king_in_check=_is_attacked(state.board, king, _opponent(side)),
        castling_status=_castling_status(state, side),
    )


def _board_from_placement(placement: str) -> dict[Square, str]:
    ranks = placement.split("/")
    if len(ranks) != 8:
        raise ChessClassificationError("FEN piece placement must contain eight ranks")
    board: dict[Square, str] = {}
    for fen_rank, rank_text in enumerate(ranks):
        board_rank = 7 - fen_rank
        file_index = 0
        for character in rank_text:
            if character in "12345678":
                file_index += int(character)
            elif character in "PNBRQKpnbrqk":
                if file_index >= 8:
                    raise ChessClassificationError("FEN rank exceeds eight files")
                board[(file_index, board_rank)] = character
                file_index += 1
            else:
                raise ChessClassificationError("FEN piece placement contains invalid text")
        if file_index != 8:
            raise ChessClassificationError("FEN rank does not contain eight files")
    if len(board) > 32:
        raise ChessClassificationError("FEN contains more than 32 pieces")
    for side in ("white", "black"):
        pieces = [piece for piece in board.values() if _piece_side(piece) == side]
        if len(pieces) > 16:
            raise ChessClassificationError("FEN contains more than 16 pieces for one side")
        _king_square(board, side)
    if any(
        piece.upper() == "P" and square[1] in {0, 7}
        for square, piece in board.items()
    ):
        raise ChessClassificationError("FEN contains an unpromoted pawn on a final rank")
    return board


def _validate_position_facts_content(facts: PositionFacts) -> None:
    fields = facts.fen.split(" ")
    if len(fields) != 6 or any(not field for field in fields):
        raise ChessClassificationError("fen must contain exactly six fields")
    placement, side_text, castling, en_passant, halfmove, fullmove = fields
    if facts.position_key != " ".join(fields[:4]):
        raise ChessClassificationError("position_key disagrees with fen")
    if semantic_id(CHESS_POSITION_ID_VERSION, {"epd": facts.position_key}) != facts.position_id:
        raise ChessClassificationError("position_id disagrees with position_key")
    expected_side = "white" if side_text == "w" else "black" if side_text == "b" else None
    if expected_side != facts.side_to_move:
        raise ChessClassificationError("side_to_move disagrees with fen")
    if castling != facts.castling_rights or en_passant != facts.en_passant_square:
        raise ChessClassificationError("position state fields disagree with fen")
    try:
        parsed_halfmove = int(halfmove)
        parsed_fullmove = int(fullmove)
    except ValueError as exc:
        raise ChessClassificationError("fen move counters must be integers") from exc
    if (
        parsed_halfmove != facts.halfmove_clock
        or parsed_fullmove != facts.fullmove_number
    ):
        raise ChessClassificationError("position counters disagree with fen")
    if facts.fullmove_number != facts.position_index // 2 + 1:
        raise ChessClassificationError("fullmove_number disagrees with position_index")
    expected_index_side = "white" if facts.position_index % 2 == 0 else "black"
    if facts.side_to_move != expected_index_side or facts.halfmove_clock > facts.position_index:
        raise ChessClassificationError("position chronology is internally inconsistent")

    board = _board_from_placement(placement)
    parsed_castling = set() if castling == "-" else set(castling)
    for right, king_square, rook_square, king, rook in (
        ("K", (4, 0), (7, 0), "K", "R"),
        ("Q", (4, 0), (0, 0), "K", "R"),
        ("k", (4, 7), (7, 7), "k", "r"),
        ("q", (4, 7), (0, 7), "k", "r"),
    ):
        if right in parsed_castling and (
            board.get(king_square) != king or board.get(rook_square) != rook
        ):
            raise ChessClassificationError("castling right lacks its home king or rook")
    parsed_en_passant = None if en_passant == "-" else _square(en_passant)
    white_castled = (
        facts.white.castling_status.removeprefix("castled_")
        if facts.white.castling_status.startswith("castled_")
        else None
    )
    black_castled = (
        facts.black.castling_status.removeprefix("castled_")
        if facts.black.castling_status.startswith("castled_")
        else None
    )
    state = _BoardState(
        board=board,
        side=facts.side_to_move,
        castling=parsed_castling,
        en_passant=parsed_en_passant,
        halfmove_clock=facts.halfmove_clock,
        fullmove_number=facts.fullmove_number,
        white_castled=white_castled,
        black_castled=black_castled,
    )
    if _legal_en_passant_text(state) != en_passant:
        raise ChessClassificationError("fen en-passant field is not a legal capture")
    side_that_just_moved = _opponent(state.side)
    if _is_attacked(
        state.board,
        _king_square(state.board, side_that_just_moved),
        state.side,
    ):
        raise ChessClassificationError("fen leaves the side that just moved in check")
    if _side_facts(state, "white") != facts.white or _side_facts(state, "black") != facts.black:
        raise ChessClassificationError("side facts disagree with fen")
    phase, phase_rule = _phase(facts.position_index, facts.white, facts.black)
    if (phase, phase_rule) != (facts.phase, facts.phase_rule):
        raise ChessClassificationError("phase facts disagree with material and ply")
    expected_replay_id = semantic_id(
        CHESS_REPLAY_STATE_ID_VERSION,
        {
            "fen": facts.fen,
            "white_castled": white_castled,
            "black_castled": black_castled,
        },
    )
    if expected_replay_id != facts.replay_state_id:
        raise ChessClassificationError("replay_state_id disagrees with replay facts")


def _phase(position_index: int, white: SidePositionFacts, black: SidePositionFacts) -> tuple[str, str]:
    non_pawn = white.non_pawn_material_points + black.non_pawn_material_points
    queens = white.queens + black.queens
    if non_pawn <= 14 or (queens == 0 and non_pawn <= 26):
        return "endgame", "non_pawn_material_v1"
    if position_index <= 20 and non_pawn >= 46:
        return "opening", "early_high_material_v1"
    return "middlegame", "default_v1"


def _position_facts(match_id: str, position_index: int, state: _BoardState) -> PositionFacts:
    fen, position_key = _fen_and_position_key(state)
    white = _side_facts(state, "white")
    black = _side_facts(state, "black")
    phase, phase_rule = _phase(position_index, white, black)
    return PositionFacts(
        match_id=match_id,
        position_index=position_index,
        position_id=semantic_id(CHESS_POSITION_ID_VERSION, {"epd": position_key}),
        replay_state_id=semantic_id(
            CHESS_REPLAY_STATE_ID_VERSION,
            {"fen": fen, "white_castled": state.white_castled, "black_castled": state.black_castled},
        ),
        position_key=position_key,
        fen=fen,
        side_to_move=state.side,
        castling_rights=_castling_text(state.castling),
        en_passant_square=_legal_en_passant_text(state),
        halfmove_clock=state.halfmove_clock,
        fullmove_number=state.fullmove_number,
        phase=phase,
        phase_rule=phase_rule,
        white=white,
        black=black,
    )


def replay_uci_positions(
    moves: Iterable[str],
    *,
    match_id: str,
    expected_fens: Sequence[str] | None = None,
) -> tuple[PositionFacts, ...]:
    """Replay zero to 700 standard-chess plies into exact position facts.

    ``expected_fens`` is an optional alignment guard for stored Stockfish or
    performance evidence.  It must include the initial position and every
    post-move position, and is compared byte-for-byte to the independently
    replayed six-field FEN.
    """

    match_id = require_nonempty(match_id, "match_id")
    if isinstance(moves, (str, bytes)):
        raise ChessClassificationError("moves must be an iterable of UCI tokens")
    try:
        move_list = tuple(islice(iter(moves), MAX_CLASSIFICATION_PLIES + 1))
    except TypeError as exc:
        raise ChessClassificationError("moves must be an iterable of UCI tokens") from exc
    if len(move_list) > MAX_CLASSIFICATION_PLIES:
        raise ChessClassificationError(
            f"mainline exceeds {MAX_CLASSIFICATION_PLIES} plies"
        )
    expected: tuple[str, ...] | None = None
    if expected_fens is not None:
        if isinstance(expected_fens, (str, bytes)):
            raise ChessClassificationError("expected_fens must be a sequence")
        try:
            expected = tuple(islice(iter(expected_fens), len(move_list) + 2))
        except TypeError as exc:
            raise ChessClassificationError("expected_fens must be a sequence") from exc
        if len(expected) != len(move_list) + 1:
            raise ChessClassificationError(
                "expected_fens must include one FEN per replayed position"
            )
        if any(
            not isinstance(fen, str) or not 1 <= len(fen) <= MAX_FEN_TEXT
            for fen in expected
        ):
            raise ChessClassificationError("expected_fens contain invalid text")

    state = _initial_state()
    positions: list[PositionFacts] = []
    for position_index in range(len(move_list) + 1):
        facts = _position_facts(match_id, position_index, state)
        if expected is not None and expected[position_index] != facts.fen:
            raise ChessClassificationError(
                f"position {position_index}: independently replayed FEN disagrees"
            )
        positions.append(facts)
        if position_index < len(move_list):
            state = _apply_legal_move(
                state, move_list[position_index], ply=position_index + 1
            )
    return tuple(positions)


def _state_from_canonical_fen(fen: object) -> _BoardState:
    """Parse one bounded canonical six-field FEN into legal replay state."""

    if (
        not isinstance(fen, str)
        or not 1 <= len(fen) <= MAX_FEN_TEXT
        or any(character in fen for character in "\r\n\x00")
    ):
        raise ChessClassificationError("variation root FEN is missing or malformed")
    fields = fen.split(" ")
    if len(fields) != 6 or any(not field for field in fields):
        raise ChessClassificationError(
            "variation root FEN must contain exactly six fields"
        )
    placement, side_text, castling, en_passant, halfmove, fullmove = fields
    side = "white" if side_text == "w" else "black" if side_text == "b" else None
    if side is None:
        raise ChessClassificationError("variation root FEN side is invalid")
    if castling != "-" and castling != "".join(
        right for right in "KQkq" if right in castling
    ):
        raise ChessClassificationError(
            "variation root FEN castling rights are not canonical"
        )
    if en_passant != "-" and not re.fullmatch(r"[a-h][36]", en_passant):
        raise ChessClassificationError(
            "variation root FEN en-passant square is malformed"
        )
    if en_passant != "-":
        expected_rank = "6" if side == "white" else "3"
        if en_passant[1] != expected_rank:
            raise ChessClassificationError(
                "variation root FEN en-passant rank disagrees with its side"
            )
    try:
        halfmove_clock = int(halfmove)
        fullmove_number = int(fullmove)
    except ValueError:
        raise ChessClassificationError(
            "variation root FEN move counters must be integers"
        ) from None
    if not 0 <= halfmove_clock <= MAX_CLASSIFICATION_PLIES:
        raise ChessClassificationError(
            "variation root FEN halfmove clock is outside the bound"
        )
    if not 1 <= fullmove_number <= MAX_CLASSIFICATION_PLIES // 2 + 1:
        raise ChessClassificationError(
            "variation root FEN fullmove number is outside the bound"
        )
    if en_passant != "-" and halfmove_clock != 0:
        raise ChessClassificationError(
            "variation root FEN en-passant state requires a zero halfmove clock"
        )

    board = _board_from_placement(placement)
    parsed_castling = set() if castling == "-" else set(castling)
    for right, king_square, rook_square, king, rook in (
        ("K", (4, 0), (7, 0), "K", "R"),
        ("Q", (4, 0), (0, 0), "K", "R"),
        ("k", (4, 7), (7, 7), "k", "r"),
        ("q", (4, 7), (0, 7), "k", "r"),
    ):
        if right in parsed_castling and (
            board.get(king_square) != king or board.get(rook_square) != rook
        ):
            raise ChessClassificationError(
                "variation root FEN castling right lacks its king or rook"
            )
    state = _BoardState(
        board=board,
        side=side,
        castling=parsed_castling,
        en_passant=None if en_passant == "-" else _square(en_passant),
        halfmove_clock=halfmove_clock,
        fullmove_number=fullmove_number,
        white_castled=None,
        black_castled=None,
    )
    if _legal_en_passant_text(state) != en_passant:
        raise ChessClassificationError(
            "variation root FEN en-passant square is not a legal capture"
        )
    side_that_just_moved = _opponent(state.side)
    if _is_attacked(
        state.board,
        _king_square(state.board, side_that_just_moved),
        state.side,
    ):
        raise ChessClassificationError(
            "variation root FEN leaves the side that just moved in check"
        )
    canonical_fen, _position_key = _fen_and_position_key(state)
    if canonical_fen != fen:
        raise ChessClassificationError("variation root FEN is not canonical")
    return state


def replay_uci_variation_from_fen(
    fen: str,
    moves: Iterable[str],
) -> tuple[str, ...]:
    """Legally replay one bounded UCI variation from an exact root FEN.

    The returned sequence contains the canonical root FEN followed by one FEN
    for every applied move.  This is a legality/alignment primitive only; it
    does not evaluate positions or infer anything about a player's intent.
    """

    if isinstance(moves, (str, bytes)):
        raise ChessClassificationError("variation moves must be an iterable")
    try:
        move_list = tuple(islice(iter(moves), MAX_CLASSIFICATION_PLIES + 1))
    except TypeError:
        raise ChessClassificationError("variation moves must be an iterable") from None
    if not move_list:
        raise ChessClassificationError("variation must contain at least one move")
    if len(move_list) > MAX_CLASSIFICATION_PLIES:
        raise ChessClassificationError(
            f"variation exceeds {MAX_CLASSIFICATION_PLIES} plies"
        )

    state = _state_from_canonical_fen(fen)
    replayed = [fen]
    for offset, move in enumerate(move_list, start=1):
        state = _apply_legal_move(state, move, ply=offset)
        replayed.append(_fen_and_position_key(state)[0])
    return tuple(replayed)


def _legal_uci_move_set(
    position: PositionFacts, *, revalidate: bool
) -> set[str]:
    if not isinstance(position, PositionFacts):
        raise ChessClassificationError("position must be PositionFacts")
    try:
        if revalidate:
            position.__post_init__()
        placement = position.fen.split(" ")[0]
        white_castled = (
            position.white.castling_status.removeprefix("castled_")
            if position.white.castling_status.startswith("castled_")
            else None
        )
        black_castled = (
            position.black.castling_status.removeprefix("castled_")
            if position.black.castling_status.startswith("castled_")
            else None
        )
        state = _BoardState(
            board=_board_from_placement(placement),
            side=position.side_to_move,
            castling=(
                set() if position.castling_rights == "-" else set(position.castling_rights)
            ),
            en_passant=(
                None
                if position.en_passant_square == "-"
                else _square(position.en_passant_square)
            ),
            halfmove_clock=position.halfmove_clock,
            fullmove_number=position.fullmove_number,
            white_castled=white_castled,
            black_castled=black_castled,
        )
    except ChessClassificationError:
        raise
    except (AttributeError, TypeError, ValueError):
        raise ChessClassificationError("position is structurally invalid") from None

    pseudo_moves: set[str] = set()
    for origin, piece in sorted(state.board.items()):
        if _piece_side(piece) != state.side:
            continue
        letter = piece.upper()
        targets: list[Square] = []
        if letter == "P":
            direction = 1 if state.side == "white" else -1
            targets.extend(
                (
                    (origin[0], origin[1] + direction),
                    (origin[0], origin[1] + 2 * direction),
                    (origin[0] - 1, origin[1] + direction),
                    (origin[0] + 1, origin[1] + direction),
                )
            )
        elif letter == "N":
            targets.extend(
                (origin[0] + file_delta, origin[1] + rank_delta)
                for file_delta, rank_delta in (
                    (1, 2),
                    (2, 1),
                    (-1, 2),
                    (-2, 1),
                    (1, -2),
                    (2, -1),
                    (-1, -2),
                    (-2, -1),
                )
            )
        elif letter == "K":
            targets.extend(
                (origin[0] + file_delta, origin[1] + rank_delta)
                for file_delta in (-1, 0, 1)
                for rank_delta in (-1, 0, 1)
                if file_delta or rank_delta
            )
            if origin in {(4, 0), (4, 7)}:
                targets.extend(((2, origin[1]), (6, origin[1])))
        else:
            directions = (
                ((1, 1), (1, -1), (-1, 1), (-1, -1))
                if letter == "B"
                else ((1, 0), (-1, 0), (0, 1), (0, -1))
                if letter == "R"
                else (
                    (1, 1),
                    (1, -1),
                    (-1, 1),
                    (-1, -1),
                    (1, 0),
                    (-1, 0),
                    (0, 1),
                    (0, -1),
                )
            )
            for file_delta, rank_delta in directions:
                target = (origin[0] + file_delta, origin[1] + rank_delta)
                while 0 <= target[0] < 8 and 0 <= target[1] < 8:
                    occupant = state.board.get(target)
                    if occupant is not None and _piece_side(occupant) == state.side:
                        break
                    targets.append(target)
                    if occupant is not None:
                        break
                    target = (target[0] + file_delta, target[1] + rank_delta)

        for target in targets:
            if not (0 <= target[0] < 8 and 0 <= target[1] < 8):
                continue
            base = _square_text(origin) + _square_text(target)
            promotions = (
                ("q", "r", "b", "n")
                if letter == "P" and target[1] in {0, 7}
                else ("",)
            )
            for promotion in promotions:
                move = base + promotion
                try:
                    _apply_legal_move(state, move, ply=0)
                except ChessClassificationError:
                    continue
                pseudo_moves.add(move)

    if len(pseudo_moves) > MAX_STANDARD_LEGAL_MOVES:
        raise ChessClassificationError("legal move count exceeds the standard bound")
    return pseudo_moves


def _legal_uci_moves(
    position: PositionFacts, *, revalidate: bool
) -> tuple[str, ...]:
    return tuple(
        sorted(_legal_uci_move_set(position, revalidate=revalidate))
    )


def _legal_uci_move_count(position: PositionFacts, *, revalidate: bool) -> int:
    """Count legal moves without sorting or retaining a second collection."""

    return len(_legal_uci_move_set(position, revalidate=revalidate))


def legal_uci_moves(position: PositionFacts) -> tuple[str, ...]:
    """Enumerate every legal standard-chess move from one replayed position.

    The enumerator intentionally consumes :class:`PositionFacts` rather than a
    caller-supplied FEN string.  Revalidating the complete typed position first
    preserves the same castling, en-passant, and king-safety semantics as the
    canonical replay boundary.
    """

    return _legal_uci_moves(position, revalidate=True)


def classify_uci_game(
    game: UciGame, *, expected_fens: Sequence[str] | None = None
) -> tuple[PositionFacts, ...]:
    """Classify an existing source-neutral :class:`UciGame`."""

    if not isinstance(game, UciGame):
        raise ChessClassificationError("game must be a UciGame")
    return replay_uci_positions(
        game.moves, match_id=game.match_id, expected_fens=expected_fens
    )


def classify_performance_game(
    analysis: "PerformanceGameAnalysis",
) -> tuple[PositionFacts, ...]:
    """Adapter for the existing complete performance-analysis seam.

    Stockfish scores are ignored.  Its stored FEN sequence is used only as an
    independent alignment assertion against deterministic UCI replay.
    """

    try:
        game = analysis.game.uci_game
        ordered = tuple(sorted(analysis.positions, key=lambda item: item.position_index))
    except (AttributeError, TypeError) as exc:
        raise ChessClassificationError(
            "analysis must expose game.uci_game and indexed positions"
        ) from exc
    if tuple(item.position_index for item in ordered) != tuple(range(len(ordered))):
        raise ChessClassificationError("performance positions are not contiguous")
    if any(item.source_game_id != game.match_id for item in ordered):
        raise ChessClassificationError("performance position identity mismatch")
    return classify_uci_game(game, expected_fens=tuple(item.fen for item in ordered))


__all__ = [
    "CHESS_POSITION_CLASSIFIER_VERSION",
    "CHESS_POSITION_ID_VERSION",
    "CHESS_REPLAY_STATE_ID_VERSION",
    "MAX_STANDARD_LEGAL_MOVES",
    "ChessClassificationError",
    "PositionFacts",
    "SidePositionFacts",
    "classify_performance_game",
    "classify_uci_game",
    "legal_uci_moves",
    "replay_uci_variation_from_fen",
    "replay_uci_positions",
]
