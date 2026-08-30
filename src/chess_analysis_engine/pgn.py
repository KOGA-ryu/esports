from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import chess
import chess.pgn

from .models import EventTimeEvidence, GameAnalysis, MoveAnalysis
from .openings import resolve_opening


PIECE_VALUES_CP = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}


@dataclass(frozen=True, slots=True)
class ParsedGame:
    game: chess.pgn.Game
    moves: tuple[chess.Move, ...]
    source_pgn_sha256: str
    source_file_sha256: str
    source_file_byte_count: int
    source_game_ordinal: int
    source_path: Path


def _read_pgn_text(
    text: str,
    *,
    source_file_sha256: str,
    source_file_byte_count: int,
    source_path: Path,
    first_source_game_ordinal: int = 1,
    reject_empty_games: bool = False,
) -> tuple[ParsedGame, ...]:
    if not isinstance(text, str):
        raise TypeError("PGN text must be a string")
    if (
        len(source_file_sha256) != 64
        or any(character not in "0123456789abcdef" for character in source_file_sha256)
    ):
        raise ValueError("PGN source file SHA-256 is invalid")
    if source_file_byte_count <= 0:
        raise ValueError("PGN source file byte count must be positive")
    if not isinstance(source_path, Path) or not source_path.is_absolute():
        raise ValueError("PGN source path must be explicit and absolute")
    if first_source_game_ordinal <= 0:
        raise ValueError("PGN source game ordinal must be positive")

    stream = io.StringIO(text)
    output: list[ParsedGame] = []
    while True:
        start_offset = stream.tell()
        game = chess.pgn.read_game(stream)
        if game is None:
            break
        end_offset = stream.tell()
        if game.errors:
            raise ValueError(f"PGN contains an invalid game: {game.errors[0]}")
        moves = tuple(game.mainline_moves())
        if not moves:
            if reject_empty_games:
                raise ValueError("embedded PGN contains a game without moves")
            continue
        if _mainline_token_count(text[start_offset:end_offset]) != len(moves):
            raise ValueError("PGN contains unparsed or incomplete movetext")
        normalized = game.accept(
            chess.pgn.StringExporter(
                headers=True,
                variations=False,
                comments=True,
            )
        )
        output.append(
            ParsedGame(
                game=game,
                moves=moves,
                source_pgn_sha256=hashlib.sha256(
                    normalized.encode("utf-8")
                ).hexdigest(),
                source_file_sha256=source_file_sha256,
                source_file_byte_count=source_file_byte_count,
                source_game_ordinal=first_source_game_ordinal + len(output),
                source_path=source_path,
            )
        )
    if not output:
        raise ValueError("PGN contains no complete move records")
    return tuple(output)


def _canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _without_variations(value: str) -> str:
    output: list[str] = []
    depth = 0
    for character in value:
        if character == "(":
            depth += 1
        elif character == ")":
            depth = max(0, depth - 1)
        elif depth == 0:
            output.append(character)
    return "".join(output)


def _mainline_token_count(raw_game: str) -> int:
    value = re.sub(r"(?m)^\s*\[[^\n]*\]\s*$", " ", raw_game)
    value = re.sub(r"\{.*?\}", " ", value, flags=re.DOTALL)
    value = re.sub(r";[^\n]*", " ", value)
    value = _without_variations(value)
    value = re.sub(r"\b\d+\.(?:\.\.)?", " ", value)
    count = 0
    for raw_token in value.split():
        token = re.sub(r"\$\d+", "", raw_token).strip()
        token = re.sub(r"[!?]+$", "", token)
        if token in {"", "*", "1-0", "0-1", "1/2-1/2", "e.p."}:
            continue
        count += 1
    return count


def read_pgn_file(path: Path) -> tuple[ParsedGame, ...]:
    if not isinstance(path, Path) or not path.is_file():
        raise ValueError("PGN path must be an existing regular file")
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("PGN must be UTF-8") from exc
    return _read_pgn_text(
        text,
        source_file_sha256=hashlib.sha256(raw).hexdigest(),
        source_file_byte_count=len(raw),
        source_path=path.expanduser().absolute(),
    )


def read_single_pgn_text(
    text: str,
    *,
    source_file_sha256: str,
    source_file_byte_count: int,
    source_game_ordinal: int,
    source_path: Path,
) -> ParsedGame:
    """Parse one PGN embedded in a larger content-addressed source document."""

    games = _read_pgn_text(
        text,
        source_file_sha256=source_file_sha256,
        source_file_byte_count=source_file_byte_count,
        source_path=source_path,
        first_source_game_ordinal=source_game_ordinal,
        reject_empty_games=True,
    )
    if len(games) != 1:
        raise ValueError("embedded PGN must contain exactly one complete game")
    return games[0]


def _material_cp(board: chess.Board, color: chess.Color) -> int:
    return sum(
        len(board.pieces(piece_type, color)) * value
        for piece_type, value in PIECE_VALUES_CP.items()
    )


def _phase(board: chess.Board, ply: int) -> str:
    non_pawn_material = sum(
        len(board.pieces(piece_type, color)) * PIECE_VALUES_CP[piece_type]
        for color in (chess.WHITE, chess.BLACK)
        for piece_type in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
    )
    if ply <= 20 and non_pawn_material >= 5_000:
        return "opening"
    if non_pawn_material <= 2_600 or not (
        board.pieces(chess.QUEEN, chess.WHITE) or board.pieces(chess.QUEEN, chess.BLACK)
    ):
        return "endgame"
    return "middlegame"


def _time_control(value: str) -> tuple[float | None, float]:
    if not value or value == "-":
        return None, 0.0
    final_stage = value.split(":")[-1]
    if "/" in final_stage:
        final_stage = final_stage.split("/", 1)[-1]
    base, separator, increment = final_stage.partition("+")
    try:
        return float(base), float(increment) if separator else 0.0
    except ValueError:
        return None, 0.0


def _pinned_squares(board: chess.Board, color: chess.Color) -> set[int]:
    return {
        square
        for square in chess.SQUARES
        if board.color_at(square) == color and board.is_pinned(color, square)
    }


def _move_tags(
    before: chess.Board,
    after: chess.Board,
    move: chess.Move,
    mover: chess.Color,
) -> set[str]:
    tags: set[str] = set()
    if before.is_capture(move):
        tags.add("capture")
    if before.is_en_passant(move):
        tags.add("en-passant")
    if before.is_castling(move):
        tags.add("castle-kingside" if chess.square_file(move.to_square) > 4 else "castle-queenside")
    if move.promotion:
        tags.add(f"promotion-{chess.piece_name(move.promotion)}")
    if after.is_check():
        tags.add("check")
    if after.is_checkmate():
        tags.add("checkmate")

    moved_piece = after.piece_at(move.to_square)
    if moved_piece is not None:
        valuable_targets = [
            square
            for square in after.attacks(move.to_square)
            if after.color_at(square) == (not mover)
            and (target := after.piece_at(square)) is not None
            and PIECE_VALUES_CP[target.piece_type] >= PIECE_VALUES_CP[chess.KNIGHT]
        ]
        if len(valuable_targets) >= 2:
            tags.add("fork")

    opponent = not mover
    if _pinned_squares(after, opponent) - _pinned_squares(before, opponent):
        tags.add("pin-created")
    return tags


def _header(game: chess.pgn.Game, name: str) -> str:
    return str(game.headers.get(name, "")).strip()


def _parsed_header_date(value: str | None) -> str | None:
    if value is None:
        return None
    try:
        parsed = datetime.strptime(value, "%Y.%m.%d")
    except ValueError:
        return None
    if parsed.strftime("%Y.%m.%d") != value:
        return None
    return parsed.strftime("%Y-%m-%d")


def _parsed_header_time(value: str | None) -> str | None:
    if value is None:
        return None
    try:
        parsed = datetime.strptime(value, "%H:%M:%S")
    except ValueError:
        return None
    if parsed.strftime("%H:%M:%S") != value:
        return None
    return value


def _event_time_evidence(game: chess.pgn.Game) -> EventTimeEvidence:
    date_header = _header(game, "Date") or None
    utc_date_header = _header(game, "UTCDate") or None
    utc_time_header = _header(game, "UTCTime") or None
    start_time_header = _header(game, "StartTime") or None
    parsed_date = _parsed_header_date(date_header)
    parsed_utc_date = _parsed_header_date(utc_date_header)

    if utc_date_header is not None and parsed_utc_date is None:
        return EventTimeEvidence(
            status="unavailable",
            reason="malformed-utc-date-header",
            calendar_date=None,
            event_start_utc=None,
            date_header=date_header,
            utc_date_header=utc_date_header,
            utc_time_header=utc_time_header,
            start_time_header=start_time_header,
        )
    if (
        parsed_utc_date is not None
        and parsed_date is not None
        and parsed_utc_date != parsed_date
    ):
        return EventTimeEvidence(
            status="unavailable",
            reason="conflicting-date-headers",
            calendar_date=None,
            event_start_utc=None,
            date_header=date_header,
            utc_date_header=utc_date_header,
            utc_time_header=utc_time_header,
            start_time_header=start_time_header,
        )
    if parsed_utc_date is not None:
        raw_times = tuple(
            value
            for value in (utc_time_header, start_time_header)
            if value is not None
        )
        if not raw_times:
            return EventTimeEvidence(
                status="date-only",
                reason="utc-date-without-time",
                calendar_date=parsed_utc_date,
                event_start_utc=None,
                date_header=date_header,
                utc_date_header=utc_date_header,
                utc_time_header=utc_time_header,
                start_time_header=start_time_header,
            )
        if len(set(raw_times)) != 1:
            return EventTimeEvidence(
                status="date-only",
                reason="utc-date-with-conflicting-time-headers",
                calendar_date=parsed_utc_date,
                event_start_utc=None,
                date_header=date_header,
                utc_date_header=utc_date_header,
                utc_time_header=utc_time_header,
                start_time_header=start_time_header,
            )
        parsed_time = _parsed_header_time(raw_times[0])
        if parsed_time is None:
            return EventTimeEvidence(
                status="date-only",
                reason="utc-date-with-malformed-time",
                calendar_date=parsed_utc_date,
                event_start_utc=None,
                date_header=date_header,
                utc_date_header=utc_date_header,
                utc_time_header=utc_time_header,
                start_time_header=start_time_header,
            )
        parsed = datetime.strptime(
            f"{parsed_utc_date} {parsed_time}",
            "%Y-%m-%d %H:%M:%S",
        ).replace(tzinfo=timezone.utc)
        if utc_time_header is not None and start_time_header is not None:
            reason = "utc-date-and-agreeing-time-headers"
        elif utc_time_header is not None:
            reason = "utc-date-and-utc-time"
        else:
            reason = "utc-date-and-start-time"
        return EventTimeEvidence(
            status="exact-utc",
            reason=reason,
            calendar_date=parsed_utc_date,
            event_start_utc=parsed.strftime("%Y-%m-%dT%H:%M:%SZ"),
            date_header=date_header,
            utc_date_header=utc_date_header,
            utc_time_header=utc_time_header,
            start_time_header=start_time_header,
        )
    if date_header is not None:
        if parsed_date is None:
            return EventTimeEvidence(
                status="unavailable",
                reason="malformed-date-header",
                calendar_date=None,
                event_start_utc=None,
                date_header=date_header,
                utc_date_header=utc_date_header,
                utc_time_header=utc_time_header,
                start_time_header=start_time_header,
            )
        return EventTimeEvidence(
            status="date-only",
            reason="date-header-only",
            calendar_date=parsed_date,
            event_start_utc=None,
            date_header=date_header,
            utc_date_header=utc_date_header,
            utc_time_header=utc_time_header,
            start_time_header=start_time_header,
        )
    return EventTimeEvidence(
        status="unavailable",
        reason="missing-date-header",
        calendar_date=None,
        event_start_utc=None,
        date_header=date_header,
        utc_date_header=utc_date_header,
        utc_time_header=utc_time_header,
        start_time_header=start_time_header,
    )


def analyze_mechanics(parsed: ParsedGame) -> GameAnalysis:
    game = parsed.game
    board = game.board()
    start_fen = board.fen()
    nodes = tuple(game.mainline())
    if len(nodes) != len(parsed.moves):
        raise ValueError("PGN node and move counts differ")
    initial_seconds, increment_seconds = _time_control(_header(game, "TimeControl"))
    previous_clock = {chess.WHITE: initial_seconds, chess.BLACK: initial_seconds}
    move_rows: list[MoveAnalysis] = []
    previous_phase: str | None = None

    for ply, (move, node) in enumerate(zip(parsed.moves, nodes), start=1):
        if move not in board.legal_moves:
            raise ValueError(f"illegal move at ply {ply}")
        mover = board.turn
        color = "white" if mover == chess.WHITE else "black"
        before = board.copy(stack=False)
        before_fen = before.fen()
        san = before.san(move)
        legal_count = before.legal_moves.count()
        material_before = _material_cp(before, mover) - _material_cp(before, not mover)
        phase = _phase(before, ply)
        board.push(move)
        material_after = _material_cp(board, mover) - _material_cp(board, not mover)
        tags = _move_tags(before, board, move, mover)
        if previous_phase is not None and phase != previous_phase:
            tags.add(f"phase-start-{phase}")
        previous_phase = phase

        clock_seconds = node.clock()
        think_seconds: float | None = None
        if clock_seconds is not None and previous_clock[mover] is not None:
            think_seconds = max(
                0.0,
                float(previous_clock[mover]) + increment_seconds - float(clock_seconds),
            )
        if clock_seconds is not None:
            previous_clock[mover] = float(clock_seconds)
        move_rows.append(
            MoveAnalysis(
                ply=ply,
                move_number=(ply + 1) // 2,
                color=color,
                san=san,
                uci=move.uci(),
                phase=phase,
                before_fen=before_fen,
                after_fen=board.fen(),
                legal_move_count_before=legal_count,
                clock_remaining_ms=(
                    None if clock_seconds is None else round(float(clock_seconds) * 1_000)
                ),
                think_time_ms=(
                    None if think_seconds is None else round(think_seconds * 1_000)
                ),
                material_delta_cp=material_after - material_before,
                tags=tuple(sorted(tags)),
            )
        )

    timed = sorted(
        (row for row in move_rows if row.think_time_ms is not None),
        key=lambda row: (row.think_time_ms or 0, row.ply),
        reverse=True,
    )[:3]
    longest_plies = {row.ply for row in timed}
    move_rows = [
        replace(row, tags=tuple(sorted((*row.tags, "long-think"))))
        if row.ply in longest_plies
        else row
        for row in move_rows
    ]

    identity_payload = {
        "black": _header(game, "Black").casefold(),
        "date": _header(game, "UTCDate") or _header(game, "Date"),
        "moves_uci": [move.uci() for move in parsed.moves],
        "site": _header(game, "Site"),
        "start_fen": start_fen,
        "white": _header(game, "White").casefold(),
    }
    game_id = "game:" + hashlib.sha256(
        _canonical_json(identity_payload).encode("utf-8")
    ).hexdigest()
    header_eco = _header(game, "ECO") or None
    header_opening = _header(game, "Opening") or None
    header_variation = _header(game, "Variation") or None
    return GameAnalysis(
        game_id=game_id,
        source_pgn_sha256=parsed.source_pgn_sha256,
        event=_header(game, "Event"),
        site=_header(game, "Site"),
        date=_header(game, "UTCDate") or _header(game, "Date"),
        round=_header(game, "Round"),
        white=_header(game, "White"),
        black=_header(game, "Black"),
        result=_header(game, "Result") or "*",
        time_control=_header(game, "TimeControl"),
        eco=header_eco,
        opening=header_opening,
        variation=header_variation,
        start_fen=start_fen,
        moves=tuple(move_rows),
        event_time=_event_time_evidence(game),
        opening_resolution=resolve_opening(
            move_rows,
            start_fen=start_fen,
            header_eco=header_eco,
            header_opening=header_opening,
            header_variation=header_variation,
        ),
    )


def iter_positions(parsed: ParsedGame) -> Iterator[chess.Board]:
    board = parsed.game.board()
    yield board.copy(stack=False)
    for move in parsed.moves:
        board.push(move)
        yield board.copy(stack=False)
