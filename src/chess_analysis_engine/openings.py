from __future__ import annotations

import csv
import hashlib
import io
import re
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from types import MappingProxyType
from typing import Mapping, Sequence

import chess

from .models import MoveAnalysis, OpeningResolution


OPENING_CORPUS_NAME = "lichess-org/chess-openings"
OPENING_CORPUS_VERSION = (
    "lichess-chess-openings@4b8622759e7ae6f93f011cc6c83a3823401ab45e"
)
OPENING_CORPUS_SHA256 = (
    "a91978578a76fc52e2aab69f333608a9195eefc70ca5c8fc66a8bd999a4f73c1"
)
MAXIMUM_CORPUS_BYTES = 8 * 1024 * 1024
MAXIMUM_CORPUS_ROWS = 20_000
_HEADER = ("eco", "name", "pgn", "uci", "epd")
_ECO = re.compile(r"^[A-E][0-9]{2}$")


@dataclass(frozen=True, slots=True)
class _OpeningBook:
    by_epd: Mapping[str, tuple[tuple[str, str], ...]]
    record_count: int


def _resource_bytes() -> bytes:
    resource = resources.files("chess_analysis_engine").joinpath(
        "data", "lichess_openings", "all.tsv"
    )
    with resource.open("rb") as stream:
        raw = stream.read(MAXIMUM_CORPUS_BYTES + 1)
    if not 1 <= len(raw) <= MAXIMUM_CORPUS_BYTES:
        raise ValueError("bundled opening corpus is empty or oversized")
    if hashlib.sha256(raw).hexdigest() != OPENING_CORPUS_SHA256:
        raise ValueError("bundled opening corpus does not match its pinned hash")
    return raw


@lru_cache(maxsize=1)
def _opening_book() -> _OpeningBook:
    raw = _resource_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("bundled opening corpus is not UTF-8") from exc
    reader = csv.reader(io.StringIO(text, newline=""), delimiter="\t", strict=True)
    try:
        header = tuple(next(reader))
    except (StopIteration, csv.Error) as exc:
        raise ValueError("bundled opening corpus has no readable header") from exc
    if header != _HEADER:
        raise ValueError("bundled opening corpus has an unexpected schema")

    index: dict[str, set[tuple[str, str]]] = {}
    rows = 0
    try:
        for rows, row in enumerate(reader, start=1):
            if rows > MAXIMUM_CORPUS_ROWS:
                raise ValueError("bundled opening corpus exceeds its row bound")
            if len(row) != len(_HEADER):
                raise ValueError(f"opening row {rows + 1} does not have five fields")
            eco, name, _pgn, uci_text, epd = row
            if not _ECO.fullmatch(eco) or not name.strip() or name != name.strip():
                raise ValueError(f"opening row {rows + 1} has an invalid label")
            if len(epd.split()) != 4:
                raise ValueError(f"opening row {rows + 1} has an invalid EPD")
            board = chess.Board()
            try:
                for token in uci_text.split():
                    board.push_uci(token)
            except (
                chess.IllegalMoveError,
                chess.InvalidMoveError,
                chess.AmbiguousMoveError,
            ) as exc:
                raise ValueError(f"opening row {rows + 1} has an illegal UCI path") from exc
            if board.epd() != epd:
                raise ValueError(f"opening row {rows + 1} UCI and EPD disagree")
            index.setdefault(epd, set()).add((eco, name))
    except csv.Error as exc:
        raise ValueError("bundled opening corpus contains malformed TSV") from exc
    if rows == 0:
        raise ValueError("bundled opening corpus contains no records")
    return _OpeningBook(
        by_epd=MappingProxyType(
            {
                epd: tuple(sorted(labels))
                for epd, labels in sorted(index.items())
            }
        ),
        record_count=rows,
    )


def _epd_from_fen(fen: str) -> str:
    fields = fen.split()
    if len(fields) != 6:
        raise ValueError("analysis move contains an invalid FEN")
    return " ".join(fields[:4])


def _header_name(opening: str | None, variation: str | None) -> str | None:
    opening = None if opening is None or not opening.strip() else opening.strip()
    variation = None if variation is None or not variation.strip() else variation.strip()
    if opening is None:
        return variation
    if variation is None or variation.casefold() in opening.casefold():
        return opening
    return f"{opening}: {variation}"


def _header_status(
    *,
    status: str,
    resolved_eco: str | None,
    resolved_name: str | None,
    header_eco: str | None,
    header_opening: str | None,
    header_variation: str | None,
) -> str:
    header_eco = (
        None if header_eco is None or not header_eco.strip() else header_eco.strip()
    )
    supplied_name = _header_name(header_opening, header_variation)
    if header_eco is None and supplied_name is None:
        return "absent"
    if status != "resolved" or resolved_eco is None or resolved_name is None:
        return "unverified"
    if header_eco is not None and header_eco.casefold() != resolved_eco.casefold():
        return "conflicts"
    if supplied_name is None:
        return "compatible"
    supplied = supplied_name.casefold()
    resolved = resolved_name.casefold()
    if supplied == resolved:
        return "matches"
    opening_only = (
        None
        if header_opening is None or not header_opening.strip()
        else header_opening.strip().casefold()
    )
    if opening_only is not None and resolved.startswith(opening_only + ":"):
        return "compatible" if not header_variation else "conflicts"
    return "conflicts"


def resolve_opening(
    moves: Sequence[MoveAnalysis],
    *,
    start_fen: str,
    header_eco: str | None,
    header_opening: str | None,
    header_variation: str | None,
) -> OpeningResolution:
    """Resolve the deepest exact named position reached by a legal game replay.

    PGN opening headers are retained as source claims elsewhere. They are used
    here only to report agreement or conflict and never select the opening.
    """

    if start_fen != chess.STARTING_FEN:
        status = "unsupported-start-position"
        return OpeningResolution(
            status=status,
            eco=None,
            name=None,
            matched_ply=None,
            matched_epd=None,
            candidate_labels=(),
            corpus_version=OPENING_CORPUS_VERSION,
            corpus_sha256=OPENING_CORPUS_SHA256,
            header_status=_header_status(
                status=status,
                resolved_eco=None,
                resolved_name=None,
                header_eco=header_eco,
                header_opening=header_opening,
                header_variation=header_variation,
            ),
        )

    book = _opening_book()
    selected_ply: int | None = None
    selected_epd: str | None = None
    selected_labels: tuple[tuple[str, str], ...] = ()
    for move in moves:
        epd = _epd_from_fen(move.after_fen)
        labels = book.by_epd.get(epd, ())
        if labels:
            selected_ply = move.ply
            selected_epd = epd
            selected_labels = labels

    if selected_ply is None:
        status = "unresolved"
        eco = name = None
    elif len(selected_labels) == 1:
        status = "resolved"
        eco, name = selected_labels[0]
    else:
        status = "ambiguous"
        eco = name = None
    return OpeningResolution(
        status=status,
        eco=eco,
        name=name,
        matched_ply=selected_ply,
        matched_epd=selected_epd,
        candidate_labels=selected_labels,
        corpus_version=OPENING_CORPUS_VERSION,
        corpus_sha256=OPENING_CORPUS_SHA256,
        header_status=_header_status(
            status=status,
            resolved_eco=eco,
            resolved_name=name,
            header_eco=header_eco,
            header_opening=header_opening,
            header_variation=header_variation,
        ),
    )


def opening_corpus_metadata() -> dict[str, object]:
    book = _opening_book()
    return {
        "content_sha256": OPENING_CORPUS_SHA256,
        "name": OPENING_CORPUS_NAME,
        "record_count": book.record_count,
        "version": OPENING_CORPUS_VERSION,
    }
