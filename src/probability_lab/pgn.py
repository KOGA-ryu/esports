"""Strict, minimal PGN header ingestion for local offline backtests."""

from __future__ import annotations

from datetime import datetime, timezone
import re
import unicodedata
from pathlib import Path

from probability_lab.canonical import semantic_id
from probability_lab.domain import (
    Competitor,
    DomainValidationError,
    MatchObservation,
    Outcome,
    require_nonempty,
)


PGN_PARSER_VERSION = "strict-pgn-headers-v1"
_TAG_RE = re.compile(r'^\[([A-Za-z0-9_]+)\s+"((?:\\.|[^"\\])*)"\]\s*$')
_REQUIRED_TAGS = (
    "Event",
    "Site",
    "Round",
    "White",
    "Black",
    "WhiteElo",
    "BlackElo",
    "Result",
    "UTCDate",
    "UTCTime",
)


class PgnValidationError(DomainValidationError):
    """Raised for an ambiguous or malformed PGN source."""


def _unescape_tag_value(value: str, *, line_number: int) -> str:
    output: list[str] = []
    index = 0
    while index < len(value):
        if value[index] != "\\":
            output.append(value[index])
            index += 1
            continue
        if index + 1 >= len(value) or value[index + 1] not in ('\\', '"'):
            raise PgnValidationError(f"line {line_number}: unsupported PGN tag escape")
        output.append(value[index + 1])
        index += 2
    return "".join(output)


def _header_blocks(text: str) -> list[dict[str, str]]:
    blocks: list[dict[str, str]] = []
    current: dict[str, str] = {}
    movetext_seen = False
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        match = _TAG_RE.fullmatch(line)
        if match:
            tag = match.group(1)
            if movetext_seen:
                if tag != "Event":
                    raise PgnValidationError(
                        f"line {line_number}: a new game must begin with an Event tag"
                    )
                blocks.append(current)
                current = {}
                movetext_seen = False
            if tag in current:
                raise PgnValidationError(f"line {line_number}: duplicate {tag} tag")
            current[tag] = _unescape_tag_value(match.group(2), line_number=line_number)
            continue
        if not current:
            raise PgnValidationError(f"line {line_number}: movetext appeared before headers")
        if line.startswith("["):
            raise PgnValidationError(f"line {line_number}: malformed PGN tag")
        movetext_seen = True
    if current:
        blocks.append(current)
    if not blocks:
        raise PgnValidationError("PGN contains no games")
    return blocks


def _parse_event_time(headers: dict[str, str], game_number: int) -> datetime:
    date_text = headers["UTCDate"]
    time_text = headers["UTCTime"]
    if "?" in date_text or "?" in time_text:
        raise PgnValidationError(f"game {game_number}: partial or unknown UTC timestamp")
    try:
        parsed = datetime.strptime(f"{date_text} {time_text}", "%Y.%m.%d %H:%M:%S")
    except ValueError as exc:
        raise PgnValidationError(
            f"game {game_number}: UTCDate/UTCTime must be YYYY.MM.DD and HH:MM:SS"
        ) from exc
    return parsed.replace(tzinfo=timezone.utc)


def _parse_rating(value: str, tag: str, game_number: int) -> int:
    if not re.fullmatch(r"[1-9][0-9]{0,3}", value):
        raise PgnValidationError(f"game {game_number}: {tag} must be an integer from 1 to 9999")
    return int(value)


def _competitor(name: str) -> Competitor:
    display_name = require_nonempty(name, "competitor name")
    normalized = " ".join(unicodedata.normalize("NFKC", display_name).casefold().split())
    return Competitor(
        competitor_id=semantic_id("chess-competitor-v1", {"normalized_name": normalized}),
        display_name=display_name,
    )


def parse_pgn(text: str, *, source_id: str) -> tuple[MatchObservation, ...]:
    source_id = require_nonempty(source_id, "source_id")
    observations: list[MatchObservation] = []
    for game_number, headers in enumerate(_header_blocks(text), start=1):
        missing = [tag for tag in _REQUIRED_TAGS if tag not in headers]
        if missing:
            raise PgnValidationError(
                f"game {game_number}: missing required tags: {', '.join(missing)}"
            )
        for tag in _REQUIRED_TAGS:
            if not headers[tag].strip():
                raise PgnValidationError(f"game {game_number}: {tag} cannot be empty")
        event_start = _parse_event_time(headers, game_number)
        white_rating = _parse_rating(headers["WhiteElo"], "WhiteElo", game_number)
        black_rating = _parse_rating(headers["BlackElo"], "BlackElo", game_number)
        try:
            outcome = {
                "1-0": Outcome.SIDE_A_WIN,
                "1/2-1/2": Outcome.DRAW,
                "0-1": Outcome.SIDE_B_WIN,
            }[headers["Result"]]
        except KeyError as exc:
            raise PgnValidationError(
                f"game {game_number}: Result must be 1-0, 1/2-1/2, or 0-1"
            ) from exc
        side_a = _competitor(headers["White"])
        side_b = _competitor(headers["Black"])
        identity = {
            "black": side_b.competitor_id,
            "event": headers["Event"],
            "event_start_utc": event_start.isoformat(),
            "round": headers["Round"],
            "site": headers["Site"],
            "source_id": source_id,
            "white": side_a.competitor_id,
        }
        metadata = dict(headers)
        metadata.update(
            {
                "adapter": "chess-pgn",
                "black_declared_elo": str(black_rating),
                "parser_version": PGN_PARSER_VERSION,
                "side_a_declared_rating": str(white_rating),
                "side_b_declared_rating": str(black_rating),
                "white_declared_elo": str(white_rating),
            }
        )
        observations.append(
            MatchObservation(
                match_id=semantic_id("chess-match-v1", identity),
                source_id=source_id,
                event_start_utc=event_start,
                # PGN provides no completion/availability timestamp. The lab's
                # strict fallback treats the result as eligible only after the
                # same-timestamp forecast has been recorded.
                observed_at_utc=event_start,
                side_a=side_a,
                side_b=side_b,
                outcome=outcome,
                metadata=metadata,
            )
        )
    return tuple(observations)


def parse_pgn_file(path: Path, *, source_id: str | None = None) -> tuple[MatchObservation, ...]:
    if not path.is_file():
        raise PgnValidationError(f"PGN file does not exist: {path}")
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise PgnValidationError("PGN must be UTF-8") from exc
    return parse_pgn(text, source_id=source_id or path.name)
