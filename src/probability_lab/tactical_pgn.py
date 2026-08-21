"""Strict local PGN-to-UCI boundary for tactical extraction."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import unicodedata
from urllib.parse import urlsplit

from probability_lab.canonical import semantic_id
from probability_lab.domain import DomainValidationError, require_nonempty
from probability_lab.san import SAN_CONVERTER_VERSION, SanReplayError, san_game_to_uci
from probability_lab.stockfish import UciGame


TACTICAL_PGN_PARSER_VERSION = "strict-tactical-pgn-v3"
MAX_TACTICAL_PGN_BYTES = 64 * 1024 * 1024
MAX_TACTICAL_PGN_GAMES = 10_000
_TAG_RE = re.compile(r'^\[([A-Za-z0-9_]+)\s+"((?:\\.|[^"\\])*)"\]\s*$')
_MOVE_NUMBER_RE = re.compile(r"^[0-9]+\.(?:\.\.)?")
_RESULTS = frozenset({"1-0", "0-1", "1/2-1/2", "*"})
_CHESSCOM_GAME_PATH_RE = re.compile(r"^/game/(?:live|daily)/[1-9][0-9]*$")


class TacticalPgnError(DomainValidationError):
    """A local PGN could not be converted into normalized engine games."""


@dataclass(frozen=True, slots=True)
class TacticalPgnLinkClaim:
    """An untrusted URL string claimed by one exact PGN Link header."""

    tactical_match_id: str
    game_number: int
    claimed_url: str
    trust_state: str = "untrusted_pgn_header"

    def __post_init__(self) -> None:
        require_nonempty(self.tactical_match_id, "tactical_match_id")
        if (
            isinstance(self.game_number, bool)
            or not isinstance(self.game_number, int)
            or self.game_number < 1
        ):
            raise TacticalPgnError("link claim game_number must be a positive integer")
        if self.trust_state != "untrusted_pgn_header":
            raise TacticalPgnError("PGN Link claims must remain explicitly untrusted")
        if _sanitize_chesscom_link(self.claimed_url) != self.claimed_url:
            raise TacticalPgnError("PGN Link claim URL is not strictly canonical")


@dataclass(frozen=True, slots=True)
class TacticalPgnBatch:
    source_id: str
    source_content_sha256: str
    source_byte_length: int
    resolved_path: str
    raw_content: bytes
    response_game_count: int
    game_offset: int
    selected_game_count: int
    games: tuple[UciGame, ...]
    link_claims: tuple[TacticalPgnLinkClaim, ...]

    def __post_init__(self) -> None:
        require_nonempty(self.source_id, "source_id")
        require_nonempty(self.resolved_path, "resolved_path")
        if not isinstance(self.raw_content, bytes):
            raise TacticalPgnError("raw_content must be exact bytes")
        for value, name, lower, upper in (
            (self.source_byte_length, "source_byte_length", 1, MAX_TACTICAL_PGN_BYTES),
            (self.response_game_count, "response_game_count", 1, MAX_TACTICAL_PGN_GAMES),
            (self.game_offset, "game_offset", 0, MAX_TACTICAL_PGN_GAMES - 1),
            (self.selected_game_count, "selected_game_count", 1, MAX_TACTICAL_PGN_GAMES),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not lower <= value <= upper
            ):
                raise TacticalPgnError(
                    f"{name} must be an integer from {lower} to {upper}"
                )
        if self.source_byte_length != len(self.raw_content):
            raise TacticalPgnError("source_byte_length does not match raw_content")
        if hashlib.sha256(self.raw_content).hexdigest() != self.source_content_sha256:
            raise TacticalPgnError("source_content_sha256 does not match raw_content")
        if self.selected_game_count != len(self.games):
            raise TacticalPgnError("selected_game_count does not match normalized games")
        if self.game_offset + self.selected_game_count > self.response_game_count:
            raise TacticalPgnError("selected PGN slice exceeds the source game count")
        game_ids = {game.match_id for game in self.games}
        if len(game_ids) != len(self.games):
            raise TacticalPgnError("normalized PGN games must have unique identities")
        if len({claim.tactical_match_id for claim in self.link_claims}) != len(
            self.link_claims
        ):
            raise TacticalPgnError("PGN Link claims must have unique tactical games")
        if any(claim.tactical_match_id not in game_ids for claim in self.link_claims):
            raise TacticalPgnError("PGN Link claim references an unselected game")


def _unescape_tag(value: str, *, line_number: int) -> str:
    output: list[str] = []
    index = 0
    while index < len(value):
        if value[index] != "\\":
            output.append(value[index])
            index += 1
            continue
        if index + 1 >= len(value) or value[index + 1] not in {'"', "\\"}:
            raise TacticalPgnError(f"line {line_number}: unsupported PGN tag escape")
        output.append(value[index + 1])
        index += 2
    return "".join(output)


def _records(text: str) -> list[tuple[dict[str, str], str]]:
    records: list[tuple[dict[str, str], str]] = []
    headers: dict[str, str] = {}
    movetext: list[str] = []
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        match = _TAG_RE.fullmatch(stripped) if stripped.startswith("[") else None
        if match is not None:
            tag = match.group(1)
            if tag == "Event" and "Event" in headers:
                if not movetext:
                    raise TacticalPgnError(
                        f"line {line_number}: previous PGN game has no movetext"
                    )
                records.append((headers, "\n".join(movetext)))
                if len(records) > MAX_TACTICAL_PGN_GAMES:
                    raise TacticalPgnError(
                        f"PGN contains more than {MAX_TACTICAL_PGN_GAMES} games"
                    )
                headers = {}
                movetext = []
            elif movetext:
                raise TacticalPgnError(
                    f"line {line_number}: new game must begin with an Event tag"
                )
            if tag in headers:
                raise TacticalPgnError(f"line {line_number}: duplicate {tag} tag")
            headers[tag] = _unescape_tag(match.group(2), line_number=line_number)
            continue
        if stripped.startswith("["):
            raise TacticalPgnError(f"line {line_number}: malformed PGN tag")
        if stripped:
            if not headers:
                raise TacticalPgnError(
                    f"line {line_number}: movetext appeared before PGN headers"
                )
            movetext.append(raw_line)
    if headers:
        if not movetext:
            raise TacticalPgnError("final PGN game has no movetext")
        records.append((headers, "\n".join(movetext)))
        if len(records) > MAX_TACTICAL_PGN_GAMES:
            raise TacticalPgnError(
                f"PGN contains more than {MAX_TACTICAL_PGN_GAMES} games"
            )
    if not records:
        raise TacticalPgnError("PGN contains no games")
    return records


def _mainline_text(movetext: str) -> str:
    output: list[str] = []
    brace_depth = 0
    variation_depth = 0
    semicolon_comment = False
    for character in movetext:
        if semicolon_comment:
            if character == "\n":
                semicolon_comment = False
                output.append(" ")
            continue
        if brace_depth:
            if character == "{":
                raise TacticalPgnError("nested PGN brace comment is unsupported")
            if character == "}":
                brace_depth = 0
            continue
        if character == "{":
            brace_depth = 1
            continue
        if character == "}":
            raise TacticalPgnError("PGN contains an unmatched closing brace")
        if character == ";":
            semicolon_comment = True
            continue
        if character == "(":
            variation_depth += 1
            continue
        if character == ")":
            if variation_depth == 0:
                raise TacticalPgnError("PGN contains an unmatched closing variation")
            variation_depth -= 1
            continue
        if variation_depth == 0:
            output.append(character)
    if brace_depth:
        raise TacticalPgnError("PGN contains an unterminated brace comment")
    if variation_depth:
        raise TacticalPgnError("PGN contains an unterminated variation")
    return "".join(output)


def _san_tokens(movetext: str, *, game_number: int, header_result: str) -> tuple[str, ...]:
    tokens: list[str] = []
    seen_result: str | None = None
    for raw_token in _mainline_text(movetext).split():
        token = re.sub(r"\$[0-9]+", "", raw_token)
        while True:
            without_number = _MOVE_NUMBER_RE.sub("", token, count=1)
            if without_number == token:
                break
            token = without_number
        if not token or token in {"...", "e.p.", "ep"}:
            continue
        if seen_result is not None:
            raise TacticalPgnError(
                f"game {game_number}: token appeared after the terminal result"
            )
        if token in _RESULTS:
            seen_result = token
            continue
        token = re.sub(r"[!?]+$", "", token)
        if not token:
            continue
        tokens.append(token)
    if header_result not in _RESULTS:
        raise TacticalPgnError(f"game {game_number}: unsupported Result header")
    if header_result == "*" or seen_result == "*":
        raise TacticalPgnError(f"game {game_number}: unfinished games are not accepted")
    if seen_result is None or seen_result != header_result:
        raise TacticalPgnError(
            f"game {game_number}: movetext result does not match the Result header"
        )
    return tuple(tokens)


def tactical_pgn_mainline_san_tokens(
    movetext: str,
    *,
    game_number: int,
    header_result: str,
) -> tuple[str, ...]:
    """Expose the strict mainline token contract without another legal replay."""

    if not isinstance(movetext, str) or not movetext.strip() or "\x00" in movetext:
        raise TacticalPgnError("PGN movetext must be non-empty text")
    try:
        movetext_bytes = len(movetext.encode("utf-8"))
    except UnicodeEncodeError:
        raise TacticalPgnError("PGN movetext must be valid Unicode") from None
    if movetext_bytes > MAX_TACTICAL_PGN_BYTES:
        raise TacticalPgnError("PGN movetext exceeds the source byte bound")
    if (
        isinstance(game_number, bool)
        or not isinstance(game_number, int)
        or not 1 <= game_number <= MAX_TACTICAL_PGN_GAMES
    ):
        raise TacticalPgnError("game_number is outside the PGN game bound")
    if header_result not in _RESULTS:
        raise TacticalPgnError("header_result is unsupported")
    return _san_tokens(
        movetext,
        game_number=game_number,
        header_result=header_result,
    )


def _competitor_id(name: str) -> str:
    normalized = " ".join(
        unicodedata.normalize("NFKC", require_nonempty(name, "competitor name"))
        .casefold()
        .split()
    )
    return semantic_id("chess-competitor-v1", {"normalized_name": normalized})


def _match_id(
    *,
    content_hash: str,
    game_number: int,
    white_id: str,
    black_id: str,
    moves: tuple[str, ...],
) -> str:
    return semantic_id(
        "tactical-pgn-game-v1",
        {
            "black_competitor_id": black_id,
            "game_number": game_number,
            "moves": list(moves),
            "source_content_sha256": content_hash,
            "white_competitor_id": white_id,
        },
    )


def _sanitize_chesscom_link(value: str) -> str | None:
    """Return only an exact canonical HTTPS Chess.com game URL, still untrusted."""

    if not value or value != value.strip():
        return None
    parsed = urlsplit(value)
    try:
        port = parsed.port
    except ValueError:
        return None
    if (
        parsed.scheme != "https"
        or parsed.netloc not in {"chess.com", "www.chess.com"}
        or parsed.hostname not in {"chess.com", "www.chess.com"}
        or parsed.username is not None
        or parsed.password is not None
        or port is not None
        or parsed.query
        or parsed.fragment
        or not _CHESSCOM_GAME_PATH_RE.fullmatch(parsed.path)
    ):
        return None
    return f"https://www.chess.com{parsed.path}"


def tactical_pgn_game_numbers_for_link(
    raw_content: bytes,
    *,
    canonical_game_url: str,
) -> tuple[int, ...]:
    """Locate exact one-based PGN record numbers by an untrusted Link claim.

    This is intentionally only a bounded locator.  It validates the complete
    PGN record framing and canonical Chess.com URL syntax, but it does not
    authenticate the header or replay any moveline.  A consumer must still
    source-bind the bytes and legally replay the selected game before making a
    validated claim.
    """

    if not isinstance(raw_content, bytes) or not raw_content:
        raise TacticalPgnError("PGN source is empty")
    if len(raw_content) > MAX_TACTICAL_PGN_BYTES:
        raise TacticalPgnError(
            f"PGN source exceeds the {MAX_TACTICAL_PGN_BYTES}-byte limit"
        )
    canonical = _sanitize_chesscom_link(canonical_game_url)
    if canonical is None or canonical != canonical_game_url:
        raise TacticalPgnError("canonical game URL is invalid")
    try:
        text = raw_content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise TacticalPgnError("PGN source must be UTF-8") from exc
    records = _records(text)
    return tuple(
        game_number
        for game_number, (headers, _) in enumerate(records, start=1)
        if _sanitize_chesscom_link(headers.get("Link", "")) == canonical
    )


def parse_tactical_pgn(
    raw_content: bytes,
    *,
    source_id: str,
    resolved_path: str,
    max_games: int,
    game_offset: int = 0,
) -> TacticalPgnBatch:
    source_id = require_nonempty(source_id, "source_id")
    if (
        isinstance(max_games, bool)
        or not isinstance(max_games, int)
        or not 1 <= max_games <= MAX_TACTICAL_PGN_GAMES
    ):
        raise TacticalPgnError(
            f"max_games must be between 1 and {MAX_TACTICAL_PGN_GAMES}"
        )
    if (
        isinstance(game_offset, bool)
        or not isinstance(game_offset, int)
        or not 0 <= game_offset < MAX_TACTICAL_PGN_GAMES
    ):
        raise TacticalPgnError(
            f"game_offset must be between 0 and {MAX_TACTICAL_PGN_GAMES - 1}"
        )
    if not raw_content:
        raise TacticalPgnError("PGN source is empty")
    if len(raw_content) > MAX_TACTICAL_PGN_BYTES:
        raise TacticalPgnError(
            f"PGN source exceeds the {MAX_TACTICAL_PGN_BYTES}-byte limit"
        )
    try:
        text = raw_content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise TacticalPgnError("PGN source must be UTF-8") from exc
    content_hash = hashlib.sha256(raw_content).hexdigest()
    records = _records(text)
    if game_offset >= len(records):
        raise TacticalPgnError("game_offset is beyond the available PGN games")
    games: list[UciGame] = []
    link_claims: list[TacticalPgnLinkClaim] = []
    selected_records = records[game_offset : game_offset + max_games]
    for game_number, (headers, movetext) in enumerate(
        selected_records, start=game_offset + 1
    ):
        missing = [tag for tag in ("White", "Black", "Result") if not headers.get(tag, "").strip()]
        if missing:
            raise TacticalPgnError(
                f"game {game_number}: missing required tags: {', '.join(missing)}"
            )
        if headers.get("SetUp") == "1" or "FEN" in headers:
            raise TacticalPgnError(
                f"game {game_number}: non-standard starting positions are not supported"
            )
        variant = headers.get("Variant", "Standard").strip().casefold()
        if variant != "standard":
            raise TacticalPgnError(f"game {game_number}: unsupported chess variant")
        san_tokens = _san_tokens(
            movetext,
            game_number=game_number,
            header_result=headers["Result"].strip(),
        )
        try:
            moves = san_game_to_uci(san_tokens)
        except SanReplayError as exc:
            raise TacticalPgnError(
                f"game {game_number}: strict SAN replay failed: {exc}"
            ) from exc
        white_id = _competitor_id(headers["White"])
        black_id = _competitor_id(headers["Black"])
        match_id = _match_id(
            content_hash=content_hash,
            game_number=game_number,
            white_id=white_id,
            black_id=black_id,
            moves=moves,
        )
        claimed_url = _sanitize_chesscom_link(headers.get("Link", ""))
        if claimed_url is not None:
            link_claims.append(
                TacticalPgnLinkClaim(
                    tactical_match_id=match_id,
                    game_number=game_number,
                    claimed_url=claimed_url,
                )
            )
        games.append(
            UciGame(
                match_id=match_id,
                white_competitor_id=white_id,
                black_competitor_id=black_id,
                moves=moves,
            )
        )
    if len({game.match_id for game in games}) != len(games):
        raise TacticalPgnError("selected PGN games contain duplicate semantic identities")
    return TacticalPgnBatch(
        source_id=source_id,
        source_content_sha256=content_hash,
        source_byte_length=len(raw_content),
        resolved_path=require_nonempty(resolved_path, "resolved_path"),
        raw_content=raw_content,
        response_game_count=len(records),
        game_offset=game_offset,
        selected_game_count=len(games),
        games=tuple(games),
        link_claims=tuple(link_claims),
    )


def load_tactical_pgn(
    path: Path,
    *,
    source_id: str | None = None,
    max_games: int = 20,
    game_offset: int = 0,
) -> TacticalPgnBatch:
    try:
        resolved = path.resolve(strict=True)
    except OSError:
        raise TacticalPgnError(f"PGN file does not exist: {path}") from None
    if not resolved.is_file():
        raise TacticalPgnError(f"PGN path is not a file: {path}")
    try:
        if resolved.stat().st_size > MAX_TACTICAL_PGN_BYTES:
            raise TacticalPgnError(
                f"PGN source exceeds the {MAX_TACTICAL_PGN_BYTES}-byte limit"
            )
        with resolved.open("rb") as source:
            raw_content = source.read(MAX_TACTICAL_PGN_BYTES)
            overflow = source.read(1)
    except OSError:
        raise TacticalPgnError("PGN file could not be read") from None
    if overflow:
        raise TacticalPgnError(
            f"PGN source exceeds the {MAX_TACTICAL_PGN_BYTES}-byte limit"
        )
    return parse_tactical_pgn(
        raw_content,
        source_id=source_id or resolved.name,
        resolved_path=str(resolved),
        max_games=max_games,
        game_offset=game_offset,
    )


__all__ = [
    "SAN_CONVERTER_VERSION",
    "TACTICAL_PGN_PARSER_VERSION",
    "TacticalPgnBatch",
    "TacticalPgnError",
    "TacticalPgnLinkClaim",
    "load_tactical_pgn",
    "parse_tactical_pgn",
    "tactical_pgn_game_numbers_for_link",
    "tactical_pgn_mainline_san_tokens",
]
