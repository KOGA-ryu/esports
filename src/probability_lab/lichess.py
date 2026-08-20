"""Bounded public Lichess game export with strict retrospective parsing."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from email.message import Message
import json
import re
from types import MappingProxyType
from typing import Callable, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import Request, urlopen

from probability_lab import __version__
from probability_lab.canonical import semantic_id
from probability_lab.domain import (
    Competitor,
    DomainValidationError,
    MatchObservation,
    Outcome,
    require_nonempty,
    require_utc,
    utc_text,
)


LICHESS_API_ORIGIN = "https://lichess.org"
LICHESS_NDJSON_CONTENT_TYPE = "application/x-ndjson"
LICHESS_PARSER_VERSION = "lichess-user-games-ndjson-v1"
LICHESS_CLASSIFIER_VERSION = "lichess-user-games-response-v1"
MAX_EXPORT_GAMES = 1_000
MAX_RESPONSE_GAMES = MAX_EXPORT_GAMES + 100
MAX_RESPONSE_BYTES = 32 * 1024 * 1024
_USERNAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,30}$")
_GAME_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,12}$")
_SAN_TOKEN_RE = re.compile(r"^[KQRBNO0a-h1-8x=+#-]{2,16}$", re.ASCII)
_SUPPORTED_PERF_TYPES = frozenset({"bullet", "blitz", "rapid", "classical"})
_DRAW_STATUSES = frozenset(
    {"draw", "stalemate", "timeout", "outoftime", "insufficientMaterialClaim"}
)


class LichessError(RuntimeError):
    """Safe base error for the public Lichess adapter."""


class LichessTransportError(LichessError):
    """A bounded request could not return response bytes."""


class LichessResponseError(LichessError):
    """Preserved response bytes were not eligible for parsing."""


class LichessParseError(DomainValidationError):
    """A preserved NDJSON response violated the strict game contract."""


@dataclass(frozen=True, slots=True)
class LichessExportRequest:
    username: str
    max_games: int = 200
    perf_types: tuple[str, ...] = ("blitz", "rapid", "classical")
    include_moves: bool = False
    since_utc: datetime | None = None
    until_utc: datetime | None = None

    def __post_init__(self) -> None:
        username = require_nonempty(self.username, "username")
        if not _USERNAME_RE.fullmatch(username):
            raise DomainValidationError("Lichess username contains unsupported characters")
        object.__setattr__(self, "username", username)
        if isinstance(self.max_games, bool) or not isinstance(self.max_games, int):
            raise DomainValidationError("max_games must be an integer")
        if not 1 <= self.max_games <= MAX_EXPORT_GAMES:
            raise DomainValidationError(
                f"max_games must be between 1 and {MAX_EXPORT_GAMES}"
            )
        normalized = tuple(sorted(set(self.perf_types)))
        if not normalized or len(normalized) != len(self.perf_types):
            raise DomainValidationError("perf_types must be non-empty and unique")
        unsupported = set(normalized) - _SUPPORTED_PERF_TYPES
        if unsupported:
            raise DomainValidationError(
                f"unsupported Lichess performance types: {', '.join(sorted(unsupported))}"
            )
        object.__setattr__(self, "perf_types", normalized)
        if not isinstance(self.include_moves, bool):
            raise DomainValidationError("include_moves must be boolean")
        if self.since_utc is not None:
            require_utc(self.since_utc, "since_utc")
        if self.until_utc is not None:
            require_utc(self.until_utc, "until_utc")
        if (
            self.since_utc is not None
            and self.until_utc is not None
            and self.since_utc >= self.until_utc
        ):
            raise DomainValidationError("since_utc must be earlier than until_utc")

    @staticmethod
    def _epoch_milliseconds(value: datetime) -> int:
        return int(value.timestamp() * 1_000)

    @property
    def canonical_url(self) -> str:
        parameters: list[tuple[str, str]] = [
            ("accuracy", "false"),
            ("clocks", "false"),
            ("division", "false"),
            ("evals", "false"),
            ("finished", "true"),
            ("lastFen", "false"),
            ("literate", "false"),
            ("max", str(self.max_games)),
            ("moves", str(self.include_moves).lower()),
            ("ongoing", "false"),
            ("opening", "false"),
            ("perfType", ",".join(self.perf_types)),
            ("pgnInJson", "false"),
            ("rated", "true"),
            ("sort", "dateAsc"),
            ("tags", "false"),
        ]
        if self.since_utc is not None:
            parameters.append(("since", str(self._epoch_milliseconds(self.since_utc))))
        if self.until_utc is not None:
            parameters.append(("until", str(self._epoch_milliseconds(self.until_utc))))
        parameters.sort()
        return (
            f"{LICHESS_API_ORIGIN}/api/games/user/{quote(self.username, safe='')}?"
            f"{urlencode(parameters)}"
        )

    @property
    def request_id(self) -> str:
        return semantic_id(
            "lichess-export-request-v1",
            {
                "canonical_url": self.canonical_url,
                "response_type": LICHESS_NDJSON_CONTENT_TYPE,
            },
        )


@dataclass(frozen=True, slots=True)
class LichessHttpResponse:
    request: LichessExportRequest
    status_code: int
    content_type: str
    content_length: int | None
    retry_after: str | None
    final_url: str
    body: bytes


@dataclass(frozen=True, slots=True)
class LichessParseResult:
    observations: tuple[MatchObservation, ...]
    response_game_count: int
    locally_capped_game_count: int
    overlap_excluded_count: int


class LichessHttpClient:
    """One-request-at-a-time anonymous client with no automatic retry."""

    def __init__(
        self,
        *,
        live: bool,
        opener: Callable[..., object] = urlopen,
        timeout_seconds: float = 30.0,
    ) -> None:
        if not live:
            raise ValueError("Lichess network access requires explicit live=True")
        if not 1.0 <= timeout_seconds <= 60.0:
            raise ValueError("timeout_seconds must be between 1 and 60")
        self._opener = opener
        self._timeout_seconds = timeout_seconds

    @staticmethod
    def _read_bounded(response: object) -> bytes:
        body = response.read(MAX_RESPONSE_BYTES + 1)  # type: ignore[attr-defined]
        if len(body) > MAX_RESPONSE_BYTES:
            raise LichessTransportError("Lichess response exceeded the configured size limit")
        return body

    @staticmethod
    def _header(headers: Message | Mapping[str, str], name: str) -> str | None:
        value = headers.get(name)
        return str(value).strip() if value is not None else None

    def fetch(self, request_contract: LichessExportRequest) -> LichessHttpResponse:
        request = Request(
            request_contract.canonical_url,
            headers={
                "Accept": LICHESS_NDJSON_CONTENT_TYPE,
                "User-Agent": f"esports-probability-lab/{__version__}",
            },
            method="GET",
        )
        try:
            with self._opener(request, timeout=self._timeout_seconds) as response:
                body = self._read_bounded(response)
                headers = response.headers
                status = int(response.getcode())
                final_url = str(response.geturl())
        except HTTPError as error:
            try:
                body = self._read_bounded(error)
                headers = error.headers
                status = int(error.code)
                final_url = str(error.geturl())
            finally:
                error.close()
        except (OSError, TimeoutError, URLError):
            raise LichessTransportError("Lichess request did not return a response") from None
        content_length_text = self._header(headers, "Content-Length")
        try:
            content_length = int(content_length_text) if content_length_text else None
        except ValueError:
            content_length = None
        return LichessHttpResponse(
            request=request_contract,
            status_code=status,
            content_type=self._header(headers, "Content-Type") or "",
            content_length=content_length,
            retry_after=self._header(headers, "Retry-After"),
            final_url=final_url,
            body=body,
        )


def classify_lichess_response(response: LichessHttpResponse) -> tuple[str, str]:
    expected = urlsplit(response.request.canonical_url)
    actual = urlsplit(response.final_url)
    if actual.scheme != "https" or actual.hostname != "lichess.org":
        return "blocked", "unexpected_final_host"
    if actual.path != expected.path:
        return "blocked", "unexpected_final_path"
    if actual.query != expected.query:
        return "blocked", "unexpected_final_query"
    if response.status_code == 429:
        return "blocked", "rate_limited_wait_one_minute"
    if response.status_code != 200:
        return "blocked", "unexpected_http_status"
    if response.content_type.split(";", 1)[0].strip().lower() != LICHESS_NDJSON_CONTENT_TYPE:
        return "blocked", "unexpected_content_type"
    return "candidate", "official_lichess_ndjson_candidate"


def _required_object(value: object, field: str, game_number: int) -> dict[str, object]:
    if not isinstance(value, dict):
        raise LichessParseError(f"game {game_number}: {field} must be an object")
    return value


def _required_text(value: object, field: str, game_number: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LichessParseError(f"game {game_number}: {field} must be a non-empty string")
    return value.strip()


def _required_integer(value: object, field: str, game_number: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise LichessParseError(f"game {game_number}: {field} must be an integer")
    return value


def _parse_san_moves(value: object, game_number: int) -> tuple[str, ...]:
    text = _required_text(value, "moves", game_number)
    moves = tuple(text.split())
    if not 2 <= len(moves) <= 700:
        raise LichessParseError(
            f"game {game_number}: moves must contain between 2 and 700 plies"
        )
    for move in moves:
        if not _SAN_TOKEN_RE.fullmatch(move):
            raise LichessParseError(f"game {game_number}: invalid SAN move token")
    return moves


def _millisecond_utc(value: object, field: str, game_number: int) -> datetime:
    milliseconds = _required_integer(value, field, game_number)
    if milliseconds < 0:
        raise LichessParseError(f"game {game_number}: {field} cannot be negative")
    try:
        return datetime.fromtimestamp(milliseconds / 1_000, tz=timezone.utc)
    except (OverflowError, OSError, ValueError) as exc:
        raise LichessParseError(f"game {game_number}: {field} is outside UTC range") from exc


def _player(
    value: object, *, color: str, game_number: int
) -> tuple[Competitor, int, bool]:
    player = _required_object(value, f"players.{color}", game_number)
    user = _required_object(player.get("user"), f"players.{color}.user", game_number)
    user_id = _required_text(user.get("id"), f"players.{color}.user.id", game_number)
    name = _required_text(user.get("name"), f"players.{color}.user.name", game_number)
    rating = _required_integer(player.get("rating"), f"players.{color}.rating", game_number)
    if not 1 <= rating <= 9_999:
        raise LichessParseError(f"game {game_number}: players.{color}.rating is invalid")
    provisional = player.get("provisional", False)
    if not isinstance(provisional, bool):
        raise LichessParseError(
            f"game {game_number}: players.{color}.provisional must be boolean"
        )
    return Competitor(f"lichess-user:{user_id.casefold()}", name), rating, provisional


def parse_lichess_ndjson(
    body: bytes,
    *,
    request_contract: LichessExportRequest,
) -> LichessParseResult:
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise LichessParseError("Lichess NDJSON must be UTF-8") from exc
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise LichessParseError("Lichess response contained no completed games")
    if len(lines) > MAX_RESPONSE_GAMES:
        raise LichessParseError("Lichess response exceeded the hard response game bound")
    observations: list[MatchObservation] = []
    seen_ids: set[str] = set()
    for game_number, line in enumerate(lines, start=1):
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise LichessParseError(f"game {game_number}: invalid NDJSON object") from exc
        game = _required_object(payload, "game", game_number)
        game_id = _required_text(game.get("id"), "id", game_number)
        if not _GAME_ID_RE.fullmatch(game_id):
            raise LichessParseError(f"game {game_number}: invalid Lichess game ID")
        if game_id in seen_ids:
            raise LichessParseError(f"game {game_number}: duplicate Lichess game ID")
        seen_ids.add(game_id)
        if game.get("rated") is not True:
            raise LichessParseError(f"game {game_number}: response violated rated=true")
        if game.get("variant") != "standard":
            raise LichessParseError(f"game {game_number}: only standard chess is supported")
        perf = _required_text(game.get("perf"), "perf", game_number)
        if perf not in request_contract.perf_types:
            raise LichessParseError(f"game {game_number}: response violated perfType filter")
        speed = _required_text(game.get("speed"), "speed", game_number)
        event_start = _millisecond_utc(game.get("createdAt"), "createdAt", game_number)
        observed_at = _millisecond_utc(game.get("lastMoveAt"), "lastMoveAt", game_number)
        if observed_at < event_start:
            raise LichessParseError(f"game {game_number}: lastMoveAt precedes createdAt")
        players = _required_object(game.get("players"), "players", game_number)
        white, white_rating, white_provisional = _player(
            players.get("white"), color="white", game_number=game_number
        )
        black, black_rating, black_provisional = _player(
            players.get("black"), color="black", game_number=game_number
        )
        target_id = f"lichess-user:{request_contract.username.casefold()}"
        if target_id not in {white.competitor_id, black.competitor_id}:
            raise LichessParseError(
                f"game {game_number}: response game does not include requested user"
            )
        status = _required_text(game.get("status"), "status", game_number)
        winner = game.get("winner")
        if winner == "white":
            outcome = Outcome.SIDE_A_WIN
        elif winner == "black":
            outcome = Outcome.SIDE_B_WIN
        elif winner is None and status in _DRAW_STATUSES:
            outcome = Outcome.DRAW
        else:
            raise LichessParseError(
                f"game {game_number}: unsupported or unresolved result status"
            )
        moves_san = (
            _parse_san_moves(game.get("moves"), game_number)
            if request_contract.include_moves
            else ()
        )
        metadata = MappingProxyType(
            {
                "adapter": "lichess-user-games-ndjson",
                "api_game_id": game_id,
                "declared_ratings_retrospective": "true",
                "parser_version": LICHESS_PARSER_VERSION,
                "perf": perf,
                "rated": "true",
                "side_a_declared_rating": str(white_rating),
                "side_a_provisional": str(white_provisional).lower(),
                "side_b_declared_rating": str(black_rating),
                "side_b_provisional": str(black_provisional).lower(),
                "source_username": request_contract.username,
                "speed": speed,
                "status": status,
                "variant": "standard",
                **(
                    {
                        "move_count": str(len(moves_san)),
                        "moves_san": " ".join(moves_san),
                    }
                    if request_contract.include_moves
                    else {}
                ),
            }
        )
        observations.append(
            MatchObservation(
                match_id=semantic_id("lichess-game-v1", {"game_id": game_id}),
                source_id="lichess-api:user-game-export-v1",
                event_start_utc=event_start,
                observed_at_utc=observed_at,
                side_a=white,
                side_b=black,
                outcome=outcome,
                metadata=metadata,
            )
        )
    ordered = sorted(observations, key=lambda item: item.event_start_utc)
    if ordered != observations:
        raise LichessParseError("Lichess response did not honor sort=dateAsc")

    # The live API can slightly overshoot its requested `max`. Preserve and
    # validate every returned object, but enforce the user's sample bound here.
    locally_capped = observations[: request_contract.max_games]
    eligible: list[MatchObservation] = []
    overlap_excluded_count = 0
    for observation in locally_capped:
        if eligible and observation.event_start_utc <= eligible[-1].observed_at_utc:
            overlap_excluded_count += 1
            continue
        eligible.append(observation)
    if not eligible:
        raise LichessParseError("Lichess response contained no no-lookahead eligible games")
    return LichessParseResult(
        observations=tuple(eligible),
        response_game_count=len(lines),
        locally_capped_game_count=len(locally_capped),
        overlap_excluded_count=overlap_excluded_count,
    )


def response_summary(response: LichessHttpResponse) -> Mapping[str, object]:
    """Return safe public diagnostics without response content."""

    return MappingProxyType(
        {
            "content_length": response.content_length,
            "content_type": response.content_type,
            "final_url": response.final_url,
            "retry_after": response.retry_after,
            "status_code": response.status_code,
        }
    )
