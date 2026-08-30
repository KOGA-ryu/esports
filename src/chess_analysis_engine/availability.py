from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit

from .models import GameAnalysis
from .pgn import ParsedGame, analyze_mechanics, read_single_pgn_text
from .snapshots import parse_cutoff_utc
from .statistics import summarize_corpus
from .storage import (
    AnalysisStore,
    SourceAvailabilityBinding,
    StoredAnalysisRecord,
    StoredSourceAvailability,
)


CHESSCOM_SOURCE_KIND = "chess-com-archive-v1"
CHESSCOM_BINDING_SCHEMA = "clean-chess-chesscom-archive-binding-v1"
PREGAME_SNAPSHOT_SCHEMA = "clean-chess-player-pregame-snapshot-v1"
MAXIMUM_ARCHIVE_BYTES = 64 * 1024 * 1024
MAXIMUM_ARCHIVE_GAMES = 10_000
MAXIMUM_EMBEDDED_PGN_BYTES = 2 * 1024 * 1024
MAXIMUM_SOURCE_URL_BYTES = 2_048
MAXIMUM_SOURCE_UUID_BYTES = 128
MAXIMUM_SOURCE_USERNAME_BYTES = 128


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    output: dict[str, object] = {}
    for key, value in pairs:
        if key in output:
            raise ValueError(f"Chess.com archive repeats JSON key {key!r}")
        output[key] = value
    return output


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Chess.com archive contains non-finite JSON value {value}")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _epoch_utc(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("Chess.com end_time must be a positive integer epoch second")
    try:
        parsed = datetime.fromtimestamp(value, tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        raise ValueError("Chess.com end_time is outside the supported UTC range") from None
    return parsed.strftime("%Y-%m-%dT%H:%M:%SZ")


def _chesscom_url(value: object) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError("Chess.com game URL must be a trimmed string")
    if len(value.encode("utf-8")) > MAXIMUM_SOURCE_URL_BYTES:
        raise ValueError("Chess.com game URL exceeds the supported size bound")
    parsed = urlsplit(value)
    host = (parsed.hostname or "").casefold()
    try:
        port = parsed.port
    except ValueError:
        raise ValueError("Chess.com game URL has an invalid port") from None
    if (
        parsed.scheme != "https"
        or (host != "chess.com" and not host.endswith(".chess.com"))
        or port not in {None, 443}
        or not parsed.path.startswith("/game/")
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise ValueError("Chess.com game URL is outside the supported HTTPS game scope")
    return value


def _source_game_key(game: Mapping[str, object], url: str) -> str:
    uuid = game.get("uuid")
    if uuid is None:
        return f"url:{url}"
    if not isinstance(uuid, str) or not uuid or uuid != uuid.strip():
        raise ValueError("Chess.com game UUID must be a trimmed string")
    try:
        uuid_bytes = uuid.encode("ascii")
    except UnicodeEncodeError:
        raise ValueError("Chess.com game UUID must be ASCII") from None
    if len(uuid_bytes) > MAXIMUM_SOURCE_UUID_BYTES or any(
        byte < 0x21 or byte > 0x7E for byte in uuid_bytes
    ):
        raise ValueError("Chess.com game UUID is outside the supported bound")
    return f"uuid:{uuid}"


def _structured_participant_usernames(
    game: Mapping[str, object],
    *,
    ordinal: int,
) -> tuple[str | None, str | None]:
    has_white = "white" in game
    has_black = "black" in game
    if not has_white and not has_black:
        return None, None
    if has_white != has_black:
        raise ValueError(
            f"Chess.com game {ordinal} must provide both structured participants"
        )

    output: list[str] = []
    for color in ("white", "black"):
        participant = game[color]
        if not isinstance(participant, dict):
            raise ValueError(
                f"Chess.com game {ordinal} {color} participant is not an object"
            )
        username = participant.get("username")
        if (
            not isinstance(username, str)
            or not username
            or username != username.strip()
            or len(username.encode("utf-8")) > MAXIMUM_SOURCE_USERNAME_BYTES
        ):
            raise ValueError(
                f"Chess.com game {ordinal} {color} username is invalid"
            )
        output.append(username)
    return output[0], output[1]


def _same_game_facts(left: GameAnalysis, right: GameAnalysis) -> bool:
    return (
        left.game_id == right.game_id
        and left.white.casefold() == right.white.casefold()
        and left.black.casefold() == right.black.casefold()
        and left.result == right.result
        and left.time_control == right.time_control
        and left.start_fen == right.start_fen
        and tuple(move.uci for move in left.moves)
        == tuple(move.uci for move in right.moves)
    )


def _validate_end_after_start(game: GameAnalysis, source_end_time_utc: str) -> None:
    evidence = game.event_time
    if evidence is None or evidence.status == "unavailable":
        return
    if evidence.status == "exact-utc":
        if evidence.event_start_utc is None or source_end_time_utc < evidence.event_start_utc:
            raise ValueError("Chess.com game end precedes its exact PGN start")
    elif (
        evidence.calendar_date is None
        or source_end_time_utc[:10] < evidence.calendar_date
    ):
        raise ValueError("Chess.com game end precedes its PGN calendar date")


def _plan_statuses(
    bindings: tuple[SourceAvailabilityBinding, ...],
    existing: tuple[StoredSourceAvailability, ...],
) -> tuple[str, ...]:
    by_identity = {
        (
            row.binding.source_kind,
            row.binding.source_document_sha256,
            row.binding.source_game_ordinal,
        ): row.binding
        for row in existing
    }
    by_source_key: dict[tuple[str, str], set[tuple[str, str, str]]] = defaultdict(set)
    by_game: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in existing:
        binding = row.binding
        by_source_key[(binding.source_kind, binding.source_game_key)].add(
            (binding.game_id, binding.source_url, binding.source_end_time_utc)
        )
        by_game[(binding.source_kind, binding.game_id)].add(
            binding.source_end_time_utc
        )

    statuses: list[str] = []
    for binding in bindings:
        identity = (
            binding.source_kind,
            binding.source_document_sha256,
            binding.source_game_ordinal,
        )
        prior = by_identity.get(identity)
        if prior is not None:
            if prior != binding:
                raise ValueError("source availability document identity conflicts")
            statuses.append("reused")
            continue
        source_facts = (
            binding.game_id,
            binding.source_url,
            binding.source_end_time_utc,
        )
        prior_source_facts = by_source_key[
            (binding.source_kind, binding.source_game_key)
        ]
        if prior_source_facts and prior_source_facts != {source_facts}:
            raise ValueError("Chess.com source game key conflicts with prior evidence")
        prior_end_times = by_game[(binding.source_kind, binding.game_id)]
        if prior_end_times and prior_end_times != {binding.source_end_time_utc}:
            raise ValueError("Chess.com game end time conflicts with prior evidence")
        by_identity[identity] = binding
        prior_source_facts.add(source_facts)
        prior_end_times.add(binding.source_end_time_utc)
        statuses.append("would-create")
    return tuple(statuses)


@dataclass(frozen=True, slots=True)
class ChessComArchiveBindingReport:
    archive_path: str
    dry_run: bool
    source_document_sha256: str
    source_document_byte_count: int
    source_game_count: int
    standard_chess_game_count: int
    excluded_variant_game_count: int
    matched_game_count: int
    unmatched_source_game_keys: tuple[str, ...]
    created_count: int
    reused_count: int
    would_create_count: int
    observation_times_utc: tuple[str, ...]

    @property
    def status(self) -> str:
        if self.matched_game_count == 0:
            return "no-matching-stored-analysis"
        return "planned" if self.dry_run else "completed"

    def to_mapping(self) -> dict[str, Any]:
        return {
            "archive_path": self.archive_path,
            "claim_boundary": {
                "archive_bytes_content_addressed": True,
                "dry_run_writes_database": False,
                "end_time_is_provider_attributed_source_claim": True,
                "historical_retrieval_time_inferred_from_file_metadata": False,
                "local_observation_time_is_recorded_only_on_execute": True,
                "network_or_engine_used": False,
                "provider_origin_cryptographically_authenticated": False,
                "unmatched_games_are_not_silently_bound": True,
            },
            "coverage": {
                "created_count": self.created_count,
                "excluded_variant_game_count": self.excluded_variant_game_count,
                "matched_game_count": self.matched_game_count,
                "reused_count": self.reused_count,
                "source_game_count": self.source_game_count,
                "standard_chess_game_count": self.standard_chess_game_count,
                "unmatched_game_count": len(self.unmatched_source_game_keys),
                "would_create_count": self.would_create_count,
            },
            "dry_run": self.dry_run,
            "observation_times_utc": list(self.observation_times_utc),
            "schema": CHESSCOM_BINDING_SCHEMA,
            "source_document_byte_count": self.source_document_byte_count,
            "source_document_sha256": self.source_document_sha256,
            "status": self.status,
            "unmatched_source_game_keys": list(self.unmatched_source_game_keys),
        }


@dataclass(frozen=True, slots=True)
class _ChessComArchiveGame:
    parsed: ParsedGame
    analysis: GameAnalysis
    source_white_username: str | None
    source_black_username: str | None
    source_game_key: str
    source_url: str
    source_end_time_utc: str


@dataclass(frozen=True, slots=True)
class _ParsedChessComArchive:
    source_document_sha256: str
    source_document_byte_count: int
    source_game_count: int
    standard_games: tuple[_ChessComArchiveGame, ...]
    excluded_variant_game_count: int


def _validate_chesscom_archive_player_month(
    archive: _ParsedChessComArchive,
    *,
    player: str,
    year: int,
    month: int,
    require_structured_scope: bool = False,
) -> None:
    """Require every standard source game to belong to one requested player-month."""

    if not isinstance(archive, _ParsedChessComArchive):
        raise TypeError("Chess.com player-month validation requires a parsed archive")
    if type(require_structured_scope) is not bool:
        raise TypeError("structured Chess.com scope requirement must be boolean")
    if (
        not isinstance(player, str)
        or not player
        or player != player.strip()
    ):
        raise ValueError("requested Chess.com player is invalid")
    if (
        isinstance(year, bool)
        or not isinstance(year, int)
        or isinstance(month, bool)
        or not isinstance(month, int)
        or year < 1
        or month < 1
        or month > 12
    ):
        raise ValueError("requested Chess.com year or month is invalid")

    normalized_player = player.casefold()
    expected_month_prefix = f"{year:04d}-{month:02d}-"
    for source_game in archive.standard_games:
        has_structured_participants = (
            source_game.source_white_username is not None
            and source_game.source_black_username is not None
        )
        if require_structured_scope and not has_structured_participants:
            raise ValueError(
                "incremental Chess.com archives require structured participants"
            )
        if require_structured_scope and not source_game.source_game_key.startswith(
            "uuid:"
        ):
            raise ValueError(
                "incremental Chess.com archives require a stable source UUID"
            )
        white = (
            source_game.source_white_username
            if has_structured_participants
            else source_game.analysis.white
        )
        black = (
            source_game.source_black_username
            if has_structured_participants
            else source_game.analysis.black
        )
        if sum(
            username.casefold() == normalized_player
            for username in (white, black)
        ) != 1:
            raise ValueError(
                "Chess.com archive game does not contain the requested player "
                "on exactly one side"
            )
        if not source_game.source_end_time_utc.startswith(expected_month_prefix):
            raise ValueError(
                "Chess.com archive game end time is outside the requested UTC month"
            )


def _parse_chesscom_archive_bytes(
    *,
    archive_path: Path,
    raw: bytes,
) -> _ParsedChessComArchive:
    if not isinstance(archive_path, Path) or not archive_path.is_absolute():
        raise TypeError("Chess.com archive path must be an absolute Path")
    if not isinstance(raw, bytes):
        raise TypeError("Chess.com archive payload must be bytes")
    if not raw or len(raw) > MAXIMUM_ARCHIVE_BYTES:
        raise ValueError("Chess.com archive size is outside the supported bound")
    try:
        value = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Chess.com archive must be valid UTF-8 JSON") from exc
    if not isinstance(value, dict) or set(value) != {"games"}:
        raise ValueError("Chess.com archive must contain exactly one games collection")
    source_games = value["games"]
    if not isinstance(source_games, list) or len(source_games) > MAXIMUM_ARCHIVE_GAMES:
        raise ValueError("Chess.com archive games collection is invalid or oversized")

    document_sha256 = hashlib.sha256(raw).hexdigest()
    excluded_variant_count = 0
    now_utc = _utc_now()
    seen_source_keys: set[str] = set()
    seen_game_ids: set[str] = set()
    standard_games: list[_ChessComArchiveGame] = []
    for ordinal, source_game in enumerate(source_games, start=1):
        if not isinstance(source_game, dict):
            raise ValueError(f"Chess.com game {ordinal} is not an object")
        rules = source_game.get("rules")
        if not isinstance(rules, str) or not rules:
            raise ValueError(f"Chess.com game {ordinal} has no valid rules field")
        if rules != "chess":
            excluded_variant_count += 1
            continue
        url = _chesscom_url(source_game.get("url"))
        source_key = _source_game_key(source_game, url)
        if source_key in seen_source_keys:
            raise ValueError("Chess.com archive repeats a source game key")
        seen_source_keys.add(source_key)
        source_end_time_utc = _epoch_utc(source_game.get("end_time"))
        if source_end_time_utc > now_utc:
            raise ValueError("Chess.com source reports an end time in the future")
        pgn = source_game.get("pgn")
        if not isinstance(pgn, str) or not pgn:
            raise ValueError(f"Chess.com game {ordinal} has no PGN")
        if len(pgn.encode("utf-8")) > MAXIMUM_EMBEDDED_PGN_BYTES:
            raise ValueError(f"Chess.com game {ordinal} PGN exceeds the size bound")
        parsed = read_single_pgn_text(
            pgn,
            source_file_sha256=document_sha256,
            source_file_byte_count=len(raw),
            source_game_ordinal=ordinal,
            source_path=archive_path,
        )
        source_analysis = analyze_mechanics(parsed)
        source_white_username, source_black_username = (
            _structured_participant_usernames(source_game, ordinal=ordinal)
        )
        if source_white_username is not None and (
            source_white_username != source_analysis.white
            or source_black_username != source_analysis.black
        ):
            raise ValueError(
                "Chess.com structured participants disagree with the PGN headers"
            )
        _validate_end_after_start(source_analysis, source_end_time_utc)
        if source_analysis.game_id in seen_game_ids:
            raise ValueError("Chess.com archive repeats a stable analyzed game")
        seen_game_ids.add(source_analysis.game_id)
        standard_games.append(
            _ChessComArchiveGame(
                parsed=parsed,
                analysis=source_analysis,
                source_white_username=source_white_username,
                source_black_username=source_black_username,
                source_game_key=source_key,
                source_url=url,
                source_end_time_utc=source_end_time_utc,
            )
        )
    return _ParsedChessComArchive(
        source_document_sha256=document_sha256,
        source_document_byte_count=len(raw),
        source_game_count=len(source_games),
        standard_games=tuple(standard_games),
        excluded_variant_game_count=excluded_variant_count,
    )


def bind_chesscom_archive(
    store: AnalysisStore,
    archive_path: Path,
    *,
    dry_run: bool = True,
) -> ChessComArchiveBindingReport:
    if not isinstance(store, AnalysisStore):
        raise TypeError("Chess.com binding store must be an AnalysisStore")
    if not store.path.is_file():
        raise ValueError("analysis database does not exist")
    if not isinstance(archive_path, Path):
        raise TypeError("Chess.com archive path must be a Path")
    path = archive_path.expanduser().absolute()
    if path.is_symlink() or not path.is_file():
        raise ValueError("Chess.com archive must be an existing non-symlink file")
    raw = path.read_bytes()
    return _bind_chesscom_archive_bytes(
        store,
        archive_path=path,
        raw=raw,
        dry_run=dry_run,
    )


def _bind_chesscom_archive_bytes(
    store: AnalysisStore,
    *,
    archive_path: Path,
    raw: bytes,
    dry_run: bool,
    expected_player: str | None = None,
    expected_year: int | None = None,
    expected_month: int | None = None,
    require_structured_scope: bool = False,
) -> ChessComArchiveBindingReport:
    """Validate and bind exact bytes already held by a package-internal caller."""
    if not isinstance(store, AnalysisStore):
        raise TypeError("Chess.com binding store must be an AnalysisStore")
    if not store.path.is_file():
        raise ValueError("analysis database does not exist")
    if not isinstance(archive_path, Path) or not archive_path.is_absolute():
        raise TypeError("Chess.com archive path must be an absolute Path")
    if not isinstance(raw, bytes):
        raise TypeError("Chess.com archive payload must be bytes")
    if type(require_structured_scope) is not bool:
        raise TypeError("structured Chess.com scope requirement must be boolean")
    path = archive_path
    archive = _parse_chesscom_archive_bytes(archive_path=path, raw=raw)
    requested_scope = (expected_player, expected_year, expected_month)
    if any(value is not None for value in requested_scope):
        if any(value is None for value in requested_scope):
            raise TypeError("Chess.com expected player-month must be complete")
        _validate_chesscom_archive_player_month(
            archive,
            player=expected_player,
            year=expected_year,
            month=expected_month,
            require_structured_scope=require_structured_scope,
        )
    elif require_structured_scope:
        raise TypeError("structured Chess.com scope requires an expected player-month")
    analyses = {row.analysis.game_id: row.analysis for row in store.analyses_with_recorded_at()}
    bindings: list[SourceAvailabilityBinding] = []
    unmatched: list[str] = []
    for source_game in archive.standard_games:
        source_analysis = source_game.analysis
        parsed = source_game.parsed
        stored = analyses.get(source_analysis.game_id)
        if stored is None:
            unmatched.append(source_game.source_game_key)
            continue
        if not _same_game_facts(source_analysis, stored):
            raise ValueError("Chess.com PGN conflicts with the stored game analysis")
        bindings.append(
            SourceAvailabilityBinding(
                game_id=stored.game_id,
                source_kind=CHESSCOM_SOURCE_KIND,
                source_document_sha256=archive.source_document_sha256,
                source_document_byte_count=archive.source_document_byte_count,
                source_path=path,
                source_game_ordinal=parsed.source_game_ordinal,
                source_game_key=source_game.source_game_key,
                source_url=source_game.source_url,
                source_pgn_sha256=parsed.source_pgn_sha256,
                source_end_time_utc=source_game.source_end_time_utc,
            )
        )

    binding_tuple = tuple(bindings)
    planned_statuses = _plan_statuses(
        binding_tuple,
        store.source_availability_records(),
    )
    if dry_run:
        statuses = planned_statuses
    else:
        statuses = store.record_source_availability(binding_tuple)
    observed = tuple(
        sorted(
            {
                row.observed_at_utc
                for row in store.source_availability_records()
                if row.binding.source_kind == CHESSCOM_SOURCE_KIND
                and row.binding.source_document_sha256 == archive.source_document_sha256
            }
        )
    )
    return ChessComArchiveBindingReport(
        archive_path=str(path),
        dry_run=dry_run,
        source_document_sha256=archive.source_document_sha256,
        source_document_byte_count=archive.source_document_byte_count,
        source_game_count=archive.source_game_count,
        standard_chess_game_count=len(archive.standard_games),
        excluded_variant_game_count=archive.excluded_variant_game_count,
        matched_game_count=len(binding_tuple),
        unmatched_source_game_keys=tuple(sorted(unmatched)),
        created_count=sum(status == "created" for status in statuses),
        reused_count=sum(status == "reused" for status in statuses),
        would_create_count=sum(status == "would-create" for status in statuses),
        observation_times_utc=observed,
    )


@dataclass(frozen=True, slots=True)
class _PregameGameDecision:
    game_id: str
    admitted: bool
    blocking_clocks: tuple[str, ...]
    source_end_time_utc: str | None
    source_observed_at_utc: str | None
    analysis_recorded_at_utc: str
    operational_available_at_utc: str | None
    source_lineage_count: int
    source_document_sha256: str | None
    source_game_ordinal: int | None
    source_game_key: str | None
    source_url: str | None

    def to_mapping(self) -> dict[str, Any]:
        return {
            "admitted": self.admitted,
            "analysis_recorded_at_utc": self.analysis_recorded_at_utc,
            "blocking_clocks": list(self.blocking_clocks),
            "game_id": self.game_id,
            "operational_available_at_utc": self.operational_available_at_utc,
            "source_lineage_count": self.source_lineage_count,
            "source_document_sha256": self.source_document_sha256,
            "source_end_time_utc": self.source_end_time_utc,
            "source_game_key": self.source_game_key,
            "source_game_ordinal": self.source_game_ordinal,
            "source_observed_at_utc": self.source_observed_at_utc,
            "source_url": self.source_url,
        }


@dataclass(frozen=True, slots=True)
class PlayerPregameSnapshot:
    player: str
    cutoff_utc: str
    input_game_count: int
    decisions: tuple[_PregameGameDecision, ...]
    player_summary: Mapping[str, Any] | None

    @property
    def admitted_game_count(self) -> int:
        return sum(decision.admitted for decision in self.decisions)

    def __post_init__(self) -> None:
        if not self.player or self.player != self.player.strip().casefold():
            raise ValueError("pregame snapshot player must be normalized and nonempty")
        parse_cutoff_utc(self.cutoff_utc)
        if self.input_game_count < len(self.decisions):
            raise ValueError("pregame player-game count exceeds corpus input count")
        if len({decision.game_id for decision in self.decisions}) != len(self.decisions):
            raise ValueError("pregame snapshot decisions repeat a game ID")
        admitted = self.admitted_game_count
        if (self.player_summary is None) != (admitted == 0):
            raise ValueError("pregame summary and admitted games disagree")
        if self.player_summary is not None and (
            self.player_summary.get("player") != self.player
            or self.player_summary.get("games") != admitted
        ):
            raise ValueError("pregame summary does not match its decisions")

    def to_mapping(self) -> dict[str, Any]:
        blocking = Counter(
            clock for decision in self.decisions for clock in decision.blocking_clocks
        )
        admitted_times = sorted(
            decision.operational_available_at_utc
            for decision in self.decisions
            if decision.admitted and decision.operational_available_at_utc is not None
        )
        if not self.decisions:
            status = "player-not-found"
        elif not self.admitted_game_count:
            status = "no-operationally-available-prior-games"
        else:
            status = "strict-local-pregame-snapshot-available"
        return {
            "admission_policy": {
                "analysis_recorded_at_must_precede_cutoff": True,
                "cutoff_equality_excluded": True,
                "source_end_time_must_precede_cutoff": True,
                "source_observed_at_must_precede_cutoff": True,
            },
            "claim_boundary": {
                "descriptive_only": True,
                "effective_sample_size_estimated": False,
                "historical_retrieval_time_inferred": False,
                "independence_assumed": False,
                "local_source_bytes_are_hash_bound": True,
                "operational_availability_is_maximum_of_three_clocks": True,
                "prediction_or_causality_claim": False,
                "provider_origin_cryptographically_authenticated": False,
                "source_observed_clock_is_local_binding_time": True,
            },
            "coverage": {
                "admitted_availability_range": {
                    "first": admitted_times[0] if admitted_times else None,
                    "last": admitted_times[-1] if admitted_times else None,
                },
                "admitted_game_count": self.admitted_game_count,
                "blocking_clock_counts": dict(sorted(blocking.items())),
                "excluded_game_count": len(self.decisions) - self.admitted_game_count,
                "input_game_count": self.input_game_count,
                "player_game_count": len(self.decisions),
                "unrelated_game_count": self.input_game_count - len(self.decisions),
            },
            "cutoff_utc": self.cutoff_utc,
            "decisions": [decision.to_mapping() for decision in self.decisions],
            "player": self.player,
            "player_summary": (
                None if self.player_summary is None else dict(self.player_summary)
            ),
            "schema": PREGAME_SNAPSHOT_SCHEMA,
            "status": status,
        }


def _pregame_decision(
    record: StoredAnalysisRecord,
    sources: tuple[StoredSourceAvailability, ...],
    *,
    cutoff: datetime,
) -> _PregameGameDecision:
    if not sources:
        return _PregameGameDecision(
            game_id=record.analysis.game_id,
            admitted=False,
            blocking_clocks=("source-completion-evidence-unavailable",),
            source_end_time_utc=None,
            source_observed_at_utc=None,
            analysis_recorded_at_utc=record.recorded_at_utc,
            operational_available_at_utc=None,
            source_lineage_count=0,
            source_document_sha256=None,
            source_game_ordinal=None,
            source_game_key=None,
            source_url=None,
        )
    candidates = []
    for source in sources:
        available_at = max(
            source.binding.source_end_time_utc,
            source.observed_at_utc,
            record.recorded_at_utc,
        )
        candidates.append(
            (
                available_at,
                source.observed_at_utc,
                source.binding.source_document_sha256,
                source.binding.source_game_ordinal,
                source,
            )
        )
    available_at, _, _, _, selected = min(candidates)
    blocking: list[str] = []
    source_end = datetime.strptime(
        selected.binding.source_end_time_utc,
        "%Y-%m-%dT%H:%M:%SZ",
    ).replace(tzinfo=timezone.utc)
    source_observed = datetime.strptime(
        selected.observed_at_utc,
        "%Y-%m-%dT%H:%M:%SZ",
    ).replace(tzinfo=timezone.utc)
    analysis_recorded = datetime.strptime(
        record.recorded_at_utc,
        "%Y-%m-%dT%H:%M:%SZ",
    ).replace(tzinfo=timezone.utc)
    if source_end >= cutoff:
        blocking.append("game-completion-not-strictly-prior")
    if source_observed >= cutoff:
        blocking.append("source-observation-not-strictly-prior")
    if analysis_recorded >= cutoff:
        blocking.append("analysis-record-not-strictly-prior")
    binding = selected.binding
    return _PregameGameDecision(
        game_id=record.analysis.game_id,
        admitted=not blocking,
        blocking_clocks=tuple(blocking),
        source_end_time_utc=binding.source_end_time_utc,
        source_observed_at_utc=selected.observed_at_utc,
        analysis_recorded_at_utc=record.recorded_at_utc,
        operational_available_at_utc=available_at,
        source_lineage_count=len(sources),
        source_document_sha256=binding.source_document_sha256,
        source_game_ordinal=binding.source_game_ordinal,
        source_game_key=binding.source_game_key,
        source_url=binding.source_url,
    )


def build_player_pregame_snapshot(
    store: AnalysisStore,
    *,
    player: str,
    cutoff_utc: datetime,
) -> PlayerPregameSnapshot:
    if not isinstance(store, AnalysisStore):
        raise TypeError("pregame snapshot store must be an AnalysisStore")
    if not isinstance(player, str) or not player.strip():
        raise ValueError("pregame snapshot player must be a nonempty string")
    if not isinstance(cutoff_utc, datetime) or cutoff_utc.tzinfo is None:
        raise TypeError("pregame cutoff must be a timezone-aware datetime")
    normalized_player = player.strip().casefold()
    cutoff = cutoff_utc.astimezone(timezone.utc)
    cutoff_text = (
        cutoff.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        if cutoff.microsecond
        else cutoff.strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    records = tuple(store.analyses_with_recorded_at())
    by_source_game: dict[str, list[StoredSourceAvailability]] = defaultdict(list)
    for source in store.source_availability_records():
        by_source_game[source.binding.game_id].append(source)
    player_records = tuple(
        record
        for record in records
        if normalized_player
        in {
            record.analysis.white.casefold(),
            record.analysis.black.casefold(),
        }
    )
    decisions = tuple(
        sorted(
            (
                _pregame_decision(
                    record,
                    tuple(by_source_game.get(record.analysis.game_id, ())),
                    cutoff=cutoff,
                )
                for record in player_records
            ),
            key=lambda decision: (
                decision.operational_available_at_utc or "9999-12-31T23:59:59Z",
                decision.game_id,
            ),
        )
    )
    admitted_ids = {decision.game_id for decision in decisions if decision.admitted}
    admitted_games = tuple(
        record.analysis for record in player_records if record.analysis.game_id in admitted_ids
    )
    player_summary: Mapping[str, Any] | None = None
    if admitted_games:
        summary = summarize_corpus(admitted_games)
        matches = [
            row for row in summary["players"] if row["player"] == normalized_player
        ]
        if len(matches) != 1:
            raise ValueError("pregame summary did not resolve the requested player")
        player_summary = matches[0]
    return PlayerPregameSnapshot(
        player=normalized_player,
        cutoff_utc=cutoff_text,
        input_game_count=len(records),
        decisions=decisions,
        player_summary=player_summary,
    )
