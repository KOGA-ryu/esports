"""Additive Chess.com mixed-variant quarantine and standard-subset trust.

The legacy Chess.com parser intentionally remains an all-record strict parser.
This module owns a separate parser pair and trust contract for archive months
that mix standard chess with unsupported variants.  Every raw record is either
admitted as a fully validated standard game or retained in an append-only,
content-addressed quarantine receipt.  Only exact, two-source standard sets may
form a trusted bundle.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re
import sqlite3
import time
from types import MappingProxyType
from typing import Callable, Mapping

from probability_lab.acquisition import SourceAcquisition
from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.chesscom import (
    CHESSCOM_CLASSIFIER_VERSION,
    CHESSCOM_MONTH_JSON_PARSER_VERSION,
    CHESSCOM_MONTH_PGN_PARSER_VERSION,
    MAX_ATTEMPTS,
    MAX_MONTH_GAMES,
    MAX_PGN_GAME_BYTES,
    ChessComArchiveIndex,
    ChessComArchiveMonth,
    ChessComCollectedResponse,
    ChessComConsistencyError,
    ChessComEvidenceStore,
    ChessComGame,
    ChessComHttpClient,
    ChessComParseError,
    ChessComPgnGame,
    ChessComPlayer,
    ChessComRequest,
    ChessComRequestKind,
    ChessComResponseError,
    _PGN_START_RE,
    _PGN_TAG_RE,
    _RULES,
    _TIME_CLASSES,
    _UUID_RE,
    _canonical_game_url,
    _json_object,
    _normalized_mainline_hash,
    _parse_single_pgn,
    _pgn_variant_semantics,
    _required_text,
    _result_from_players,
    _unescape_pgn_tag,
    chesscom_retry_delay_seconds,
    classify_chesscom_response,
    parse_chesscom_archive_index,
    parse_chesscom_month_json,
    parse_chesscom_month_pgn,
)
from probability_lab.domain import DomainValidationError, require_utc, utc_text
from probability_lab.ledger import LedgerConflictError


CHESSCOM_STANDARD_SUBSET_JSON_PARSER_VERSION = (
    "chesscom-month-json-standard-subset-v1"
)
CHESSCOM_STANDARD_SUBSET_PGN_PARSER_VERSION = (
    "chesscom-month-pgn-standard-subset-v1"
)
CHESSCOM_STANDARD_SUBSET_ASSESSOR_VERSION = (
    "chesscom-json-pgn-standard-subset-v1"
)
CHESSCOM_STANDARD_SUBSET_CONTRACT_VERSION = (
    "chesscom-exact-standard-subset-with-quarantine-v1"
)
CHESSCOM_STANDARD_SUBSET_MIGRATION_ID = (
    "2026-08-20-chesscom-standard-subset-quarantine-v4"
)

_HASH_RE = re.compile(r"^[0-9a-f]{64}$")
_SOURCE_ID_RE = re.compile(r"^chesscom-game-v1:[0-9a-f]{64}$")
_QUARANTINE_REASONS = frozenset(
    {
        "nonstandard_json_rules",
        "nonstandard_pgn_variant",
    }
)
_JSON_RECORD_COMMITMENT_RULE = "canonical-json-record-sha256-v1"
_PGN_RECORD_COMMITMENT_RULE = "trimmed-utf8-pgn-block-sha256-v1"
_EMBEDDED_PGN_STATES = frozenset({"absent", "explicit_null", "present"})
_ODDS_CHESS_RULE = "oddschess"
_ODDS_CHESS_EVENT = "live chess - odds chess"
_ADDITIVE_JSON_QUARANTINABLE_RULES = frozenset({_ODDS_CHESS_RULE})


_MIGRATION = """
CREATE TABLE chesscom_month_standard_subset_parses_v4 (
    acquisition_id TEXT NOT NULL REFERENCES source_observations_v2(acquisition_id),
    parser_version TEXT NOT NULL,
    response_kind TEXT NOT NULL CHECK(response_kind IN ('month_json', 'month_pgn')),
    username TEXT NOT NULL,
    year INTEGER NOT NULL,
    month INTEGER NOT NULL,
    raw_item_count INTEGER NOT NULL CHECK(raw_item_count >= 1),
    admitted_item_count INTEGER NOT NULL CHECK(admitted_item_count >= 0),
    quarantined_item_count INTEGER NOT NULL CHECK(quarantined_item_count >= 0),
    parsed_at_utc TEXT NOT NULL,
    PRIMARY KEY(acquisition_id, parser_version),
    CHECK(raw_item_count = admitted_item_count + quarantined_item_count)
) STRICT;

CREATE TABLE chesscom_month_standard_subset_quarantines_v4 (
    acquisition_id TEXT NOT NULL REFERENCES source_observations_v2(acquisition_id),
    parser_version TEXT NOT NULL,
    response_kind TEXT NOT NULL CHECK(response_kind IN ('month_json', 'month_pgn')),
    record_number INTEGER NOT NULL CHECK(record_number >= 1),
    source_game_id TEXT NOT NULL,
    canonical_game_url TEXT NOT NULL,
    reason_code TEXT NOT NULL CHECK(
        reason_code IN ('nonstandard_json_rules', 'nonstandard_pgn_variant')
    ),
    variant_detail TEXT NOT NULL,
    raw_record_hash TEXT NOT NULL CHECK(
        length(raw_record_hash) = 64
        AND raw_record_hash NOT GLOB '*[^0-9a-f]*'
    ),
    PRIMARY KEY(acquisition_id, parser_version, record_number),
    UNIQUE(acquisition_id, parser_version, source_game_id),
    FOREIGN KEY(acquisition_id, parser_version)
        REFERENCES chesscom_month_standard_subset_parses_v4(
            acquisition_id, parser_version
        )
) STRICT;

CREATE TABLE chesscom_month_standard_subset_bundle_receipts_v4 (
    bundle_id TEXT PRIMARY KEY REFERENCES chesscom_month_bundles_v3(bundle_id),
    json_raw_item_count INTEGER NOT NULL CHECK(json_raw_item_count >= 1),
    json_quarantined_item_count INTEGER NOT NULL CHECK(json_quarantined_item_count >= 0),
    pgn_raw_item_count INTEGER NOT NULL CHECK(pgn_raw_item_count >= 1),
    pgn_quarantined_item_count INTEGER NOT NULL CHECK(pgn_quarantined_item_count >= 0),
    admitted_item_count INTEGER NOT NULL CHECK(admitted_item_count >= 1),
    quarantined_source_game_count INTEGER NOT NULL CHECK(
        quarantined_source_game_count >= 1
    )
) STRICT;

CREATE TRIGGER chesscom_subset_parse_append_only_update
BEFORE UPDATE ON chesscom_month_standard_subset_parses_v4
BEGIN SELECT RAISE(ABORT, 'chesscom_month_standard_subset_parses_v4 is append-only'); END;
CREATE TRIGGER chesscom_subset_parse_append_only_delete
BEFORE DELETE ON chesscom_month_standard_subset_parses_v4
BEGIN SELECT RAISE(ABORT, 'chesscom_month_standard_subset_parses_v4 is append-only'); END;
CREATE TRIGGER chesscom_subset_quarantine_append_only_update
BEFORE UPDATE ON chesscom_month_standard_subset_quarantines_v4
BEGIN SELECT RAISE(ABORT, 'chesscom_month_standard_subset_quarantines_v4 is append-only'); END;
CREATE TRIGGER chesscom_subset_quarantine_append_only_delete
BEFORE DELETE ON chesscom_month_standard_subset_quarantines_v4
BEGIN SELECT RAISE(ABORT, 'chesscom_month_standard_subset_quarantines_v4 is append-only'); END;
CREATE TRIGGER chesscom_subset_receipt_append_only_update
BEFORE UPDATE ON chesscom_month_standard_subset_bundle_receipts_v4
BEGIN SELECT RAISE(ABORT, 'chesscom_month_standard_subset_bundle_receipts_v4 is append-only'); END;
CREATE TRIGGER chesscom_subset_receipt_append_only_delete
BEFORE DELETE ON chesscom_month_standard_subset_bundle_receipts_v4
BEGIN SELECT RAISE(ABORT, 'chesscom_month_standard_subset_bundle_receipts_v4 is append-only'); END;

CREATE TRIGGER chesscom_subset_receipt_requires_exact_contract
BEFORE INSERT ON chesscom_month_standard_subset_bundle_receipts_v4
WHEN NOT EXISTS (
    SELECT 1
      FROM chesscom_month_bundles_v3 AS b
      JOIN chesscom_month_standard_subset_parses_v4 AS j
        ON j.acquisition_id = b.json_acquisition_id
       AND j.parser_version = b.json_parser_version
       AND j.response_kind = 'month_json'
      JOIN chesscom_month_standard_subset_parses_v4 AS p
        ON p.acquisition_id = b.pgn_acquisition_id
       AND p.parser_version = b.pgn_parser_version
       AND p.response_kind = 'month_pgn'
     WHERE b.bundle_id = NEW.bundle_id
       AND b.json_parser_version = 'chesscom-month-json-standard-subset-v1'
       AND b.pgn_parser_version = 'chesscom-month-pgn-standard-subset-v1'
       AND b.trust_contract_version = 'chesscom-exact-standard-subset-with-quarantine-v1'
       AND j.raw_item_count = NEW.json_raw_item_count
       AND j.quarantined_item_count = NEW.json_quarantined_item_count
       AND p.raw_item_count = NEW.pgn_raw_item_count
       AND p.quarantined_item_count = NEW.pgn_quarantined_item_count
       AND j.admitted_item_count = NEW.admitted_item_count
       AND p.admitted_item_count = NEW.admitted_item_count
       AND NEW.admitted_item_count = (
           SELECT count(*) FROM chesscom_month_bundle_games_v3 AS g
            WHERE g.bundle_id = NEW.bundle_id
       )
)
BEGIN SELECT RAISE(ABORT, 'Chess.com subset receipt does not match exact parsed members'); END;

CREATE TRIGGER chesscom_subset_validated_requires_receipt
BEFORE INSERT ON chesscom_month_bundle_assessments_v3
WHEN NEW.disposition = 'validated'
 AND NEW.assessor_version = 'chesscom-json-pgn-standard-subset-v1'
 AND NOT EXISTS (
     SELECT 1 FROM chesscom_month_standard_subset_bundle_receipts_v4 AS r
      WHERE r.bundle_id = NEW.bundle_id
 )
BEGIN SELECT RAISE(ABORT, 'Chess.com subset validation requires a quarantine receipt'); END;
"""


def _require_hash(value: object, field_name: str) -> str:
    if not isinstance(value, str) or _HASH_RE.fullmatch(value) is None:
        raise ChessComParseError(f"{field_name} is malformed")
    return value


@dataclass(frozen=True, slots=True)
class QuarantinedChessComGame:
    record_number: int
    source_game_id: str
    canonical_game_url: str
    reason_code: str
    variant_detail: str
    raw_record_hash: str

    def __post_init__(self) -> None:
        if (
            isinstance(self.record_number, bool)
            or not isinstance(self.record_number, int)
            or not 1 <= self.record_number <= MAX_MONTH_GAMES
        ):
            raise ChessComParseError("quarantine record_number is invalid")
        if not isinstance(self.source_game_id, str) or _SOURCE_ID_RE.fullmatch(
            self.source_game_id
        ) is None:
            raise ChessComParseError("quarantine source_game_id is invalid")
        if _canonical_game_url(self.canonical_game_url) != self.canonical_game_url:
            raise ChessComParseError("quarantine game URL is not canonical")
        if self.reason_code not in _QUARANTINE_REASONS:
            raise ChessComParseError("quarantine reason_code is unsupported")
        if (
            not isinstance(self.variant_detail, str)
            or not self.variant_detail
            or len(self.variant_detail.encode("utf-8")) > 256
        ):
            raise ChessComParseError("quarantine variant_detail is invalid")
        _require_hash(self.raw_record_hash, "quarantine raw_record_hash")

    def to_mapping(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "canonical_game_url": self.canonical_game_url,
            "raw_record_hash": self.raw_record_hash,
            "reason_code": self.reason_code,
            "record_number": self.record_number,
            "source_game_id": self.source_game_id,
            "variant_detail": self.variant_detail,
        }


def _validate_month_subset(
    *,
    username: str,
    year: int,
    month: int,
    raw_item_count: int,
    games: tuple[ChessComGame | ChessComPgnGame, ...],
    game_record_numbers: tuple[int, ...],
    quarantined_games: tuple[QuarantinedChessComGame, ...],
) -> None:
    request = ChessComRequest.month_json(username, year, month)
    if request.username != username:
        raise ChessComParseError("subset username is not canonical")
    if (
        isinstance(raw_item_count, bool)
        or not isinstance(raw_item_count, int)
        or not 1 <= raw_item_count <= MAX_MONTH_GAMES
    ):
        raise ChessComParseError("subset raw_item_count is invalid")
    if not isinstance(games, tuple) or not isinstance(game_record_numbers, tuple):
        raise ChessComParseError("subset games must be immutable tuples")
    if not isinstance(quarantined_games, tuple):
        raise ChessComParseError("subset quarantine must be an immutable tuple")
    if len(games) != len(game_record_numbers):
        raise ChessComParseError("subset admitted record numbers are incomplete")
    if any(type(number) is not int for number in game_record_numbers):
        raise ChessComParseError("subset admitted record number is invalid")
    combined = (*game_record_numbers, *(item.record_number for item in quarantined_games))
    if tuple(sorted(combined)) != tuple(range(1, raw_item_count + 1)):
        raise ChessComParseError("subset does not account for every raw record exactly once")
    ids = [item.source_game_id for item in games] + [
        item.source_game_id for item in quarantined_games
    ]
    if len(ids) != len(set(ids)):
        raise ChessComParseError("subset repeats a source game identity")


@dataclass(frozen=True, slots=True)
class ChessComMonthlyJsonStandardSubset:
    username: str
    year: int
    month: int
    raw_item_count: int
    games: tuple[ChessComGame, ...]
    game_record_numbers: tuple[int, ...]
    quarantined_games: tuple[QuarantinedChessComGame, ...]

    def __post_init__(self) -> None:
        _validate_month_subset(
            username=self.username,
            year=self.year,
            month=self.month,
            raw_item_count=self.raw_item_count,
            games=self.games,
            game_record_numbers=self.game_record_numbers,
            quarantined_games=self.quarantined_games,
        )
        if any(not isinstance(item, ChessComGame) for item in self.games):
            raise ChessComParseError("JSON subset contains a non-JSON game")


@dataclass(frozen=True, slots=True)
class ChessComMonthlyPgnStandardSubset:
    username: str
    year: int
    month: int
    raw_item_count: int
    games: tuple[ChessComPgnGame, ...]
    game_record_numbers: tuple[int, ...]
    quarantined_games: tuple[QuarantinedChessComGame, ...]

    def __post_init__(self) -> None:
        _validate_month_subset(
            username=self.username,
            year=self.year,
            month=self.month,
            raw_item_count=self.raw_item_count,
            games=self.games,
            game_record_numbers=self.game_record_numbers,
            quarantined_games=self.quarantined_games,
        )
        if any(not isinstance(item, ChessComPgnGame) for item in self.games):
            raise ChessComParseError("PGN subset contains a non-PGN game")


ChessComStandardSubsetParsed = (
    ChessComMonthlyJsonStandardSubset | ChessComMonthlyPgnStandardSubset
)


@dataclass(frozen=True, slots=True)
class ChessComStandardSubsetCollectedResponse:
    acquisition: SourceAcquisition
    parsed: ChessComStandardSubsetParsed
    attempts: int


@dataclass(frozen=True, slots=True)
class ChessComStandardSubsetBundle:
    bundle_id: str
    month: ChessComArchiveMonth
    json: ChessComStandardSubsetCollectedResponse
    pgn: ChessComStandardSubsetCollectedResponse
    admitted_game_count: int
    quarantined_source_game_count: int


@dataclass(frozen=True, slots=True)
class ChessComStandardSubsetIngest:
    index: ChessComCollectedResponse
    months: tuple[ChessComStandardSubsetBundle, ...]
    network_requests: int


@dataclass(frozen=True, slots=True)
class _JsonCommon:
    source_game_id: str
    canonical_game_url: str
    source_uuid: str | None
    end_time_utc: datetime
    rated: bool
    rules: str
    time_class: str
    time_control: str
    white: ChessComPlayer
    black: ChessComPlayer


@dataclass(frozen=True, slots=True)
class _JsonQuarantineRoutingFact:
    """Private source-routing facts emitted by the one authoritative parse."""

    record_number: int
    source_game_id: str
    canonical_game_url: str
    reason_code: str
    normalized_variant: str
    player_ids_by_color: tuple[tuple[str, str], ...]
    raw_record_hash: str
    record_commitment_rule: str
    embedded_pgn_state: str
    embedded_pgn_sha256: str | None


@dataclass(frozen=True, slots=True)
class _PgnQuarantineRoutingFact:
    """Private PGN-side routing facts; never a playable-game receipt."""

    record_number: int
    source_game_id: str
    canonical_game_url: str
    reason_code: str
    normalized_variant: str
    player_ids_by_color: tuple[tuple[str, str], ...]
    raw_record_hash: str
    record_commitment_rule: str


@dataclass(frozen=True, slots=True)
class _ChessComMonthlyJsonSubsetRoutingReplay:
    parsed: ChessComMonthlyJsonStandardSubset
    quarantine_routing_facts: tuple[_JsonQuarantineRoutingFact, ...]


@dataclass(frozen=True, slots=True)
class _ChessComMonthlyPgnSubsetRoutingReplay:
    parsed: ChessComMonthlyPgnStandardSubset
    quarantine_routing_facts: tuple[_PgnQuarantineRoutingFact, ...]


def _raw_json_record_hash(raw: Mapping[str, object]) -> str:
    return hashlib.sha256(canonical_json(raw).encode("utf-8")).hexdigest()


def _parse_json_common(
    raw: object,
    *,
    request_contract: ChessComRequest,
    game_number: int,
) -> _JsonCommon:
    if not isinstance(raw, dict):
        raise ChessComParseError(f"game {game_number}: game must be an object")
    embedded_pgn = raw.get("pgn")
    if embedded_pgn is not None and (
        not isinstance(embedded_pgn, str)
        or not embedded_pgn.strip()
        or len(embedded_pgn.encode("utf-8")) > MAX_PGN_GAME_BYTES
        or "\x00" in embedded_pgn
    ):
        raise ChessComParseError(
            f"game {game_number}: optional variant PGN is malformed or oversized"
        )
    canonical_url = _canonical_game_url(raw.get("url"))
    source_game_id = semantic_id(
        "chesscom-game-v1", {"canonical_game_url": canonical_url}
    )
    end_time = raw.get("end_time")
    if isinstance(end_time, bool) or not isinstance(end_time, int) or end_time < 0:
        raise ChessComParseError(f"game {game_number}: end_time must be an epoch integer")
    try:
        end_time_utc = datetime.fromtimestamp(end_time, tz=timezone.utc)
    except (OverflowError, OSError, ValueError) as exc:
        raise ChessComParseError(
            f"game {game_number}: end_time is outside UTC range"
        ) from exc
    if (end_time_utc.year, end_time_utc.month) != (
        request_contract.year,
        request_contract.month,
    ):
        raise ChessComParseError(f"game {game_number}: end_time is outside requested month")
    rated = raw.get("rated")
    if not isinstance(rated, bool):
        raise ChessComParseError(f"game {game_number}: rated must be boolean")
    rules = _required_text(raw.get("rules"), "rules", game_number)
    if rules not in _RULES and rules not in _ADDITIVE_JSON_QUARANTINABLE_RULES:
        raise ChessComParseError(f"game {game_number}: unsupported rules value")
    time_class = _required_text(raw.get("time_class"), "time_class", game_number)
    if time_class not in _TIME_CLASSES:
        raise ChessComParseError(f"game {game_number}: unsupported time_class")
    time_control = _required_text(raw.get("time_control"), "time_control", game_number)
    from probability_lab.chesscom import _player

    white = _player(raw.get("white"), "white", game_number)
    black = _player(raw.get("black"), "black", game_number)
    _result_from_players(white, black, game_number)
    if request_contract.canonical_username not in {
        white.username.casefold(),
        black.username.casefold(),
    }:
        raise ChessComParseError(f"game {game_number}: requested player is absent")
    source_uuid = raw.get("uuid")
    if source_uuid is not None:
        if not isinstance(source_uuid, str) or not _UUID_RE.fullmatch(source_uuid):
            raise ChessComParseError(f"game {game_number}: uuid is malformed")
        source_uuid = source_uuid.lower()
    return _JsonCommon(
        source_game_id=source_game_id,
        canonical_game_url=canonical_url,
        source_uuid=source_uuid,
        end_time_utc=end_time_utc,
        rated=rated,
        rules=rules,
        time_class=time_class,
        time_control=time_control,
        white=white,
        black=black,
    )


def _parse_chesscom_month_json_standard_subset_with_routing(
    body: bytes, *, request_contract: ChessComRequest
) -> _ChessComMonthlyJsonSubsetRoutingReplay:
    if request_contract.kind is not ChessComRequestKind.MONTH_JSON:
        raise ChessComParseError("standard-subset JSON parser received the wrong request kind")
    assert request_contract.year is not None and request_contract.month is not None
    payload = _json_object(body, "Chess.com monthly standard-subset archive")
    raw_games = payload.get("games")
    if not isinstance(raw_games, list):
        raise ChessComParseError("monthly archive must contain a games array")
    if not raw_games:
        raise ChessComParseError("monthly archive has no games to classify")
    if len(raw_games) > MAX_MONTH_GAMES:
        raise ChessComParseError("monthly archive exceeded the hard game limit")
    games: list[ChessComGame] = []
    game_numbers: list[int] = []
    quarantined: list[QuarantinedChessComGame] = []
    quarantine_routing_facts: list[_JsonQuarantineRoutingFact] = []
    seen_ids: set[str] = set()
    last_end_time: datetime | None = None
    for game_number, raw in enumerate(raw_games, start=1):
        common = _parse_json_common(
            raw, request_contract=request_contract, game_number=game_number
        )
        if common.source_game_id in seen_ids:
            raise ChessComParseError(f"game {game_number}: duplicate game identity")
        seen_ids.add(common.source_game_id)
        if last_end_time is not None and common.end_time_utc < last_end_time:
            raise ChessComParseError("monthly archive was not ordered by game-end time")
        last_end_time = common.end_time_utc
        assert isinstance(raw, dict)
        if common.rules != "chess":
            quarantine = QuarantinedChessComGame(
                record_number=game_number,
                source_game_id=common.source_game_id,
                canonical_game_url=common.canonical_game_url,
                reason_code="nonstandard_json_rules",
                variant_detail=common.rules,
                raw_record_hash=_raw_json_record_hash(raw),
            )
            quarantined.append(quarantine)
            if "pgn" not in raw:
                embedded_pgn_state = "absent"
                embedded_pgn_sha256 = None
            elif raw["pgn"] is None:
                embedded_pgn_state = "explicit_null"
                embedded_pgn_sha256 = None
            else:
                embedded_pgn_state = "present"
                embedded_pgn = raw["pgn"]
                assert isinstance(embedded_pgn, str)
                embedded_pgn_sha256 = hashlib.sha256(
                    embedded_pgn.encode("utf-8")
                ).hexdigest()
            assert embedded_pgn_state in _EMBEDDED_PGN_STATES
            quarantine_routing_facts.append(
                _JsonQuarantineRoutingFact(
                    record_number=quarantine.record_number,
                    source_game_id=quarantine.source_game_id,
                    canonical_game_url=quarantine.canonical_game_url,
                    reason_code=quarantine.reason_code,
                    normalized_variant=common.rules,
                    player_ids_by_color=(
                        ("white", common.white.username.casefold()),
                        ("black", common.black.username.casefold()),
                    ),
                    raw_record_hash=quarantine.raw_record_hash,
                    record_commitment_rule=_JSON_RECORD_COMMITMENT_RULE,
                    embedded_pgn_state=embedded_pgn_state,
                    embedded_pgn_sha256=embedded_pgn_sha256,
                )
            )
            continue
        pgn_text = _required_text(raw.get("pgn"), "pgn", game_number)
        headers, moves_text = _parse_single_pgn(pgn_text)
        if _canonical_game_url(headers["Link"]) != common.canonical_game_url:
            raise ChessComParseError(f"game {game_number}: PGN Link identity mismatch")
        if _result_from_players(common.white, common.black, game_number) != headers["Result"]:
            raise ChessComParseError(f"game {game_number}: player and PGN results disagree")
        if (
            headers["White"].casefold() != common.white.username.casefold()
            or headers["Black"].casefold() != common.black.username.casefold()
        ):
            raise ChessComParseError(f"game {game_number}: PGN player identity mismatch")
        if _pgn_variant_semantics(headers) == "nonstandard":
            raise ChessComParseError(
                f"game {game_number}: JSON rules chess conflicts with PGN Variant"
            )
        games.append(
            ChessComGame(
                source_game_id=common.source_game_id,
                canonical_game_url=common.canonical_game_url,
                source_uuid=common.source_uuid,
                end_time_utc=common.end_time_utc,
                rated=common.rated,
                rules=common.rules,
                time_class=common.time_class,
                time_control=common.time_control,
                white=common.white,
                black=common.black,
                pgn_text=pgn_text,
                moves_text=moves_text,
                pgn_headers=headers,
            )
        )
        game_numbers.append(game_number)
    if not games:
        raise ChessComParseError("monthly archive contains no admitted standard games")
    return _ChessComMonthlyJsonSubsetRoutingReplay(
        parsed=ChessComMonthlyJsonStandardSubset(
            username=request_contract.username,
            year=request_contract.year,
            month=request_contract.month,
            raw_item_count=len(raw_games),
            games=tuple(games),
            game_record_numbers=tuple(game_numbers),
            quarantined_games=tuple(quarantined),
        ),
        quarantine_routing_facts=tuple(quarantine_routing_facts),
    )


def parse_chesscom_month_json_standard_subset(
    body: bytes, *, request_contract: ChessComRequest
) -> ChessComMonthlyJsonStandardSubset:
    return _parse_chesscom_month_json_standard_subset_with_routing(
        body, request_contract=request_contract
    ).parsed


def _minimal_pgn_headers(pgn_text: str) -> Mapping[str, str]:
    if not isinstance(pgn_text, str) or not pgn_text.strip():
        raise ChessComParseError("game PGN must be a non-empty string")
    if len(pgn_text.encode("utf-8")) > MAX_PGN_GAME_BYTES or "\x00" in pgn_text:
        raise ChessComParseError("game PGN exceeded its bound or contained NUL")
    headers: dict[str, str] = {}
    for raw_line in pgn_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        match = _PGN_TAG_RE.fullmatch(stripped)
        if match is None:
            if stripped.startswith("["):
                raise ChessComParseError("PGN contains a malformed tag")
            break
        name = match.group(1)
        if name in headers:
            raise ChessComParseError(f"PGN contains duplicate {name} tag")
        headers[name] = _unescape_pgn_tag(match.group(2))
    required = ("Event", "White", "Black", "Link")
    missing = [name for name in required if not headers.get(name, "").strip()]
    if missing:
        raise ChessComParseError(
            f"PGN is missing quarantine-routing tags: {', '.join(missing)}"
        )
    return MappingProxyType(dict(sorted(headers.items())))


def _canonical_routing_player_id(value: str, color: str) -> str:
    try:
        return ChessComRequest.archives(value).canonical_username
    except DomainValidationError as exc:
        raise ChessComParseError(
            f"PGN {color} is not a canonical Chess.com player handle"
        ) from exc


def _odds_chess_variant_detail(
    headers: Mapping[str, str], *, record_number: int
) -> str | None:
    event_is_odds_chess = headers["Event"].strip().casefold() == _ODDS_CHESS_EVENT
    setup = headers.get("SetUp")
    fen = headers.get("FEN")
    if not event_is_odds_chess:
        return None
    if setup == "1" and fen is not None and bool(fen.strip()):
        return _ODDS_CHESS_RULE
    raise ChessComParseError(
        f"PGN game {record_number}: incomplete or ambiguous Odds Chess marker"
    )


def _parse_chesscom_month_pgn_standard_subset_core(
    body: bytes,
    *,
    request_contract: ChessComRequest,
    project_quarantine_routing: bool,
) -> _ChessComMonthlyPgnSubsetRoutingReplay:
    if type(project_quarantine_routing) is not bool:
        raise ChessComParseError("PGN quarantine-routing projection flag is invalid")
    if request_contract.kind is not ChessComRequestKind.MONTH_PGN:
        raise ChessComParseError("standard-subset PGN parser received the wrong request kind")
    assert request_contract.year is not None and request_contract.month is not None
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ChessComParseError("Chess.com monthly PGN must be UTF-8") from exc
    starts = [match.start() for match in _PGN_START_RE.finditer(text)]
    if not starts or text[: starts[0]].strip():
        raise ChessComParseError("monthly PGN did not begin with a standard Event tag")
    if len(starts) > MAX_MONTH_GAMES:
        raise ChessComParseError("monthly PGN exceeded the hard game limit")
    games: list[ChessComPgnGame] = []
    game_numbers: list[int] = []
    quarantined: list[QuarantinedChessComGame] = []
    quarantine_routing_facts: list[_PgnQuarantineRoutingFact] = []
    seen_ids: set[str] = set()
    for index, start in enumerate(starts):
        stop = starts[index + 1] if index + 1 < len(starts) else len(text)
        pgn_text = text[start:stop].strip()
        minimal_headers = _minimal_pgn_headers(pgn_text)
        canonical_url = _canonical_game_url(minimal_headers["Link"])
        source_game_id = semantic_id(
            "chesscom-game-v1", {"canonical_game_url": canonical_url}
        )
        record_number = index + 1
        if source_game_id in seen_ids:
            raise ChessComParseError(f"PGN game {record_number}: duplicate game identity")
        seen_ids.add(source_game_id)
        if request_contract.canonical_username not in {
            minimal_headers["White"].casefold(),
            minimal_headers["Black"].casefold(),
        }:
            raise ChessComParseError(f"PGN game {record_number}: requested player is absent")
        odds_chess_detail = _odds_chess_variant_detail(
            minimal_headers, record_number=record_number
        )
        if odds_chess_detail is not None:
            quarantine = QuarantinedChessComGame(
                record_number=record_number,
                source_game_id=source_game_id,
                canonical_game_url=canonical_url,
                reason_code="nonstandard_pgn_variant",
                variant_detail=odds_chess_detail,
                raw_record_hash=hashlib.sha256(
                    pgn_text.encode("utf-8")
                ).hexdigest(),
            )
            quarantined.append(quarantine)
            if project_quarantine_routing:
                white_player_id = _canonical_routing_player_id(
                    minimal_headers["White"], "White"
                )
                black_player_id = _canonical_routing_player_id(
                    minimal_headers["Black"], "Black"
                )
                quarantine_routing_facts.append(
                    _PgnQuarantineRoutingFact(
                        record_number=quarantine.record_number,
                        source_game_id=quarantine.source_game_id,
                        canonical_game_url=quarantine.canonical_game_url,
                        reason_code=quarantine.reason_code,
                        normalized_variant=odds_chess_detail,
                        player_ids_by_color=(
                            ("white", white_player_id),
                            ("black", black_player_id),
                        ),
                        raw_record_hash=quarantine.raw_record_hash,
                        record_commitment_rule=_PGN_RECORD_COMMITMENT_RULE,
                    )
                )
            continue
        variant = _pgn_variant_semantics(minimal_headers)
        if variant == "nonstandard":
            detail = minimal_headers.get("Variant", "nonstandard").strip() or "nonstandard"
            quarantine = QuarantinedChessComGame(
                record_number=record_number,
                source_game_id=source_game_id,
                canonical_game_url=canonical_url,
                reason_code="nonstandard_pgn_variant",
                variant_detail=detail,
                raw_record_hash=hashlib.sha256(
                    pgn_text.encode("utf-8")
                ).hexdigest(),
            )
            quarantined.append(quarantine)
            if project_quarantine_routing:
                white_player_id = _canonical_routing_player_id(
                    minimal_headers["White"], "White"
                )
                black_player_id = _canonical_routing_player_id(
                    minimal_headers["Black"], "Black"
                )
                quarantine_routing_facts.append(
                    _PgnQuarantineRoutingFact(
                        record_number=quarantine.record_number,
                        source_game_id=quarantine.source_game_id,
                        canonical_game_url=quarantine.canonical_game_url,
                        reason_code=quarantine.reason_code,
                        normalized_variant=detail.casefold(),
                        player_ids_by_color=(
                            ("white", white_player_id),
                            ("black", black_player_id),
                        ),
                        raw_record_hash=quarantine.raw_record_hash,
                        record_commitment_rule=_PGN_RECORD_COMMITMENT_RULE,
                    )
                )
            continue
        headers, moves_text = _parse_single_pgn(pgn_text)
        if _canonical_game_url(headers["Link"]) != canonical_url:
            raise ChessComParseError(f"PGN game {record_number}: Link changed during parsing")
        games.append(
            ChessComPgnGame(
                source_game_id=source_game_id,
                canonical_game_url=canonical_url,
                pgn_text=pgn_text,
                moves_text=moves_text,
                pgn_headers=headers,
            )
        )
        game_numbers.append(record_number)
    if not games:
        raise ChessComParseError("monthly PGN contains no admitted standard games")
    return _ChessComMonthlyPgnSubsetRoutingReplay(
        parsed=ChessComMonthlyPgnStandardSubset(
            username=request_contract.username,
            year=request_contract.year,
            month=request_contract.month,
            raw_item_count=len(starts),
            games=tuple(games),
            game_record_numbers=tuple(game_numbers),
            quarantined_games=tuple(quarantined),
        ),
        quarantine_routing_facts=tuple(quarantine_routing_facts),
    )


def _parse_chesscom_month_pgn_standard_subset_with_routing(
    body: bytes, *, request_contract: ChessComRequest
) -> _ChessComMonthlyPgnSubsetRoutingReplay:
    return _parse_chesscom_month_pgn_standard_subset_core(
        body,
        request_contract=request_contract,
        project_quarantine_routing=True,
    )


def parse_chesscom_month_pgn_standard_subset(
    body: bytes, *, request_contract: ChessComRequest
) -> ChessComMonthlyPgnStandardSubset:
    return _parse_chesscom_month_pgn_standard_subset_core(
        body,
        request_contract=request_contract,
        project_quarantine_routing=False,
    ).parsed


def _json_game_row(
    acquisition_id: str,
    parsed: ChessComMonthlyJsonStandardSubset,
    game: ChessComGame,
) -> tuple[object, ...]:
    normalized_hash = semantic_id(
        "chesscom-json-game-row-v1",
        {
            "source_game_id": game.source_game_id,
            "pgn_text": game.pgn_text,
            "end_time_utc": utc_text(game.end_time_utc),
        },
    )
    return (
        acquisition_id,
        CHESSCOM_STANDARD_SUBSET_JSON_PARSER_VERSION,
        game.source_game_id,
        parsed.username,
        parsed.year,
        parsed.month,
        game.canonical_game_url,
        game.source_uuid,
        utc_text(game.end_time_utc),
        int(game.rated),
        game.rules,
        game.time_class,
        game.time_control,
        game.white.username,
        game.white.rating,
        game.white.result,
        game.black.username,
        game.black.rating,
        game.black.result,
        game.pgn_headers["Result"],
        game.pgn_text,
        game.moves_text,
        normalized_hash,
    )


def _pgn_game_row(
    acquisition_id: str,
    parsed: ChessComMonthlyPgnStandardSubset,
    game: ChessComPgnGame,
) -> tuple[object, ...]:
    normalized_hash = semantic_id(
        "chesscom-pgn-game-row-v1",
        {"source_game_id": game.source_game_id, "pgn_text": game.pgn_text},
    )
    return (
        acquisition_id,
        CHESSCOM_STANDARD_SUBSET_PGN_PARSER_VERSION,
        game.source_game_id,
        parsed.username,
        parsed.year,
        parsed.month,
        game.canonical_game_url,
        game.pgn_headers["White"],
        game.pgn_headers["Black"],
        game.pgn_headers["Result"],
        game.pgn_text,
        game.moves_text,
        normalized_hash,
    )


class ChessComStandardSubsetEvidenceStore:
    """Additive writer for the versioned standard-subset contract."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self.base = ChessComEvidenceStore(database_path)
        self.acquisitions = self.base.acquisitions
        with closing(self._connect()) as connection:
            applied = connection.execute(
                "SELECT 1 FROM schema_migrations WHERE migration_id = ?",
                (CHESSCOM_STANDARD_SUBSET_MIGRATION_ID,),
            ).fetchone()
            if applied is None:
                connection.executescript(
                    "BEGIN IMMEDIATE;\n"
                    + _MIGRATION
                    + "\nINSERT INTO schema_migrations(migration_id) VALUES "
                    + f"('{CHESSCOM_STANDARD_SUBSET_MIGRATION_ID}');\nCOMMIT;"
                )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        return connection

    def record(
        self,
        acquisition: SourceAcquisition,
        parsed: ChessComStandardSubsetParsed,
        *,
        parsed_at_utc: datetime,
    ) -> int:
        require_utc(parsed_at_utc, "parsed_at_utc")
        self.acquisitions.require_validated(acquisition)
        if isinstance(parsed, ChessComMonthlyJsonStandardSubset):
            request = ChessComRequest.month_json(parsed.username, parsed.year, parsed.month)
            parser_version = CHESSCOM_STANDARD_SUBSET_JSON_PARSER_VERSION
            response_kind = "month_json"
            verified = parse_chesscom_month_json_standard_subset(
                self.acquisitions.load_raw(acquisition), request_contract=request
            )
        else:
            request = ChessComRequest.month_pgn(parsed.username, parsed.year, parsed.month)
            parser_version = CHESSCOM_STANDARD_SUBSET_PGN_PARSER_VERSION
            response_kind = "month_pgn"
            verified = parse_chesscom_month_pgn_standard_subset(
                self.acquisitions.load_raw(acquisition), request_contract=request
            )
        if (
            acquisition.request_id != request.request_id
            or acquisition.source_kind != request.source_kind
            or acquisition.canonical_url != request.canonical_url
            or verified != parsed
        ):
            raise LedgerConflictError(
                "Chess.com subset normalization differs from preserved source bytes"
            )
        inserted = 0
        with closing(self._connect()) as connection:
            with connection:
                cursor = connection.execute(
                    """
                    INSERT OR IGNORE INTO chesscom_parsed_observations_v2(
                        acquisition_id, parser_version, response_kind, username,
                        year, month, item_count, parsed_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        acquisition.acquisition_id,
                        parser_version,
                        response_kind,
                        parsed.username,
                        parsed.year,
                        parsed.month,
                        len(parsed.games),
                        utc_text(parsed_at_utc),
                    ),
                )
                inserted += cursor.rowcount
                cursor = connection.execute(
                    """
                    INSERT OR IGNORE INTO chesscom_month_standard_subset_parses_v4(
                        acquisition_id, parser_version, response_kind, username,
                        year, month, raw_item_count, admitted_item_count,
                        quarantined_item_count, parsed_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        acquisition.acquisition_id,
                        parser_version,
                        response_kind,
                        parsed.username,
                        parsed.year,
                        parsed.month,
                        parsed.raw_item_count,
                        len(parsed.games),
                        len(parsed.quarantined_games),
                        utc_text(parsed_at_utc),
                    ),
                )
                inserted += cursor.rowcount
                if isinstance(parsed, ChessComMonthlyJsonStandardSubset):
                    for game in parsed.games:
                        cursor = connection.execute(
                            """
                            INSERT OR IGNORE INTO chesscom_month_json_games_v2(
                                acquisition_id, parser_version, source_game_id,
                                username, year, month, canonical_game_url,
                                source_uuid, end_time_utc, rated, rules, time_class,
                                time_control, white_username, white_rating,
                                white_result, black_username, black_rating,
                                black_result, pgn_result, pgn_text, moves_text,
                                normalized_hash
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            _json_game_row(acquisition.acquisition_id, parsed, game),
                        )
                        inserted += cursor.rowcount
                else:
                    for game in parsed.games:
                        cursor = connection.execute(
                            """
                            INSERT OR IGNORE INTO chesscom_month_pgn_games_v2(
                                acquisition_id, parser_version, source_game_id,
                                username, year, month, canonical_game_url,
                                white_username, black_username, pgn_result,
                                pgn_text, moves_text, normalized_hash
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            _pgn_game_row(acquisition.acquisition_id, parsed, game),
                        )
                        inserted += cursor.rowcount
                for item in parsed.quarantined_games:
                    cursor = connection.execute(
                        """
                        INSERT OR IGNORE INTO chesscom_month_standard_subset_quarantines_v4(
                            acquisition_id, parser_version, response_kind,
                            record_number, source_game_id, canonical_game_url,
                            reason_code, variant_detail, raw_record_hash
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            acquisition.acquisition_id,
                            parser_version,
                            response_kind,
                            item.record_number,
                            item.source_game_id,
                            item.canonical_game_url,
                            item.reason_code,
                            item.variant_detail,
                            item.raw_record_hash,
                        ),
                    )
                    inserted += cursor.rowcount
        return inserted

    def _record_strict_full_month_bundle(
        self,
        json_result: ChessComStandardSubsetCollectedResponse,
        pgn_result: ChessComStandardSubsetCollectedResponse,
        *,
        assessed_at_utc: datetime,
    ) -> str:
        json_month = json_result.parsed
        pgn_month = pgn_result.parsed
        assert isinstance(json_month, ChessComMonthlyJsonStandardSubset)
        assert isinstance(pgn_month, ChessComMonthlyPgnStandardSubset)
        json_request = ChessComRequest.month_json(
            json_month.username, json_month.year, json_month.month
        )
        pgn_request = ChessComRequest.month_pgn(
            pgn_month.username, pgn_month.year, pgn_month.month
        )
        legacy_json = parse_chesscom_month_json(
            self.acquisitions.load_raw(json_result.acquisition),
            request_contract=json_request,
        )
        legacy_pgn = parse_chesscom_month_pgn(
            self.acquisitions.load_raw(pgn_result.acquisition),
            request_contract=pgn_request,
        )
        if (
            legacy_json.games != json_month.games
            or legacy_pgn.games != pgn_month.games
        ):
            raise ChessComConsistencyError(
                "zero-quarantine subset differs from strict full-month replay"
            )
        for result, parsed, parser_version in (
            (
                json_result,
                legacy_json,
                CHESSCOM_MONTH_JSON_PARSER_VERSION,
            ),
            (
                pgn_result,
                legacy_pgn,
                CHESSCOM_MONTH_PGN_PARSER_VERSION,
            ),
        ):
            retrieved_at = result.acquisition.retrieved_at_utc
            self.base.assess(
                result.acquisition,
                disposition="validated",
                reason_code="strict_chesscom_response_validated",
                classifier_version=parser_version,
                detail=f"validated {len(parsed.games)} Chess.com archive items",
                assessed_at_utc=retrieved_at,
            )
            self.base.record(
                result.acquisition,
                parsed,
                parsed_at_utc=retrieved_at,
            )
        return self.base.record_month_bundle(
            ChessComCollectedResponse(
                json_result.acquisition,
                legacy_json,
                json_result.attempts,
            ),
            ChessComCollectedResponse(
                pgn_result.acquisition,
                legacy_pgn,
                pgn_result.attempts,
            ),
            assessed_at_utc=assessed_at_utc,
        )

    def record_month_bundle(
        self,
        json_result: ChessComStandardSubsetCollectedResponse,
        pgn_result: ChessComStandardSubsetCollectedResponse,
        *,
        assessed_at_utc: datetime,
    ) -> str:
        require_utc(assessed_at_utc, "assessed_at_utc")
        if not isinstance(json_result.parsed, ChessComMonthlyJsonStandardSubset) or not isinstance(
            pgn_result.parsed, ChessComMonthlyPgnStandardSubset
        ):
            raise ChessComConsistencyError(
                "Chess.com subset bundle requires JSON and PGN subset members"
            )
        json_month = json_result.parsed
        pgn_month = pgn_result.parsed
        if (json_month.username, json_month.year, json_month.month) != (
            pgn_month.username,
            pgn_month.year,
            pgn_month.month,
        ):
            raise ChessComConsistencyError("Chess.com subset members identify different months")
        self.acquisitions.require_validated(json_result.acquisition)
        self.acquisitions.require_validated(pgn_result.acquisition)
        if (
            not json_month.quarantined_games
            and not pgn_month.quarantined_games
        ):
            return self._record_strict_full_month_bundle(
                json_result,
                pgn_result,
                assessed_at_utc=assessed_at_utc,
            )
        identity = {
            "json_acquisition_id": json_result.acquisition.acquisition_id,
            "json_parser_version": CHESSCOM_STANDARD_SUBSET_JSON_PARSER_VERSION,
            "month": json_month.month,
            "pgn_acquisition_id": pgn_result.acquisition.acquisition_id,
            "pgn_parser_version": CHESSCOM_STANDARD_SUBSET_PGN_PARSER_VERSION,
            "username": json_month.username,
            "year": json_month.year,
            "trust_contract_version": CHESSCOM_STANDARD_SUBSET_CONTRACT_VERSION,
        }
        bundle_id = semantic_id("chesscom-month-bundle-v2", identity)
        json_contracts = {
            game.source_game_id: (
                game.canonical_game_url,
                game.pgn_headers["White"].casefold(),
                game.pgn_headers["Black"].casefold(),
                game.pgn_headers["Result"],
                _normalized_mainline_hash(game.moves_text),
                game.rules,
                _pgn_variant_semantics(game.pgn_headers),
            )
            for game in json_month.games
        }
        pgn_contracts = {
            game.source_game_id: (
                game.canonical_game_url,
                game.pgn_headers["White"].casefold(),
                game.pgn_headers["Black"].casefold(),
                game.pgn_headers["Result"],
                _normalized_mainline_hash(game.moves_text),
                _pgn_variant_semantics(game.pgn_headers),
            )
            for game in pgn_month.games
        }
        if json_contracts.keys() != pgn_contracts.keys() or not json_contracts:
            raise ChessComConsistencyError(
                "Chess.com standard-subset JSON and PGN identity sets differ"
            )
        for source_game_id in json_contracts:
            json_contract = json_contracts[source_game_id]
            pgn_contract = pgn_contracts[source_game_id]
            if (
                json_contract[:5] != pgn_contract[:5]
                or json_contract[5] != "chess"
                or json_contract[6] == "nonstandard"
                or pgn_contract[5] == "nonstandard"
            ):
                raise ChessComConsistencyError(
                    "Chess.com standard-subset normalized mainlines differ"
                )
        quarantined_ids = {
            item.source_game_id for item in json_month.quarantined_games
        } | {item.source_game_id for item in pgn_month.quarantined_games}
        if not quarantined_ids:
            raise ChessComConsistencyError(
                "standard-subset contract requires at least one quarantined record"
            )
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    """
                    INSERT OR IGNORE INTO chesscom_month_bundles_v3(
                        bundle_id, username, year, month, json_acquisition_id,
                        pgn_acquisition_id, json_parser_version,
                        pgn_parser_version, trust_contract_version, created_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        bundle_id,
                        json_month.username,
                        json_month.year,
                        json_month.month,
                        json_result.acquisition.acquisition_id,
                        pgn_result.acquisition.acquisition_id,
                        CHESSCOM_STANDARD_SUBSET_JSON_PARSER_VERSION,
                        CHESSCOM_STANDARD_SUBSET_PGN_PARSER_VERSION,
                        CHESSCOM_STANDARD_SUBSET_CONTRACT_VERSION,
                        utc_text(assessed_at_utc),
                    ),
                )
                for source_game_id in sorted(json_contracts):
                    json_contract = json_contracts[source_game_id]
                    pgn_contract = pgn_contracts[source_game_id]
                    connection.execute(
                        """
                        INSERT OR IGNORE INTO chesscom_month_bundle_games_v3(
                            bundle_id, source_game_id, json_mainline_hash,
                            pgn_mainline_hash, json_rules,
                            json_variant_semantics, pgn_variant_semantics
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            bundle_id,
                            source_game_id,
                            json_contract[4],
                            pgn_contract[4],
                            json_contract[5],
                            json_contract[6],
                            pgn_contract[5],
                        ),
                    )
                connection.execute(
                    """
                    INSERT OR IGNORE INTO chesscom_month_bundle_assessments_v3(
                        bundle_id, disposition, reason_code, assessor_version,
                        detail, assessed_at_utc
                    ) VALUES (?, 'candidate', ?, ?, ?, ?)
                    """,
                    (
                        bundle_id,
                        "standard_subset_members_and_quarantine_available",
                        CHESSCOM_STANDARD_SUBSET_ASSESSOR_VERSION,
                        "paired standard-subset members await exact agreement",
                        utc_text(assessed_at_utc),
                    ),
                )
                connection.execute(
                    """
                    INSERT OR IGNORE INTO chesscom_month_standard_subset_bundle_receipts_v4(
                        bundle_id, json_raw_item_count,
                        json_quarantined_item_count, pgn_raw_item_count,
                        pgn_quarantined_item_count, admitted_item_count,
                        quarantined_source_game_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        bundle_id,
                        json_month.raw_item_count,
                        len(json_month.quarantined_games),
                        pgn_month.raw_item_count,
                        len(pgn_month.quarantined_games),
                        len(json_contracts),
                        len(quarantined_ids),
                    ),
                )
                connection.execute(
                    """
                    INSERT OR IGNORE INTO chesscom_month_bundle_assessments_v3(
                        bundle_id, disposition, reason_code, assessor_version,
                        detail, assessed_at_utc
                    ) VALUES (?, 'validated', ?, ?, ?, ?)
                    """,
                    (
                        bundle_id,
                        "exact_standard_subset_with_typed_quarantine",
                        CHESSCOM_STANDARD_SUBSET_ASSESSOR_VERSION,
                        (
                            f"admitted {len(json_contracts)} exact standard games; "
                            f"quarantined {len(quarantined_ids)} source game identities"
                        ),
                        utc_text(assessed_at_utc),
                    ),
                )
        from probability_lab.chesscom_inventory import (
            read_trusted_chesscom_bundle_inventory,
        )

        inventory = read_trusted_chesscom_bundle_inventory(
            self.database_path,
            username=json_month.username,
            year=json_month.year,
            month=json_month.month,
            max_bundles=64,
        )
        matches = [item for item in inventory.bundles if item.bundle_id == bundle_id]
        if len(matches) != 1:
            raise LedgerConflictError(
                "Chess.com subset bundle did not survive exact read-only replay"
            )
        return bundle_id


class ChessComStandardSubsetCollector:
    """Serial collector for the fixed standard-subset contract."""

    def __init__(
        self,
        client: ChessComHttpClient,
        store: ChessComStandardSubsetEvidenceStore,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        sleeper: Callable[[float], None] = time.sleep,
        max_attempts: int = MAX_ATTEMPTS,
    ) -> None:
        if not 1 <= max_attempts <= MAX_ATTEMPTS:
            raise ValueError("max_attempts is outside the bounded retry contract")
        self.client = client
        self.store = store
        self.clock = clock
        self.sleeper = sleeper
        self.max_attempts = max_attempts

    def collect_index(self, username: str) -> ChessComCollectedResponse:
        request = ChessComRequest.archives(username)
        from probability_lab.chesscom import ChessComCollector

        return ChessComCollector(
            self.client,
            self.store.base,
            clock=self.clock,
            sleeper=self.sleeper,
            max_attempts=self.max_attempts,
        ).collect(request)

    def collect(
        self, request_contract: ChessComRequest
    ) -> ChessComStandardSubsetCollectedResponse:
        if request_contract.kind not in {
            ChessComRequestKind.MONTH_JSON,
            ChessComRequestKind.MONTH_PGN,
        }:
            raise DomainValidationError("subset collector accepts monthly requests only")
        parser_version = (
            CHESSCOM_STANDARD_SUBSET_JSON_PARSER_VERSION
            if request_contract.kind is ChessComRequestKind.MONTH_JSON
            else CHESSCOM_STANDARD_SUBSET_PGN_PARSER_VERSION
        )
        for attempt in range(1, self.max_attempts + 1):
            response = self.client.fetch_once(request_contract, attempt=attempt)
            retrieved_at = self.clock()
            require_utc(retrieved_at, "collector clock")
            acquisition = self.store.base.preserve(
                response, retrieved_at_utc=retrieved_at
            )
            disposition, reason = classify_chesscom_response(response)
            if disposition == "blocked":
                self.store.base.assess(
                    acquisition,
                    disposition="blocked",
                    reason_code=reason,
                    classifier_version=CHESSCOM_CLASSIFIER_VERSION,
                    detail="Chess.com response was preserved but is not eligible for parsing",
                    assessed_at_utc=retrieved_at,
                )
                if response.status_code == 429 and attempt < self.max_attempts:
                    self.sleeper(
                        chesscom_retry_delay_seconds(
                            response.retry_after, now_utc=retrieved_at
                        )
                    )
                    continue
                raise ChessComResponseError("Chess.com response was preserved but blocked")
            self.store.base.assess(
                acquisition,
                disposition="candidate",
                reason_code=reason,
                classifier_version=CHESSCOM_CLASSIFIER_VERSION,
                detail="official Chess.com PubAPI response preserved before parsing",
                assessed_at_utc=retrieved_at,
            )
            try:
                parsed: ChessComStandardSubsetParsed
                if request_contract.kind is ChessComRequestKind.MONTH_JSON:
                    parsed = parse_chesscom_month_json_standard_subset(
                        response.body, request_contract=request_contract
                    )
                else:
                    parsed = parse_chesscom_month_pgn_standard_subset(
                        response.body, request_contract=request_contract
                    )
            except ChessComParseError:
                self.store.base.assess(
                    acquisition,
                    disposition="parser_error",
                    reason_code="standard_subset_parser_rejected",
                    classifier_version=parser_version,
                    detail="preserved Chess.com response failed standard-subset parsing",
                    assessed_at_utc=retrieved_at,
                )
                raise
            detail = (
                f"classified {parsed.raw_item_count} Chess.com archive items: "
                f"admitted {len(parsed.games)} standard; quarantined "
                f"{len(parsed.quarantined_games)} nonstandard"
            )
            self.store.base.assess(
                acquisition,
                disposition="validated",
                reason_code="standard_subset_response_validated",
                classifier_version=parser_version,
                detail=detail,
                assessed_at_utc=retrieved_at,
            )
            self.store.record(acquisition, parsed, parsed_at_utc=retrieved_at)
            return ChessComStandardSubsetCollectedResponse(
                acquisition=acquisition,
                parsed=parsed,
                attempts=attempt,
            )
        raise AssertionError("bounded attempt loop did not return")

    def collect_latest_months(
        self, username: str, *, month_count: int
    ) -> ChessComStandardSubsetIngest:
        if isinstance(month_count, bool) or not isinstance(month_count, int):
            raise DomainValidationError("month_count must be an integer")
        if not 1 <= month_count <= 24:
            raise DomainValidationError("month_count must be between 1 and 24")
        index = self.collect_index(username)
        if not isinstance(index.parsed, ChessComArchiveIndex):
            raise ChessComResponseError("archive index parser returned the wrong type")
        if not index.parsed.months:
            raise ChessComResponseError("Chess.com archive index contained no months")
        selected = index.parsed.months[-month_count:]
        bundles: list[ChessComStandardSubsetBundle] = []
        request_count = index.attempts
        for archive_month in selected:
            json_result = self.collect(
                ChessComRequest.month_json(
                    username, archive_month.year, archive_month.month
                )
            )
            pgn_result = self.collect(
                ChessComRequest.month_pgn(
                    username, archive_month.year, archive_month.month
                )
            )
            request_count += json_result.attempts + pgn_result.attempts
            bundle_id = self.store.record_month_bundle(
                json_result, pgn_result, assessed_at_utc=self.clock()
            )
            quarantined_ids = {
                item.source_game_id for item in json_result.parsed.quarantined_games
            } | {
                item.source_game_id for item in pgn_result.parsed.quarantined_games
            }
            bundles.append(
                ChessComStandardSubsetBundle(
                    bundle_id=bundle_id,
                    month=archive_month,
                    json=json_result,
                    pgn=pgn_result,
                    admitted_game_count=len(json_result.parsed.games),
                    quarantined_source_game_count=len(quarantined_ids),
                )
            )
        return ChessComStandardSubsetIngest(
            index=index,
            months=tuple(bundles),
            network_requests=request_count,
        )


__all__ = [
    "CHESSCOM_STANDARD_SUBSET_ASSESSOR_VERSION",
    "CHESSCOM_STANDARD_SUBSET_CONTRACT_VERSION",
    "CHESSCOM_STANDARD_SUBSET_JSON_PARSER_VERSION",
    "CHESSCOM_STANDARD_SUBSET_MIGRATION_ID",
    "CHESSCOM_STANDARD_SUBSET_PGN_PARSER_VERSION",
    "ChessComMonthlyJsonStandardSubset",
    "ChessComMonthlyPgnStandardSubset",
    "ChessComStandardSubsetBundle",
    "ChessComStandardSubsetCollectedResponse",
    "ChessComStandardSubsetCollector",
    "ChessComStandardSubsetEvidenceStore",
    "ChessComStandardSubsetIngest",
    "QuarantinedChessComGame",
    "parse_chesscom_month_json_standard_subset",
    "parse_chesscom_month_pgn_standard_subset",
]
