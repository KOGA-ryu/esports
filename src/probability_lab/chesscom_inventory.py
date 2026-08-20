"""Bounded read-only inventory of strict Chess.com monthly bundles.

The inventory is a routing boundary for operators that need to choose already
captured evidence.  It does not collect data or migrate a store.  Every row is
reconstructed from its content-addressed JSON and PGN members inside one
SQLite read transaction before it is exposed.
"""

from __future__ import annotations

from contextlib import closing, ExitStack
from dataclasses import dataclass
from datetime import datetime
import hashlib
import os
from pathlib import Path
import re
import sqlite3
import stat
from typing import Final

from probability_lab.acquisition import normalize_content_type
from probability_lab.canonical import semantic_id
from probability_lab.chesscom import (
    CHESSCOM_CLASSIFIER_VERSION,
    CHESSCOM_JSON_CONTENT_TYPES,
    CHESSCOM_MONTH_JSON_PARSER_VERSION,
    CHESSCOM_MONTH_PGN_PARSER_VERSION,
    CHESSCOM_PGN_CONTENT_TYPES,
    CHESSCOM_STRICT_BUNDLE_ASSESSOR_VERSION,
    CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION,
    MAX_MONTH_GAMES,
    MAX_PGN_GAME_BYTES,
    MAX_RESPONSE_BYTES,
    ChessComRequest,
    _normalized_mainline_hash,
    _pgn_variant_semantics,
    parse_chesscom_month_json,
    parse_chesscom_month_pgn,
)
from probability_lab.domain import (
    DomainValidationError,
    parse_utc_text,
    require_utc,
    utc_text,
)
from probability_lab.ledger import LedgerConflictError
from probability_lab.performance_replay import (
    PerformanceReplayError,
    _require_max_blob_length,
    _verify_bundle_assessments,
    _verify_bundle_game_rows,
    _verify_normalized_rows,
    _verify_parsed_summary,
)


MAX_CHESSCOM_INVENTORY_BUNDLES: Final = 64
MAX_CHESSCOM_INVENTORY_CANDIDATE_ROWS: Final = 2_000
MAX_CHESSCOM_INVENTORY_SQLITE_LENGTH: Final = 4 * 1024 * 1024
MAX_CHESSCOM_INVENTORY_TOTAL_RAW_BYTES: Final = 256 * 1024 * 1024
MAX_CHESSCOM_INVENTORY_TOTAL_GAMES: Final = 250_000
_MAX_SMALL_CELL_BYTES: Final = 64 * 1024
_MAX_ROUTING_CELL_BYTES: Final = 1024

_REQUIRED_MIGRATIONS: Final = frozenset(
    {
        "2026-08-15-source-acquisitions-v1",
        "2026-08-15-source-observations-v2",
        "2026-08-15-chesscom-archives-v1",
        "2026-08-15-chesscom-paired-trust-v2",
        "2026-08-15-chesscom-parser-scoped-bundles-v2",
        "2026-08-15-chesscom-standard-mainline-trust-v3",
    }
)
_REQUIRED_TABLES: Final = frozenset(
    {
        "schema_migrations",
        "source_observations_v2",
        "source_observation_assessments_v2",
        "chesscom_parsed_observations_v2",
        "chesscom_month_json_games_v2",
        "chesscom_month_pgn_games_v2",
        "chesscom_month_bundles_v3",
        "chesscom_month_bundle_games_v3",
        "chesscom_month_bundle_assessments_v3",
    }
)

_SOURCE_ID_RE = re.compile(r"^source-observation-v2:[0-9a-f]{64}$")
_BUNDLE_ID_RE = re.compile(r"^chesscom-month-bundle-v2:[0-9a-f]{64}$")
_HASH_RE = re.compile(r"^[0-9a-f]{64}$")
_EXACT_DISPOSITIONS = ("candidate", "validated")


class ChessComInventoryError(LedgerConflictError):
    """The requested store cannot yield an exact trusted bundle inventory."""


def _bounded_text(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise ChessComInventoryError(f"{field_name} must be text")
    if len(value.encode("utf-8")) > _MAX_SMALL_CELL_BYTES:
        raise ChessComInventoryError(f"{field_name} exceeds its size bound")
    return value


def _require_identity(value: object, pattern: re.Pattern[str], field_name: str) -> str:
    text = _bounded_text(value, field_name)
    if pattern.fullmatch(text) is None:
        raise ChessComInventoryError(f"{field_name} is malformed")
    return text


def _validate_year_month(year: int | None, month: int | None) -> None:
    if year is not None and (
        isinstance(year, bool) or not isinstance(year, int) or not 2007 <= year <= 9999
    ):
        raise ChessComInventoryError("year must be an integer from 2007 to 9999")
    if month is not None and (
        isinstance(month, bool) or not isinstance(month, int) or not 1 <= month <= 12
    ):
        raise ChessComInventoryError("month must be an integer from 1 to 12")
    if month is not None and year is None:
        raise ChessComInventoryError("month requires an exact year filter")


@dataclass(frozen=True, slots=True)
class TrustedChessComMonthBundle:
    """One exact strict-v3 bundle admitted from raw content-addressed evidence."""

    bundle_id: str
    username: str
    year: int
    month: int
    json_acquisition_id: str
    pgn_acquisition_id: str
    json_content_hash: str
    pgn_content_hash: str
    json_parser_version: str
    pgn_parser_version: str
    trust_contract_version: str
    source_classifier_version: str
    assessor_version: str
    created_at_utc: datetime
    json_retrieved_at_utc: datetime
    pgn_retrieved_at_utc: datetime
    game_count: int
    bundle_dispositions: tuple[str, ...]
    json_dispositions: tuple[str, ...]
    pgn_dispositions: tuple[str, ...]

    def __post_init__(self) -> None:
        try:
            canonical_username = ChessComRequest.archives(
                self.username
            ).canonical_username
        except (DomainValidationError, TypeError) as exc:
            raise ChessComInventoryError("bundle username is invalid") from exc
        if self.username != canonical_username:
            raise ChessComInventoryError("bundle username is not canonical")
        _validate_year_month(self.year, self.month)
        bundle_id = _require_identity(self.bundle_id, _BUNDLE_ID_RE, "bundle_id")
        json_id = _require_identity(
            self.json_acquisition_id, _SOURCE_ID_RE, "json_acquisition_id"
        )
        pgn_id = _require_identity(
            self.pgn_acquisition_id, _SOURCE_ID_RE, "pgn_acquisition_id"
        )
        if json_id == pgn_id:
            raise ChessComInventoryError("bundle source identities must differ")
        for value, field_name in (
            (self.json_content_hash, "json_content_hash"),
            (self.pgn_content_hash, "pgn_content_hash"),
        ):
            if _HASH_RE.fullmatch(_bounded_text(value, field_name)) is None:
                raise ChessComInventoryError(f"{field_name} is malformed")
        if self.json_parser_version != CHESSCOM_MONTH_JSON_PARSER_VERSION:
            raise ChessComInventoryError("JSON parser version is unsupported")
        if self.pgn_parser_version != CHESSCOM_MONTH_PGN_PARSER_VERSION:
            raise ChessComInventoryError("PGN parser version is unsupported")
        if self.trust_contract_version != CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION:
            raise ChessComInventoryError("bundle trust contract is unsupported")
        if self.source_classifier_version != CHESSCOM_CLASSIFIER_VERSION:
            raise ChessComInventoryError("source classifier version is unsupported")
        if self.assessor_version != CHESSCOM_STRICT_BUNDLE_ASSESSOR_VERSION:
            raise ChessComInventoryError("bundle assessor version is unsupported")
        if (
            isinstance(self.game_count, bool)
            or not isinstance(self.game_count, int)
            or not 1 <= self.game_count <= MAX_MONTH_GAMES
        ):
            raise ChessComInventoryError("game_count is outside the monthly bound")
        for dispositions, field_name in (
            (self.bundle_dispositions, "bundle_dispositions"),
            (self.json_dispositions, "json_dispositions"),
            (self.pgn_dispositions, "pgn_dispositions"),
        ):
            if dispositions != _EXACT_DISPOSITIONS:
                raise ChessComInventoryError(f"{field_name} is not exact")
        for timestamp, field_name in (
            (self.created_at_utc, "created_at_utc"),
            (self.json_retrieved_at_utc, "json_retrieved_at_utc"),
            (self.pgn_retrieved_at_utc, "pgn_retrieved_at_utc"),
        ):
            try:
                require_utc(timestamp, field_name)
            except DomainValidationError as exc:
                raise ChessComInventoryError(f"{field_name} is invalid") from exc
        if self.created_at_utc < max(
            self.json_retrieved_at_utc, self.pgn_retrieved_at_utc
        ):
            raise ChessComInventoryError("bundle predates one of its source members")
        expected_bundle_id = semantic_id(
            "chesscom-month-bundle-v2",
            {
                "json_acquisition_id": json_id,
                "json_parser_version": self.json_parser_version,
                "month": self.month,
                "pgn_acquisition_id": pgn_id,
                "pgn_parser_version": self.pgn_parser_version,
                "username": self.username,
                "year": self.year,
                "trust_contract_version": self.trust_contract_version,
            },
        )
        if bundle_id != expected_bundle_id:
            raise ChessComInventoryError("bundle semantic identity is inconsistent")

    def _identity_mapping(self) -> dict[str, object]:
        return {
            "assessor_version": self.assessor_version,
            "bundle_dispositions": list(self.bundle_dispositions),
            "bundle_id": self.bundle_id,
            "created_at_utc": utc_text(self.created_at_utc),
            "game_count": self.game_count,
            "json_acquisition_id": self.json_acquisition_id,
            "json_content_hash": self.json_content_hash,
            "json_dispositions": list(self.json_dispositions),
            "json_parser_version": self.json_parser_version,
            "json_retrieved_at_utc": utc_text(self.json_retrieved_at_utc),
            "month": self.month,
            "pgn_acquisition_id": self.pgn_acquisition_id,
            "pgn_content_hash": self.pgn_content_hash,
            "pgn_dispositions": list(self.pgn_dispositions),
            "pgn_parser_version": self.pgn_parser_version,
            "pgn_retrieved_at_utc": utc_text(self.pgn_retrieved_at_utc),
            "source_classifier_version": self.source_classifier_version,
            "trust_contract_version": self.trust_contract_version,
            "username": self.username,
            "year": self.year,
        }

    @property
    def inventory_row_id(self) -> str:
        return semantic_id(
            "chesscom-trusted-bundle-inventory-row-v1", self._identity_mapping()
        )

    def to_mapping(self) -> dict[str, object]:
        return {"inventory_row_id": self.inventory_row_id, **self._identity_mapping()}


@dataclass(frozen=True, slots=True)
class TrustedChessComBundleInventory:
    """Deterministically ordered result of one bounded read snapshot."""

    username: str
    year: int | None
    month: int | None
    max_bundles: int
    truncated: bool
    bundles: tuple[TrustedChessComMonthBundle, ...]

    def __post_init__(self) -> None:
        try:
            canonical_username = ChessComRequest.archives(
                self.username
            ).canonical_username
        except (DomainValidationError, TypeError) as exc:
            raise ChessComInventoryError("inventory username is invalid") from exc
        if canonical_username != self.username:
            raise ChessComInventoryError("inventory username is not canonical")
        _validate_year_month(self.year, self.month)
        if (
            isinstance(self.max_bundles, bool)
            or not isinstance(self.max_bundles, int)
            or not 1 <= self.max_bundles <= MAX_CHESSCOM_INVENTORY_BUNDLES
        ):
            raise ChessComInventoryError(
                f"max_bundles must be an integer from 1 to "
                f"{MAX_CHESSCOM_INVENTORY_BUNDLES}"
            )
        if type(self.truncated) is not bool:
            raise ChessComInventoryError("truncated must be a boolean")
        if not isinstance(self.bundles, tuple) or len(self.bundles) > self.max_bundles:
            raise ChessComInventoryError("inventory bundle cardinality is invalid")
        if self.truncated and len(self.bundles) != self.max_bundles:
            raise ChessComInventoryError("a truncated inventory must fill its row bound")
        if len({item.bundle_id for item in self.bundles}) != len(self.bundles):
            raise ChessComInventoryError("inventory repeats a bundle identity")
        if any(
            not isinstance(item, TrustedChessComMonthBundle)
            or item.username != self.username
            or (self.year is not None and item.year != self.year)
            or (self.month is not None and item.month != self.month)
            for item in self.bundles
        ):
            raise ChessComInventoryError("inventory contains an out-of-scope bundle")
        expected_order = tuple(
            sorted(
                self.bundles,
                key=lambda item: (
                    item.year,
                    item.month,
                    item.created_at_utc,
                    item.bundle_id,
                ),
                reverse=True,
            )
        )
        if self.bundles != expected_order:
            raise ChessComInventoryError("inventory bundles are not in canonical order")

    @property
    def inventory_id(self) -> str:
        return semantic_id(
            "chesscom-trusted-bundle-inventory-v1",
            {
                "bundle_row_ids": [item.inventory_row_id for item in self.bundles],
                "max_bundles": self.max_bundles,
                "month": self.month,
                "truncated": self.truncated,
                "username": self.username,
                "year": self.year,
            },
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "bundles": [item.to_mapping() for item in self.bundles],
            "inventory_id": self.inventory_id,
            "max_bundles": self.max_bundles,
            "month": self.month,
            "truncated": self.truncated,
            "username": self.username,
            "year": self.year,
        }


def _require_regular_database_path(database_path: Path) -> Path:
    if not isinstance(database_path, Path):
        raise ChessComInventoryError("database_path must be a direct Path")
    try:
        metadata = os.lstat(database_path)
    except OSError:
        raise ChessComInventoryError("inventory database does not exist") from None
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
        raise ChessComInventoryError(
            "inventory database path must be a direct regular file"
        )
    try:
        return database_path.resolve(strict=True)
    except OSError:
        raise ChessComInventoryError("inventory database path is not canonical") from None


@dataclass(frozen=True, slots=True)
class _OpenRawMember:
    acquisition_id: str
    source_kind: str
    content_hash: str
    recorded_path: str
    recorded_length: int | None
    descriptor: int
    size: int


@dataclass(frozen=True, slots=True)
class _LoadedRawMember:
    acquisition_id: str
    source_kind: str
    content_hash: str
    recorded_path: str
    size: int
    body: bytes


def _parse_canonical_utc(value: object, field_name: str) -> datetime:
    text = _bounded_text(value, field_name)
    try:
        parsed = parse_utc_text(text, field_name)
    except DomainValidationError as exc:
        raise ChessComInventoryError(f"{field_name} is invalid") from exc
    if utc_text(parsed) != text:
        raise ChessComInventoryError(f"{field_name} is not canonical UTC text")
    return parsed


def _validate_candidate_header(
    row: sqlite3.Row, *, username: str, year: int | None, month: int | None
) -> datetime:
    bundle_id = _require_identity(row["bundle_id"], _BUNDLE_ID_RE, "bundle_id")
    json_id = _require_identity(
        row["json_acquisition_id"], _SOURCE_ID_RE, "json_acquisition_id"
    )
    pgn_id = _require_identity(
        row["pgn_acquisition_id"], _SOURCE_ID_RE, "pgn_acquisition_id"
    )
    row_username = _bounded_text(row["username"], "username")
    row_year = row["year"]
    row_month = row["month"]
    if (
        row_username != username
        or type(row_year) is not int
        or type(row_month) is not int
        or not 2007 <= row_year <= 9999
        or not 1 <= row_month <= 12
        or (year is not None and row_year != year)
        or (month is not None and row_month != month)
    ):
        raise ChessComInventoryError("bundle month scope is inconsistent")
    if (
        row["json_parser_version"] != CHESSCOM_MONTH_JSON_PARSER_VERSION
        or row["pgn_parser_version"] != CHESSCOM_MONTH_PGN_PARSER_VERSION
        or row["trust_contract_version"]
        != CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION
    ):
        raise ChessComInventoryError("bundle parser or trust contract is unsupported")
    expected_bundle_id = semantic_id(
        "chesscom-month-bundle-v2",
        {
            "json_acquisition_id": json_id,
            "json_parser_version": row["json_parser_version"],
            "month": row_month,
            "pgn_acquisition_id": pgn_id,
            "pgn_parser_version": row["pgn_parser_version"],
            "username": row_username,
            "year": row_year,
            "trust_contract_version": row["trust_contract_version"],
        },
    )
    if bundle_id != expected_bundle_id:
        raise ChessComInventoryError("bundle semantic identity is inconsistent")
    return _parse_canonical_utc(row["created_at_utc"], "created_at_utc")


def _validate_candidate_row(
    row: sqlite3.Row, *, username: str, year: int | None, month: int | None
) -> tuple[datetime, datetime, datetime]:
    created = _validate_candidate_header(
        row, username=username, year=year, month=month
    )
    item_count = row["item_count"]
    if (
        type(item_count) is not int
        or not 1 <= item_count <= MAX_MONTH_GAMES
    ):
        raise ChessComInventoryError("bundle game count is invalid")
    for key in (
        "json_content_hash",
        "pgn_content_hash",
    ):
        if _HASH_RE.fullmatch(_bounded_text(row[key], key)) is None:
            raise ChessComInventoryError(f"{key} is malformed")
    json_retrieved = _parse_canonical_utc(
        row["json_retrieved_at_utc"], "json_retrieved_at_utc"
    )
    pgn_retrieved = _parse_canonical_utc(
        row["pgn_retrieved_at_utc"], "pgn_retrieved_at_utc"
    )
    if created < max(json_retrieved, pgn_retrieved):
        raise ChessComInventoryError("bundle predates one of its source members")
    return created, json_retrieved, pgn_retrieved


def _candidate_scope(
    *, username: str, year: int | None, month: int | None
) -> tuple[tuple[str, ...], tuple[object, ...]]:
    conditions = [
        "b.username = ?",
        "b.json_parser_version = ?",
        "b.pgn_parser_version = ?",
        "b.trust_contract_version = ?",
        "EXISTS (SELECT 1 FROM chesscom_month_bundle_assessments_v3 AS av "
        "WHERE av.bundle_id = b.bundle_id AND av.disposition = 'validated' "
        "AND av.assessor_version = ?)",
        "NOT EXISTS (SELECT 1 FROM chesscom_month_bundle_assessments_v3 AS ad "
        "WHERE ad.bundle_id = b.bundle_id AND ad.disposition = 'divergent')",
    ]
    parameters: list[object] = [
        username,
        CHESSCOM_MONTH_JSON_PARSER_VERSION,
        CHESSCOM_MONTH_PGN_PARSER_VERSION,
        CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION,
        CHESSCOM_STRICT_BUNDLE_ASSESSOR_VERSION,
    ]
    if year is not None:
        conditions.append("b.year = ?")
        parameters.append(year)
    if month is not None:
        conditions.append("b.month = ?")
        parameters.append(month)
    return tuple(conditions), tuple(parameters)


def _select_candidate_headers(
    connection: sqlite3.Connection,
    *,
    username: str,
    year: int | None,
    month: int | None,
) -> tuple[tuple[sqlite3.Row, datetime], ...]:
    conditions, parameters = _candidate_scope(
        username=username, year=year, month=month
    )
    columns = (
        "bundle_id",
        "username",
        "json_acquisition_id",
        "pgn_acquisition_id",
        "json_parser_version",
        "pgn_parser_version",
        "trust_contract_version",
        "created_at_utc",
    )
    maxima = connection.execute(
        "SELECT "
        + ", ".join(
            f"max(length(CAST(b.{column} AS BLOB)))" for column in columns
        )
        + " FROM chesscom_month_bundles_v3 AS b WHERE "
        + " AND ".join(conditions),
        parameters,
    ).fetchone()
    if maxima is None or any(
        value is not None and int(value) > _MAX_ROUTING_CELL_BYTES
        for value in maxima
    ):
        raise ChessComInventoryError("candidate bundle metadata exceeds its size bound")
    rows = connection.execute(
        f"""
        SELECT b.*
          FROM chesscom_month_bundles_v3 AS b
         WHERE {' AND '.join(conditions)}
         LIMIT ?
        """,
        (*parameters, MAX_CHESSCOM_INVENTORY_CANDIDATE_ROWS + 1),
    ).fetchall()
    if len(rows) > MAX_CHESSCOM_INVENTORY_CANDIDATE_ROWS:
        raise ChessComInventoryError(
            "candidate bundle scan exceeds its row bound; narrow the month filter"
        )
    admitted = tuple(
        (
            row,
            _validate_candidate_header(
                row, username=username, year=year, month=month
            ),
        )
        for row in rows
    )
    return tuple(
        sorted(
            admitted,
            key=lambda item: (
                int(item[0]["year"]),
                int(item[0]["month"]),
                item[1],
                str(item[0]["bundle_id"]),
            ),
            reverse=True,
        )
    )


def _load_candidate_rows(
    connection: sqlite3.Connection, bundle_ids: tuple[str, ...]
) -> tuple[sqlite3.Row, ...]:
    if not bundle_ids:
        return ()
    placeholders = ", ".join("?" for _ in bundle_ids)
    source_maxima = connection.execute(
        f"""
        SELECT max(length(CAST(o.retrieved_at_utc AS BLOB))),
               max(length(CAST(o.content_hash AS BLOB))),
               max(length(CAST(o.raw_content_path AS BLOB)))
          FROM source_observations_v2 AS o
         WHERE o.acquisition_id IN (
             SELECT json_acquisition_id FROM chesscom_month_bundles_v3
              WHERE bundle_id IN ({placeholders})
             UNION
             SELECT pgn_acquisition_id FROM chesscom_month_bundles_v3
              WHERE bundle_id IN ({placeholders})
         )
        """,
        (*bundle_ids, *bundle_ids),
    ).fetchone()
    if source_maxima is None or any(
        value is not None and int(value) > _MAX_ROUTING_CELL_BYTES
        for value in source_maxima
    ):
        raise ChessComInventoryError("source routing metadata exceeds its size bound")
    rows = connection.execute(
        f"""
        SELECT b.*,
               (SELECT p.item_count
                  FROM chesscom_parsed_observations_v2 AS p
                 WHERE p.acquisition_id = b.json_acquisition_id
                   AND p.parser_version = b.json_parser_version) AS item_count,
               (SELECT o.retrieved_at_utc FROM source_observations_v2 AS o
                 WHERE o.acquisition_id = b.json_acquisition_id)
                   AS json_retrieved_at_utc,
               (SELECT o.retrieved_at_utc FROM source_observations_v2 AS o
                 WHERE o.acquisition_id = b.pgn_acquisition_id)
                   AS pgn_retrieved_at_utc,
               (SELECT o.content_hash FROM source_observations_v2 AS o
                 WHERE o.acquisition_id = b.json_acquisition_id)
                   AS json_content_hash,
               (SELECT o.content_hash FROM source_observations_v2 AS o
                 WHERE o.acquisition_id = b.pgn_acquisition_id)
                   AS pgn_content_hash,
               (SELECT o.raw_content_path FROM source_observations_v2 AS o
                 WHERE o.acquisition_id = b.json_acquisition_id)
                   AS json_raw_content_path,
               (SELECT o.raw_content_path FROM source_observations_v2 AS o
                 WHERE o.acquisition_id = b.pgn_acquisition_id)
                   AS pgn_raw_content_path,
               (SELECT o.content_length FROM source_observations_v2 AS o
                 WHERE o.acquisition_id = b.json_acquisition_id)
                   AS json_content_length,
               (SELECT o.content_length FROM source_observations_v2 AS o
                 WHERE o.acquisition_id = b.pgn_acquisition_id)
                   AS pgn_content_length
          FROM chesscom_month_bundles_v3 AS b
         WHERE b.bundle_id IN ({placeholders})
        """,
        bundle_ids,
    ).fetchall()
    by_id = {str(row["bundle_id"]): row for row in rows}
    if len(by_id) != len(rows) or set(by_id) != set(bundle_ids):
        raise ChessComInventoryError("selected bundle rows are incomplete or repeated")
    return tuple(by_id[bundle_id] for bundle_id in bundle_ids)


def _open_raw_member(
    database_path: Path,
    row: sqlite3.Row,
    prefix: str,
    descriptors: ExitStack,
    opened: dict[str, _OpenRawMember],
) -> _OpenRawMember:
    """Open one exact raw member once and retain that no-follow descriptor."""

    error = "inventory raw source integrity preflight failed"
    acquisition_id = _require_identity(
        row[f"{prefix}_acquisition_id"],
        _SOURCE_ID_RE,
        f"{prefix}_acquisition_id",
    )
    content_hash = row[f"{prefix}_content_hash"]
    recorded_path = row[f"{prefix}_raw_content_path"]
    recorded_length = row[f"{prefix}_content_length"]
    if (
        not isinstance(content_hash, str)
        or _HASH_RE.fullmatch(content_hash) is None
        or not isinstance(recorded_path, str)
        or len(recorded_path.encode("utf-8")) > _MAX_SMALL_CELL_BYTES
        or (
            recorded_length is not None
            and (type(recorded_length) is not int or recorded_length < 1)
        )
    ):
        raise ChessComInventoryError(error)
    existing = opened.get(acquisition_id)
    if existing is not None:
        if (
            existing.source_kind != prefix
            or existing.content_hash != content_hash
            or existing.recorded_path != recorded_path
            or existing.recorded_length != recorded_length
        ):
            raise ChessComInventoryError(error)
        return existing
    expected = Path("raw") / "sha256" / content_hash[:2] / f"{content_hash}.bin"
    if recorded_path != expected.as_posix():
        raise ChessComInventoryError(error)
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY"):
        raise ChessComInventoryError(error)
    common = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | os.O_NOFOLLOW
    directory_flags = common | os.O_DIRECTORY
    file_flags = common | getattr(os, "O_NONBLOCK", 0)
    directory_descriptors: list[int] = []
    try:
        evidence_root = database_path.parent / f"{database_path.name}.evidence"
        current = os.open(evidence_root, directory_flags)
        directory_descriptors.append(current)
        for component in expected.parts[:-1]:
            current = os.open(component, directory_flags, dir_fd=current)
            directory_descriptors.append(current)
        raw = os.open(expected.name, file_flags, dir_fd=current)
        descriptors.callback(os.close, raw)
        metadata = os.fstat(raw)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or not 1 <= metadata.st_size <= MAX_RESPONSE_BYTES
            or (recorded_length is not None and recorded_length != metadata.st_size)
        ):
            raise ChessComInventoryError(error)
        member = _OpenRawMember(
            acquisition_id=acquisition_id,
            source_kind=prefix,
            content_hash=content_hash,
            recorded_path=recorded_path,
            recorded_length=recorded_length,
            descriptor=raw,
            size=metadata.st_size,
        )
        opened[acquisition_id] = member
        return member
    except ChessComInventoryError:
        raise
    except (OSError, TypeError, ValueError):
        raise ChessComInventoryError(error) from None
    finally:
        for descriptor in reversed(directory_descriptors):
            try:
                os.close(descriptor)
            except OSError:
                pass


def _read_open_raw(member: _OpenRawMember) -> _LoadedRawMember:
    """Read and hash the same retained descriptor admitted by the byte cap."""

    error = "inventory raw source integrity verification failed"
    try:
        if os.lseek(member.descriptor, 0, os.SEEK_SET) != 0:
            raise ChessComInventoryError(error)
        remaining = member.size
        chunks: list[bytes] = []
        digest = hashlib.sha256()
        while remaining:
            chunk = os.read(member.descriptor, min(64 * 1024, remaining))
            if not chunk:
                raise ChessComInventoryError(error)
            chunks.append(chunk)
            digest.update(chunk)
            remaining -= len(chunk)
        final_metadata = os.fstat(member.descriptor)
        if (
            os.read(member.descriptor, 1)
            or not stat.S_ISREG(final_metadata.st_mode)
            or final_metadata.st_size != member.size
            or digest.hexdigest() != member.content_hash
        ):
            raise ChessComInventoryError(error)
        return _LoadedRawMember(
            acquisition_id=member.acquisition_id,
            source_kind=member.source_kind,
            content_hash=member.content_hash,
            recorded_path=member.recorded_path,
            size=member.size,
            body=b"".join(chunks),
        )
    except ChessComInventoryError:
        raise
    except (OSError, TypeError, ValueError):
        raise ChessComInventoryError(error) from None


def _verify_observation_from_loaded(
    connection: sqlite3.Connection,
    *,
    request: ChessComRequest,
    accepted_content_types: frozenset[str],
    parser_version: str,
    member: _LoadedRawMember,
) -> tuple[sqlite3.Row, datetime]:
    """Verify source metadata while retaining the already verified raw bytes."""

    for column in (
        "acquisition_id",
        "request_id",
        "source_kind",
        "canonical_url",
        "retrieved_at_utc",
        "content_type",
        "normalized_content_type",
        "retry_after",
        "final_url",
        "content_hash",
        "raw_content_path",
    ):
        _require_max_blob_length(
            connection,
            table="source_observations_v2",
            column=column,
            where="acquisition_id = ?",
            parameters=(member.acquisition_id,),
            maximum=_MAX_SMALL_CELL_BYTES,
        )
    row = connection.execute(
        "SELECT * FROM source_observations_v2 WHERE acquisition_id = ?",
        (member.acquisition_id,),
    ).fetchone()
    if row is None:
        raise ChessComInventoryError("strict source observation is missing")
    normalized = normalize_content_type(str(row["content_type"]))
    identity = {
        "content_hash": str(row["content_hash"]),
        "final_url": str(row["final_url"]),
        "normalized_content_type": normalized,
        "request_id": request.request_id,
        "source_kind": request.source_kind,
        "status_code": row["status_code"],
    }
    if (
        row["acquisition_id"] != member.acquisition_id
        or row["request_id"] != request.request_id
        or row["source_kind"] != request.source_kind
        or row["canonical_url"] != request.canonical_url
        or row["final_url"] != request.canonical_url
        or type(row["status_code"]) is not int
        or row["status_code"] != 200
        or row["normalized_content_type"] != normalized
        or normalized not in accepted_content_types
        or row["content_hash"] != member.content_hash
        or row["raw_content_path"] != member.recorded_path
        or (
            row["content_length"] is not None
            and (
                type(row["content_length"]) is not int
                or row["content_length"] != member.size
            )
        )
        or semantic_id("source-observation-v2", identity)
        != member.acquisition_id
    ):
        raise ChessComInventoryError(
            "strict source observation identity or metadata is inconsistent"
        )
    retrieved_at = _parse_canonical_utc(
        row["retrieved_at_utc"], "source retrieved_at_utc"
    )
    for column in (
        "disposition",
        "reason_code",
        "classifier_version",
        "detail",
        "assessed_at_utc",
    ):
        _require_max_blob_length(
            connection,
            table="source_observation_assessments_v2",
            column=column,
            where="acquisition_id = ?",
            parameters=(member.acquisition_id,),
            maximum=_MAX_SMALL_CELL_BYTES,
        )
    assessments = connection.execute(
        "SELECT disposition, reason_code, classifier_version, detail, assessed_at_utc "
        "FROM source_observation_assessments_v2 WHERE acquisition_id = ? "
        "ORDER BY disposition, reason_code, classifier_version LIMIT 4",
        (member.acquisition_id,),
    ).fetchall()
    expected_candidate = (
        "candidate",
        "official_chesscom_pubapi_candidate",
        CHESSCOM_CLASSIFIER_VERSION,
        "official Chess.com PubAPI response preserved before parsing",
        utc_text(retrieved_at),
    )
    actual = {
        (
            str(item["disposition"]),
            str(item["reason_code"]),
            str(item["classifier_version"]),
            str(item["detail"]),
            str(item["assessed_at_utc"]),
        )
        for item in assessments
    }
    validated = [item for item in actual if item[0] == "validated"]
    if (
        len(assessments) != 2
        or expected_candidate not in actual
        or len(validated) != 1
        or validated[0][1] != "strict_chesscom_response_validated"
        or validated[0][2] != parser_version
        or validated[0][4] != utc_text(retrieved_at)
    ):
        raise ChessComInventoryError("strict source assessments are inconsistent")
    return row, retrieved_at


def _verify_loaded_bundle(
    connection: sqlite3.Connection,
    row: sqlite3.Row,
    loaded: dict[str, _LoadedRawMember],
    *,
    remaining_game_budget: int,
) -> tuple[int, datetime, datetime]:
    """Reparse retained bytes and exactly reconstruct every strict-v3 row."""

    if (
        row["json_parser_version"] != CHESSCOM_MONTH_JSON_PARSER_VERSION
        or row["pgn_parser_version"] != CHESSCOM_MONTH_PGN_PARSER_VERSION
        or row["trust_contract_version"]
        != CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION
    ):
        raise ChessComInventoryError("strict bundle parser contract is unsupported")
    username = str(row["username"])
    year = row["year"]
    month = row["month"]
    if type(year) is not int or type(month) is not int:
        raise ChessComInventoryError("strict bundle month identity is invalid")
    json_request = ChessComRequest.month_json(username, year, month)
    pgn_request = ChessComRequest.month_pgn(username, year, month)
    try:
        json_member = loaded[str(row["json_acquisition_id"])]
        pgn_member = loaded[str(row["pgn_acquisition_id"])]
    except KeyError:
        raise ChessComInventoryError("strict raw bundle member is missing") from None
    if json_member.source_kind != "json" or pgn_member.source_kind != "pgn":
        raise ChessComInventoryError("strict raw bundle member kind is inconsistent")
    json_observation, json_retrieved = _verify_observation_from_loaded(
        connection,
        request=json_request,
        accepted_content_types=CHESSCOM_JSON_CONTENT_TYPES,
        parser_version=CHESSCOM_MONTH_JSON_PARSER_VERSION,
        member=json_member,
    )
    pgn_observation, pgn_retrieved = _verify_observation_from_loaded(
        connection,
        request=pgn_request,
        accepted_content_types=CHESSCOM_PGN_CONTENT_TYPES,
        parser_version=CHESSCOM_MONTH_PGN_PARSER_VERSION,
        member=pgn_member,
    )
    try:
        json_parsed = parse_chesscom_month_json(
            json_member.body, request_contract=json_request
        )
        pgn_parsed = parse_chesscom_month_pgn(
            pgn_member.body, request_contract=pgn_request
        )
    except Exception as exc:
        raise ChessComInventoryError(
            "strict raw Chess.com members do not parse under pinned parsers"
        ) from exc
    if len(json_parsed.games) != len(pgn_parsed.games):
        raise ChessComInventoryError("strict raw bundle member cardinalities differ")
    item_count = len(json_parsed.games)
    if not 1 <= item_count <= MAX_MONTH_GAMES:
        raise ChessComInventoryError("strict raw bundle has no bounded game set")
    if item_count > remaining_game_budget:
        raise ChessComInventoryError(
            "inventory game total exceeds its aggregate bound"
        )
    if row["item_count"] != item_count:
        raise ChessComInventoryError("strict bundle item count is inconsistent")

    for observation, count in (
        (json_observation, len(json_parsed.games)),
        (pgn_observation, len(pgn_parsed.games)),
    ):
        rows = connection.execute(
            "SELECT disposition, detail FROM source_observation_assessments_v2 "
            "WHERE acquisition_id = ? AND disposition = 'validated' LIMIT 2",
            (str(observation["acquisition_id"]),),
        ).fetchall()
        if len(rows) != 1 or str(rows[0]["detail"]) != (
            f"validated {count} Chess.com archive items"
        ):
            raise ChessComInventoryError(
                "strict source validation item count is inconsistent"
            )
    _verify_parsed_summary(
        connection,
        acquisition_id=str(row["json_acquisition_id"]),
        parser_version=CHESSCOM_MONTH_JSON_PARSER_VERSION,
        response_kind="month_json",
        username=json_parsed.username,
        year=json_parsed.year,
        month=json_parsed.month,
        item_count=item_count,
        parsed_at_utc=json_retrieved,
    )
    _verify_parsed_summary(
        connection,
        acquisition_id=str(row["pgn_acquisition_id"]),
        parser_version=CHESSCOM_MONTH_PGN_PARSER_VERSION,
        response_kind="month_pgn",
        username=pgn_parsed.username,
        year=pgn_parsed.year,
        month=pgn_parsed.month,
        item_count=item_count,
        parsed_at_utc=pgn_retrieved,
    )
    json_rows = [
        {
            "acquisition_id": str(row["json_acquisition_id"]),
            "parser_version": CHESSCOM_MONTH_JSON_PARSER_VERSION,
            "source_game_id": game.source_game_id,
            "username": json_parsed.username,
            "year": json_parsed.year,
            "month": json_parsed.month,
            "canonical_game_url": game.canonical_game_url,
            "source_uuid": game.source_uuid,
            "end_time_utc": utc_text(game.end_time_utc),
            "rated": int(game.rated),
            "rules": game.rules,
            "time_class": game.time_class,
            "time_control": game.time_control,
            "white_username": game.white.username,
            "white_rating": game.white.rating,
            "white_result": game.white.result,
            "black_username": game.black.username,
            "black_rating": game.black.rating,
            "black_result": game.black.result,
            "pgn_result": game.pgn_headers["Result"],
            "pgn_text": game.pgn_text,
            "moves_text": game.moves_text,
            "normalized_hash": semantic_id(
                "chesscom-json-game-row-v1",
                {
                    "source_game_id": game.source_game_id,
                    "pgn_text": game.pgn_text,
                    "end_time_utc": utc_text(game.end_time_utc),
                },
            ),
        }
        for game in json_parsed.games
    ]
    pgn_rows = [
        {
            "acquisition_id": str(row["pgn_acquisition_id"]),
            "parser_version": CHESSCOM_MONTH_PGN_PARSER_VERSION,
            "source_game_id": game.source_game_id,
            "username": pgn_parsed.username,
            "year": pgn_parsed.year,
            "month": pgn_parsed.month,
            "canonical_game_url": game.canonical_game_url,
            "white_username": game.pgn_headers["White"],
            "black_username": game.pgn_headers["Black"],
            "pgn_result": game.pgn_headers["Result"],
            "pgn_text": game.pgn_text,
            "moves_text": game.moves_text,
            "normalized_hash": semantic_id(
                "chesscom-pgn-game-row-v1",
                {
                    "source_game_id": game.source_game_id,
                    "pgn_text": game.pgn_text,
                },
            ),
        }
        for game in pgn_parsed.games
    ]
    _verify_normalized_rows(
        connection,
        table="chesscom_month_json_games_v2",
        acquisition_id=str(row["json_acquisition_id"]),
        parser_version=CHESSCOM_MONTH_JSON_PARSER_VERSION,
        expected_rows=json_rows,
        cell_bounds=(
            *tuple(
                (column, _MAX_SMALL_CELL_BYTES)
                for column in (
                    "acquisition_id",
                    "parser_version",
                    "source_game_id",
                    "username",
                    "canonical_game_url",
                    "source_uuid",
                    "end_time_utc",
                    "rules",
                    "time_class",
                    "time_control",
                    "white_username",
                    "white_result",
                    "black_username",
                    "black_result",
                    "pgn_result",
                    "normalized_hash",
                )
            ),
            ("pgn_text", MAX_PGN_GAME_BYTES),
            ("moves_text", MAX_PGN_GAME_BYTES),
        ),
    )
    _verify_normalized_rows(
        connection,
        table="chesscom_month_pgn_games_v2",
        acquisition_id=str(row["pgn_acquisition_id"]),
        parser_version=CHESSCOM_MONTH_PGN_PARSER_VERSION,
        expected_rows=pgn_rows,
        cell_bounds=(
            *tuple(
                (column, _MAX_SMALL_CELL_BYTES)
                for column in (
                    "acquisition_id",
                    "parser_version",
                    "source_game_id",
                    "username",
                    "canonical_game_url",
                    "white_username",
                    "black_username",
                    "pgn_result",
                    "normalized_hash",
                )
            ),
            ("pgn_text", MAX_PGN_GAME_BYTES),
            ("moves_text", MAX_PGN_GAME_BYTES),
        ),
    )

    strict_identity = {
        "json_acquisition_id": str(row["json_acquisition_id"]),
        "json_parser_version": CHESSCOM_MONTH_JSON_PARSER_VERSION,
        "month": month,
        "pgn_acquisition_id": str(row["pgn_acquisition_id"]),
        "pgn_parser_version": CHESSCOM_MONTH_PGN_PARSER_VERSION,
        "username": json_parsed.username,
        "year": year,
        "trust_contract_version": CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION,
    }
    bundle_id = semantic_id("chesscom-month-bundle-v2", strict_identity)
    created_at_text = _bounded_text(row["created_at_utc"], "created_at_utc")
    created_at = _parse_canonical_utc(created_at_text, "created_at_utc")
    if (
        bundle_id != row["bundle_id"]
        or row["username"] != json_parsed.username
        or row["year"] != year
        or row["month"] != month
        or created_at < max(json_retrieved, pgn_retrieved)
    ):
        raise ChessComInventoryError("strict bundle identity is inconsistent")
    json_contracts = {
        game.source_game_id: {
            "base": (
                game.canonical_game_url,
                game.pgn_headers["White"].casefold(),
                game.pgn_headers["Black"].casefold(),
                game.pgn_headers["Result"],
            ),
            "mainline": _normalized_mainline_hash(game.moves_text),
            "rules": game.rules,
            "variant": _pgn_variant_semantics(game.pgn_headers),
        }
        for game in json_parsed.games
    }
    pgn_contracts = {
        game.source_game_id: {
            "base": (
                game.canonical_game_url,
                game.pgn_headers["White"].casefold(),
                game.pgn_headers["Black"].casefold(),
                game.pgn_headers["Result"],
            ),
            "mainline": _normalized_mainline_hash(game.moves_text),
            "variant": _pgn_variant_semantics(game.pgn_headers),
        }
        for game in pgn_parsed.games
    }
    if json_contracts.keys() != pgn_contracts.keys():
        raise ChessComInventoryError("strict bundle game identity sets differ")
    expected_bundle_games: list[dict[str, object]] = []
    for source_game_id in sorted(json_contracts):
        json_contract = json_contracts[source_game_id]
        pgn_contract = pgn_contracts[source_game_id]
        if (
            json_contract["base"] != pgn_contract["base"]
            or json_contract["mainline"] != pgn_contract["mainline"]
            or json_contract["rules"] != "chess"
            or json_contract["variant"] == "nonstandard"
            or pgn_contract["variant"] == "nonstandard"
        ):
            raise ChessComInventoryError("strict raw bundle contracts are divergent")
        expected_bundle_games.append(
            {
                "bundle_id": bundle_id,
                "source_game_id": source_game_id,
                "json_mainline_hash": json_contract["mainline"],
                "pgn_mainline_hash": pgn_contract["mainline"],
                "json_rules": json_contract["rules"],
                "json_variant_semantics": json_contract["variant"],
                "pgn_variant_semantics": pgn_contract["variant"],
            }
        )
    _verify_bundle_game_rows(
        connection,
        bundle_id=bundle_id,
        expected_rows=expected_bundle_games,
    )
    _verify_bundle_assessments(
        connection,
        bundle_id=bundle_id,
        item_count=item_count,
        created_at_utc=created_at_text,
    )
    return item_count, json_retrieved, pgn_retrieved


def _verify_schema(connection: sqlite3.Connection) -> None:
    tables = {
        str(row[0])
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
    }
    if not _REQUIRED_TABLES.issubset(tables):
        raise ChessComInventoryError("database has no complete Chess.com v3 schema")
    placeholders = ", ".join("?" for _ in _REQUIRED_MIGRATIONS)
    migrations = {
        str(row[0])
        for row in connection.execute(
            f"SELECT migration_id FROM schema_migrations "
            f"WHERE migration_id IN ({placeholders})",
            tuple(sorted(_REQUIRED_MIGRATIONS)),
        ).fetchall()
    }
    if migrations != _REQUIRED_MIGRATIONS:
        raise ChessComInventoryError("database has no complete Chess.com v3 migration set")


def read_trusted_chesscom_bundle_inventory(
    database_path: Path,
    *,
    username: str,
    year: int | None = None,
    month: int | None = None,
    max_bundles: int = 24,
) -> TrustedChessComBundleInventory:
    """Read exact validated/non-divergent bundles without writes or collection.

    The function opens a direct SQLite file in ``mode=ro``, enables
    ``query_only``, and performs schema admission, selection, raw evidence
    preflight, full raw reparse, and result construction in one transaction.
    ``max_bundles + 1`` rows are verified so the truncation bit is authoritative.
    """

    try:
        canonical_username = ChessComRequest.archives(username).canonical_username
    except (DomainValidationError, TypeError) as exc:
        raise ChessComInventoryError("username is invalid") from exc
    _validate_year_month(year, month)
    if (
        isinstance(max_bundles, bool)
        or not isinstance(max_bundles, int)
        or not 1 <= max_bundles <= MAX_CHESSCOM_INVENTORY_BUNDLES
    ):
        raise ChessComInventoryError(
            f"max_bundles must be an integer from 1 to "
            f"{MAX_CHESSCOM_INVENTORY_BUNDLES}"
        )
    resolved = _require_regular_database_path(database_path)
    uri = resolved.as_uri() + "?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            connection.row_factory = sqlite3.Row
            current_limit = connection.getlimit(sqlite3.SQLITE_LIMIT_LENGTH)
            connection.setlimit(
                sqlite3.SQLITE_LIMIT_LENGTH,
                min(current_limit, MAX_CHESSCOM_INVENTORY_SQLITE_LENGTH),
            )
            connection.execute("PRAGMA trusted_schema = OFF")
            connection.execute("PRAGMA query_only = ON")
            if connection.execute("PRAGMA query_only").fetchone()[0] != 1:
                raise ChessComInventoryError("read-only SQLite policy was not applied")
            connection.execute("BEGIN")
            _verify_schema(connection)
            candidate_headers = _select_candidate_headers(
                connection,
                username=canonical_username,
                year=year,
                month=month,
            )
            selected_headers = candidate_headers[: max_bundles + 1]
            rows = _load_candidate_rows(
                connection,
                tuple(str(item[0]["bundle_id"]) for item in selected_headers),
            )

            timestamps: list[tuple[datetime, datetime, datetime]] = []
            for row, (_, header_created_at) in zip(
                rows, selected_headers, strict=True
            ):
                admitted_timestamps = _validate_candidate_row(
                    row, username=canonical_username, year=year, month=month
                )
                if admitted_timestamps[0] != header_created_at:
                    raise ChessComInventoryError(
                        "candidate bundle chronology changed inside one snapshot"
                    )
                timestamps.append(admitted_timestamps)

            with ExitStack() as raw_descriptors:
                opened: dict[str, _OpenRawMember] = {}
                for row in rows:
                    for prefix in ("json", "pgn"):
                        _open_raw_member(
                            resolved,
                            row,
                            prefix,
                            raw_descriptors,
                            opened,
                        )
                        if (
                            sum(member.size for member in opened.values())
                            > MAX_CHESSCOM_INVENTORY_TOTAL_RAW_BYTES
                        ):
                            raise ChessComInventoryError(
                                "inventory raw evidence exceeds its aggregate byte bound"
                            )
                loaded = {
                    acquisition_id: _read_open_raw(member)
                    for acquisition_id, member in opened.items()
                }

                verified: list[TrustedChessComMonthBundle] = []
                total_games = 0
                for row, (created, expected_json_time, expected_pgn_time) in zip(
                    rows, timestamps, strict=True
                ):
                    (
                        actual_game_count,
                        json_retrieved,
                        pgn_retrieved,
                    ) = _verify_loaded_bundle(
                        connection,
                        row,
                        loaded,
                        remaining_game_budget=(
                            MAX_CHESSCOM_INVENTORY_TOTAL_GAMES - total_games
                        ),
                    )
                    if (
                        json_retrieved != expected_json_time
                        or pgn_retrieved != expected_pgn_time
                    ):
                        raise ChessComInventoryError(
                            "source retrieval chronology changed inside one snapshot"
                        )
                    total_games += actual_game_count
                    verified.append(
                        TrustedChessComMonthBundle(
                            bundle_id=str(row["bundle_id"]),
                            username=str(row["username"]),
                            year=int(row["year"]),
                            month=int(row["month"]),
                            json_acquisition_id=str(row["json_acquisition_id"]),
                            pgn_acquisition_id=str(row["pgn_acquisition_id"]),
                            json_content_hash=str(row["json_content_hash"]),
                            pgn_content_hash=str(row["pgn_content_hash"]),
                            json_parser_version=str(row["json_parser_version"]),
                            pgn_parser_version=str(row["pgn_parser_version"]),
                            trust_contract_version=str(
                                row["trust_contract_version"]
                            ),
                            source_classifier_version=CHESSCOM_CLASSIFIER_VERSION,
                            assessor_version=CHESSCOM_STRICT_BUNDLE_ASSESSOR_VERSION,
                            created_at_utc=created,
                            json_retrieved_at_utc=json_retrieved,
                            pgn_retrieved_at_utc=pgn_retrieved,
                            game_count=actual_game_count,
                            bundle_dispositions=_EXACT_DISPOSITIONS,
                            json_dispositions=_EXACT_DISPOSITIONS,
                            pgn_dispositions=_EXACT_DISPOSITIONS,
                        )
                    )

            truncated = len(verified) > max_bundles
            return TrustedChessComBundleInventory(
                username=canonical_username,
                year=year,
                month=month,
                max_bundles=max_bundles,
                truncated=truncated,
                bundles=tuple(verified[:max_bundles]),
            )
    except ChessComInventoryError:
        raise
    except (PerformanceReplayError, sqlite3.Error, OSError, TypeError, ValueError):
        raise ChessComInventoryError(
            "trusted Chess.com bundle inventory verification failed"
        ) from None


__all__ = [
    "ChessComInventoryError",
    "MAX_CHESSCOM_INVENTORY_BUNDLES",
    "MAX_CHESSCOM_INVENTORY_CANDIDATE_ROWS",
    "MAX_CHESSCOM_INVENTORY_SQLITE_LENGTH",
    "MAX_CHESSCOM_INVENTORY_TOTAL_GAMES",
    "MAX_CHESSCOM_INVENTORY_TOTAL_RAW_BYTES",
    "TrustedChessComBundleInventory",
    "TrustedChessComMonthBundle",
    "read_trusted_chesscom_bundle_inventory",
]
