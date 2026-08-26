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
from probability_lab.chesscom_variant_quarantine import (
    CHESSCOM_STANDARD_SUBSET_CONTRACT_VERSION,
    CHESSCOM_STANDARD_SUBSET_JSON_PARSER_VERSION,
    CHESSCOM_STANDARD_SUBSET_MIGRATION_ID,
    CHESSCOM_STANDARD_SUBSET_PGN_PARSER_VERSION,
    ChessComMonthlyJsonStandardSubset,
    ChessComMonthlyPgnStandardSubset,
    _JsonQuarantineRoutingFact,
    _PgnQuarantineRoutingFact,
    _json_game_row,
    _parse_chesscom_month_json_standard_subset_with_routing,
    _parse_chesscom_month_pgn_standard_subset_core,
    _parse_chesscom_month_pgn_standard_subset_with_routing,
    _pgn_game_row,
)
from probability_lab.chesscom_bundle_contracts import (
    CHESSCOM_LEGACY_FULL_MONTH_REPLAY_V1,
    CHESSCOM_STANDARD_SUBSET_REPLAY_V1,
    ChessComBundleContractError,
    STANDARD_SUBSET_BUNDLE_CONTRACT,
    SUPPORTED_CHESSCOM_BUNDLE_CONTRACTS,
    resolve_chesscom_bundle_contract,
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
_MAX_CHESSCOM_INVENTORY_TOTAL_QUARANTINE_ROUTING_FACTS: Final = 250_000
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
    """One exact bundle admitted from raw content-addressed evidence."""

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
    json_raw_game_count: int | None = None
    pgn_raw_game_count: int | None = None
    json_quarantined_game_count: int | None = None
    pgn_quarantined_game_count: int | None = None
    quarantined_source_game_count: int | None = None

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
        try:
            contract = resolve_chesscom_bundle_contract(
                json_parser_version=self.json_parser_version,
                pgn_parser_version=self.pgn_parser_version,
                trust_contract_version=self.trust_contract_version,
                assessor_version=self.assessor_version,
            )
        except ChessComBundleContractError as exc:
            raise ChessComInventoryError(
                "bundle parser, assessor, or trust contract is unsupported"
            ) from exc
        if self.source_classifier_version != CHESSCOM_CLASSIFIER_VERSION:
            raise ChessComInventoryError("source classifier version is unsupported")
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
        coverage = (
            self.json_raw_game_count,
            self.pgn_raw_game_count,
            self.json_quarantined_game_count,
            self.pgn_quarantined_game_count,
            self.quarantined_source_game_count,
        )
        if contract.source_replay_strategy == CHESSCOM_LEGACY_FULL_MONTH_REPLAY_V1:
            if coverage != (None, None, None, None, None):
                raise ChessComInventoryError(
                    "legacy full-month bundle cannot claim subset coverage"
                )
        else:
            if any(type(value) is not int for value in coverage):
                raise ChessComInventoryError("subset coverage counts must be integers")
            assert all(isinstance(value, int) for value in coverage)
            if (
                self.json_raw_game_count
                != self.game_count + self.json_quarantined_game_count
                or self.pgn_raw_game_count
                != self.game_count + self.pgn_quarantined_game_count
                or self.quarantined_source_game_count < 1
                or self.json_raw_game_count < 1
                or self.pgn_raw_game_count < 1
            ):
                raise ChessComInventoryError("subset coverage counts are inconsistent")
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
        mapping: dict[str, object] = {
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
        if self.trust_contract_version == CHESSCOM_STANDARD_SUBSET_CONTRACT_VERSION:
            mapping["subset_coverage"] = {
                "admitted_standard_game_count": self.game_count,
                "full_month_completeness_claimed": False,
                "json_quarantined_game_count": self.json_quarantined_game_count,
                "json_raw_game_count": self.json_raw_game_count,
                "pgn_quarantined_game_count": self.pgn_quarantined_game_count,
                "pgn_raw_game_count": self.pgn_raw_game_count,
                "quarantined_source_game_count": self.quarantined_source_game_count,
            }
        return mapping

    @property
    def inventory_row_id(self) -> str:
        self.__post_init__()
        return semantic_id(
            "chesscom-trusted-bundle-inventory-row-v1", self._identity_mapping()
        )

    def to_mapping(self) -> dict[str, object]:
        self.__post_init__()
        mapping = self._identity_mapping()
        return {
            "inventory_row_id": semantic_id(
                "chesscom-trusted-bundle-inventory-row-v1", mapping
            ),
            **mapping,
        }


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
        for item in self.bundles:
            if isinstance(item, TrustedChessComMonthBundle):
                item.__post_init__()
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
        self.__post_init__()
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
        self.__post_init__()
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


@dataclass(frozen=True, slots=True)
class _VerifiedBundleQuarantineRouting:
    json_parsed_at_utc: datetime
    pgn_parsed_at_utc: datetime
    json_admitted_members: tuple[tuple[int, str], ...]
    pgn_admitted_members: tuple[tuple[int, str], ...]
    json_quarantines: tuple[_JsonQuarantineRoutingFact, ...]
    pgn_quarantines: tuple[_PgnQuarantineRoutingFact, ...]


@dataclass(frozen=True, slots=True)
class _TrustedChessComBundleQuarantineRouting:
    trusted_bundle: TrustedChessComMonthBundle
    json_parsed_at_utc: datetime
    pgn_parsed_at_utc: datetime
    json_admitted_members: tuple[tuple[int, str], ...]
    pgn_admitted_members: tuple[tuple[int, str], ...]
    json_quarantines: tuple[_JsonQuarantineRoutingFact, ...]
    pgn_quarantines: tuple[_PgnQuarantineRoutingFact, ...]


@dataclass(frozen=True, slots=True)
class _TrustedChessComBundleQuarantineRoutingReplay:
    inventory: TrustedChessComBundleInventory
    routing: _TrustedChessComBundleQuarantineRouting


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
    try:
        resolve_chesscom_bundle_contract(
            json_parser_version=row["json_parser_version"],
            pgn_parser_version=row["pgn_parser_version"],
            trust_contract_version=row["trust_contract_version"],
        )
    except ChessComBundleContractError as exc:
        raise ChessComInventoryError(
            "bundle parser or trust contract is unsupported"
        ) from exc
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
    try:
        contract = resolve_chesscom_bundle_contract(
            json_parser_version=row["json_parser_version"],
            pgn_parser_version=row["pgn_parser_version"],
            trust_contract_version=row["trust_contract_version"],
        )
    except ChessComBundleContractError as exc:
        raise ChessComInventoryError("bundle contract is unsupported") from exc
    receipt_keys = (
        "json_raw_item_count",
        "json_quarantined_item_count",
        "pgn_raw_item_count",
        "pgn_quarantined_item_count",
        "receipt_admitted_item_count",
        "quarantined_source_game_count",
    )
    if contract.source_replay_strategy == CHESSCOM_LEGACY_FULL_MONTH_REPLAY_V1:
        if any(row[key] is not None for key in receipt_keys):
            raise ChessComInventoryError("legacy bundle has an unexpected subset receipt")
    else:
        values = tuple(row[key] for key in receipt_keys)
        if any(type(value) is not int for value in values):
            raise ChessComInventoryError("subset bundle receipt is incomplete")
        if (
            row["json_raw_item_count"]
            != item_count + row["json_quarantined_item_count"]
            or row["pgn_raw_item_count"]
            != item_count + row["pgn_quarantined_item_count"]
            or row["quarantined_source_game_count"] < 1
            or row["receipt_admitted_item_count"] != item_count
        ):
            raise ChessComInventoryError("subset bundle receipt counts are inconsistent")
    return created, json_retrieved, pgn_retrieved


def _candidate_scope(
    *,
    username: str,
    year: int | None,
    month: int | None,
    exact_bundle_id: str | None = None,
) -> tuple[tuple[str, ...], tuple[object, ...]]:
    contract_clauses: list[str] = []
    contract_parameters: list[object] = []
    for contract in SUPPORTED_CHESSCOM_BUNDLE_CONTRACTS:
        contract_clauses.append(
            "(b.json_parser_version = ? AND b.pgn_parser_version = ? "
            "AND b.trust_contract_version = ? AND EXISTS (SELECT 1 FROM "
            "chesscom_month_bundle_assessments_v3 AS av WHERE "
            "av.bundle_id = b.bundle_id AND av.disposition = 'validated' "
            "AND av.assessor_version = ?))"
        )
        contract_parameters.extend((*contract.bundle_key, contract.assessor_version))
    conditions = [
        "b.username = ?",
        "(" + " OR ".join(contract_clauses) + ")",
        "NOT EXISTS (SELECT 1 FROM chesscom_month_bundle_assessments_v3 AS ad "
        "WHERE ad.bundle_id = b.bundle_id AND ad.disposition = 'divergent')",
    ]
    parameters: list[object] = [username, *contract_parameters]
    if year is not None:
        conditions.append("b.year = ?")
        parameters.append(year)
    if month is not None:
        conditions.append("b.month = ?")
        parameters.append(month)
    if exact_bundle_id is not None:
        conditions.append("b.bundle_id = ?")
        parameters.append(exact_bundle_id)
    return tuple(conditions), tuple(parameters)


def _select_candidate_headers(
    connection: sqlite3.Connection,
    *,
    username: str,
    year: int | None,
    month: int | None,
    exact_bundle_id: str | None = None,
) -> tuple[tuple[sqlite3.Row, datetime], ...]:
    conditions, parameters = _candidate_scope(
        username=username,
        year=year,
        month=month,
        exact_bundle_id=exact_bundle_id,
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
    has_subset_receipts = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' "
        "AND name = 'chesscom_month_standard_subset_bundle_receipts_v4'"
    ).fetchone() is not None
    if has_subset_receipts:
        receipt_columns = """
               (SELECT r.json_raw_item_count
                  FROM chesscom_month_standard_subset_bundle_receipts_v4 AS r
                 WHERE r.bundle_id = b.bundle_id) AS json_raw_item_count,
               (SELECT r.json_quarantined_item_count
                  FROM chesscom_month_standard_subset_bundle_receipts_v4 AS r
                 WHERE r.bundle_id = b.bundle_id) AS json_quarantined_item_count,
               (SELECT r.pgn_raw_item_count
                  FROM chesscom_month_standard_subset_bundle_receipts_v4 AS r
                 WHERE r.bundle_id = b.bundle_id) AS pgn_raw_item_count,
               (SELECT r.pgn_quarantined_item_count
                  FROM chesscom_month_standard_subset_bundle_receipts_v4 AS r
                 WHERE r.bundle_id = b.bundle_id) AS pgn_quarantined_item_count,
               (SELECT r.admitted_item_count
                  FROM chesscom_month_standard_subset_bundle_receipts_v4 AS r
                 WHERE r.bundle_id = b.bundle_id) AS receipt_admitted_item_count,
               (SELECT r.quarantined_source_game_count
                  FROM chesscom_month_standard_subset_bundle_receipts_v4 AS r
                 WHERE r.bundle_id = b.bundle_id) AS quarantined_source_game_count,
        """
    else:
        receipt_columns = """
               NULL AS json_raw_item_count,
               NULL AS json_quarantined_item_count,
               NULL AS pgn_raw_item_count,
               NULL AS pgn_quarantined_item_count,
               NULL AS receipt_admitted_item_count,
               NULL AS quarantined_source_game_count,
        """
    rows = connection.execute(
        f"""
        SELECT b.*,
               {receipt_columns}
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


def _allowed_zero_quarantine_subset_validated_rows(
    connection: sqlite3.Connection,
    *,
    acquisition_id: str,
    parser_version: str,
    response_kind: str,
) -> tuple[tuple[str, str, str, datetime], ...]:
    try:
        rows = connection.execute(
            "SELECT raw_item_count, admitted_item_count, quarantined_item_count, "
            "parsed_at_utc FROM chesscom_month_standard_subset_parses_v4 "
            "WHERE acquisition_id = ? AND parser_version = ? "
            "AND response_kind = ? LIMIT 2",
            (acquisition_id, parser_version, response_kind),
        ).fetchall()
    except sqlite3.OperationalError as exc:
        if "no such table: chesscom_month_standard_subset_parses_v4" in str(exc):
            return ()
        raise
    if not rows:
        return ()
    if len(rows) != 1:
        raise ChessComInventoryError(
            "strict source subset validation row is inconsistent"
        )
    row = rows[0]
    raw_item_count = row["raw_item_count"]
    admitted_item_count = row["admitted_item_count"]
    quarantined_item_count = row["quarantined_item_count"]
    if (
        type(raw_item_count) is not int
        or type(admitted_item_count) is not int
        or type(quarantined_item_count) is not int
        or raw_item_count < 1
        or admitted_item_count != raw_item_count
        or quarantined_item_count != 0
    ):
        raise ChessComInventoryError(
            "strict source subset validation row is inconsistent"
        )
    detail = (
        f"classified {raw_item_count} Chess.com archive items: "
        f"admitted {admitted_item_count} standard; quarantined "
        "0 nonstandard"
    )
    return (
        (
            "standard_subset_response_validated",
            parser_version,
            detail,
            _parse_canonical_utc(row["parsed_at_utc"], "subset parsed_at_utc"),
        ),
    )


def _verify_observation_from_loaded(
    connection: sqlite3.Connection,
    *,
    request: ChessComRequest,
    accepted_content_types: frozenset[str],
    parser_version: str,
    member: _LoadedRawMember,
    validated_reason_code: str = "strict_chesscom_response_validated",
    validated_detail: str | None = None,
    validated_assessed_at_utc: datetime | None = None,
    allowed_parser_error_versions: tuple[str, ...] = (),
    allowed_validated_rows: tuple[tuple[str, str, str], ...] = (),
    allowed_validated_rows_at: tuple[tuple[str, str, str, datetime], ...] = (),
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
        "ORDER BY disposition, reason_code, classifier_version LIMIT 8",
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
    expected_validated_time = utc_text(
        retrieved_at
        if validated_assessed_at_utc is None
        else validated_assessed_at_utc
    )
    parser_errors = [item for item in actual if item[0] == "parser_error"]
    permitted_parser_errors = {
        (
            "parser_error",
            "strict_chesscom_parser_rejected",
            version,
            "preserved Chess.com response failed strict parsing",
            utc_text(retrieved_at),
        )
        for version in allowed_parser_error_versions
    }
    target_validated = (
        "validated",
        validated_reason_code,
        parser_version,
        validated_detail,
        expected_validated_time,
    )
    permitted_other_validated = {
        ("validated", reason, version, detail, utc_text(retrieved_at))
        for reason, version, detail in allowed_validated_rows
    } | {
        ("validated", reason, version, detail, utc_text(assessed_at))
        for reason, version, detail, assessed_at in allowed_validated_rows_at
    }
    if (
        len(assessments) != 1 + len(validated) + len(parser_errors)
        or expected_candidate not in actual
        or not any(
            item[0] == target_validated[0]
            and item[1] == target_validated[1]
            and item[2] == target_validated[2]
            and item[4] == target_validated[4]
            and (target_validated[3] is None or item[3] == target_validated[3])
            for item in validated
        )
        or not set(validated).issubset(
            {
                item
                for item in validated
                if item[0] == target_validated[0]
                and item[1] == target_validated[1]
                and item[2] == target_validated[2]
                and item[4] == target_validated[4]
                and (target_validated[3] is None or item[3] == target_validated[3])
            }
            | permitted_other_validated
        )
        or not set(parser_errors).issubset(permitted_parser_errors)
    ):
        raise ChessComInventoryError("strict source assessments are inconsistent")
    return row, retrieved_at


def _verify_loaded_bundle(
    connection: sqlite3.Connection,
    row: sqlite3.Row,
    loaded: dict[str, _LoadedRawMember],
    *,
    remaining_game_budget: int,
    require_quarantine_routing: bool,
) -> tuple[
    int,
    datetime,
    datetime,
    _VerifiedBundleQuarantineRouting | None,
]:
    """Reparse retained bytes and exactly reconstruct every strict-v3 row."""

    try:
        contract = resolve_chesscom_bundle_contract(
            json_parser_version=row["json_parser_version"],
            pgn_parser_version=row["pgn_parser_version"],
            trust_contract_version=row["trust_contract_version"],
        )
    except ChessComBundleContractError as exc:
        raise ChessComInventoryError("strict bundle parser contract is unsupported") from exc
    if contract.source_replay_strategy == CHESSCOM_STANDARD_SUBSET_REPLAY_V1:
        return _verify_loaded_standard_subset_bundle(
            connection,
            row,
            loaded,
            remaining_game_budget=remaining_game_budget,
            require_quarantine_routing=require_quarantine_routing,
        )
    if contract.source_replay_strategy != CHESSCOM_LEGACY_FULL_MONTH_REPLAY_V1:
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
    json_subset_validations = _allowed_zero_quarantine_subset_validated_rows(
        connection,
        acquisition_id=json_member.acquisition_id,
        parser_version=CHESSCOM_STANDARD_SUBSET_JSON_PARSER_VERSION,
        response_kind="month_json",
    )
    pgn_subset_validations = _allowed_zero_quarantine_subset_validated_rows(
        connection,
        acquisition_id=pgn_member.acquisition_id,
        parser_version=CHESSCOM_STANDARD_SUBSET_PGN_PARSER_VERSION,
        response_kind="month_pgn",
    )
    json_observation, json_retrieved = _verify_observation_from_loaded(
        connection,
        request=json_request,
        accepted_content_types=CHESSCOM_JSON_CONTENT_TYPES,
        parser_version=CHESSCOM_MONTH_JSON_PARSER_VERSION,
        member=json_member,
        allowed_validated_rows_at=json_subset_validations,
    )
    pgn_observation, pgn_retrieved = _verify_observation_from_loaded(
        connection,
        request=pgn_request,
        accepted_content_types=CHESSCOM_PGN_CONTENT_TYPES,
        parser_version=CHESSCOM_MONTH_PGN_PARSER_VERSION,
        member=pgn_member,
        allowed_validated_rows_at=pgn_subset_validations,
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

    for observation, count, parser_version, retrieved_at in (
        (
            json_observation,
            len(json_parsed.games),
            CHESSCOM_MONTH_JSON_PARSER_VERSION,
            json_retrieved,
        ),
        (
            pgn_observation,
            len(pgn_parsed.games),
            CHESSCOM_MONTH_PGN_PARSER_VERSION,
            pgn_retrieved,
        ),
    ):
        rows = connection.execute(
            "SELECT reason_code, classifier_version, detail, assessed_at_utc "
            "FROM source_observation_assessments_v2 "
            "WHERE acquisition_id = ? AND disposition = 'validated' LIMIT 8",
            (str(observation["acquisition_id"]),),
        ).fetchall()
        strict_rows = [
            item
            for item in rows
            if str(item["reason_code"]) == "strict_chesscom_response_validated"
            and str(item["classifier_version"]) == parser_version
            and str(item["detail"])
            == f"validated {count} Chess.com archive items"
            and str(item["assessed_at_utc"]) == utc_text(retrieved_at)
        ]
        if len(strict_rows) != 1:
            raise ChessComInventoryError(
                "strict source validation item count is inconsistent"
            )
    legacy_parse_times: dict[tuple[str, str], datetime] = {}
    for acquisition_id, parser_version in (
        (str(row["json_acquisition_id"]), CHESSCOM_MONTH_JSON_PARSER_VERSION),
        (str(row["pgn_acquisition_id"]), CHESSCOM_MONTH_PGN_PARSER_VERSION),
    ):
        parse_time_rows = connection.execute(
            "SELECT parsed_at_utc FROM chesscom_parsed_observations_v2 "
            "WHERE acquisition_id = ? AND parser_version = ? LIMIT 2",
            (acquisition_id, parser_version),
        ).fetchall()
        if len(parse_time_rows) != 1:
            raise ChessComInventoryError(
                "legacy parse chronology receipt is incomplete"
            )
        legacy_parse_times[(acquisition_id, parser_version)] = (
            _parse_canonical_utc(
                parse_time_rows[0]["parsed_at_utc"], "legacy parsed_at_utc"
            )
        )
    json_parsed_at = legacy_parse_times[
        (str(row["json_acquisition_id"]), CHESSCOM_MONTH_JSON_PARSER_VERSION)
    ]
    pgn_parsed_at = legacy_parse_times[
        (str(row["pgn_acquisition_id"]), CHESSCOM_MONTH_PGN_PARSER_VERSION)
    ]
    if json_parsed_at != json_retrieved or pgn_parsed_at != pgn_retrieved:
        raise ChessComInventoryError(
            "legacy parse chronology differs from its exact retrieval clock"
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
        parsed_at_utc=json_parsed_at,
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
        parsed_at_utc=pgn_parsed_at,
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
    return (
        item_count,
        json_retrieved,
        pgn_retrieved,
        _VerifiedBundleQuarantineRouting(
            json_parsed_at_utc=json_parsed_at,
            pgn_parsed_at_utc=pgn_parsed_at,
            json_admitted_members=tuple(
                (record_number, game.source_game_id)
                for record_number, game in enumerate(json_parsed.games, start=1)
            ),
            pgn_admitted_members=tuple(
                (record_number, game.source_game_id)
                for record_number, game in enumerate(pgn_parsed.games, start=1)
            ),
            json_quarantines=(),
            pgn_quarantines=(),
        ) if require_quarantine_routing else None,
    )


def _verify_subset_parse_receipt(
    connection: sqlite3.Connection,
    *,
    acquisition_id: str,
    parser_version: str,
    response_kind: str,
    parsed: ChessComMonthlyJsonStandardSubset | ChessComMonthlyPgnStandardSubset,
    parsed_at_utc: datetime,
) -> None:
    for table in (
        "chesscom_month_standard_subset_parses_v4",
        "chesscom_month_standard_subset_quarantines_v4",
    ):
        for column in (
            "acquisition_id",
            "parser_version",
        ):
            _require_max_blob_length(
                connection,
                table=table,
                column=column,
                where="acquisition_id = ? AND parser_version = ?",
                parameters=(acquisition_id, parser_version),
                maximum=_MAX_SMALL_CELL_BYTES,
            )
    summary = connection.execute(
        "SELECT * FROM chesscom_month_standard_subset_parses_v4 "
        "WHERE acquisition_id = ? AND parser_version = ? LIMIT 2",
        (acquisition_id, parser_version),
    ).fetchall()
    expected_summary = {
        "acquisition_id": acquisition_id,
        "parser_version": parser_version,
        "response_kind": response_kind,
        "username": parsed.username,
        "year": parsed.year,
        "month": parsed.month,
        "raw_item_count": parsed.raw_item_count,
        "admitted_item_count": len(parsed.games),
        "quarantined_item_count": len(parsed.quarantined_games),
        "parsed_at_utc": utc_text(parsed_at_utc),
    }
    if (
        len(summary) != 1
        or {key: summary[0][key] for key in summary[0].keys()} != expected_summary
    ):
        raise ChessComInventoryError("subset parse summary differs from exact raw replay")
    rows = connection.execute(
        "SELECT * FROM chesscom_month_standard_subset_quarantines_v4 "
        "WHERE acquisition_id = ? AND parser_version = ? ORDER BY record_number",
        (acquisition_id, parser_version),
    ).fetchall()
    expected_rows = [
        {
            "acquisition_id": acquisition_id,
            "parser_version": parser_version,
            "response_kind": response_kind,
            "record_number": item.record_number,
            "source_game_id": item.source_game_id,
            "canonical_game_url": item.canonical_game_url,
            "reason_code": item.reason_code,
            "variant_detail": item.variant_detail,
            "raw_record_hash": item.raw_record_hash,
        }
        for item in parsed.quarantined_games
    ]
    actual_rows = [
        {key: row[key] for key in row.keys()}
        for row in rows
    ]
    if actual_rows != expected_rows:
        raise ChessComInventoryError("subset quarantine rows differ from exact raw replay")


def _verify_standard_subset_bundle_assessments(
    connection: sqlite3.Connection,
    *,
    bundle_id: str,
    admitted_count: int,
    quarantined_count: int,
    created_at_utc: str,
) -> None:
    rows = connection.execute(
        "SELECT disposition, reason_code, assessor_version, detail, assessed_at_utc "
        "FROM chesscom_month_bundle_assessments_v3 WHERE bundle_id = ? "
        "ORDER BY disposition, reason_code, assessor_version LIMIT 4",
        (bundle_id,),
    ).fetchall()
    expected = {
        (
            "candidate",
            "standard_subset_members_and_quarantine_available",
            STANDARD_SUBSET_BUNDLE_CONTRACT.assessor_version,
            "paired standard-subset members await exact agreement",
            created_at_utc,
        ),
        (
            "validated",
            "exact_standard_subset_with_typed_quarantine",
            STANDARD_SUBSET_BUNDLE_CONTRACT.assessor_version,
            (
                f"admitted {admitted_count} exact standard games; "
                f"quarantined {quarantined_count} source game identities"
            ),
            created_at_utc,
        ),
    }
    actual = {
        tuple(str(row[column]) for column in row.keys())
        for row in rows
    }
    if len(rows) != 2 or actual != expected:
        raise ChessComInventoryError("subset bundle assessments are inconsistent")


def _verify_loaded_standard_subset_bundle(
    connection: sqlite3.Connection,
    row: sqlite3.Row,
    loaded: dict[str, _LoadedRawMember],
    *,
    remaining_game_budget: int,
    require_quarantine_routing: bool,
) -> tuple[
    int,
    datetime,
    datetime,
    _VerifiedBundleQuarantineRouting | None,
]:
    username = str(row["username"])
    year = row["year"]
    month = row["month"]
    if type(year) is not int or type(month) is not int:
        raise ChessComInventoryError("subset bundle month identity is invalid")
    json_request = ChessComRequest.month_json(username, year, month)
    pgn_request = ChessComRequest.month_pgn(username, year, month)
    try:
        json_member = loaded[str(row["json_acquisition_id"])]
        pgn_member = loaded[str(row["pgn_acquisition_id"])]
    except KeyError:
        raise ChessComInventoryError("subset raw bundle member is missing") from None
    if json_member.source_kind != "json" or pgn_member.source_kind != "pgn":
        raise ChessComInventoryError("subset raw bundle member kind is inconsistent")
    try:
        json_replay = _parse_chesscom_month_json_standard_subset_with_routing(
            json_member.body, request_contract=json_request
        )
        if require_quarantine_routing:
            pgn_replay = _parse_chesscom_month_pgn_standard_subset_with_routing(
                pgn_member.body,
                request_contract=pgn_request,
            )
        else:
            pgn_replay = _parse_chesscom_month_pgn_standard_subset_core(
                pgn_member.body,
                request_contract=pgn_request,
                project_quarantine_routing=False,
            )
        json_parsed = json_replay.parsed
        pgn_parsed = pgn_replay.parsed
    except Exception as exc:
        raise ChessComInventoryError(
            "subset raw Chess.com members do not parse under pinned parsers"
        ) from exc
    json_detail = (
        f"classified {json_parsed.raw_item_count} Chess.com archive items: "
        f"admitted {len(json_parsed.games)} standard; quarantined "
        f"{len(json_parsed.quarantined_games)} nonstandard"
    )
    pgn_detail = (
        f"classified {pgn_parsed.raw_item_count} Chess.com archive items: "
        f"admitted {len(pgn_parsed.games)} standard; quarantined "
        f"{len(pgn_parsed.quarantined_games)} nonstandard"
    )
    subset_parse_times: dict[tuple[str, str], datetime] = {}
    for acquisition_id, parser_version in (
        (str(row["json_acquisition_id"]), CHESSCOM_STANDARD_SUBSET_JSON_PARSER_VERSION),
        (str(row["pgn_acquisition_id"]), CHESSCOM_STANDARD_SUBSET_PGN_PARSER_VERSION),
    ):
        parse_time_rows = connection.execute(
            "SELECT parsed_at_utc FROM chesscom_month_standard_subset_parses_v4 "
            "WHERE acquisition_id = ? AND parser_version = ? LIMIT 2",
            (acquisition_id, parser_version),
        ).fetchall()
        if len(parse_time_rows) != 1:
            raise ChessComInventoryError("subset parse chronology receipt is incomplete")
        subset_parse_times[(acquisition_id, parser_version)] = _parse_canonical_utc(
            parse_time_rows[0]["parsed_at_utc"], "subset parsed_at_utc"
        )
    json_parsed_at = subset_parse_times[
        (str(row["json_acquisition_id"]), CHESSCOM_STANDARD_SUBSET_JSON_PARSER_VERSION)
    ]
    pgn_parsed_at = subset_parse_times[
        (str(row["pgn_acquisition_id"]), CHESSCOM_STANDARD_SUBSET_PGN_PARSER_VERSION)
    ]
    json_observation, json_retrieved = _verify_observation_from_loaded(
        connection,
        request=json_request,
        accepted_content_types=CHESSCOM_JSON_CONTENT_TYPES,
        parser_version=CHESSCOM_STANDARD_SUBSET_JSON_PARSER_VERSION,
        member=json_member,
        validated_reason_code="standard_subset_response_validated",
        validated_detail=json_detail,
        validated_assessed_at_utc=json_parsed_at,
        allowed_parser_error_versions=(CHESSCOM_MONTH_JSON_PARSER_VERSION,),
        allowed_validated_rows=(
            (
                "strict_chesscom_response_validated",
                CHESSCOM_MONTH_JSON_PARSER_VERSION,
                f"validated {json_parsed.raw_item_count} Chess.com archive items",
            ),
        ),
    )
    pgn_observation, pgn_retrieved = _verify_observation_from_loaded(
        connection,
        request=pgn_request,
        accepted_content_types=CHESSCOM_PGN_CONTENT_TYPES,
        parser_version=CHESSCOM_STANDARD_SUBSET_PGN_PARSER_VERSION,
        member=pgn_member,
        validated_reason_code="standard_subset_response_validated",
        validated_detail=pgn_detail,
        validated_assessed_at_utc=pgn_parsed_at,
        allowed_validated_rows=(
            (
                "strict_chesscom_response_validated",
                CHESSCOM_MONTH_PGN_PARSER_VERSION,
                f"validated {pgn_parsed.raw_item_count} Chess.com archive items",
            ),
        ),
    )
    if json_parsed_at < json_retrieved or pgn_parsed_at < pgn_retrieved:
        raise ChessComInventoryError("subset parse predates its preserved source")
    json_ids = {game.source_game_id for game in json_parsed.games}
    pgn_ids = {game.source_game_id for game in pgn_parsed.games}
    if json_ids != pgn_ids or not json_ids:
        raise ChessComInventoryError("subset standard game identity sets differ")
    item_count = len(json_ids)
    if item_count > remaining_game_budget or row["item_count"] != item_count:
        raise ChessComInventoryError("subset bundle game count is inconsistent")
    _verify_parsed_summary(
        connection,
        acquisition_id=str(json_observation["acquisition_id"]),
        parser_version=CHESSCOM_STANDARD_SUBSET_JSON_PARSER_VERSION,
        response_kind="month_json",
        username=json_parsed.username,
        year=json_parsed.year,
        month=json_parsed.month,
        item_count=item_count,
        parsed_at_utc=json_parsed_at,
    )
    _verify_parsed_summary(
        connection,
        acquisition_id=str(pgn_observation["acquisition_id"]),
        parser_version=CHESSCOM_STANDARD_SUBSET_PGN_PARSER_VERSION,
        response_kind="month_pgn",
        username=pgn_parsed.username,
        year=pgn_parsed.year,
        month=pgn_parsed.month,
        item_count=item_count,
        parsed_at_utc=pgn_parsed_at,
    )
    _verify_subset_parse_receipt(
        connection,
        acquisition_id=str(json_observation["acquisition_id"]),
        parser_version=CHESSCOM_STANDARD_SUBSET_JSON_PARSER_VERSION,
        response_kind="month_json",
        parsed=json_parsed,
        parsed_at_utc=json_parsed_at,
    )
    _verify_subset_parse_receipt(
        connection,
        acquisition_id=str(pgn_observation["acquisition_id"]),
        parser_version=CHESSCOM_STANDARD_SUBSET_PGN_PARSER_VERSION,
        response_kind="month_pgn",
        parsed=pgn_parsed,
        parsed_at_utc=pgn_parsed_at,
    )
    json_columns = (
        "acquisition_id", "parser_version", "source_game_id", "username",
        "year", "month", "canonical_game_url", "source_uuid", "end_time_utc",
        "rated", "rules", "time_class", "time_control", "white_username",
        "white_rating", "white_result", "black_username", "black_rating",
        "black_result", "pgn_result", "pgn_text", "moves_text", "normalized_hash",
    )
    pgn_columns = (
        "acquisition_id", "parser_version", "source_game_id", "username",
        "year", "month", "canonical_game_url", "white_username", "black_username",
        "pgn_result", "pgn_text", "moves_text", "normalized_hash",
    )
    json_rows = [
        dict(zip(json_columns, _json_game_row(str(json_observation["acquisition_id"]), json_parsed, game), strict=True))
        for game in json_parsed.games
    ]
    pgn_rows = [
        dict(zip(pgn_columns, _pgn_game_row(str(pgn_observation["acquisition_id"]), pgn_parsed, game), strict=True))
        for game in pgn_parsed.games
    ]
    _verify_normalized_rows(
        connection,
        table="chesscom_month_json_games_v2",
        acquisition_id=str(json_observation["acquisition_id"]),
        parser_version=CHESSCOM_STANDARD_SUBSET_JSON_PARSER_VERSION,
        expected_rows=json_rows,
        cell_bounds=(
            *tuple((column, _MAX_SMALL_CELL_BYTES) for column in json_columns if column not in {"pgn_text", "moves_text"}),
            ("pgn_text", MAX_PGN_GAME_BYTES),
            ("moves_text", MAX_PGN_GAME_BYTES),
        ),
    )
    _verify_normalized_rows(
        connection,
        table="chesscom_month_pgn_games_v2",
        acquisition_id=str(pgn_observation["acquisition_id"]),
        parser_version=CHESSCOM_STANDARD_SUBSET_PGN_PARSER_VERSION,
        expected_rows=pgn_rows,
        cell_bounds=(
            *tuple((column, _MAX_SMALL_CELL_BYTES) for column in pgn_columns if column not in {"pgn_text", "moves_text"}),
            ("pgn_text", MAX_PGN_GAME_BYTES),
            ("moves_text", MAX_PGN_GAME_BYTES),
        ),
    )
    identity = {
        "json_acquisition_id": str(row["json_acquisition_id"]),
        "json_parser_version": CHESSCOM_STANDARD_SUBSET_JSON_PARSER_VERSION,
        "month": month,
        "pgn_acquisition_id": str(row["pgn_acquisition_id"]),
        "pgn_parser_version": CHESSCOM_STANDARD_SUBSET_PGN_PARSER_VERSION,
        "username": username,
        "year": year,
        "trust_contract_version": CHESSCOM_STANDARD_SUBSET_CONTRACT_VERSION,
    }
    bundle_id = semantic_id("chesscom-month-bundle-v2", identity)
    created_at_text = _bounded_text(row["created_at_utc"], "created_at_utc")
    created_at = _parse_canonical_utc(created_at_text, "created_at_utc")
    if bundle_id != row["bundle_id"] or created_at < max(
        json_parsed_at, pgn_parsed_at
    ):
        raise ChessComInventoryError("subset bundle identity is inconsistent")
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
        for game in json_parsed.games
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
        for game in pgn_parsed.games
    }
    expected_bundle_games: list[dict[str, object]] = []
    for source_game_id in sorted(json_contracts):
        json_contract = json_contracts[source_game_id]
        pgn_contract = pgn_contracts[source_game_id]
        if (
            json_contract[:5] != pgn_contract[:5]
            or json_contract[5] != "chess"
            or json_contract[6] == "nonstandard"
            or pgn_contract[5] == "nonstandard"
        ):
            raise ChessComInventoryError("subset raw standard contracts are divergent")
        expected_bundle_games.append(
            {
                "bundle_id": bundle_id,
                "source_game_id": source_game_id,
                "json_mainline_hash": json_contract[4],
                "pgn_mainline_hash": pgn_contract[4],
                "json_rules": json_contract[5],
                "json_variant_semantics": json_contract[6],
                "pgn_variant_semantics": pgn_contract[5],
            }
        )
    _verify_bundle_game_rows(
        connection, bundle_id=bundle_id, expected_rows=expected_bundle_games
    )
    quarantined_ids = {
        item.source_game_id for item in json_parsed.quarantined_games
    } | {item.source_game_id for item in pgn_parsed.quarantined_games}
    receipt_rows = connection.execute(
        "SELECT * FROM chesscom_month_standard_subset_bundle_receipts_v4 "
        "WHERE bundle_id = ? LIMIT 2",
        (bundle_id,),
    ).fetchall()
    expected_receipt = {
        "bundle_id": bundle_id,
        "json_raw_item_count": json_parsed.raw_item_count,
        "json_quarantined_item_count": len(json_parsed.quarantined_games),
        "pgn_raw_item_count": pgn_parsed.raw_item_count,
        "pgn_quarantined_item_count": len(pgn_parsed.quarantined_games),
        "admitted_item_count": item_count,
        "quarantined_source_game_count": len(quarantined_ids),
    }
    if (
        len(receipt_rows) != 1
        or {key: receipt_rows[0][key] for key in receipt_rows[0].keys()}
        != expected_receipt
    ):
        raise ChessComInventoryError("subset bundle receipt differs from raw replay")
    _verify_standard_subset_bundle_assessments(
        connection,
        bundle_id=bundle_id,
        admitted_count=item_count,
        quarantined_count=len(quarantined_ids),
        created_at_utc=created_at_text,
    )
    return (
        item_count,
        json_retrieved,
        pgn_retrieved,
        _VerifiedBundleQuarantineRouting(
            json_parsed_at_utc=json_parsed_at,
            pgn_parsed_at_utc=pgn_parsed_at,
            json_admitted_members=tuple(
                zip(
                    json_parsed.game_record_numbers,
                    (game.source_game_id for game in json_parsed.games),
                    strict=True,
                )
            ),
            pgn_admitted_members=tuple(
                zip(
                    pgn_parsed.game_record_numbers,
                    (game.source_game_id for game in pgn_parsed.games),
                    strict=True,
                )
            ),
            json_quarantines=json_replay.quarantine_routing_facts,
            pgn_quarantines=pgn_replay.quarantine_routing_facts,
        ) if require_quarantine_routing else None,
    )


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
    has_subset_bundles = connection.execute(
        "SELECT 1 FROM chesscom_month_bundles_v3 WHERE "
        "json_parser_version = ? OR pgn_parser_version = ? OR "
        "trust_contract_version = ? LIMIT 1",
        (
            CHESSCOM_STANDARD_SUBSET_JSON_PARSER_VERSION,
            CHESSCOM_STANDARD_SUBSET_PGN_PARSER_VERSION,
            CHESSCOM_STANDARD_SUBSET_CONTRACT_VERSION,
        ),
    ).fetchone() is not None
    if has_subset_bundles:
        subset_tables = {
            "chesscom_month_standard_subset_parses_v4",
            "chesscom_month_standard_subset_quarantines_v4",
            "chesscom_month_standard_subset_bundle_receipts_v4",
        }
        if not subset_tables.issubset(tables):
            raise ChessComInventoryError("database has an incomplete subset schema")
        subset_migration = connection.execute(
            "SELECT 1 FROM schema_migrations WHERE migration_id = ?",
            (CHESSCOM_STANDARD_SUBSET_MIGRATION_ID,),
        ).fetchone()
        if subset_migration is None:
            raise ChessComInventoryError("database has no subset quarantine migration")


def _read_trusted_chesscom_bundle_inventory_replay(
    database_path: Path,
    *,
    username: str,
    year: int | None,
    month: int | None,
    max_bundles: int,
    exact_bundle_id: str | None,
) -> tuple[
    TrustedChessComBundleInventory,
    tuple[_TrustedChessComBundleQuarantineRouting, ...],
]:
    """Shared retained-byte replay for public inventory and private routing."""
    try:
        canonical_username = ChessComRequest.archives(username).canonical_username
    except (DomainValidationError, TypeError) as exc:
        raise ChessComInventoryError("username is invalid") from exc
    _validate_year_month(year, month)
    if exact_bundle_id is not None:
        exact_bundle_id = _require_identity(
            exact_bundle_id, _BUNDLE_ID_RE, "bundle_id"
        )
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
                exact_bundle_id=exact_bundle_id,
            )
            if exact_bundle_id is not None and len(candidate_headers) != 1:
                raise ChessComInventoryError(
                    "exact bundle_id did not resolve one validated source bundle"
                )
            selected_headers = (
                candidate_headers
                if exact_bundle_id is not None
                else candidate_headers[: max_bundles + 1]
            )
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
                routing_by_bundle: dict[
                    str, _TrustedChessComBundleQuarantineRouting
                ] = {}
                total_games = 0
                total_quarantine_routing_facts = 0
                for row, (created, expected_json_time, expected_pgn_time) in zip(
                    rows, timestamps, strict=True
                ):
                    (
                        actual_game_count,
                        json_retrieved,
                        pgn_retrieved,
                        verified_routing,
                    ) = _verify_loaded_bundle(
                        connection,
                        row,
                        loaded,
                        remaining_game_budget=(
                            MAX_CHESSCOM_INVENTORY_TOTAL_GAMES - total_games
                        ),
                        require_quarantine_routing=(exact_bundle_id is not None),
                    )
                    if (
                        json_retrieved != expected_json_time
                        or pgn_retrieved != expected_pgn_time
                    ):
                        raise ChessComInventoryError(
                            "source retrieval chronology changed inside one snapshot"
                        )
                    if verified_routing is not None:
                        total_quarantine_routing_facts += len(
                            verified_routing.json_quarantines
                        ) + len(verified_routing.pgn_quarantines)
                        if (
                            total_quarantine_routing_facts
                            > _MAX_CHESSCOM_INVENTORY_TOTAL_QUARANTINE_ROUTING_FACTS
                        ):
                            raise ChessComInventoryError(
                                "inventory quarantine routing facts exceed their aggregate bound"
                            )
                    total_games += actual_game_count
                    trusted = TrustedChessComMonthBundle(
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
                        trust_contract_version=str(row["trust_contract_version"]),
                        source_classifier_version=CHESSCOM_CLASSIFIER_VERSION,
                        assessor_version=resolve_chesscom_bundle_contract(
                            json_parser_version=str(row["json_parser_version"]),
                            pgn_parser_version=str(row["pgn_parser_version"]),
                            trust_contract_version=str(row["trust_contract_version"]),
                        ).assessor_version,
                        created_at_utc=created,
                        json_retrieved_at_utc=json_retrieved,
                        pgn_retrieved_at_utc=pgn_retrieved,
                        game_count=actual_game_count,
                        bundle_dispositions=_EXACT_DISPOSITIONS,
                        json_dispositions=_EXACT_DISPOSITIONS,
                        pgn_dispositions=_EXACT_DISPOSITIONS,
                        json_raw_game_count=row["json_raw_item_count"],
                        pgn_raw_game_count=row["pgn_raw_item_count"],
                        json_quarantined_game_count=row[
                            "json_quarantined_item_count"
                        ],
                        pgn_quarantined_game_count=row[
                            "pgn_quarantined_item_count"
                        ],
                        quarantined_source_game_count=row[
                            "quarantined_source_game_count"
                        ],
                    )
                    verified.append(trusted)
                    if verified_routing is not None:
                        routing_by_bundle[trusted.bundle_id] = (
                            _TrustedChessComBundleQuarantineRouting(
                                trusted_bundle=trusted,
                                json_parsed_at_utc=(
                                    verified_routing.json_parsed_at_utc
                                ),
                                pgn_parsed_at_utc=(
                                    verified_routing.pgn_parsed_at_utc
                                ),
                                json_admitted_members=(
                                    verified_routing.json_admitted_members
                                ),
                                pgn_admitted_members=(
                                    verified_routing.pgn_admitted_members
                                ),
                                json_quarantines=(
                                    verified_routing.json_quarantines
                                ),
                                pgn_quarantines=(
                                    verified_routing.pgn_quarantines
                                ),
                            )
                        )

            truncated = exact_bundle_id is None and len(verified) > max_bundles
            retained = tuple(verified[:max_bundles])
            inventory = TrustedChessComBundleInventory(
                username=canonical_username,
                year=year,
                month=month,
                max_bundles=max_bundles,
                truncated=truncated,
                bundles=retained,
            )
            return inventory, tuple(
                routing_by_bundle[item.bundle_id]
                for item in retained
                if item.bundle_id in routing_by_bundle
            )
    except ChessComInventoryError:
        raise
    except (PerformanceReplayError, sqlite3.Error, OSError, TypeError, ValueError):
        raise ChessComInventoryError(
            "trusted Chess.com bundle inventory verification failed"
        ) from None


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

    inventory, _ = _read_trusted_chesscom_bundle_inventory_replay(
        database_path,
        username=username,
        year=year,
        month=month,
        max_bundles=max_bundles,
        exact_bundle_id=None,
    )
    return inventory


def _read_trusted_chesscom_bundle_quarantine_routing(
    database_path: Path,
    *,
    username: str,
    bundle_id: str,
) -> _TrustedChessComBundleQuarantineRoutingReplay:
    """Replay one exact retained bundle and its private quarantine routing facts."""

    inventory, routings = _read_trusted_chesscom_bundle_inventory_replay(
        database_path,
        username=username,
        year=None,
        month=None,
        max_bundles=1,
        exact_bundle_id=bundle_id,
    )
    if (
        inventory.truncated
        or len(inventory.bundles) != 1
        or inventory.bundles[0].bundle_id != bundle_id
        or len(routings) != 1
        or routings[0].trusted_bundle != inventory.bundles[0]
    ):
        raise ChessComInventoryError(
            "exact bundle has no complete standard-subset quarantine routing replay"
        )
    return _TrustedChessComBundleQuarantineRoutingReplay(
        inventory=inventory,
        routing=routings[0],
    )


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
