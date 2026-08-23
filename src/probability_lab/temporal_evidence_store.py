"""Canonical SQLite materialization for authenticated temporal chess evidence.

The store is a derived, immutable snapshot.  Its source of authority remains a
freshly replayed :class:`CohortTemporalSourceAdapter`; the SQLite file is never
accepted as origin evidence on its own.  Dry run builds and verifies canonical
bytes in memory.  Explicit publication creates or exactly reuses one direct,
single-link, mode-0600 file in a pinned private directory.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import re
import secrets
import sqlite3
import stat
from typing import Callable, Final, Iterable, Iterator

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.cohort import load_cohort_manifest
from probability_lab.cohort_temporal_source_adapter import (
    COHORT_TEMPORAL_SOURCE_ADAPTER_VERSION,
    DEFAULT_TEMPORAL_SOURCE_ADAPTER_POLICY,
    CohortTemporalSourceAdapter,
    CohortTemporalSourceAdapterError,
    TemporalAcquisitionLineageBinding,
    TemporalBoundDecision,
    TemporalCanonicalGameBinding,
    _build_cohort_temporal_source_adapter,
)
from probability_lab.domain import DomainValidationError, utc_text


TEMPORAL_EVIDENCE_STORE_POLICY_VERSION: Final = (
    "chess-temporal-evidence-store-policy-v1"
)
TEMPORAL_EVIDENCE_STORE_VERSION: Final = "chess-temporal-evidence-store-v1"
TEMPORAL_EVIDENCE_STORE_PLAN_VERSION: Final = (
    "chess-temporal-evidence-store-plan-v1"
)
COHORT_TEMPORAL_EVIDENCE_STORE_RESULT_VERSION: Final = (
    "chess-cohort-temporal-evidence-store-result-v1"
)
TEMPORAL_EVIDENCE_STORE_ROW_VERSION: Final = (
    "chess-temporal-evidence-store-row-v1"
)

MAX_TEMPORAL_STORE_LINEAGES: Final = 4_000
MAX_TEMPORAL_STORE_GAMES: Final = 4_000
MAX_TEMPORAL_STORE_DECISIONS: Final = 100_000
MAX_TEMPORAL_STORE_BYTES: Final = 256 * 1024 * 1024
MIN_TEMPORAL_STORE_BYTES: Final = 64 * 1024
TEMPORAL_STORE_PAGE_SIZE: Final = 4_096
TEMPORAL_STORE_APPLICATION_ID: Final = 0x54455331  # TES1
TEMPORAL_STORE_USER_VERSION: Final = 1
MAX_STORE_CELL_BYTES: Final = 64 * 1024

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*:[0-9a-f]{64}$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_FILE_RE = re.compile(r"^temporal-[0-9a-f]{64}\.sqlite3$")
_SQLITE_LIBRARY_VERSION: Final = sqlite3.sqlite_version


class TemporalEvidenceStoreError(DomainValidationError):
    """The temporal SQLite snapshot cannot be trusted or materialized."""


def _integer(value: object, label: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise TemporalEvidenceStoreError(
            f"{label} must be an integer from {minimum} to {maximum}"
        )
    return value


def _text(value: object, label: str, *, maximum: int = MAX_STORE_CELL_BYTES) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or "\x00" in value
        or len(value.encode("utf-8")) > maximum
    ):
        raise TemporalEvidenceStoreError(f"{label} must be bounded canonical text")
    return value


def _identifier(value: object, label: str, *, prefix: str | None = None) -> str:
    result = _text(value, label, maximum=1_024)
    if _ID_RE.fullmatch(result) is None or (
        prefix is not None and not result.startswith(prefix + ":")
    ):
        raise TemporalEvidenceStoreError(f"{label} is malformed")
    return result


def _sha(value: object, label: str) -> str:
    result = _text(value, label, maximum=64)
    if _SHA_RE.fullmatch(result) is None:
        raise TemporalEvidenceStoreError(f"{label} is malformed")
    return result


_BASE_SCHEMA = r"""
CREATE TABLE temporal_store_meta_v1 (
    singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
    store_version TEXT NOT NULL,
    schema_sha256 TEXT NOT NULL,
    schema_object_sha256 TEXT NOT NULL,
    sqlite_library_version TEXT NOT NULL,
    store_policy_id TEXT NOT NULL,
    store_id TEXT NOT NULL UNIQUE,
    adapter_id TEXT NOT NULL UNIQUE,
    adapter_policy_id TEXT NOT NULL,
    manifest_id TEXT NOT NULL,
    source_inventory_id TEXT NOT NULL,
    coverage_id TEXT NOT NULL,
    lineage_count INTEGER NOT NULL CHECK(lineage_count BETWEEN 1 AND 4000),
    game_count INTEGER NOT NULL CHECK(game_count BETWEEN 1 AND 4000),
    decision_count INTEGER NOT NULL CHECK(decision_count BETWEEN 2 AND 100000),
    content_hash TEXT NOT NULL
) STRICT;

CREATE TABLE temporal_games_v1 (
    source_game_id TEXT PRIMARY KEY,
    game_binding_id TEXT NOT NULL UNIQUE,
    canonical_game_url TEXT NOT NULL,
    event_start_utc TEXT NOT NULL,
    game_end_utc TEXT NOT NULL,
    start_time_source TEXT NOT NULL,
    white_player_id TEXT NOT NULL,
    black_player_id TEXT NOT NULL,
    rules TEXT NOT NULL CHECK(rules = 'chess'),
    time_class TEXT NOT NULL,
    time_control TEXT NOT NULL,
    normalized_control_id TEXT NOT NULL,
    decision_count INTEGER NOT NULL CHECK(decision_count BETWEEN 2 AND 700),
    last_ply INTEGER NOT NULL CHECK(last_ply = decision_count),
    decision_projection_sha256 TEXT NOT NULL,
    earliest_source_temporal_available_at_utc TEXT NOT NULL,
    earliest_authenticated_temporal_available_at_utc TEXT NOT NULL,
    earliest_move_evidence_available_at_utc TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    CHECK(white_player_id <> black_player_id),
    CHECK(event_start_utc < game_end_utc)
) STRICT;

CREATE TABLE temporal_lineages_v1 (
    binding_id TEXT PRIMARY KEY,
    manifest_id TEXT NOT NULL,
    candidate_acquisition_lineage_id TEXT NOT NULL UNIQUE,
    cohort_player_id TEXT NOT NULL,
    source_year INTEGER NOT NULL CHECK(source_year BETWEEN 2007 AND 9999),
    source_month INTEGER NOT NULL CHECK(source_month BETWEEN 1 AND 12),
    source_game_id TEXT NOT NULL REFERENCES temporal_games_v1(source_game_id),
    source_bundle_id TEXT NOT NULL,
    json_acquisition_id TEXT NOT NULL,
    pgn_acquisition_id TEXT NOT NULL,
    json_content_sha256 TEXT NOT NULL,
    pgn_content_sha256 TEXT NOT NULL,
    json_parser_version TEXT NOT NULL,
    pgn_parser_version TEXT NOT NULL,
    source_game_fingerprint TEXT NOT NULL,
    temporal_source_game_id TEXT NOT NULL,
    temporal_game_evidence_id TEXT NOT NULL,
    move_evidence_id TEXT NOT NULL,
    event_start_utc TEXT NOT NULL,
    game_end_utc TEXT NOT NULL,
    json_retrieved_at_utc TEXT NOT NULL,
    pgn_retrieved_at_utc TEXT NOT NULL,
    bundle_recorded_at_utc TEXT NOT NULL,
    source_temporal_available_at_utc TEXT NOT NULL,
    authenticated_temporal_available_at_utc TEXT NOT NULL,
    move_evidence_available_at_utc TEXT NOT NULL,
    contract_version TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    CHECK(json_acquisition_id <> pgn_acquisition_id),
    CHECK(event_start_utc < game_end_utc)
) STRICT;

CREATE TABLE temporal_decisions_v1 (
    source_game_id TEXT NOT NULL REFERENCES temporal_games_v1(source_game_id),
    ply INTEGER NOT NULL CHECK(ply BETWEEN 1 AND 700),
    decision_id TEXT NOT NULL UNIQUE,
    move_number INTEGER NOT NULL CHECK(move_number = (ply + 1) / 2),
    player_color TEXT NOT NULL CHECK(player_color IN ('white', 'black')),
    player_id TEXT NOT NULL,
    opponent_id TEXT NOT NULL,
    played_move_uci TEXT NOT NULL,
    played_move_san TEXT NOT NULL,
    decision_replay_state_id TEXT NOT NULL,
    position_phase TEXT NOT NULL CHECK(position_phase IN ('opening', 'middlegame', 'endgame')),
    position_phase_rule TEXT NOT NULL,
    legal_move_count INTEGER NOT NULL CHECK(legal_move_count BETWEEN 1 AND 218),
    forcedness_status TEXT NOT NULL CHECK(
        forcedness_status IN ('forced-single-legal-move', 'nonforced')
    ),
    decision_start_clock_ms INTEGER,
    clock_remaining_after_move_ms INTEGER,
    clock_resolution_ms INTEGER,
    elapsed_move_ms INTEGER,
    elapsed_status TEXT NOT NULL,
    explicit_elapsed_resolution_ms INTEGER,
    previous_clock_source TEXT NOT NULL CHECK(
        previous_clock_source IN ('time_control_initial', 'previous_observation', 'unavailable')
    ),
    increment_ms INTEGER NOT NULL CHECK(increment_ms BETWEEN 0 AND 604800000),
    stage_addition_ms INTEGER NOT NULL CHECK(stage_addition_ms BETWEEN 0 AND 604800000),
    clock_consistency TEXT NOT NULL CHECK(
        clock_consistency IN (
            'not_applicable', 'not_comparable',
            'consistent_within_resolution', 'different_server_semantics'
        )
    ),
    availability_status TEXT NOT NULL CHECK(
        availability_status = 'bound-by-authenticated-lineages'
    ),
    move_evidence_status TEXT NOT NULL CHECK(
        move_evidence_status = 'identity-bound-values-not-projected'
    ),
    clock_semantics TEXT NOT NULL CHECK(
        clock_semantics = 'server-accounted-not-cognitive-time'
    ),
    contract_version TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    PRIMARY KEY(source_game_id, ply),
    CHECK(player_id <> opponent_id),
    CHECK((ply % 2 = 1 AND player_color = 'white') OR (ply % 2 = 0 AND player_color = 'black')),
    CHECK((legal_move_count = 1 AND forcedness_status = 'forced-single-legal-move')
       OR (legal_move_count > 1 AND forcedness_status = 'nonforced')),
    CHECK(decision_start_clock_ms IS NULL OR decision_start_clock_ms >= 0),
    CHECK(clock_remaining_after_move_ms IS NULL OR clock_remaining_after_move_ms >= 0),
    CHECK(clock_resolution_ms IS NULL OR clock_resolution_ms >= 0),
    CHECK(elapsed_move_ms IS NULL OR elapsed_move_ms >= 0),
    CHECK(explicit_elapsed_resolution_ms IS NULL OR explicit_elapsed_resolution_ms >= 0)
) STRICT;

CREATE TABLE temporal_decision_lineages_v1 (
    source_game_id TEXT NOT NULL,
    ply INTEGER NOT NULL,
    lineage_binding_id TEXT NOT NULL REFERENCES temporal_lineages_v1(binding_id),
    move_evidence_id TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    PRIMARY KEY(source_game_id, ply, lineage_binding_id),
    FOREIGN KEY(source_game_id, ply)
        REFERENCES temporal_decisions_v1(source_game_id, ply)
) STRICT;

CREATE INDEX temporal_games_control_v1
ON temporal_games_v1(normalized_control_id, event_start_utc, source_game_id);
CREATE INDEX temporal_games_pair_v1
ON temporal_games_v1(white_player_id, black_player_id, event_start_utc);
CREATE INDEX temporal_lineages_month_v1
ON temporal_lineages_v1(cohort_player_id, source_year, source_month, source_game_id);
CREATE INDEX temporal_decisions_player_v1
ON temporal_decisions_v1(player_id, position_phase, elapsed_status, source_game_id, ply);
CREATE INDEX temporal_decisions_clock_v1
ON temporal_decisions_v1(elapsed_status, player_color, source_game_id, ply);

CREATE TRIGGER temporal_lineage_game_facts_match_v1
BEFORE INSERT ON temporal_lineages_v1
WHEN NOT EXISTS (
    SELECT 1 FROM temporal_games_v1 AS g
    WHERE g.source_game_id = NEW.source_game_id
      AND g.event_start_utc = NEW.event_start_utc
      AND g.game_end_utc = NEW.game_end_utc
)
BEGIN SELECT RAISE(ABORT, 'temporal lineage game facts do not match'); END;

CREATE TRIGGER temporal_decision_player_matches_v1
BEFORE INSERT ON temporal_decisions_v1
WHEN NOT EXISTS (
    SELECT 1 FROM temporal_games_v1 AS g
    WHERE g.source_game_id = NEW.source_game_id
      AND (
        (NEW.player_color = 'white'
         AND g.white_player_id = NEW.player_id
         AND g.black_player_id = NEW.opponent_id)
        OR
        (NEW.player_color = 'black'
         AND g.black_player_id = NEW.player_id
         AND g.white_player_id = NEW.opponent_id)
      )
)
BEGIN SELECT RAISE(ABORT, 'temporal decision player facts do not match'); END;

CREATE TRIGGER temporal_decision_lineage_matches_v1
BEFORE INSERT ON temporal_decision_lineages_v1
WHEN NOT EXISTS (
    SELECT 1 FROM temporal_lineages_v1 AS l
    WHERE l.binding_id = NEW.lineage_binding_id
      AND l.source_game_id = NEW.source_game_id
      AND l.move_evidence_id = NEW.move_evidence_id
)
BEGIN SELECT RAISE(ABORT, 'temporal decision lineage facts do not match'); END;
"""

_APPEND_ONLY_TABLES: Final = (
    "temporal_store_meta_v1",
    "temporal_games_v1",
    "temporal_lineages_v1",
    "temporal_decisions_v1",
    "temporal_decision_lineages_v1",
)

_INSERT_GUARD_KEYS: Final = {
    "temporal_store_meta_v1": (("singleton",), ("store_id",), ("adapter_id",)),
    "temporal_games_v1": (("source_game_id",), ("game_binding_id",)),
    "temporal_lineages_v1": (
        ("binding_id",),
        ("candidate_acquisition_lineage_id",),
    ),
    "temporal_decisions_v1": (
        ("source_game_id", "ply"),
        ("decision_id",),
    ),
    "temporal_decision_lineages_v1": (
        ("source_game_id", "ply", "lineage_binding_id"),
    ),
}


def _append_only_schema() -> str:
    statements: list[str] = []
    for table in _APPEND_ONLY_TABLES:
        for operation in ("UPDATE", "DELETE"):
            statements.append(
                f"CREATE TRIGGER {table}_append_only_{operation.lower()} "
                f"BEFORE {operation} ON {table} "
                f"BEGIN SELECT RAISE(ABORT, '{table} is append-only'); END;"
            )
    for table, key_sets in _INSERT_GUARD_KEYS.items():
        for index, columns in enumerate(key_sets, start=1):
            predicate = " AND ".join(
                f"existing.{column} = NEW.{column}" for column in columns
            )
            statements.append(
                f"CREATE TRIGGER {table}_insert_guard_v1_{index} "
                f"BEFORE INSERT ON {table} "
                f"WHEN EXISTS (SELECT 1 FROM {table} AS existing WHERE {predicate}) "
                f"BEGIN SELECT RAISE(ABORT, '{table} append-only key conflict'); END;"
            )
    return "\n".join(statements)


_SCHEMA: Final = _BASE_SCHEMA + "\n" + _append_only_schema() + "\n"
_SCHEMA_SHA256: Final = hashlib.sha256(_SCHEMA.encode("utf-8")).hexdigest()


def _schema_object_fingerprint(connection: sqlite3.Connection) -> str:
    rows = connection.execute(
        "SELECT type, name, sql FROM sqlite_master "
        "WHERE name NOT LIKE 'sqlite_%' AND type IN ('table', 'index', 'trigger') "
        "ORDER BY type, name"
    ).fetchall()
    values = [
        {"name": str(row[1]), "sql": str(row[2]), "type": str(row[0])}
        for row in rows
    ]
    return hashlib.sha256(canonical_json(values).encode("utf-8")).hexdigest()


def _schema_receipts() -> tuple[frozenset[str], str]:
    with closing(sqlite3.connect(":memory:")) as connection:
        connection.executescript(_SCHEMA)
        names = frozenset(
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master "
                "WHERE name NOT LIKE 'sqlite_%' "
                "AND type IN ('table', 'index', 'trigger')"
            )
        )
        return names, _schema_object_fingerprint(connection)


_EXPECTED_SCHEMA_OBJECTS, _EXPECTED_SCHEMA_OBJECT_SHA256 = _schema_receipts()


@dataclass(frozen=True, slots=True)
class TemporalEvidenceStorePolicy:
    source_adapter_policy_id: str = DEFAULT_TEMPORAL_SOURCE_ADAPTER_POLICY.policy_id
    sqlite_library_version: str = _SQLITE_LIBRARY_VERSION
    page_size: int = TEMPORAL_STORE_PAGE_SIZE
    maximum_lineages: int = 400
    maximum_games: int = 400
    maximum_decisions: int = MAX_TEMPORAL_STORE_DECISIONS
    maximum_store_bytes: int = MAX_TEMPORAL_STORE_BYTES
    schema_rule: str = "normalized-meta-game-lineage-decision-binding-v1"
    source_rule: str = "fresh-authenticated-temporal-adapter-replay-v1"
    identity_rule: str = "logical-store-id-plus-separate-file-sha256-v1"
    publication_rule: str = "direct-mode-0600-create-or-exact-reuse-v1"
    mutation_rule: str = "immutable-snapshot-with-append-only-sql-guards-v1"
    contract_version: str = TEMPORAL_EVIDENCE_STORE_POLICY_VERSION

    def __post_init__(self) -> None:
        _identifier(
            self.source_adapter_policy_id,
            "temporal store source-adapter policy ID",
            prefix="chess-temporal-source-adapter-policy-v1",
        )
        if self.source_adapter_policy_id != DEFAULT_TEMPORAL_SOURCE_ADAPTER_POLICY.policy_id:
            raise TemporalEvidenceStoreError("temporal store source-adapter policy is unsupported")
        if self.sqlite_library_version != _SQLITE_LIBRARY_VERSION:
            raise TemporalEvidenceStoreError("temporal store SQLite runtime is unsupported")
        if self.page_size != TEMPORAL_STORE_PAGE_SIZE:
            raise TemporalEvidenceStoreError("temporal store page size is unsupported")
        for name, maximum in (
            ("maximum_lineages", MAX_TEMPORAL_STORE_LINEAGES),
            ("maximum_games", MAX_TEMPORAL_STORE_GAMES),
            ("maximum_decisions", MAX_TEMPORAL_STORE_DECISIONS),
            ("maximum_store_bytes", MAX_TEMPORAL_STORE_BYTES),
        ):
            _integer(
                getattr(self, name),
                name,
                minimum=(MIN_TEMPORAL_STORE_BYTES if name == "maximum_store_bytes" else 1),
                maximum=maximum,
            )
        fixed = {
            "schema_rule": "normalized-meta-game-lineage-decision-binding-v1",
            "source_rule": "fresh-authenticated-temporal-adapter-replay-v1",
            "identity_rule": "logical-store-id-plus-separate-file-sha256-v1",
            "publication_rule": "direct-mode-0600-create-or-exact-reuse-v1",
            "mutation_rule": "immutable-snapshot-with-append-only-sql-guards-v1",
        }
        for name, expected in fixed.items():
            if getattr(self, name) != expected:
                raise TemporalEvidenceStoreError(f"{name} is unsupported")
        if self.contract_version != TEMPORAL_EVIDENCE_STORE_POLICY_VERSION:
            raise TemporalEvidenceStoreError("temporal store policy is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    def _validated_content_mapping(self) -> dict[str, object]:
        try:
            self.__post_init__()
            return self._content_mapping()
        except TemporalEvidenceStoreError:
            raise
        except (AttributeError, KeyError, TypeError, ValueError):
            raise TemporalEvidenceStoreError(
                "temporal store policy object is structurally invalid"
            ) from None

    @property
    def policy_id(self) -> str:
        return semantic_id(
            TEMPORAL_EVIDENCE_STORE_POLICY_VERSION,
            self._validated_content_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        content = self._validated_content_mapping()
        return {
            "policy_id": semantic_id(TEMPORAL_EVIDENCE_STORE_POLICY_VERSION, content),
            **content,
        }


DEFAULT_TEMPORAL_EVIDENCE_STORE_POLICY = TemporalEvidenceStorePolicy()


def _store_identity_content(
    *,
    adapter_id: str,
    adapter_policy_id: str,
    manifest_id: str,
    source_inventory_id: str,
    coverage_id: str,
    store_policy_id: str,
    lineage_count: int,
    game_count: int,
    decision_count: int,
) -> dict[str, object]:
    return {
        "adapter_id": adapter_id,
        "adapter_policy_id": adapter_policy_id,
        "coverage_id": coverage_id,
        "decision_count": decision_count,
        "game_count": game_count,
        "lineage_count": lineage_count,
        "manifest_id": manifest_id,
        "schema_object_sha256": _EXPECTED_SCHEMA_OBJECT_SHA256,
        "schema_sha256": _SCHEMA_SHA256,
        "source_inventory_id": source_inventory_id,
        "sqlite_library_version": _SQLITE_LIBRARY_VERSION,
        "store_policy_id": store_policy_id,
        "store_version": TEMPORAL_EVIDENCE_STORE_VERSION,
    }


@dataclass(frozen=True, slots=True)
class TemporalEvidenceStorePlan:
    adapter_id: str
    adapter_policy_id: str
    manifest_id: str
    source_inventory_id: str
    source_adapter_coverage_id: str
    store_policy: TemporalEvidenceStorePolicy
    lineage_count: int
    game_count: int
    decision_count: int
    complete_clock_triplet_count: int
    elapsed_observed_count: int
    elapsed_missing_count: int
    player_count: int
    largest_player_decision_share_ppm: int
    player_decision_hhi_ppm: int
    expected_file_sha256: str
    expected_file_bytes: int
    _store_id_value: str = field(repr=False)
    manifest_path: Path = field(repr=False, compare=False)
    output_directory: Path = field(repr=False, compare=False)
    contract_version: str = TEMPORAL_EVIDENCE_STORE_PLAN_VERSION

    def __post_init__(self) -> None:
        _identifier(
            self.adapter_id,
            "temporal store adapter ID",
            prefix=COHORT_TEMPORAL_SOURCE_ADAPTER_VERSION,
        )
        _identifier(
            self.adapter_policy_id,
            "temporal store adapter policy ID",
            prefix="chess-temporal-source-adapter-policy-v1",
        )
        _identifier(
            self.manifest_id,
            "temporal store manifest ID",
            prefix="chess-cohort-manifest-v1",
        )
        _identifier(
            self.source_inventory_id,
            "temporal store source inventory ID",
            prefix="chess-game-candidate-inventory-v1",
        )
        _identifier(
            self.source_adapter_coverage_id,
            "temporal store coverage ID",
            prefix="chess-temporal-source-coverage-v1",
        )
        if type(self.store_policy) is not TemporalEvidenceStorePolicy:
            raise TemporalEvidenceStoreError("temporal store plan policy must be exact typed")
        self.store_policy.__post_init__()
        if self.adapter_policy_id != self.store_policy.source_adapter_policy_id:
            raise TemporalEvidenceStoreError("temporal store adapter policy binding disagrees")
        _integer(
            self.lineage_count,
            "temporal store lineage count",
            minimum=1,
            maximum=self.store_policy.maximum_lineages,
        )
        _integer(
            self.game_count,
            "temporal store game count",
            minimum=1,
            maximum=self.store_policy.maximum_games,
        )
        _integer(
            self.decision_count,
            "temporal store decision count",
            minimum=2,
            maximum=self.store_policy.maximum_decisions,
        )
        _integer(
            self.complete_clock_triplet_count,
            "temporal store complete-clock count",
            minimum=0,
            maximum=self.decision_count,
        )
        _integer(
            self.elapsed_observed_count,
            "temporal store observed-elapsed count",
            minimum=0,
            maximum=self.decision_count,
        )
        _integer(
            self.elapsed_missing_count,
            "temporal store missing-clock count",
            minimum=0,
            maximum=self.decision_count,
        )
        if self.elapsed_observed_count + self.elapsed_missing_count != self.decision_count:
            raise TemporalEvidenceStoreError(
                "temporal store elapsed coverage does not partition"
            )
        if self.complete_clock_triplet_count > self.elapsed_observed_count:
            raise TemporalEvidenceStoreError(
                "temporal store complete clocks exceed observed elapsed evidence"
            )
        _integer(
            self.player_count,
            "temporal store player count",
            minimum=2,
            maximum=2 * self.game_count,
        )
        _integer(
            self.largest_player_decision_share_ppm,
            "temporal store largest-player share",
            minimum=1,
            maximum=1_000_000,
        )
        _integer(
            self.player_decision_hhi_ppm,
            "temporal store player HHI",
            minimum=1,
            maximum=1_000_000,
        )
        _sha(self.expected_file_sha256, "temporal store expected file SHA-256")
        _integer(
            self.expected_file_bytes,
            "temporal store expected file bytes",
            minimum=1,
            maximum=self.store_policy.maximum_store_bytes,
        )
        expected_store_id = semantic_id(
            TEMPORAL_EVIDENCE_STORE_VERSION,
            self._store_identity_content(),
        )
        if self._store_id_value != expected_store_id:
            raise TemporalEvidenceStoreError("temporal store logical identity is not exact")
        if (
            not isinstance(self.manifest_path, Path)
            or not self.manifest_path.is_absolute()
            or self.manifest_path != self.manifest_path.resolve(strict=False)
        ):
            raise TemporalEvidenceStoreError("temporal store manifest path must be canonical absolute")
        _require_private_directory(self.output_directory)
        if self.contract_version != TEMPORAL_EVIDENCE_STORE_PLAN_VERSION:
            raise TemporalEvidenceStoreError("temporal store plan is unsupported")

    def _store_identity_content(self) -> dict[str, object]:
        return _store_identity_content(
            adapter_id=self.adapter_id,
            adapter_policy_id=self.adapter_policy_id,
            manifest_id=self.manifest_id,
            source_inventory_id=self.source_inventory_id,
            coverage_id=self.source_adapter_coverage_id,
            store_policy_id=self.store_policy.policy_id,
            lineage_count=self.lineage_count,
            game_count=self.game_count,
            decision_count=self.decision_count,
        )

    @property
    def _unchecked_file_name(self) -> str:
        return f"temporal-{self._store_id_value.split(':', 1)[1]}.sqlite3"

    def _unchecked_content_mapping(self) -> dict[str, object]:
        return {
            "claim_boundary": {
                "artifact_kind": "normalized-authenticated-temporal-sqlite-snapshot",
                "calibration_rows_constructed": False,
                "coefficients_fitted": False,
                "engine_processes_started": 0,
                "fens_or_pgns_duplicated": False,
                "game_labels_projected": False,
                "holdout_consumed": False,
                "immutable_snapshot": True,
                "move_quality_values_projected": False,
                "network_requests": 0,
                "probabilities_emitted": False,
                "raw_decision_count_is_effective_sample_size": False,
                "source_adapter_replayed": True,
            },
            "contract_version": self.contract_version,
            "coverage": {
                "complete_clock_triplet_count": self.complete_clock_triplet_count,
                "decision_count": self.decision_count,
                "elapsed_observed_count": self.elapsed_observed_count,
                "elapsed_missing_count": self.elapsed_missing_count,
                "game_count": self.game_count,
                "largest_player_decision_share_ppm": (
                    self.largest_player_decision_share_ppm
                ),
                "lineage_count": self.lineage_count,
                "player_count": self.player_count,
                "player_decision_hhi_ppm": self.player_decision_hhi_ppm,
                "raw_decision_count_is_effective_sample_size": False,
            },
            "expected_file": {
                "byte_count": self.expected_file_bytes,
                "file_name": self._unchecked_file_name,
                "sha256": self.expected_file_sha256,
            },
            "schema": {
                "application_id": TEMPORAL_STORE_APPLICATION_ID,
                "object_sha256": _EXPECTED_SCHEMA_OBJECT_SHA256,
                "page_size": TEMPORAL_STORE_PAGE_SIZE,
                "schema_sha256": _SCHEMA_SHA256,
                "sqlite_library_version": _SQLITE_LIBRARY_VERSION,
                "user_version": TEMPORAL_STORE_USER_VERSION,
            },
            "source_adapter_coverage_id": self.source_adapter_coverage_id,
            "source_adapter_id": self.adapter_id,
            "source_adapter_policy_id": self.adapter_policy_id,
            "source_inventory_id": self.source_inventory_id,
            "source_manifest_id": self.manifest_id,
            "store_id": self._store_id_value,
            "store_policy": self.store_policy.to_mapping(),
        }

    def _validated_content_mapping(self) -> dict[str, object]:
        try:
            self.__post_init__()
            rebuilt, _ = _build_store_plan_and_bytes(
                self.manifest_path,
                self.output_directory,
                policy=self.store_policy,
            )
            current = self._unchecked_content_mapping()
            expected = rebuilt._unchecked_content_mapping()
            if current != expected:
                raise TemporalEvidenceStoreError(
                    "temporal store plan differs from complete source replay"
                )
            return current
        except TemporalEvidenceStoreError:
            raise
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise TemporalEvidenceStoreError(
                "temporal store plan object is structurally invalid"
            ) from exc

    @property
    def store_id(self) -> str:
        return self._validated_content_mapping()["store_id"]  # type: ignore[return-value]

    @property
    def plan_id(self) -> str:
        return semantic_id(
            TEMPORAL_EVIDENCE_STORE_PLAN_VERSION,
            self._validated_content_mapping(),
        )

    @property
    def file_name(self) -> str:
        self._validated_content_mapping()
        return self._unchecked_file_name

    def to_mapping(self) -> dict[str, object]:
        content = self._validated_content_mapping()
        return {
            "plan_id": semantic_id(TEMPORAL_EVIDENCE_STORE_PLAN_VERSION, content),
            **content,
        }


@dataclass(frozen=True, slots=True)
class CohortTemporalEvidenceStoreResult:
    plan: TemporalEvidenceStorePlan
    write_requested: bool
    publication_status: str
    file_sha256: str | None
    file_byte_count: int | None
    store_path: Path = field(repr=False, compare=False)
    contract_version: str = COHORT_TEMPORAL_EVIDENCE_STORE_RESULT_VERSION

    def __post_init__(self) -> None:
        if type(self.plan) is not TemporalEvidenceStorePlan:
            raise TemporalEvidenceStoreError("temporal store result plan must be exact typed")
        self.plan.__post_init__()
        if not isinstance(self.write_requested, bool):
            raise TemporalEvidenceStoreError("temporal store write request must be boolean")
        expected_path = self.plan.output_directory / self.plan._unchecked_file_name
        if self.store_path != expected_path:
            raise TemporalEvidenceStoreError("temporal store result path is not exact")
        if self.write_requested:
            if self.publication_status != "verified-present":
                raise TemporalEvidenceStoreError("written temporal store must be verified present")
            if (
                self.file_sha256 != self.plan.expected_file_sha256
                or self.file_byte_count != self.plan.expected_file_bytes
            ):
                raise TemporalEvidenceStoreError("temporal store file receipt is not exact")
        elif (
            self.publication_status != "not-requested"
            or self.file_sha256 is not None
            or self.file_byte_count is not None
        ):
            raise TemporalEvidenceStoreError("dry temporal store result cannot claim a file")
        if self.contract_version != COHORT_TEMPORAL_EVIDENCE_STORE_RESULT_VERSION:
            raise TemporalEvidenceStoreError("temporal store result is unsupported")

    def _unchecked_content_mapping(self) -> dict[str, object]:
        return {
            "contract_version": self.contract_version,
            "file_byte_count": self.file_byte_count,
            "file_sha256": self.file_sha256,
            "plan": {
                "plan_id": semantic_id(
                    TEMPORAL_EVIDENCE_STORE_PLAN_VERSION,
                    self.plan._unchecked_content_mapping(),
                ),
                **self.plan._unchecked_content_mapping(),
            },
            "publication_status": self.publication_status,
            "write_requested": self.write_requested,
        }

    def _validated_content_mapping(self) -> dict[str, object]:
        try:
            self.__post_init__()
            plan, raw = _build_store_plan_and_bytes(
                self.plan.manifest_path,
                self.plan.output_directory,
                policy=self.plan.store_policy,
            )
            expected = CohortTemporalEvidenceStoreResult(
                plan=plan,
                write_requested=self.write_requested,
                publication_status=(
                    "verified-present" if self.write_requested else "not-requested"
                ),
                file_sha256=(plan.expected_file_sha256 if self.write_requested else None),
                file_byte_count=(plan.expected_file_bytes if self.write_requested else None),
                store_path=plan.output_directory / plan._unchecked_file_name,
            )
            if self.write_requested:
                observed = _read_exact_private_file(
                    expected.store_path,
                    maximum=plan.store_policy.maximum_store_bytes,
                )
                if observed != raw:
                    raise TemporalEvidenceStoreError(
                        "published temporal store differs from source replay"
                    )
            current_mapping = self._unchecked_content_mapping()
            expected_mapping = expected._unchecked_content_mapping()
            if current_mapping != expected_mapping:
                raise TemporalEvidenceStoreError(
                    "temporal store result differs from complete source replay"
                )
            return current_mapping
        except TemporalEvidenceStoreError:
            raise
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise TemporalEvidenceStoreError(
                "temporal store result object is structurally invalid"
            ) from exc

    @property
    def result_id(self) -> str:
        return semantic_id(
            COHORT_TEMPORAL_EVIDENCE_STORE_RESULT_VERSION,
            self._validated_content_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        content = self._validated_content_mapping()
        return {
            "result_id": semantic_id(
                COHORT_TEMPORAL_EVIDENCE_STORE_RESULT_VERSION,
                content,
            ),
            **content,
        }


def _row_hash(table: str, values: dict[str, object]) -> str:
    return semantic_id(
        TEMPORAL_EVIDENCE_STORE_ROW_VERSION,
        {"table": table, "values": values},
    )


def _game_values(game: TemporalCanonicalGameBinding) -> dict[str, object]:
    return {
        "source_game_id": game.source_game_id,
        "game_binding_id": game._game_binding_id,
        "canonical_game_url": game.canonical_game_url,
        "event_start_utc": utc_text(game.event_start_utc),
        "game_end_utc": utc_text(game.game_end_utc),
        "start_time_source": game.start_time_source,
        "white_player_id": game.white_player_id,
        "black_player_id": game.black_player_id,
        "rules": game.rules,
        "time_class": game.time_class,
        "time_control": game.time_control,
        "normalized_control_id": game.normalized_control_id,
        "decision_count": len(game.decisions),
        "last_ply": game.decisions[-1].ply,
        "decision_projection_sha256": game._decision_projection_sha256,
        "earliest_source_temporal_available_at_utc": utc_text(
            min(item.source_temporal_available_at_utc for item in game.lineages)
        ),
        "earliest_authenticated_temporal_available_at_utc": utc_text(
            min(
                item.authenticated_temporal_available_at_utc
                for item in game.lineages
            )
        ),
        "earliest_move_evidence_available_at_utc": utc_text(
            min(item.move_evidence_available_at_utc for item in game.lineages)
        ),
    }


def _lineage_values(lineage: TemporalAcquisitionLineageBinding) -> dict[str, object]:
    return {
        "binding_id": lineage._binding_id,
        "manifest_id": lineage.manifest_id,
        "candidate_acquisition_lineage_id": lineage.candidate_acquisition_lineage_id,
        "cohort_player_id": lineage.cohort_player_id,
        "source_year": lineage.source_year,
        "source_month": lineage.source_month,
        "source_game_id": lineage.source_game_id,
        "source_bundle_id": lineage.source_bundle_id,
        "json_acquisition_id": lineage.json_acquisition_id,
        "pgn_acquisition_id": lineage.pgn_acquisition_id,
        "json_content_sha256": lineage.json_content_sha256,
        "pgn_content_sha256": lineage.pgn_content_sha256,
        "json_parser_version": lineage.json_parser_version,
        "pgn_parser_version": lineage.pgn_parser_version,
        "source_game_fingerprint": lineage.source_game_fingerprint,
        "temporal_source_game_id": lineage.temporal_source_game_id,
        "temporal_game_evidence_id": lineage.temporal_game_evidence_id,
        "move_evidence_id": lineage.move_evidence_id,
        "event_start_utc": utc_text(lineage.event_start_utc),
        "game_end_utc": utc_text(lineage.game_end_utc),
        "json_retrieved_at_utc": utc_text(lineage.json_retrieved_at_utc),
        "pgn_retrieved_at_utc": utc_text(lineage.pgn_retrieved_at_utc),
        "bundle_recorded_at_utc": utc_text(lineage.bundle_recorded_at_utc),
        "source_temporal_available_at_utc": utc_text(
            lineage.source_temporal_available_at_utc
        ),
        "authenticated_temporal_available_at_utc": utc_text(
            lineage.authenticated_temporal_available_at_utc
        ),
        "move_evidence_available_at_utc": utc_text(
            lineage.move_evidence_available_at_utc
        ),
        "contract_version": lineage.contract_version,
    }


def _decision_values(decision: TemporalBoundDecision) -> dict[str, object]:
    return {
        "source_game_id": decision.source_game_id,
        "ply": decision.ply,
        "decision_id": decision._decision_id,
        "move_number": decision.move_number,
        "player_color": decision.player_color,
        "player_id": decision.player_id,
        "opponent_id": decision.opponent_id,
        "played_move_uci": decision.played_move_uci,
        "played_move_san": decision.played_move_san,
        "decision_replay_state_id": decision.decision_replay_state_id,
        "position_phase": decision.position_phase,
        "position_phase_rule": decision.position_phase_rule,
        "legal_move_count": decision.legal_move_count,
        "forcedness_status": decision.forcedness_status,
        "decision_start_clock_ms": decision.decision_start_clock_ms,
        "clock_remaining_after_move_ms": decision.clock_remaining_after_move_ms,
        "clock_resolution_ms": decision.clock_resolution_ms,
        "elapsed_move_ms": decision.elapsed_move_ms,
        "elapsed_status": decision.elapsed_status,
        "explicit_elapsed_resolution_ms": decision.explicit_elapsed_resolution_ms,
        "previous_clock_source": decision.previous_clock_source,
        "increment_ms": decision.increment_ms,
        "stage_addition_ms": decision.stage_addition_ms,
        "clock_consistency": decision.clock_consistency,
        "availability_status": decision.availability_status,
        "move_evidence_status": decision.move_evidence_status,
        "clock_semantics": decision.clock_semantics,
        "contract_version": decision.contract_version,
    }


def _binding_values(
    decision: TemporalBoundDecision,
    lineage_binding_id: str,
    move_evidence_id: str,
) -> dict[str, object]:
    return {
        "source_game_id": decision.source_game_id,
        "ply": decision.ply,
        "lineage_binding_id": lineage_binding_id,
        "move_evidence_id": move_evidence_id,
    }


def _meta_values(
    adapter: CohortTemporalSourceAdapter,
    *,
    adapter_id: str,
    store_id: str,
    policy: TemporalEvidenceStorePolicy,
) -> dict[str, object]:
    return {
        "singleton": 1,
        "store_version": TEMPORAL_EVIDENCE_STORE_VERSION,
        "schema_sha256": _SCHEMA_SHA256,
        "schema_object_sha256": _EXPECTED_SCHEMA_OBJECT_SHA256,
        "sqlite_library_version": _SQLITE_LIBRARY_VERSION,
        "store_policy_id": policy.policy_id,
        "store_id": store_id,
        "adapter_id": adapter_id,
        "adapter_policy_id": adapter.policy.policy_id,
        "manifest_id": adapter.manifest_id,
        "source_inventory_id": adapter.source_inventory_id,
        "coverage_id": adapter.coverage._coverage_id,
        "lineage_count": adapter.coverage.acquisition_lineage_count,
        "game_count": adapter.coverage.canonical_game_count,
        "decision_count": adapter.coverage.decision_count,
    }


def _insert_row(
    connection: sqlite3.Connection,
    table: str,
    values: dict[str, object],
) -> None:
    columns = (*values.keys(), "content_hash")
    connection.execute(
        f"INSERT INTO {table} ({', '.join(columns)}) VALUES "
        f"({', '.join('?' for _ in columns)})",
        (*values.values(), _row_hash(table, values)),
    )


def _sorted_games(
    adapter: CohortTemporalSourceAdapter,
) -> tuple[TemporalCanonicalGameBinding, ...]:
    return tuple(sorted(adapter.games, key=lambda item: item.source_game_id))


def _sorted_lineages(
    adapter: CohortTemporalSourceAdapter,
) -> tuple[TemporalAcquisitionLineageBinding, ...]:
    return tuple(sorted(adapter.lineages, key=lambda item: item._binding_id))


def _sorted_decisions(
    adapter: CohortTemporalSourceAdapter,
) -> tuple[TemporalBoundDecision, ...]:
    return tuple(
        decision
        for game in _sorted_games(adapter)
        for decision in game.decisions
    )


def _iter_binding_rows(
    adapter: CohortTemporalSourceAdapter,
) -> Iterator[dict[str, object]]:
    for decision in _sorted_decisions(adapter):
        for lineage_id, move_evidence_id in decision.lineage_move_evidence_bindings:
            yield _binding_values(decision, lineage_id, move_evidence_id)


def _binding_row_count(adapter: CohortTemporalSourceAdapter) -> int:
    return sum(
        len(decision.lineage_move_evidence_bindings)
        for decision in _sorted_decisions(adapter)
    )


def _initialize_store(
    connection: sqlite3.Connection,
    adapter: CohortTemporalSourceAdapter,
    *,
    adapter_id: str,
    store_id: str,
    policy: TemporalEvidenceStorePolicy,
) -> None:
    try:
        connection.execute(f"PRAGMA page_size = {TEMPORAL_STORE_PAGE_SIZE}")
        connection.execute("PRAGMA auto_vacuum = NONE")
        connection.execute("PRAGMA encoding = 'UTF-8'")
        connection.execute("PRAGMA journal_mode = OFF")
        connection.execute("PRAGMA synchronous = OFF")
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA trusted_schema = OFF")
        connection.execute(f"PRAGMA application_id = {TEMPORAL_STORE_APPLICATION_ID}")
        connection.execute(f"PRAGMA user_version = {TEMPORAL_STORE_USER_VERSION}")
        connection.executescript(_SCHEMA)
        connection.execute("BEGIN IMMEDIATE")
        _insert_row(
            connection,
            "temporal_store_meta_v1",
            _meta_values(
                adapter,
                adapter_id=adapter_id,
                store_id=store_id,
                policy=policy,
            ),
        )
        for game in _sorted_games(adapter):
            _insert_row(connection, "temporal_games_v1", _game_values(game))
        for lineage in _sorted_lineages(adapter):
            _insert_row(connection, "temporal_lineages_v1", _lineage_values(lineage))
        for decision in _sorted_decisions(adapter):
            _insert_row(connection, "temporal_decisions_v1", _decision_values(decision))
        for values in _iter_binding_rows(adapter):
            _insert_row(connection, "temporal_decision_lineages_v1", values)
        connection.commit()
        connection.execute("VACUUM")
    except sqlite3.Error as exc:
        try:
            connection.rollback()
        except sqlite3.Error:
            pass
        raise TemporalEvidenceStoreError("temporal store SQLite construction failed") from exc


def _require_exact_rows(
    connection: sqlite3.Connection,
    *,
    table: str,
    order_by: str,
    expected_count: int,
    expected_values: Iterable[dict[str, object]],
) -> None:
    count = int(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    if count != expected_count:
        raise TemporalEvidenceStoreError(f"temporal store {table} count is not exact")
    cursor = connection.execute(f"SELECT * FROM {table} ORDER BY {order_by}")
    expected_iterator = iter(expected_values)
    for row in cursor:
        try:
            expected = next(expected_iterator)
        except StopIteration:
            raise TemporalEvidenceStoreError(
                f"temporal store {table} source replay ended early"
            ) from None
        if str(row["content_hash"]) != _row_hash(table, expected) or any(
            row[column] != value for column, value in expected.items()
        ):
            raise TemporalEvidenceStoreError(
                f"temporal store {table} row differs from source replay"
            )
    try:
        next(expected_iterator)
    except StopIteration:
        return
    raise TemporalEvidenceStoreError(
        f"temporal store {table} source replay has extra rows"
    )


def _verify_store_connection(
    connection: sqlite3.Connection,
    adapter: CohortTemporalSourceAdapter,
    *,
    adapter_id: str,
    store_id: str,
    policy: TemporalEvidenceStorePolicy,
) -> None:
    try:
        objects = frozenset(
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master "
                "WHERE name NOT LIKE 'sqlite_%' "
                "AND type IN ('table', 'index', 'trigger')"
            )
        )
        if objects != _EXPECTED_SCHEMA_OBJECTS:
            raise TemporalEvidenceStoreError("temporal store schema objects are not exact")
        if _schema_object_fingerprint(connection) != _EXPECTED_SCHEMA_OBJECT_SHA256:
            raise TemporalEvidenceStoreError("temporal store schema definitions are not exact")
        if int(connection.execute("PRAGMA page_size").fetchone()[0]) != TEMPORAL_STORE_PAGE_SIZE:
            raise TemporalEvidenceStoreError("temporal store page size is not exact")
        if int(connection.execute("PRAGMA application_id").fetchone()[0]) != TEMPORAL_STORE_APPLICATION_ID:
            raise TemporalEvidenceStoreError("temporal store application ID is not exact")
        if int(connection.execute("PRAGMA user_version").fetchone()[0]) != TEMPORAL_STORE_USER_VERSION:
            raise TemporalEvidenceStoreError("temporal store user version is not exact")
        if str(connection.execute("PRAGMA encoding").fetchone()[0]).upper() != "UTF-8":
            raise TemporalEvidenceStoreError("temporal store encoding is not exact")
        if connection.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise TemporalEvidenceStoreError("temporal store foreign keys are invalid")
        integrity = str(connection.execute("PRAGMA integrity_check(1)").fetchone()[0])
        if integrity != "ok":
            raise TemporalEvidenceStoreError("temporal store integrity check failed")
        _require_exact_rows(
            connection,
            table="temporal_store_meta_v1",
            order_by="singleton",
            expected_count=1,
            expected_values=(
                _meta_values(
                    adapter,
                    adapter_id=adapter_id,
                    store_id=store_id,
                    policy=policy,
                ),
            ),
        )
        _require_exact_rows(
            connection,
            table="temporal_games_v1",
            order_by="source_game_id",
            expected_count=adapter.coverage.canonical_game_count,
            expected_values=(_game_values(item) for item in _sorted_games(adapter)),
        )
        _require_exact_rows(
            connection,
            table="temporal_lineages_v1",
            order_by="binding_id",
            expected_count=adapter.coverage.acquisition_lineage_count,
            expected_values=(
                _lineage_values(item) for item in _sorted_lineages(adapter)
            ),
        )
        _require_exact_rows(
            connection,
            table="temporal_decisions_v1",
            order_by="source_game_id, ply",
            expected_count=adapter.coverage.decision_count,
            expected_values=(
                _decision_values(item) for item in _sorted_decisions(adapter)
            ),
        )
        _require_exact_rows(
            connection,
            table="temporal_decision_lineages_v1",
            order_by="source_game_id, ply, lineage_binding_id",
            expected_count=_binding_row_count(adapter),
            expected_values=_iter_binding_rows(adapter),
        )
    except TemporalEvidenceStoreError:
        raise
    except (sqlite3.Error, IndexError, KeyError, TypeError, ValueError) as exc:
        raise TemporalEvidenceStoreError("temporal store SQLite verification failed") from exc


def _serialize_store(
    adapter: CohortTemporalSourceAdapter,
    *,
    adapter_id: str,
    store_id: str,
    policy: TemporalEvidenceStorePolicy,
) -> bytes:
    with closing(sqlite3.connect(":memory:")) as connection:
        connection.row_factory = sqlite3.Row
        _initialize_store(
            connection,
            adapter,
            adapter_id=adapter_id,
            store_id=store_id,
            policy=policy,
        )
        _verify_store_connection(
            connection,
            adapter,
            adapter_id=adapter_id,
            store_id=store_id,
            policy=policy,
        )
        try:
            raw = connection.serialize()
        except sqlite3.Error as exc:
            raise TemporalEvidenceStoreError("temporal store serialization failed") from exc
    if not 1 <= len(raw) <= policy.maximum_store_bytes:
        raise TemporalEvidenceStoreError("temporal store serialized bytes exceed policy")
    if not raw.startswith(b"SQLite format 3\x00"):
        raise TemporalEvidenceStoreError("temporal store serialization is not SQLite")
    with closing(sqlite3.connect(":memory:")) as replay:
        replay.row_factory = sqlite3.Row
        try:
            replay.deserialize(raw)
            replay.execute("PRAGMA query_only = ON")
        except sqlite3.Error as exc:
            raise TemporalEvidenceStoreError("temporal store bytes cannot be replayed") from exc
        _verify_store_connection(
            replay,
            adapter,
            adapter_id=adapter_id,
            store_id=store_id,
            policy=policy,
        )
    return raw


def _require_private_directory(path: Path) -> tuple[int, int]:
    if not isinstance(path, Path) or not path.is_absolute():
        raise TemporalEvidenceStoreError("temporal store directory must be absolute")
    try:
        if path.resolve(strict=True) != path:
            raise TemporalEvidenceStoreError(
                "temporal store directory must be canonical and contain no symlink"
            )
        metadata = path.lstat()
    except TemporalEvidenceStoreError:
        raise
    except OSError:
        raise TemporalEvidenceStoreError("temporal store directory does not exist") from None
    if (
        not stat.S_ISDIR(metadata.st_mode)
        or stat.S_ISLNK(metadata.st_mode)
        or stat.S_IMODE(metadata.st_mode) != 0o700
    ):
        raise TemporalEvidenceStoreError(
            "temporal store directory must be direct mode 0700"
        )
    return metadata.st_dev, metadata.st_ino


def _open_private_directory(path: Path) -> tuple[int, tuple[int, int]]:
    authority = _require_private_directory(path)
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY"):
        raise TemporalEvidenceStoreError(
            "temporal store publication requires direct no-follow filesystem access"
        )
    try:
        descriptor = os.open(
            path,
            os.O_RDONLY
            | getattr(os, "O_CLOEXEC", 0)
            | os.O_NOFOLLOW
            | os.O_DIRECTORY,
        )
        current = os.fstat(descriptor)
    except OSError:
        raise TemporalEvidenceStoreError("temporal store directory cannot be pinned") from None
    if (
        not stat.S_ISDIR(current.st_mode)
        or stat.S_IMODE(current.st_mode) != 0o700
        or (current.st_dev, current.st_ino) != authority
    ):
        os.close(descriptor)
        raise TemporalEvidenceStoreError("temporal store directory authority changed")
    return descriptor, authority


def _directory_still_bound(
    path: Path,
    descriptor: int,
    authority: tuple[int, int],
) -> bool:
    try:
        direct = os.fstat(descriptor)
        current = path.lstat()
    except OSError:
        return False
    return (
        stat.S_ISDIR(direct.st_mode)
        and stat.S_ISDIR(current.st_mode)
        and not stat.S_ISLNK(current.st_mode)
        and stat.S_IMODE(direct.st_mode) == 0o700
        and stat.S_IMODE(current.st_mode) == 0o700
        and (direct.st_dev, direct.st_ino) == authority
        and (current.st_dev, current.st_ino) == authority
    )


def _assert_no_sidecars_at(directory_descriptor: int, name: str) -> None:
    for suffix in ("-wal", "-shm", "-journal"):
        try:
            os.stat(
                name + suffix,
                dir_fd=directory_descriptor,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            continue
        except OSError:
            raise TemporalEvidenceStoreError(
                "temporal store sidecar state cannot be inspected"
            ) from None
        else:
            raise TemporalEvidenceStoreError(
                "temporal store has an unexpected SQLite sidecar"
            )


def _read_file_at(
    directory_path: Path,
    directory_descriptor: int,
    authority: tuple[int, int],
    name: str,
    *,
    maximum: int,
) -> bytes:
    if _FILE_RE.fullmatch(name) is None:
        raise TemporalEvidenceStoreError("temporal store file name is not content addressed")
    _assert_no_sidecars_at(directory_descriptor, name)
    try:
        descriptor = os.open(
            name,
            os.O_RDONLY
            | getattr(os, "O_CLOEXEC", 0)
            | os.O_NOFOLLOW
            | getattr(os, "O_NONBLOCK", 0),
            dir_fd=directory_descriptor,
        )
    except FileNotFoundError:
        raise
    except OSError:
        raise TemporalEvidenceStoreError("temporal store file cannot be opened safely") from None
    try:
        initial = os.fstat(descriptor)
        if (
            not stat.S_ISREG(initial.st_mode)
            or stat.S_IMODE(initial.st_mode) != 0o600
            or initial.st_nlink != 1
            or not 1 <= initial.st_size <= maximum
        ):
            raise TemporalEvidenceStoreError(
                "temporal store file must be direct single-link mode 0600 and bounded"
            )
        remaining = initial.st_size
        chunks: list[bytes] = []
        while remaining:
            chunk = os.read(descriptor, min(1024 * 1024, remaining))
            if not chunk:
                raise TemporalEvidenceStoreError("temporal store file changed during read")
            chunks.append(chunk)
            remaining -= len(chunk)
        final = os.fstat(descriptor)
        named = os.stat(name, dir_fd=directory_descriptor, follow_symlinks=False)
        identity = (
            initial.st_dev,
            initial.st_ino,
            initial.st_mode,
            initial.st_nlink,
            initial.st_size,
            initial.st_mtime_ns,
            initial.st_ctime_ns,
        )
        if (
            os.read(descriptor, 1)
            or identity
            != (
                final.st_dev,
                final.st_ino,
                final.st_mode,
                final.st_nlink,
                final.st_size,
                final.st_mtime_ns,
                final.st_ctime_ns,
            )
            or (named.st_dev, named.st_ino) != (initial.st_dev, initial.st_ino)
            or not _directory_still_bound(
                directory_path,
                directory_descriptor,
                authority,
            )
        ):
            raise TemporalEvidenceStoreError(
                "temporal store pathname or directory changed during read"
            )
        _assert_no_sidecars_at(directory_descriptor, name)
        if not _directory_still_bound(
            directory_path,
            directory_descriptor,
            authority,
        ):
            raise TemporalEvidenceStoreError(
                "temporal store directory changed during final sidecar check"
            )
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def _read_exact_private_file(path: Path, *, maximum: int) -> bytes:
    if (
        not isinstance(path, Path)
        or not path.is_absolute()
        or path != path.resolve(strict=False)
    ):
        raise TemporalEvidenceStoreError("temporal store path must be canonical absolute")
    directory_descriptor, authority = _open_private_directory(path.parent)
    try:
        try:
            return _read_file_at(
                path.parent,
                directory_descriptor,
                authority,
                path.name,
                maximum=maximum,
            )
        except FileNotFoundError:
            raise TemporalEvidenceStoreError(
                "temporal store file does not exist"
            ) from None
    finally:
        os.close(directory_descriptor)


def _preflight_optional_file(path: Path, *, maximum: int) -> None:
    if (
        not isinstance(path, Path)
        or not path.is_absolute()
        or path != path.resolve(strict=False)
    ):
        raise TemporalEvidenceStoreError("temporal store path must be canonical absolute")
    if _FILE_RE.fullmatch(path.name) is None:
        raise TemporalEvidenceStoreError("temporal store file name is not content addressed")
    directory_descriptor, authority = _open_private_directory(path.parent)
    try:
        _assert_no_sidecars_at(directory_descriptor, path.name)
        try:
            metadata = os.stat(
                path.name,
                dir_fd=directory_descriptor,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            return
        except OSError:
            raise TemporalEvidenceStoreError(
                "temporal store destination cannot be inspected"
            ) from None
        if (
            not stat.S_ISREG(metadata.st_mode)
            or stat.S_IMODE(metadata.st_mode) != 0o600
            or metadata.st_nlink != 1
            or not 1 <= metadata.st_size <= maximum
            or not _directory_still_bound(
                path.parent,
                directory_descriptor,
                authority,
            )
        ):
            raise TemporalEvidenceStoreError(
                "existing temporal store destination is unsafe"
            )
    finally:
        os.close(directory_descriptor)


def _unlink_owned(
    directory_descriptor: int,
    name: str,
    identity: tuple[int, int],
) -> None:
    try:
        current = os.stat(name, dir_fd=directory_descriptor, follow_symlinks=False)
    except FileNotFoundError:
        return
    except OSError:
        return
    if (current.st_dev, current.st_ino) != identity:
        return
    try:
        os.unlink(name, dir_fd=directory_descriptor)
    except FileNotFoundError:
        pass


def _publish_store_bytes(
    path: Path,
    raw: bytes,
    *,
    maximum: int,
    postcondition: Callable[[], None] | None = None,
) -> None:
    if not isinstance(raw, bytes) or not 1 <= len(raw) <= maximum:
        raise TemporalEvidenceStoreError("temporal store publication bytes are invalid")
    directory_descriptor, authority = _open_private_directory(path.parent)
    stage_name: str | None = None
    stage_descriptor: int | None = None
    stage_identity: tuple[int, int] | None = None
    created_identity: tuple[int, int] | None = None
    try:
        try:
            existing = _read_file_at(
                path.parent,
                directory_descriptor,
                authority,
                path.name,
                maximum=maximum,
            )
        except FileNotFoundError:
            existing = None
        if existing is not None:
            if existing != raw:
                raise TemporalEvidenceStoreError(
                    "existing temporal store conflicts with canonical bytes"
                )
            if postcondition is not None:
                postcondition()
                if _read_file_at(
                    path.parent,
                    directory_descriptor,
                    authority,
                    path.name,
                    maximum=maximum,
                ) != raw:
                    raise TemporalEvidenceStoreError(
                        "reused temporal store changed during source postcondition"
                    )
            return
        for _ in range(32):
            candidate = f".{path.name}.stage-{secrets.token_hex(12)}"
            try:
                stage_descriptor = os.open(
                    candidate,
                    os.O_WRONLY
                    | os.O_CREAT
                    | os.O_EXCL
                    | getattr(os, "O_CLOEXEC", 0)
                    | os.O_NOFOLLOW,
                    0o600,
                    dir_fd=directory_descriptor,
                )
            except FileExistsError:
                continue
            except OSError:
                raise TemporalEvidenceStoreError(
                    "temporal store staging file cannot be created safely"
                ) from None
            stage_name = candidate
            break
        if stage_descriptor is None or stage_name is None:
            raise TemporalEvidenceStoreError(
                "unable to allocate bounded temporal store staging name"
            )
        os.fchmod(stage_descriptor, 0o600)
        initial = os.fstat(stage_descriptor)
        if (
            not stat.S_ISREG(initial.st_mode)
            or stat.S_IMODE(initial.st_mode) != 0o600
            or initial.st_nlink != 1
            or initial.st_size != 0
        ):
            raise TemporalEvidenceStoreError("temporal store staging inode is unsafe")
        stage_identity = (initial.st_dev, initial.st_ino)
        view = memoryview(raw)
        written = 0
        while written < len(view):
            count = os.write(stage_descriptor, view[written:])
            if count <= 0:
                raise TemporalEvidenceStoreError(
                    "temporal store staging write made no progress"
                )
            written += count
        os.fsync(stage_descriptor)
        staged = os.fstat(stage_descriptor)
        if (
            (staged.st_dev, staged.st_ino) != stage_identity
            or staged.st_nlink != 1
            or stat.S_IMODE(staged.st_mode) != 0o600
            or staged.st_size != len(raw)
            or not _directory_still_bound(
                path.parent,
                directory_descriptor,
                authority,
            )
        ):
            raise TemporalEvidenceStoreError(
                "temporal store staging inode or directory changed"
            )
        named_stage = os.stat(
            stage_name,
            dir_fd=directory_descriptor,
            follow_symlinks=False,
        )
        if (named_stage.st_dev, named_stage.st_ino) != stage_identity:
            raise TemporalEvidenceStoreError(
                "temporal store staging pathname was rebound"
            )
        try:
            os.link(
                stage_name,
                path.name,
                src_dir_fd=directory_descriptor,
                dst_dir_fd=directory_descriptor,
                follow_symlinks=False,
            )
        except FileExistsError:
            concurrent = _read_file_at(
                path.parent,
                directory_descriptor,
                authority,
                path.name,
                maximum=maximum,
            )
            if concurrent != raw:
                raise TemporalEvidenceStoreError(
                    "concurrent temporal store publication conflicts"
                )
        except OSError:
            raise TemporalEvidenceStoreError("temporal store publication failed") from None
        else:
            created_identity = stage_identity
            created = os.stat(
                path.name,
                dir_fd=directory_descriptor,
                follow_symlinks=False,
            )
            if (
                (created.st_dev, created.st_ino) != stage_identity
                or created.st_nlink != 2
                or stat.S_IMODE(created.st_mode) != 0o600
                or created.st_size != len(raw)
            ):
                raise TemporalEvidenceStoreError(
                    "temporal store publication changed its staging inode"
                )
        _unlink_owned(directory_descriptor, stage_name, stage_identity)
        stage_name = None
        os.fsync(directory_descriptor)
        if postcondition is not None:
            postcondition()
        published = _read_file_at(
            path.parent,
            directory_descriptor,
            authority,
            path.name,
            maximum=maximum,
        )
        if published != raw:
            raise TemporalEvidenceStoreError(
                "published temporal store failed exact byte verification"
            )
    except BaseException:
        if created_identity is not None:
            _unlink_owned(directory_descriptor, path.name, created_identity)
        raise
    finally:
        if stage_descriptor is not None:
            os.close(stage_descriptor)
        if stage_name is not None and stage_identity is not None:
            _unlink_owned(directory_descriptor, stage_name, stage_identity)
        os.close(directory_descriptor)


def _preflight_manifest_bounds(
    manifest_path: Path,
    policy: TemporalEvidenceStorePolicy,
) -> None:
    try:
        manifest = load_cohort_manifest(manifest_path)
    except DomainValidationError as exc:
        raise TemporalEvidenceStoreError(
            "temporal store manifest preflight failed"
        ) from exc
    declared_lineages = sum(
        source.game_count
        for player in manifest.players
        for source in player.sources
    )
    lower_bound_games = max(
        (
            source.game_count
            for player in manifest.players
            for source in player.sources
        ),
        default=0,
    )
    if declared_lineages > policy.maximum_lineages:
        raise TemporalEvidenceStoreError(
            "manifest declared lineages exceed store policy before adapter replay"
        )
    if lower_bound_games > policy.maximum_games:
        raise TemporalEvidenceStoreError(
            "manifest minimum games exceed store policy before adapter replay"
        )
    if 2 * lower_bound_games > policy.maximum_decisions:
        raise TemporalEvidenceStoreError(
            "manifest minimum decisions exceed store policy before adapter replay"
        )


def _build_store_plan_and_bytes(
    manifest_path: Path,
    output_directory: Path,
    *,
    policy: TemporalEvidenceStorePolicy,
) -> tuple[TemporalEvidenceStorePlan, bytes]:
    if type(policy) is not TemporalEvidenceStorePolicy:
        raise TemporalEvidenceStoreError("temporal store policy must be exact typed")
    policy.__post_init__()
    if (
        not isinstance(manifest_path, Path)
        or not manifest_path.is_absolute()
        or manifest_path != manifest_path.resolve(strict=False)
    ):
        raise TemporalEvidenceStoreError("temporal store manifest path must be canonical absolute")
    _require_private_directory(output_directory)
    _preflight_manifest_bounds(manifest_path, policy)
    try:
        adapter = _build_cohort_temporal_source_adapter(
            manifest_path,
            policy=DEFAULT_TEMPORAL_SOURCE_ADAPTER_POLICY,
        )
    except CohortTemporalSourceAdapterError as exc:
        raise TemporalEvidenceStoreError(
            "temporal store source-adapter replay failed"
        ) from exc
    coverage = adapter.coverage
    if coverage.acquisition_lineage_count > policy.maximum_lineages:
        raise TemporalEvidenceStoreError("temporal store lineages exceed policy")
    if coverage.canonical_game_count > policy.maximum_games:
        raise TemporalEvidenceStoreError("temporal store games exceed policy")
    if coverage.decision_count > policy.maximum_decisions:
        raise TemporalEvidenceStoreError("temporal store decisions exceed policy")
    adapter_content = adapter._unchecked_content_mapping()
    adapter_id = semantic_id(COHORT_TEMPORAL_SOURCE_ADAPTER_VERSION, adapter_content)
    identity_content = _store_identity_content(
        adapter_id=adapter_id,
        adapter_policy_id=adapter.policy.policy_id,
        manifest_id=adapter.manifest_id,
        source_inventory_id=adapter.source_inventory_id,
        coverage_id=coverage._coverage_id,
        store_policy_id=policy.policy_id,
        lineage_count=coverage.acquisition_lineage_count,
        game_count=coverage.canonical_game_count,
        decision_count=coverage.decision_count,
    )
    store_id = semantic_id(TEMPORAL_EVIDENCE_STORE_VERSION, identity_content)
    raw = _serialize_store(
        adapter,
        adapter_id=adapter_id,
        store_id=store_id,
        policy=policy,
    )
    plan = TemporalEvidenceStorePlan(
        adapter_id=adapter_id,
        adapter_policy_id=adapter.policy.policy_id,
        manifest_id=adapter.manifest_id,
        source_inventory_id=adapter.source_inventory_id,
        source_adapter_coverage_id=coverage._coverage_id,
        store_policy=policy,
        lineage_count=coverage.acquisition_lineage_count,
        game_count=coverage.canonical_game_count,
        decision_count=coverage.decision_count,
        complete_clock_triplet_count=coverage.complete_clock_triplet_count,
        elapsed_observed_count=coverage.elapsed_observed_count,
        elapsed_missing_count=coverage.elapsed_missing_count,
        player_count=coverage.player_count,
        largest_player_decision_share_ppm=(
            coverage.largest_player_decision_share_ppm
        ),
        player_decision_hhi_ppm=coverage.player_decision_hhi_ppm,
        expected_file_sha256=hashlib.sha256(raw).hexdigest(),
        expected_file_bytes=len(raw),
        _store_id_value=store_id,
        manifest_path=manifest_path,
        output_directory=output_directory,
    )
    return plan, raw


def plan_cohort_temporal_evidence_store_from_file(
    manifest_path: Path,
    output_directory: Path,
    *,
    policy: TemporalEvidenceStorePolicy = DEFAULT_TEMPORAL_EVIDENCE_STORE_POLICY,
) -> TemporalEvidenceStorePlan:
    """Build and verify one zero-write canonical temporal SQLite plan."""

    plan, _ = _build_store_plan_and_bytes(
        manifest_path,
        output_directory,
        policy=policy,
    )
    return plan


def render_temporal_evidence_store_bytes(
    plan: TemporalEvidenceStorePlan,
) -> bytes:
    """Rebuild exact SQLite bytes after complete source replay."""

    if type(plan) is not TemporalEvidenceStorePlan:
        raise TemporalEvidenceStoreError("temporal store render requires exact typed plan")
    try:
        plan.__post_init__()
        rebuilt, raw = _build_store_plan_and_bytes(
            plan.manifest_path,
            plan.output_directory,
            policy=plan.store_policy,
        )
        if plan._unchecked_content_mapping() != rebuilt._unchecked_content_mapping():
            raise TemporalEvidenceStoreError(
                "temporal store render plan differs from complete source replay"
            )
        return raw
    except TemporalEvidenceStoreError:
        raise
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise TemporalEvidenceStoreError(
            "temporal store render plan is structurally invalid"
        ) from exc


def materialize_cohort_temporal_evidence_store_from_file(
    manifest_path: Path,
    output_directory: Path,
    *,
    policy: TemporalEvidenceStorePolicy = DEFAULT_TEMPORAL_EVIDENCE_STORE_POLICY,
    write_output: bool = False,
) -> CohortTemporalEvidenceStoreResult:
    """Dry-run by default; explicitly publish only the canonical SQLite store."""

    if not isinstance(write_output, bool):
        raise TemporalEvidenceStoreError("temporal store write_output must be boolean")
    plan, raw = _build_store_plan_and_bytes(
        manifest_path,
        output_directory,
        policy=policy,
    )
    path = output_directory / plan._unchecked_file_name
    _preflight_optional_file(path, maximum=policy.maximum_store_bytes)
    if write_output:
        def _source_postcondition() -> None:
            replayed_plan, replayed_raw = _build_store_plan_and_bytes(
                manifest_path,
                output_directory,
                policy=policy,
            )
            if (
                replayed_raw != raw
                or replayed_plan._unchecked_content_mapping()
                != plan._unchecked_content_mapping()
            ):
                raise TemporalEvidenceStoreError(
                    "temporal store sources changed during publication"
                )

        _publish_store_bytes(
            path,
            raw,
            maximum=policy.maximum_store_bytes,
            postcondition=_source_postcondition,
        )
        observed = _read_exact_private_file(path, maximum=policy.maximum_store_bytes)
        if observed != raw:
            raise TemporalEvidenceStoreError(
                "temporal store publication failed exact verification"
            )
    return CohortTemporalEvidenceStoreResult(
        plan=plan,
        write_requested=write_output,
        publication_status="verified-present" if write_output else "not-requested",
        file_sha256=plan.expected_file_sha256 if write_output else None,
        file_byte_count=plan.expected_file_bytes if write_output else None,
        store_path=path,
    )


def _materialize_cohort_temporal_evidence_store_mapping_from_file(
    manifest_path: Path,
    output_directory: Path,
    *,
    policy: TemporalEvidenceStorePolicy = DEFAULT_TEMPORAL_EVIDENCE_STORE_POLICY,
    write_output: bool = False,
) -> dict[str, object]:
    """One-build private CLI path; never accepts a caller-supplied DTO."""

    result = materialize_cohort_temporal_evidence_store_from_file(
        manifest_path,
        output_directory,
        policy=policy,
        write_output=write_output,
    )
    content = result._unchecked_content_mapping()
    return {
        "result_id": semantic_id(
            COHORT_TEMPORAL_EVIDENCE_STORE_RESULT_VERSION,
            content,
        ),
        **content,
    }


def validate_temporal_evidence_store_file(
    store_path: Path,
    *,
    manifest_path: Path,
    policy: TemporalEvidenceStorePolicy = DEFAULT_TEMPORAL_EVIDENCE_STORE_POLICY,
) -> TemporalEvidenceStorePlan:
    """Require exact canonical bytes and a complete authenticated source replay."""

    if type(policy) is not TemporalEvidenceStorePolicy:
        raise TemporalEvidenceStoreError("temporal store validation policy must be exact typed")
    policy.__post_init__()
    _preflight_optional_file(store_path, maximum=policy.maximum_store_bytes)
    if not store_path.exists():
        raise TemporalEvidenceStoreError("temporal store file does not exist")
    plan, expected = _build_store_plan_and_bytes(
        manifest_path,
        store_path.parent,
        policy=policy,
    )
    if store_path.name != plan._unchecked_file_name:
        raise TemporalEvidenceStoreError("temporal store file name is not canonical")
    observed = _read_exact_private_file(
        store_path,
        maximum=policy.maximum_store_bytes,
    )
    if observed != expected:
        raise TemporalEvidenceStoreError(
            "temporal store file differs from complete source replay"
        )
    return plan


def validate_temporal_evidence_store_plan(
    plan: TemporalEvidenceStorePlan,
) -> None:
    if type(plan) is not TemporalEvidenceStorePlan:
        raise TemporalEvidenceStoreError("temporal store validation requires exact typed plan")
    plan._validated_content_mapping()


__all__ = [
    "COHORT_TEMPORAL_EVIDENCE_STORE_RESULT_VERSION",
    "DEFAULT_TEMPORAL_EVIDENCE_STORE_POLICY",
    "MAX_TEMPORAL_STORE_BYTES",
    "MIN_TEMPORAL_STORE_BYTES",
    "TEMPORAL_EVIDENCE_STORE_PLAN_VERSION",
    "TEMPORAL_EVIDENCE_STORE_POLICY_VERSION",
    "TEMPORAL_EVIDENCE_STORE_VERSION",
    "CohortTemporalEvidenceStoreResult",
    "TemporalEvidenceStoreError",
    "TemporalEvidenceStorePlan",
    "TemporalEvidenceStorePolicy",
    "materialize_cohort_temporal_evidence_store_from_file",
    "plan_cohort_temporal_evidence_store_from_file",
    "render_temporal_evidence_store_bytes",
    "validate_temporal_evidence_store_file",
    "validate_temporal_evidence_store_plan",
]
