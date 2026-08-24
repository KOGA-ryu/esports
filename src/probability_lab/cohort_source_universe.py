"""Bounded, outcome-blind cohort source-universe and target-chunk planning.

This module authenticates the complete stable-game universe declared by one
cohort manifest, preserves every duplicate source lineage, and partitions
whole canonical game groups into deterministic bounded target chunks.  A
chunk is only a work-membership boundary: it never defines temporal reference
history.  Consumers that calculate as-of-time features must use the full
source-universe receipt and then apply a strictly-earlier clock.

Planning is read-only.  It performs no acquisition, engine work, database
mutation, feature derivation, model fitting, scoring, or holdout inspection.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from typing import Final, Mapping, Sequence

from probability_lab.canonical import (
    _identified_canonical_json_bytes,
    canonical_json,
    semantic_id,
)
from probability_lab.chesscom import CHESSCOM_CLASSIFIER_VERSION
from probability_lab.chesscom_bundle_contracts import ChessComBundleContract
from probability_lab.chesscom_inventory import (
    ChessComInventoryError,
    TrustedChessComMonthBundle,
)
from probability_lab.cohort import (
    MAX_COHORT_MONTHS_PER_PLAYER,
    MAX_COHORT_PLAYERS,
    MAX_COHORT_TOTAL_GAMES,
    MAX_COHORT_TOTAL_POSITIONS,
    CohortManifest,
    CohortSource,
    load_cohort_manifest,
)
from probability_lab.domain import DomainValidationError, parse_utc_text, utc_text
from probability_lab.performance import (
    PerformanceEvidenceError,
    PerformanceSourceExclusion,
    PerformanceSourceSelector,
    ValidatedPerformanceGame,
    ValidatedPerformanceSourceBundle,
    _ValidatedPerformanceInventoryReceipt,
    _performance_source_database_generation,
    _read_validated_performance_source_bundle_with_inventory_receipt,
    _trusted_bundle_with_contract,
)


BOARD_STRUCTURE_CHUNK_POLICY_VERSION: Final = (
    "chess-board-structure-source-chunk-policy-v1"
)
SOURCE_UNIVERSE_BUNDLE_VERSION: Final = (
    "chess-board-structure-source-universe-bundle-v1"
)
SOURCE_UNIVERSE_LINEAGE_VERSION: Final = (
    "chess-board-structure-source-universe-lineage-v1"
)
SOURCE_UNIVERSE_GAME_VERSION: Final = (
    "chess-board-structure-source-universe-game-v1"
)
SOURCE_UNIVERSE_COVERAGE_VERSION: Final = (
    "chess-board-structure-source-universe-coverage-v1"
)
SOURCE_UNIVERSE_RECEIPT_VERSION: Final = (
    "chess-board-structure-source-universe-receipt-v1"
)
TARGET_CHUNK_RECEIPT_VERSION: Final = (
    "chess-board-structure-target-chunk-receipt-v1"
)
PORTABLE_PARTITION_MEMBER_VERSION: Final = (
    "chess-cohort-portable-target-partition-member-v1"
)
PORTABLE_PARTITION_DECISION_VERSION: Final = (
    "chess-cohort-portable-target-partition-decision-v1"
)
PORTABLE_CHUNK_MEMBERSHIP_VERSION: Final = (
    "chess-cohort-portable-target-chunk-membership-v1"
)
SOURCE_CHUNK_PLAN_VERSION: Final = "chess-board-structure-source-chunk-plan-v1"

MAX_UNIVERSE_BUNDLES: Final = MAX_COHORT_PLAYERS * MAX_COHORT_MONTHS_PER_PLAYER
MAX_UNIVERSE_LINEAGES: Final = MAX_COHORT_TOTAL_GAMES
MAX_UNIVERSE_GAMES: Final = MAX_COHORT_TOTAL_GAMES
MAX_UNIVERSE_POSITIONS: Final = MAX_COHORT_TOTAL_POSITIONS
MAX_UNIVERSE_PLIES: Final = MAX_UNIVERSE_POSITIONS
MAX_GAME_PLIES: Final = 700
MAX_GAME_POSITIONS: Final = MAX_GAME_PLIES + 1
MAX_CHUNKS: Final = MAX_UNIVERSE_GAMES
MAX_PLAN_BYTES: Final = 64 * 1024 * 1024
MAX_JSON_DEPTH: Final = 32
MAX_JSON_INTEGER_DIGITS: Final = 19
MAX_TEXT_BYTES: Final = 1_024

DEFAULT_CHUNK_MAX_BUNDLES: Final = 400
DEFAULT_CHUNK_MAX_LINEAGES: Final = 800
DEFAULT_CHUNK_MAX_GAMES: Final = 400
DEFAULT_CHUNK_MAX_PLIES: Final = 280_000
DEFAULT_CHUNK_MAX_POSITIONS: Final = 280_400
DEFAULT_CHUNK_MAX_ESTIMATED_BYTES: Final = 32 * 1024 * 1024

DEFAULT_ESTIMATOR_BASE_BYTES: Final = 256 * 1024
DEFAULT_ESTIMATOR_BYTES_PER_BUNDLE: Final = 4 * 1024
DEFAULT_ESTIMATOR_BYTES_PER_LINEAGE: Final = 2 * 1024
DEFAULT_ESTIMATOR_BYTES_PER_GAME: Final = 64 * 1024
DEFAULT_ESTIMATOR_BYTES_PER_POSITION: Final = 8

SOURCE_REPLAY_STATUSES: Final = ("adapter_excluded", "replayable")
BOARD_POPULATION_STATUSES: Final = (
    "adapter_excluded",
    "population_excluded",
    "admitted",
)
POPULATION_REASON_CODES: Final = (
    "unsupported_nonstandard_start_position",
    "unrated",
    "time_class_not_blitz",
    "time_control_not_exact_180",
)

_SHA_RE: Final = re.compile(r"^[0-9a-f]{64}$")
_IDENTIFIER_RE: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:@/-]{0,255}$")


class BoardStructureChunkPlanError(DomainValidationError):
    """A source replay or bounded chunk plan cannot support a public claim."""


def _integer(value: object, label: str, *, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise BoardStructureChunkPlanError(
            f"{label} must be an integer from {minimum} to {maximum}"
        )
    return value


def _text(value: object, label: str, *, maximum: int = MAX_TEXT_BYTES) -> str:
    if (
        type(value) is not str
        or not value
        or value != value.strip()
        or "\x00" in value
        or any(character in "\r\n" for character in value)
        or len(value.encode("utf-8")) > maximum
    ):
        raise BoardStructureChunkPlanError(f"{label} is not bounded canonical text")
    return value


def _identifier(value: object, label: str, *, prefix: str | None = None) -> str:
    text = _text(value, label, maximum=256)
    if _IDENTIFIER_RE.fullmatch(text) is None:
        raise BoardStructureChunkPlanError(f"{label} is malformed")
    if prefix is not None and (
        not text.startswith(prefix + ":")
        or len(text) != len(prefix) + 65
        or _SHA_RE.fullmatch(text.rsplit(":", 1)[1]) is None
    ):
        raise BoardStructureChunkPlanError(f"{label} is malformed")
    return text


def _sha(value: object, label: str) -> str:
    if type(value) is not str or _SHA_RE.fullmatch(value) is None:
        raise BoardStructureChunkPlanError(f"{label} must be lowercase SHA-256")
    return value


def _aware(value: object, label: str) -> datetime:
    if (
        not isinstance(value, datetime)
        or value.tzinfo is None
        or value.utcoffset() != timezone.utc.utcoffset(value)
    ):
        raise BoardStructureChunkPlanError(f"{label} must use UTC")
    return value


def _optional_text(value: object, label: str) -> str | None:
    if value is None:
        return None
    return _text(value, label)


def _validated_instance(value: object, expected: type, label: str) -> object:
    if type(value) is not expected:
        raise BoardStructureChunkPlanError(f"{label} must be exact {expected.__name__}")
    try:
        value.__post_init__()  # type: ignore[attr-defined]
    except BoardStructureChunkPlanError:
        raise
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise BoardStructureChunkPlanError(f"{label} is structurally invalid") from exc
    return value


def _canonical_ids(
    value: object,
    label: str,
    *,
    maximum: int,
    prefix: str | None = None,
) -> tuple[str, ...]:
    if type(value) is not tuple or len(value) > maximum:
        raise BoardStructureChunkPlanError(f"{label} exceeds its bound")
    output = tuple(_identifier(item, f"{label} item", prefix=prefix) for item in value)
    if output != tuple(sorted(set(output))):
        raise BoardStructureChunkPlanError(f"{label} must be canonical and unique")
    return output


def _ordered_ids(
    value: object,
    label: str,
    *,
    maximum: int,
    prefix: str | None = None,
) -> tuple[str, ...]:
    if type(value) is not tuple or len(value) > maximum:
        raise BoardStructureChunkPlanError(f"{label} exceeds its bound")
    output = tuple(_identifier(item, f"{label} item", prefix=prefix) for item in value)
    if len(set(output)) != len(output):
        raise BoardStructureChunkPlanError(f"{label} must be unique")
    return output


def _hash_mapping(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class BoardStructureChunkPolicy:
    """Frozen source-universe and target-chunk construction choices."""

    population_rules: str = "chess"
    population_rated_required: bool = True
    population_time_class: str = "blitz"
    population_time_control: str = "180"
    source_universe_ordering: str = "event-start-utc-then-source-game-id-v1"
    chunk_assignment: str = "fixed-contiguous-target-ordinal-groups-v1"
    target_membership_scope: str = "exact-rated-blitz-180-replayable-target-v1"
    temporal_reference_scope: str = "full-source-universe-strictly-prior-v1"
    max_universe_bundles: int = MAX_UNIVERSE_BUNDLES
    max_universe_lineages: int = MAX_UNIVERSE_LINEAGES
    max_universe_games: int = MAX_UNIVERSE_GAMES
    max_universe_plies: int = MAX_UNIVERSE_PLIES
    max_universe_positions: int = MAX_UNIVERSE_POSITIONS
    max_chunks: int = MAX_CHUNKS
    max_chunk_bundles: int = DEFAULT_CHUNK_MAX_BUNDLES
    max_chunk_lineages: int = DEFAULT_CHUNK_MAX_LINEAGES
    max_chunk_games: int = DEFAULT_CHUNK_MAX_GAMES
    max_chunk_plies: int = DEFAULT_CHUNK_MAX_PLIES
    max_chunk_positions: int = DEFAULT_CHUNK_MAX_POSITIONS
    max_chunk_estimated_canonical_bytes: int = DEFAULT_CHUNK_MAX_ESTIMATED_BYTES
    estimator_base_bytes: int = DEFAULT_ESTIMATOR_BASE_BYTES
    estimator_bytes_per_bundle: int = DEFAULT_ESTIMATOR_BYTES_PER_BUNDLE
    estimator_bytes_per_lineage: int = DEFAULT_ESTIMATOR_BYTES_PER_LINEAGE
    estimator_bytes_per_game: int = DEFAULT_ESTIMATOR_BYTES_PER_GAME
    estimator_bytes_per_position: int = DEFAULT_ESTIMATOR_BYTES_PER_POSITION
    max_plan_bytes: int = MAX_PLAN_BYTES
    contract_version: str = BOARD_STRUCTURE_CHUNK_POLICY_VERSION

    def __post_init__(self) -> None:
        expected_text = {
            "population_rules": "chess",
            "population_time_class": "blitz",
            "population_time_control": "180",
            "source_universe_ordering": "event-start-utc-then-source-game-id-v1",
            "chunk_assignment": "fixed-contiguous-target-ordinal-groups-v1",
            "target_membership_scope": "exact-rated-blitz-180-replayable-target-v1",
            "temporal_reference_scope": "full-source-universe-strictly-prior-v1",
            "contract_version": BOARD_STRUCTURE_CHUNK_POLICY_VERSION,
        }
        for name, expected in expected_text.items():
            value = getattr(self, name)
            if type(value) is not str or value != expected:
                raise BoardStructureChunkPlanError(f"{name} is unsupported")
        if type(self.population_rated_required) is not bool or not self.population_rated_required:
            raise BoardStructureChunkPlanError("rated population requirement is frozen")
        expected_counts = {
            "max_universe_bundles": MAX_UNIVERSE_BUNDLES,
            "max_universe_lineages": MAX_UNIVERSE_LINEAGES,
            "max_universe_games": MAX_UNIVERSE_GAMES,
            "max_universe_plies": MAX_UNIVERSE_PLIES,
            "max_universe_positions": MAX_UNIVERSE_POSITIONS,
            "max_chunks": MAX_CHUNKS,
            "max_chunk_bundles": DEFAULT_CHUNK_MAX_BUNDLES,
            "max_chunk_lineages": DEFAULT_CHUNK_MAX_LINEAGES,
            "max_chunk_plies": DEFAULT_CHUNK_MAX_PLIES,
            "max_chunk_positions": DEFAULT_CHUNK_MAX_POSITIONS,
            "max_chunk_estimated_canonical_bytes": DEFAULT_CHUNK_MAX_ESTIMATED_BYTES,
            "estimator_base_bytes": DEFAULT_ESTIMATOR_BASE_BYTES,
            "estimator_bytes_per_bundle": DEFAULT_ESTIMATOR_BYTES_PER_BUNDLE,
            "estimator_bytes_per_lineage": DEFAULT_ESTIMATOR_BYTES_PER_LINEAGE,
            "estimator_bytes_per_game": DEFAULT_ESTIMATOR_BYTES_PER_GAME,
            "estimator_bytes_per_position": DEFAULT_ESTIMATOR_BYTES_PER_POSITION,
            "max_plan_bytes": MAX_PLAN_BYTES,
        }
        for name, expected in expected_counts.items():
            value = getattr(self, name)
            if type(value) is not int or value != expected:
                raise BoardStructureChunkPlanError(f"{name} is frozen for v1")
        _integer(
            self.max_chunk_games,
            "maximum target games per chunk",
            minimum=1,
            maximum=DEFAULT_CHUNK_MAX_GAMES,
        )

    def _content_mapping(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    @property
    def policy_id(self) -> str:
        self.__post_init__()
        return semantic_id(BOARD_STRUCTURE_CHUNK_POLICY_VERSION, self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {"policy_id": self.policy_id, **self._content_mapping()}


DEFAULT_BOARD_STRUCTURE_CHUNK_POLICY: Final = BoardStructureChunkPolicy()


def estimate_chunk_canonical_bytes(
    policy: BoardStructureChunkPolicy,
    *,
    bundle_count: int,
    lineage_count: int,
    game_count: int,
    position_count: int,
) -> int:
    """Apply the frozen conservative planning estimator using integer arithmetic."""

    _validated_instance(policy, BoardStructureChunkPolicy, "chunk policy")
    _integer(bundle_count, "estimated bundle count", minimum=0, maximum=policy.max_chunk_bundles)
    _integer(lineage_count, "estimated lineage count", minimum=0, maximum=policy.max_chunk_lineages)
    _integer(game_count, "estimated game count", minimum=0, maximum=policy.max_chunk_games)
    _integer(position_count, "estimated position count", minimum=0, maximum=policy.max_chunk_positions)
    return (
        policy.estimator_base_bytes
        + bundle_count * policy.estimator_bytes_per_bundle
        + lineage_count * policy.estimator_bytes_per_lineage
        + game_count * policy.estimator_bytes_per_game
        + position_count * policy.estimator_bytes_per_position
    )


@dataclass(frozen=True, slots=True)
class SourceUniverseBundleReceipt:
    cohort_player_id: str
    year: int
    month: int
    source_bundle_id: str
    json_acquisition_id: str
    pgn_acquisition_id: str
    json_content_sha256: str
    pgn_content_sha256: str
    json_retrieved_at_utc: datetime
    pgn_retrieved_at_utc: datetime
    bundle_created_at_utc: datetime
    source_contract_id: str
    json_parser_version: str
    pgn_parser_version: str
    trust_contract_version: str
    assessor_version: str
    source_classifier_version: str
    source_replay_strategy: str
    source_scope: str
    full_month_completeness_claimed: bool
    performance_persistence_supported: bool
    bundle_dispositions: tuple[str, ...]
    json_dispositions: tuple[str, ...]
    pgn_dispositions: tuple[str, ...]
    manifest_declared_game_lineage_count: int
    admitted_standard_game_lineage_count: int
    replayable_game_lineage_count: int
    adapter_excluded_game_lineage_count: int
    json_raw_game_count: int
    pgn_raw_game_count: int
    json_quarantined_game_count: int
    pgn_quarantined_game_count: int
    quarantined_source_game_count: int
    chronology_overlap_pair_count: int
    contract_version: str = SOURCE_UNIVERSE_BUNDLE_VERSION

    def __post_init__(self) -> None:
        _identifier(self.cohort_player_id, "bundle cohort player")
        _integer(self.year, "bundle year", minimum=2007, maximum=9999)
        _integer(self.month, "bundle month", minimum=1, maximum=12)
        for value, label, prefix in (
            (self.source_bundle_id, "source bundle ID", "chesscom-month-bundle-v2"),
            (self.json_acquisition_id, "JSON acquisition", "source-observation-v2"),
            (self.pgn_acquisition_id, "PGN acquisition", "source-observation-v2"),
            (self.source_contract_id, "source contract ID", "chesscom-performance-bundle-contract-v1"),
        ):
            _identifier(value, label, prefix=prefix)
        if self.json_acquisition_id == self.pgn_acquisition_id:
            raise BoardStructureChunkPlanError("bundle acquisitions must differ")
        _sha(self.json_content_sha256, "JSON content SHA-256")
        _sha(self.pgn_content_sha256, "PGN content SHA-256")
        for value, label in (
            (self.json_retrieved_at_utc, "JSON retrieval"),
            (self.pgn_retrieved_at_utc, "PGN retrieval"),
            (self.bundle_created_at_utc, "bundle creation"),
        ):
            _aware(value, label)
        if self.bundle_created_at_utc < max(self.json_retrieved_at_utc, self.pgn_retrieved_at_utc):
            raise BoardStructureChunkPlanError("bundle creation predates source retrieval")
        for name in (
            "json_parser_version",
            "pgn_parser_version",
            "trust_contract_version",
            "assessor_version",
            "source_classifier_version",
            "source_replay_strategy",
            "source_scope",
        ):
            _text(getattr(self, name), f"bundle {name}")
        if type(self.full_month_completeness_claimed) is not bool or type(self.performance_persistence_supported) is not bool:
            raise BoardStructureChunkPlanError("bundle contract booleans are invalid")
        for name in ("bundle_dispositions", "json_dispositions", "pgn_dispositions"):
            value = getattr(self, name)
            if (
                type(value) is not tuple
                or any(type(item) is not str for item in value)
                or value != ("candidate", "validated")
            ):
                raise BoardStructureChunkPlanError(f"{name} is not exact")
        for name in (
            "manifest_declared_game_lineage_count",
            "admitted_standard_game_lineage_count",
            "replayable_game_lineage_count",
            "adapter_excluded_game_lineage_count",
            "json_raw_game_count",
            "pgn_raw_game_count",
            "json_quarantined_game_count",
            "pgn_quarantined_game_count",
            "quarantined_source_game_count",
        ):
            minimum = 1 if name in {
                "manifest_declared_game_lineage_count",
                "admitted_standard_game_lineage_count",
                "json_raw_game_count",
                "pgn_raw_game_count",
            } else 0
            _integer(getattr(self, name), f"bundle {name}", minimum=minimum, maximum=10_000)
        maximum_overlap_pairs = (
            self.replayable_game_lineage_count
            * (self.replayable_game_lineage_count - 1)
            // 2
        )
        _integer(
            self.chronology_overlap_pair_count,
            "bundle chronology_overlap_pair_count",
            minimum=0,
            maximum=maximum_overlap_pairs,
        )
        if (
            self.manifest_declared_game_lineage_count != self.admitted_standard_game_lineage_count
            or self.replayable_game_lineage_count + self.adapter_excluded_game_lineage_count
            != self.admitted_standard_game_lineage_count
            or self.json_raw_game_count
            != self.admitted_standard_game_lineage_count + self.json_quarantined_game_count
            or self.pgn_raw_game_count
            != self.admitted_standard_game_lineage_count + self.pgn_quarantined_game_count
        ):
            raise BoardStructureChunkPlanError("bundle coverage is not conserved")
        if (
            type(self.contract_version) is not str
            or self.contract_version != SOURCE_UNIVERSE_BUNDLE_VERSION
        ):
            raise BoardStructureChunkPlanError("source-universe bundle version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "adapter_excluded_game_lineage_count": self.adapter_excluded_game_lineage_count,
            "admitted_standard_game_lineage_count": self.admitted_standard_game_lineage_count,
            "assessor_version": self.assessor_version,
            "bundle_created_at_utc": utc_text(self.bundle_created_at_utc),
            "bundle_dispositions": list(self.bundle_dispositions),
            "chronology_overlap_pair_count": self.chronology_overlap_pair_count,
            "cohort_player_id": self.cohort_player_id,
            "contract_version": self.contract_version,
            "full_month_completeness_claimed": self.full_month_completeness_claimed,
            "json_acquisition_id": self.json_acquisition_id,
            "json_content_sha256": self.json_content_sha256,
            "json_dispositions": list(self.json_dispositions),
            "json_parser_version": self.json_parser_version,
            "json_quarantined_game_count": self.json_quarantined_game_count,
            "json_raw_game_count": self.json_raw_game_count,
            "json_retrieved_at_utc": utc_text(self.json_retrieved_at_utc),
            "manifest_declared_game_lineage_count": self.manifest_declared_game_lineage_count,
            "month": self.month,
            "performance_persistence_supported": self.performance_persistence_supported,
            "pgn_acquisition_id": self.pgn_acquisition_id,
            "pgn_content_sha256": self.pgn_content_sha256,
            "pgn_dispositions": list(self.pgn_dispositions),
            "pgn_parser_version": self.pgn_parser_version,
            "pgn_quarantined_game_count": self.pgn_quarantined_game_count,
            "pgn_raw_game_count": self.pgn_raw_game_count,
            "pgn_retrieved_at_utc": utc_text(self.pgn_retrieved_at_utc),
            "quarantined_source_game_count": self.quarantined_source_game_count,
            "replayable_game_lineage_count": self.replayable_game_lineage_count,
            "source_bundle_id": self.source_bundle_id,
            "source_classifier_version": self.source_classifier_version,
            "source_contract_id": self.source_contract_id,
            "source_replay_strategy": self.source_replay_strategy,
            "source_scope": self.source_scope,
            "trust_contract_version": self.trust_contract_version,
            "year": self.year,
        }

    @property
    def bundle_receipt_id(self) -> str:
        self.__post_init__()
        return semantic_id(SOURCE_UNIVERSE_BUNDLE_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"bundle_receipt_id": self.bundle_receipt_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class SourceUniverseLineageReceipt:
    cohort_player_id: str
    bundle_receipt_id: str
    source_game_id: str
    source_replay_status: str
    json_acquisition_id: str
    pgn_acquisition_id: str
    json_retrieved_at_utc: datetime
    pgn_retrieved_at_utc: datetime
    game_end_utc: datetime
    source_available_at_utc: datetime
    contract_version: str = SOURCE_UNIVERSE_LINEAGE_VERSION

    def __post_init__(self) -> None:
        _identifier(self.cohort_player_id, "lineage cohort player")
        _identifier(self.bundle_receipt_id, "lineage bundle receipt", prefix=SOURCE_UNIVERSE_BUNDLE_VERSION)
        _identifier(self.source_game_id, "lineage source game", prefix="chesscom-game-v1")
        _text(self.source_replay_status, "lineage replay status")
        if self.source_replay_status not in SOURCE_REPLAY_STATUSES:
            raise BoardStructureChunkPlanError("lineage replay status is unsupported")
        _identifier(self.json_acquisition_id, "lineage JSON acquisition", prefix="source-observation-v2")
        _identifier(self.pgn_acquisition_id, "lineage PGN acquisition", prefix="source-observation-v2")
        for value, label in (
            (self.json_retrieved_at_utc, "lineage JSON retrieval"),
            (self.pgn_retrieved_at_utc, "lineage PGN retrieval"),
            (self.game_end_utc, "lineage game end"),
            (self.source_available_at_utc, "lineage source availability"),
        ):
            _aware(value, label)
        if self.source_available_at_utc != max(
            self.game_end_utc,
            self.json_retrieved_at_utc,
            self.pgn_retrieved_at_utc,
        ):
            raise BoardStructureChunkPlanError("lineage availability is not exact")
        if (
            type(self.contract_version) is not str
            or self.contract_version != SOURCE_UNIVERSE_LINEAGE_VERSION
        ):
            raise BoardStructureChunkPlanError("source-universe lineage version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "bundle_receipt_id": self.bundle_receipt_id,
            "cohort_player_id": self.cohort_player_id,
            "contract_version": self.contract_version,
            "game_end_utc": utc_text(self.game_end_utc),
            "json_acquisition_id": self.json_acquisition_id,
            "json_retrieved_at_utc": utc_text(self.json_retrieved_at_utc),
            "pgn_acquisition_id": self.pgn_acquisition_id,
            "pgn_retrieved_at_utc": utc_text(self.pgn_retrieved_at_utc),
            "source_available_at_utc": utc_text(self.source_available_at_utc),
            "source_game_id": self.source_game_id,
            "source_replay_status": self.source_replay_status,
        }

    @property
    def lineage_receipt_id(self) -> str:
        self.__post_init__()
        return semantic_id(SOURCE_UNIVERSE_LINEAGE_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"lineage_receipt_id": self.lineage_receipt_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class SourceUniverseGame:
    source_game_id: str
    event_start_utc: datetime
    game_end_utc: datetime
    source_replay_status: str
    board_structure_population_status: str
    reason_code: str | None
    source_facts_sha256: str
    white_player_id: str | None
    black_player_id: str | None
    rules: str | None
    rated: bool | None
    time_class: str | None
    time_control: str | None
    ply_count: int
    position_count: int
    uci_mainline_sha256: str | None
    lineage_receipt_ids: tuple[str, ...]
    supporting_bundle_receipt_ids: tuple[str, ...]
    contract_version: str = SOURCE_UNIVERSE_GAME_VERSION

    def __post_init__(self) -> None:
        _identifier(self.source_game_id, "universe source game", prefix="chesscom-game-v1")
        _aware(self.event_start_utc, "universe game start")
        _aware(self.game_end_utc, "universe game end")
        if self.event_start_utc >= self.game_end_utc:
            raise BoardStructureChunkPlanError("universe game chronology is invalid")
        _text(self.source_replay_status, "universe game replay status")
        _text(
            self.board_structure_population_status,
            "universe game population status",
        )
        _optional_text(self.reason_code, "universe game reason code")
        if self.source_replay_status not in SOURCE_REPLAY_STATUSES:
            raise BoardStructureChunkPlanError("universe game replay status is unsupported")
        if self.board_structure_population_status not in BOARD_POPULATION_STATUSES:
            raise BoardStructureChunkPlanError("universe game population status is unsupported")
        _sha(self.source_facts_sha256, "source facts SHA-256")
        lineages = _canonical_ids(
            self.lineage_receipt_ids,
            "game lineage receipts",
            maximum=MAX_UNIVERSE_LINEAGES,
            prefix=SOURCE_UNIVERSE_LINEAGE_VERSION,
        )
        bundles = _canonical_ids(
            self.supporting_bundle_receipt_ids,
            "game supporting bundles",
            maximum=MAX_UNIVERSE_BUNDLES,
            prefix=SOURCE_UNIVERSE_BUNDLE_VERSION,
        )
        if not lineages or not bundles:
            raise BoardStructureChunkPlanError("universe game requires source lineage")
        if self.source_replay_status == "adapter_excluded":
            if (
                self.board_structure_population_status != "adapter_excluded"
                or self.reason_code != "unsupported_nonstandard_start_position"
                or any(value is not None for value in (
                    self.white_player_id,
                    self.black_player_id,
                    self.rules,
                    self.rated,
                    self.time_class,
                    self.time_control,
                    self.uci_mainline_sha256,
                ))
                or self.ply_count != 0
                or self.position_count != 0
            ):
                raise BoardStructureChunkPlanError("adapter-excluded game fields are inconsistent")
        else:
            if self.board_structure_population_status == "adapter_excluded":
                raise BoardStructureChunkPlanError("replayable game cannot be adapter-excluded")
            for value, label in (
                (self.white_player_id, "white player"),
                (self.black_player_id, "black player"),
                (self.rules, "rules"),
                (self.time_class, "time class"),
                (self.time_control, "time control"),
            ):
                _text(value, label)  # type: ignore[arg-type]
            if self.white_player_id == self.black_player_id or type(self.rated) is not bool:
                raise BoardStructureChunkPlanError("replayable player or rated field is invalid")
            if self.rules != "chess":
                raise BoardStructureChunkPlanError("replayable source rules are unsupported")
            _sha(self.uci_mainline_sha256, "UCI mainline SHA-256")
            _integer(self.ply_count, "game ply count", minimum=0, maximum=MAX_GAME_PLIES)
            _integer(self.position_count, "game position count", minimum=1, maximum=MAX_GAME_POSITIONS)
            if self.position_count != self.ply_count + 1:
                raise BoardStructureChunkPlanError("game position count is not exact")
            expected_reason = {
                "admitted": None,
                "population_excluded": self.reason_code,
            }.get(self.board_structure_population_status)
            if self.board_structure_population_status == "admitted":
                if (
                    self.reason_code is not None
                    or not self.rated
                    or self.time_class != "blitz"
                    or self.time_control != "180"
                ):
                    raise BoardStructureChunkPlanError("admitted game differs from exact target population")
            else:
                frozen_reason = (
                    "unrated"
                    if not self.rated
                    else "time_class_not_blitz"
                    if self.time_class != "blitz"
                    else "time_control_not_exact_180"
                    if self.time_control != "180"
                    else None
                )
                if expected_reason not in POPULATION_REASON_CODES[1:] or self.reason_code != frozen_reason:
                    raise BoardStructureChunkPlanError("population exclusion reason is not exact")
        if (
            type(self.contract_version) is not str
            or self.contract_version != SOURCE_UNIVERSE_GAME_VERSION
        ):
            raise BoardStructureChunkPlanError("source-universe game version is unsupported")

    @property
    def ordering_key(self) -> tuple[datetime, str]:
        return self.event_start_utc, self.source_game_id

    def _content_mapping(self) -> dict[str, object]:
        return {
            "black_player_id": self.black_player_id,
            "board_structure_population_status": self.board_structure_population_status,
            "contract_version": self.contract_version,
            "event_start_utc": utc_text(self.event_start_utc),
            "game_end_utc": utc_text(self.game_end_utc),
            "lineage_receipt_ids": list(self.lineage_receipt_ids),
            "ply_count": self.ply_count,
            "position_count": self.position_count,
            "rated": self.rated,
            "reason_code": self.reason_code,
            "rules": self.rules,
            "source_facts_sha256": self.source_facts_sha256,
            "source_game_id": self.source_game_id,
            "source_replay_status": self.source_replay_status,
            "supporting_bundle_receipt_ids": list(self.supporting_bundle_receipt_ids),
            "time_class": self.time_class,
            "time_control": self.time_control,
            "uci_mainline_sha256": self.uci_mainline_sha256,
            "white_player_id": self.white_player_id,
        }

    @property
    def universe_game_id(self) -> str:
        self.__post_init__()
        return semantic_id(SOURCE_UNIVERSE_GAME_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"universe_game_id": self.universe_game_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class SourceUniverseCoverage:
    source_bundle_count: int
    admitted_standard_game_lineage_count: int
    replayable_game_lineage_count: int
    board_population_admitted_game_lineage_count: int
    board_population_excluded_game_lineage_count: int
    adapter_excluded_game_lineage_count: int
    duplicate_game_lineage_count: int
    unique_game_count: int
    replayable_game_count: int
    adapter_excluded_game_count: int
    board_population_admitted_game_count: int
    board_population_excluded_game_count: int
    total_replayable_ply_count: int
    total_replayable_position_count: int
    quarantined_source_game_count: int
    contract_version: str = SOURCE_UNIVERSE_COVERAGE_VERSION

    def __post_init__(self) -> None:
        for name, maximum in (
            ("source_bundle_count", MAX_UNIVERSE_BUNDLES),
            ("admitted_standard_game_lineage_count", MAX_UNIVERSE_LINEAGES),
            ("replayable_game_lineage_count", MAX_UNIVERSE_LINEAGES),
            ("board_population_admitted_game_lineage_count", MAX_UNIVERSE_LINEAGES),
            ("board_population_excluded_game_lineage_count", MAX_UNIVERSE_LINEAGES),
            ("adapter_excluded_game_lineage_count", MAX_UNIVERSE_LINEAGES),
            ("duplicate_game_lineage_count", MAX_UNIVERSE_LINEAGES),
            ("unique_game_count", MAX_UNIVERSE_GAMES),
            ("replayable_game_count", MAX_UNIVERSE_GAMES),
            ("adapter_excluded_game_count", MAX_UNIVERSE_GAMES),
            ("board_population_admitted_game_count", MAX_UNIVERSE_GAMES),
            ("board_population_excluded_game_count", MAX_UNIVERSE_GAMES),
            ("total_replayable_ply_count", MAX_UNIVERSE_PLIES),
            ("total_replayable_position_count", MAX_UNIVERSE_POSITIONS),
            ("quarantined_source_game_count", MAX_UNIVERSE_LINEAGES),
        ):
            minimum = 1 if name in {
                "source_bundle_count",
                "admitted_standard_game_lineage_count",
                "unique_game_count",
            } else 0
            _integer(getattr(self, name), name, minimum=minimum, maximum=maximum)
        if (
            self.replayable_game_lineage_count + self.adapter_excluded_game_lineage_count
            != self.admitted_standard_game_lineage_count
            or self.board_population_admitted_game_lineage_count
            + self.board_population_excluded_game_lineage_count
            != self.replayable_game_lineage_count
            or self.replayable_game_count + self.adapter_excluded_game_count
            != self.unique_game_count
            or self.board_population_admitted_game_count + self.board_population_excluded_game_count
            != self.replayable_game_count
            or self.duplicate_game_lineage_count
            != self.admitted_standard_game_lineage_count - self.unique_game_count
        ):
            raise BoardStructureChunkPlanError("source-universe coverage is not conserved")
        if (
            type(self.contract_version) is not str
            or self.contract_version != SOURCE_UNIVERSE_COVERAGE_VERSION
        ):
            raise BoardStructureChunkPlanError("source-universe coverage version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    @property
    def coverage_id(self) -> str:
        self.__post_init__()
        return semantic_id(SOURCE_UNIVERSE_COVERAGE_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"coverage_id": self.coverage_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class BoardStructureSourceUniverseReceipt:
    cohort_key: str
    tracked_player_ids: tuple[str, ...]
    ordering_rule: str
    source_scope: str
    duplicate_lineage_policy: str
    adapter_exclusion_policy: str
    bundles: tuple[SourceUniverseBundleReceipt, ...]
    lineages: tuple[SourceUniverseLineageReceipt, ...]
    games: tuple[SourceUniverseGame, ...]
    coverage: SourceUniverseCoverage
    contract_version: str = SOURCE_UNIVERSE_RECEIPT_VERSION

    def __post_init__(self) -> None:
        _text(self.cohort_key, "source-universe cohort key", maximum=128)
        players = _canonical_ids(self.tracked_player_ids, "tracked players", maximum=MAX_COHORT_PLAYERS)
        if not players:
            raise BoardStructureChunkPlanError("source universe requires tracked players")
        expected = {
            "ordering_rule": "event-start-utc-then-source-game-id-v1",
            "source_scope": "complete-admitted-standard-source-universe-v1",
            "duplicate_lineage_policy": "preserve-all-and-refuse-factual-conflict-v1",
            "adapter_exclusion_policy": "typed-zero-ply-whole-game-group-v1",
        }
        for name, value in expected.items():
            actual = getattr(self, name)
            if type(actual) is not str or actual != value:
                raise BoardStructureChunkPlanError(f"source-universe {name} is unsupported")
        if type(self.bundles) is not tuple or not 1 <= len(self.bundles) <= MAX_UNIVERSE_BUNDLES:
            raise BoardStructureChunkPlanError("source-universe bundle count is outside bound")
        if type(self.lineages) is not tuple or not 1 <= len(self.lineages) <= MAX_UNIVERSE_LINEAGES:
            raise BoardStructureChunkPlanError("source-universe lineage count is outside bound")
        if type(self.games) is not tuple or not 1 <= len(self.games) <= MAX_UNIVERSE_GAMES:
            raise BoardStructureChunkPlanError("source-universe game count is outside bound")
        for item in self.bundles:
            _validated_instance(item, SourceUniverseBundleReceipt, "source-universe bundle")
        for item in self.lineages:
            _validated_instance(item, SourceUniverseLineageReceipt, "source-universe lineage")
        for item in self.games:
            _validated_instance(item, SourceUniverseGame, "source-universe game")
        expected_bundles = tuple(sorted(self.bundles, key=lambda item: (
            item.cohort_player_id, item.year, item.month, item.source_bundle_id
        )))
        if self.bundles != expected_bundles or len({item.bundle_receipt_id for item in self.bundles}) != len(self.bundles):
            raise BoardStructureChunkPlanError("source-universe bundles are not canonical and unique")
        expected_lineages = tuple(sorted(self.lineages, key=lambda item: item.lineage_receipt_id))
        if self.lineages != expected_lineages or len({item.lineage_receipt_id for item in self.lineages}) != len(self.lineages):
            raise BoardStructureChunkPlanError("source-universe lineages are not canonical and unique")
        if self.games != tuple(sorted(self.games, key=lambda item: item.ordering_key)) or len({item.source_game_id for item in self.games}) != len(self.games):
            raise BoardStructureChunkPlanError("source-universe games are not canonical and unique")
        bundles = {item.bundle_receipt_id: item for item in self.bundles}
        lineages = {item.lineage_receipt_id: item for item in self.lineages}
        used_lineages: set[str] = set()
        for game in self.games:
            rows = [lineages.get(item) for item in game.lineage_receipt_ids]
            if any(item is None for item in rows):
                raise BoardStructureChunkPlanError("game references unknown lineage")
            typed_rows = [item for item in rows if item is not None]
            if any(
                item.source_game_id != game.source_game_id
                or item.source_replay_status != game.source_replay_status
                or item.bundle_receipt_id not in game.supporting_bundle_receipt_ids
                for item in typed_rows
            ):
                raise BoardStructureChunkPlanError("game and lineage receipts disagree")
            if {item.bundle_receipt_id for item in typed_rows} != set(game.supporting_bundle_receipt_ids):
                raise BoardStructureChunkPlanError("game supporting bundles are not exact")
            used_lineages.update(game.lineage_receipt_ids)
        if used_lineages != set(lineages):
            raise BoardStructureChunkPlanError("source-universe lineage coverage is incomplete")
        for lineage in self.lineages:
            bundle = bundles.get(lineage.bundle_receipt_id)
            if (
                bundle is None
                or bundle.cohort_player_id != lineage.cohort_player_id
                or bundle.json_acquisition_id != lineage.json_acquisition_id
                or bundle.pgn_acquisition_id != lineage.pgn_acquisition_id
                or bundle.json_retrieved_at_utc != lineage.json_retrieved_at_utc
                or bundle.pgn_retrieved_at_utc != lineage.pgn_retrieved_at_utc
            ):
                raise BoardStructureChunkPlanError("lineage differs from bundle provenance")
        for bundle_id, bundle in bundles.items():
            rows = tuple(
                item for item in self.lineages if item.bundle_receipt_id == bundle_id
            )
            if (
                len(rows) != bundle.admitted_standard_game_lineage_count
                or sum(item.source_replay_status == "replayable" for item in rows)
                != bundle.replayable_game_lineage_count
                or sum(item.source_replay_status == "adapter_excluded" for item in rows)
                != bundle.adapter_excluded_game_lineage_count
            ):
                raise BoardStructureChunkPlanError(
                    "bundle and source-universe lineage counts disagree"
                )
        if set(players) != {item.cohort_player_id for item in self.bundles}:
            raise BoardStructureChunkPlanError("tracked players differ from source bundles")
        _validated_instance(self.coverage, SourceUniverseCoverage, "source-universe coverage")
        replayable_games = tuple(item for item in self.games if item.source_replay_status == "replayable")
        adapter_games = tuple(item for item in self.games if item.source_replay_status == "adapter_excluded")
        expected_coverage = {
            "source_bundle_count": len(self.bundles),
            "admitted_standard_game_lineage_count": len(self.lineages),
            "replayable_game_lineage_count": sum(item.source_replay_status == "replayable" for item in self.lineages),
            "board_population_admitted_game_lineage_count": sum(
                len(item.lineage_receipt_ids)
                for item in self.games
                if item.board_structure_population_status == "admitted"
            ),
            "board_population_excluded_game_lineage_count": sum(
                len(item.lineage_receipt_ids)
                for item in self.games
                if item.board_structure_population_status == "population_excluded"
            ),
            "adapter_excluded_game_lineage_count": sum(item.source_replay_status == "adapter_excluded" for item in self.lineages),
            "duplicate_game_lineage_count": len(self.lineages) - len(self.games),
            "unique_game_count": len(self.games),
            "replayable_game_count": len(replayable_games),
            "adapter_excluded_game_count": len(adapter_games),
            "board_population_admitted_game_count": sum(item.board_structure_population_status == "admitted" for item in self.games),
            "board_population_excluded_game_count": sum(item.board_structure_population_status == "population_excluded" for item in self.games),
            "total_replayable_ply_count": sum(item.ply_count for item in replayable_games),
            "total_replayable_position_count": sum(item.position_count for item in replayable_games),
            "quarantined_source_game_count": sum(item.quarantined_source_game_count for item in self.bundles),
        }
        for name, value in expected_coverage.items():
            if getattr(self.coverage, name) != value:
                raise BoardStructureChunkPlanError(f"coverage {name} differs from universe")
        if (
            type(self.contract_version) is not str
            or self.contract_version != SOURCE_UNIVERSE_RECEIPT_VERSION
        ):
            raise BoardStructureChunkPlanError("source-universe receipt version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "adapter_exclusion_policy": self.adapter_exclusion_policy,
            "bundles": [item._mapping() for item in self.bundles],
            "cohort_key": self.cohort_key,
            "contract_version": self.contract_version,
            "coverage": self.coverage._mapping(),
            "duplicate_lineage_policy": self.duplicate_lineage_policy,
            "games": [item._mapping() for item in self.games],
            "lineages": [item._mapping() for item in self.lineages],
            "ordering_rule": self.ordering_rule,
            "source_scope": self.source_scope,
            "tracked_player_ids": list(self.tracked_player_ids),
        }

    @property
    def source_universe_id(self) -> str:
        self.__post_init__()
        return semantic_id(SOURCE_UNIVERSE_RECEIPT_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"source_universe_id": self.source_universe_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class CohortPortablePartitionMember:
    """Path-, acquisition-, result-, and postgame-rating-neutral decision row."""

    source_game_id: str
    event_start_utc: datetime
    source_replay_status: str
    target_status: str
    reason_code: str | None
    contract_version: str = PORTABLE_PARTITION_MEMBER_VERSION

    def __post_init__(self) -> None:
        _identifier(self.source_game_id, "portable partition source game", prefix="chesscom-game-v1")
        _aware(self.event_start_utc, "portable partition event start")
        _text(self.source_replay_status, "portable partition replay status")
        _text(self.target_status, "portable partition target status")
        _optional_text(self.reason_code, "portable partition reason code")
        if self.source_replay_status not in SOURCE_REPLAY_STATUSES:
            raise BoardStructureChunkPlanError("portable partition replay status is unsupported")
        if self.target_status not in {"target", "non_target", "adapter_excluded"}:
            raise BoardStructureChunkPlanError("portable partition target status is unsupported")
        if self.target_status == "target":
            if self.source_replay_status != "replayable" or self.reason_code is not None:
                raise BoardStructureChunkPlanError("portable target row is inconsistent")
        elif self.target_status == "non_target":
            if self.source_replay_status != "replayable" or self.reason_code not in POPULATION_REASON_CODES[1:]:
                raise BoardStructureChunkPlanError("portable non-target row is inconsistent")
        elif (
            self.source_replay_status != "adapter_excluded"
            or self.reason_code != "unsupported_nonstandard_start_position"
        ):
            raise BoardStructureChunkPlanError("portable adapter-excluded row is inconsistent")
        if (
            type(self.contract_version) is not str
            or self.contract_version != PORTABLE_PARTITION_MEMBER_VERSION
        ):
            raise BoardStructureChunkPlanError("portable partition member version is unsupported")

    @property
    def ordering_key(self) -> tuple[datetime, str]:
        return self.event_start_utc, self.source_game_id

    def _content_mapping(self) -> dict[str, object]:
        return {
            "contract_version": self.contract_version,
            "event_start_utc": utc_text(self.event_start_utc),
            "reason_code": self.reason_code,
            "source_game_id": self.source_game_id,
            "source_replay_status": self.source_replay_status,
            "target_status": self.target_status,
        }

    @property
    def portable_member_id(self) -> str:
        self.__post_init__()
        return semantic_id(PORTABLE_PARTITION_MEMBER_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"portable_member_id": self.portable_member_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class CohortPortableTargetPartitionDecision:
    """Portable target/non-target decision and fixed-ordinal target memberships."""

    policy_id: str
    ordering_rule: str
    assignment_rule: str
    target_membership_scope: str
    maximum_target_games_per_chunk: int
    members: tuple[CohortPortablePartitionMember, ...]
    target_chunk_source_game_ids: tuple[tuple[str, ...], ...]
    contract_version: str = PORTABLE_PARTITION_DECISION_VERSION

    def __post_init__(self) -> None:
        _identifier(self.policy_id, "portable partition policy", prefix=BOARD_STRUCTURE_CHUNK_POLICY_VERSION)
        _text(self.ordering_rule, "portable partition ordering rule")
        _text(self.assignment_rule, "portable partition assignment rule")
        _text(self.target_membership_scope, "portable target membership scope")
        if self.ordering_rule != "event-start-utc-then-source-game-id-v1":
            raise BoardStructureChunkPlanError("portable partition ordering rule is unsupported")
        if self.assignment_rule != "fixed-contiguous-target-ordinal-groups-v1":
            raise BoardStructureChunkPlanError("portable partition assignment rule is unsupported")
        if self.target_membership_scope != "exact-rated-blitz-180-replayable-target-v1":
            raise BoardStructureChunkPlanError("portable target scope is unsupported")
        _integer(
            self.maximum_target_games_per_chunk,
            "portable maximum target games per chunk",
            minimum=1,
            maximum=DEFAULT_CHUNK_MAX_GAMES,
        )
        if type(self.members) is not tuple or not 1 <= len(self.members) <= MAX_UNIVERSE_GAMES:
            raise BoardStructureChunkPlanError("portable partition members exceed bound")
        for member in self.members:
            _validated_instance(member, CohortPortablePartitionMember, "portable partition member")
        if self.members != tuple(sorted(self.members, key=lambda item: item.ordering_key)) or len({item.source_game_id for item in self.members}) != len(self.members):
            raise BoardStructureChunkPlanError("portable partition members are not canonical and unique")
        target_ids = tuple(item.source_game_id for item in self.members if item.target_status == "target")
        expected_chunks = tuple(
            target_ids[index : index + self.maximum_target_games_per_chunk]
            for index in range(0, len(target_ids), self.maximum_target_games_per_chunk)
        )
        if (
            type(self.target_chunk_source_game_ids) is not tuple
            or any(type(item) is not tuple for item in self.target_chunk_source_game_ids)
            or not expected_chunks
            or self.target_chunk_source_game_ids != expected_chunks
        ):
            raise BoardStructureChunkPlanError("portable target chunks differ from fixed ordinal grouping")
        if (
            type(self.contract_version) is not str
            or self.contract_version != PORTABLE_PARTITION_DECISION_VERSION
        ):
            raise BoardStructureChunkPlanError("portable partition decision version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "assignment_rule": self.assignment_rule,
            "contract_version": self.contract_version,
            "maximum_target_games_per_chunk": self.maximum_target_games_per_chunk,
            "members": [item._mapping() for item in self.members],
            "ordering_rule": self.ordering_rule,
            "policy_id": self.policy_id,
            "target_chunk_source_game_ids": [list(item) for item in self.target_chunk_source_game_ids],
            "target_membership_scope": self.target_membership_scope,
        }

    @property
    def partition_decision_id(self) -> str:
        self.__post_init__()
        return semantic_id(PORTABLE_PARTITION_DECISION_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"partition_decision_id": self.partition_decision_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class BoardStructureTargetChunkReceipt:
    source_universe_id: str
    policy_id: str
    partition_decision_id: str
    portable_membership_id: str
    chunk_index: int
    previous_chunk_receipt_id: str | None
    member_universe_game_ids: tuple[str, ...]
    member_source_game_ids: tuple[str, ...]
    supporting_bundle_receipt_ids: tuple[str, ...]
    lineage_receipt_ids: tuple[str, ...]
    first_event_start_utc: datetime
    first_source_game_id: str
    last_event_start_utc: datetime
    last_source_game_id: str
    game_count: int
    replayable_game_count: int
    adapter_excluded_game_count: int
    board_population_admitted_game_count: int
    board_population_excluded_game_count: int
    lineage_count: int
    bundle_count: int
    ply_count: int
    position_count: int
    estimated_canonical_bytes: int
    target_membership_scope: str
    temporal_reference_scope: str
    reference_history_universe_id: str
    chunk_membership_may_define_reference_history: bool
    contract_version: str = TARGET_CHUNK_RECEIPT_VERSION

    def __post_init__(self) -> None:
        _identifier(self.source_universe_id, "chunk source universe", prefix=SOURCE_UNIVERSE_RECEIPT_VERSION)
        _identifier(self.policy_id, "chunk policy ID", prefix=BOARD_STRUCTURE_CHUNK_POLICY_VERSION)
        _identifier(self.partition_decision_id, "chunk partition decision", prefix=PORTABLE_PARTITION_DECISION_VERSION)
        _identifier(self.portable_membership_id, "chunk portable membership", prefix=PORTABLE_CHUNK_MEMBERSHIP_VERSION)
        _integer(self.chunk_index, "chunk index", minimum=0, maximum=MAX_CHUNKS - 1)
        if self.previous_chunk_receipt_id is not None:
            _identifier(self.previous_chunk_receipt_id, "previous chunk receipt", prefix=TARGET_CHUNK_RECEIPT_VERSION)
        game_ids = _ordered_ids(
            self.member_source_game_ids,
            "chunk source games",
            maximum=DEFAULT_CHUNK_MAX_GAMES,
            prefix="chesscom-game-v1",
        )
        if not game_ids:
            raise BoardStructureChunkPlanError("chunk cannot be empty")
        universe_ids = _ordered_ids(
            self.member_universe_game_ids,
            "chunk universe games",
            maximum=DEFAULT_CHUNK_MAX_GAMES,
            prefix=SOURCE_UNIVERSE_GAME_VERSION,
        )
        bundles = _canonical_ids(
            self.supporting_bundle_receipt_ids,
            "chunk supporting bundles",
            maximum=DEFAULT_CHUNK_MAX_BUNDLES,
            prefix=SOURCE_UNIVERSE_BUNDLE_VERSION,
        )
        lineages = _canonical_ids(
            self.lineage_receipt_ids,
            "chunk lineages",
            maximum=DEFAULT_CHUNK_MAX_LINEAGES,
            prefix=SOURCE_UNIVERSE_LINEAGE_VERSION,
        )
        if len(universe_ids) != len(game_ids) or not bundles or not lineages:
            raise BoardStructureChunkPlanError("chunk membership cardinality is invalid")
        expected_portable_membership_id = semantic_id(
            PORTABLE_CHUNK_MEMBERSHIP_VERSION,
            {
                "chunk_index": self.chunk_index,
                "member_source_game_ids": list(game_ids),
                "partition_decision_id": self.partition_decision_id,
            },
        )
        if self.portable_membership_id != expected_portable_membership_id:
            raise BoardStructureChunkPlanError("portable chunk membership identity is invalid")
        _aware(self.first_event_start_utc, "chunk first event")
        _aware(self.last_event_start_utc, "chunk last event")
        _identifier(self.first_source_game_id, "chunk first source game", prefix="chesscom-game-v1")
        _identifier(self.last_source_game_id, "chunk last source game", prefix="chesscom-game-v1")
        if (self.first_event_start_utc, self.first_source_game_id) > (self.last_event_start_utc, self.last_source_game_id):
            raise BoardStructureChunkPlanError("chunk key range is inverted")
        for name, maximum in (
            ("game_count", DEFAULT_CHUNK_MAX_GAMES),
            ("replayable_game_count", DEFAULT_CHUNK_MAX_GAMES),
            ("adapter_excluded_game_count", DEFAULT_CHUNK_MAX_GAMES),
            ("board_population_admitted_game_count", DEFAULT_CHUNK_MAX_GAMES),
            ("board_population_excluded_game_count", DEFAULT_CHUNK_MAX_GAMES),
            ("lineage_count", DEFAULT_CHUNK_MAX_LINEAGES),
            ("bundle_count", DEFAULT_CHUNK_MAX_BUNDLES),
            ("ply_count", DEFAULT_CHUNK_MAX_PLIES),
            ("position_count", DEFAULT_CHUNK_MAX_POSITIONS),
            ("estimated_canonical_bytes", DEFAULT_CHUNK_MAX_ESTIMATED_BYTES),
        ):
            minimum = 1 if name in {"game_count", "lineage_count", "bundle_count", "estimated_canonical_bytes"} else 0
            _integer(getattr(self, name), f"chunk {name}", minimum=minimum, maximum=maximum)
        if (
            self.game_count != len(game_ids)
            or self.lineage_count != len(lineages)
            or self.bundle_count != len(bundles)
            or self.replayable_game_count != self.game_count
            or self.adapter_excluded_game_count != 0
            or self.board_population_admitted_game_count != self.game_count
            or self.board_population_excluded_game_count != 0
        ):
            raise BoardStructureChunkPlanError("chunk counts are not conserved")
        _text(self.target_membership_scope, "chunk target membership scope")
        _text(self.temporal_reference_scope, "chunk temporal reference scope")
        if self.target_membership_scope != "exact-rated-blitz-180-replayable-target-v1" or self.temporal_reference_scope != "full-source-universe-strictly-prior-v1":
            raise BoardStructureChunkPlanError("chunk scope is unsupported")
        if self.reference_history_universe_id != self.source_universe_id:
            raise BoardStructureChunkPlanError("chunk reference history is not the full universe")
        if type(self.chunk_membership_may_define_reference_history) is not bool or self.chunk_membership_may_define_reference_history:
            raise BoardStructureChunkPlanError("chunk membership cannot define reference history")
        if (
            type(self.contract_version) is not str
            or self.contract_version != TARGET_CHUNK_RECEIPT_VERSION
        ):
            raise BoardStructureChunkPlanError("target chunk receipt version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "adapter_excluded_game_count": self.adapter_excluded_game_count,
            "board_population_admitted_game_count": self.board_population_admitted_game_count,
            "board_population_excluded_game_count": self.board_population_excluded_game_count,
            "bundle_count": self.bundle_count,
            "chunk_index": self.chunk_index,
            "chunk_membership_may_define_reference_history": self.chunk_membership_may_define_reference_history,
            "contract_version": self.contract_version,
            "estimated_canonical_bytes": self.estimated_canonical_bytes,
            "first_event_start_utc": utc_text(self.first_event_start_utc),
            "first_source_game_id": self.first_source_game_id,
            "game_count": self.game_count,
            "last_event_start_utc": utc_text(self.last_event_start_utc),
            "last_source_game_id": self.last_source_game_id,
            "lineage_count": self.lineage_count,
            "lineage_receipt_ids": list(self.lineage_receipt_ids),
            "member_source_game_ids": list(self.member_source_game_ids),
            "member_universe_game_ids": list(self.member_universe_game_ids),
            "ply_count": self.ply_count,
            "policy_id": self.policy_id,
            "partition_decision_id": self.partition_decision_id,
            "portable_membership_id": self.portable_membership_id,
            "position_count": self.position_count,
            "previous_chunk_receipt_id": self.previous_chunk_receipt_id,
            "reference_history_universe_id": self.reference_history_universe_id,
            "replayable_game_count": self.replayable_game_count,
            "source_universe_id": self.source_universe_id,
            "supporting_bundle_receipt_ids": list(self.supporting_bundle_receipt_ids),
            "target_membership_scope": self.target_membership_scope,
            "temporal_reference_scope": self.temporal_reference_scope,
        }

    @property
    def chunk_receipt_id(self) -> str:
        self.__post_init__()
        return semantic_id(TARGET_CHUNK_RECEIPT_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"chunk_receipt_id": self.chunk_receipt_id, **self._content_mapping()}


def _claim_boundary() -> dict[str, object]:
    return {
        "artifact_kind": "authenticated-outcome-blind-complete-source-universe-and-bounded-target-chunk-plan",
        "adapter_excluded_games_are_full_universe_only": True,
        "target_chunks_contain_only_exact_rated_blitz_180_replayable_games": True,
        "full_universe_equals_target_union_plus_non_target_plus_adapter_excluded": True,
        "portable_partition_and_membership_ids_exclude_raw_provenance_results_and_postgame_ratings": True,
        "chunks_define_temporal_reference_history": False,
        "database_writes": 0,
        "engine_evaluations_read": 0,
        "engine_processes_started": 0,
        "estimated_canonical_bytes_proves_eventual_board_artifact_size": False,
        "eventual_board_consumer_must_enforce_final_32_mib_byte_cap": True,
        "feature_evidence_derived": False,
        "full_source_replay_required_for_public_validation": True,
        "game_outcomes_or_postgame_ratings_projected": False,
        "holdout_consumed": False,
        "matchup_scores_or_probabilities_emitted": False,
        "model_coefficients_fitted": False,
        "nested_content_ids_are_structural_not_replay_validated_public_claims": True,
        "network_requests": 0,
        "no_reduced_or_synthetic_cohort_manifest_constructed": True,
        "quarantined_source_games_accepted": False,
        "silent_truncation_authorized": False,
        "strictly_prior_consumers_must_use_full_reference_universe": True,
        "temporal_reference_history_materialized": False,
    }


@dataclass(frozen=True, slots=True)
class BoardStructureSourceChunkPlan:
    policy: BoardStructureChunkPolicy
    source_universe: BoardStructureSourceUniverseReceipt
    partition_decision: CohortPortableTargetPartitionDecision
    chunks: tuple[BoardStructureTargetChunkReceipt, ...]
    manifest_path: Path = field(repr=False, compare=False)
    contract_version: str = SOURCE_CHUNK_PLAN_VERSION

    def __post_init__(self) -> None:
        _validated_instance(self.policy, BoardStructureChunkPolicy, "chunk policy")
        _validated_instance(self.source_universe, BoardStructureSourceUniverseReceipt, "source universe")
        _validated_instance(
            self.partition_decision,
            CohortPortableTargetPartitionDecision,
            "portable partition decision",
        )
        if (
            self.partition_decision.policy_id != self.policy.policy_id
            or self.partition_decision.maximum_target_games_per_chunk
            != self.policy.max_chunk_games
        ):
            raise BoardStructureChunkPlanError("portable partition and policy differ")
        if (
            not isinstance(self.manifest_path, Path)
            or not self.manifest_path.is_absolute()
            or self.manifest_path != self.manifest_path.resolve(strict=False)
        ):
            raise BoardStructureChunkPlanError("manifest path must be canonical absolute")
        if type(self.chunks) is not tuple or not 1 <= len(self.chunks) <= self.policy.max_chunks:
            raise BoardStructureChunkPlanError("chunk count is outside policy")
        if len(self.chunks) != len(self.partition_decision.target_chunk_source_game_ids):
            raise BoardStructureChunkPlanError("chunk count differs from portable partition")
        game_by_source = {item.source_game_id: item for item in self.source_universe.games}
        portable_members = tuple(
            CohortPortablePartitionMember(
                source_game_id=item.source_game_id,
                event_start_utc=item.event_start_utc,
                source_replay_status=item.source_replay_status,
                target_status=(
                    "target"
                    if item.board_structure_population_status == "admitted"
                    else "non_target"
                    if item.board_structure_population_status == "population_excluded"
                    else "adapter_excluded"
                ),
                reason_code=item.reason_code,
            )
            for item in self.source_universe.games
        )
        if self.partition_decision.members != portable_members:
            raise BoardStructureChunkPlanError("portable partition differs from source-neutral universe")
        target_sources = {
            item.source_game_id
            for item in self.source_universe.games
            if item.board_structure_population_status == "admitted"
        }
        target_universe_ids = {
            item.universe_game_id
            for item in self.source_universe.games
            if item.board_structure_population_status == "admitted"
        }
        seen_sources: set[str] = set()
        seen_universe: set[str] = set()
        previous_id: str | None = None
        previous_last: tuple[datetime, str] | None = None
        for index, chunk in enumerate(self.chunks):
            _validated_instance(chunk, BoardStructureTargetChunkReceipt, "target chunk")
            if (
                chunk.chunk_index != index
                or chunk.policy_id != self.policy.policy_id
                or chunk.partition_decision_id != self.partition_decision.partition_decision_id
                or chunk.source_universe_id != self.source_universe.source_universe_id
                or chunk.previous_chunk_receipt_id != previous_id
                or chunk.member_source_game_ids
                != self.partition_decision.target_chunk_source_game_ids[index]
            ):
                raise BoardStructureChunkPlanError("chunk chain or authority is invalid")
            members = [game_by_source.get(item) for item in chunk.member_source_game_ids]
            if any(item is None for item in members):
                raise BoardStructureChunkPlanError("chunk references unknown source game")
            typed_members = [item for item in members if item is not None]
            if any(item.board_structure_population_status != "admitted" for item in typed_members):
                raise BoardStructureChunkPlanError("target chunk contains a non-target game")
            expected_universe_ids = tuple(item.universe_game_id for item in typed_members)
            expected_lineages = tuple(sorted({lineage for item in typed_members for lineage in item.lineage_receipt_ids}))
            expected_bundles = tuple(sorted({bundle for item in typed_members for bundle in item.supporting_bundle_receipt_ids}))
            ordered_members = tuple(sorted(typed_members, key=lambda item: item.ordering_key))
            if tuple(typed_members) != ordered_members:
                raise BoardStructureChunkPlanError("target chunk is not in canonical chronological order")
            counts = {
                "member_universe_game_ids": expected_universe_ids,
                "lineage_receipt_ids": expected_lineages,
                "supporting_bundle_receipt_ids": expected_bundles,
                "first_event_start_utc": ordered_members[0].event_start_utc,
                "first_source_game_id": ordered_members[0].source_game_id,
                "last_event_start_utc": ordered_members[-1].event_start_utc,
                "last_source_game_id": ordered_members[-1].source_game_id,
                "game_count": len(typed_members),
                "replayable_game_count": sum(item.source_replay_status == "replayable" for item in typed_members),
                "adapter_excluded_game_count": sum(item.source_replay_status == "adapter_excluded" for item in typed_members),
                "board_population_admitted_game_count": sum(item.board_structure_population_status == "admitted" for item in typed_members),
                "board_population_excluded_game_count": sum(item.board_structure_population_status == "population_excluded" for item in typed_members),
                "lineage_count": len(expected_lineages),
                "bundle_count": len(expected_bundles),
                "ply_count": sum(item.ply_count for item in typed_members),
                "position_count": sum(item.position_count for item in typed_members),
            }
            for name, value in counts.items():
                if getattr(chunk, name) != value:
                    raise BoardStructureChunkPlanError(f"chunk {name} differs from exact membership")
            expected_estimate = estimate_chunk_canonical_bytes(
                self.policy,
                bundle_count=len(expected_bundles),
                lineage_count=len(expected_lineages),
                game_count=len(typed_members),
                position_count=counts["position_count"],  # type: ignore[arg-type]
            )
            if chunk.estimated_canonical_bytes != expected_estimate:
                raise BoardStructureChunkPlanError("chunk byte estimate is not exact")
            current_first = ordered_members[0].ordering_key
            if previous_last is not None and previous_last >= current_first:
                raise BoardStructureChunkPlanError("chunks are not chronological contiguous partitions")
            previous_last = ordered_members[-1].ordering_key
            if seen_sources.intersection(chunk.member_source_game_ids) or seen_universe.intersection(expected_universe_ids):
                raise BoardStructureChunkPlanError("chunks overlap")
            seen_sources.update(chunk.member_source_game_ids)
            seen_universe.update(expected_universe_ids)
            previous_id = chunk.chunk_receipt_id
        if seen_sources != target_sources or seen_universe != target_universe_ids:
            raise BoardStructureChunkPlanError("target chunk union does not conserve exact target population")
        non_target_sources = {
            item.source_game_id
            for item in self.source_universe.games
            if item.board_structure_population_status == "population_excluded"
        }
        adapter_sources = {
            item.source_game_id
            for item in self.source_universe.games
            if item.board_structure_population_status == "adapter_excluded"
        }
        if (
            target_sources & non_target_sources
            or target_sources & adapter_sources
            or non_target_sources & adapter_sources
            or target_sources | non_target_sources | adapter_sources != set(game_by_source)
        ):
            raise BoardStructureChunkPlanError("target, non-target, and adapter partitions are not exhaustive")
        if (
            type(self.contract_version) is not str
            or self.contract_version != SOURCE_CHUNK_PLAN_VERSION
        ):
            raise BoardStructureChunkPlanError("source chunk plan version is unsupported")
        _, raw = _identified_canonical_json_bytes(
            SOURCE_CHUNK_PLAN_VERSION,
            "plan_id",
            self._unchecked_content_mapping(),
        )
        if len(raw) > self.policy.max_plan_bytes:
            raise BoardStructureChunkPlanError("source chunk plan exceeds byte bound")

    def _unchecked_content_mapping(self) -> dict[str, object]:
        return {
            "chunks": [item._mapping() for item in self.chunks],
            "claim_boundary": _claim_boundary(),
            "contract_version": self.contract_version,
            "partition_decision": self.partition_decision._mapping(),
            "policy": self.policy.to_mapping(),
            "source_universe": self.source_universe._mapping(),
        }

    def _validated_content_mapping(self) -> dict[str, object]:
        try:
            self.__post_init__()
            rebuilt = _build_board_structure_source_chunk_plan_from_file(
                self.manifest_path,
                policy=self.policy,
            )
            current = self._unchecked_content_mapping()
            _, current_bytes = _identified_canonical_json_bytes(
                SOURCE_CHUNK_PLAN_VERSION,
                "plan_id",
                current,
            )
            _, rebuilt_bytes = _identified_canonical_json_bytes(
                SOURCE_CHUNK_PLAN_VERSION,
                "plan_id",
                rebuilt._unchecked_content_mapping(),
            )
            if current_bytes != rebuilt_bytes:
                raise BoardStructureChunkPlanError("source chunk plan differs from complete fresh replay")
            return current
        except BoardStructureChunkPlanError:
            raise
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise BoardStructureChunkPlanError("source chunk plan is structurally invalid") from exc

    @property
    def plan_id(self) -> str:
        return semantic_id(SOURCE_CHUNK_PLAN_VERSION, self._validated_content_mapping())

    def to_mapping(self) -> dict[str, object]:
        content = self._validated_content_mapping()
        return {"plan_id": semantic_id(SOURCE_CHUNK_PLAN_VERSION, content), **content}


@dataclass(slots=True)
class _GameAccumulator:
    representative_game: ValidatedPerformanceGame | None
    representative_exclusion: PerformanceSourceExclusion | None
    neutral_mapping: Mapping[str, object]
    integrity_mapping: Mapping[str, object] | None
    lineages: list[SourceUniverseLineageReceipt]


def _neutral_game_mapping(game: ValidatedPerformanceGame) -> dict[str, object]:
    return {
        "black_player_id": game.black_username.casefold(),
        "canonical_game_url": game.canonical_game_url,
        "end_time_utc": utc_text(game.end_time_utc),
        "moves": list(game.uci_game.moves),
        "rated": game.rated,
        "rules": game.rules,
        "source_game_id": game.source_game_id,
        "start_time_source": game.start_time_source,
        "start_time_utc": utc_text(game.start_time_utc),
        "time_class": game.time_class,
        "time_control": game.time_control,
        "white_player_id": game.white_username.casefold(),
    }


def _integrity_game_mapping(game: ValidatedPerformanceGame) -> dict[str, object]:
    return {
        **_neutral_game_mapping(game),
        "black_rating_postgame_observed": game.black_rating_postgame_observed,
        "result": game.result,
        "white_rating_postgame_observed": game.white_rating_postgame_observed,
    }


def _neutral_exclusion_mapping(exclusion: PerformanceSourceExclusion) -> dict[str, object]:
    return {
        "canonical_game_url": exclusion.canonical_game_url,
        "end_time_utc": utc_text(exclusion.end_time_utc),
        "reason_code": exclusion.reason_code,
        "source_game_id": exclusion.source_game_id,
        "start_time_utc": utc_text(exclusion.start_time_utc),
    }


def _population_status(
    game: ValidatedPerformanceGame,
    policy: BoardStructureChunkPolicy,
) -> tuple[str, str | None]:
    if game.rules != policy.population_rules:
        raise BoardStructureChunkPlanError("validated replay unexpectedly contains nonstandard rules")
    if not game.rated:
        return "population_excluded", "unrated"
    if game.time_class != policy.population_time_class:
        return "population_excluded", "time_class_not_blitz"
    if game.time_control != policy.population_time_control:
        return "population_excluded", "time_control_not_exact_180"
    return "admitted", None


def _read_exact_bundle_metadata(
    database_path: Path,
    *,
    username: str,
    bundle_id: str,
) -> tuple[sqlite3.Row, ChessComBundleContract]:
    """Read the already-authenticated bundle header without replaying raw bytes."""

    uri = database_path.resolve(strict=True).as_uri() + "?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA query_only = ON")
            if connection.execute("PRAGMA query_only").fetchone()[0] != 1:
                raise BoardStructureChunkPlanError(
                    "read-only source metadata policy was not applied"
                )
            connection.execute("BEGIN")
            return _trusted_bundle_with_contract(
                connection,
                username,
                None,
                PerformanceSourceSelector(bundle_id=bundle_id),
            )
    except BoardStructureChunkPlanError:
        raise
    except (DomainValidationError, OSError, sqlite3.Error) as exc:
        raise BoardStructureChunkPlanError(
            "exact trusted source metadata read failed"
        ) from exc


def _trusted_bundle_from_same_replay(
    database_path: Path,
    *,
    username: str,
    bundle: ValidatedPerformanceSourceBundle,
    inventory_receipt: _ValidatedPerformanceInventoryReceipt,
    initial_database_generation: object,
) -> TrustedChessComMonthBundle:
    """Project trusted provenance from one raw replay plus pinned metadata."""

    row, metadata_contract = _read_exact_bundle_metadata(
        database_path,
        username=username,
        bundle_id=inventory_receipt.bundle_id,
    )
    if (
        metadata_contract != bundle.contract
        or inventory_receipt.username != str(row["username"]).casefold()
        or inventory_receipt.bundle_id != str(row["bundle_id"])
        or inventory_receipt.year != int(row["year"])
        or inventory_receipt.month != int(row["month"])
        or inventory_receipt.json_acquisition_id
        != str(row["json_acquisition_id"])
        or inventory_receipt.pgn_acquisition_id
        != str(row["pgn_acquisition_id"])
        or inventory_receipt.json_content_hash != str(row["json_content_hash"])
        or inventory_receipt.pgn_content_hash != str(row["pgn_content_hash"])
        or inventory_receipt.json_retrieved_at_utc
        != parse_utc_text(str(row["json_retrieved_at_utc"]))
        or inventory_receipt.pgn_retrieved_at_utc
        != parse_utc_text(str(row["pgn_retrieved_at_utc"]))
        or inventory_receipt.game_count != int(row["item_count"])
    ):
        raise BoardStructureChunkPlanError(
            "same-replay inventory receipt and trusted source metadata disagree"
        )
    if (
        _performance_source_database_generation(database_path)
        != initial_database_generation
    ):
        raise BoardStructureChunkPlanError(
            "source database changed during complete bundle replay"
        )
    coverage = (
        (None, None, None, None, None)
        if bundle.contract.full_month_completeness_claimed
        else (
            bundle.json_raw_game_count,
            bundle.pgn_raw_game_count,
            bundle.json_quarantined_game_count,
            bundle.pgn_quarantined_game_count,
            bundle.quarantined_source_game_count,
        )
    )
    return TrustedChessComMonthBundle(
        bundle_id=inventory_receipt.bundle_id,
        username=inventory_receipt.username,
        year=inventory_receipt.year,
        month=inventory_receipt.month,
        json_acquisition_id=inventory_receipt.json_acquisition_id,
        pgn_acquisition_id=inventory_receipt.pgn_acquisition_id,
        json_content_hash=inventory_receipt.json_content_hash,
        pgn_content_hash=inventory_receipt.pgn_content_hash,
        json_parser_version=bundle.contract.json_parser_version,
        pgn_parser_version=bundle.contract.pgn_parser_version,
        trust_contract_version=bundle.contract.trust_contract_version,
        source_classifier_version=CHESSCOM_CLASSIFIER_VERSION,
        assessor_version=bundle.contract.assessor_version,
        created_at_utc=parse_utc_text(str(row["created_at_utc"])),
        json_retrieved_at_utc=inventory_receipt.json_retrieved_at_utc,
        pgn_retrieved_at_utc=inventory_receipt.pgn_retrieved_at_utc,
        game_count=inventory_receipt.game_count,
        bundle_dispositions=("candidate", "validated"),
        json_dispositions=("candidate", "validated"),
        pgn_dispositions=("candidate", "validated"),
        json_raw_game_count=coverage[0],
        pgn_raw_game_count=coverage[1],
        json_quarantined_game_count=coverage[2],
        pgn_quarantined_game_count=coverage[3],
        quarantined_source_game_count=coverage[4],
    )


def _read_source_bundle_once(
    database_path: Path,
    *,
    username: str,
    bundle_id: str,
) -> tuple[ValidatedPerformanceSourceBundle, TrustedChessComMonthBundle]:
    """Perform one complete raw replay and retain its exact inventory receipt."""

    initial_generation = _performance_source_database_generation(database_path)
    bundle, inventory_receipt = (
        _read_validated_performance_source_bundle_with_inventory_receipt(
            database_path,
            username=username,
            acquisition_id=None,
            source_selector=PerformanceSourceSelector(bundle_id=bundle_id),
        )
    )
    trusted = _trusted_bundle_from_same_replay(
        database_path,
        username=username,
        bundle=bundle,
        inventory_receipt=inventory_receipt,
        initial_database_generation=initial_generation,
    )
    return bundle, trusted


def _verify_and_project_bundle(
    source: CohortSource,
    bundle: ValidatedPerformanceSourceBundle,
    trusted: TrustedChessComMonthBundle,
    *,
    player_id: str,
) -> SourceUniverseBundleReceipt:
    json_retrieved = parse_utc_text(source.json_retrieved_at_utc, "manifest JSON retrieval")
    pgn_retrieved = parse_utc_text(source.pgn_retrieved_at_utc, "manifest PGN retrieval")
    trusted_coverage = (
        trusted.json_raw_game_count,
        trusted.pgn_raw_game_count,
        trusted.json_quarantined_game_count,
        trusted.pgn_quarantined_game_count,
        trusted.quarantined_source_game_count,
    )
    bundle_coverage = (
        bundle.json_raw_game_count,
        bundle.pgn_raw_game_count,
        bundle.json_quarantined_game_count,
        bundle.pgn_quarantined_game_count,
        bundle.quarantined_source_game_count,
    )
    if any(value is not None for value in trusted_coverage) and trusted_coverage != bundle_coverage:
        raise BoardStructureChunkPlanError("trusted and replayed subset coverage disagree")
    if any(
        value != 0
        for value in (
            bundle.json_quarantined_game_count,
            bundle.pgn_quarantined_game_count,
            bundle.quarantined_source_game_count,
        )
    ):
        raise BoardStructureChunkPlanError(
            "source bundle contains quarantined games; complete v1 universe construction refuses"
        )
    if (
        trusted.username != player_id
        or trusted.year != source.year
        or trusted.month != source.month
        or trusted.bundle_id != source.bundle_id
        or trusted.json_acquisition_id != source.json_acquisition_id
        or trusted.pgn_acquisition_id != source.pgn_acquisition_id
        or trusted.json_content_hash != source.json_content_hash
        or trusted.pgn_content_hash != source.pgn_content_hash
        or trusted.json_retrieved_at_utc != json_retrieved
        or trusted.pgn_retrieved_at_utc != pgn_retrieved
        or trusted.game_count != source.game_count
        or trusted.json_parser_version != bundle.contract.json_parser_version
        or trusted.pgn_parser_version != bundle.contract.pgn_parser_version
        or trusted.trust_contract_version != bundle.contract.trust_contract_version
        or trusted.assessor_version != bundle.contract.assessor_version
        or bundle.username != player_id
        or bundle.year != source.year
        or bundle.month != source.month
        or bundle.bundle_id != source.bundle_id
        or bundle.json_acquisition_id != source.json_acquisition_id
        or bundle.pgn_acquisition_id != source.pgn_acquisition_id
        or bundle.admitted_standard_game_count != source.game_count
        or len(bundle.games) + len(bundle.exclusions) != source.game_count
    ):
        raise BoardStructureChunkPlanError("manifest, trusted inventory, and source replay disagree")
    if any(
        game.json_source_retrieved_at_utc != json_retrieved
        or game.pgn_source_retrieved_at_utc != pgn_retrieved
        for game in bundle.games
    ):
        raise BoardStructureChunkPlanError("game retrieval clocks differ from manifest")
    contract = bundle.contract
    return SourceUniverseBundleReceipt(
        cohort_player_id=player_id,
        year=source.year,
        month=source.month,
        source_bundle_id=source.bundle_id,
        json_acquisition_id=source.json_acquisition_id,
        pgn_acquisition_id=source.pgn_acquisition_id,
        json_content_sha256=source.json_content_hash,
        pgn_content_sha256=source.pgn_content_hash,
        json_retrieved_at_utc=json_retrieved,
        pgn_retrieved_at_utc=pgn_retrieved,
        bundle_created_at_utc=trusted.created_at_utc,
        source_contract_id=contract.contract_id,
        json_parser_version=contract.json_parser_version,
        pgn_parser_version=contract.pgn_parser_version,
        trust_contract_version=contract.trust_contract_version,
        assessor_version=contract.assessor_version,
        source_classifier_version=trusted.source_classifier_version,
        source_replay_strategy=contract.source_replay_strategy,
        source_scope=contract.source_scope,
        full_month_completeness_claimed=contract.full_month_completeness_claimed,
        performance_persistence_supported=contract.performance_persistence_supported,
        bundle_dispositions=trusted.bundle_dispositions,
        json_dispositions=trusted.json_dispositions,
        pgn_dispositions=trusted.pgn_dispositions,
        manifest_declared_game_lineage_count=source.game_count,
        admitted_standard_game_lineage_count=bundle.admitted_standard_game_count,
        replayable_game_lineage_count=len(bundle.games),
        adapter_excluded_game_lineage_count=len(bundle.exclusions),
        json_raw_game_count=bundle.json_raw_game_count,
        pgn_raw_game_count=bundle.pgn_raw_game_count,
        json_quarantined_game_count=bundle.json_quarantined_game_count,
        pgn_quarantined_game_count=bundle.pgn_quarantined_game_count,
        quarantined_source_game_count=bundle.quarantined_source_game_count,
        chronology_overlap_pair_count=bundle.chronology_overlap_pair_count,
    )


def _lineage(
    *,
    player_id: str,
    bundle: SourceUniverseBundleReceipt,
    source_game_id: str,
    source_replay_status: str,
    game_end_utc: datetime,
) -> SourceUniverseLineageReceipt:
    return SourceUniverseLineageReceipt(
        cohort_player_id=player_id,
        bundle_receipt_id=bundle.bundle_receipt_id,
        source_game_id=source_game_id,
        source_replay_status=source_replay_status,
        json_acquisition_id=bundle.json_acquisition_id,
        pgn_acquisition_id=bundle.pgn_acquisition_id,
        json_retrieved_at_utc=bundle.json_retrieved_at_utc,
        pgn_retrieved_at_utc=bundle.pgn_retrieved_at_utc,
        game_end_utc=game_end_utc,
        source_available_at_utc=max(
            game_end_utc,
            bundle.json_retrieved_at_utc,
            bundle.pgn_retrieved_at_utc,
        ),
    )


def _load_source_universe_with_replay(
    manifest: CohortManifest,
    *,
    policy: BoardStructureChunkPolicy,
) -> tuple[
    BoardStructureSourceUniverseReceipt,
    tuple[ValidatedPerformanceGame, ...],
]:
    source_rows = tuple(
        (player.username, player.store_path, source)
        for player in manifest.players
        for source in player.sources
    )
    if len(source_rows) > policy.max_universe_bundles:
        raise BoardStructureChunkPlanError("source bundles exceed universe policy; input was not truncated")
    declared_lineages = sum(source.game_count for _, _, source in source_rows)
    if declared_lineages > policy.max_universe_lineages:
        raise BoardStructureChunkPlanError("source lineages exceed universe policy; input was not truncated")
    bundles: list[SourceUniverseBundleReceipt] = []
    groups: dict[str, _GameAccumulator] = {}
    for player_id, store_path, source in source_rows:
        try:
            replayed, trusted = _read_source_bundle_once(
                store_path,
                username=player_id,
                bundle_id=source.bundle_id,
            )
        except BoardStructureChunkPlanError:
            raise
        except (ChessComInventoryError, PerformanceEvidenceError, DomainValidationError, OSError) as exc:
            raise BoardStructureChunkPlanError("exact paired source replay failed") from exc
        bundle = _verify_and_project_bundle(
            source,
            replayed,
            trusted,
            player_id=player_id,
        )
        bundles.append(bundle)
        for game in replayed.games:
            neutral = _neutral_game_mapping(game)
            integrity = _integrity_game_mapping(game)
            lineage = _lineage(
                player_id=player_id,
                bundle=bundle,
                source_game_id=game.source_game_id,
                source_replay_status="replayable",
                game_end_utc=game.end_time_utc,
            )
            previous = groups.get(game.source_game_id)
            if previous is None:
                groups[game.source_game_id] = _GameAccumulator(
                    representative_game=game,
                    representative_exclusion=None,
                    neutral_mapping=neutral,
                    integrity_mapping=integrity,
                    lineages=[lineage],
                )
            else:
                if previous.representative_game is None:
                    raise BoardStructureChunkPlanError("source game is replayable and adapter-excluded")
                if previous.neutral_mapping != neutral or previous.integrity_mapping != integrity:
                    raise BoardStructureChunkPlanError("duplicate replayable game facts disagree")
                if lineage.lineage_receipt_id in {item.lineage_receipt_id for item in previous.lineages}:
                    raise BoardStructureChunkPlanError("duplicate source lineage is repeated")
                previous.lineages.append(lineage)
        for exclusion in replayed.exclusions:
            neutral = _neutral_exclusion_mapping(exclusion)
            lineage = _lineage(
                player_id=player_id,
                bundle=bundle,
                source_game_id=exclusion.source_game_id,
                source_replay_status="adapter_excluded",
                game_end_utc=exclusion.end_time_utc,
            )
            previous = groups.get(exclusion.source_game_id)
            if previous is None:
                groups[exclusion.source_game_id] = _GameAccumulator(
                    representative_game=None,
                    representative_exclusion=exclusion,
                    neutral_mapping=neutral,
                    integrity_mapping=None,
                    lineages=[lineage],
                )
            else:
                if previous.representative_exclusion is None:
                    raise BoardStructureChunkPlanError("source game is adapter-excluded and replayable")
                if previous.neutral_mapping != neutral:
                    raise BoardStructureChunkPlanError("duplicate adapter exclusions disagree")
                if lineage.lineage_receipt_id in {item.lineage_receipt_id for item in previous.lineages}:
                    raise BoardStructureChunkPlanError("duplicate source lineage is repeated")
                previous.lineages.append(lineage)
    if not groups:
        raise BoardStructureChunkPlanError("source replay yields no admitted standard games")
    if len(groups) > policy.max_universe_games:
        raise BoardStructureChunkPlanError("unique source games exceed universe policy; input was not truncated")
    if sum(len(item.lineages) for item in groups.values()) != declared_lineages:
        raise BoardStructureChunkPlanError("source replay does not conserve declared lineages")
    games: list[SourceUniverseGame] = []
    all_lineages: list[SourceUniverseLineageReceipt] = []
    for source_game_id, group in groups.items():
        lineages = tuple(sorted(group.lineages, key=lambda item: item.lineage_receipt_id))
        all_lineages.extend(lineages)
        bundle_ids = tuple(sorted({item.bundle_receipt_id for item in lineages}))
        if group.representative_game is not None:
            game = group.representative_game
            ply_count = len(game.uci_game.moves)
            if not 0 <= ply_count <= MAX_GAME_PLIES:
                raise BoardStructureChunkPlanError("single source game exceeds frozen ply bound")
            population_status, reason = _population_status(game, policy)
            games.append(SourceUniverseGame(
                source_game_id=source_game_id,
                event_start_utc=game.start_time_utc,
                game_end_utc=game.end_time_utc,
                source_replay_status="replayable",
                board_structure_population_status=population_status,
                reason_code=reason,
                source_facts_sha256=_hash_mapping(group.neutral_mapping),
                white_player_id=game.white_username.casefold(),
                black_player_id=game.black_username.casefold(),
                rules=game.rules,
                rated=game.rated,
                time_class=game.time_class,
                time_control=game.time_control,
                ply_count=ply_count,
                position_count=ply_count + 1,
                uci_mainline_sha256=_hash_mapping(list(game.uci_game.moves)),
                lineage_receipt_ids=tuple(item.lineage_receipt_id for item in lineages),
                supporting_bundle_receipt_ids=bundle_ids,
            ))
        else:
            exclusion = group.representative_exclusion
            if exclusion is None:
                raise BoardStructureChunkPlanError("source group lacks representative facts")
            games.append(SourceUniverseGame(
                source_game_id=source_game_id,
                event_start_utc=exclusion.start_time_utc,
                game_end_utc=exclusion.end_time_utc,
                source_replay_status="adapter_excluded",
                board_structure_population_status="adapter_excluded",
                reason_code=exclusion.reason_code,
                source_facts_sha256=_hash_mapping(group.neutral_mapping),
                white_player_id=None,
                black_player_id=None,
                rules=None,
                rated=None,
                time_class=None,
                time_control=None,
                ply_count=0,
                position_count=0,
                uci_mainline_sha256=None,
                lineage_receipt_ids=tuple(item.lineage_receipt_id for item in lineages),
                supporting_bundle_receipt_ids=bundle_ids,
            ))
    ordered_games = tuple(sorted(games, key=lambda item: item.ordering_key))
    total_plies = sum(item.ply_count for item in ordered_games)
    total_positions = sum(item.position_count for item in ordered_games)
    if total_plies > policy.max_universe_plies or total_positions > policy.max_universe_positions:
        raise BoardStructureChunkPlanError("source replay positions exceed universe policy; input was not truncated")
    ordered_bundles = tuple(sorted(bundles, key=lambda item: (
        item.cohort_player_id, item.year, item.month, item.source_bundle_id
    )))
    ordered_lineages = tuple(sorted(all_lineages, key=lambda item: item.lineage_receipt_id))
    replayable = tuple(item for item in ordered_games if item.source_replay_status == "replayable")
    adapter = tuple(item for item in ordered_games if item.source_replay_status == "adapter_excluded")
    coverage = SourceUniverseCoverage(
        source_bundle_count=len(ordered_bundles),
        admitted_standard_game_lineage_count=len(ordered_lineages),
        replayable_game_lineage_count=sum(item.source_replay_status == "replayable" for item in ordered_lineages),
        board_population_admitted_game_lineage_count=sum(
            len(item.lineage_receipt_ids)
            for item in ordered_games
            if item.board_structure_population_status == "admitted"
        ),
        board_population_excluded_game_lineage_count=sum(
            len(item.lineage_receipt_ids)
            for item in ordered_games
            if item.board_structure_population_status == "population_excluded"
        ),
        adapter_excluded_game_lineage_count=sum(item.source_replay_status == "adapter_excluded" for item in ordered_lineages),
        duplicate_game_lineage_count=len(ordered_lineages) - len(ordered_games),
        unique_game_count=len(ordered_games),
        replayable_game_count=len(replayable),
        adapter_excluded_game_count=len(adapter),
        board_population_admitted_game_count=sum(item.board_structure_population_status == "admitted" for item in ordered_games),
        board_population_excluded_game_count=sum(item.board_structure_population_status == "population_excluded" for item in ordered_games),
        total_replayable_ply_count=total_plies,
        total_replayable_position_count=total_positions,
        quarantined_source_game_count=sum(item.quarantined_source_game_count for item in ordered_bundles),
    )
    receipt = BoardStructureSourceUniverseReceipt(
        cohort_key=manifest.cohort_key,
        tracked_player_ids=tuple(player.username for player in manifest.players),
        ordering_rule=policy.source_universe_ordering,
        source_scope="complete-admitted-standard-source-universe-v1",
        duplicate_lineage_policy="preserve-all-and-refuse-factual-conflict-v1",
        adapter_exclusion_policy="typed-zero-ply-whole-game-group-v1",
        bundles=ordered_bundles,
        lineages=ordered_lineages,
        games=ordered_games,
        coverage=coverage,
    )
    replayable_games = tuple(
        group.representative_game
        for _, group in sorted(
            groups.items(),
            key=lambda item: (
                (
                    item[1].representative_game.start_time_utc
                    if item[1].representative_game is not None
                    else item[1].representative_exclusion.start_time_utc  # type: ignore[union-attr]
                ),
                item[0],
            ),
        )
        if group.representative_game is not None
    )
    return receipt, replayable_games


def _load_source_universe(
    manifest: CohortManifest,
    *,
    policy: BoardStructureChunkPolicy,
) -> BoardStructureSourceUniverseReceipt:
    receipt, _ = _load_source_universe_with_replay(manifest, policy=policy)
    return receipt


def _chunk_counts(members: Sequence[SourceUniverseGame]) -> tuple[set[str], set[str], int, int, int]:
    bundles = {bundle for item in members for bundle in item.supporting_bundle_receipt_ids}
    lineages = {lineage for item in members for lineage in item.lineage_receipt_ids}
    plies = sum(item.ply_count for item in members)
    positions = sum(item.position_count for item in members)
    return bundles, lineages, len(members), plies, positions


def _members_fit_chunk(
    members: Sequence[SourceUniverseGame],
    *,
    policy: BoardStructureChunkPolicy,
) -> bool:
    bundles, lineages, games, plies, positions = _chunk_counts(members)
    if (
        len(bundles) > policy.max_chunk_bundles
        or len(lineages) > policy.max_chunk_lineages
        or games > policy.max_chunk_games
        or plies > policy.max_chunk_plies
        or positions > policy.max_chunk_positions
    ):
        return False
    estimate = estimate_chunk_canonical_bytes(
        policy,
        bundle_count=len(bundles),
        lineage_count=len(lineages),
        game_count=games,
        position_count=positions,
    )
    return estimate <= policy.max_chunk_estimated_canonical_bytes


def _make_chunk(
    members: Sequence[SourceUniverseGame],
    *,
    source_universe_id: str,
    partition_decision_id: str,
    policy: BoardStructureChunkPolicy,
    chunk_index: int,
    previous_chunk_receipt_id: str | None,
) -> BoardStructureTargetChunkReceipt:
    if not members:
        raise BoardStructureChunkPlanError("cannot construct an empty chunk")
    ordered = tuple(sorted(members, key=lambda item: item.ordering_key))
    bundles, lineages, games, plies, positions = _chunk_counts(ordered)
    if not _members_fit_chunk(ordered, policy=policy):
        raise BoardStructureChunkPlanError("chunk membership exceeds a frozen bound")
    return BoardStructureTargetChunkReceipt(
        source_universe_id=source_universe_id,
        policy_id=policy.policy_id,
        partition_decision_id=partition_decision_id,
        portable_membership_id=semantic_id(
            PORTABLE_CHUNK_MEMBERSHIP_VERSION,
            {
                "chunk_index": chunk_index,
                "member_source_game_ids": [item.source_game_id for item in ordered],
                "partition_decision_id": partition_decision_id,
            },
        ),
        chunk_index=chunk_index,
        previous_chunk_receipt_id=previous_chunk_receipt_id,
        member_universe_game_ids=tuple(item.universe_game_id for item in ordered),
        member_source_game_ids=tuple(item.source_game_id for item in ordered),
        supporting_bundle_receipt_ids=tuple(sorted(bundles)),
        lineage_receipt_ids=tuple(sorted(lineages)),
        first_event_start_utc=ordered[0].event_start_utc,
        first_source_game_id=ordered[0].source_game_id,
        last_event_start_utc=ordered[-1].event_start_utc,
        last_source_game_id=ordered[-1].source_game_id,
        game_count=games,
        replayable_game_count=sum(item.source_replay_status == "replayable" for item in ordered),
        adapter_excluded_game_count=sum(item.source_replay_status == "adapter_excluded" for item in ordered),
        board_population_admitted_game_count=sum(item.board_structure_population_status == "admitted" for item in ordered),
        board_population_excluded_game_count=sum(item.board_structure_population_status == "population_excluded" for item in ordered),
        lineage_count=len(lineages),
        bundle_count=len(bundles),
        ply_count=plies,
        position_count=positions,
        estimated_canonical_bytes=estimate_chunk_canonical_bytes(
            policy,
            bundle_count=len(bundles),
            lineage_count=len(lineages),
            game_count=games,
            position_count=positions,
        ),
        target_membership_scope=policy.target_membership_scope,
        temporal_reference_scope=policy.temporal_reference_scope,
        reference_history_universe_id=source_universe_id,
        chunk_membership_may_define_reference_history=False,
    )


def _partition_source_universe(
    universe: BoardStructureSourceUniverseReceipt,
    *,
    policy: BoardStructureChunkPolicy,
) -> tuple[CohortPortableTargetPartitionDecision, tuple[BoardStructureTargetChunkReceipt, ...]]:
    portable_members = tuple(
        CohortPortablePartitionMember(
            source_game_id=item.source_game_id,
            event_start_utc=item.event_start_utc,
            source_replay_status=item.source_replay_status,
            target_status=(
                "target"
                if item.board_structure_population_status == "admitted"
                else "non_target"
                if item.board_structure_population_status == "population_excluded"
                else "adapter_excluded"
            ),
            reason_code=item.reason_code,
        )
        for item in universe.games
    )
    target_games = tuple(
        item
        for item in universe.games
        if item.board_structure_population_status == "admitted"
    )
    target_source_chunks = tuple(
        tuple(item.source_game_id for item in target_games[index : index + policy.max_chunk_games])
        for index in range(0, len(target_games), policy.max_chunk_games)
    )
    decision = CohortPortableTargetPartitionDecision(
        policy_id=policy.policy_id,
        ordering_rule=policy.source_universe_ordering,
        assignment_rule=policy.chunk_assignment,
        target_membership_scope=policy.target_membership_scope,
        maximum_target_games_per_chunk=policy.max_chunk_games,
        members=portable_members,
        target_chunk_source_game_ids=target_source_chunks,
    )
    chunks: list[BoardStructureTargetChunkReceipt] = []
    previous_id: str | None = None
    by_source = {item.source_game_id: item for item in target_games}
    for source_ids in decision.target_chunk_source_game_ids:
        members = tuple(by_source[item] for item in source_ids)
        if not _members_fit_chunk(members, policy=policy):
            raise BoardStructureChunkPlanError(
                "fixed target ordinal chunk exceeds a resource cap; "
                "a smaller content-addressed max_chunk_games policy is required"
            )
        chunk = _make_chunk(
            members,
            source_universe_id=universe.source_universe_id,
            partition_decision_id=decision.partition_decision_id,
            policy=policy,
            chunk_index=len(chunks),
            previous_chunk_receipt_id=previous_id,
        )
        chunks.append(chunk)
        previous_id = chunk.chunk_receipt_id
    if not chunks or len(chunks) > policy.max_chunks:
        raise BoardStructureChunkPlanError("target chunk count exceeds policy")
    return decision, tuple(chunks)


def _build_board_structure_source_chunk_plan_from_file(
    manifest_path: Path,
    *,
    policy: BoardStructureChunkPolicy,
) -> BoardStructureSourceChunkPlan:
    if type(policy) is not BoardStructureChunkPolicy:
        raise BoardStructureChunkPlanError("source chunk builder requires exact typed policy")
    policy.__post_init__()
    if (
        not isinstance(manifest_path, Path)
        or not manifest_path.is_absolute()
        or manifest_path != manifest_path.resolve(strict=False)
    ):
        raise BoardStructureChunkPlanError("manifest path must be canonical absolute")
    try:
        manifest = load_cohort_manifest(manifest_path)
    except (DomainValidationError, OSError) as exc:
        raise BoardStructureChunkPlanError("cohort manifest replay failed") from exc
    universe = _load_source_universe(manifest, policy=policy)
    partition_decision, chunks = _partition_source_universe(universe, policy=policy)
    return BoardStructureSourceChunkPlan(
        policy=policy,
        source_universe=universe,
        partition_decision=partition_decision,
        chunks=chunks,
        manifest_path=manifest_path,
    )


def build_board_structure_source_chunk_plan_from_file(
    manifest_path: Path,
    *,
    policy: BoardStructureChunkPolicy = DEFAULT_BOARD_STRUCTURE_CHUNK_POLICY,
) -> BoardStructureSourceChunkPlan:
    """Fresh-replay one complete manifest and plan bounded whole-game chunks."""

    return _build_board_structure_source_chunk_plan_from_file(manifest_path, policy=policy)


def render_board_structure_source_chunk_plan_bytes(
    value: BoardStructureSourceChunkPlan,
) -> bytes:
    """Fresh-replay and canonically render one root public plan artifact."""

    if type(value) is not BoardStructureSourceChunkPlan:
        raise BoardStructureChunkPlanError("source chunk render requires exact typed plan")
    content = value._validated_content_mapping()
    try:
        _, raw = _identified_canonical_json_bytes(
            SOURCE_CHUNK_PLAN_VERSION,
            "plan_id",
            content,
        )
    except (TypeError, ValueError) as exc:
        raise BoardStructureChunkPlanError("source chunk plan cannot be canonically rendered") from exc
    if not 1 <= len(raw) <= value.policy.max_plan_bytes:
        raise BoardStructureChunkPlanError("source chunk plan exceeds output byte bound")
    return raw


def _json_depth_preflight(text: str) -> None:
    depth = 0
    in_string = False
    escaped = False
    for character in text:
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character in "[{":
            depth += 1
            if depth > MAX_JSON_DEPTH:
                raise BoardStructureChunkPlanError("source chunk JSON exceeds depth bound")
        elif character in "]}":
            depth -= 1
            if depth < 0:
                raise BoardStructureChunkPlanError("source chunk bytes are not valid JSON")
    if depth != 0 or in_string:
        raise BoardStructureChunkPlanError("source chunk bytes are not valid JSON")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    output: dict[str, object] = {}
    for key, value in pairs:
        if key in output:
            raise BoardStructureChunkPlanError(f"source chunk JSON duplicates key: {key}")
        output[key] = value
    return output


def _parse_integer(value: str) -> int:
    digits = value[1:] if value.startswith("-") else value
    if len(digits) > MAX_JSON_INTEGER_DIGITS:
        raise BoardStructureChunkPlanError("source chunk JSON integer exceeds digit bound")
    return int(value)


def _reject_float(value: str) -> float:
    raise BoardStructureChunkPlanError("source chunk JSON floats are unsupported")


def _reject_constant(value: str) -> object:
    raise BoardStructureChunkPlanError(f"source chunk JSON constant is unsupported: {value}")


def _exact_mapping(value: object, keys: set[str], label: str) -> dict[str, object]:
    if type(value) is not dict or set(value) != keys:
        raise BoardStructureChunkPlanError(f"{label} has an unsupported schema")
    return value


def _parse_policy(value: object) -> BoardStructureChunkPolicy:
    mapping = _exact_mapping(
        value,
        {"policy_id", *BoardStructureChunkPolicy.__dataclass_fields__},
        "source chunk policy",
    )
    try:
        policy = BoardStructureChunkPolicy(**{
            name: mapping[name] for name in BoardStructureChunkPolicy.__dataclass_fields__
        })
    except (TypeError, ValueError) as exc:
        raise BoardStructureChunkPlanError("source chunk policy is invalid") from exc
    if policy.to_mapping() != mapping:
        raise BoardStructureChunkPlanError("source chunk policy identity is invalid")
    return policy


def validate_board_structure_source_chunk_plan_bytes(
    raw: bytes,
    *,
    manifest_path: Path,
) -> BoardStructureSourceChunkPlan:
    """Validate canonical bytes by repeating the complete trusted source replay."""

    if type(raw) is not bytes or not 1 <= len(raw) <= MAX_PLAN_BYTES:
        raise BoardStructureChunkPlanError("source chunk bytes are missing or excessive")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise BoardStructureChunkPlanError("source chunk bytes must be UTF-8") from exc
    _json_depth_preflight(text)
    try:
        payload = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_int=_parse_integer,
            parse_float=_reject_float,
            parse_constant=_reject_constant,
        )
    except BoardStructureChunkPlanError:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError):
        raise BoardStructureChunkPlanError("source chunk bytes are not valid bounded JSON") from None
    root = _exact_mapping(
        payload,
        {
            "chunks",
            "claim_boundary",
            "contract_version",
            "partition_decision",
            "plan_id",
            "policy",
            "source_universe",
        },
        "source chunk root",
    )
    policy = _parse_policy(root["policy"])
    if len(raw) > policy.max_plan_bytes:
        raise BoardStructureChunkPlanError("source chunk bytes exceed policy bound")
    if (
        type(root["contract_version"]) is not str
        or root["contract_version"] != SOURCE_CHUNK_PLAN_VERSION
    ):
        raise BoardStructureChunkPlanError("source chunk root version is unsupported")
    _identifier(root["plan_id"], "source chunk plan ID", prefix=SOURCE_CHUNK_PLAN_VERSION)
    if root["claim_boundary"] != _claim_boundary():
        raise BoardStructureChunkPlanError("source chunk claim boundary is invalid")
    chunks = root["chunks"]
    universe = root["source_universe"]
    partition_decision = root["partition_decision"]
    if not isinstance(chunks, list) or not 1 <= len(chunks) <= policy.max_chunks or any(type(item) is not dict for item in chunks):
        raise BoardStructureChunkPlanError("source chunks are not bounded objects")
    if type(universe) is not dict or type(partition_decision) is not dict:
        raise BoardStructureChunkPlanError("source universe and partition decision must be objects")
    partition_members = partition_decision.get("members")
    partition_chunks = partition_decision.get("target_chunk_source_game_ids")
    if (
        not isinstance(partition_members, list)
        or not 1 <= len(partition_members) <= policy.max_universe_games
        or not isinstance(partition_chunks, list)
        or len(partition_chunks) != len(chunks)
    ):
        raise BoardStructureChunkPlanError("portable partition arrays exceed policy")
    raw_games = universe.get("games")
    raw_lineages = universe.get("lineages")
    raw_bundles = universe.get("bundles")
    if (
        not isinstance(raw_games, list)
        or not 1 <= len(raw_games) <= policy.max_universe_games
        or not isinstance(raw_lineages, list)
        or not 1 <= len(raw_lineages) <= policy.max_universe_lineages
        or not isinstance(raw_bundles, list)
        or not 1 <= len(raw_bundles) <= policy.max_universe_bundles
    ):
        raise BoardStructureChunkPlanError("source universe arrays exceed policy")
    content_without_id = {key: value for key, value in root.items() if key != "plan_id"}
    if root["plan_id"] != semantic_id(SOURCE_CHUNK_PLAN_VERSION, content_without_id):
        raise BoardStructureChunkPlanError("source chunk plan identity is invalid")
    rebuilt = _build_board_structure_source_chunk_plan_from_file(manifest_path, policy=policy)
    content = rebuilt._unchecked_content_mapping()
    expected = {"plan_id": semantic_id(SOURCE_CHUNK_PLAN_VERSION, content), **content}
    if root != expected:
        raise BoardStructureChunkPlanError("source chunk bytes differ from complete manifest/source replay")
    _, canonical = _identified_canonical_json_bytes(
        SOURCE_CHUNK_PLAN_VERSION,
        "plan_id",
        content,
    )
    if raw != canonical:
        raise BoardStructureChunkPlanError("source chunk bytes are not canonical")
    return rebuilt


# Generic public names.  The underlying v1 target policy remains the exact
# rated raw-blitz/180 BoardStructure population, while the authenticated full
# source-universe replay seam is reusable by later descriptive consumers.
CohortSourceUniverseError = BoardStructureChunkPlanError
CohortSourceChunkPolicy = BoardStructureChunkPolicy
CohortSourceBundleReceipt = SourceUniverseBundleReceipt
CohortSourceLineageReceipt = SourceUniverseLineageReceipt
CohortSourceGame = SourceUniverseGame
CohortSourceUniverseCoverage = SourceUniverseCoverage
CohortSourceUniverseReceipt = BoardStructureSourceUniverseReceipt
CohortTargetChunkReceipt = BoardStructureTargetChunkReceipt
CohortSourceChunkPlan = BoardStructureSourceChunkPlan
DEFAULT_COHORT_SOURCE_CHUNK_POLICY = DEFAULT_BOARD_STRUCTURE_CHUNK_POLICY


def build_cohort_source_chunk_plan_from_file(
    manifest_path: Path,
    *,
    policy: BoardStructureChunkPolicy = DEFAULT_BOARD_STRUCTURE_CHUNK_POLICY,
) -> BoardStructureSourceChunkPlan:
    return build_board_structure_source_chunk_plan_from_file(
        manifest_path,
        policy=policy,
    )


def render_cohort_source_chunk_plan_bytes(
    value: BoardStructureSourceChunkPlan,
) -> bytes:
    return render_board_structure_source_chunk_plan_bytes(value)


def validate_cohort_source_chunk_plan_bytes(
    raw: bytes,
    *,
    manifest_path: Path,
) -> BoardStructureSourceChunkPlan:
    return validate_board_structure_source_chunk_plan_bytes(
        raw,
        manifest_path=manifest_path,
    )


__all__ = [
    "BOARD_STRUCTURE_CHUNK_POLICY_VERSION",
    "BoardStructureChunkPlanError",
    "BoardStructureChunkPolicy",
    "BoardStructureSourceChunkPlan",
    "BoardStructureSourceUniverseReceipt",
    "BoardStructureTargetChunkReceipt",
    "CohortPortablePartitionMember",
    "CohortPortableTargetPartitionDecision",
    "CohortSourceBundleReceipt",
    "CohortSourceChunkPlan",
    "CohortSourceChunkPolicy",
    "CohortSourceGame",
    "CohortSourceLineageReceipt",
    "CohortSourceUniverseCoverage",
    "CohortSourceUniverseError",
    "CohortSourceUniverseReceipt",
    "CohortTargetChunkReceipt",
    "DEFAULT_COHORT_SOURCE_CHUNK_POLICY",
    "DEFAULT_BOARD_STRUCTURE_CHUNK_POLICY",
    "SOURCE_CHUNK_PLAN_VERSION",
    "SOURCE_UNIVERSE_RECEIPT_VERSION",
    "SourceUniverseBundleReceipt",
    "SourceUniverseCoverage",
    "SourceUniverseGame",
    "SourceUniverseLineageReceipt",
    "TARGET_CHUNK_RECEIPT_VERSION",
    "build_cohort_source_chunk_plan_from_file",
    "build_board_structure_source_chunk_plan_from_file",
    "estimate_chunk_canonical_bytes",
    "render_board_structure_source_chunk_plan_bytes",
    "render_cohort_source_chunk_plan_bytes",
    "validate_board_structure_source_chunk_plan_bytes",
    "validate_cohort_source_chunk_plan_bytes",
]
