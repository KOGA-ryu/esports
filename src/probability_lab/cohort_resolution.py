"""Freeze exact Chess.com source lineage before cohort analysis can begin.

The source resolver deliberately ends at an immutable JSON artifact.  A caller
may use that artifact as the input to engine work, but this module never starts
an engine.  A successful archive response is frozen before any month request;
after that boundary, retries reuse the exact selected month list and every
completed month checkpoint rather than asking what "latest" means again.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import tempfile
from typing import Callable, Final, Mapping, Protocol

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.chesscom import (
    CHESSCOM_ARCHIVE_INDEX_PARSER_VERSION,
    CHESSCOM_JSON_CONTENT_TYPES,
    MAX_MONTH_GAMES,
    ChessComArchiveIndex,
    ChessComCollectedResponse,
    ChessComEvidenceStore,
    ChessComMonthlyJson,
    ChessComMonthlyPgn,
    ChessComRequest,
    parse_chesscom_archive_index,
)
from probability_lab.chesscom_inventory import (
    ChessComInventoryError,
    TrustedChessComBundleInventory,
    TrustedChessComMonthBundle,
    read_trusted_chesscom_bundle_inventory,
)
from probability_lab.domain import DomainValidationError, parse_utc_text, utc_text
from probability_lab.performance_replay import (
    PerformanceReplayError,
    _verify_exact_observation,
    _verify_parsed_summary,
)


COHORT_SOURCE_INTENT_CONTRACT_VERSION: Final = "chess-cohort-source-intent-v1"
COHORT_RESOLVED_SOURCES_CONTRACT_VERSION: Final = (
    "chess-cohort-resolved-sources-v1"
)
COHORT_SOURCE_CHECKPOINT_CONTRACT_VERSION: Final = (
    "chess-cohort-source-checkpoint-v1"
)
COHORT_SOURCE_SELECTION_CHECKPOINT_CONTRACT_VERSION: Final = (
    "chess-cohort-source-selection-checkpoint-v1"
)
COHORT_SOURCE_MONTH_CHECKPOINT_CONTRACT_VERSION: Final = (
    "chess-cohort-source-month-checkpoint-v1"
)
MAX_COHORT_SOURCE_PLAYERS: Final = 32
MAX_COHORT_MONTHS_PER_PLAYER: Final = 24
MAX_RESOLVED_SOURCE_BYTES: Final = 4 * 1024 * 1024
MAX_COHORT_SOURCE_INTENT_BYTES: Final = 1024 * 1024
_MAX_TEXT_BYTES: Final = 4 * 1024

_BUNDLE_ID_RE = re.compile(r"^chesscom-month-bundle-v2:[0-9a-f]{64}$")
_SOURCE_ID_RE = re.compile(r"^source-observation-v2:[0-9a-f]{64}$")
_HASH_RE = re.compile(r"^[0-9a-f]{64}$")
_RESOLVED_ID_RE = re.compile(
    r"^chess-cohort-resolved-sources-v1:[0-9a-f]{64}$"
)
_CHECKPOINT_ID_RE = re.compile(
    r"^chess-cohort-source-checkpoint-v1:[0-9a-f]{64}$"
)
_SELECTION_CHECKPOINT_ID_RE = re.compile(
    r"^chess-cohort-source-selection-checkpoint-v1:[0-9a-f]{64}$"
)
_MONTH_CHECKPOINT_ID_RE = re.compile(
    r"^chess-cohort-source-month-checkpoint-v1:[0-9a-f]{64}$"
)


class CohortSourceResolutionError(DomainValidationError):
    """A cohort source intent or frozen resolution is unsafe or inconsistent."""


class _Collector(Protocol):
    store: object
    clock: Callable[[], object]

    def collect(self, request_contract: ChessComRequest) -> ChessComCollectedResponse:
        ...


CollectorFactory = Callable[["CohortSourcePlayerIntent"], _Collector]
InventoryReader = Callable[..., TrustedChessComBundleInventory]


def _require_text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CohortSourceResolutionError(f"{field_name} must be non-empty text")
    text = value.strip()
    if len(text.encode("utf-8")) > _MAX_TEXT_BYTES or "\x00" in text:
        raise CohortSourceResolutionError(f"{field_name} exceeds its text bound")
    return text


def _require_exact_object(
    value: object, *, keys: set[str], field_name: str
) -> dict[str, object]:
    if type(value) is not dict or set(value) != keys:
        raise CohortSourceResolutionError(
            f"{field_name} must contain exactly {sorted(keys)}"
        )
    return value


def _require_int(
    value: object, *, minimum: int, maximum: int, field_name: str
) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not minimum <= value <= maximum
    ):
        raise CohortSourceResolutionError(
            f"{field_name} must be an integer from {minimum} to {maximum}"
        )
    return value


def _require_identity(
    value: object, *, pattern: re.Pattern[str], field_name: str
) -> str:
    text = _require_text(value, field_name)
    if pattern.fullmatch(text) is None:
        raise CohortSourceResolutionError(f"{field_name} is malformed")
    return text


def _canonical_username(value: object) -> str:
    username = _require_text(value, "player username")
    try:
        return ChessComRequest.archives(username).canonical_username
    except (DomainValidationError, TypeError) as exc:
        raise CohortSourceResolutionError("player username is invalid") from exc


def _canonical_store_locator(value: object) -> str:
    text = _require_text(value, "player store_locator")
    path = Path(text)
    if not path.is_absolute():
        raise CohortSourceResolutionError("player store_locator must be absolute")
    try:
        metadata = os.lstat(path)
    except FileNotFoundError:
        metadata = None
    except OSError as exc:
        raise CohortSourceResolutionError(
            "player store_locator cannot be inspected"
        ) from exc
    if metadata is not None and stat.S_ISLNK(metadata.st_mode):
        raise CohortSourceResolutionError("player store_locator must be direct")
    try:
        canonical = path.resolve(strict=False)
    except OSError as exc:
        raise CohortSourceResolutionError(
            "player store_locator cannot be canonicalized"
        ) from exc
    return str(canonical)


@dataclass(frozen=True, slots=True)
class CohortSourcePlayerIntent:
    """One player with exactly one source-selection policy."""

    username: str
    store_locator: str
    bundle_ids: tuple[str, ...] = ()
    live_latest_months: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "username", _canonical_username(self.username))
        object.__setattr__(
            self,
            "store_locator",
            _canonical_store_locator(self.store_locator),
        )
        if not isinstance(self.bundle_ids, tuple):
            raise CohortSourceResolutionError("player bundle_ids must be a tuple")
        bundle_ids = tuple(
            _require_identity(
                item,
                pattern=_BUNDLE_ID_RE,
                field_name="player bundle_ids item",
            )
            for item in self.bundle_ids
        )
        if bundle_ids:
            if len(bundle_ids) > MAX_COHORT_MONTHS_PER_PLAYER:
                raise CohortSourceResolutionError("player bundle_ids exceeds its bound")
            if len(set(bundle_ids)) != len(bundle_ids):
                raise CohortSourceResolutionError("player bundle_ids contains duplicates")
            if self.live_latest_months is not None:
                raise CohortSourceResolutionError(
                    "player must choose bundle_ids or live_latest_months, not both"
                )
            object.__setattr__(self, "bundle_ids", tuple(sorted(bundle_ids)))
            return
        if self.live_latest_months is None:
            raise CohortSourceResolutionError(
                "player must choose bundle_ids or live_latest_months"
            )
        object.__setattr__(
            self,
            "live_latest_months",
            _require_int(
                self.live_latest_months,
                minimum=1,
                maximum=MAX_COHORT_MONTHS_PER_PLAYER,
                field_name="player live_latest_months",
            ),
        )

    @property
    def requires_network(self) -> bool:
        return self.live_latest_months is not None

    def selection_mapping(self) -> dict[str, object]:
        if self.bundle_ids:
            return {"bundle_ids": list(self.bundle_ids)}
        assert self.live_latest_months is not None
        return {"live_latest_months": self.live_latest_months}

    def to_mapping(self) -> dict[str, object]:
        return {
            "selection": self.selection_mapping(),
            "store_locator": self.store_locator,
            "username": self.username,
        }


@dataclass(frozen=True, slots=True)
class CohortSourceIntent:
    """Canonical, bounded intent for resolving a cohort's source months."""

    players: tuple[CohortSourcePlayerIntent, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.players, tuple) or not (
            1 <= len(self.players) <= MAX_COHORT_SOURCE_PLAYERS
        ):
            raise CohortSourceResolutionError("players must be a bounded tuple")
        if not all(isinstance(item, CohortSourcePlayerIntent) for item in self.players):
            raise CohortSourceResolutionError(
                "players must contain CohortSourcePlayerIntent values"
            )
        players = tuple(sorted(self.players, key=lambda item: item.username))
        if len({item.username for item in players}) != len(players):
            raise CohortSourceResolutionError(
                "cohort source intent repeats a canonical username"
            )
        object.__setattr__(self, "players", players)

    def to_mapping(self) -> dict[str, object]:
        return {
            "contract_version": COHORT_SOURCE_INTENT_CONTRACT_VERSION,
            "players": [item.to_mapping() for item in self.players],
        }

    @property
    def intent_id(self) -> str:
        return semantic_id(COHORT_SOURCE_INTENT_CONTRACT_VERSION, self.to_mapping())


def parse_cohort_source_intent(value: object) -> CohortSourceIntent:
    """Parse the exact JSON-shaped intent contract and canonicalize it."""

    root = _require_exact_object(
        value,
        keys={"contract_version", "players"},
        field_name="cohort source intent",
    )
    if root["contract_version"] != COHORT_SOURCE_INTENT_CONTRACT_VERSION:
        raise CohortSourceResolutionError(
            "cohort source intent contract_version is unsupported"
        )
    raw_players = root["players"]
    if not isinstance(raw_players, list) or not (
        1 <= len(raw_players) <= MAX_COHORT_SOURCE_PLAYERS
    ):
        raise CohortSourceResolutionError("cohort source intent players is malformed")
    players: list[CohortSourcePlayerIntent] = []
    for index, raw_player in enumerate(raw_players):
        if type(raw_player) is not dict:
            raise CohortSourceResolutionError(f"players[{index}] must be an object")
        keys = set(raw_player)
        exact_keys = {"username", "store_locator", "bundle_ids"}
        live_keys = {"username", "store_locator", "live_latest_months"}
        canonical_keys = {"username", "store_locator", "selection"}
        if keys == canonical_keys:
            if type(raw_player["selection"]) is not dict:
                raise CohortSourceResolutionError(
                    f"players[{index}].selection must be an object"
                )
            selection = raw_player["selection"]
            if set(selection) == {"bundle_ids"}:
                raw_ids = selection["bundle_ids"]
                if not isinstance(raw_ids, list) or not (
                    1 <= len(raw_ids) <= MAX_COHORT_MONTHS_PER_PLAYER
                ):
                    raise CohortSourceResolutionError(
                        f"players[{index}].selection.bundle_ids must be bounded"
                    )
                players.append(
                    CohortSourcePlayerIntent(
                        username=raw_player["username"],  # type: ignore[arg-type]
                        store_locator=raw_player["store_locator"],  # type: ignore[arg-type]
                        bundle_ids=tuple(raw_ids),  # type: ignore[arg-type]
                    )
                )
            elif set(selection) == {"live_latest_months"}:
                players.append(
                    CohortSourcePlayerIntent(
                        username=raw_player["username"],  # type: ignore[arg-type]
                        store_locator=raw_player["store_locator"],  # type: ignore[arg-type]
                        live_latest_months=selection["live_latest_months"],  # type: ignore[arg-type]
                    )
                )
            else:
                raise CohortSourceResolutionError(
                    f"players[{index}].selection must choose exactly one policy"
                )
        elif keys == exact_keys:
            raw_ids = raw_player["bundle_ids"]
            if not isinstance(raw_ids, list) or not (
                1 <= len(raw_ids) <= MAX_COHORT_MONTHS_PER_PLAYER
            ):
                raise CohortSourceResolutionError(
                    f"players[{index}].bundle_ids must be a bounded list"
                )
            players.append(
                CohortSourcePlayerIntent(
                    username=raw_player["username"],  # type: ignore[arg-type]
                    store_locator=raw_player["store_locator"],  # type: ignore[arg-type]
                    bundle_ids=tuple(raw_ids),  # type: ignore[arg-type]
                )
            )
        elif keys == live_keys:
            players.append(
                CohortSourcePlayerIntent(
                    username=raw_player["username"],  # type: ignore[arg-type]
                    store_locator=raw_player["store_locator"],  # type: ignore[arg-type]
                    live_latest_months=raw_player["live_latest_months"],  # type: ignore[arg-type]
                )
            )
        else:
            raise CohortSourceResolutionError(
                f"players[{index}] must select exactly bundle_ids or "
                "live_latest_months"
            )
    return CohortSourceIntent(tuple(players))


def load_cohort_source_intent(path: Path) -> CohortSourceIntent:
    """Read a bounded direct UTF-8 intent without writing or resolving sources."""

    if not isinstance(path, Path) or not path.is_absolute():
        raise CohortSourceResolutionError("source intent path must be absolute")
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise CohortSourceResolutionError("source intent cannot be opened directly") from exc
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise CohortSourceResolutionError("source intent must be a regular file")
        if not 1 <= metadata.st_size <= MAX_COHORT_SOURCE_INTENT_BYTES:
            raise CohortSourceResolutionError("source intent size is outside its bound")
        chunks: list[bytes] = []
        remaining = MAX_COHORT_SOURCE_INTENT_BYTES + 1
        while remaining:
            chunk = os.read(descriptor, min(64 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        body = b"".join(chunks)
        final_metadata = os.fstat(descriptor)
        if (
            len(body) != metadata.st_size
            or final_metadata.st_size != metadata.st_size
            or final_metadata.st_mtime_ns != metadata.st_mtime_ns
        ):
            raise CohortSourceResolutionError("source intent changed while being read")
    finally:
        os.close(descriptor)
    try:
        payload = json.loads(
            body.decode("utf-8", errors="strict"),
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=_reject_constant,
            parse_float=_reject_float,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        if isinstance(exc, CohortSourceResolutionError):
            raise
        raise CohortSourceResolutionError("source intent is not strict UTF-8 JSON") from exc
    return parse_cohort_source_intent(payload)


@dataclass(frozen=True, slots=True)
class CohortSourceResolutionAction:
    action: str
    username: str
    store_locator: str
    bundle_ids: tuple[str, ...] = ()
    live_latest_months: int | None = None

    def to_mapping(self) -> dict[str, object]:
        mapping: dict[str, object] = {
            "action": self.action,
            "store_locator": self.store_locator,
            "username": self.username,
        }
        if self.bundle_ids:
            mapping["bundle_ids"] = list(self.bundle_ids)
        if self.live_latest_months is not None:
            mapping["live_latest_months"] = self.live_latest_months
        return mapping


@dataclass(frozen=True, slots=True)
class CohortSourceResolutionPlan:
    intent_id: str
    output_path: Path
    existing_manifest: bool
    actions: tuple[CohortSourceResolutionAction, ...]

    @property
    def requires_network(self) -> bool:
        return any(
            action.action
            in {"collect_and_freeze_latest_selection", "resume_frozen_months"}
            for action in self.actions
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "actions": [item.to_mapping() for item in self.actions],
            "database_writes": False,
            "existing_manifest": self.existing_manifest,
            "intent_id": self.intent_id,
            "mode": "read-only-cohort-source-resolution-plan",
            "output_path": str(self.output_path),
            "resolved_manifest_write_required": not self.existing_manifest,
            "source_network_required": self.requires_network,
        }


@dataclass(frozen=True, slots=True)
class CohortSourceResolutionResult:
    plan: CohortSourceResolutionPlan
    mode: str
    resolved_sources: Mapping[str, object] | None
    bytes_written: int
    content_hash: str | None

    def to_mapping(self) -> dict[str, object]:
        return {
            "bytes_written": self.bytes_written,
            "content_hash": self.content_hash,
            "mode": self.mode,
            "plan": self.plan.to_mapping(),
            "resolved_sources": (
                dict(self.resolved_sources)
                if self.resolved_sources is not None
                else None
            ),
        }


def _normalize_output_path(output_path: Path) -> Path:
    if not isinstance(output_path, Path) or not output_path.is_absolute():
        raise CohortSourceResolutionError("resolved source output path must be absolute")
    if Path(os.path.normpath(str(output_path))) != output_path:
        raise CohortSourceResolutionError(
            "resolved source output path must be lexically normalized"
        )
    try:
        raw_status = os.lstat(output_path)
    except FileNotFoundError:
        raw_status = None
    except OSError as exc:
        raise CohortSourceResolutionError(
            "resolved source output path cannot be inspected"
        ) from exc
    if raw_status is not None and (
        stat.S_ISLNK(raw_status.st_mode) or not stat.S_ISREG(raw_status.st_mode)
    ):
        raise CohortSourceResolutionError(
            "resolved source output must be a direct regular file"
        )
    current = output_path.parent
    while True:
        try:
            parent_status = os.lstat(current)
        except OSError as exc:
            raise CohortSourceResolutionError(
                "resolved source output parent does not exist"
            ) from exc
        if stat.S_ISLNK(parent_status.st_mode) or not stat.S_ISDIR(
            parent_status.st_mode
        ):
            if not (
                stat.S_ISLNK(parent_status.st_mode)
                and current.parent == Path(current.anchor)
            ):
                raise CohortSourceResolutionError(
                    "resolved source output parent must be a direct directory"
                )
        if current.parent == current:
            break
        current = current.parent
    try:
        return output_path.resolve(strict=False)
    except OSError as exc:
        raise CohortSourceResolutionError(
            "resolved source output path cannot be canonicalized"
        ) from exc


def _planned_player_action(
    intent: CohortSourceIntent,
    destination: Path,
    player: CohortSourcePlayerIntent,
) -> str:
    if _checkpoint_exists(
        _player_checkpoint_path(destination, intent.intent_id, player.username),
        "source player checkpoint",
    ):
        return "validate_player_checkpoint"
    if not player.requires_network:
        return "verify_exact_bundles"
    selection_path = _selection_checkpoint_path(
        destination, intent.intent_id, player.username
    )
    if not _checkpoint_exists(selection_path, "source selection checkpoint"):
        return "collect_and_freeze_latest_selection"
    payload, _ = _read_existing_manifest(selection_path)
    selection = _validate_portable_source_selection(
        payload,
        intent_id=intent.intent_id,
        player=player,
        field_name="source selection checkpoint",
    )
    month_paths = (
        _month_checkpoint_path(
            destination,
            intent.intent_id,
            player.username,
            int(item["year"]),
            int(item["month"]),
        )
        for item in selection["months"]  # type: ignore[index]
    )
    if all(
        _checkpoint_exists(path, "source month checkpoint")
        for path in month_paths
    ):
        return "assemble_frozen_months"
    return "resume_frozen_months"


def plan_cohort_source_resolution(
    intent: CohortSourceIntent, output_path: Path
) -> CohortSourceResolutionPlan:
    """Build a zero-write, zero-network source-resolution plan."""

    if not isinstance(intent, CohortSourceIntent):
        raise CohortSourceResolutionError("intent must be CohortSourceIntent")
    destination = _normalize_output_path(output_path)
    existing = destination.exists()
    if existing:
        actions = tuple(
            CohortSourceResolutionAction(
                action="validate_existing_manifest",
                username=player.username,
                store_locator=player.store_locator,
                bundle_ids=player.bundle_ids,
                live_latest_months=player.live_latest_months,
            )
            for player in intent.players
        )
    else:
        actions = tuple(
            CohortSourceResolutionAction(
                action=_planned_player_action(intent, destination, player),
                username=player.username,
                store_locator=player.store_locator,
                bundle_ids=player.bundle_ids,
                live_latest_months=player.live_latest_months,
            )
            for player in intent.players
        )
    return CohortSourceResolutionPlan(
        intent_id=intent.intent_id,
        output_path=destination,
        existing_manifest=existing,
        actions=actions,
    )


def _player_checkpoint_path(
    output_path: Path, intent_id: str, username: str
) -> Path:
    digest = hashlib.sha256(f"{intent_id}\0{username}".encode("utf-8")).hexdigest()
    return output_path.parent / f".{output_path.name}.{digest}.source-checkpoint.json"


def _selection_checkpoint_path(
    output_path: Path, intent_id: str, username: str
) -> Path:
    digest = hashlib.sha256(
        f"{intent_id}\0{username}\0archive-selection".encode("utf-8")
    ).hexdigest()
    return output_path.parent / (
        f".{output_path.name}.{digest}.source-selection-checkpoint.json"
    )


def _month_checkpoint_path(
    output_path: Path,
    intent_id: str,
    username: str,
    year: int,
    month: int,
) -> Path:
    digest = hashlib.sha256(
        f"{intent_id}\0{username}\0{year:04d}-{month:02d}".encode("utf-8")
    ).hexdigest()
    return output_path.parent / (
        f".{output_path.name}.{digest}.source-month-checkpoint.json"
    )


def _route_bundle_month(
    player: CohortSourcePlayerIntent, bundle_id: str
) -> tuple[int, int]:
    path = Path(player.store_locator)
    try:
        metadata = os.lstat(path)
    except OSError:
        raise CohortSourceResolutionError(
            f"source store does not exist for {player.username}"
        ) from None
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
        raise CohortSourceResolutionError(
            f"source store is not a direct regular file for {player.username}"
        )
    try:
        uri = path.resolve(strict=True).as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            connection.execute("PRAGMA trusted_schema = OFF")
            connection.execute("PRAGMA query_only = ON")
            rows = connection.execute(
                "SELECT username, year, month FROM chesscom_month_bundles_v3 "
                "WHERE bundle_id = ? LIMIT 2",
                (bundle_id,),
            ).fetchall()
    except (OSError, sqlite3.Error):
        raise CohortSourceResolutionError(
            f"cannot route exact bundle in source store for {player.username}"
        ) from None
    if len(rows) != 1 or str(rows[0][0]) != player.username:
        raise CohortSourceResolutionError(
            f"exact bundle does not belong to {player.username}"
        )
    year = _require_int(
        rows[0][1], minimum=2007, maximum=9999, field_name="bundle year"
    )
    month = _require_int(
        rows[0][2], minimum=1, maximum=12, field_name="bundle month"
    )
    return year, month


def _month_mapping(bundle: TrustedChessComMonthBundle) -> dict[str, object]:
    return {
        "bundle_id": bundle.bundle_id,
        "game_count": bundle.game_count,
        "json_acquisition_id": bundle.json_acquisition_id,
        "json_content_hash": bundle.json_content_hash,
        "json_retrieved_at_utc": utc_text(bundle.json_retrieved_at_utc),
        "month": bundle.month,
        "pgn_acquisition_id": bundle.pgn_acquisition_id,
        "pgn_content_hash": bundle.pgn_content_hash,
        "pgn_retrieved_at_utc": utc_text(bundle.pgn_retrieved_at_utc),
        "year": bundle.year,
    }


def _verify_month(
    player: CohortSourcePlayerIntent,
    *,
    year: int,
    month: int,
    expected_bundle_id: str,
    expected_json_id: str | None,
    expected_pgn_id: str | None,
    inventory_reader: InventoryReader,
) -> dict[str, object]:
    try:
        inventory = inventory_reader(
            Path(player.store_locator),
            username=player.username,
            year=year,
            month=month,
            max_bundles=64,
        )
    except (ChessComInventoryError, DomainValidationError, OSError, TypeError) as exc:
        raise CohortSourceResolutionError(
            f"trusted inventory verification failed for {player.username} "
            f"{year:04d}-{month:02d}"
        ) from exc
    if not isinstance(inventory, TrustedChessComBundleInventory):
        raise CohortSourceResolutionError("inventory_reader returned an invalid result")
    if inventory.truncated:
        raise CohortSourceResolutionError(
            f"trusted bundle inventory is truncated for {player.username} "
            f"{year:04d}-{month:02d}"
        )
    exact = tuple(
        item for item in inventory.bundles if item.bundle_id == expected_bundle_id
    )
    if len(exact) != 1:
        raise CohortSourceResolutionError(
            f"exact bundle selection is unavailable for {player.username} "
            f"{year:04d}-{month:02d}"
        )
    bundle = exact[0]
    if expected_json_id is not None and bundle.json_acquisition_id != expected_json_id:
        raise CohortSourceResolutionError("collector JSON acquisition identity changed")
    if expected_pgn_id is not None and bundle.pgn_acquisition_id != expected_pgn_id:
        raise CohortSourceResolutionError("collector PGN acquisition identity changed")
    return _month_mapping(bundle)


def _resolve_exact_player(
    player: CohortSourcePlayerIntent, *, inventory_reader: InventoryReader
) -> dict[str, object]:
    routed = [
        (*_route_bundle_month(player, bundle_id), bundle_id)
        for bundle_id in player.bundle_ids
    ]
    months = {(year, month) for year, month, _ in routed}
    if len(months) != len(routed):
        raise CohortSourceResolutionError(
            f"exact bundle selection repeats a month for {player.username}"
        )
    verified = [
        _verify_month(
            player,
            year=year,
            month=month,
            expected_bundle_id=bundle_id,
            expected_json_id=None,
            expected_pgn_id=None,
            inventory_reader=inventory_reader,
        )
        for year, month, bundle_id in sorted(routed)
    ]
    return {
        "months": verified,
        **player.to_mapping(),
    }


def _returned_acquisition_id(value: object, field_name: str) -> str:
    try:
        acquisition_id = value.acquisition.acquisition_id  # type: ignore[attr-defined]
    except AttributeError as exc:
        raise CohortSourceResolutionError(
            f"collector result has no {field_name} acquisition identity"
        ) from exc
    return _require_identity(
        acquisition_id,
        pattern=_SOURCE_ID_RE,
        field_name=f"collector {field_name} acquisition_id",
    )


def _checkpoint_exists(path: Path, field_name: str) -> bool:
    try:
        metadata = os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise CohortSourceResolutionError(f"{field_name} cannot be inspected") from exc
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
        raise CohortSourceResolutionError(f"{field_name} must be a direct regular file")
    return True


def _selection_checkpoint_payload(
    intent: CohortSourceIntent,
    player: CohortSourcePlayerIntent,
    index: ChessComCollectedResponse,
) -> dict[str, object]:
    assert player.live_latest_months is not None
    if not isinstance(index.parsed, ChessComArchiveIndex):
        raise CohortSourceResolutionError("collector archive response is malformed")
    selected = index.parsed.months[-player.live_latest_months :]
    if not selected:
        raise CohortSourceResolutionError("Chess.com archive index contained no months")
    identity: dict[str, object] = {
        "archive_acquisition_id": index.acquisition.acquisition_id,
        "archive_content_hash": index.acquisition.content_hash,
        "archive_retrieved_at_utc": utc_text(index.acquisition.retrieved_at_utc),
        "contract_version": COHORT_SOURCE_SELECTION_CHECKPOINT_CONTRACT_VERSION,
        "intent_id": intent.intent_id,
        "live_latest_months": player.live_latest_months,
        "months": [
            {"month": item.month, "year": item.year} for item in selected
        ],
        "username": player.username,
    }
    return {
        **identity,
        "selection_checkpoint_id": semantic_id(
            COHORT_SOURCE_SELECTION_CHECKPOINT_CONTRACT_VERSION, identity
        ),
    }


def _read_selection_checkpoint(
    path: Path,
    intent: CohortSourceIntent,
    player: CohortSourcePlayerIntent,
    collector: _Collector | None,
) -> dict[str, object]:
    payload, _ = _read_existing_manifest(path)
    root = _require_exact_object(
        payload,
        keys={
            "archive_acquisition_id",
            "archive_content_hash",
            "archive_retrieved_at_utc",
            "contract_version",
            "intent_id",
            "live_latest_months",
            "months",
            "selection_checkpoint_id",
            "username",
        },
        field_name="source selection checkpoint",
    )
    if root["contract_version"] != COHORT_SOURCE_SELECTION_CHECKPOINT_CONTRACT_VERSION:
        raise CohortSourceResolutionError("source selection checkpoint version is unsupported")
    assert player.live_latest_months is not None
    if (
        root["intent_id"] != intent.intent_id
        or root["username"] != player.username
        or root["live_latest_months"] != player.live_latest_months
    ):
        raise CohortSourceResolutionError("source selection checkpoint conflicts")
    acquisition_id = _require_identity(
        root["archive_acquisition_id"],
        pattern=_SOURCE_ID_RE,
        field_name="archive acquisition_id",
    )
    content_hash = _require_identity(
        root["archive_content_hash"],
        pattern=_HASH_RE,
        field_name="archive content_hash",
    )
    retrieved_text = _require_text(
        root["archive_retrieved_at_utc"], "archive retrieved_at_utc"
    )
    try:
        retrieved = parse_utc_text(retrieved_text, "archive retrieved_at_utc")
    except DomainValidationError as exc:
        raise CohortSourceResolutionError("archive retrieved_at_utc is invalid") from exc
    if utc_text(retrieved) != retrieved_text:
        raise CohortSourceResolutionError("archive retrieved_at_utc is not canonical")
    raw_months = root["months"]
    if not isinstance(raw_months, list) or not (
        1 <= len(raw_months) <= player.live_latest_months
    ):
        raise CohortSourceResolutionError("source selection months is outside its bound")
    months: list[dict[str, int]] = []
    for offset, item in enumerate(raw_months):
        row = _require_exact_object(
            item,
            keys={"month", "year"},
            field_name=f"source selection months[{offset}]",
        )
        months.append(
            {
                "month": _require_int(
                    row["month"], minimum=1, maximum=12, field_name="month"
                ),
                "year": _require_int(
                    row["year"], minimum=2007, maximum=9999, field_name="year"
                ),
            }
        )
    month_keys = [(item["year"], item["month"]) for item in months]
    if month_keys != sorted(month_keys) or len(set(month_keys)) != len(month_keys):
        raise CohortSourceResolutionError("source selection months is not canonical")
    identity = {key: root[key] for key in root if key != "selection_checkpoint_id"}
    checkpoint_id = _require_identity(
        root["selection_checkpoint_id"],
        pattern=_SELECTION_CHECKPOINT_ID_RE,
        field_name="selection_checkpoint_id",
    )
    if checkpoint_id != semantic_id(
        COHORT_SOURCE_SELECTION_CHECKPOINT_CONTRACT_VERSION, identity
    ):
        raise CohortSourceResolutionError("source selection checkpoint identity conflicts")
    try:
        store = (
            collector.store  # type: ignore[attr-defined]
            if collector is not None
            else ChessComEvidenceStore(Path(player.store_locator))
        )
        acquisition = store.acquisitions.get(acquisition_id)  # type: ignore[attr-defined]
        store.acquisitions.require_validated(acquisition)  # type: ignore[attr-defined]
        raw = store.acquisitions.load_raw(acquisition)  # type: ignore[attr-defined]
    except Exception as exc:
        raise CohortSourceResolutionError(
            "source selection archive evidence is unavailable"
        ) from exc
    expected_request = ChessComRequest.archives(player.username)
    if (
        acquisition.request_id != expected_request.request_id
        or acquisition.canonical_url != expected_request.canonical_url
        or acquisition.content_hash != content_hash
        or acquisition.retrieved_at_utc != retrieved
    ):
        raise CohortSourceResolutionError("source selection archive lineage conflicts")
    try:
        parsed = parse_chesscom_archive_index(raw, request_contract=expected_request)
    except DomainValidationError as exc:
        raise CohortSourceResolutionError("source selection archive cannot be replayed") from exc
    expected_months = [
        {"month": item.month, "year": item.year}
        for item in parsed.months[-player.live_latest_months :]
    ]
    if expected_months != months:
        raise CohortSourceResolutionError("source selection month list conflicts")
    return root


def _resolve_or_reuse_selection(
    intent: CohortSourceIntent,
    player: CohortSourcePlayerIntent,
    output_path: Path,
    collector: _Collector | None,
) -> dict[str, object]:
    selection_path = _selection_checkpoint_path(
        output_path, intent.intent_id, player.username
    )
    if _checkpoint_exists(selection_path, "source selection checkpoint"):
        return _read_selection_checkpoint(
            selection_path, intent, player, collector
        )
    if collector is None:
        raise CohortSourceResolutionError(
            f"live archive selection requires network permission for {player.username}"
        )
    try:
        index = collector.collect(ChessComRequest.archives(player.username))
    except Exception as exc:
        raise CohortSourceResolutionError(
            f"live archive collection failed for {player.username}"
        ) from exc
    payload = _selection_checkpoint_payload(intent, player, index)
    checked = _validate_portable_source_selection(
        payload,
        intent_id=intent.intent_id,
        player=player,
        field_name="collector source selection",
    )
    _verify_portable_archive_selection(player, checked)
    _write_manifest_no_overwrite(selection_path, payload)
    return _read_selection_checkpoint(selection_path, intent, player, None)


def _month_checkpoint_payload(
    intent: CohortSourceIntent,
    player: CohortSourcePlayerIntent,
    selection_checkpoint_id: str,
    month: Mapping[str, object],
) -> dict[str, object]:
    identity: dict[str, object] = {
        "contract_version": COHORT_SOURCE_MONTH_CHECKPOINT_CONTRACT_VERSION,
        "intent_id": intent.intent_id,
        "month": dict(month),
        "selection_checkpoint_id": selection_checkpoint_id,
        "username": player.username,
    }
    return {
        **identity,
        "month_checkpoint_id": semantic_id(
            COHORT_SOURCE_MONTH_CHECKPOINT_CONTRACT_VERSION, identity
        ),
    }


def _read_month_checkpoint(
    path: Path,
    intent: CohortSourceIntent,
    player: CohortSourcePlayerIntent,
    selection_checkpoint_id: str,
    *,
    year: int,
    month: int,
    inventory_reader: InventoryReader,
) -> dict[str, object]:
    payload, _ = _read_existing_manifest(path)
    root = _require_exact_object(
        payload,
        keys={
            "contract_version",
            "intent_id",
            "month",
            "month_checkpoint_id",
            "selection_checkpoint_id",
            "username",
        },
        field_name="source month checkpoint",
    )
    if (
        root["contract_version"] != COHORT_SOURCE_MONTH_CHECKPOINT_CONTRACT_VERSION
        or root["intent_id"] != intent.intent_id
        or root["selection_checkpoint_id"] != selection_checkpoint_id
        or root["username"] != player.username
    ):
        raise CohortSourceResolutionError("source month checkpoint conflicts")
    checked_month = _validate_month_shape(root["month"], "source month checkpoint.month")
    if checked_month["year"] != year or checked_month["month"] != month:
        raise CohortSourceResolutionError("source month checkpoint routes another month")
    identity = {key: root[key] for key in root if key != "month_checkpoint_id"}
    checkpoint_id = _require_identity(
        root["month_checkpoint_id"],
        pattern=_MONTH_CHECKPOINT_ID_RE,
        field_name="month_checkpoint_id",
    )
    if checkpoint_id != semantic_id(
        COHORT_SOURCE_MONTH_CHECKPOINT_CONTRACT_VERSION, identity
    ):
        raise CohortSourceResolutionError("source month checkpoint identity conflicts")
    current = _verify_month(
        player,
        year=year,
        month=month,
        expected_bundle_id=str(checked_month["bundle_id"]),
        expected_json_id=str(checked_month["json_acquisition_id"]),
        expected_pgn_id=str(checked_month["pgn_acquisition_id"]),
        inventory_reader=inventory_reader,
    )
    if current != checked_month:
        raise CohortSourceResolutionError("source month checkpoint inventory changed")
    return checked_month


def _resolve_live_player(
    intent: CohortSourceIntent,
    player: CohortSourcePlayerIntent,
    output_path: Path,
    *,
    collector_factory: CollectorFactory | None,
    inventory_reader: InventoryReader,
) -> dict[str, object]:
    assert player.live_latest_months is not None
    collector: _Collector | None = None

    def require_collector() -> _Collector:
        nonlocal collector
        if collector is not None:
            return collector
        if collector_factory is None:
            raise CohortSourceResolutionError(
                f"live source resolution requires network permission for {player.username}"
            )
        try:
            candidate = collector_factory(player)
            candidate.collect
            candidate.store  # type: ignore[attr-defined]
            candidate.clock
        except (AttributeError, TypeError) as exc:
            raise CohortSourceResolutionError(
                "collector_factory returned an invalid granular collector for "
                f"{player.username}"
            ) from exc
        collector = candidate
        return candidate

    selection_path = _selection_checkpoint_path(
        output_path, intent.intent_id, player.username
    )
    selection = _resolve_or_reuse_selection(
        intent,
        player,
        output_path,
        None
        if _checkpoint_exists(selection_path, "source selection checkpoint")
        else require_collector(),
    )
    selection_id = str(selection["selection_checkpoint_id"])
    verified: list[dict[str, object]] = []
    for selected in selection["months"]:  # type: ignore[union-attr]
        year = int(selected["year"])
        month = int(selected["month"])
        checkpoint_path = _month_checkpoint_path(
            output_path, intent.intent_id, player.username, year, month
        )
        if _checkpoint_exists(checkpoint_path, "source month checkpoint"):
            verified.append(
                _read_month_checkpoint(
                    checkpoint_path,
                    intent,
                    player,
                    selection_id,
                    year=year,
                    month=month,
                    inventory_reader=inventory_reader,
                )
            )
            continue
        active_collector = require_collector()
        try:
            collect = active_collector.collect
            store = active_collector.store  # type: ignore[attr-defined]
            record_month_bundle = store.record_month_bundle
            collector_clock = active_collector.clock
        except (AttributeError, TypeError) as exc:
            raise CohortSourceResolutionError(
                "granular collector lost its required interface"
            ) from exc
        try:
            json_result = collect(
                ChessComRequest.month_json(player.username, year, month)
            )
            pgn_result = collect(
                ChessComRequest.month_pgn(player.username, year, month)
            )
            if not isinstance(json_result.parsed, ChessComMonthlyJson) or not isinstance(
                pgn_result.parsed, ChessComMonthlyPgn
            ):
                raise CohortSourceResolutionError(
                    "collector returned the wrong monthly response type"
                )
            bundle_id = record_month_bundle(
                json_result,
                pgn_result,
                assessed_at_utc=collector_clock(),
            )
        except CohortSourceResolutionError:
            raise
        except Exception as exc:
            raise CohortSourceResolutionError(
                f"live month collection failed for {player.username} "
                f"{year:04d}-{month:02d}"
            ) from exc
        month_mapping = _verify_month(
            player,
            year=year,
            month=month,
            expected_bundle_id=_require_identity(
                bundle_id,
                pattern=_BUNDLE_ID_RE,
                field_name="collector bundle_id",
            ),
            expected_json_id=_returned_acquisition_id(json_result, "JSON"),
            expected_pgn_id=_returned_acquisition_id(pgn_result, "PGN"),
            inventory_reader=inventory_reader,
        )
        payload = _month_checkpoint_payload(
            intent, player, selection_id, month_mapping
        )
        _write_manifest_no_overwrite(checkpoint_path, payload)
        verified.append(
            _read_month_checkpoint(
                checkpoint_path,
                intent,
                player,
                selection_id,
                year=year,
                month=month,
                inventory_reader=inventory_reader,
            )
        )
    return {
        "months": verified,
        "source_selection": dict(selection),
        **player.to_mapping(),
    }


def _resolved_payload(
    intent: CohortSourceIntent, players: list[dict[str, object]]
) -> dict[str, object]:
    identity: dict[str, object] = {
        "contract_version": COHORT_RESOLVED_SOURCES_CONTRACT_VERSION,
        "intent_id": intent.intent_id,
        "players": players,
    }
    return {
        **identity,
        "resolved_source_id": semantic_id(
            COHORT_RESOLVED_SOURCES_CONTRACT_VERSION, identity
        ),
    }


def _validate_month_shape(value: object, field_name: str) -> dict[str, object]:
    month = _require_exact_object(
        value,
        keys={
            "bundle_id",
            "game_count",
            "json_acquisition_id",
            "json_content_hash",
            "json_retrieved_at_utc",
            "month",
            "pgn_acquisition_id",
            "pgn_content_hash",
            "pgn_retrieved_at_utc",
            "year",
        },
        field_name=field_name,
    )
    _require_identity(
        month["bundle_id"], pattern=_BUNDLE_ID_RE, field_name=f"{field_name}.bundle_id"
    )
    _require_identity(
        month["json_acquisition_id"],
        pattern=_SOURCE_ID_RE,
        field_name=f"{field_name}.json_acquisition_id",
    )
    _require_identity(
        month["pgn_acquisition_id"],
        pattern=_SOURCE_ID_RE,
        field_name=f"{field_name}.pgn_acquisition_id",
    )
    for key in ("json_content_hash", "pgn_content_hash"):
        _require_identity(
            month[key], pattern=_HASH_RE, field_name=f"{field_name}.{key}"
        )
    _require_int(month["year"], minimum=2007, maximum=9999, field_name="year")
    _require_int(month["month"], minimum=1, maximum=12, field_name="month")
    _require_int(
        month["game_count"],
        minimum=1,
        maximum=MAX_MONTH_GAMES,
        field_name="game_count",
    )
    for key in ("json_retrieved_at_utc", "pgn_retrieved_at_utc"):
        text = _require_text(month[key], f"{field_name}.{key}")
        try:
            timestamp = parse_utc_text(text, f"{field_name}.{key}")
        except DomainValidationError as exc:
            raise CohortSourceResolutionError(f"{field_name}.{key} is invalid") from exc
        if utc_text(timestamp) != text:
            raise CohortSourceResolutionError(f"{field_name}.{key} is not canonical")
    return month


def _validate_portable_source_selection(
    value: object,
    *,
    intent_id: str,
    player: CohortSourcePlayerIntent,
    field_name: str,
) -> dict[str, object]:
    assert player.live_latest_months is not None
    selection = _require_exact_object(
        value,
        keys={
            "archive_acquisition_id",
            "archive_content_hash",
            "archive_retrieved_at_utc",
            "contract_version",
            "intent_id",
            "live_latest_months",
            "months",
            "selection_checkpoint_id",
            "username",
        },
        field_name=field_name,
    )
    if (
        selection["contract_version"]
        != COHORT_SOURCE_SELECTION_CHECKPOINT_CONTRACT_VERSION
        or selection["intent_id"] != intent_id
        or selection["username"] != player.username
        or selection["live_latest_months"] != player.live_latest_months
    ):
        raise CohortSourceResolutionError(f"{field_name} conflicts")
    _require_identity(
        selection["archive_acquisition_id"],
        pattern=_SOURCE_ID_RE,
        field_name=f"{field_name}.archive_acquisition_id",
    )
    _require_identity(
        selection["archive_content_hash"],
        pattern=_HASH_RE,
        field_name=f"{field_name}.archive_content_hash",
    )
    retrieved_text = _require_text(
        selection["archive_retrieved_at_utc"],
        f"{field_name}.archive_retrieved_at_utc",
    )
    try:
        retrieved = parse_utc_text(
            retrieved_text, f"{field_name}.archive_retrieved_at_utc"
        )
    except DomainValidationError as exc:
        raise CohortSourceResolutionError(
            f"{field_name}.archive_retrieved_at_utc is invalid"
        ) from exc
    if utc_text(retrieved) != retrieved_text:
        raise CohortSourceResolutionError(
            f"{field_name}.archive_retrieved_at_utc is not canonical"
        )
    raw_months = selection["months"]
    if not isinstance(raw_months, list) or not (
        1 <= len(raw_months) <= player.live_latest_months
    ):
        raise CohortSourceResolutionError(f"{field_name}.months is outside its bound")
    months: list[dict[str, int]] = []
    for offset, raw_month in enumerate(raw_months):
        item = _require_exact_object(
            raw_month,
            keys={"month", "year"},
            field_name=f"{field_name}.months[{offset}]",
        )
        months.append(
            {
                "month": _require_int(
                    item["month"], minimum=1, maximum=12, field_name="month"
                ),
                "year": _require_int(
                    item["year"], minimum=2007, maximum=9999, field_name="year"
                ),
            }
        )
    keys = [(item["year"], item["month"]) for item in months]
    if keys != sorted(keys) or len(set(keys)) != len(keys):
        raise CohortSourceResolutionError(f"{field_name}.months is not canonical")
    identity = {
        key: selection[key]
        for key in selection
        if key != "selection_checkpoint_id"
    }
    checkpoint_id = _require_identity(
        selection["selection_checkpoint_id"],
        pattern=_SELECTION_CHECKPOINT_ID_RE,
        field_name=f"{field_name}.selection_checkpoint_id",
    )
    if checkpoint_id != semantic_id(
        COHORT_SOURCE_SELECTION_CHECKPOINT_CONTRACT_VERSION, identity
    ):
        raise CohortSourceResolutionError(f"{field_name} identity conflicts")
    return selection


def _verify_portable_archive_selection(
    player: CohortSourcePlayerIntent,
    selection: Mapping[str, object],
) -> None:
    database_path = Path(player.store_locator)
    try:
        metadata = os.lstat(database_path)
    except OSError as exc:
        raise CohortSourceResolutionError(
            "source selection store is unavailable"
        ) from exc
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
        raise CohortSourceResolutionError(
            "source selection store must be a direct regular file"
        )
    request = ChessComRequest.archives(player.username)
    acquisition_id = str(selection["archive_acquisition_id"])
    try:
        uri = database_path.resolve(strict=True).as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA trusted_schema = OFF")
            connection.execute("PRAGMA query_only = ON")
            connection.execute("BEGIN")
            row, raw, retrieved_at = _verify_exact_observation(
                connection,
                database_path,
                acquisition_id=acquisition_id,
                request=request,
                accepted_content_types=CHESSCOM_JSON_CONTENT_TYPES,
                parser_version=CHESSCOM_ARCHIVE_INDEX_PARSER_VERSION,
            )
            parsed = parse_chesscom_archive_index(raw, request_contract=request)
            _verify_parsed_summary(
                connection,
                acquisition_id=acquisition_id,
                parser_version=CHESSCOM_ARCHIVE_INDEX_PARSER_VERSION,
                response_kind="archive_index_json",
                username=player.username,
                year=None,  # type: ignore[arg-type]
                month=None,  # type: ignore[arg-type]
                item_count=len(parsed.months),
                parsed_at_utc=retrieved_at,
            )
            archive_rows = connection.execute(
                "SELECT acquisition_id, parser_version, username, year, month, "
                "canonical_month_url FROM chesscom_archive_months_v2 "
                "WHERE acquisition_id = ? AND parser_version = ? "
                "ORDER BY year, month LIMIT 1201",
                (acquisition_id, CHESSCOM_ARCHIVE_INDEX_PARSER_VERSION),
            ).fetchall()
            expected_rows = [
                {
                    "acquisition_id": acquisition_id,
                    "canonical_month_url": item.canonical_url,
                    "month": item.month,
                    "parser_version": CHESSCOM_ARCHIVE_INDEX_PARSER_VERSION,
                    "username": player.username,
                    "year": item.year,
                }
                for item in parsed.months
            ]
            actual_rows = [
                {key: item[key] for key in item.keys()} for item in archive_rows
            ]
            if actual_rows != expected_rows:
                raise CohortSourceResolutionError(
                    "source selection archive normalized rows conflict"
                )
            connection.execute("COMMIT")
    except CohortSourceResolutionError:
        raise
    except (OSError, sqlite3.Error, PerformanceReplayError, DomainValidationError) as exc:
        raise CohortSourceResolutionError(
            "source selection archive evidence failed strict replay"
        ) from exc
    if (
        row["content_hash"] != selection["archive_content_hash"]
        or utc_text(retrieved_at) != selection["archive_retrieved_at_utc"]
    ):
        raise CohortSourceResolutionError(
            "source selection archive identity differs from frozen selection"
        )
    assert player.live_latest_months is not None
    expected_tail = [
        {"month": item.month, "year": item.year}
        for item in parsed.months[-player.live_latest_months :]
    ]
    if expected_tail != selection["months"]:
        raise CohortSourceResolutionError(
            "source selection months are not the exact frozen archive tail"
        )


def _validate_resolved_player(
    raw_player: object,
    player_intent: CohortSourcePlayerIntent,
    *,
    intent_id: str,
    field_name: str,
    inventory_reader: InventoryReader,
) -> dict[str, object]:
    expected_keys = {"months", "selection", "store_locator", "username"}
    if player_intent.requires_network:
        expected_keys.add("source_selection")
    player = _require_exact_object(
        raw_player,
        keys=expected_keys,
        field_name=field_name,
    )
    if (
        player["username"] != player_intent.username
        or player["store_locator"] != player_intent.store_locator
        or player["selection"] != player_intent.selection_mapping()
    ):
        raise CohortSourceResolutionError(f"{field_name} conflicts with intent")
    raw_months = player["months"]
    maximum = (
        len(player_intent.bundle_ids)
        if player_intent.bundle_ids
        else player_intent.live_latest_months
    )
    assert maximum is not None
    if not isinstance(raw_months, list) or not 1 <= len(raw_months) <= maximum:
        raise CohortSourceResolutionError(f"{field_name} months is outside its bound")
    if player_intent.bundle_ids and len(raw_months) != maximum:
        raise CohortSourceResolutionError(f"{field_name} omitted an exact bundle")
    checked = [
        _validate_month_shape(item, f"{field_name}.months[{offset}]")
        for offset, item in enumerate(raw_months)
    ]
    order = [
        (int(item["year"]), int(item["month"]), str(item["bundle_id"]))
        for item in checked
    ]
    if order != sorted(order) or len({item[:2] for item in order}) != len(order):
        raise CohortSourceResolutionError(
            f"{field_name} months is not canonical and unique"
        )
    if player_intent.bundle_ids and {
        str(item["bundle_id"]) for item in checked
    } != set(player_intent.bundle_ids):
        raise CohortSourceResolutionError(f"{field_name} exact bundle set conflicts")
    if player_intent.requires_network:
        selection = _validate_portable_source_selection(
            player["source_selection"],
            intent_id=intent_id,
            player=player_intent,
            field_name=f"{field_name}.source_selection",
        )
        selected_months = [
            (int(item["year"]), int(item["month"]))
            for item in selection["months"]  # type: ignore[index]
        ]
        if selected_months != [item[:2] for item in order]:
            raise CohortSourceResolutionError(
                f"{field_name} months differ from the frozen archive selection"
            )
        _verify_portable_archive_selection(player_intent, selection)
    for item in checked:
        current = _verify_month(
            player_intent,
            year=int(item["year"]),
            month=int(item["month"]),
            expected_bundle_id=str(item["bundle_id"]),
            expected_json_id=str(item["json_acquisition_id"]),
            expected_pgn_id=str(item["pgn_acquisition_id"]),
            inventory_reader=inventory_reader,
        )
        if current != item:
            raise CohortSourceResolutionError(
                f"resolved source inventory changed for {player_intent.username}"
            )
    return player


def _validate_existing_payload(
    payload: object,
    intent: CohortSourceIntent,
    *,
    inventory_reader: InventoryReader,
) -> dict[str, object]:
    root = _require_exact_object(
        payload,
        keys={"contract_version", "intent_id", "players", "resolved_source_id"},
        field_name="resolved source manifest",
    )
    if root["contract_version"] != COHORT_RESOLVED_SOURCES_CONTRACT_VERSION:
        raise CohortSourceResolutionError("resolved source contract_version is unsupported")
    if root["intent_id"] != intent.intent_id:
        raise CohortSourceResolutionError("existing resolved source intent conflicts")
    resolved_id = _require_identity(
        root["resolved_source_id"],
        pattern=_RESOLVED_ID_RE,
        field_name="resolved_source_id",
    )
    identity = {
        "contract_version": root["contract_version"],
        "intent_id": root["intent_id"],
        "players": root["players"],
    }
    if resolved_id != semantic_id(COHORT_RESOLVED_SOURCES_CONTRACT_VERSION, identity):
        raise CohortSourceResolutionError("resolved source content identity conflicts")
    raw_players = root["players"]
    if not isinstance(raw_players, list) or len(raw_players) != len(intent.players):
        raise CohortSourceResolutionError("resolved source players conflicts with intent")
    for index, (raw_player, player_intent) in enumerate(
        zip(raw_players, intent.players, strict=True)
    ):
        _validate_resolved_player(
            raw_player,
            player_intent,
            intent_id=intent.intent_id,
            field_name=f"resolved players[{index}]",
            inventory_reader=inventory_reader,
        )
    return root


def _reject_duplicate_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise CohortSourceResolutionError("resolved source JSON repeats an object key")
        result[key] = value
    return result


def _reject_constant(value: str) -> object:
    raise CohortSourceResolutionError(f"resolved source JSON contains {value}")


def _reject_float(value: str) -> object:
    raise CohortSourceResolutionError(
        f"resolved source JSON contains unsupported number {value}"
    )


def _read_existing_manifest(path: Path) -> tuple[dict[str, object], bytes]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise CohortSourceResolutionError(
            "existing resolved source manifest cannot be opened directly"
        ) from exc
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise CohortSourceResolutionError(
                "existing resolved source manifest is not a regular file"
            )
        if stat.S_IMODE(metadata.st_mode) != 0o600:
            raise CohortSourceResolutionError(
                "existing resolved source manifest must have mode 0600"
            )
        chunks: list[bytes] = []
        remaining = MAX_RESOLVED_SOURCE_BYTES + 1
        while remaining:
            chunk = os.read(descriptor, min(64 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        body = b"".join(chunks)
        final_metadata = os.fstat(descriptor)
        if (
            len(body) != metadata.st_size
            or final_metadata.st_size != metadata.st_size
            or final_metadata.st_mtime_ns != metadata.st_mtime_ns
        ):
            raise CohortSourceResolutionError(
                "existing resolved source manifest changed while being read"
            )
    finally:
        os.close(descriptor)
    if not body or len(body) > MAX_RESOLVED_SOURCE_BYTES:
        raise CohortSourceResolutionError(
            "existing resolved source manifest exceeds its byte bound"
        )
    try:
        text = body.decode("utf-8", errors="strict")
        payload = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=_reject_constant,
            parse_float=_reject_float,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        if isinstance(exc, CohortSourceResolutionError):
            raise
        raise CohortSourceResolutionError(
            "existing resolved source manifest is invalid JSON"
        ) from exc
    if type(payload) is not dict:
        raise CohortSourceResolutionError("existing resolved source manifest is not an object")
    expected = (canonical_json(payload) + "\n").encode("utf-8")
    if body != expected:
        raise CohortSourceResolutionError(
            "existing resolved source manifest is not canonical JSON plus LF"
        )
    return payload, body


def _write_manifest_no_overwrite(
    path: Path, payload: Mapping[str, object]
) -> tuple[int, str]:
    body = (canonical_json(payload) + "\n").encode("utf-8")
    if len(body) > MAX_RESOLVED_SOURCE_BYTES:
        raise CohortSourceResolutionError("resolved source manifest exceeds its byte bound")
    temporary: str | None = None
    try:
        descriptor, temporary = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            raise CohortSourceResolutionError(
                "resolved source manifest already exists"
            ) from None
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
    return len(body), hashlib.sha256(body).hexdigest()


def _checkpoint_payload(
    intent: CohortSourceIntent,
    player_intent: CohortSourcePlayerIntent,
    player: Mapping[str, object],
) -> dict[str, object]:
    identity: dict[str, object] = {
        "contract_version": COHORT_SOURCE_CHECKPOINT_CONTRACT_VERSION,
        "intent_id": intent.intent_id,
        "player": dict(player),
        "username": player_intent.username,
    }
    return {
        **identity,
        "checkpoint_id": semantic_id(
            COHORT_SOURCE_CHECKPOINT_CONTRACT_VERSION, identity
        ),
    }


def _read_player_checkpoint(
    path: Path,
    intent: CohortSourceIntent,
    player_intent: CohortSourcePlayerIntent,
    *,
    inventory_reader: InventoryReader,
) -> dict[str, object]:
    payload, _ = _read_existing_manifest(path)
    root = _require_exact_object(
        payload,
        keys={
            "checkpoint_id",
            "contract_version",
            "intent_id",
            "player",
            "username",
        },
        field_name="source resolution checkpoint",
    )
    if root["contract_version"] != COHORT_SOURCE_CHECKPOINT_CONTRACT_VERSION:
        raise CohortSourceResolutionError("source checkpoint version is unsupported")
    if root["intent_id"] != intent.intent_id:
        raise CohortSourceResolutionError("source checkpoint intent conflicts")
    if root["username"] != player_intent.username:
        raise CohortSourceResolutionError("source checkpoint username conflicts")
    checkpoint_id = _require_identity(
        root["checkpoint_id"],
        pattern=_CHECKPOINT_ID_RE,
        field_name="source checkpoint_id",
    )
    identity = {
        "contract_version": root["contract_version"],
        "intent_id": root["intent_id"],
        "player": root["player"],
        "username": root["username"],
    }
    if checkpoint_id != semantic_id(
        COHORT_SOURCE_CHECKPOINT_CONTRACT_VERSION, identity
    ):
        raise CohortSourceResolutionError("source checkpoint identity conflicts")
    return _validate_resolved_player(
        root["player"],
        player_intent,
        intent_id=intent.intent_id,
        field_name="source checkpoint player",
        inventory_reader=inventory_reader,
    )


def _resolve_or_reuse_player_checkpoint(
    intent: CohortSourceIntent,
    player: CohortSourcePlayerIntent,
    output_path: Path,
    *,
    collector_factory: CollectorFactory | None,
    inventory_reader: InventoryReader,
) -> dict[str, object]:
    checkpoint_path = _player_checkpoint_path(
        output_path, intent.intent_id, player.username
    )
    try:
        os.lstat(checkpoint_path)
    except FileNotFoundError:
        exists = False
    except OSError as exc:
        raise CohortSourceResolutionError(
            "source checkpoint cannot be inspected"
        ) from exc
    else:
        exists = True
    if exists:
        return _read_player_checkpoint(
            checkpoint_path,
            intent,
            player,
            inventory_reader=inventory_reader,
        )
    if player.requires_network:
        resolved = _resolve_live_player(
            intent,
            player,
            output_path,
            collector_factory=collector_factory,
            inventory_reader=inventory_reader,
        )
    else:
        resolved = _resolve_exact_player(
            player, inventory_reader=inventory_reader
        )
    checkpoint = _checkpoint_payload(intent, player, resolved)
    try:
        _write_manifest_no_overwrite(checkpoint_path, checkpoint)
    except CohortSourceResolutionError as exc:
        if "already exists" not in str(exc):
            raise
        return _read_player_checkpoint(
            checkpoint_path,
            intent,
            player,
            inventory_reader=inventory_reader,
        )
    return resolved


def resolve_cohort_sources(
    intent: CohortSourceIntent,
    output_path: Path,
    *,
    live: bool = False,
    collector_factory: CollectorFactory | None = None,
    inventory_reader: InventoryReader = read_trusted_chesscom_bundle_inventory,
) -> CohortSourceResolutionResult:
    """Plan, reuse, or execute source resolution without starting analysis.

    ``live=False`` is a pure dry run when no artifact exists.  ``live=True``
    permits collection and frozen checkpoint/manifest writes.  Before the
    archive-selection checkpoint exists, a failed in-flight archive request may
    repeat because no source identity has been committed.  Once it exists,
    resumption never rediscovers latest and never refetches completed months.
    """

    if type(live) is not bool:
        raise CohortSourceResolutionError("live must be a boolean")
    if not callable(inventory_reader):
        raise CohortSourceResolutionError("inventory_reader must be callable")
    plan = plan_cohort_source_resolution(intent, output_path)
    if plan.existing_manifest:
        payload, body = _read_existing_manifest(plan.output_path)
        validated = _validate_existing_payload(
            payload, intent, inventory_reader=inventory_reader
        )
        return CohortSourceResolutionResult(
            plan=plan,
            mode="reused-frozen-cohort-sources",
            resolved_sources=validated,
            bytes_written=0,
            content_hash=hashlib.sha256(body).hexdigest(),
        )
    if not live:
        return CohortSourceResolutionResult(
            plan=plan,
            mode="dry-run-cohort-source-resolution",
            resolved_sources=None,
            bytes_written=0,
            content_hash=None,
        )
    resolved_players = [
        _resolve_or_reuse_player_checkpoint(
            intent,
            player,
            plan.output_path,
            collector_factory=collector_factory,
            inventory_reader=inventory_reader,
        )
        for player in intent.players
    ]
    payload = _resolved_payload(intent, resolved_players)
    byte_count, content_hash = _write_manifest_no_overwrite(plan.output_path, payload)
    return CohortSourceResolutionResult(
        plan=plan,
        mode="created-frozen-cohort-sources",
        resolved_sources=payload,
        bytes_written=byte_count,
        content_hash=content_hash,
    )


__all__ = [
    "COHORT_RESOLVED_SOURCES_CONTRACT_VERSION",
    "COHORT_SOURCE_INTENT_CONTRACT_VERSION",
    "MAX_COHORT_MONTHS_PER_PLAYER",
    "MAX_COHORT_SOURCE_INTENT_BYTES",
    "MAX_COHORT_SOURCE_PLAYERS",
    "MAX_RESOLVED_SOURCE_BYTES",
    "CohortSourceIntent",
    "CohortSourcePlayerIntent",
    "CohortSourceResolutionAction",
    "CohortSourceResolutionError",
    "CohortSourceResolutionPlan",
    "CohortSourceResolutionResult",
    "parse_cohort_source_intent",
    "load_cohort_source_intent",
    "plan_cohort_source_resolution",
    "resolve_cohort_sources",
]
