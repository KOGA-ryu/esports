"""Bounded, resumable execution of operational player-month acquisitions.

Each selected handoff unit receives one dedicated source store.  A store is
published only after serial JSON/PGN retrieval and exact standard-subset bundle
validation.  That verified store is the unit checkpoint: later invocations
replay it read-only and skip it before selecting the next pending units.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import stat
from typing import Callable, Final, Protocol

from probability_lab import candidate_expansion_acquisition as acquisition
from probability_lab.board_structure_operational_acquisition_handoff import (
    BoardStructureOperationalAcquisitionHandoff,
    BoardStructureOperationalAcquisitionUnit,
)
from probability_lab.candidate_expansion_acquisition import (
    CandidateExpansionAcquisitionAction,
    CandidateExpansionAcquisitionPermissions,
)
from probability_lab.chesscom_inventory import (
    ChessComInventoryError,
    TrustedChessComMonthBundle,
    read_trusted_chesscom_bundle_inventory,
)
from probability_lab.domain import DomainValidationError


OPERATIONAL_ACQUISITION_RUN_VERSION: Final = (
    "chess-board-structure-operational-acquisition-run-v1"
)
MAXIMUM_UNITS_PER_RUN: Final = 3
MAXIMUM_SOURCE_STORE_BYTES: Final = 64 * 1024 * 1024


class BoardStructureOperationalAcquisitionRunError(DomainValidationError):
    """The bounded acquisition run or a dedicated source store is unsafe."""


class _Collector(Protocol):
    store: object
    clock: Callable[[], object]

    def collect(self, request_contract: object) -> object:
        ...


CollectorFactory = Callable[[str, Path], _Collector]


@dataclass(frozen=True, slots=True)
class _BundleAudit:
    bundle_id: str
    game_count: int
    json_acquisition_id: str
    pgn_acquisition_id: str


@dataclass(frozen=True, slots=True)
class BoardStructureOperationalAcquisitionRunUnit:
    unit_sequence: int
    source_unit_id: str
    player_id: str
    month: str
    store_binding_key: str
    store_filename: str
    action: str
    bundle_id: str | None
    json_acquisition_id: str | None
    pgn_acquisition_id: str | None
    game_count: int | None
    network_request_count: int

    def to_mapping(self) -> dict[str, object]:
        return {
            "action": self.action,
            "bundle_id": self.bundle_id,
            "game_count": self.game_count,
            "json_acquisition_id": self.json_acquisition_id,
            "month": self.month,
            "network_request_count": self.network_request_count,
            "player_id": self.player_id,
            "pgn_acquisition_id": self.pgn_acquisition_id,
            "source_unit_id": self.source_unit_id,
            "store_binding_key": self.store_binding_key,
            "store_filename": self.store_filename,
            "unit_sequence": self.unit_sequence,
        }


@dataclass(frozen=True, slots=True)
class BoardStructureOperationalAcquisitionRunResult:
    handoff_id: str
    mode: str
    maximum_units_per_run: int
    total_unit_count: int
    previously_completed_unit_count: int
    selected_pending_unit_count: int
    completed_unit_count_after_run: int
    remaining_pending_unit_count: int
    network_request_count: int
    units: tuple[BoardStructureOperationalAcquisitionRunUnit, ...]
    contract_version: str = OPERATIONAL_ACQUISITION_RUN_VERSION

    def to_mapping(self) -> dict[str, object]:
        return {
            "claim_boundary": {
                "analysis_engine_fit_score_or_holdout": False,
                "destination_scope_is_new_and_dedicated": True,
                "historical_operational_repairs": 0,
                "network_executed": self.network_request_count > 0,
                "source_store_is_unit_checkpoint": True,
                "source_write_executed": any(
                    item.action == "collected-and-verified" for item in self.units
                ),
            },
            "completed_unit_count_after_run": self.completed_unit_count_after_run,
            "contract_version": self.contract_version,
            "handoff_id": self.handoff_id,
            "maximum_units_per_run": self.maximum_units_per_run,
            "mode": self.mode,
            "network_request_count": self.network_request_count,
            "previously_completed_unit_count": self.previously_completed_unit_count,
            "remaining_pending_unit_count": self.remaining_pending_unit_count,
            "selected_pending_unit_count": self.selected_pending_unit_count,
            "total_unit_count": self.total_unit_count,
            "units": [item.to_mapping() for item in self.units],
        }


def _validate_output_root(value: Path) -> Path:
    if not isinstance(value, Path) or not value.is_absolute():
        raise BoardStructureOperationalAcquisitionRunError(
            "output root must be an explicit absolute path"
        )
    try:
        lexical = Path(os.path.normpath(str(value)))
        metadata = os.lstat(lexical)
    except OSError as exc:
        raise BoardStructureOperationalAcquisitionRunError(
            "output root is unavailable"
        ) from exc
    if (
        lexical != value
        or stat.S_ISLNK(metadata.st_mode)
        or not stat.S_ISDIR(metadata.st_mode)
        or metadata.st_uid != os.geteuid()
        or stat.S_IMODE(metadata.st_mode) != 0o700
    ):
        raise BoardStructureOperationalAcquisitionRunError(
            "output root must be a direct operator-owned mode-0700 directory"
        )
    return lexical


def _store_path(
    root: Path,
    unit: BoardStructureOperationalAcquisitionUnit,
) -> Path:
    filename = (
        f"{unit.unit_sequence:02d}-{unit.source_unit.player_id}-"
        f"{unit.source_unit.month}.sqlite3"
    )
    return root / filename


def _audit_store(
    path: Path,
    unit: BoardStructureOperationalAcquisitionUnit,
    *,
    expected_bundle_id: str | None = None,
) -> _BundleAudit | None:
    try:
        metadata = os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise BoardStructureOperationalAcquisitionRunError(
            "source store cannot be inspected"
        ) from exc
    if (
        stat.S_ISLNK(metadata.st_mode)
        or not stat.S_ISREG(metadata.st_mode)
        or metadata.st_uid != os.geteuid()
        or stat.S_IMODE(metadata.st_mode) != 0o600
        or not 1 <= metadata.st_size <= MAXIMUM_SOURCE_STORE_BYTES
    ):
        raise BoardStructureOperationalAcquisitionRunError(
            "source store is not a bounded direct operator-owned mode-0600 file"
        )
    for suffix in ("-wal", "-shm", "-journal"):
        try:
            sidecar = os.lstat(Path(f"{path}{suffix}"))
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise BoardStructureOperationalAcquisitionRunError(
                "source store sidecar cannot be inspected"
            ) from exc
        if stat.S_ISREG(sidecar.st_mode) or stat.S_ISLNK(sidecar.st_mode):
            raise BoardStructureOperationalAcquisitionRunError(
                "source store has an active or unsafe SQLite sidecar"
            )
    year = int(unit.source_unit.month[:4])
    month = int(unit.source_unit.month[5:])
    try:
        inventory = read_trusted_chesscom_bundle_inventory(
            path,
            username=unit.source_unit.player_id,
            year=year,
            month=month,
            max_bundles=2,
        )
    except (ChessComInventoryError, DomainValidationError, OSError, TypeError) as exc:
        raise BoardStructureOperationalAcquisitionRunError(
            "dedicated source store failed exact raw replay"
        ) from exc
    if inventory.truncated or len(inventory.bundles) != 1:
        raise BoardStructureOperationalAcquisitionRunError(
            "dedicated source store must contain exactly one trusted bundle"
        )
    bundle: TrustedChessComMonthBundle = inventory.bundles[0]
    if expected_bundle_id is not None and bundle.bundle_id != expected_bundle_id:
        raise BoardStructureOperationalAcquisitionRunError(
            "published source store differs from the collected bundle"
        )
    return _BundleAudit(
        bundle_id=bundle.bundle_id,
        game_count=bundle.game_count,
        json_acquisition_id=bundle.json_acquisition_id,
        pgn_acquisition_id=bundle.pgn_acquisition_id,
    )


def _action(unit: BoardStructureOperationalAcquisitionUnit) -> CandidateExpansionAcquisitionAction:
    return CandidateExpansionAcquisitionAction(
        source_unit_id=unit.source_unit.unit_id,
        player_id=unit.source_unit.player_id,
        month=unit.source_unit.month,
        action="collect_fixed_month",
        candidate_bundle_ids=(),
        checkpoint=None,
        blockers=(),
    )


def _unit_result(
    unit: BoardStructureOperationalAcquisitionUnit,
    path: Path,
    *,
    action: str,
    audit: _BundleAudit | None,
    network_requests: int,
) -> BoardStructureOperationalAcquisitionRunUnit:
    return BoardStructureOperationalAcquisitionRunUnit(
        unit_sequence=unit.unit_sequence,
        source_unit_id=unit.source_unit.unit_id,
        player_id=unit.source_unit.player_id,
        month=unit.source_unit.month,
        store_binding_key=unit.store_binding_key,
        store_filename=path.name,
        action=action,
        bundle_id=None if audit is None else audit.bundle_id,
        json_acquisition_id=None if audit is None else audit.json_acquisition_id,
        pgn_acquisition_id=None if audit is None else audit.pgn_acquisition_id,
        game_count=None if audit is None else audit.game_count,
        network_request_count=network_requests,
    )


def execute_board_structure_operational_acquisition_run(
    handoff: BoardStructureOperationalAcquisitionHandoff,
    *,
    output_root: Path,
    maximum_units: int = MAXIMUM_UNITS_PER_RUN,
    permissions: CandidateExpansionAcquisitionPermissions = (
        CandidateExpansionAcquisitionPermissions()
    ),
    collector_factory: CollectorFactory | None = None,
) -> BoardStructureOperationalAcquisitionRunResult:
    """Dry-run or execute the first bounded pending units, serially."""

    if type(handoff) is not BoardStructureOperationalAcquisitionHandoff:
        raise BoardStructureOperationalAcquisitionRunError(
            "operational acquisition handoff type is invalid"
        )
    handoff.__post_init__()
    if type(maximum_units) is not int or not 1 <= maximum_units <= (
        MAXIMUM_UNITS_PER_RUN
    ):
        raise BoardStructureOperationalAcquisitionRunError(
            "maximum units must be an integer from one through three"
        )
    if type(permissions) is not CandidateExpansionAcquisitionPermissions:
        raise BoardStructureOperationalAcquisitionRunError(
            "acquisition permissions type is invalid"
        )
    permissions.__post_init__()
    if permissions.allow_source_writes != permissions.allow_network:
        raise BoardStructureOperationalAcquisitionRunError(
            "live execution requires both source-write and network permission"
        )
    root = _validate_output_root(output_root)
    initial: dict[int, _BundleAudit | None] = {}
    for unit in handoff.units:
        path = _store_path(root, unit)
        try:
            acquisition._validate_store_destination(path)
            initial[unit.unit_sequence] = _audit_store(path, unit)
        except acquisition.CandidateExpansionAcquisitionError as exc:
            raise BoardStructureOperationalAcquisitionRunError(
                "source store destination is unsafe"
            ) from exc
    pending = tuple(
        unit for unit in handoff.units if initial[unit.unit_sequence] is None
    )
    selected = pending[:maximum_units]
    results: list[BoardStructureOperationalAcquisitionRunUnit] = []
    total_network_requests = 0
    live = permissions.allow_network
    for unit in selected:
        path = _store_path(root, unit)
        if not live:
            results.append(
                _unit_result(
                    unit,
                    path,
                    action="would-collect-fixed-month",
                    audit=None,
                    network_requests=0,
                )
            )
            continue
        if collector_factory is None:
            raise BoardStructureOperationalAcquisitionRunError(
                "live execution requires a collector factory"
            )
        unit_network_requests = 0

        def counted_factory(player_id: str, store_path: Path) -> _Collector:
            collector = collector_factory(player_id, store_path)

            class _CountedCollector:
                def __init__(self) -> None:
                    self.store = collector.store
                    self.clock = collector.clock

                def collect(self, request_contract: object) -> object:
                    nonlocal unit_network_requests
                    result = collector.collect(request_contract)
                    attempts = getattr(result, "attempts", None)
                    if type(attempts) is not int or not 1 <= attempts <= 2:
                        raise BoardStructureOperationalAcquisitionRunError(
                            "collector returned an invalid request-attempt count"
                        )
                    unit_network_requests += attempts
                    return result

            return _CountedCollector()

        try:
            bundle_id = acquisition._collect_unit(
                _action(unit),
                store_path=path,
                expected_parent_identity=acquisition._validate_store_destination(path),
                maximum_store_bytes=MAXIMUM_SOURCE_STORE_BYTES,
                collector_factory=counted_factory,
            )
            audit = _audit_store(path, unit, expected_bundle_id=bundle_id)
        except BoardStructureOperationalAcquisitionRunError:
            raise
        except acquisition.CandidateExpansionAcquisitionError as exc:
            raise BoardStructureOperationalAcquisitionRunError(
                f"fixed-month collection failed for unit {unit.unit_sequence}"
            ) from exc
        if audit is None:
            raise BoardStructureOperationalAcquisitionRunError(
                "collected source store disappeared before verification"
            )
        total_network_requests += unit_network_requests
        results.append(
            _unit_result(
                unit,
                path,
                action="collected-and-verified",
                audit=audit,
                network_requests=unit_network_requests,
            )
        )
    final_completed = 0
    for unit in handoff.units:
        audit = _audit_store(_store_path(root, unit), unit)
        if audit is not None:
            final_completed += 1
    previously_completed = sum(value is not None for value in initial.values())
    return BoardStructureOperationalAcquisitionRunResult(
        handoff_id=handoff.handoff_id,
        mode="live-serial-source-acquisition" if live else "dry-run",
        maximum_units_per_run=maximum_units,
        total_unit_count=len(handoff.units),
        previously_completed_unit_count=previously_completed,
        selected_pending_unit_count=len(selected),
        completed_unit_count_after_run=final_completed,
        remaining_pending_unit_count=len(handoff.units) - final_completed,
        network_request_count=total_network_requests,
        units=tuple(results),
    )


__all__ = [
    "BoardStructureOperationalAcquisitionRunError",
    "BoardStructureOperationalAcquisitionRunResult",
    "BoardStructureOperationalAcquisitionRunUnit",
    "MAXIMUM_UNITS_PER_RUN",
    "OPERATIONAL_ACQUISITION_RUN_VERSION",
    "execute_board_structure_operational_acquisition_run",
]
