from __future__ import annotations

import fcntl
import hashlib
import os
import sqlite3
import stat
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

import chess.pgn

from .acquisition import (
    MAXIMUM_ARCHIVE_BYTES,
    MAXIMUM_RECEIPT_BYTES,
    ChessComArchiveAcquisitionReport,
    _normalized_player,
    _plan_or_create_mode_0600_file,
    _read_mode_0600_file,
    _validated_contact_email,
    _validated_month,
    acquire_chesscom_archive,
)
from .availability import (
    ChessComArchiveBindingReport,
    _ParsedChessComArchive,
    _bind_chesscom_archive_bytes,
    _parse_chesscom_archive_bytes,
    _validate_chesscom_archive_player_month,
)
from .models import SCHEMA_VERSION, GameAnalysis
from .pipeline import AnalysisOptions
from .repair import CorpusRepairReport, repair_corpus
from .storage import AnalysisStore


CHESSCOM_INCREMENTAL_RUN_SCHEMA = "clean-chess-chesscom-incremental-run-v1"
MAXIMUM_MONTHS_PER_RUN = 240
MAXIMUM_STANDARD_GAMES_PER_RUN = 20_000
MAXIMUM_DERIVED_PGN_BYTES = MAXIMUM_ARCHIVE_BYTES
_RUNNER_LOCK_BYTES = b"clean-chess-chesscom-incremental-lock-v1\n"


class ChessComIncrementalError(ValueError):
    """A bounded player-month sync could not proceed safely."""


@dataclass(frozen=True, slots=True)
class ChessComDerivedPgnResult:
    path: str | None
    status: str
    source_standard_game_count: int | None
    sha256: str | None
    byte_count: int | None

    def to_mapping(self) -> dict[str, Any]:
        return {
            "byte_count": self.byte_count,
            "path": self.path,
            "sha256": self.sha256,
            "source_standard_game_count": self.source_standard_game_count,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class ChessComMonthRunResult:
    year: int
    month: int
    acquisition: ChessComArchiveAcquisitionReport
    derived_pgn: ChessComDerivedPgnResult
    final_binding: ChessComArchiveBindingReport | None

    @property
    def month_status(self) -> str:
        if self.final_binding is not None:
            return "completed"
        if self.derived_pgn.status == "unknown-until-acquisition":
            return "planned-source-unknown"
        if self.derived_pgn.status == "would-create":
            return "planned-derived-pgn-create"
        if self.derived_pgn.status == "no-standard-games":
            return "planned-no-standard-games"
        return "planned-local-replay"

    def to_mapping(self) -> dict[str, Any]:
        return {
            "acquisition": self.acquisition.to_mapping(),
            "derived_pgn": self.derived_pgn.to_mapping(),
            "final_binding": (
                None if self.final_binding is None else self.final_binding.to_mapping()
            ),
            "month": f"{self.year:04d}-{self.month:02d}",
            "month_status": self.month_status,
        }


@dataclass(frozen=True, slots=True)
class ChessComIncrementalRunReport:
    player: str
    database: str
    archive_root: str
    dry_run: bool
    engine_requested: bool
    months: tuple[ChessComMonthRunResult, ...]
    intake: CorpusRepairReport | None
    engine_repair: CorpusRepairReport | None
    skipped_completed_pgn_count: int
    skipped_completed_engine_pgn_count: int
    elapsed_ms: int

    @property
    def has_failures(self) -> bool:
        return (
            self.intake is not None and self.intake.has_failures
        ) or (
            self.engine_repair is not None and self.engine_repair.has_failures
        )

    @property
    def status(self) -> str:
        if self.has_failures:
            return "partial"
        if not self.dry_run:
            return "completed"
        if any(
            month.derived_pgn.status
            in {"unknown-until-acquisition", "would-create"}
            for month in self.months
        ):
            return "planned-with-unmaterialized-inputs"
        return "planned"

    def to_mapping(self) -> dict[str, Any]:
        known_bindings = tuple(
            month.acquisition.binding
            for month in self.months
            if month.acquisition.binding is not None
        )
        final_bindings = tuple(
            month.final_binding
            for month in self.months
            if month.final_binding is not None
        )
        return {
            "archive_root": self.archive_root,
            "claim_boundary": {
                "all_month_source_bodies_are_retained_in_memory": False,
                "all_selected_source_facts_preflight_before_analysis_write": True,
                "aggregate_standard_games_are_bounded": True,
                "closed_player_months_only": True,
                "database_connection_open_refuses_multithreaded_process": True,
                "database_opened_file_descriptor_matches_pinned_identity": True,
                "database_connection_open_temporarily_changes_process_cwd": True,
                "database_operations_share_one_open_connection": True,
                "derived_pgn_is_fenced_before_database_save": True,
                "derived_pgn_is_independent_source_evidence": False,
                "dry_run_uses_network_or_writes_files_or_database": False,
                "engine_completion_proves_game_quality": False,
                "missing_archive_game_counts_are_unknown_not_zero": True,
                "network_requests_are_parallel_or_automatically_retried": False,
                "projected_standard_games_match_requested_player_and_end_month": True,
                "runner_lock_coordinates_non_runner_database_writers": False,
                "source_availability_is_bound_before_optional_engine_repair": True,
                "stockfish_executable_path_and_content_are_checked_before_and_after_each_analysis": True,
                "stockfish_executed_bytes_are_descriptor_authenticated": False,
                "stored_engine_completion_is_requested_policy_equivalence": False,
            },
            "database": self.database,
            "dry_run": self.dry_run,
            "elapsed_ms": self.elapsed_ms,
            "engine_repair_deferred_until_mechanical_execution": (
                self.dry_run
                and self.engine_requested
                and self.engine_repair is None
                and any(
                    (month.derived_pgn.source_standard_game_count or 0) > 0
                    for month in self.months
                )
            ),
            "engine_requested": self.engine_requested,
            "engine_repair": (
                None if self.engine_repair is None else self.engine_repair.to_mapping()
            ),
            "intake": None if self.intake is None else self.intake.to_mapping(),
            "months": [month.to_mapping() for month in self.months],
            "player": self.player,
            "schema": CHESSCOM_INCREMENTAL_RUN_SCHEMA,
            "status": self.status,
            "totals": {
                "derived_pgn_created_count": sum(
                    month.derived_pgn.status == "created" for month in self.months
                ),
                "derived_pgn_reused_count": sum(
                    month.derived_pgn.status == "reused" for month in self.months
                ),
                "derived_pgn_would_create_count": sum(
                    month.derived_pgn.status == "would-create" for month in self.months
                ),
                "excluded_variant_game_count_known": sum(
                    binding.excluded_variant_game_count for binding in known_bindings
                ),
                "final_availability_created_count": sum(
                    binding.created_count for binding in final_bindings
                ),
                "final_availability_reused_count": sum(
                    binding.reused_count for binding in final_bindings
                ),
                "month_count": len(self.months),
                "network_request_count": sum(
                    month.acquisition.network_request_count for month in self.months
                ),
                "source_game_count_known": sum(
                    binding.source_game_count for binding in known_bindings
                ),
                "source_unknown_month_count": sum(
                    month.acquisition.binding is None for month in self.months
                ),
                "skipped_completed_pgn_count": self.skipped_completed_pgn_count,
                "skipped_completed_engine_pgn_count": (
                    self.skipped_completed_engine_pgn_count
                ),
                "standard_game_count_known": sum(
                    binding.standard_chess_game_count for binding in known_bindings
                ),
            },
        }


@dataclass(frozen=True, slots=True)
class _PinnedDatabase:
    path: Path
    descriptor: int
    device: int
    inode: int
    lock_path: Path | None
    lock_device: int | None
    lock_inode: int | None

    def assert_current(self) -> None:
        try:
            current = os.stat(self.path, follow_symlinks=False)
        except OSError as exc:
            raise ChessComIncrementalError(
                "analysis database disappeared during the incremental run"
            ) from exc
        if (
            not stat.S_ISREG(current.st_mode)
            or (current.st_dev, current.st_ino) != (self.device, self.inode)
        ):
            raise ChessComIncrementalError(
                "analysis database path changed during the incremental run"
            )
        if self.lock_path is not None:
            try:
                current_lock = os.stat(self.lock_path, follow_symlinks=False)
            except OSError as exc:
                raise ChessComIncrementalError(
                    "incremental runner lock disappeared during the run"
                ) from exc
            if (
                not stat.S_ISREG(current_lock.st_mode)
                or stat.S_IMODE(current_lock.st_mode) != 0o600
                or (current_lock.st_dev, current_lock.st_ino)
                != (self.lock_device, self.lock_inode)
            ):
                raise ChessComIncrementalError(
                    "incremental runner lock path changed during the run"
                )


@contextmanager
def _pin_database(
    store: AnalysisStore,
    *,
    exclusive: bool,
) -> Iterator[_PinnedDatabase]:
    if not isinstance(store, AnalysisStore):
        raise TypeError("database guard requires an AnalysisStore")
    if type(exclusive) is not bool:
        raise TypeError("database guard exclusivity must be boolean")
    if threading.active_count() != 1:
        raise ChessComIncrementalError(
            "incremental database access requires a single-threaded process"
        )
    path = store.path
    parent_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    parent_flags |= getattr(os, "O_CLOEXEC", 0)
    parent_flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        parent_descriptor = os.open(path.parent, parent_flags)
    except OSError as exc:
        raise ChessComIncrementalError(
            "analysis database parent must be an existing non-symlink directory"
        ) from exc
    descriptor: int | None = None
    lock_descriptor: int | None = None
    try:
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(path.name, flags, dir_fd=parent_descriptor)
        except OSError as exc:
            raise ChessComIncrementalError(
                "analysis database must be an existing non-symlink file"
            ) from exc
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode):
            raise ChessComIncrementalError("analysis database is not a regular file")
        try:
            current_database = os.stat(path, follow_symlinks=False)
            database_parent = os.stat(path.parent, follow_symlinks=False)
        except OSError as exc:
            raise ChessComIncrementalError(
                "analysis database path changed while its guard was opening"
            ) from exc
        opened_parent = os.fstat(parent_descriptor)
        if (
            not stat.S_ISREG(current_database.st_mode)
            or (current_database.st_dev, current_database.st_ino)
            != (opened.st_dev, opened.st_ino)
            or not stat.S_ISDIR(database_parent.st_mode)
            or not stat.S_ISDIR(opened_parent.st_mode)
            or (database_parent.st_dev, database_parent.st_ino)
            != (opened_parent.st_dev, opened_parent.st_ino)
        ):
            raise ChessComIncrementalError(
                "analysis database path changed while its guard was opening"
            )
        database_parent_identity = (
            database_parent.st_dev,
            database_parent.st_ino,
        )
        lock_path: Path | None = None
        lock_metadata: os.stat_result | None = None
        if exclusive:
            lock_path = path.with_name(f".{path.name}.sync.lock")
            _plan_or_create_mode_0600_file(
                lock_path,
                _RUNNER_LOCK_BYTES,
                maximum_bytes=len(_RUNNER_LOCK_BYTES),
                execute=True,
                _expected_parent_identity=database_parent_identity,
            )
            lock_flags = os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
            lock_flags |= getattr(os, "O_NOFOLLOW", 0)
            lock_descriptor = os.open(
                lock_path.name,
                lock_flags,
                dir_fd=parent_descriptor,
            )
            lock_metadata = os.fstat(lock_descriptor)
            if (
                not stat.S_ISREG(lock_metadata.st_mode)
                or stat.S_IMODE(lock_metadata.st_mode) != 0o600
                or lock_metadata.st_size != len(_RUNNER_LOCK_BYTES)
            ):
                raise ChessComIncrementalError(
                    "incremental runner lock file is invalid"
                )
            try:
                fcntl.flock(lock_descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ChessComIncrementalError(
                    "another incremental runner already holds this database"
                ) from exc
        value = _PinnedDatabase(
            path=path,
            descriptor=descriptor,
            device=opened.st_dev,
            inode=opened.st_ino,
            lock_path=lock_path,
            lock_device=None if lock_metadata is None else lock_metadata.st_dev,
            lock_inode=None if lock_metadata is None else lock_metadata.st_ino,
        )
        value.assert_current()
        try:
            with store._connection_session(
                write=exclusive,
                before_commit=value.assert_current if exclusive else None,
                initialize=False,
                parent_descriptor=parent_descriptor,
                expected_database_identity=(opened.st_dev, opened.st_ino),
            ):
                value.assert_current()
                yield value
                value.assert_current()
        except sqlite3.Error as exc:
            raise ChessComIncrementalError(
                "could not open or use the pinned analysis database"
            ) from exc
    finally:
        if lock_descriptor is not None:
            os.close(lock_descriptor)
        if descriptor is not None:
            os.close(descriptor)
        os.close(parent_descriptor)


@dataclass(frozen=True, slots=True)
class _PreparedSourceFact:
    game_id: str
    source_game_key: str
    source_url: str
    source_pgn_sha256: str
    source_end_time_utc: str


@dataclass(frozen=True, slots=True)
class _PreparedMonth:
    year: int
    month: int
    acquisition: ChessComArchiveAcquisitionReport
    archive_root_identity: tuple[int, int]
    pgn_path: Path
    derived_pgn: ChessComDerivedPgnResult
    expected_game_fingerprints: tuple[tuple[str, str], ...] | None
    source_facts: tuple[_PreparedSourceFact, ...] | None


def _validated_months(months: Iterable[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    if isinstance(months, (str, bytes)):
        raise TypeError("incremental months must be an iterable of year/month pairs")
    values: list[tuple[int, int]] = []
    for supplied in months:
        if len(values) >= MAXIMUM_MONTHS_PER_RUN:
            raise ChessComIncrementalError(
                f"incremental run exceeds {MAXIMUM_MONTHS_PER_RUN} months"
            )
        if type(supplied) is not tuple or len(supplied) != 2:
            raise TypeError("each incremental month must be an exact (year, month) tuple")
        year, month = _validated_month(supplied[0], supplied[1])
        values.append((year, month))
    if not values:
        raise ChessComIncrementalError("incremental run requires at least one month")
    if len(set(values)) != len(values):
        raise ChessComIncrementalError("incremental run repeats a player-month")
    current = datetime.now(timezone.utc)
    if any(value >= (current.year, current.month) for value in values):
        raise ChessComIncrementalError(
            "incremental runner accepts only closed Chess.com months"
        )
    return tuple(sorted(values))


def _validated_root(path: Path) -> tuple[Path, tuple[int, int]]:
    if not isinstance(path, Path):
        raise TypeError("archive root must be a Path")
    root = path.expanduser().absolute()
    try:
        metadata = os.stat(root, follow_symlinks=False)
    except OSError as exc:
        raise ChessComIncrementalError(
            "archive root must be an existing non-symlink directory"
        ) from exc
    if not stat.S_ISDIR(metadata.st_mode):
        raise ChessComIncrementalError(
            "archive root must be an existing non-symlink directory"
        )
    return root, (metadata.st_dev, metadata.st_ino)


def _assert_root(root: Path, identity: tuple[int, int]) -> None:
    try:
        metadata = os.stat(root, follow_symlinks=False)
    except OSError as exc:
        raise ChessComIncrementalError(
            "archive root disappeared during the incremental run"
        ) from exc
    if not stat.S_ISDIR(metadata.st_mode) or (
        metadata.st_dev,
        metadata.st_ino,
    ) != identity:
        raise ChessComIncrementalError(
            "archive root changed during the incremental run"
        )


def _preflight_entry(path: Path) -> None:
    try:
        metadata = os.stat(path, follow_symlinks=False)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise ChessComIncrementalError("could not inspect an output target") from exc
    if not stat.S_ISREG(metadata.st_mode) or stat.S_IMODE(metadata.st_mode) != 0o600:
        raise ChessComIncrementalError(
            "existing incremental artifacts must be regular mode-0600 files"
        )


def _assert_absent(path: Path) -> None:
    try:
        os.stat(path, follow_symlinks=False)
    except FileNotFoundError:
        return
    raise ChessComIncrementalError(
        "a derived PGN exists for an archive with no standard chess games"
    )


def _validated_options(options: AnalysisOptions) -> AnalysisOptions:
    if not isinstance(options, AnalysisOptions):
        raise TypeError("incremental analysis options must be AnalysisOptions")
    if options.stockfish_path is None:
        return options
    if not isinstance(options.stockfish_path, Path):
        raise TypeError("Stockfish path must be a Path")
    try:
        binary = options.stockfish_path.expanduser().resolve(strict=True)
    except OSError as exc:
        raise ChessComIncrementalError("Stockfish executable does not exist") from exc
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ChessComIncrementalError("Stockfish path is not an executable file")
    return AnalysisOptions(
        stockfish_path=binary,
        engine_policy=options.engine_policy,
    )


def _derived_pgn_bytes(archive: _ParsedChessComArchive) -> bytes | None:
    if not archive.standard_games:
        return None
    games = tuple(
        source_game.parsed.game.accept(
            chess.pgn.StringExporter(
                headers=True,
                variations=False,
                comments=True,
            )
        ).rstrip()
        for source_game in archive.standard_games
    )
    raw = ("\n\n".join(games) + "\n").encode("utf-8")
    if not raw or len(raw) > MAXIMUM_DERIVED_PGN_BYTES:
        raise ChessComIncrementalError("derived monthly PGN exceeds its size bound")
    return raw


def _assert_archive_projection(
    acquisition: ChessComArchiveAcquisitionReport,
    archive: _ParsedChessComArchive,
) -> None:
    binding = acquisition.binding
    if binding is None:
        raise ChessComIncrementalError("available archive has no replay binding report")
    if (
        binding.source_document_sha256 != archive.source_document_sha256
        or binding.source_document_byte_count != archive.source_document_byte_count
        or binding.source_game_count != archive.source_game_count
        or binding.standard_chess_game_count != len(archive.standard_games)
        or binding.excluded_variant_game_count != archive.excluded_variant_game_count
    ):
        raise ChessComIncrementalError(
            "acquisition and archive replay coverage disagree"
        )


def _archive_game_fingerprints(
    archive: _ParsedChessComArchive,
) -> tuple[tuple[str, str], ...]:
    return tuple(
        (source_game.analysis.game_id, source_game.parsed.source_pgn_sha256)
        for source_game in archive.standard_games
    )


def _archive_source_facts(
    archive: _ParsedChessComArchive,
) -> tuple[_PreparedSourceFact, ...]:
    return tuple(
        _PreparedSourceFact(
            game_id=source_game.analysis.game_id,
            source_game_key=source_game.source_game_key,
            source_url=source_game.source_url,
            source_pgn_sha256=source_game.parsed.source_pgn_sha256,
            source_end_time_utc=source_game.source_end_time_utc,
        )
        for source_game in archive.standard_games
    )


def _preflight_prepared_source_facts(
    store: AnalysisStore,
    prepared: Iterable[_PreparedMonth],
) -> None:
    by_source_key: dict[str, tuple[str, str, str, str]] = {}
    by_game_id: dict[str, tuple[str, str, str]] = {}

    def retain(fact: _PreparedSourceFact) -> None:
        source_facts = (
            fact.game_id,
            fact.source_url,
            fact.source_end_time_utc,
            fact.source_pgn_sha256,
        )
        prior_source = by_source_key.setdefault(fact.source_game_key, source_facts)
        if prior_source != source_facts:
            raise ChessComIncrementalError(
                "selected Chess.com months conflict on a source game key"
            )
        game_facts = (
            fact.source_url,
            fact.source_end_time_utc,
            fact.source_pgn_sha256,
        )
        prior_game = by_game_id.setdefault(fact.game_id, game_facts)
        if prior_game != game_facts:
            raise ChessComIncrementalError(
                "selected Chess.com months conflict on a stable game"
            )

    for row in store.source_availability_records():
        binding = row.binding
        retain(
            _PreparedSourceFact(
                game_id=binding.game_id,
                source_game_key=binding.source_game_key,
                source_url=binding.source_url,
                source_pgn_sha256=binding.source_pgn_sha256,
                source_end_time_utc=binding.source_end_time_utc,
            )
        )
    stored_pgn_hashes = {
        analysis.game_id: analysis.source_pgn_sha256
        for analysis in store.analyses()
    }
    for item in prepared:
        if item.source_facts is None:
            continue
        for fact in item.source_facts:
            stored_pgn_sha256 = stored_pgn_hashes.get(fact.game_id)
            if (
                stored_pgn_sha256 is not None
                and stored_pgn_sha256 != fact.source_pgn_sha256
            ):
                raise ChessComIncrementalError(
                    "selected Chess.com source conflicts with a stored normalized PGN"
                )
            retain(fact)


def _read_retained_archive(item: _PreparedMonth) -> bytes:
    receipt = item.acquisition.receipt
    if receipt is None:
        raise ChessComIncrementalError("cannot read an unavailable archive")
    raw = _read_mode_0600_file(
        Path(item.acquisition.archive_path),
        maximum_bytes=MAXIMUM_ARCHIVE_BYTES,
        _expected_parent_identity=item.archive_root_identity,
    )
    if (
        hashlib.sha256(raw).hexdigest() != receipt.response_sha256
        or len(raw) != receipt.response_byte_count
    ):
        raise ChessComIncrementalError(
            "retained archive differs from its acquisition receipt"
        )
    if (
        _read_mode_0600_file(
            Path(item.acquisition.receipt_path),
            maximum_bytes=MAXIMUM_RECEIPT_BYTES,
            _expected_parent_identity=item.archive_root_identity,
        )
        != receipt.to_bytes()
    ):
        raise ChessComIncrementalError("retained acquisition receipt changed")
    return raw


def _replay_prepared_archive(
    item: _PreparedMonth,
) -> tuple[bytes, _ParsedChessComArchive]:
    if item.expected_game_fingerprints is None:
        raise ChessComIncrementalError("cannot replay an unavailable archive")
    raw = _read_retained_archive(item)
    archive = _parse_chesscom_archive_bytes(
        archive_path=Path(item.acquisition.archive_path),
        raw=raw,
    )
    receipt = item.acquisition.receipt
    if receipt is None:
        raise ChessComIncrementalError("cannot replay an unavailable archive")
    _validate_chesscom_archive_player_month(
        archive,
        player=receipt.player,
        year=item.year,
        month=item.month,
        require_structured_scope=True,
    )
    _assert_archive_projection(item.acquisition, archive)
    if _archive_game_fingerprints(archive) != item.expected_game_fingerprints:
        raise ChessComIncrementalError(
            "retained archive game identities changed during the run"
        )
    if _archive_source_facts(archive) != item.source_facts:
        raise ChessComIncrementalError(
            "retained archive source facts changed during the run"
        )
    return raw, archive


def _assert_unmaterialized_pgn(path: Path) -> None:
    try:
        os.stat(path, follow_symlinks=False)
    except FileNotFoundError:
        return
    raise ChessComIncrementalError(
        "an unmaterialized derived PGN appeared during the run"
    )


def _assert_materialized_files(months: Iterable[_PreparedMonth]) -> None:
    for item in months:
        receipt = item.acquisition.receipt
        if receipt is None:
            if (
                item.expected_game_fingerprints is not None
                or item.derived_pgn.status != "unknown-until-acquisition"
                or item.derived_pgn.path != str(item.pgn_path)
            ):
                raise ChessComIncrementalError(
                    "unavailable archive preparation is inconsistent"
                )
            _assert_unmaterialized_pgn(item.pgn_path)
            continue
        if item.expected_game_fingerprints is None:
            raise ChessComIncrementalError(
                "available archive preparation has no game fingerprints"
            )
        _read_retained_archive(item)
        if item.derived_pgn.status == "no-standard-games":
            if (
                item.expected_game_fingerprints
                or item.derived_pgn.path is not None
                or item.derived_pgn.source_standard_game_count != 0
                or item.derived_pgn.sha256 is not None
                or item.derived_pgn.byte_count is not None
            ):
                raise ChessComIncrementalError(
                    "zero-game derived PGN evidence is inconsistent"
                )
            _assert_absent(item.pgn_path)
            continue
        if item.derived_pgn.status == "would-create":
            if (
                not item.expected_game_fingerprints
                or item.derived_pgn.path != str(item.pgn_path)
                or item.derived_pgn.source_standard_game_count
                != len(item.expected_game_fingerprints)
                or item.derived_pgn.sha256 is None
                or item.derived_pgn.byte_count is None
            ):
                raise ChessComIncrementalError(
                    "planned derived PGN evidence is incomplete"
                )
            _assert_unmaterialized_pgn(item.pgn_path)
            continue
        if item.derived_pgn.status not in {"created", "reused"}:
            raise ChessComIncrementalError("derived PGN status is invalid")
        if (
            not item.expected_game_fingerprints
            or item.derived_pgn.path != str(item.pgn_path)
            or item.derived_pgn.source_standard_game_count
            != len(item.expected_game_fingerprints)
            or item.derived_pgn.sha256 is None
            or item.derived_pgn.byte_count is None
        ):
            raise ChessComIncrementalError("materialized PGN evidence is incomplete")
        raw = _read_mode_0600_file(
            item.pgn_path,
            maximum_bytes=MAXIMUM_DERIVED_PGN_BYTES,
            _expected_parent_identity=item.archive_root_identity,
        )
        if (
            hashlib.sha256(raw).hexdigest() != item.derived_pgn.sha256
            or len(raw) != item.derived_pgn.byte_count
        ):
            raise ChessComIncrementalError("derived PGN changed during the run")


def _final_binding(
    store: AnalysisStore,
    item: _PreparedMonth,
) -> ChessComArchiveBindingReport:
    raw, archive = _replay_prepared_archive(item)
    acquisition_binding = item.acquisition.binding
    if (
        acquisition_binding is not None
        and not acquisition_binding.dry_run
        and _binding_is_complete(acquisition_binding, archive)
    ):
        return acquisition_binding
    receipt = item.acquisition.receipt
    if receipt is None:
        raise ChessComIncrementalError("cannot bind an unavailable archive")
    binding = _bind_chesscom_archive_bytes(
        store,
        archive_path=Path(item.acquisition.archive_path),
        raw=raw,
        dry_run=False,
        expected_player=receipt.player,
        expected_year=item.year,
        expected_month=item.month,
        require_structured_scope=True,
    )
    if not _binding_is_complete(binding, archive):
        raise ChessComIncrementalError(
            "post-intake Chess.com availability binding is incomplete"
        )
    return binding


def _binding_is_complete(
    binding: ChessComArchiveBindingReport,
    archive: _ParsedChessComArchive,
) -> bool:
    return (
        binding.source_document_sha256 == archive.source_document_sha256
        and binding.source_document_byte_count == archive.source_document_byte_count
        and binding.source_game_count == archive.source_game_count
        and binding.standard_chess_game_count == len(archive.standard_games)
        and binding.excluded_variant_game_count == archive.excluded_variant_game_count
        and binding.matched_game_count == len(archive.standard_games)
        and not binding.unmatched_source_game_keys
        and binding.created_count + binding.reused_count == len(archive.standard_games)
    )


def _current_analysis(analysis: GameAnalysis, *, engine_requested: bool) -> bool:
    return (
        analysis.schema == SCHEMA_VERSION
        and analysis.opening_resolution is not None
        and (not engine_requested or analysis.engine_timeline_complete)
    )


def _select_repair_paths(
    store: AnalysisStore,
    prepared: Iterable[_PreparedMonth],
    *,
    engine_requested: bool,
    stockfish_available: bool,
) -> tuple[tuple[Path, ...], int]:
    if type(engine_requested) is not bool or type(stockfish_available) is not bool:
        raise TypeError("incremental repair selection flags must be boolean")
    if engine_requested and not stockfish_available:
        raise ValueError("engine repair selection requires Stockfish")
    candidates = tuple(
        item
        for item in prepared
        if item.derived_pgn.path is not None
        and item.derived_pgn.status in {"created", "reused"}
        and item.derived_pgn.sha256 is not None
        and item.derived_pgn.byte_count is not None
        and item.expected_game_fingerprints is not None
    )
    if not candidates:
        return (), 0
    analyses = {analysis.game_id: analysis for analysis in store.analyses()}
    blocked_legacy_ids = sorted(
        {
            game_id
            for item in candidates
            if item.expected_game_fingerprints is not None
            for game_id, _ in item.expected_game_fingerprints
            if game_id in analyses
            and (
                analyses[game_id].schema != SCHEMA_VERSION
                or analyses[game_id].opening_resolution is None
            )
            and analyses[game_id].engine is not None
            and not analyses[game_id].engine_timeline_complete
        }
    )
    if blocked_legacy_ids and not stockfish_available:
        raise ChessComIncrementalError(
            "legacy engine evidence blocks a mechanical refresh; provide an "
            "explicit Stockfish path"
        )
    created_paths = [
        Path(item.derived_pgn.path)
        for item in candidates
        if item.derived_pgn.status == "created"
        and item.derived_pgn.path is not None
    ]
    reused = tuple(
        item for item in candidates if item.derived_pgn.status == "reused"
    )
    if not reused:
        return tuple(created_paths), 0
    intake_by_path = {record.source_path: record for record in store.intake_files()}
    selected = created_paths
    skipped = 0
    for item in reused:
        if (
            item.derived_pgn.path is None
            or item.derived_pgn.sha256 is None
            or item.derived_pgn.byte_count is None
            or item.expected_game_fingerprints is None
        ):
            raise AssertionError("filtered repair candidate is incomplete")
        path = Path(item.derived_pgn.path)
        expected_source_hashes = dict(item.expected_game_fingerprints)
        if len(expected_source_hashes) != len(item.expected_game_fingerprints):
            raise ChessComIncrementalError(
                "prepared month repeats a stable source game"
            )
        expected_ids = tuple(sorted(expected_source_hashes))
        record = intake_by_path.get(path)
        source_ids = store.source_game_ids_for_file(
            path,
            source_file_sha256=item.derived_pgn.sha256,
            source_file_byte_count=item.derived_pgn.byte_count,
        )
        complete = (
            record is not None
            and record.status == "accepted"
            and record.source_file_sha256 == item.derived_pgn.sha256
            and record.source_file_byte_count == item.derived_pgn.byte_count
            and source_ids == expected_ids
            and all(
                game_id in analyses
                and analyses[game_id].source_pgn_sha256
                == expected_source_hashes[game_id]
                and _current_analysis(
                    analyses[game_id],
                    engine_requested=engine_requested,
                )
                for game_id in expected_ids
            )
        )
        if complete:
            skipped += 1
        else:
            selected.append(path)
    return tuple(selected), skipped


def _selected_path_fingerprints(
    prepared: Iterable[_PreparedMonth],
    selected_paths: Iterable[Path],
) -> dict[Path, tuple[str, int]]:
    selected = tuple(selected_paths)
    if not selected or len(set(selected)) != len(selected):
        raise ChessComIncrementalError(
            "repair fingerprint selection is empty or repeats a path"
        )
    available: dict[Path, tuple[str, int]] = {}
    for item in prepared:
        if item.derived_pgn.status not in {"created", "reused"}:
            continue
        if (
            item.derived_pgn.path != str(item.pgn_path)
            or item.derived_pgn.sha256 is None
            or item.derived_pgn.byte_count is None
        ):
            raise ChessComIncrementalError(
                "materialized PGN cannot provide an exact repair fingerprint"
            )
        if item.pgn_path in available:
            raise ChessComIncrementalError(
                "prepared months repeat a derived PGN path"
            )
        available[item.pgn_path] = (
            item.derived_pgn.sha256,
            item.derived_pgn.byte_count,
        )
    if any(not isinstance(path, Path) or not path.is_absolute() for path in selected):
        raise ChessComIncrementalError("repair selected a non-absolute PGN path")
    if not set(selected).issubset(available):
        raise ChessComIncrementalError(
            "repair selected a PGN without an exact prepared fingerprint"
        )
    return {path: available[path] for path in selected}


def run_incremental_chesscom(
    store: AnalysisStore,
    *,
    player: str,
    months: Iterable[tuple[int, int]],
    archive_root: Path,
    contact_email: str,
    options: AnalysisOptions = AnalysisOptions(),
    execute: bool = False,
    timeout_seconds: int = 30,
) -> ChessComIncrementalRunReport:
    """Plan or execute one bounded serial sync of exact closed player-months."""
    if not isinstance(store, AnalysisStore):
        raise TypeError("incremental store must be an AnalysisStore")
    if type(execute) is not bool:
        raise TypeError("incremental execute flag must be boolean")
    normalized_player = _normalized_player(player)
    _validated_contact_email(contact_email)
    selected_months = _validated_months(months)
    selected_options = _validated_options(options)
    root, root_identity = _validated_root(archive_root)
    database = store.path
    if database.is_symlink() or not database.is_file():
        raise ChessComIncrementalError(
            "analysis database must be an existing non-symlink file"
        )

    paths: list[tuple[int, int, Path, Path, Path]] = []
    names: set[str] = set()
    for year, month in selected_months:
        stem = f"{normalized_player}-{year:04d}-{month:02d}"
        archive_path = root / f"{stem}.json"
        receipt_path = Path(f"{archive_path}.receipt.json")
        pgn_path = root / f"{stem}.pgn"
        for path in (archive_path, receipt_path, pgn_path):
            if path.name in names:
                raise ChessComIncrementalError("incremental output paths collide")
            names.add(path.name)
            _preflight_entry(path)
        paths.append((year, month, archive_path, receipt_path, pgn_path))

    started = time.perf_counter()
    prepared: list[_PreparedMonth] = []
    prepared_standard_game_count = 0
    with _pin_database(store, exclusive=execute) as database_guard:
        for year, month, archive_path, _, pgn_path in paths:
            database_guard.assert_current()
            _assert_root(root, root_identity)
            acquisition = acquire_chesscom_archive(
                store,
                player=normalized_player,
                year=year,
                month=month,
                archive_path=archive_path,
                contact_email=contact_email,
                execute=execute,
                timeout_seconds=timeout_seconds,
                _require_structured_scope=True,
                _expected_parent_identity=root_identity,
                _defer_database_binding=True,
            )
            if acquisition.receipt is None:
                try:
                    os.stat(pgn_path, follow_symlinks=False)
                except FileNotFoundError:
                    pass
                else:
                    raise ChessComIncrementalError(
                        "derived PGN exists without an authenticated raw archive"
                    )
                prepared.append(
                    _PreparedMonth(
                        year=year,
                        month=month,
                        acquisition=acquisition,
                        archive_root_identity=root_identity,
                        pgn_path=pgn_path,
                        derived_pgn=ChessComDerivedPgnResult(
                            path=str(pgn_path),
                            status="unknown-until-acquisition",
                            source_standard_game_count=None,
                            sha256=None,
                            byte_count=None,
                        ),
                        expected_game_fingerprints=None,
                        source_facts=None,
                    )
                )
                continue

            raw = _read_mode_0600_file(
                archive_path,
                maximum_bytes=MAXIMUM_ARCHIVE_BYTES,
                _expected_parent_identity=root_identity,
            )
            receipt = acquisition.receipt
            if (
                hashlib.sha256(raw).hexdigest() != receipt.response_sha256
                or len(raw) != receipt.response_byte_count
            ):
                raise ChessComIncrementalError(
                    "retained archive differs from its acquisition receipt"
                )
            parsed_archive = _parse_chesscom_archive_bytes(
                archive_path=archive_path,
                raw=raw,
            )
            _validate_chesscom_archive_player_month(
                parsed_archive,
                player=normalized_player,
                year=year,
                month=month,
                require_structured_scope=True,
            )
            _assert_archive_projection(acquisition, parsed_archive)
            prepared_standard_game_count += len(parsed_archive.standard_games)
            if prepared_standard_game_count > MAXIMUM_STANDARD_GAMES_PER_RUN:
                raise ChessComIncrementalError(
                    "incremental run exceeds its aggregate standard-game bound"
                )
            pgn_raw = _derived_pgn_bytes(parsed_archive)
            if pgn_raw is None:
                _assert_absent(pgn_path)
                pgn_result = ChessComDerivedPgnResult(
                    path=None,
                    status="no-standard-games",
                    source_standard_game_count=0,
                    sha256=None,
                    byte_count=None,
                )
            else:
                pgn_status = _plan_or_create_mode_0600_file(
                    pgn_path,
                    pgn_raw,
                    maximum_bytes=MAXIMUM_DERIVED_PGN_BYTES,
                    execute=execute,
                    _expected_parent_identity=root_identity,
                )
                pgn_result = ChessComDerivedPgnResult(
                    path=str(pgn_path),
                    status=pgn_status,
                    source_standard_game_count=len(parsed_archive.standard_games),
                    sha256=hashlib.sha256(pgn_raw).hexdigest(),
                    byte_count=len(pgn_raw),
                )
            prepared.append(
                _PreparedMonth(
                    year=year,
                    month=month,
                    acquisition=acquisition,
                    archive_root_identity=root_identity,
                    pgn_path=pgn_path,
                    derived_pgn=pgn_result,
                    expected_game_fingerprints=_archive_game_fingerprints(
                        parsed_archive
                    ),
                    source_facts=_archive_source_facts(parsed_archive),
                )
            )
            del parsed_archive, pgn_raw, raw

        database_guard.assert_current()
        _assert_root(root, root_identity)
        _assert_materialized_files(prepared)
        _preflight_prepared_source_facts(store, prepared)
        repair_paths, skipped_completed_pgn_count = _select_repair_paths(
            store,
            prepared,
            engine_requested=False,
            stockfish_available=selected_options.stockfish_path is not None,
        )
        repair_fingerprints = (
            None
            if not repair_paths
            else _selected_path_fingerprints(prepared, repair_paths)
        )
        intake = (
            None
            if not repair_paths
            else repair_corpus(
                repair_paths,
                store=store,
                options=AnalysisOptions(
                    stockfish_path=None,
                    engine_policy=selected_options.engine_policy,
                ),
                recursive=False,
                dry_run=not execute,
                fail_fast=True,
                _expected_path_fingerprints=repair_fingerprints,
            )
        )
        if intake is not None and intake.has_failures:
            raise ChessComIncrementalError(
                "incremental corpus repair reported a conflict or blocker"
            )
        database_guard.assert_current()
        _assert_root(root, root_identity)
        _assert_materialized_files(prepared)

        final_bindings: dict[tuple[int, int], ChessComArchiveBindingReport] = {}
        if execute:
            for item in prepared:
                final_bindings[(item.year, item.month)] = _final_binding(store, item)
                database_guard.assert_current()
                _assert_materialized_files((item,))

        engine_repair: CorpusRepairReport | None = None
        skipped_completed_engine_pgn_count = 0
        if selected_options.stockfish_path is not None and (
            execute or not repair_paths
        ):
            engine_paths, skipped_completed_engine_pgn_count = _select_repair_paths(
                store,
                prepared,
                engine_requested=True,
                stockfish_available=True,
            )
            if engine_paths:
                engine_fingerprints = _selected_path_fingerprints(
                    prepared,
                    engine_paths,
                )
                engine_repair = repair_corpus(
                    engine_paths,
                    store=store,
                    options=selected_options,
                    recursive=False,
                    dry_run=not execute,
                    fail_fast=True,
                    _expected_path_fingerprints=engine_fingerprints,
                )
                if engine_repair.has_failures:
                    raise ChessComIncrementalError(
                        "incremental engine repair reported a conflict or blocker"
                    )
                database_guard.assert_current()
                _assert_root(root, root_identity)
                _assert_materialized_files(prepared)

        _assert_root(root, root_identity)
        _assert_materialized_files(prepared)
        database_guard.assert_current()

    public_months = tuple(
        ChessComMonthRunResult(
            year=item.year,
            month=item.month,
            acquisition=item.acquisition,
            derived_pgn=item.derived_pgn,
            final_binding=final_bindings.get((item.year, item.month)),
        )
        for item in prepared
    )
    return ChessComIncrementalRunReport(
        player=normalized_player,
        database=str(database),
        archive_root=str(root),
        dry_run=not execute,
        engine_requested=selected_options.stockfish_path is not None,
        months=public_months,
        intake=intake,
        engine_repair=engine_repair,
        skipped_completed_pgn_count=skipped_completed_pgn_count,
        skipped_completed_engine_pgn_count=(
            skipped_completed_engine_pgn_count
        ),
        elapsed_ms=round((time.perf_counter() - started) * 1_000),
    )
