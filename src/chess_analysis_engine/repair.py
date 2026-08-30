from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from .corpus import (
    CorpusFileResult,
    CorpusIntakeReport,
    _validated_expected_path_fingerprints,
    discover_pgn_files,
    intake_corpus,
)
from .models import SCHEMA_VERSION, GameAnalysis
from .pipeline import AnalysisOptions
from .storage import AnalysisStore, IntakeFileRecord


REPAIR_SCHEMA = "clean-chess-incremental-repair-v2"


@dataclass(frozen=True, slots=True)
class RepairCoverageSnapshot:
    stored_game_count: int
    selective_engine_complete_count: int
    engine_pending_count: int
    engine_timeline_refresh_pending_count: int
    mechanics_refresh_pending_count: int
    incomplete_result_count: int
    current_intake_issue_file_count: int
    unavailable_intake_file_count: int
    pending_game_without_source_count: int
    intake_attempt_count: int

    def to_mapping(self) -> dict[str, int]:
        return {
            "current_intake_issue_file_count": self.current_intake_issue_file_count,
            "engine_pending_count": self.engine_pending_count,
            "engine_timeline_refresh_pending_count": (
                self.engine_timeline_refresh_pending_count
            ),
            "incomplete_result_count": self.incomplete_result_count,
            "intake_attempt_count": self.intake_attempt_count,
            "mechanics_refresh_pending_count": self.mechanics_refresh_pending_count,
            "pending_game_without_source_count": self.pending_game_without_source_count,
            "selective_engine_complete_count": self.selective_engine_complete_count,
            "stored_game_count": self.stored_game_count,
            "unavailable_intake_file_count": self.unavailable_intake_file_count,
        }


@dataclass(frozen=True, slots=True)
class _RepairState:
    snapshot: RepairCoverageSnapshot
    engine_pending_ids: frozenset[str]
    engine_timeline_refresh_pending_ids: frozenset[str]
    mechanics_pending_ids: frozenset[str]
    source_paths_by_game: dict[str, tuple[Path, ...]]
    intake_files: tuple[IntakeFileRecord, ...]


@dataclass(frozen=True, slots=True)
class CorpusRepairReport:
    database: str
    dry_run: bool
    selection_mode: str
    selected_file_count: int
    skipped_completed_file_count: int
    intake: CorpusIntakeReport
    coverage_before: RepairCoverageSnapshot
    coverage_after: RepairCoverageSnapshot
    blockers: tuple[str, ...]
    elapsed_ms: int

    @property
    def has_failures(self) -> bool:
        return bool(self.blockers) or any(
            item.failed_count or item.conflict_count for item in self.intake.files
        )

    @property
    def status(self) -> str:
        if self.has_failures:
            return "blocked" if not self.intake.files else "partial"
        if not self.intake.files:
            return "nothing-to-repair"
        return "planned" if self.dry_run else "completed"

    def to_mapping(self) -> dict[str, Any]:
        return {
            "blockers": list(self.blockers),
            "claim_boundary": {
                "completed_engine_stage_is_not_game_quality": True,
                "conflicting_revision_automatically_selected": False,
                "dry_run_starts_engine_or_writes_database": False,
                "legacy_engine_timeline_requires_explicit_stockfish": True,
                "repair_changes_only_missing_or_explicitly_selected_stages": True,
                "statistical_or_predictive_readiness_claim": False,
            },
            "coverage_after": self.coverage_after.to_mapping(),
            "coverage_before": self.coverage_before.to_mapping(),
            "database": self.database,
            "dry_run": self.dry_run,
            "elapsed_ms": self.elapsed_ms,
            "intake": self.intake.to_mapping(),
            "schema": REPAIR_SCHEMA,
            "selected_file_count": self.selected_file_count,
            "selection_mode": self.selection_mode,
            "skipped_completed_file_count": self.skipped_completed_file_count,
            "status": self.status,
        }


def _needs_mechanics(game: GameAnalysis) -> bool:
    return game.schema != SCHEMA_VERSION or game.opening_resolution is None


def _state(store: AnalysisStore) -> _RepairState:
    if not store.path.is_file():
        snapshot = RepairCoverageSnapshot(
            stored_game_count=0,
            selective_engine_complete_count=0,
            engine_pending_count=0,
            engine_timeline_refresh_pending_count=0,
            mechanics_refresh_pending_count=0,
            incomplete_result_count=0,
            current_intake_issue_file_count=0,
            unavailable_intake_file_count=0,
            pending_game_without_source_count=0,
            intake_attempt_count=0,
        )
        return _RepairState(
            snapshot,
            frozenset(),
            frozenset(),
            frozenset(),
            {},
            (),
        )
    games = tuple(store.analyses())
    intake_files = store.intake_files()
    source_paths = store.source_paths_by_game()
    engine_pending = frozenset(
        game.game_id for game in games if not game.engine_timeline_complete
    )
    engine_timeline_refresh_pending = frozenset(
        game.game_id
        for game in games
        if game.engine is not None and not game.engine_timeline_complete
    )
    mechanics_pending = frozenset(
        game.game_id for game in games if _needs_mechanics(game)
    )
    pending = engine_pending | mechanics_pending
    snapshot = RepairCoverageSnapshot(
        stored_game_count=len(games),
        selective_engine_complete_count=sum(
            game.engine_timeline_complete for game in games
        ),
        engine_pending_count=len(engine_pending),
        engine_timeline_refresh_pending_count=len(
            engine_timeline_refresh_pending
        ),
        mechanics_refresh_pending_count=len(mechanics_pending),
        incomplete_result_count=sum(
            game.result not in {"1-0", "0-1", "1/2-1/2"} for game in games
        ),
        current_intake_issue_file_count=sum(
            record.status != "accepted" for record in intake_files
        ),
        unavailable_intake_file_count=sum(
            record.status == "unavailable" for record in intake_files
        ),
        pending_game_without_source_count=sum(
            game_id not in source_paths for game_id in pending
        ),
        intake_attempt_count=store.intake_attempt_count(),
    )
    return _RepairState(
        snapshot=snapshot,
        engine_pending_ids=engine_pending,
        engine_timeline_refresh_pending_ids=engine_timeline_refresh_pending,
        mechanics_pending_ids=mechanics_pending,
        source_paths_by_game=source_paths,
        intake_files=intake_files,
    )


def _unavailable_result(path: Path, reason: str) -> CorpusFileResult:
    return CorpusFileResult(
        path=str(path),
        status="unavailable",
        source_file_sha256=None,
        source_file_byte_count=None,
        game_count=0,
        created_count=0,
        replaced_count=0,
        existing_count=0,
        duplicate_count=0,
        would_create_count=0,
        repaired_count=0,
        would_repair_count=0,
        conflict_count=0,
        failed_count=1,
        source_binding_created_count=0,
        engine_completed_count=0,
        errors=(reason,),
    )


def _empty_intake(
    store: AnalysisStore,
    *,
    dry_run: bool,
    recursive: bool,
    engine_requested: bool,
) -> CorpusIntakeReport:
    return CorpusIntakeReport(
        database=str(store.path),
        dry_run=dry_run,
        recursive=recursive,
        engine_requested=engine_requested,
        files=(),
        stored_game_count=store.count() if store.path.is_file() else 0,
        stored_source_binding_count=store.source_count(),
    )


def _record_unavailable(
    store: AnalysisStore,
    result: CorpusFileResult,
    *,
    dry_run: bool,
    engine_requested: bool,
) -> None:
    if dry_run:
        return
    store.record_intake_file(
        IntakeFileRecord(
            source_path=Path(result.path),
            source_file_sha256=None,
            source_file_byte_count=None,
            status="unavailable",
            game_count=0,
            conflict_count=0,
            failed_count=1,
            engine_requested=engine_requested,
            errors=result.errors,
        )
    )


def _recorded_selection(
    state: _RepairState,
    *,
    engine_requested: bool,
) -> tuple[tuple[Path, ...], int, tuple[str, ...]]:
    issue_paths = {
        record.source_path
        for record in state.intake_files
        if record.status != "accepted"
    }
    stage_ids = set(
        state.mechanics_pending_ids
        - state.engine_timeline_refresh_pending_ids
    )
    if engine_requested:
        stage_ids.update(state.engine_pending_ids)
    stage_paths = {
        path
        for game_id in stage_ids
        for path in state.source_paths_by_game.get(game_id, ())
    }
    selected = issue_paths | stage_paths
    blockers: list[str] = []
    pending_without_sources = sorted(
        game_id
        for game_id in stage_ids
        if game_id not in state.source_paths_by_game
    )
    blockers.extend(
        f"pending game has no source binding: {game_id}"
        for game_id in pending_without_sources
    )
    if state.engine_pending_ids and not engine_requested:
        blockers.append(
            "engine-pending or timeline-refresh games require an explicit Stockfish path"
        )
    skipped = sum(
        record.status == "accepted" and record.source_path not in selected
        for record in state.intake_files
    )
    return (
        tuple(sorted(selected, key=str)),
        skipped,
        tuple(blockers),
    )


def repair_corpus(
    inputs: Iterable[Path] = (),
    *,
    store: AnalysisStore,
    options: AnalysisOptions = AnalysisOptions(),
    recursive: bool = True,
    dry_run: bool = True,
    fail_fast: bool = False,
    _expected_path_fingerprints: Mapping[Path, tuple[str, int]] | None = None,
) -> CorpusRepairReport:
    """Plan or execute only new work and recoverable missing analysis stages."""

    if not isinstance(store, AnalysisStore):
        raise TypeError("repair store must be an AnalysisStore")
    supplied = tuple(inputs)
    if any(not isinstance(path, Path) for path in supplied):
        raise TypeError("repair inputs must be Paths")
    started = time.perf_counter()
    before = _state(store)
    engine_requested = options.stockfish_path is not None
    if supplied:
        selected = discover_pgn_files(supplied, recursive=recursive)
        selection_mode = "explicit-inputs"
        skipped = 0
        blockers: tuple[str, ...] = ()
    else:
        if not store.path.is_file():
            raise ValueError("repair without inputs requires an existing database")
        selected, skipped, blockers = _recorded_selection(
            before,
            engine_requested=engine_requested,
        )
        selection_mode = "recorded-issues-and-pending-stages"

    available: list[Path] = []
    unavailable: list[CorpusFileResult] = []
    expected_fingerprints: dict[Path, tuple[str, int]] | None = None
    if _expected_path_fingerprints is not None:
        if not supplied:
            raise ValueError(
                "expected PGN fingerprints require explicit repair inputs"
            )
        expected_fingerprints = _validated_expected_path_fingerprints(
            _expected_path_fingerprints,
            selected,
        )
        available.extend(selected)
    else:
        for path in selected:
            if path.is_symlink():
                unavailable.append(
                    _unavailable_result(path, "source path is now a symlink")
                )
            elif not path.is_file():
                unavailable.append(_unavailable_result(path, "source file is unavailable"))
            elif path.suffix.casefold() != ".pgn":
                unavailable.append(
                    _unavailable_result(path, "source path is no longer a PGN")
                )
            else:
                available.append(path)

    if available:
        intake = intake_corpus(
            available,
            store=store,
            options=options,
            recursive=False,
            dry_run=dry_run,
            replace_existing=False,
            repair_missing_stages=True,
            fail_fast=fail_fast,
            _expected_path_fingerprints=expected_fingerprints,
        )
    else:
        intake = _empty_intake(
            store,
            dry_run=dry_run,
            recursive=False,
            engine_requested=engine_requested,
        )
    for result in unavailable:
        _record_unavailable(
            store,
            result,
            dry_run=dry_run,
            engine_requested=engine_requested,
        )
    if unavailable:
        intake = CorpusIntakeReport(
            database=str(store.path),
            dry_run=dry_run,
            recursive=False,
            engine_requested=engine_requested,
            files=tuple(
                sorted((*intake.files, *unavailable), key=lambda item: item.path)
            ),
            stored_game_count=store.count() if store.path.is_file() else 0,
            stored_source_binding_count=store.source_count(),
        )
    after = _state(store)
    return CorpusRepairReport(
        database=str(store.path),
        dry_run=dry_run,
        selection_mode=selection_mode,
        selected_file_count=len(selected),
        skipped_completed_file_count=skipped,
        intake=intake,
        coverage_before=before.snapshot,
        coverage_after=after.snapshot,
        blockers=blockers,
        elapsed_ms=round((time.perf_counter() - started) * 1_000),
    )
