from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping

from .engine import analyze_with_stockfish
from .models import SCHEMA_VERSION
from .pgn import ParsedGame, analyze_mechanics, read_pgn_file
from .pipeline import AnalysisOptions
from .storage import AnalysisStore, IntakeFileRecord, SourceRecord


MAXIMUM_PGN_FILES = 20_000


def _validated_expected_path_fingerprints(
    values: Mapping[Path, tuple[str, int]],
    files: tuple[Path, ...],
) -> dict[Path, tuple[str, int]]:
    """Validate one private exact-file fence against the selected PGNs."""

    fingerprints: dict[Path, tuple[str, int]] = {}
    for supplied_path, supplied_fingerprint in values.items():
        if not isinstance(supplied_path, Path) or not supplied_path.is_absolute():
            raise ValueError("expected PGN fingerprint path must be absolute")
        if (
            type(supplied_fingerprint) is not tuple
            or len(supplied_fingerprint) != 2
        ):
            raise ValueError("expected PGN fingerprint must be a SHA/size pair")
        digest, byte_count = supplied_fingerprint
        if (
            type(digest) is not str
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError("expected PGN SHA-256 is invalid")
        if type(byte_count) is not int or byte_count <= 0:
            raise ValueError("expected PGN byte count must be positive")
        fingerprints[supplied_path] = (digest, byte_count)
    if not fingerprints:
        raise ValueError("expected PGN fingerprint mapping cannot be empty")
    if set(files) != set(fingerprints):
        raise ValueError("selected PGN paths do not match the expected fingerprint keys")
    for path in files:
        if _fingerprint(path) != fingerprints[path]:
            raise ValueError("selected PGN changed before corpus intake")
    return fingerprints


@dataclass(frozen=True, slots=True)
class CorpusFileResult:
    path: str
    status: str
    source_file_sha256: str | None
    source_file_byte_count: int | None
    game_count: int
    created_count: int
    replaced_count: int
    existing_count: int
    duplicate_count: int
    would_create_count: int
    repaired_count: int
    would_repair_count: int
    conflict_count: int
    failed_count: int
    source_binding_created_count: int
    engine_completed_count: int
    errors: tuple[str, ...] = ()

    def to_mapping(self) -> dict[str, Any]:
        return {
            "conflict_count": self.conflict_count,
            "created_count": self.created_count,
            "duplicate_count": self.duplicate_count,
            "engine_completed_count": self.engine_completed_count,
            "errors": list(self.errors),
            "existing_count": self.existing_count,
            "failed_count": self.failed_count,
            "game_count": self.game_count,
            "path": self.path,
            "repaired_count": self.repaired_count,
            "replaced_count": self.replaced_count,
            "source_binding_created_count": self.source_binding_created_count,
            "source_file_sha256": self.source_file_sha256,
            "source_file_byte_count": self.source_file_byte_count,
            "status": self.status,
            "would_create_count": self.would_create_count,
            "would_repair_count": self.would_repair_count,
        }


@dataclass(frozen=True, slots=True)
class CorpusIntakeReport:
    database: str
    dry_run: bool
    recursive: bool
    engine_requested: bool
    files: tuple[CorpusFileResult, ...]
    stored_game_count: int
    stored_source_binding_count: int

    def to_mapping(self) -> dict[str, Any]:
        return {
            "database": self.database,
            "dry_run": self.dry_run,
            "engine_requested": self.engine_requested,
            "files": [item.to_mapping() for item in self.files],
            "recursive": self.recursive,
            "totals": {
                "conflicts": sum(item.conflict_count for item in self.files),
                "created": sum(item.created_count for item in self.files),
                "duplicates": sum(item.duplicate_count for item in self.files),
                "engine_completed": sum(
                    item.engine_completed_count for item in self.files
                ),
                "existing": sum(item.existing_count for item in self.files),
                "failed": sum(item.failed_count for item in self.files),
                "files": len(self.files),
                "games_found": sum(item.game_count for item in self.files),
                "replaced": sum(item.replaced_count for item in self.files),
                "repaired": sum(item.repaired_count for item in self.files),
                "source_bindings_created": sum(
                    item.source_binding_created_count for item in self.files
                ),
                "would_create": sum(item.would_create_count for item in self.files),
                "would_repair": sum(item.would_repair_count for item in self.files),
            },
            "stored_game_count": self.stored_game_count,
            "stored_source_binding_count": self.stored_source_binding_count,
        }


def discover_pgn_files(
    inputs: Iterable[Path],
    *,
    recursive: bool = True,
) -> tuple[Path, ...]:
    paths: set[Path] = set()
    for supplied in inputs:
        if not isinstance(supplied, Path):
            raise TypeError("corpus inputs must be Paths")
        path = supplied.expanduser().absolute()
        if path.is_symlink():
            raise ValueError(f"corpus input is a symlink: {path}")
        if path.is_file():
            if path.suffix.casefold() != ".pgn":
                raise ValueError(f"corpus input is not a PGN file: {path}")
            paths.add(path)
            continue
        if not path.is_dir():
            raise ValueError(f"corpus input does not exist: {path}")
        iterator = path.rglob("*") if recursive else path.glob("*")
        for candidate in iterator:
            if candidate.suffix.casefold() != ".pgn":
                continue
            if candidate.is_symlink():
                raise ValueError(f"discovered PGN is a symlink: {candidate}")
            if candidate.is_file():
                paths.add(candidate.absolute())
            if len(paths) > MAXIMUM_PGN_FILES:
                raise ValueError("corpus exceeds the PGN file limit")
    if not paths:
        raise ValueError("no PGN files were discovered")
    return tuple(sorted(paths, key=lambda item: str(item)))


def _source(parsed: ParsedGame) -> SourceRecord:
    return SourceRecord(
        source_file_sha256=parsed.source_file_sha256,
        source_file_byte_count=parsed.source_file_byte_count,
        source_game_ordinal=parsed.source_game_ordinal,
        source_path=parsed.source_path,
    )


def _status(
    *,
    dry_run: bool,
    game_count: int,
    failed: int,
    conflicts: int,
) -> str:
    if game_count == 0:
        return "invalid"
    if failed or conflicts:
        return "partial"
    return "planned" if dry_run else "accepted"


def _fingerprint(path: Path) -> tuple[str | None, int | None]:
    try:
        raw = path.read_bytes()
    except OSError:
        return None, None
    return hashlib.sha256(raw).hexdigest(), len(raw)


def _record_intake_result(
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
            source_file_sha256=result.source_file_sha256,
            source_file_byte_count=result.source_file_byte_count,
            status=result.status,
            game_count=result.game_count,
            conflict_count=result.conflict_count,
            failed_count=result.failed_count,
            engine_requested=engine_requested,
            errors=result.errors,
        )
    )


def intake_corpus(
    inputs: Iterable[Path],
    *,
    store: AnalysisStore,
    options: AnalysisOptions = AnalysisOptions(),
    recursive: bool = True,
    dry_run: bool = False,
    replace_existing: bool = False,
    repair_missing_stages: bool = False,
    fail_fast: bool = False,
    _expected_path_fingerprints: Mapping[Path, tuple[str, int]] | None = None,
) -> CorpusIntakeReport:
    files = discover_pgn_files(inputs, recursive=recursive)
    expected_fingerprints = (
        None
        if _expected_path_fingerprints is None
        else _validated_expected_path_fingerprints(
            _expected_path_fingerprints,
            files,
        )
    )
    results: list[CorpusFileResult] = []
    processed_games: dict[str, str] = {}
    for path in files:
        try:
            parsed_games = read_pgn_file(path)
        except (OSError, TypeError, ValueError) as exc:
            if fail_fast or expected_fingerprints is not None:
                raise
            digest, byte_count = _fingerprint(path)
            result = CorpusFileResult(
                path=str(path),
                status="invalid",
                source_file_sha256=digest,
                source_file_byte_count=byte_count,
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
                errors=(str(exc)[:500],),
            )
            results.append(result)
            _record_intake_result(
                store,
                result,
                dry_run=dry_run,
                engine_requested=options.stockfish_path is not None,
            )
            continue

        if expected_fingerprints is not None and (
            parsed_games[0].source_file_sha256,
            parsed_games[0].source_file_byte_count,
        ) != expected_fingerprints[path]:
            raise ValueError("selected PGN changed while it was being read")

        created = replaced = existing = duplicates = would_create = conflicts = failed = 0
        repaired = would_repair = 0
        source_bindings = 0
        engine_completed = 0
        errors: list[str] = []
        for parsed in parsed_games:
            try:
                mechanical = analyze_mechanics(parsed)
                processed_source = processed_games.get(mechanical.game_id)
                if processed_source is not None:
                    if processed_source != mechanical.source_pgn_sha256:
                        conflicts += 1
                        errors.append(
                            f"game {mechanical.game_id} conflicts with an earlier corpus input"
                        )
                        continue
                    duplicates += 1
                    if not dry_run and store.contains(mechanical.game_id):
                        if store.record_source(mechanical.game_id, _source(parsed)) == "created":
                            source_bindings += 1
                    continue
                present = store.contains(mechanical.game_id)
                if present and not replace_existing:
                    stored = store.load(mechanical.game_id)
                    if stored is None:
                        raise ValueError("stored game disappeared during intake")
                    if stored.source_pgn_sha256 != mechanical.source_pgn_sha256:
                        conflicts += 1
                        errors.append(
                            f"game {mechanical.game_id} has a changed normalized PGN"
                        )
                        continue
                    needs_mechanical_refresh = (
                        stored.schema != SCHEMA_VERSION
                        or stored.opening_resolution is None
                    )
                    engine_timeline_refresh_required = (
                        stored.engine is not None
                        and not stored.engine_timeline_complete
                    )
                    needs_engine = (
                        options.stockfish_path is not None
                        and not stored.engine_timeline_complete
                    )
                    can_refresh_mechanics = (
                        needs_mechanical_refresh
                        and not engine_timeline_refresh_required
                    )
                    processed_games[mechanical.game_id] = mechanical.source_pgn_sha256
                    if not dry_run:
                        if store.record_source(mechanical.game_id, _source(parsed)) == "created":
                            source_bindings += 1
                    if repair_missing_stages and (can_refresh_mechanics or needs_engine):
                        if dry_run:
                            would_repair += 1
                        else:
                            if needs_engine:
                                repaired_analysis = analyze_with_stockfish(
                                    parsed,
                                    mechanical,
                                    stockfish_path=options.stockfish_path,
                                    policy=options.engine_policy,
                                )
                                engine_completed += 1
                            else:
                                repaired_analysis = replace(
                                    mechanical,
                                    move_evaluations=stored.move_evaluations,
                                    engine_moments=stored.engine_moments,
                                    engine=stored.engine,
                                )
                            save_status = store.save(
                                repaired_analysis,
                                replace=True,
                            )
                            if save_status != "replaced":
                                raise ValueError(
                                    "missing-stage repair did not replace the stored analysis"
                                )
                            repaired += 1
                            replaced += 1
                    else:
                        existing += 1
                    continue

                processed_games[mechanical.game_id] = mechanical.source_pgn_sha256
                if dry_run:
                    would_create += 1
                    continue
                analysis = mechanical
                if options.stockfish_path is not None:
                    analysis = analyze_with_stockfish(
                        parsed,
                        mechanical,
                        stockfish_path=options.stockfish_path,
                        policy=options.engine_policy,
                    )
                    engine_completed += 1
                save_status, source_status = store.save_with_source(
                    analysis,
                    replace=replace_existing,
                    source=_source(parsed),
                )
                if source_status == "created":
                    source_bindings += 1
                if save_status == "created":
                    created += 1
                elif save_status == "replaced":
                    replaced += 1
                else:
                    existing += 1
            except (OSError, TypeError, ValueError) as exc:
                if fail_fast:
                    raise
                failed += 1
                errors.append(f"game {parsed.source_game_ordinal}: {str(exc)[:400]}")
        result = CorpusFileResult(
            path=str(path),
            status=_status(
                dry_run=dry_run,
                game_count=len(parsed_games),
                failed=failed,
                conflicts=conflicts,
            ),
            source_file_sha256=parsed_games[0].source_file_sha256,
            source_file_byte_count=parsed_games[0].source_file_byte_count,
            game_count=len(parsed_games),
            created_count=created,
            replaced_count=replaced,
            existing_count=existing,
            duplicate_count=duplicates,
            would_create_count=would_create,
            repaired_count=repaired,
            would_repair_count=would_repair,
            conflict_count=conflicts,
            failed_count=failed,
            source_binding_created_count=source_bindings,
            engine_completed_count=engine_completed,
            errors=tuple(errors),
        )
        results.append(result)
        _record_intake_result(
            store,
            result,
            dry_run=dry_run,
            engine_requested=options.stockfish_path is not None,
        )
    return CorpusIntakeReport(
        database=str(store.path),
        dry_run=dry_run,
        recursive=recursive,
        engine_requested=options.stockfish_path is not None,
        files=tuple(results),
        stored_game_count=store.count() if store.path.is_file() else 0,
        stored_source_binding_count=store.source_count(),
    )
