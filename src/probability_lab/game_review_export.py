"""Operator-side JSON delivery for standalone game-review viewers."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import stat
import sys
from typing import Sequence

from probability_lab.canonical import canonical_json
from probability_lab.domain import DomainValidationError
from probability_lab.game_review import (
    GAME_REVIEW_DISPLAY_VERSION,
    GameReviewError,
    load_game_review_from_report_file,
)


INPUT_NAME_RE = re.compile(r"^selective-game-analysis-report-v2-[0-9a-f]{64}\.json$")
REPORT_ID_RE = re.compile(
    r"^chess-selective-game-analysis-report-v2:([0-9a-f]{64})$"
)
OUTPUT_NAME_RE = re.compile(r"^game-review-display-v1-[0-9a-f]{64}\.json$")
MAX_EXPORT_REPORTS = 5_000
MAX_GAME_REVIEW_SIDECAR_BYTES = 4 * 1024 * 1024
MAX_TOTAL_GAME_REVIEW_SIDECAR_BYTES = 512 * 1024 * 1024


class GameReviewExportError(DomainValidationError):
    """A report directory cannot be delivered as exact review sidecars."""


@dataclass(frozen=True, slots=True)
class GameReviewExportEntry:
    source_report_id: str
    source_game_id: str
    filename: str
    canonical_sha256: str
    canonical_byte_count: int
    status: str

    def to_mapping(self) -> dict[str, object]:
        return {
            "canonical_byte_count": self.canonical_byte_count,
            "canonical_sha256": self.canonical_sha256,
            "filename": self.filename,
            "source_game_id": self.source_game_id,
            "source_report_id": self.source_report_id,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class GameReviewExportSummary:
    report_directory: str
    output_directory: str
    write_requested: bool
    entries: tuple[GameReviewExportEntry, ...]

    def to_mapping(self) -> dict[str, object]:
        statuses = {"planned": 0, "created": 0, "reused": 0}
        for entry in self.entries:
            statuses[entry.status] += 1
        return {
            "claim_boundary": {
                "engine_network_or_database_work": False,
                "file_receipts_authenticate_source_replay": False,
                "operator_delivery_only": True,
                "report_inputs_mutated": False,
            },
            "created_count": statuses["created"],
            "display_schema": GAME_REVIEW_DISPLAY_VERSION,
            "entries": [entry.to_mapping() for entry in self.entries],
            "input_report_count": len(self.entries),
            "output_directory": self.output_directory,
            "planned_count": statuses["planned"],
            "report_directory": self.report_directory,
            "reused_count": statuses["reused"],
            "sidecar_count": len(self.entries),
            "write_requested": self.write_requested,
        }


@dataclass(frozen=True, slots=True)
class _PreparedSidecar:
    source_report_id: str
    source_game_id: str
    filename: str
    raw: bytes
    sha256: str


def _directory(path: str | Path, label: str) -> Path:
    if not isinstance(path, (str, Path)):
        raise GameReviewExportError(f"{label} must be text or Path")
    value = Path(path).expanduser().absolute()
    if not value.is_absolute():
        raise GameReviewExportError(f"{label} must resolve to an absolute path")
    return value


def _direct_existing_directory(path: Path, label: str) -> None:
    try:
        metadata = path.lstat()
    except OSError as exc:
        raise GameReviewExportError(f"{label} is unavailable: {exc}") from exc
    if path.is_symlink() or not stat.S_ISDIR(metadata.st_mode):
        raise GameReviewExportError(f"{label} must be a direct directory")


def _prepare(report_directory: Path) -> tuple[_PreparedSidecar, ...]:
    _direct_existing_directory(report_directory, "report directory")
    paths = tuple(
        sorted(
            path
            for path in report_directory.iterdir()
            if INPUT_NAME_RE.fullmatch(path.name)
        )
    )
    if not 1 <= len(paths) <= MAX_EXPORT_REPORTS:
        raise GameReviewExportError("report directory has no reports or exceeds its cap")
    output: list[_PreparedSidecar] = []
    report_ids: set[str] = set()
    source_game_ids: set[str] = set()
    total_bytes = 0
    for path in paths:
        try:
            review = load_game_review_from_report_file(path)
        except GameReviewError as exc:
            raise GameReviewExportError(f"cannot project {path.name}: {exc}") from exc
        mapping = review.to_mapping()
        match = REPORT_ID_RE.fullmatch(review.source_report_id)
        if match is None:
            raise GameReviewExportError("review source report ID is malformed")
        source_game_id = dict(review.game)["source_game_id"]
        if type(source_game_id) is not str:
            raise GameReviewExportError("review source game ID is malformed")
        filename = f"game-review-display-v1-{match.group(1)}.json"
        if not OUTPUT_NAME_RE.fullmatch(filename):
            raise GameReviewExportError("review sidecar filename is malformed")
        raw = (canonical_json(mapping) + "\n").encode("utf-8")
        if not 0 < len(raw) <= MAX_GAME_REVIEW_SIDECAR_BYTES:
            raise GameReviewExportError("review sidecar exceeds its byte cap")
        total_bytes += len(raw)
        if total_bytes > MAX_TOTAL_GAME_REVIEW_SIDECAR_BYTES:
            raise GameReviewExportError("review sidecar collection exceeds its byte cap")
        if review.source_report_id in report_ids or source_game_id in source_game_ids:
            raise GameReviewExportError("review inputs repeat a report or source game")
        report_ids.add(review.source_report_id)
        source_game_ids.add(source_game_id)
        output.append(
            _PreparedSidecar(
                source_report_id=review.source_report_id,
                source_game_id=source_game_id,
                filename=filename,
                raw=raw,
                sha256=hashlib.sha256(raw).hexdigest(),
            )
        )
    return tuple(sorted(output, key=lambda item: item.filename))


def _ensure_output_directory(path: Path) -> None:
    if path.exists() or path.is_symlink():
        _direct_existing_directory(path, "output directory")
    else:
        _direct_existing_directory(path.parent, "output parent")
        try:
            os.mkdir(path, 0o700)
        except OSError as exc:
            raise GameReviewExportError(f"cannot create output directory: {exc}") from exc
    mode = stat.S_IMODE(path.lstat().st_mode)
    if mode & 0o077:
        raise GameReviewExportError("output directory must not be group/world accessible")


def _write_exact(path: Path, raw: bytes) -> str:
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        metadata = None
    except OSError as exc:
        raise GameReviewExportError(f"cannot inspect output sidecar: {exc}") from exc
    if metadata is not None:
        if (
            path.is_symlink()
            or not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or stat.S_IMODE(metadata.st_mode) != 0o600
        ):
            raise GameReviewExportError("existing sidecar is not a private direct file")
        try:
            existing = path.read_bytes()
        except OSError as exc:
            raise GameReviewExportError(f"cannot read existing sidecar: {exc}") from exc
        if existing != raw:
            raise GameReviewExportError("existing sidecar conflicts with canonical bytes")
        return "reused"

    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags, 0o600)
        try:
            view = memoryview(raw)
            written = 0
            while written < len(view):
                written += os.write(descriptor, view[written:])
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except OSError as exc:
        raise GameReviewExportError(f"cannot create sidecar: {exc}") from exc
    metadata = path.lstat()
    if (
        not stat.S_ISREG(metadata.st_mode)
        or metadata.st_nlink != 1
        or stat.S_IMODE(metadata.st_mode) != 0o600
        or path.read_bytes() != raw
    ):
        raise GameReviewExportError("created sidecar failed exact verification")
    return "created"


def export_game_review_sidecars(
    report_directory: str | Path,
    output_directory: str | Path,
    *,
    write: bool = False,
) -> GameReviewExportSummary:
    """Plan or write one exact display sidecar per canonical Report-v2 file."""

    if type(write) is not bool:
        raise GameReviewExportError("write must be boolean")
    reports = _directory(report_directory, "report directory")
    output = _directory(output_directory, "output directory")
    if reports == output:
        raise GameReviewExportError("report and output directories must differ")
    prepared = _prepare(reports)
    if write:
        _ensure_output_directory(output)
    entries = tuple(
        GameReviewExportEntry(
            source_report_id=item.source_report_id,
            source_game_id=item.source_game_id,
            filename=item.filename,
            canonical_sha256=item.sha256,
            canonical_byte_count=len(item.raw),
            status=(
                _write_exact(output / item.filename, item.raw)
                if write
                else "planned"
            ),
        )
        for item in prepared
    )
    return GameReviewExportSummary(
        report_directory=str(reports),
        output_directory=str(output),
        write_requested=write,
        entries=entries,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build standalone chess-game-review-display-v1 sidecars."
    )
    parser.add_argument("--report-directory", required=True)
    parser.add_argument("--output-directory", required=True)
    parser.add_argument(
        "--write",
        action="store_true",
        help="create or exactly reuse private sidecars; default is dry-run",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    try:
        result = export_game_review_sidecars(
            arguments.report_directory,
            arguments.output_directory,
            write=arguments.write,
        )
    except GameReviewExportError as exc:
        print(f"game-review export refused: {exc}", file=sys.stderr)
        return 2
    print(canonical_json(result.to_mapping()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "GameReviewExportEntry",
    "GameReviewExportError",
    "GameReviewExportSummary",
    "export_game_review_sidecars",
    "main",
]
