"""Operator delivery for mechanical game-review explanation sidecars."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
from typing import Sequence

from probability_lab.canonical import canonical_json
from probability_lab.domain import DomainValidationError
from probability_lab.game_review_explanation import (
    GAME_REVIEW_EXPLANATION_VERSION,
    GameReviewExplanationError,
    build_game_review_explanations_from_report_mapping,
)
from probability_lab.selective_game_report import (
    MAX_SELECTIVE_GAME_ANALYSIS_REPORT_BYTES,
)


INPUT_NAME_RE = re.compile(r"^selective-game-analysis-report-v2-([0-9a-f]{64})\.json$")
REPORT_ID_RE = re.compile(
    r"^chess-selective-game-analysis-report-v2:([0-9a-f]{64})$"
)
OUTPUT_NAME_RE = re.compile(
    r"^game-review-mechanical-explanation-v1-[0-9a-f]{64}\.json$"
)
MAX_EXPORT_REPORTS = 5_000
MAX_EXPLANATION_SIDECAR_BYTES = 2 * 1024 * 1024
MAX_TOTAL_EXPLANATION_SIDECAR_BYTES = 256 * 1024 * 1024


class GameReviewExplanationExportError(DomainValidationError):
    """A report directory cannot be delivered as explanation sidecars."""


@dataclass(frozen=True, slots=True)
class GameReviewExplanationExportEntry:
    source_report_id: str
    source_game_id: str
    filename: str
    canonical_sha256: str
    canonical_byte_count: int
    moment_count: int
    status: str

    def to_mapping(self) -> dict[str, object]:
        return {
            "canonical_byte_count": self.canonical_byte_count,
            "canonical_sha256": self.canonical_sha256,
            "filename": self.filename,
            "moment_count": self.moment_count,
            "source_game_id": self.source_game_id,
            "source_report_id": self.source_report_id,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class GameReviewExplanationExportSummary:
    report_directory: str
    output_directory: str
    write_requested: bool
    entries: tuple[GameReviewExplanationExportEntry, ...]

    def to_mapping(self) -> dict[str, object]:
        statuses = {"planned": 0, "created": 0, "reused": 0}
        for entry in self.entries:
            statuses[entry.status] += 1
        return {
            "claim_boundary": {
                "engine_network_or_database_work": False,
                "file_receipts_authenticate_source_replay": False,
                "mechanical_explanation_delivery_only": True,
                "report_inputs_mutated": False,
            },
            "created_count": statuses["created"],
            "entries": [entry.to_mapping() for entry in self.entries],
            "explanation_schema": GAME_REVIEW_EXPLANATION_VERSION,
            "input_report_count": len(self.entries),
            "moment_count": sum(entry.moment_count for entry in self.entries),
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
    moment_count: int


def _directory(path: str | Path, label: str) -> Path:
    if not isinstance(path, (str, Path)):
        raise GameReviewExplanationExportError(f"{label} must be text or Path")
    value = Path(path).expanduser().absolute()
    if not value.is_absolute():
        raise GameReviewExplanationExportError(
            f"{label} must resolve to an absolute path"
        )
    return value


def _direct_existing_directory(path: Path, label: str) -> None:
    try:
        metadata = path.lstat()
    except OSError as exc:
        raise GameReviewExplanationExportError(
            f"{label} is unavailable: {exc}"
        ) from exc
    if path.is_symlink() or not stat.S_ISDIR(metadata.st_mode):
        raise GameReviewExplanationExportError(f"{label} must be a direct directory")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    output: dict[str, object] = {}
    for key, value in pairs:
        if key in output:
            raise ValueError("duplicate JSON key")
        output[key] = value
    return output


def _reject_constant(value: str) -> object:
    raise ValueError(f"non-finite JSON value: {value}")


def _read_report(path: Path) -> dict[str, object]:
    try:
        before = path.lstat()
    except OSError as exc:
        raise GameReviewExplanationExportError(
            f"report file is unavailable: {exc}"
        ) from exc
    if path.is_symlink() or not stat.S_ISREG(before.st_mode):
        raise GameReviewExplanationExportError(
            "report path must be a direct regular file"
        )
    if not 0 < before.st_size <= MAX_SELECTIVE_GAME_ANALYSIS_REPORT_BYTES:
        raise GameReviewExplanationExportError("report file is empty or oversized")
    try:
        raw = path.read_bytes()
        after = path.lstat()
        parsed = json.loads(
            raw,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        RecursionError,
        ValueError,
    ) as exc:
        raise GameReviewExplanationExportError(
            f"report JSON is unreadable: {exc}"
        ) from exc
    identity_before = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
    identity_after = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
    if identity_before != identity_after or len(raw) != before.st_size:
        raise GameReviewExplanationExportError("report file changed during read")
    if type(parsed) is not dict:
        raise GameReviewExplanationExportError("report JSON must be an object")
    return parsed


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
        raise GameReviewExplanationExportError(
            "report directory has no reports or exceeds its cap"
        )
    output: list[_PreparedSidecar] = []
    report_ids: set[str] = set()
    source_game_ids: set[str] = set()
    total_bytes = 0
    for path in paths:
        filename_match = INPUT_NAME_RE.fullmatch(path.name)
        if filename_match is None:
            raise GameReviewExplanationExportError("report filename is malformed")
        try:
            explanation = build_game_review_explanations_from_report_mapping(
                _read_report(path)
            )
        except GameReviewExplanationError as exc:
            raise GameReviewExplanationExportError(
                f"cannot explain {path.name}: {exc}"
            ) from exc
        report_match = REPORT_ID_RE.fullmatch(explanation.source_report_id)
        if report_match is None or report_match.group(1) != filename_match.group(1):
            raise GameReviewExplanationExportError(
                "report filename and source report ID disagree"
            )
        filename = (
            "game-review-mechanical-explanation-v1-"
            f"{report_match.group(1)}.json"
        )
        if not OUTPUT_NAME_RE.fullmatch(filename):
            raise GameReviewExplanationExportError(
                "explanation sidecar filename is malformed"
            )
        raw = (canonical_json(explanation.to_mapping()) + "\n").encode("utf-8")
        if not 0 < len(raw) <= MAX_EXPLANATION_SIDECAR_BYTES:
            raise GameReviewExplanationExportError(
                "explanation sidecar exceeds its byte cap"
            )
        total_bytes += len(raw)
        if total_bytes > MAX_TOTAL_EXPLANATION_SIDECAR_BYTES:
            raise GameReviewExplanationExportError(
                "explanation sidecar collection exceeds its byte cap"
            )
        if (
            explanation.source_report_id in report_ids
            or explanation.source_game_id in source_game_ids
        ):
            raise GameReviewExplanationExportError(
                "explanation inputs repeat a report or source game"
            )
        report_ids.add(explanation.source_report_id)
        source_game_ids.add(explanation.source_game_id)
        output.append(
            _PreparedSidecar(
                source_report_id=explanation.source_report_id,
                source_game_id=explanation.source_game_id,
                filename=filename,
                raw=raw,
                sha256=hashlib.sha256(raw).hexdigest(),
                moment_count=len(explanation.moments),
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
            raise GameReviewExplanationExportError(
                f"cannot create output directory: {exc}"
            ) from exc
    if stat.S_IMODE(path.lstat().st_mode) & 0o077:
        raise GameReviewExplanationExportError(
            "output directory must not be group/world accessible"
        )


def _write_exact(path: Path, raw: bytes) -> str:
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        metadata = None
    except OSError as exc:
        raise GameReviewExplanationExportError(
            f"cannot inspect output sidecar: {exc}"
        ) from exc
    if metadata is not None:
        if (
            path.is_symlink()
            or not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or stat.S_IMODE(metadata.st_mode) != 0o600
        ):
            raise GameReviewExplanationExportError(
                "existing sidecar is not a private direct file"
            )
        try:
            existing = path.read_bytes()
        except OSError as exc:
            raise GameReviewExplanationExportError(
                f"cannot read existing sidecar: {exc}"
            ) from exc
        if existing != raw:
            raise GameReviewExplanationExportError(
                "existing sidecar conflicts with canonical bytes"
            )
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
        raise GameReviewExplanationExportError(
            f"cannot create sidecar: {exc}"
        ) from exc
    metadata = path.lstat()
    if (
        not stat.S_ISREG(metadata.st_mode)
        or metadata.st_nlink != 1
        or stat.S_IMODE(metadata.st_mode) != 0o600
        or path.read_bytes() != raw
    ):
        raise GameReviewExplanationExportError(
            "created sidecar failed exact verification"
        )
    return "created"


def export_game_review_explanation_sidecars(
    report_directory: str | Path,
    output_directory: str | Path,
    *,
    write: bool = False,
) -> GameReviewExplanationExportSummary:
    """Plan or write one mechanical-explanation sidecar per Report-v2 file."""

    if type(write) is not bool:
        raise GameReviewExplanationExportError("write must be boolean")
    reports = _directory(report_directory, "report directory")
    output = _directory(output_directory, "output directory")
    if reports == output:
        raise GameReviewExplanationExportError(
            "report and output directories must differ"
        )
    prepared = _prepare(reports)
    if write:
        _ensure_output_directory(output)
    entries = tuple(
        GameReviewExplanationExportEntry(
            source_report_id=item.source_report_id,
            source_game_id=item.source_game_id,
            filename=item.filename,
            canonical_sha256=item.sha256,
            canonical_byte_count=len(item.raw),
            moment_count=item.moment_count,
            status=(
                _write_exact(output / item.filename, item.raw)
                if write
                else "planned"
            ),
        )
        for item in prepared
    )
    return GameReviewExplanationExportSummary(
        report_directory=str(reports),
        output_directory=str(output),
        write_requested=write,
        entries=entries,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build standalone chess-game-review-mechanical-explanation-v1 "
            "sidecars."
        )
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
        result = export_game_review_explanation_sidecars(
            arguments.report_directory,
            arguments.output_directory,
            write=arguments.write,
        )
    except GameReviewExplanationExportError as exc:
        print(f"game-review explanation export refused: {exc}", file=sys.stderr)
        return 2
    print(canonical_json(result.to_mapping()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "GameReviewExplanationExportEntry",
    "GameReviewExplanationExportError",
    "GameReviewExplanationExportSummary",
    "export_game_review_explanation_sidecars",
    "main",
]
