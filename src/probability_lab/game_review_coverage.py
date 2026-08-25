"""Lean delivery index over a complete local game-review corpus."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import stat
import sys
from typing import Sequence

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.domain import DomainValidationError
from probability_lab.game_review import (
    GameReviewError,
    build_game_review_from_report_mapping,
)
from probability_lab.game_review_explanation import (
    GameReviewExplanationError,
    build_game_review_explanations_from_report_mapping,
)
from probability_lab.game_review_explanation_export import (
    GameReviewExplanationExportError,
    _read_report,
    _write_exact,
)
from probability_lab.tactical_pgn import TacticalPgnError, load_tactical_pgn


GAME_REVIEW_COVERAGE_VERSION = "chess-game-review-coverage-index-v1"
MAX_COVERAGE_GAMES = 5_000
MAX_COVERAGE_INDEX_BYTES = 8 * 1024 * 1024
REPORT_NAME_RE = re.compile(
    r"^selective-game-analysis-report-v2-([0-9a-f]{64})\.json$"
)
DISPLAY_NAME_RE = re.compile(r"^game-review-display-v1-([0-9a-f]{64})\.json$")
EXPLANATION_NAME_RE = re.compile(
    r"^game-review-mechanical-explanation-v1-([0-9a-f]{64})\.json$"
)
REPORT_ID_RE = re.compile(
    r"^chess-selective-game-analysis-report-v2:([0-9a-f]{64})$"
)
GAME_ID_RE = re.compile(r"^chesscom-game-v1:[0-9a-f]{64}$")


class GameReviewCoverageError(DomainValidationError):
    """The delivered review files cannot describe one coherent source corpus."""


@dataclass(frozen=True, slots=True)
class GameReviewCoverageEntry:
    source_ordinal: int
    source_game_id: str
    canonical_game_url: str
    review_status: str
    status_label: str
    status_detail: str
    screening_status: str
    source_report_id: str | None
    report_available: bool
    display_review_available: bool
    mechanical_explanation_available: bool
    display_filename: str | None
    mechanical_explanation_filename: str | None
    selected_moment_count: int | None

    def __post_init__(self) -> None:
        if type(self.source_ordinal) is not int or self.source_ordinal < 1:
            raise GameReviewCoverageError("source ordinal must be positive")
        if type(self.source_game_id) is not str or GAME_ID_RE.fullmatch(
            self.source_game_id
        ) is None:
            raise GameReviewCoverageError("source game ID is malformed")
        if (
            type(self.canonical_game_url) is not str
            or not self.canonical_game_url.startswith("https://www.chess.com/game/")
        ):
            raise GameReviewCoverageError("canonical game URL is malformed")
        if self.review_status not in {
            "review_available",
            "analysis_incomplete",
            "no_selected_report_available",
        }:
            raise GameReviewCoverageError("review status is unsupported")
        if any(
            type(value) is not bool
            for value in (
                self.report_available,
                self.display_review_available,
                self.mechanical_explanation_available,
            )
        ):
            raise GameReviewCoverageError("availability flags must be boolean")
        if self.report_available != (self.source_report_id is not None):
            raise GameReviewCoverageError("report ID and availability disagree")
        if self.display_review_available != (self.display_filename is not None):
            raise GameReviewCoverageError("display filename and availability disagree")
        if self.mechanical_explanation_available != (
            self.mechanical_explanation_filename is not None
        ):
            raise GameReviewCoverageError(
                "explanation filename and availability disagree"
            )
        if self.display_review_available and not self.report_available:
            raise GameReviewCoverageError("display review has no source report")
        if self.mechanical_explanation_available and not self.report_available:
            raise GameReviewCoverageError("mechanical explanation has no source report")
        if self.report_available != (self.selected_moment_count is not None):
            raise GameReviewCoverageError("moment count and report availability disagree")
        if self.selected_moment_count is not None and not (
            type(self.selected_moment_count) is int
            and 1 <= self.selected_moment_count <= 128
        ):
            raise GameReviewCoverageError("selected moment count is invalid")
        expected_status = (
            "review_available"
            if self.display_review_available
            else "analysis_incomplete"
            if self.report_available
            else "no_selected_report_available"
        )
        if self.review_status != expected_status:
            raise GameReviewCoverageError("review status disagrees with available files")
        if self.report_available:
            if self.screening_status != "selected_report_available":
                raise GameReviewCoverageError("selected report status is inconsistent")
        elif self.screening_status != "not_established_by_delivery_index":
            raise GameReviewCoverageError("absent report overstates screening evidence")

    def to_mapping(self) -> dict[str, object]:
        return {
            "canonical_game_url": self.canonical_game_url,
            "display_filename": self.display_filename,
            "display_review_available": self.display_review_available,
            "mechanical_explanation_available": (
                self.mechanical_explanation_available
            ),
            "mechanical_explanation_filename": (
                self.mechanical_explanation_filename
            ),
            "report_available": self.report_available,
            "review_status": self.review_status,
            "screening_status": self.screening_status,
            "selected_moment_count": self.selected_moment_count,
            "source_game_id": self.source_game_id,
            "source_ordinal": self.source_ordinal,
            "source_report_id": self.source_report_id,
            "status_detail": self.status_detail,
            "status_label": self.status_label,
        }


@dataclass(frozen=True, slots=True)
class GameReviewCoverageIndex:
    source_pgn_sha256: str
    entries: tuple[GameReviewCoverageEntry, ...]

    def __post_init__(self) -> None:
        if (
            type(self.source_pgn_sha256) is not str
            or re.fullmatch(r"[0-9a-f]{64}", self.source_pgn_sha256) is None
        ):
            raise GameReviewCoverageError("source PGN digest is malformed")
        if (
            type(self.entries) is not tuple
            or not 1 <= len(self.entries) <= MAX_COVERAGE_GAMES
            or any(type(item) is not GameReviewCoverageEntry for item in self.entries)
        ):
            raise GameReviewCoverageError("coverage entries are malformed")
        if tuple(item.source_ordinal for item in self.entries) != tuple(
            range(1, len(self.entries) + 1)
        ):
            raise GameReviewCoverageError("coverage source order is not contiguous")
        if len({item.source_game_id for item in self.entries}) != len(self.entries):
            raise GameReviewCoverageError("coverage repeats a source game")
        if len({item.canonical_game_url for item in self.entries}) != len(self.entries):
            raise GameReviewCoverageError("coverage repeats a game URL")

    def _content_mapping(self) -> dict[str, object]:
        status_counts = {
            status: sum(item.review_status == status for item in self.entries)
            for status in (
                "review_available",
                "analysis_incomplete",
                "no_selected_report_available",
            )
        }
        return {
            "claim_boundary": {
                "absent_report_means_mistake_free": False,
                "absent_report_proves_screening_completed": False,
                "coverage_index_authenticates_source_replay": False,
                "delivery_inventory_only": True,
                "engine_network_or_database_work": False,
                "source_unavailable_games_invented": False,
            },
            "contract_version": GAME_REVIEW_COVERAGE_VERSION,
            "counts": {
                **status_counts,
                "mechanical_explanation_available": sum(
                    item.mechanical_explanation_available for item in self.entries
                ),
                "report_available": sum(
                    item.report_available for item in self.entries
                ),
                "selected_moments": sum(
                    item.selected_moment_count or 0 for item in self.entries
                ),
                "source_games": len(self.entries),
                "source_unavailable": 0,
            },
            "entries": [item.to_mapping() for item in self.entries],
            "source_pgn_sha256": self.source_pgn_sha256,
        }

    @property
    def coverage_id(self) -> str:
        return semantic_id(GAME_REVIEW_COVERAGE_VERSION, self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        content = self._content_mapping()
        return {"coverage_id": semantic_id(GAME_REVIEW_COVERAGE_VERSION, content), **content}


def _directory(path: str | Path, label: str) -> Path:
    if not isinstance(path, (str, Path)):
        raise GameReviewCoverageError(f"{label} must be text or Path")
    result = Path(path).expanduser().absolute()
    try:
        metadata = result.lstat()
    except OSError as exc:
        raise GameReviewCoverageError(f"{label} is unavailable: {exc}") from exc
    if result.is_symlink() or not stat.S_ISDIR(metadata.st_mode):
        raise GameReviewCoverageError(f"{label} must be a direct directory")
    return result


def _files(
    directory: Path,
    pattern: re.Pattern[str],
    label: str,
) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in sorted(directory.iterdir()):
        match = pattern.fullmatch(path.name)
        if match is None:
            continue
        try:
            metadata = path.lstat()
        except OSError as exc:
            raise GameReviewCoverageError(f"{label} is unavailable: {exc}") from exc
        if path.is_symlink() or not stat.S_ISREG(metadata.st_mode):
            raise GameReviewCoverageError(f"{label} must contain direct files")
        result[match.group(1)] = path
    if len(result) > MAX_COVERAGE_GAMES:
        raise GameReviewCoverageError(f"{label} exceeds its file cap")
    return result


def _exact_file(path: Path, expected: bytes, label: str) -> None:
    try:
        before = path.lstat()
        if before.st_size != len(expected):
            raise GameReviewCoverageError(
                f"{label} differs from its exact projection"
            )
        raw = path.read_bytes()
        after = path.lstat()
    except OSError as exc:
        raise GameReviewCoverageError(f"{label} cannot be read: {exc}") from exc
    identity = lambda item: (
        item.st_dev,
        item.st_ino,
        item.st_size,
        item.st_mtime_ns,
    )
    if identity(before) != identity(after) or raw != expected:
        raise GameReviewCoverageError(f"{label} differs from its exact projection")


def build_game_review_coverage_index(
    source_pgn: str | Path,
    report_directory: str | Path,
    display_directory: str | Path,
    explanation_directory: str | Path,
) -> GameReviewCoverageIndex:
    """Inventory complete source membership and currently delivered review files."""

    if not isinstance(source_pgn, (str, Path)):
        raise GameReviewCoverageError("source PGN must be text or Path")
    pgn_path = Path(source_pgn).expanduser().absolute()
    try:
        metadata = pgn_path.lstat()
    except OSError as exc:
        raise GameReviewCoverageError(f"source PGN is unavailable: {exc}") from exc
    if pgn_path.is_symlink() or not stat.S_ISREG(metadata.st_mode):
        raise GameReviewCoverageError("source PGN must be a direct file")
    reports = _files(
        _directory(report_directory, "report directory"),
        REPORT_NAME_RE,
        "report directory",
    )
    displays = _files(
        _directory(display_directory, "display directory"),
        DISPLAY_NAME_RE,
        "display directory",
    )
    explanations = _files(
        _directory(explanation_directory, "explanation directory"),
        EXPLANATION_NAME_RE,
        "explanation directory",
    )
    try:
        source = load_tactical_pgn(
            pgn_path,
            source_id="game-review-coverage-source",
            max_games=MAX_COVERAGE_GAMES,
        )
    except TacticalPgnError as exc:
        raise GameReviewCoverageError(f"source PGN is invalid: {exc}") from exc
    if source.response_game_count != source.selected_game_count:
        raise GameReviewCoverageError("source PGN exceeds the coverage game cap")
    claims = {item.tactical_match_id: item for item in source.link_claims}
    if len(claims) != len(source.games):
        raise GameReviewCoverageError("every source game requires one canonical Link")

    report_by_game: dict[str, tuple[str, object, object]] = {}
    for digest, path in reports.items():
        try:
            mapping = _read_report(path)
            review = build_game_review_from_report_mapping(mapping)
            explanation = build_game_review_explanations_from_report_mapping(mapping)
        except (
            GameReviewExplanationExportError,
            GameReviewError,
            GameReviewExplanationError,
        ) as exc:
            raise GameReviewCoverageError(f"cannot load {path.name}: {exc}") from exc
        report_match = REPORT_ID_RE.fullmatch(review.source_report_id)
        if report_match is None or report_match.group(1) != digest:
            raise GameReviewCoverageError("report filename and report ID disagree")
        source_game_id = dict(review.game)["source_game_id"]
        if type(source_game_id) is not str or source_game_id in report_by_game:
            raise GameReviewCoverageError("reports repeat or corrupt a source game")
        if explanation.source_game_id != source_game_id:
            raise GameReviewCoverageError("explanation and review source games disagree")
        report_by_game[source_game_id] = (digest, review, explanation)

    source_ids: set[str] = set()
    entries: list[GameReviewCoverageEntry] = []
    used_display_digests: set[str] = set()
    used_explanation_digests: set[str] = set()
    for ordinal, game in enumerate(source.games, start=1):
        claim = claims[game.match_id]
        source_game_id = semantic_id(
            "chesscom-game-v1", {"canonical_game_url": claim.claimed_url}
        )
        source_ids.add(source_game_id)
        retained = report_by_game.get(source_game_id)
        if retained is None:
            entries.append(
                GameReviewCoverageEntry(
                    source_ordinal=ordinal,
                    source_game_id=source_game_id,
                    canonical_game_url=claim.claimed_url,
                    review_status="no_selected_report_available",
                    status_label="No deep review available",
                    status_detail=(
                        "No selected Report-v2 file was delivered for this game; "
                        "this does not mean the game was mistake-free."
                    ),
                    screening_status="not_established_by_delivery_index",
                    source_report_id=None,
                    report_available=False,
                    display_review_available=False,
                    mechanical_explanation_available=False,
                    display_filename=None,
                    mechanical_explanation_filename=None,
                    selected_moment_count=None,
                )
            )
            continue

        digest, review, explanation = retained
        game_mapping = dict(review.game)
        if (
            game_mapping["canonical_game_url"] != claim.claimed_url
            or tuple(item.uci for item in review.moves) != game.moves
        ):
            raise GameReviewCoverageError(
                "source report differs from its exact PGN game"
            )
        display_path = displays.get(digest)
        explanation_path = explanations.get(digest)
        if display_path is not None:
            _exact_file(
                display_path,
                (canonical_json(review.to_mapping()) + "\n").encode("utf-8"),
                "display sidecar",
            )
            used_display_digests.add(digest)
        if explanation_path is not None:
            _exact_file(
                explanation_path,
                (canonical_json(explanation.to_mapping()) + "\n").encode("utf-8"),
                "mechanical explanation sidecar",
            )
            used_explanation_digests.add(digest)
        display_available = display_path is not None
        entries.append(
            GameReviewCoverageEntry(
                source_ordinal=ordinal,
                source_game_id=source_game_id,
                canonical_game_url=claim.claimed_url,
                review_status=(
                    "review_available" if display_available else "analysis_incomplete"
                ),
                status_label=(
                    "Review available" if display_available else "Analysis incomplete"
                ),
                status_detail=(
                    "The exact display review is available."
                    if display_available
                    else "A selected source report exists, but its display review is missing."
                ),
                screening_status="selected_report_available",
                source_report_id=review.source_report_id,
                report_available=True,
                display_review_available=display_available,
                mechanical_explanation_available=explanation_path is not None,
                display_filename=display_path.name if display_path is not None else None,
                mechanical_explanation_filename=(
                    explanation_path.name if explanation_path is not None else None
                ),
                selected_moment_count=len(review.critical_moments),
            )
        )

    if set(report_by_game) - source_ids:
        raise GameReviewCoverageError("report directory contains a foreign source game")
    if used_display_digests != set(displays):
        raise GameReviewCoverageError("display directory contains an orphan sidecar")
    if used_explanation_digests != set(explanations):
        raise GameReviewCoverageError(
            "explanation directory contains an orphan sidecar"
        )
    return GameReviewCoverageIndex(
        source_pgn_sha256=source.source_content_sha256,
        entries=tuple(entries),
    )


def render_game_review_coverage_index_bytes(value: GameReviewCoverageIndex) -> bytes:
    if type(value) is not GameReviewCoverageIndex:
        raise GameReviewCoverageError("coverage index must be typed")
    raw = (canonical_json(value.to_mapping()) + "\n").encode("utf-8")
    if not 0 < len(raw) <= MAX_COVERAGE_INDEX_BYTES:
        raise GameReviewCoverageError("coverage index exceeds its byte cap")
    return raw


def write_game_review_coverage_index(
    value: GameReviewCoverageIndex,
    output_file: str | Path,
) -> str:
    if not isinstance(output_file, (str, Path)):
        raise GameReviewCoverageError("output file must be text or Path")
    path = Path(output_file).expanduser().absolute()
    try:
        parent = path.parent.lstat()
    except OSError as exc:
        raise GameReviewCoverageError(f"output parent is unavailable: {exc}") from exc
    if path.parent.is_symlink() or not stat.S_ISDIR(parent.st_mode):
        raise GameReviewCoverageError("output parent must be a direct directory")
    try:
        return _write_exact(path, render_game_review_coverage_index_bytes(value))
    except GameReviewExplanationExportError as exc:
        raise GameReviewCoverageError(f"cannot publish coverage index: {exc}") from exc


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the standalone chess-game-review-coverage-index-v1 file."
    )
    parser.add_argument("--source-pgn", required=True)
    parser.add_argument("--report-directory", required=True)
    parser.add_argument("--display-directory", required=True)
    parser.add_argument("--explanation-directory", required=True)
    parser.add_argument("--output-file", required=True)
    parser.add_argument(
        "--write",
        action="store_true",
        help="create or exactly reuse the private index; default is dry-run",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    try:
        value = build_game_review_coverage_index(
            arguments.source_pgn,
            arguments.report_directory,
            arguments.display_directory,
            arguments.explanation_directory,
        )
        raw = render_game_review_coverage_index_bytes(value)
        status = (
            write_game_review_coverage_index(value, arguments.output_file)
            if arguments.write
            else "planned"
        )
    except GameReviewCoverageError as exc:
        print(f"game-review coverage refused: {exc}", file=sys.stderr)
        return 2
    print(
        canonical_json(
            {
                "canonical_byte_count": len(raw),
                "canonical_sha256": hashlib.sha256(raw).hexdigest(),
                "counts": value.to_mapping()["counts"],
                "coverage_id": value.coverage_id,
                "output_file": str(Path(arguments.output_file).expanduser().absolute()),
                "status": status,
                "write_requested": arguments.write,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "GAME_REVIEW_COVERAGE_VERSION",
    "GameReviewCoverageEntry",
    "GameReviewCoverageError",
    "GameReviewCoverageIndex",
    "build_game_review_coverage_index",
    "main",
    "render_game_review_coverage_index_bytes",
    "write_game_review_coverage_index",
]
