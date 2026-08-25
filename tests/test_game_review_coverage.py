from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.game_review_coverage import (
    GAME_REVIEW_COVERAGE_VERSION,
    GameReviewCoverageError,
    build_game_review_coverage_index,
    render_game_review_coverage_index_bytes,
    write_game_review_coverage_index,
)
from probability_lab.game_review_explanation_export import (
    export_game_review_explanation_sidecars,
)
from probability_lab.game_review_export import export_game_review_sidecars
from tests.test_game_review import _report, _seal


def _pgn(*urls: str) -> bytes:
    games = []
    for index, url in enumerate(urls, start=1):
        games.append(
            "\n".join(
                (
                    f'[Event "Fixture {index}"]',
                    '[White "Alice"]',
                    '[Black "Bob"]',
                    '[Result "0-1"]',
                    f'[Link "{url}"]',
                    "",
                    "1. e4 e5 2. Nf3 Nc6 0-1",
                )
            )
        )
    return ("\n\n".join(games) + "\n").encode("utf-8")


def _report_for(url: str) -> dict[str, object]:
    report = deepcopy(_report())
    game = report["presentation_context"]["game"]
    game["canonical_game_url"] = url
    game["source_game_id"] = semantic_id(
        "chesscom-game-v1", {"canonical_game_url": url}
    )
    return _seal(report)


def _write_report(directory: Path, report: dict[str, object]) -> Path:
    digest = str(report["report_id"]).split(":", 1)[1]
    path = directory / f"selective-game-analysis-report-v2-{digest}.json"
    path.write_text(canonical_json(report) + "\n", encoding="utf-8")
    return path


def _fixture(root: Path, *, second_report: bool = False) -> tuple[Path, ...]:
    urls = (
        "https://www.chess.com/game/live/123",
        "https://www.chess.com/game/live/124",
    )
    source = root / "source.pgn"
    source.write_bytes(_pgn(*urls))
    reports = root / "reports"
    displays = root / "displays"
    explanations = root / "explanations"
    reports.mkdir(mode=0o700)
    _write_report(reports, _report_for(urls[0]))
    if second_report:
        _write_report(reports, _report_for(urls[1]))
    export_game_review_sidecars(reports, displays, write=True)
    export_game_review_explanation_sidecars(reports, explanations, write=True)
    return source, reports, displays, explanations


class GameReviewCoverageTests(unittest.TestCase):
    def test_complete_source_union_reports_honest_review_availability(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            value = build_game_review_coverage_index(
                *_fixture(Path(directory))
            )
            mapping = value.to_mapping()

        self.assertEqual(mapping["contract_version"], GAME_REVIEW_COVERAGE_VERSION)
        self.assertEqual(mapping["counts"]["source_games"], 2)
        self.assertEqual(mapping["counts"]["review_available"], 1)
        self.assertEqual(mapping["counts"]["no_selected_report_available"], 1)
        self.assertEqual(mapping["counts"]["selected_moments"], 1)
        self.assertEqual(mapping["entries"][0]["review_status"], "review_available")
        absent = mapping["entries"][1]
        self.assertEqual(absent["screening_status"], "not_established_by_delivery_index")
        self.assertIn("does not mean", absent["status_detail"])
        self.assertFalse(mapping["claim_boundary"]["absent_report_means_mistake_free"])

    def test_missing_companion_is_optional_but_missing_display_is_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, reports, displays, explanations = _fixture(root)
            explanation = next(explanations.iterdir())
            explanation.unlink()
            without_explanation = build_game_review_coverage_index(
                source, reports, displays, explanations
            )
            self.assertEqual(
                without_explanation.entries[0].review_status, "review_available"
            )
            self.assertFalse(
                without_explanation.entries[0].mechanical_explanation_available
            )
            next(displays.iterdir()).unlink()
            without_display = build_game_review_coverage_index(
                source, reports, displays, explanations
            )
            self.assertEqual(
                without_display.entries[0].review_status, "analysis_incomplete"
            )

    def test_foreign_or_conflicting_delivery_file_refuses(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, reports, displays, explanations = _fixture(root)
            display = next(displays.iterdir())
            display.write_bytes(b"{}\n")
            os.chmod(display, 0o600)
            with self.assertRaises(GameReviewCoverageError):
                build_game_review_coverage_index(
                    source, reports, displays, explanations
                )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, reports, displays, explanations = _fixture(root)
            foreign = _report_for("https://www.chess.com/game/live/999")
            _write_report(reports, foreign)
            with self.assertRaises(GameReviewCoverageError):
                build_game_review_coverage_index(
                    source, reports, displays, explanations
                )

    def test_source_order_and_render_are_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = _fixture(root, second_report=True)
            first = build_game_review_coverage_index(*paths)
            for child in paths[1].iterdir():
                os.utime(child, None)
            second = build_game_review_coverage_index(*paths)

        self.assertEqual(first.coverage_id, second.coverage_id)
        self.assertEqual(
            render_game_review_coverage_index_bytes(first),
            render_game_review_coverage_index_bytes(second),
        )
        self.assertEqual(
            [item.source_ordinal for item in first.entries], [1, 2]
        )

    def test_writer_is_private_exact_reuse_and_refuses_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            value = build_game_review_coverage_index(*_fixture(root))
            output = root / "coverage.json"
            self.assertEqual(write_game_review_coverage_index(value, output), "created")
            before = output.stat()
            self.assertEqual(write_game_review_coverage_index(value, output), "reused")
            after = output.stat()
            self.assertEqual(stat.S_IMODE(after.st_mode), 0o600)
            self.assertEqual(
                (before.st_ino, before.st_size, before.st_mtime_ns),
                (after.st_ino, after.st_size, after.st_mtime_ns),
            )
            output.write_bytes(b"{}\n")
            os.chmod(output, 0o600)
            with self.assertRaises(GameReviewCoverageError):
                write_game_review_coverage_index(value, output)


if __name__ == "__main__":
    unittest.main()
