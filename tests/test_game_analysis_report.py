from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import fields, replace
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

from analysis_integration_support import (
    create_legal_performance_run,
    opening_book_for_moves,
)
from probability_lab.cli import main
from probability_lab.classification_evidence import (
    derive_game_classification_evidence,
)
from probability_lab.clock_evidence import (
    ClockEvidenceBatch,
    build_clock_evidence_batch,
    load_clock_evidence_batch,
)
from probability_lab.game_analysis_report import (
    GameAnalysisReport,
    GameAnalysisReportError,
    GameAnalysisReportPolicy,
    build_game_analysis_report,
    render_game_analysis_report_json,
    validate_game_analysis_report_bytes,
    write_game_analysis_report,
)
from probability_lab.move_vocabulary import MoveSeverity, derive_move_game_evidence
from probability_lab.performance import derive_performance_game
from probability_lab.performance_replay import read_persisted_performance_runs


def _clock_pgn(source_game, *, slow_first: bool = False) -> bytes:
    first = "0:02:40" if slow_first else "0:02:59"
    return (
        '[Event "Report Fixture"]\n'
        '[Site "Chess.com"]\n'
        '[Date "2025.01.01"]\n'
        '[Round "1"]\n'
        f'[White "{source_game.white_username}"]\n'
        f'[Black "{source_game.black_username}"]\n'
        f'[Result "{source_game.result}"]\n'
        f'[Link "{source_game.canonical_game_url}"]\n'
        f'[TimeControl "{source_game.time_control}"]\n\n'
        f"1. f3 {{[%clk {first}]}} e5 {{[%clk 0:03:01]}} "
        "2. g4 {[%clk 0:02:50]} Qh4# {[%clk 0:02:55]} "
        f"{source_game.result}\n"
    ).encode("utf-8")


def _inputs(path: Path, *, slow_first: bool = False):
    run_id, _ = create_legal_performance_run(path)
    persisted = read_persisted_performance_runs(path, run_ids=(run_id,))[0]
    original = persisted.games[0]
    mainline = original.game.uci_game.moves
    best_lines = (
        ("e2e4", "e2e4 e7e5", (700, 200, 100), 50),
        ("e7e5", "e7e5 g2g4", (500, 200, 300), 0),
        ("g2g4", "g2g4 d8h4", (600, 200, 200), 20),
        ("d8h4", "d8h4 g1h3", (200, 100, 700), -200),
        ("a2a3", "a2a3", (0, 0, 1000), -10_000),
    )
    positions = tuple(
        replace(
            item,
            score_kind="cp",
            centipawns_white=best_lines[index][3],
            mate_for_white=None,
            wdl_white=best_lines[index][2],
            best_move_uci=best_lines[index][0],
            pv_uci=best_lines[index][1],
            terminal=False,
        )
        for index, item in enumerate(original.positions)
    )
    analysis = derive_performance_game(
        original.game,
        positions,
        thresholds=persisted.engine.wdl_loss_thresholds,
        winning_expectation_millionths=(
            persisted.engine.winning_expectation_millionths
        ),
    )
    move = derive_move_game_evidence(
        analysis,
        source_run_id=run_id,
        engine_contract=persisted.engine,
        derived_at_utc=persisted.recorded_at_utc,
    )
    classified = derive_game_classification_evidence(
        analysis,
        source_run_id=run_id,
        engine_contract=persisted.engine,
        book=opening_book_for_moves(mainline),
        derived_at_utc=persisted.recorded_at_utc,
    )
    batch = build_clock_evidence_batch(
        _clock_pgn(original.game, slow_first=slow_first),
        source_id="portable-report-fixture",
    )
    return persisted, original.game, move, classified, batch


def _report(path: Path, *, slow_first: bool = False):
    persisted, source, move, classified, batch = _inputs(
        path, slow_first=slow_first
    )
    return build_game_analysis_report(
        source,
        move,
        classified,
        engine_contract=persisted.engine,
        clock_batch=batch,
    )


class GameAnalysisReportTests(unittest.TestCase):
    def test_exact_join_produces_useful_bounded_postgame_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            report = _report(Path(directory) / "lab.sqlite3")
        mapping = report.to_mapping()
        self.assertTrue(mapping["report_id"].startswith("chess-game-analysis-report-v1:"))
        self.assertEqual(4, len(mapping["moves"]))
        self.assertEqual("f3", mapping["moves"][0]["san"])
        self.assertEqual(3_000, mapping["moves"][0]["clock"]["elapsed_move_ms"])
        self.assertEqual("A00", mapping["opening"]["eco"])
        self.assertEqual(
            "observed_checkmate",
            mapping["outcome_path_audit"]["termination_observation"]["status"],
        )
        self.assertEqual(
            "mechanical_board",
            mapping["outcome_path_audit"]["termination_observation"]["authority"],
        )
        self.assertFalse(mapping["outcome_path_audit"]["causal_explanation_available"])
        self.assertFalse(mapping["claim_boundary"]["source_store_origin_authenticated"])
        self.assertFalse(mapping["claim_boundary"]["outcome_used_for_critical_ranking"])
        self.assertEqual("untrusted_pgn_header", mapping["claim_boundary"]["clock_link_claim_trust_state"])
        self.assertEqual(
            mapping["report_id"],
            json.loads(render_game_analysis_report_json(report))["report_id"],
        )
        rendered = render_game_analysis_report_json(report)
        self.assertIs(
            report,
            validate_game_analysis_report_bytes(rendered, replayed=report),
        )
        with self.assertRaisesRegex(GameAnalysisReportError, "canonical"):
            validate_game_analysis_report_bytes(
                rendered.replace(b'"rated":true', b'"rated":false', 1),
                replayed=report,
            )

    def test_critical_selection_is_independent_of_clock_values(self) -> None:
        with tempfile.TemporaryDirectory() as first_dir, tempfile.TemporaryDirectory() as second_dir:
            first = _report(Path(first_dir) / "lab.sqlite3", slow_first=False)
            second = _report(Path(second_dir) / "lab.sqlite3", slow_first=True)
        first_mapping = first.to_mapping()
        second_mapping = second.to_mapping()
        first_selected = first_mapping["critical_moment_selection"]["selected_moments"]
        second_selected = second_mapping["critical_moment_selection"]["selected_moments"]
        self.assertEqual(
            [item["ply"] for item in first_selected],
            [item["ply"] for item in second_selected],
        )
        self.assertNotEqual(first_mapping["report_id"], second_mapping["report_id"])
        self.assertTrue(first_mapping["critical_moment_selection"]["timing_and_result_excluded_from_rank"])

    def test_policy_changes_selection_and_is_content_addressed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            persisted, source, move, classified, batch = _inputs(
                Path(directory) / "lab.sqlite3"
            )
        severe = build_game_analysis_report(
            source,
            move,
            classified,
            engine_contract=persisted.engine,
            clock_batch=batch,
            policy=GameAnalysisReportPolicy(
                minimum_critical_severity=MoveSeverity.SEVERE,
                maximum_critical_moments=1,
            ),
        )
        mapping = severe.to_mapping()
        self.assertEqual(1, mapping["critical_moment_selection"]["selected_count"])
        self.assertTrue(mapping["critical_moment_selection"]["truncated"])
        self.assertEqual(1, mapping["critical_moment_selection"]["selected_moments"][0]["ply"])

    def test_clock_link_and_neutral_mainline_are_both_required(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            persisted, source, move, classified, _ = _inputs(
                Path(directory) / "lab.sqlite3"
            )
        missing_link = _clock_pgn(source).replace(
            f'[Link "{source.canonical_game_url}"]\n'.encode(), b""
        )
        with self.assertRaisesRegex(GameAnalysisReportError, "Link claim"):
            build_game_analysis_report(
                source,
                move,
                classified,
                engine_contract=persisted.engine,
                clock_batch=build_clock_evidence_batch(missing_link),
            )
        wrong_move = (
            _clock_pgn(source)
            .replace(b"1. f3", b"1. e3")
            .replace(b"2. g4", b"2. Nf3")
            .replace(b"Qh4#", b"Nc6")
        )
        with self.assertRaises(GameAnalysisReportError):
            build_game_analysis_report(
                source,
                move,
                classified,
                engine_contract=persisted.engine,
                clock_batch=build_clock_evidence_batch(wrong_move),
            )

    def test_relocation_is_private_and_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            persisted, source, move, classified, _ = _inputs(root / "lab.sqlite3")
            raw = _clock_pgn(source)
            first_path = root / "one.pgn"
            second_path = root / "relocated.pgn"
            first_path.write_bytes(raw)
            second_path.write_bytes(raw)
            first = build_game_analysis_report(
                source,
                move,
                classified,
                engine_contract=persisted.engine,
                clock_batch=load_clock_evidence_batch(first_path),
            )
            second = build_game_analysis_report(
                source,
                move,
                classified,
                engine_contract=persisted.engine,
                clock_batch=load_clock_evidence_batch(second_path),
            )
            encoded = render_game_analysis_report_json(first)
        self.assertEqual(first.report_id, second.report_id)
        self.assertNotIn(str(first_path).encode(), encoded)
        self.assertNotIn(str(second_path).encode(), encoded)

    def test_replace_object_new_and_private_link_claim_forgery_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            report = _report(Path(directory) / "lab.sqlite3")
        with self.assertRaises(GameAnalysisReportError):
            replace(
                report,
                source_game=replace(
                    report.source_game,
                    canonical_game_url="https://www.chess.com/game/live/999999999",
                ),
            )

        blank = object.__new__(GameAnalysisReport)
        for item in fields(GameAnalysisReport):
            object.__setattr__(blank, item.name, getattr(report, item.name))
        object.__setattr__(blank, "clock_batch", object.__new__(ClockEvidenceBatch))
        with self.assertRaises(GameAnalysisReportError):
            blank.to_mapping()

        forged_batch = replace(report.clock_batch, _source_link_claims=())
        with self.assertRaises(GameAnalysisReportError):
            replace(report, clock_batch=forged_batch)

    def test_writer_is_mode_0600_exact_and_no_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            report = _report(root / "lab.sqlite3")
            output = root / "report.json"
            expected = render_game_analysis_report_json(report)
            byte_count, digest = write_game_analysis_report(output, report)
            self.assertEqual(len(expected), byte_count)
            self.assertEqual(hashlib.sha256(expected).hexdigest(), digest)
            self.assertEqual(expected, output.read_bytes())
            self.assertEqual(0o600, stat.S_IMODE(output.stat().st_mode))
            with self.assertRaisesRegex(GameAnalysisReportError, "already exists"):
                write_game_analysis_report(output, report)

    def test_writer_rejects_relative_symlink_parent_and_small_render_bound(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            report = _report(root / "lab.sqlite3")
            with self.assertRaises(GameAnalysisReportError):
                write_game_analysis_report(Path("relative.json"), report)
            direct = root / "direct"
            direct.mkdir()
            linked = root / "linked"
            linked.symlink_to(direct, target_is_directory=True)
            with self.assertRaisesRegex(GameAnalysisReportError, "direct"):
                write_game_analysis_report(linked / "report.json", report)
            with self.assertRaisesRegex(GameAnalysisReportError, "output cap"):
                render_game_analysis_report_json(report, maximum_bytes=1)

    def test_writer_detects_parent_rebind_and_preserves_unowned_staging_poison(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            parent = root / "parent"
            parent.mkdir()
            report = _report(root / "lab.sqlite3")
            output = parent / "report.json"
            moved = root / "moved-parent"
            real_link = os.link

            def rebind_after_link(*args, **kwargs):
                real_link(*args, **kwargs)
                parent.rename(moved)
                parent.mkdir()

            with patch(
                "probability_lab.game_analysis_report.os.link",
                side_effect=rebind_after_link,
            ):
                with self.assertRaises(GameAnalysisReportError):
                    write_game_analysis_report(output, report)
            self.assertFalse(output.exists())
            self.assertFalse((moved / output.name).exists())

            poison_name = f".{output.name}.{'a' * 32}.tmp"
            poison = parent / poison_name
            poison.write_text("unowned")
            with patch(
                "probability_lab.game_analysis_report.secrets.token_hex",
                return_value="a" * 32,
            ):
                with self.assertRaisesRegex(GameAnalysisReportError, "allocate"):
                    write_game_analysis_report(output, report)
            self.assertEqual("unowned", poison.read_text())
            self.assertFalse(output.exists())

    def test_cli_dry_run_is_zero_write_and_explicit_write_publishes_only_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            persisted, source, _, _, _ = _inputs(root / "lab.sqlite3")
            clock_path = root / "clock.pgn"
            clock_path.write_bytes(_clock_pgn(source))
            output = root / "report.json"
            before = (
                hashlib.sha256((root / "lab.sqlite3").read_bytes()).hexdigest(),
                (root / "lab.sqlite3").stat().st_size,
                (root / "lab.sqlite3").stat().st_mtime_ns,
            )
            stdout = io.StringIO()
            stderr = io.StringIO()
            argv = [
                "report-chess-game",
                "--store",
                str(root / "lab.sqlite3"),
                "--run-id",
                persisted.run_id,
                "--game-id",
                source.source_game_id,
                "--clock-pgn",
                str(clock_path),
                "--output",
                str(output),
            ]
            fixture_book = opening_book_for_moves(source.uci_game.moves)
            with patch(
                "probability_lab.cli.load_bundled_lichess_openings",
                return_value=fixture_book,
            ), redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(argv)
            self.assertEqual(0, code, stderr.getvalue())
            payload = json.loads(stdout.getvalue())
            self.assertEqual("dry-run-read-only-game-analysis-report", payload["mode"])
            self.assertFalse(payload["output_created"])
            self.assertTrue(payload["would_create_output"])
            self.assertFalse(output.exists())
            self.assertEqual(
                before,
                (
                    hashlib.sha256((root / "lab.sqlite3").read_bytes()).hexdigest(),
                    (root / "lab.sqlite3").stat().st_size,
                    (root / "lab.sqlite3").stat().st_mtime_ns,
                ),
            )

            stdout = io.StringIO()
            with patch(
                "probability_lab.cli.load_bundled_lichess_openings",
                return_value=fixture_book,
            ), redirect_stdout(stdout), redirect_stderr(stderr):
                code = main([*argv, "--write"])
            self.assertEqual(0, code, stderr.getvalue())
            written = json.loads(stdout.getvalue())
            self.assertTrue(written["output_created"])
            self.assertEqual(0o600, stat.S_IMODE(output.stat().st_mode))
            self.assertEqual(written["report_id"], json.loads(output.read_bytes())["report_id"])


if __name__ == "__main__":
    unittest.main()
