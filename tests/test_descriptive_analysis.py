from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from analysis_integration_support import opening_book_for_moves, tree_snapshot
from probability_lab.analysis_pipeline import run_analysis_pipeline
from probability_lab.chess_classification import replay_uci_positions
from probability_lab.descriptive_analysis import (
    DescriptiveAnalysisBounds,
    DescriptiveAnalysisError,
    ExactRatio,
    ExactWdlLossDistribution,
    MinimumCountDisclosure,
    WdlLossValueCount,
    build_descriptive_report,
)
from probability_lab.move_vocabulary import MoveVocabularyParameters
from probability_lab.move_evidence import MOVE_EVIDENCE_INSERT_GUARD_MIGRATION_ID
from probability_lab.performance import PerformancePosition
from probability_lab.performance_evidence import run_performance_batch
from probability_lab.opening_classification import load_lichess_opening_tsv
from probability_lab.performance_replay import read_persisted_performance_runs
from probability_lab.performance_replay import performance_row_content_hash
from test_performance_evidence import (
    RETRIEVED,
    USERNAME,
    _contract,
    _create_source_store,
    _february_bodies,
)


class _VariedLegalEngine:
    """Exact legal FENs with deterministic WDL and score-kind variation."""

    def __init__(self, contract=None) -> None:
        self._contract = contract or _contract()

    @property
    def contract(self):
        return self._contract

    def analyse_complete_game(self, game):
        positions = replay_uci_positions(game.moves, match_id=game.match_id)
        if game.moves[0] == "f2f3":
            white_wins = (900, 600, 700, 300, 0)
            mate_index = 2
        else:
            white_wins = (500, 700, 400, 500, 800, 700, 600, 1000)
            mate_index = 3
        output = []
        for index, (position, white_win) in enumerate(zip(positions, white_wins, strict=True)):
            terminal = index == len(positions) - 1
            if terminal:
                output.append(
                    PerformancePosition(
                        source_game_id=game.match_id,
                        position_index=index,
                        fen=position.fen,
                        side_to_move=position.side_to_move,
                        score_kind="terminal_mate",
                        centipawns_white=None,
                        mate_for_white=0,
                        wdl_white=(white_win, 0, 1000 - white_win),
                        best_move_uci=None,
                        depth=0,
                        selective_depth=0,
                        nodes=0,
                        pv_uci="",
                        terminal=True,
                    )
                )
                continue
            actual_next = game.moves[index]
            best_move = actual_next if index % 2 == 0 else "a2a3"
            score_kind = "mate" if index == mate_index else "cp"
            output.append(
                PerformancePosition(
                    source_game_id=game.match_id,
                    position_index=index,
                    fen=position.fen,
                    side_to_move=position.side_to_move,
                    score_kind=score_kind,
                    centipawns_white=(None if score_kind == "mate" else white_win - 500),
                    mate_for_white=(3 if score_kind == "mate" else None),
                    wdl_white=(white_win, 0, 1000 - white_win),
                    best_move_uci=best_move,
                    depth=8,
                    selective_depth=10,
                    nodes=self.contract.node_limit,
                    pv_uci=best_move,
                )
            )
        return tuple(output)


def _bounds(**overrides: int) -> DescriptiveAnalysisBounds:
    values = {
        "max_runs": 4,
        "max_games": 10,
        "max_moves": 100,
        "max_positions": 120,
        "max_opening_rows": 100,
        "max_groups": 100,
        "minimum_group_games": 2,
        "minimum_group_moves": 2,
    }
    values.update(overrides)
    return DescriptiveAnalysisBounds(**values)


def _same_label_distinct_position_book(games) -> object:
    rows = []
    for index, game in enumerate(games, start=1):
        moves = game.game.uci_game.moves[:2]
        epd = replay_uci_positions(moves, match_id=f"same-label-{index}")[-1].position_key
        rows.append(("A00", "Shared Label", f"fixture {index}", " ".join(moves), epd))
    text = "eco\tname\tpgn\tuci\tepd\n" + "".join(
        "\t".join(row) + "\n" for row in rows
    )
    raw = text.encode("utf-8")
    return load_lichess_opening_tsv(
        raw,
        corpus_version="same-label-distinct-position-v1",
        expected_sha256=hashlib.sha256(raw).hexdigest(),
    )


def _create_derived_store(
    path: Path,
    *,
    max_games: int = 2,
    ambiguous: bool = False,
    same_label_distinct: bool = False,
):
    json_id, _, _ = _create_source_store(path)
    result = run_performance_batch(
        path,
        username=USERNAME,
        acquisition_id=json_id,
        engine=_VariedLegalEngine(),
        clock=lambda: RETRIEVED,
        max_games=max_games,
    )
    assert result.run_id is not None
    persisted = read_persisted_performance_runs(path, run_ids=(result.run_id,))[0]
    book = (
        _same_label_distinct_position_book(persisted.games)
        if same_label_distinct
        else opening_book_for_moves(
            persisted.games[0].game.uci_game.moves,
            ambiguous=ambiguous,
        )
    )
    vocabulary = MoveVocabularyParameters()
    pipeline = run_analysis_pipeline(
        path,
        run_ids=(result.run_id,),
        opening_book=book,
        move_vocabulary=vocabulary,
        clock=lambda: datetime(2025, 2, 2, tzinfo=timezone.utc),
    )
    assert pipeline.error_games == 0
    return result.run_id, vocabulary.vocabulary_id, book.corpus_id


def _report(path: Path, run_id: str, vocabulary_id: str, corpus_id: str, *, bounds=None):
    return build_descriptive_report(
        path,
        source_run_ids=(run_id,),
        tracked_username=USERNAME.upper(),
        vocabulary_id=vocabulary_id,
        opening_corpus_id=corpus_id,
        bounds=bounds or _bounds(),
    )


def _create_two_engine_store(path: Path, *, distinct_engine: bool = True):
    january_json, _, _ = _create_source_store(path)
    first = run_performance_batch(
        path,
        username=USERNAME,
        acquisition_id=january_json,
        engine=_VariedLegalEngine(),
        clock=lambda: RETRIEVED,
        max_games=1,
    )
    assert first.run_id is not None
    february_json_body, february_pgn_body = _february_bodies()
    march = datetime(2025, 3, 1, tzinfo=timezone.utc)
    february_json, _, _ = _create_source_store(
        path,
        json_body=february_json_body,
        pgn_body=february_pgn_body,
        year=2025,
        month=2,
        retrieved_at_utc=march,
    )
    alternate_contract = (
        replace(_contract(), engine_binary_sha256="b" * 64)
        if distinct_engine
        else _contract()
    )
    second = run_performance_batch(
        path,
        username=USERNAME,
        acquisition_id=february_json,
        engine=_VariedLegalEngine(alternate_contract),
        clock=lambda: march,
        max_games=1,
    )
    assert second.run_id is not None
    persisted = read_persisted_performance_runs(
        path, run_ids=(first.run_id, second.run_id)
    )
    book = opening_book_for_moves(persisted[0].games[0].game.uci_game.moves)
    vocabulary = MoveVocabularyParameters()
    pipeline = run_analysis_pipeline(
        path,
        run_ids=(first.run_id, second.run_id),
        opening_book=book,
        move_vocabulary=vocabulary,
        clock=lambda: datetime(2025, 3, 2, tzinfo=timezone.utc),
    )
    assert pipeline.error_games == 0
    return (
        (first.run_id, second.run_id),
        vocabulary.vocabulary_id,
        book.corpus_id,
    )


class DescriptiveAnalysisTests(unittest.TestCase):
    def test_exact_tracked_perspective_distributions_and_replay_identity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id, vocabulary_id, corpus_id = _create_derived_store(path)
            before = tree_snapshot(Path(directory))
            first = _report(path, run_id, vocabulary_id, corpus_id)
            second = _report(path, run_id, vocabulary_id, corpus_id)
            after = tree_snapshot(Path(directory))

        self.assertEqual(before, after)
        self.assertEqual(first, second)
        self.assertEqual(first.report_id, second.report_id)
        self.assertTrue(first.engine_config_id.startswith("performance-engine-config-v1:"))
        self.assertEqual(
            {first.engine_config_id},
            {item.engine_config_id for item in first.lineage},
        )
        self.assertEqual(USERNAME, first.tracked_username)
        self.assertEqual(2, first.overall.game_count)
        self.assertEqual(5, first.overall.move_count)
        self.assertEqual((0, 0, 2), (
            first.overall.outcomes.wins,
            first.overall.outcomes.draws,
            first.overall.outcomes.losses,
        ))
        severity = {item.category: item for item in first.overall.severity}
        self.assertEqual(3, severity["severe"].count)
        self.assertEqual(ExactRatio(3, 5), severity["severe"].rate)
        self.assertEqual(2, severity["none"].count)
        self.assertIsNotNone(first.overall.wdl_loss)
        assert first.overall.wdl_loss is not None
        self.assertEqual(ExactRatio(200_000, 1), first.overall.wdl_loss.mean_millionths)
        self.assertEqual(ExactRatio(300_000, 1), first.overall.wdl_loss.median_millionths)
        self.assertEqual(400_000, first.overall.wdl_loss.p90_millionths)
        self.assertEqual(
            first.overall.wdl_loss.count,
            sum(item.count for item in first.overall.wdl_loss.histogram),
        )
        self.assertEqual(
            first.overall.wdl_loss.sum_millionths,
            sum(
                item.value_millionths * item.count
                for item in first.overall.wdl_loss.histogram
            ),
        )
        self.assertEqual((1, 4), tuple(item.value for item in first.overall.first_error.ply_counts))
        self.assertEqual((1, 2), tuple(item.value for item in first.overall.first_error.full_move_counts))
        self.assertEqual(2, first.overall.best_move.agreements)
        self.assertEqual(3, first.overall.best_move.disagreements)
        self.assertEqual(ExactRatio(2, 5), first.overall.best_move.agreement_rate)
        self.assertEqual(2, first.overall.missing_values.non_centipawn_transitions)
        self.assertEqual(3, first.overall.missing_values.centipawn_loss_available)
        self.assertEqual(0, first.overall.missing_values.wdl_loss_missing)

    def test_opening_color_time_opponent_and_pre_move_phase_groups(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id, vocabulary_id, corpus_id = _create_derived_store(path)
            report = _report(path, run_id, vocabulary_id, corpus_id)

        game_dimensions = {item.key.dimension for item in report.game_groups}
        self.assertEqual(
            {
                "opening",
                "opponent",
                "color",
                "time_class",
                "time_control",
                "opening_opponent",
                "opening_color",
                "opponent_color_time_class",
            },
            game_dimensions,
        )
        opening_statuses = {
            dict(item.key.values)["opening_status"]
            for item in report.game_groups
            if item.key.dimension == "opening"
        }
        self.assertEqual({"classified", "unknown"}, opening_statuses)
        colors = {
            dict(item.key.values)["color"]
            for item in report.game_groups
            if item.key.dimension == "color"
        }
        self.assertEqual({"white", "black"}, colors)
        time_classes = {
            dict(item.key.values)["time_class"]
            for item in report.game_groups
            if item.key.dimension == "time_class"
        }
        self.assertEqual({"blitz", "rapid"}, time_classes)
        phase_groups = [item for item in report.move_groups if item.key.dimension == "phase"]
        self.assertEqual({"opening"}, {dict(item.key.values)["phase"] for item in phase_groups})
        self.assertEqual(5, sum(item.statistics.move_count for item in phase_groups))
        severe_groups = [
            item
            for item in report.move_groups
            if item.key.dimension == "severe_error_move_number_bucket"
        ]
        self.assertEqual(3, sum(item.statistics.move_count for item in severe_groups))
        self.assertTrue(all(item.contributing_lineage for item in report.game_groups))
        self.assertTrue(all(item.contributing_lineage for item in report.move_groups))
        self.assertTrue(
            any(not item.disclosure.meets_game_minimum for item in report.game_groups)
        )

    def test_opportunity_denominators_do_not_invent_zero_rates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id, vocabulary_id, corpus_id = _create_derived_store(path)
            report = _report(path, run_id, vocabulary_id, corpus_id)

        facts = {item.fact_kind: item for item in report.overall.opportunities}
        self.assertEqual((1, 0, 1), (
            facts["advantage_conversion"].eligible,
            facts["advantage_conversion"].successes,
            facts["advantage_conversion"].failures,
        ))
        self.assertEqual(ExactRatio(0, 1), facts["advantage_conversion"].success_rate)
        self.assertEqual(1, facts["recovery"].eligible)
        self.assertEqual(1, facts["recovery"].failures)
        self.assertEqual(0, facts["punishment"].eligible)
        self.assertIsNone(facts["punishment"].success_rate)
        self.assertEqual(2, facts["punishment"].not_applicable)

    def test_ambiguous_opening_stays_ambiguous_without_fake_label(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id, vocabulary_id, corpus_id = _create_derived_store(
                path, max_games=1, ambiguous=True
            )
            report = _report(path, run_id, vocabulary_id, corpus_id)

        opening = next(
            item for item in report.game_groups if item.key.dimension == "opening"
        )
        values = dict(opening.key.values)
        self.assertEqual("ambiguous", values["opening_status"])
        self.assertEqual("", values["opening_eco"])
        self.assertEqual("", values["opening_name"])
        self.assertTrue(values["opening_selected_position_id"])
        self.assertNotEqual("[]", values["opening_matched_record_ids_json"])

    def test_same_opening_label_at_distinct_terminal_positions_does_not_collapse(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id, vocabulary_id, corpus_id = _create_derived_store(
                path, same_label_distinct=True
            )
            report = _report(path, run_id, vocabulary_id, corpus_id)

        groups = [item for item in report.game_groups if item.key.dimension == "opening"]
        self.assertEqual(2, len(groups))
        keys = [dict(item.key.values) for item in groups]
        self.assertEqual({"A00"}, {item["opening_eco"] for item in keys})
        self.assertEqual({"Shared Label"}, {item["opening_name"] for item in keys})
        self.assertEqual(
            2,
            len({item["opening_selected_position_id"] for item in keys}),
        )
        self.assertEqual(
            2,
            len({item["opening_matched_record_ids_json"] for item in keys}),
        )

    def test_duplicate_selection_missing_exact_layer_and_resource_bounds_fail(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id, vocabulary_id, corpus_id = _create_derived_store(path)
            with self.assertRaisesRegex(DescriptiveAnalysisError, "duplicates"):
                build_descriptive_report(
                    path,
                    source_run_ids=(run_id, run_id),
                    tracked_username=USERNAME,
                    vocabulary_id=vocabulary_id,
                    opening_corpus_id=corpus_id,
                    bounds=_bounds(),
                )
            with self.assertRaisesRegex(DescriptiveAnalysisError, "move evidence"):
                _report(path, run_id, "move-vocabulary-v1:" + "f" * 64, corpus_id)
            with self.assertRaisesRegex(DescriptiveAnalysisError, "games exceed"):
                _report(
                    path,
                    run_id,
                    vocabulary_id,
                    corpus_id,
                    bounds=_bounds(max_games=1, minimum_group_games=1),
                )
            with self.assertRaisesRegex(DescriptiveAnalysisError, "hard bound"):
                _report(
                    path,
                    run_id,
                    vocabulary_id,
                    corpus_id,
                    bounds=_bounds(max_moves=10, minimum_group_moves=1),
                )

    def test_tampered_selected_child_row_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id, vocabulary_id, corpus_id = _create_derived_store(path)
            with closing(sqlite3.connect(path)) as connection:
                connection.execute("DROP TRIGGER move_raw_facts_v1_append_only_update")
                connection.execute(
                    "UPDATE move_raw_facts_v1 SET player_username = 'tampered' WHERE ply = 1"
                )
                connection.commit()
            with self.assertRaises(DescriptiveAnalysisError):
                _report(path, run_id, vocabulary_id, corpus_id)

    def test_rehashed_performance_position_still_fails_full_digest_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id, vocabulary_id, corpus_id = _create_derived_store(path)
            with closing(sqlite3.connect(path)) as connection:
                connection.row_factory = sqlite3.Row
                connection.execute(
                    "DROP TRIGGER performance_positions_v1_append_only_update"
                )
                target = connection.execute(
                    "SELECT run_id, source_game_id, position_index FROM performance_positions_v1 ORDER BY run_id, source_game_id, position_index LIMIT 1"
                ).fetchone()
                connection.execute(
                    "UPDATE performance_positions_v1 SET nodes = nodes + 1 WHERE run_id = ? AND source_game_id = ? AND position_index = ?",
                    (target["run_id"], target["source_game_id"], target["position_index"]),
                )
                row = connection.execute(
                    "SELECT * FROM performance_positions_v1 WHERE run_id = ? AND source_game_id = ? AND position_index = ?",
                    (target["run_id"], target["source_game_id"], target["position_index"]),
                ).fetchone()
                values = {key: row[key] for key in row.keys() if key != "content_hash"}
                connection.execute(
                    "UPDATE performance_positions_v1 SET content_hash = ? WHERE run_id = ? AND source_game_id = ? AND position_index = ?",
                    (
                        performance_row_content_hash(values),
                        target["run_id"],
                        target["source_game_id"],
                        target["position_index"],
                    ),
                )
                connection.commit()
            with self.assertRaises(DescriptiveAnalysisError):
                _report(path, run_id, vocabulary_id, corpus_id)

    def test_missing_performance_completion_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id, vocabulary_id, corpus_id = _create_derived_store(path)
            with closing(sqlite3.connect(path)) as connection:
                connection.execute(
                    "DROP TRIGGER performance_completed_games_v1_append_only_delete"
                )
                connection.execute(
                    "DELETE FROM performance_completed_games_v1 WHERE run_id = ?",
                    (run_id,),
                )
                connection.commit()
            with self.assertRaisesRegex(DescriptiveAnalysisError, "completion"):
                _report(path, run_id, vocabulary_id, corpus_id)

    def test_multiple_engine_configs_cannot_share_one_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_ids, vocabulary_id, corpus_id = _create_two_engine_store(path)
            with self.assertRaisesRegex(DescriptiveAnalysisError, "one engine"):
                build_descriptive_report(
                    path,
                    source_run_ids=run_ids,
                    tracked_username=USERNAME,
                    vocabulary_id=vocabulary_id,
                    opening_corpus_id=corpus_id,
                    bounds=_bounds(max_positions=200, max_moves=200),
                )

    def test_public_dtos_reject_mutable_or_incoherent_nested_values(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id, vocabulary_id, corpus_id = _create_derived_store(path)
            report = _report(path, run_id, vocabulary_id, corpus_id)

        with self.assertRaises(DescriptiveAnalysisError):
            replace(report, source_run_ids=list(report.source_run_ids))
        with self.assertRaises(DescriptiveAnalysisError):
            replace(report, definitions=list(report.definitions))
        with self.assertRaises(DescriptiveAnalysisError):
            replace(report, lineage=list(report.lineage))
        with self.assertRaises(DescriptiveAnalysisError):
            replace(report, game_groups=list(report.game_groups))
        with self.assertRaises(DescriptiveAnalysisError):
            replace(report, move_groups=list(report.move_groups))
        with self.assertRaises(DescriptiveAnalysisError):
            replace(report, tracked_username=report.tracked_username.upper())
        with self.assertRaises(DescriptiveAnalysisError):
            replace(report, game_groups=report.game_groups[:-1])
        with self.assertRaises(DescriptiveAnalysisError):
            replace(report.overall, severity=list(report.overall.severity))
        with self.assertRaises(DescriptiveAnalysisError):
            replace(report.overall, opportunities=list(report.overall.opportunities))
        with self.assertRaises(DescriptiveAnalysisError):
            replace(
                report.overall.first_error,
                ply_counts=list(report.overall.first_error.ply_counts),
            )
        with self.assertRaises(DescriptiveAnalysisError):
            replace(report.game_groups[0].key, values=list(report.game_groups[0].key.values))
        with self.assertRaises(DescriptiveAnalysisError):
            replace(
                report.game_groups[0],
                contributing_lineage=list(report.game_groups[0].contributing_lineage),
            )
        changed_group = replace(
            report.game_groups[0],
            disclosure=replace(
                report.game_groups[0].disclosure,
                required_games=1,
                meets_game_minimum=True,
            ),
        )
        with self.assertRaises(DescriptiveAnalysisError):
            replace(report, game_groups=(changed_group, *report.game_groups[1:]))
        with self.assertRaises(DescriptiveAnalysisError):
            MinimumCountDisclosure(
                observed_games=1,
                required_games=2,
                meets_game_minimum=True,
                observed_moves=1,
                required_moves=2,
                meets_move_minimum=False,
            )
        with self.assertRaises(DescriptiveAnalysisError):
            replace(report.lineage[0], engine_config_id="performance-engine-config-v1:" + "z" * 64)
        distribution = report.overall.wdl_loss
        assert distribution is not None
        with self.assertRaisesRegex(DescriptiveAnalysisError, "median"):
            replace(distribution, median_millionths=ExactRatio(0, 1))
        with self.assertRaisesRegex(DescriptiveAnalysisError, "p90"):
            replace(distribution, p90_millionths=0)
        with self.assertRaisesRegex(DescriptiveAnalysisError, "immutable tuple"):
            replace(distribution, histogram=list(distribution.histogram))
        duplicate_key = replace(
            report.lineage[1],
            source_run_id=report.lineage[0].source_run_id,
            source_game_id=report.lineage[0].source_game_id,
        )
        with self.assertRaisesRegex(DescriptiveAnalysisError, "run/game key"):
            replace(report, lineage=(report.lineage[0], duplicate_key))

    def test_exact_distribution_and_report_bounds_cannot_be_forged(self) -> None:
        exact = ExactWdlLossDistribution(
            count=4,
            sum_millionths=1_000_000,
            mean_millionths=ExactRatio(250_000, 1),
            median_millionths=ExactRatio(250_000, 1),
            p90_millionths=500_000,
            histogram=(
                WdlLossValueCount(0, 1),
                WdlLossValueCount(100_000, 1),
                WdlLossValueCount(400_000, 1),
                WdlLossValueCount(500_000, 1),
            ),
        )
        with self.assertRaisesRegex(DescriptiveAnalysisError, "median"):
            replace(exact, median_millionths=ExactRatio(1, 1))
        with self.assertRaisesRegex(DescriptiveAnalysisError, "p90"):
            replace(exact, p90_millionths=400_000)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id, vocabulary_id, corpus_id = _create_derived_store(path)
            report = _report(path, run_id, vocabulary_id, corpus_id)

        undersized = (
            replace(
                report.bounds,
                max_games=report.selected_counts.games - 1,
                minimum_group_games=1,
            ),
            replace(
                report.bounds,
                max_moves=report.selected_counts.moves - 1,
                minimum_group_moves=1,
            ),
            replace(
                report.bounds,
                max_positions=report.selected_counts.positions - 1,
            ),
            replace(
                report.bounds,
                max_groups=report.selected_counts.groups - 1,
            ),
        )
        for bound in undersized:
            with self.assertRaisesRegex(DescriptiveAnalysisError, "embedded bound"):
                replace(report, bounds=bound)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_ids, vocabulary_id, corpus_id = _create_two_engine_store(
                path, distinct_engine=False
            )
            two_run_report = build_descriptive_report(
                path,
                source_run_ids=run_ids,
                tracked_username=USERNAME,
                vocabulary_id=vocabulary_id,
                opening_corpus_id=corpus_id,
                bounds=_bounds(max_runs=2, max_moves=200, max_positions=200),
            )
        with self.assertRaisesRegex(DescriptiveAnalysisError, "selected runs"):
            replace(two_run_report, bounds=replace(two_run_report.bounds, max_runs=1))

    def test_symlink_and_oversized_or_overlong_moves_fail_before_row_decode(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "lab.sqlite3"
            run_id, vocabulary_id, corpus_id = _create_derived_store(path)
            link = root / "linked.sqlite3"
            link.symlink_to(path)
            with self.assertRaisesRegex(DescriptiveAnalysisError, "direct regular"):
                _report(link, run_id, vocabulary_id, corpus_id)

        for mode in ("oversized_text", "too_many_plies"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "lab.sqlite3"
                run_id, vocabulary_id, corpus_id = _create_derived_store(path)
                with closing(sqlite3.connect(path)) as connection:
                    connection.execute(
                        "DROP TRIGGER game_classification_evidence_sets_v1_append_only_update"
                    )
                    value = (
                        "[\"a2a3\"]" + " " * 70_000
                        if mode == "oversized_text"
                        else json.dumps(["a2a3"] * 701, separators=(",", ":"))
                    )
                    connection.execute(
                        "UPDATE game_classification_evidence_sets_v1 SET moves_json = ?",
                        (value,),
                    )
                    connection.commit()
                expected = "text-cell" if mode == "oversized_text" else "ply count"
                with self.assertRaisesRegex(DescriptiveAnalysisError, expected):
                    _report(path, run_id, vocabulary_id, corpus_id)

    def test_v1_only_ledger_is_rejected_even_if_guard_trigger_still_exists(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id, vocabulary_id, corpus_id = _create_derived_store(path)
            with closing(sqlite3.connect(path)) as connection:
                connection.execute(
                    "DELETE FROM schema_migrations WHERE migration_id = ?",
                    (MOVE_EVIDENCE_INSERT_GUARD_MIGRATION_ID,),
                )
                connection.commit()
            with self.assertRaisesRegex(DescriptiveAnalysisError, "v1 and v2"):
                _report(path, run_id, vocabulary_id, corpus_id)

    def test_grouping_metadata_must_still_match_source_game_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id, vocabulary_id, corpus_id = _create_derived_store(path)
            with closing(sqlite3.connect(path)) as connection:
                connection.row_factory = sqlite3.Row
                connection.execute("DROP TRIGGER performance_games_v1_append_only_update")
                target = connection.execute(
                    "SELECT run_id, source_game_id FROM performance_games_v1 ORDER BY source_game_id LIMIT 1"
                ).fetchone()
                connection.execute(
                    "UPDATE performance_games_v1 SET time_control = 'tampered' WHERE run_id = ? AND source_game_id = ?",
                    (target["run_id"], target["source_game_id"]),
                )
                row = connection.execute(
                    "SELECT * FROM performance_games_v1 WHERE run_id = ? AND source_game_id = ?",
                    (target["run_id"], target["source_game_id"]),
                ).fetchone()
                values = {key: row[key] for key in row.keys() if key != "content_hash"}
                connection.execute(
                    "UPDATE performance_games_v1 SET content_hash = ? WHERE run_id = ? AND source_game_id = ?",
                    (
                        performance_row_content_hash(values),
                        target["run_id"],
                        target["source_game_id"],
                    ),
                )
                connection.commit()
            with self.assertRaises(DescriptiveAnalysisError):
                _report(path, run_id, vocabulary_id, corpus_id)

    def test_bounds_validate_before_database_access(self) -> None:
        with self.assertRaisesRegex(DescriptiveAnalysisError, "max_games"):
            DescriptiveAnalysisBounds(
                max_runs=1,
                max_games=0,
                max_moves=1,
                max_positions=1,
                max_opening_rows=1,
                max_groups=1,
            )


if __name__ == "__main__":
    unittest.main()
