from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from probability_lab import board_structure_exposure as board
from probability_lab import board_structure_operational_reference as reference
from probability_lab import performance
from probability_lab.board_structure_operational_acquisition_handoff import (
    plan_board_structure_operational_acquisition_handoff,
)
from probability_lab.canonical import semantic_id
from test_board_structure_operational_acquisition_handoff import _source_plan


RETRIEVED = datetime(2026, 8, 25, 12, tzinfo=timezone.utc)
READY = datetime(2026, 8, 25, 13, tzinfo=timezone.utc)


def _handoff():
    return plan_board_structure_operational_acquisition_handoff(_source_plan())


def _id(prefix: str, value: str) -> str:
    return semantic_id(prefix, {"value": value})


def _projection(player_id: str, key: str, game_count: int) -> board.SourceBundleProjection:
    return board.SourceBundleProjection(
        cohort_player_id=player_id,
        source_year=2026,
        source_month=8,
        source_bundle_id=_id("chesscom-month-bundle-v2", f"bundle-{key}"),
        json_acquisition_id=_id("source-observation-v2", f"json-{key}"),
        pgn_acquisition_id=_id("source-observation-v2", f"pgn-{key}"),
        json_content_sha256=hashlib_value("1", key),
        pgn_content_sha256=hashlib_value("2", key),
        json_retrieved_at_utc=RETRIEVED,
        pgn_retrieved_at_utc=RETRIEVED,
        source_contract_id=_id(
            "chesscom-performance-bundle-contract-v1", f"contract-{key}"
        ),
        json_parser_version="json-parser",
        pgn_parser_version="pgn-parser",
        trust_contract_version="trust-contract",
        assessor_version="assessor",
        source_classifier_version="chesscom-pubapi-response-v1",
        source_replay_strategy="exact-test-replay",
        source_scope="exact-player-month",
        admitted_standard_game_count=game_count,
        adapter_exclusion_count=0,
        quarantined_source_game_count=0,
    )


def hashlib_value(prefix: str, key: str) -> str:
    import hashlib

    return hashlib.sha256(f"{prefix}:{key}".encode()).hexdigest()


def _game(
    projection: board.SourceBundleProjection,
    *,
    source_game_id: str,
    white: str,
    black: str,
    result: str = "1-0",
    rated: bool = True,
    time_class: str = "blitz",
    time_control: str = "180",
    day: int = 1,
) -> performance.ValidatedPerformanceGame:
    start = datetime(2026, 8, day, 12, tzinfo=timezone.utc)
    player_id = projection.cohort_player_id
    return performance.ValidatedPerformanceGame(
        source_game_id=source_game_id,
        bundle_id=projection.source_bundle_id,
        json_acquisition_id=projection.json_acquisition_id,
        pgn_acquisition_id=projection.pgn_acquisition_id,
        json_parser_version=projection.json_parser_version,
        pgn_parser_version=projection.pgn_parser_version,
        username=player_id,
        canonical_game_url=f"https://www.chess.com/game/live/{source_game_id}",
        start_time_utc=start,
        end_time_utc=start + timedelta(minutes=5),
        json_source_retrieved_at_utc=RETRIEVED,
        pgn_source_retrieved_at_utc=RETRIEVED,
        start_time_source="pgn_utc_date_time",
        rated=rated,
        rules="chess",
        time_class=time_class,
        time_control=time_control,
        white_username=white,
        white_rating_postgame_observed=1500,
        black_username=black,
        black_rating_postgame_observed=1500,
        result=result,
        player_color="white" if player_id == white else "black",
        uci_game=performance.UciGame(
            match_id=source_game_id,
            white_competitor_id=white,
            black_competitor_id=black,
            moves=("e2e4", "e7e5", "g1f3", "b8c6"),
        ),
    )


def _loaded(unit, games, *, key: str | None = None):
    projection = _projection(
        unit.source_unit.player_id,
        key or unit.source_unit.player_id,
        len(games),
    )
    rebound = tuple(
        replace(
            game,
            bundle_id=projection.source_bundle_id,
            json_acquisition_id=projection.json_acquisition_id,
            pgn_acquisition_id=projection.pgn_acquisition_id,
            json_parser_version=projection.json_parser_version,
            pgn_parser_version=projection.pgn_parser_version,
            username=unit.source_unit.player_id,
            player_color=(
                "white"
                if unit.source_unit.player_id == game.white_username
                else "black"
            ),
        )
        for game in games
    )
    return reference._LoadedUnit(
        unit=unit,
        projection=projection,
        games=rebound,
        adapter_exclusion_count=0,
        quarantined_source_game_count=0,
    )


def _base_game(unit, source_game_id="game-1", *, result="1-0", day=1):
    projection = _projection(unit.source_unit.player_id, "seed", 1)
    opponent = "omega" if unit.source_unit.player_id != "omega" else "alpha"
    return _game(
        projection,
        source_game_id=source_game_id,
        white=unit.source_unit.player_id,
        black=opponent,
        result=result,
        day=day,
    )


def _summary(handoff, loaded):
    return reference._finalize_reference(
        reference._derive_reference(handoff, loaded),
        READY,
    )


class BoardStructureOperationalReferenceTests(unittest.TestCase):
    def test_partial_corpus_conserves_games_vectors_measurements_and_na(self) -> None:
        handoff = _handoff()
        value = _summary(
            handoff,
            (_loaded(handoff.units[0], (_base_game(handoff.units[0]),)),),
        )
        coverage = value.coverage
        self.assertEqual((2, 1, 1, 1, 2, 78), (
            coverage.planned_unit_count,
            coverage.completed_unit_count,
            coverage.pending_unit_count,
            coverage.exact_3plus0_unique_game_count,
            coverage.player_game_count,
            coverage.measurement_count,
        ))
        self.assertEqual(["completed", "pending"], [item.status for item in value.units])
        metrics = value.statistics.global_statistics.metrics
        self.assertTrue(any(item.not_applicable_player_game_count for item in metrics))
        self.assertTrue(all(
            item.observed_player_game_count + item.not_applicable_player_game_count == 2
            for item in metrics
        ))

    def test_duplicate_acquisitions_become_one_game_with_two_lineages(self) -> None:
        handoff = _handoff()
        alpha, beta = handoff.units
        first_projection = _projection("alpha", "seed-alpha", 1)
        first = _game(
            first_projection,
            source_game_id="game-2",
            white="alpha",
            black="beta",
        )
        second_projection = _projection("beta", "seed-beta", 1)
        second = _game(
            second_projection,
            source_game_id="game-2",
            white="alpha",
            black="beta",
        )
        value = _summary(
            handoff,
            (
                _loaded(alpha, (first,), key="alpha-lineage"),
                _loaded(beta, (second,), key="beta-lineage"),
            ),
        )
        self.assertEqual((2, 1, 1, 2), (
            value.coverage.exact_3plus0_lineage_count,
            value.coverage.exact_3plus0_unique_game_count,
            value.coverage.exact_3plus0_duplicate_lineage_count,
            value.coverage.player_game_count,
        ))
        self.assertEqual(2, value.coverage.confirmed_known_overlap_unit_occurrence_count)

    def test_conflicting_duplicate_result_refuses(self) -> None:
        handoff = _handoff()
        alpha, beta = handoff.units
        first_projection = _projection("alpha", "seed-alpha", 1)
        first = _game(
            first_projection,
            source_game_id="game-2",
            white="alpha",
            black="beta",
            result="1-0",
        )
        second_projection = _projection("beta", "seed-beta", 1)
        second = _game(
            second_projection,
            source_game_id="game-2",
            white="alpha",
            black="beta",
            result="0-1",
        )
        with self.assertRaises(reference.BoardStructureOperationalReferenceError):
            reference._derive_reference(
                handoff,
                (
                    _loaded(alpha, (first,), key="alpha-lineage"),
                    _loaded(beta, (second,), key="beta-lineage"),
                ),
            )

    def test_only_exact_rated_three_plus_zero_reaches_board_rows(self) -> None:
        handoff = _handoff()
        unit = handoff.units[0]
        projection = _projection("alpha", "population", 3)
        games = (
            _game(projection, source_game_id="game-1", white="alpha", black="omega"),
            _game(
                projection,
                source_game_id="bullet",
                white="alpha",
                black="omega",
                time_class="bullet",
                time_control="60",
                day=2,
            ),
            _game(
                projection,
                source_game_id="unrated",
                white="alpha",
                black="omega",
                rated=False,
                day=3,
            ),
        )
        value = _summary(handoff, (_loaded(unit, games, key="population"),))
        self.assertEqual((3, 2, 1), (
            value.coverage.replayable_standard_lineage_count,
            value.coverage.population_excluded_lineage_count,
            value.coverage.exact_3plus0_unique_game_count,
        ))
        self.assertEqual(
            (("time_class_not_blitz", 1), ("unrated", 1)),
            value.units[0].population_exclusion_counts,
        )

    def test_posthoc_overlap_never_repairs_and_strict_future_clock_excludes_equality(self) -> None:
        handoff = _handoff()
        value = _summary(
            handoff,
            (_loaded(handoff.units[0], (_base_game(handoff.units[0]),)),),
        )
        self.assertEqual(0, value.coverage.historical_operational_repair_count)
        self.assertEqual(1, value.coverage.confirmed_known_overlap_unit_occurrence_count)
        self.assertEqual((), reference.select_strictly_prior_operational_reference_vectors(
            value,
            target_event_start_utc=READY,
            player_id="alpha",
        ))
        future = reference.select_strictly_prior_operational_reference_vectors(
            value,
            target_event_start_utc=READY + timedelta(microseconds=1),
            player_id="alpha",
        )
        self.assertEqual(1, len(future))
        self.assertEqual((), reference.select_strictly_prior_operational_reference_vectors(
            value,
            target_event_start_utc=READY + timedelta(microseconds=1),
            player_id="alpha",
            target_source_game_id="game-1",
        ))

    def test_outcome_permutation_changes_wdl_but_not_board_metrics(self) -> None:
        handoff = _handoff()
        unit = handoff.units[0]
        win = _summary(
            handoff,
            (_loaded(unit, (_base_game(unit, result="1-0"),), key="win"),),
        )
        loss = _summary(
            handoff,
            (_loaded(unit, (_base_game(unit, result="0-1"),), key="win"),),
        )
        self.assertEqual(
            [
                [measurement.to_mapping() for measurement in vector.measurements]
                for vector in win.vectors
            ],
            [
                [measurement.to_mapping() for measurement in vector.measurements]
                for vector in loss.vectors
            ],
        )
        self.assertNotEqual(
            win.statistics.global_statistics.white_win_game_count,
            loss.statistics.global_statistics.white_win_game_count,
        )

    def test_loaded_unit_order_is_deterministic(self) -> None:
        handoff = _handoff()
        alpha, beta = handoff.units
        loaded = (
            _loaded(alpha, (_base_game(alpha, "alpha-game", day=1),), key="alpha"),
            _loaded(beta, (_base_game(beta, "beta-game", day=2),), key="beta"),
        )
        forward = _summary(handoff, loaded)
        reverse = _summary(handoff, tuple(reversed(loaded)))
        self.assertEqual(forward.to_mapping(), reverse.to_mapping())
        self.assertEqual(
            [item.vector_id for item in forward.vectors],
            [item.vector_id for item in reverse.vectors],
        )

    def test_source_generation_drift_refuses_after_derivation(self) -> None:
        handoff = _handoff()
        loaded = (_loaded(handoff.units[0], (_base_game(handoff.units[0]),)),)
        derived = reference._derive_reference(handoff, loaded)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            root.chmod(0o700)
            with (
                mock.patch.object(
                    reference,
                    "_store_tree_snapshot",
                    side_effect=(("before",), ("after",)),
                ),
                mock.patch.object(reference, "_load_completed_units", return_value=loaded),
                mock.patch.object(reference, "_derive_reference", return_value=derived),
            ):
                with self.assertRaises(reference.BoardStructureOperationalReferenceError):
                    reference.build_board_structure_operational_reference(
                        handoff,
                        output_root=root,
                        completion_clock=lambda: READY,
                    )


if __name__ == "__main__":
    unittest.main()
