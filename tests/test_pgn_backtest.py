from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from datetime import timedelta
from pathlib import Path
import unittest

from probability_lab.backtest import ChronologicalBacktester, RatingSource
from probability_lab.domain import DomainValidationError, Outcome
from probability_lab.model import DavidsonEloConfig, DavidsonEloModel
from probability_lab.pgn import PgnValidationError, parse_pgn, parse_pgn_file


FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_games.pgn"


class PgnAndBacktestTests(unittest.TestCase):
    def test_valid_fixture_parses_required_headers(self) -> None:
        observations = parse_pgn_file(FIXTURE, source_id="fixture-v1")
        self.assertEqual(len(observations), 3)
        self.assertEqual(observations[0].side_a.display_name, "Alice Example")
        self.assertEqual(observations[0].metadata["white_declared_elo"], "1600")
        self.assertEqual(observations[1].outcome, Outcome.DRAW)

    def test_source_id_changes_match_identity(self) -> None:
        first = parse_pgn_file(FIXTURE, source_id="fixture-v1")
        second = parse_pgn_file(FIXTURE, source_id="fixture-v2")
        self.assertNotEqual(first[0].match_id, second[0].match_id)

    def test_outcome_change_does_not_change_match_identity(self) -> None:
        text = FIXTURE.read_text(encoding="utf-8")
        first = parse_pgn(text, source_id="fixture-v1")
        changed = parse_pgn(text.replace('[Result "1-0"]', '[Result "0-1"]', 1), source_id="fixture-v1")
        self.assertEqual(first[0].match_id, changed[0].match_id)
        self.assertNotEqual(first[0].outcome, changed[0].outcome)

    def test_malformed_or_partial_timestamp_is_rejected(self) -> None:
        text = FIXTURE.read_text(encoding="utf-8")
        for replacement in ('[UTCDate "2025.??.01"]', '[UTCDate "2025-01-01"]'):
            malformed = text.replace('[UTCDate "2025.01.01"]', replacement, 1)
            with self.subTest(replacement=replacement), self.assertRaises(PgnValidationError):
                parse_pgn(malformed, source_id="malformed")

    def test_malformed_and_unresolved_results_are_rejected(self) -> None:
        text = FIXTURE.read_text(encoding="utf-8")
        for result in ("*", "1/2", "white"):
            malformed = text.replace('[Result "1-0"]', f'[Result "{result}"]', 1)
            with self.subTest(result=result), self.assertRaises(PgnValidationError):
                parse_pgn(malformed, source_id="malformed")

    def test_missing_rating_and_duplicate_tag_are_rejected(self) -> None:
        text = FIXTURE.read_text(encoding="utf-8")
        with self.assertRaises(PgnValidationError):
            parse_pgn(text.replace('[WhiteElo "1600"]\n', "", 1), source_id="missing")
        duplicate = text.replace(
            '[WhiteElo "1600"]', '[WhiteElo "1600"]\n[WhiteElo "1600"]', 1
        )
        with self.assertRaises(PgnValidationError):
            parse_pgn(duplicate, source_id="duplicate")

    def test_backtest_sorts_input_then_predicts_before_updating(self) -> None:
        observations = parse_pgn_file(FIXTURE, source_id="fixture-v1")
        model = DavidsonEloModel(
            DavidsonEloConfig(side_a_advantage=0.0, initial_rating=1500.0)
        )
        result = ChronologicalBacktester(model).run(reversed(observations))
        first, second = result.records[:2]
        self.assertEqual(first.snapshot.side_a_rating, 1500.0)
        self.assertEqual(first.snapshot.side_b_rating, 1500.0)
        self.assertGreater(second.snapshot.side_a_rating, 1500.0)
        self.assertLess(second.snapshot.side_b_rating, 1500.0)
        self.assertEqual(first.forecast.as_of_utc, first.observation.event_start_utc)

    def test_outcome_observed_too_late_for_next_match_fails_closed(self) -> None:
        observations = list(parse_pgn_file(FIXTURE, source_id="fixture-v1"))
        observations[0] = replace(
            observations[0], observed_at_utc=observations[1].event_start_utc
        )
        with self.assertRaisesRegex(DomainValidationError, "strictly before"):
            ChronologicalBacktester(DavidsonEloModel()).run(observations)

    def test_cross_match_timestamp_tie_fails_closed(self) -> None:
        observations = list(parse_pgn_file(FIXTURE, source_id="fixture-v1"))
        observations[1] = replace(
            observations[1],
            event_start_utc=observations[0].event_start_utc,
            observed_at_utc=observations[0].event_start_utc,
        )
        with self.assertRaisesRegex(DomainValidationError, "identical timestamps"):
            ChronologicalBacktester(DavidsonEloModel()).run(observations)

    def test_forecast_and_snapshot_are_immutable(self) -> None:
        record = ChronologicalBacktester(DavidsonEloModel()).run(
            parse_pgn_file(FIXTURE, source_id="fixture-v1")
        ).records[0]
        with self.assertRaises(FrozenInstanceError):
            record.forecast.match_id = "changed"  # type: ignore[misc]
        with self.assertRaises(TypeError):
            record.snapshot.features["leak"] = "outcome"  # type: ignore[index]

    def test_declared_pgn_elo_does_not_override_model_state(self) -> None:
        records = ChronologicalBacktester(DavidsonEloModel()).run(
            parse_pgn_file(FIXTURE, source_id="fixture-v1")
        ).records
        self.assertEqual(records[0].snapshot.side_a_rating, 1500.0)
        self.assertNotEqual(
            records[0].snapshot.side_a_rating,
            float(records[0].observation.metadata["WhiteElo"]),
        )

    def test_declared_rating_mode_is_explicit_and_does_not_update_source_ratings(self) -> None:
        observations = parse_pgn_file(FIXTURE, source_id="fixture-v1")
        internal = ChronologicalBacktester(DavidsonEloModel()).run(observations)
        declared = ChronologicalBacktester(
            DavidsonEloModel(), rating_source=RatingSource.DECLARED_PRE_MATCH
        ).run(observations)
        self.assertNotEqual(internal.model_id, declared.model_id)
        self.assertEqual(1600.0, declared.records[0].snapshot.side_a_rating)
        self.assertEqual(1610.0, declared.records[1].snapshot.side_a_rating)
        self.assertEqual(
            "source_declared_pre_match_rating",
            declared.records[0].snapshot.features["rating_source"],
        )


if __name__ == "__main__":
    unittest.main()
