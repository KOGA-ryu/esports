from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone
import math
import unittest

from probability_lab.domain import (
    DomainValidationError,
    WdlProbabilities,
    require_utc,
)
from probability_lab.model import DavidsonEloConfig, DavidsonEloModel


class DomainAndModelTests(unittest.TestCase):
    def test_probabilities_require_normalized_finite_nonnegative_values(self) -> None:
        probabilities = WdlProbabilities(0.4, 0.3, 0.3)
        self.assertEqual(probabilities.ordered(), (0.4, 0.3, 0.3))
        for invalid in (
            (-0.1, 0.5, 0.6),
            (0.2, 0.2, 0.2),
            (math.nan, 0.5, 0.5),
            (math.inf, 0.0, 0.0),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(DomainValidationError):
                WdlProbabilities(*invalid)

    def test_probability_tolerance_is_strict(self) -> None:
        WdlProbabilities(0.4, 0.3, 0.3000000000005)
        with self.assertRaises(DomainValidationError):
            WdlProbabilities(0.4, 0.3, 0.300000000002)

    def test_utc_validation_rejects_naive_and_non_utc(self) -> None:
        with self.assertRaises(DomainValidationError):
            require_utc(datetime(2025, 1, 1), "value")
        with self.assertRaises(DomainValidationError):
            require_utc(
                datetime(2025, 1, 1, tzinfo=timezone(timedelta(hours=-6))),
                "value",
            )

    def test_model_is_normalized_over_extreme_finite_ratings(self) -> None:
        model = DavidsonEloModel()
        for ratings in ((1500.0, 1500.0), (3000.0, 500.0), (-1e9, 1e9)):
            with self.subTest(ratings=ratings):
                probabilities = model.predict(*ratings)
                self.assertAlmostEqual(sum(probabilities.ordered()), 1.0, places=14)
                self.assertTrue(all(math.isfinite(value) for value in probabilities.ordered()))

    def test_zero_advantage_model_is_symmetric_when_players_swap(self) -> None:
        model = DavidsonEloModel(DavidsonEloConfig(side_a_advantage=0.0))
        forward = model.predict(1700.0, 1500.0)
        reverse = model.predict(1500.0, 1700.0)
        self.assertAlmostEqual(forward.side_a_win, reverse.side_b_win)
        self.assertAlmostEqual(forward.side_b_win, reverse.side_a_win)
        self.assertAlmostEqual(forward.draw, reverse.draw)

    def test_advantage_and_draw_parameter_are_explicit_configuration(self) -> None:
        neutral = DavidsonEloModel(
            DavidsonEloConfig(side_a_advantage=0.0, draw_parameter=0.0)
        ).predict(1500.0, 1500.0)
        configured = DavidsonEloModel(
            DavidsonEloConfig(side_a_advantage=80.0, draw_parameter=1.2)
        ).predict(1500.0, 1500.0)
        self.assertEqual(neutral.draw, 0.0)
        self.assertGreater(configured.side_a_win, configured.side_b_win)
        self.assertGreater(configured.draw, 0.0)

    def test_configuration_validation_and_model_identity(self) -> None:
        with self.assertRaises(DomainValidationError):
            DavidsonEloConfig(rating_scale=0.0)
        with self.assertRaises(DomainValidationError):
            DavidsonEloConfig(draw_parameter=-0.1)
        a = DavidsonEloModel(DavidsonEloConfig(k_factor=20.0))
        b = DavidsonEloModel(DavidsonEloConfig(k_factor=21.0))
        self.assertNotEqual(a.model_id, b.model_id)

    def test_configuration_is_immutable(self) -> None:
        config = DavidsonEloConfig()
        with self.assertRaises(FrozenInstanceError):
            config.k_factor = 99.0  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
