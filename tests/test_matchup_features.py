from __future__ import annotations

from dataclasses import replace
import math
import unittest

from probability_lab.domain import DomainValidationError
from probability_lab.matchup_calibration import (
    MatchupCalibrationFeatureDefinition,
    rating_only_probabilities_for_context,
)
from probability_lab.matchup_features import (
    MATCHUP_CALIBRATION_FEATURE_FORMULA_ID,
    MatchupFeatureStatus,
    build_matchup_feature_kernel,
)
from probability_lab.matchup_scoring import rating_only_probabilities, score_player_matchup
from probability_lab.player_profiles import OpeningStatus, ProfileColor, ProfileOutcome

from test_matchup_scoring import _history, _opening, _profiles, _score_config


class MatchupFeatureKernelTests(unittest.TestCase):
    def _profiles_and_config(self):
        side_a, side_b = _profiles(
            _history(
                "player-a",
                12,
                color=ProfileColor.WHITE,
                outcome=ProfileOutcome.DRAW,
                error_rate=0.1,
            ),
            _history(
                "player-b",
                12,
                color=ProfileColor.BLACK,
                outcome=ProfileOutcome.DRAW,
                error_rate=0.8,
            ),
        )
        config = _score_config(scales={"severe_error_rate": 1.25})
        return side_a, side_b, config

    def test_scorer_consumes_exact_coefficient_free_components(self) -> None:
        side_a, side_b, config = self._profiles_and_config()
        kernel = build_matchup_feature_kernel(
            side_a,
            side_b,
            config.calibration.dataset.features,
            opening_prior_strength=config.opening_prior_strength,
            max_work=config.max_scoring_work,
        )
        score = score_player_matchup(side_a, side_b, config)

        self.assertEqual(MATCHUP_CALIBRATION_FEATURE_FORMULA_ID, kernel.feature_formula_id)
        self.assertEqual(score.audit.scoring_work, kernel.work)
        self.assertEqual(score.audit.lineage_work, kernel.lineage_work)
        self.assertEqual(len(score.opening_paths), len(kernel.opening_path_audits))
        self.assertEqual(len(score.contributions), len(kernel.components))
        for opening, source in zip(score.opening_paths, kernel.opening_path_audits, strict=True):
            self.assertEqual(opening.opening_path, source.opening_path)
            self.assertEqual(opening.side_a_observation_ids, source.side_a_observation_ids)
            self.assertEqual(opening.side_b_observation_ids, source.side_b_observation_ids)
            self.assertEqual(opening.compatibility_weight, source.compatibility_weight)
        for contribution, component in zip(score.contributions, kernel.components, strict=True):
            self.assertEqual(contribution.opening_path, component.opening_path)
            self.assertEqual(contribution.phase, component.phase)
            self.assertEqual(contribution.metric_name, component.metric_name)
            self.assertEqual(contribution.metric_definition_id, component.metric_definition_id)
            self.assertEqual(contribution.quality_difference, component.quality_difference)
            self.assertEqual(
                component.value,
                component.opening_compatibility_weight
                * component.paired_evidence_weight
                * component.quality_difference,
            )
            self.assertEqual(
                contribution.logit_contribution,
                contribution.calibrated_logit_scale
                * component.opening_compatibility_weight
                * component.paired_evidence_weight
                * component.quality_difference,
            )
        receipt = kernel.features[0]
        self.assertEqual(MatchupFeatureStatus.OBSERVED, receipt.status)
        self.assertEqual(len(kernel.components), receipt.component_count)
        self.assertEqual(math.fsum(item.value for item in kernel.components), receipt.value)
        self.assertEqual({receipt.metric_name: receipt.value}, dict(kernel.feature_values))

    def test_target_opening_never_selects_historical_feature_paths(self) -> None:
        side_a, side_b, config = self._profiles_and_config()
        original = build_matchup_feature_kernel(
            side_a,
            side_b,
            config.calibration.dataset.features,
            opening_prior_strength=config.opening_prior_strength,
            max_work=config.max_scoring_work,
        )
        target_opening = _opening(("french", "french.winawer"))
        changed_a = replace(side_a, target=replace(side_a.target, opening=target_opening))
        changed_b = replace(side_b, target=replace(side_b.target, opening=target_opening))
        changed = build_matchup_feature_kernel(
            changed_a,
            changed_b,
            config.calibration.dataset.features,
            opening_prior_strength=config.opening_prior_strength,
            max_work=config.max_scoring_work,
        )

        self.assertNotEqual(original.kernel_id, changed.kernel_id)
        self.assertEqual(dict(original.feature_values), dict(changed.feature_values))
        self.assertEqual(
            tuple((item.status, item.opening_path, item.compatibility_weight) for item in original.opening_path_audits),
            tuple((item.status, item.opening_path, item.compatibility_weight) for item in changed.opening_path_audits),
        )
        self.assertEqual(
            tuple(
                (
                    item.opening_path,
                    item.phase,
                    item.metric_name,
                    item.quality_difference,
                    item.paired_evidence_weight,
                    item.opening_compatibility_weight,
                    item.value,
                )
                for item in original.components
            ),
            tuple(
                (
                    item.opening_path,
                    item.phase,
                    item.metric_name,
                    item.quality_difference,
                    item.paired_evidence_weight,
                    item.opening_compatibility_weight,
                    item.value,
                )
                for item in changed.components
            ),
        )
        self.assertTrue(
            all(item.opening_path != target_opening.terminal_path for item in changed.components)
        )

    def test_missing_paired_evidence_is_an_explicit_zero_receipt(self) -> None:
        side_a, side_b = _profiles(
            _history(
                "player-a",
                4,
                color=ProfileColor.WHITE,
                outcome=ProfileOutcome.DRAW,
                error_rate=None,
            ),
            _history(
                "player-b",
                4,
                color=ProfileColor.BLACK,
                outcome=ProfileOutcome.DRAW,
                error_rate=None,
            ),
        )
        config = _score_config(scales={"severe_error_rate": 1.0})
        kernel = build_matchup_feature_kernel(
            side_a,
            side_b,
            config.calibration.dataset.features,
            opening_prior_strength=config.opening_prior_strength,
            max_work=config.max_scoring_work,
        )
        self.assertEqual((), kernel.components)
        self.assertEqual(0.0, kernel.features[0].value)
        self.assertEqual(0, kernel.features[0].component_count)
        self.assertEqual((), kernel.features[0].component_ids)
        self.assertEqual(MatchupFeatureStatus.NO_PAIRED_EVIDENCE, kernel.features[0].status)
        self.assertTrue(kernel.features[0].receipt_id)

    def test_definitions_work_and_receipts_fail_closed(self) -> None:
        side_a, side_b, config = self._profiles_and_config()
        definition = config.calibration.dataset.features[0]
        with self.assertRaisesRegex(DomainValidationError, "immutable tuple"):
            build_matchup_feature_kernel(
                side_a,
                side_b,
                [definition],  # type: ignore[arg-type]
                opening_prior_strength=config.opening_prior_strength,
                max_work=config.max_scoring_work,
            )
        with self.assertRaisesRegex(DomainValidationError, "exactly match"):
            build_matchup_feature_kernel(
                side_a,
                side_b,
                (
                    MatchupCalibrationFeatureDefinition(
                        metric_name=definition.metric_name,
                        metric_definition_id="profile-metric-definition-v1:forged",
                    ),
                ),
                opening_prior_strength=config.opening_prior_strength,
                max_work=config.max_scoring_work,
            )
        with self.assertRaisesRegex(DomainValidationError, "work"):
            build_matchup_feature_kernel(
                side_a,
                side_b,
                (definition,),
                opening_prior_strength=config.opening_prior_strength,
                max_work=1,
            )
        kernel = build_matchup_feature_kernel(
            side_a,
            side_b,
            (definition,),
            opening_prior_strength=config.opening_prior_strength,
            max_work=config.max_scoring_work,
        )
        with self.assertRaisesRegex(DomainValidationError, "receipt disagrees"):
            replace(
                kernel,
                features=(replace(kernel.features[0], value=kernel.features[0].value + 0.1),),
            )

    def test_rating_baseline_context_helper_is_the_scorer_baseline(self) -> None:
        config = _score_config()
        self.assertEqual(
            rating_only_probabilities(1700.0, 1500.0, config),
            rating_only_probabilities_for_context(
                1700.0,
                1500.0,
                config.calibration.context,
            ),
        )
        with self.assertRaises(DomainValidationError):
            rating_only_probabilities_for_context(1700.0, 1500.0, object())  # type: ignore[arg-type]

    def test_scorer_rejects_a_different_calibrated_control(self) -> None:
        side_a, side_b = _profiles(
            _history("player-a", 2, color=ProfileColor.WHITE, outcome=ProfileOutcome.WIN),
            _history("player-b", 2, color=ProfileColor.BLACK, outcome=ProfileOutcome.LOSS),
        )
        with self.assertRaisesRegex(DomainValidationError, "normalized-control identity"):
            score_player_matchup(
                side_a,
                side_b,
                _score_config(normalized_control_id="rapid"),
            )

    def test_nonreciprocal_target_openings_fail_before_feature_build(self) -> None:
        side_a, side_b, config = self._profiles_and_config()
        side_b = replace(
            side_b,
            target=replace(
                side_b.target,
                opening=_opening(
                    status=OpeningStatus.UNKNOWN,
                    reason="not-the-reciprocal-target-opening",
                ),
            ),
        )
        with self.assertRaisesRegex(DomainValidationError, "reciprocal"):
            build_matchup_feature_kernel(
                side_a,
                side_b,
                config.calibration.dataset.features,
                opening_prior_strength=config.opening_prior_strength,
                max_work=config.max_scoring_work,
            )


if __name__ == "__main__":
    unittest.main()
