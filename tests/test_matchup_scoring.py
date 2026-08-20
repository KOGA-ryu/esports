from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import math
import unittest
from unittest.mock import patch

from probability_lab.domain import DomainValidationError
from probability_lab.matchup_scoring import (
    EXACT_TERMINAL_POLICY,
    MatchupContribution,
    MatchupScoringConfig,
    OpeningPathAudit,
    rating_only_probabilities,
    score_player_matchup,
)
from probability_lab.player_profiles import (
    MeasurementStatus,
    NORMALIZED_CONTROL_POLICY,
    OpeningEvidence,
    OpeningStatus,
    PlayEnvironment,
    PlayerProfileConfig,
    PlayerProfileObservation,
    PlayerProfileTarget,
    ProfileColor,
    ProfileMeasurement,
    ProfileMetricSpec,
    ProfileOutcome,
    RatingEvidence,
    compile_player_profile,
)
from test_matchup_calibration import _synthetic_fit


T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
TARGET_TIME = T0 + timedelta(days=30)
METRIC_VOCABULARY = "metric-vocabulary:test-v1"
GAME_AUTHORITY = "game-authority:test-v1"
RATING_AUTHORITY = "rating-authority:test-v1"
RATING_POOL = "rating-pool:test-blitz-v1"
RATING_CONTEXT = "rating-context:test-v1"
COMPETITION_CONTEXT = "competition-context:test-v1"
OPENING_VOCABULARY = "opening-vocabulary:test-v1"
OPENING_CORPUS = "opening-corpus:test-v1"
OPENING_CLASSIFIER = "opening-classifier:test-v1"


def _opening(
    path: tuple[str, ...] = ("sicilian", "sicilian.najdorf"),
    *,
    status: OpeningStatus = OpeningStatus.CLASSIFIED,
    reason: str | None = None,
) -> OpeningEvidence:
    return OpeningEvidence(
        status=status,
        opening_vocabulary_id=OPENING_VOCABULARY,
        opening_corpus_id=OPENING_CORPUS,
        opening_classifier_id=OPENING_CLASSIFIER,
        terminal_path=path if status is OpeningStatus.CLASSIFIED else (),
        reason=reason if status is not OpeningStatus.CLASSIFIED else None,
    )


def _rating(
    subject: str,
    evidence_scope: str,
    at: datetime,
    value: float = 1500.0,
    *,
    normalized_control_id: str = "blitz",
) -> RatingEvidence:
    return RatingEvidence(
        subject_player_id=subject,
        value=value,
        evidence_id=f"rating:{evidence_scope}:{subject}",
        source_authority_id=RATING_AUTHORITY,
        rating_pool_id=RATING_POOL,
        competition_context_id=RATING_CONTEXT,
        normalized_control_policy_id=NORMALIZED_CONTROL_POLICY,
        normalized_control_id=normalized_control_id,
        as_of_utc=at - timedelta(minutes=1),
    )


def _profile_config() -> PlayerProfileConfig:
    return PlayerProfileConfig(
        metric_vocabulary_id=METRIC_VOCABULARY,
        source_authority_id=GAME_AUTHORITY,
        environment=PlayEnvironment.ONLINE,
        competition_context_id=COMPETITION_CONTEXT,
        rated=True,
        normalized_control_policy_id=NORMALIZED_CONTROL_POLICY,
        rating_authority_id=RATING_AUTHORITY,
        rating_pool_id=RATING_POOL,
        rating_context_id=RATING_CONTEXT,
        opening_vocabulary_id=OPENING_VOCABULARY,
        opening_corpus_id=OPENING_CORPUS,
        opening_classifier_id=OPENING_CLASSIFIER,
        metric_specs=(
            ProfileMetricSpec(
                name="severe_error_rate",
                metric_vocabulary_id=METRIC_VOCABULARY,
                definition_version="v1",
                formula_id="numerator-over-denominator-v1",
                formula="numerator / denominator",
                unit="errors-per-analyzed-move",
                denominator_id="analyzed-moves",
                lower_bound=0.0,
                upper_bound=1.0,
                prior_mean=0.5,
                higher_is_better=False,
                phases=("opening", "middlegame"),
            ),
        ),
        global_prior_strength=4.0,
        segment_prior_strength=4.0,
    )


def _score_config(
    *,
    scales: dict[str, float] | None = None,
    opening_prior: float = 4.0,
    cap: float = 1.5,
    profile_config: PlayerProfileConfig | None = None,
    max_work: int = 250_000,
    normalized_control_id: str = "blitz",
) -> MatchupScoringConfig:
    profile = profile_config or _profile_config()
    _, calibration = _synthetic_fit(
        profile,
        scales=scales or {"rating_residual": 2.0},
        opening_prior_strength=opening_prior,
        max_abs_logit_adjustment=cap,
        max_scoring_work=max_work,
        normalized_control_id=normalized_control_id,
    )
    return MatchupScoringConfig(calibration=calibration)


def _history(
    player: str,
    count: int,
    *,
    color: ProfileColor,
    outcome: ProfileOutcome,
    normalized_control_id: str = "blitz",
    opening: tuple[str, ...] = ("sicilian",),
    error_rate: float | None = None,
    opening_status: OpeningStatus = OpeningStatus.CLASSIFIED,
) -> tuple[PlayerProfileObservation, ...]:
    values = []
    for index in range(count):
        start = T0 + timedelta(hours=index)
        event_id = f"history-event:{player}:{index}"
        opponent = f"historical-opponent-{player}-{index}"
        measurements = tuple(
            ProfileMeasurement(
                metric_name="severe_error_rate",
                phase=phase,
                status=MeasurementStatus.MISSING
                if error_rate is None
                else MeasurementStatus.OBSERVED,
                numerator=error_rate,
                denominator=1.0 if error_rate is not None else None,
                value=error_rate,
                reason="engine-evidence-unavailable" if error_rate is None else None,
            )
            for phase in ("opening", "middlegame")
        )
        values.append(
            PlayerProfileObservation(
                source_record_id=f"source-{player}-{index}",
                event_id=event_id,
                source_authority_id=GAME_AUTHORITY,
                player_id=player,
                opponent_id=opponent,
                event_start_utc=start,
                observed_at_utc=start + timedelta(minutes=30),
                environment=PlayEnvironment.ONLINE,
                competition_context_id=COMPETITION_CONTEXT,
                rated=True,
                normalized_control_policy_id=NORMALIZED_CONTROL_POLICY,
                normalized_control_id=normalized_control_id,
                color=color,
                outcome=outcome,
                opening=_opening(
                    opening,
                    status=opening_status,
                    reason="classification-unavailable"
                    if opening_status is not OpeningStatus.CLASSIFIED
                    else None,
                ),
                player_rating_evidence=_rating(
                    player,
                    event_id,
                    start,
                    normalized_control_id=normalized_control_id,
                ),
                opponent_rating_evidence=_rating(
                    opponent,
                    event_id,
                    start,
                    normalized_control_id=normalized_control_id,
                ),
                measurements=measurements,
            )
        )
    return tuple(values)


def _profiles(
    history_a: tuple[PlayerProfileObservation, ...],
    history_b: tuple[PlayerProfileObservation, ...],
    *,
    normalized_control_id: str = "blitz",
    config: PlayerProfileConfig | None = None,
):
    profile_config = config or _profile_config()
    target_opening = _opening(status=OpeningStatus.MISSING, reason="pregame-unavailable")
    rating_a = _rating(
        "player-a",
        "target-event:match-1",
        TARGET_TIME,
        normalized_control_id=normalized_control_id,
    )
    rating_b = _rating(
        "player-b",
        "target-event:match-1",
        TARGET_TIME,
        normalized_control_id=normalized_control_id,
    )
    target_a = PlayerProfileTarget(
        target_id="match-1:a",
        event_id="target-event:match-1",
        source_authority_id=GAME_AUTHORITY,
        player_id="player-a",
        opponent_id="player-b",
        event_start_utc=TARGET_TIME,
        environment=PlayEnvironment.ONLINE,
        competition_context_id=COMPETITION_CONTEXT,
        rated=True,
        normalized_control_policy_id=NORMALIZED_CONTROL_POLICY,
        normalized_control_id=normalized_control_id,
        color=ProfileColor.WHITE,
        opening=target_opening,
        player_rating_evidence=rating_a,
        opponent_rating_evidence=rating_b,
    )
    target_b = PlayerProfileTarget(
        target_id="match-1:b",
        event_id="target-event:match-1",
        source_authority_id=GAME_AUTHORITY,
        player_id="player-b",
        opponent_id="player-a",
        event_start_utc=TARGET_TIME,
        environment=PlayEnvironment.ONLINE,
        competition_context_id=COMPETITION_CONTEXT,
        rated=True,
        normalized_control_policy_id=NORMALIZED_CONTROL_POLICY,
        normalized_control_id=normalized_control_id,
        color=ProfileColor.BLACK,
        opening=target_opening,
        player_rating_evidence=rating_b,
        opponent_rating_evidence=rating_a,
    )
    return (
        compile_player_profile(history_a, target_a, profile_config),
        compile_player_profile(history_b, target_b, profile_config),
    )


class MatchupScoringTests(unittest.TestCase):
    def test_rating_baseline_is_normalized_and_preserves_elo_expected_score(self) -> None:
        config = _score_config()
        probabilities = rating_only_probabilities(1700, 1500, config)
        self.assertAlmostEqual(1.0, sum(probabilities.ordered()))
        self.assertTrue(all(math.isfinite(item) and 0.0 <= item <= 1.0 for item in probabilities.ordered()))
        expected = 1.0 / (1.0 + 10.0 ** ((1500 - 1700) / 400.0))
        self.assertAlmostEqual(expected, probabilities.side_a_win + 0.5 * probabilities.draw)
        for forged in (
            {"opening_match_policy": "ancestor-overlap-v1"},
            {"max_abs_logit_adjustment": math.nan},
            {"max_scoring_work": 0},
        ):
            with self.assertRaises(DomainValidationError):
                replace(config.calibration.context, **forged)
        with self.assertRaisesRegex(DomainValidationError, "fitted calibration artifact"):
            MatchupScoringConfig(calibration=object())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            MatchupScoringConfig(  # type: ignore[call-arg]
                calibration_id="opaque-development-label",
                metric_logit_scales={"rating_residual": 2.0},
            )
        with self.assertRaises(DomainValidationError):
            rating_only_probabilities(1500.0, 1500.0, object())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            config.metric_logit_scales["rating_residual"] = 5.0  # type: ignore[index]

    def test_unseen_normalized_control_returns_separate_equal_baseline(self) -> None:
        history_a = _history("player-a", 8, color=ProfileColor.WHITE, outcome=ProfileOutcome.WIN)
        history_b = _history("player-b", 8, color=ProfileColor.BLACK, outcome=ProfileOutcome.LOSS)
        profile_a, profile_b = _profiles(
            history_a,
            history_b,
            normalized_control_id="rapid",
        )
        score = score_player_matchup(
            profile_a,
            profile_b,
            _score_config(normalized_control_id="rapid"),
        )
        self.assertIsNot(score.baseline_probabilities, score.adjusted_probabilities)
        self.assertEqual(score.baseline_probabilities, score.adjusted_probabilities)
        self.assertEqual((), score.opening_paths)
        self.assertEqual((), score.contributions)
        self.assertEqual(0.0, score.applied_logit_adjustment)
        self.assertIn("side_a_unseen_normalized_control_color", score.audit.fallback_reasons)
        self.assertIn("side_b_unseen_normalized_control_color", score.audit.fallback_reasons)

    def test_compatible_opening_residuals_shift_baseline_with_complete_audit(self) -> None:
        history_a = _history("player-a", 16, color=ProfileColor.WHITE, outcome=ProfileOutcome.WIN)
        history_b = _history("player-b", 16, color=ProfileColor.BLACK, outcome=ProfileOutcome.LOSS)
        profile_a, profile_b = _profiles(history_a, history_b)
        score = score_player_matchup(profile_a, profile_b, _score_config())
        self.assertTrue(score.used_profile_evidence)
        self.assertGreater(
            score.adjusted_probabilities.side_a_win,
            score.baseline_probabilities.side_a_win,
        )
        self.assertLess(
            score.adjusted_probabilities.side_b_win,
            score.baseline_probabilities.side_b_win,
        )
        self.assertGreater(sum(item.compatibility_weight for item in score.opening_paths), 0.0)
        self.assertLessEqual(sum(item.compatibility_weight for item in score.opening_paths), 1.0)
        self.assertNotIn("probability", score.opening_paths[0].to_mapping())
        self.assertEqual(1, len(score.contributions))
        contribution = score.contributions[0]
        self.assertGreater(contribution.quality_difference, 0.0)
        self.assertGreater(contribution.logit_contribution, 0.0)
        self.assertEqual(16, contribution.side_a_observed_count)
        self.assertEqual(16, contribution.side_b_observed_count)
        self.assertEqual(
            set(contribution.side_a_observation_ids + contribution.side_b_observation_ids),
            set(score.audit.used_observation_ids),
        )
        self.assertEqual(
            score.config.calibration.artifact_id,
            score.config.calibration_id,
        )
        self.assertEqual(EXACT_TERMINAL_POLICY, score.audit.opening_match_policy)
        self.assertEqual("target-event:match-1", score.event_id)
        self.assertEqual(
            ("rating:target-event:match-1:player-a", "rating:target-event:match-1:player-b"),
            score.audit.baseline_rating_evidence_ids,
        )

    def test_sparse_opening_is_shrunk_more_than_repeated_opening(self) -> None:
        sparse_a, sparse_b = _profiles(
            _history("player-a", 1, color=ProfileColor.WHITE, outcome=ProfileOutcome.WIN),
            _history("player-b", 1, color=ProfileColor.BLACK, outcome=ProfileOutcome.LOSS),
        )
        dense_a, dense_b = _profiles(
            _history("player-a", 20, color=ProfileColor.WHITE, outcome=ProfileOutcome.WIN),
            _history("player-b", 20, color=ProfileColor.BLACK, outcome=ProfileOutcome.LOSS),
        )
        config = _score_config(opening_prior=10.0)
        sparse = score_player_matchup(sparse_a, sparse_b, config)
        dense = score_player_matchup(dense_a, dense_b, config)
        self.assertGreater(
            abs(dense.applied_logit_adjustment),
            abs(sparse.applied_logit_adjustment),
        )
        self.assertLess(
            sparse.contributions[0].paired_evidence_weight,
            dense.contributions[0].paired_evidence_weight,
        )
        self.assertLess(
            sparse.opening_paths[0].compatibility_weight,
            dense.opening_paths[0].compatibility_weight,
        )

    def test_unclassified_opening_mass_is_preserved_and_never_contributes(self) -> None:
        history_a = list(
            _history("player-a", 10, color=ProfileColor.WHITE, outcome=ProfileOutcome.WIN)
        )
        history_b = list(
            _history("player-b", 10, color=ProfileColor.BLACK, outcome=ProfileOutcome.LOSS)
        )
        for index in range(5):
            history_a[index] = replace(
                history_a[index],
                opening=_opening(
                    status=OpeningStatus.UNKNOWN,
                    reason="no-exact-corpus-match",
                ),
            )
            history_b[index] = replace(
                history_b[index],
                opening=_opening(
                    status=OpeningStatus.UNKNOWN,
                    reason="no-exact-corpus-match",
                ),
            )
        profile_a, profile_b = _profiles(tuple(history_a), tuple(history_b))
        score = score_player_matchup(profile_a, profile_b, _score_config())
        unclassified = next(
            item for item in score.opening_paths if item.status is OpeningStatus.UNKNOWN
        )
        self.assertEqual(5, unclassified.side_a_count)
        self.assertEqual(5, unclassified.side_b_count)
        self.assertFalse(
            any(not item.opening_path for item in score.contributions)
        )

    def test_lower_is_better_metric_orientation_is_respected(self) -> None:
        profile_a, profile_b = _profiles(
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
        score = score_player_matchup(
            profile_a,
            profile_b,
            _score_config(scales={"severe_error_rate": 1.0}),
        )
        self.assertEqual(2, len(score.contributions))
        self.assertTrue(all(item.quality_difference > 0 for item in score.contributions))
        self.assertGreater(score.applied_logit_adjustment, 0.0)
        ancestor_a, ancestor_b = _profiles(
            _history(
                "player-a",
                4,
                color=ProfileColor.WHITE,
                outcome=ProfileOutcome.WIN,
                opening=("sicilian", "sicilian.najdorf"),
                error_rate=0.1,
            ),
            _history(
                "player-b",
                4,
                color=ProfileColor.BLACK,
                outcome=ProfileOutcome.LOSS,
                opening=("sicilian", "sicilian.dragon"),
                error_rate=0.8,
            ),
        )
        ancestor_only = score_player_matchup(
            ancestor_a,
            ancestor_b,
            _score_config(scales={"severe_error_rate": 1.0}),
        )
        self.assertEqual((), ancestor_only.contributions)
        self.assertIn(("sicilian",), ancestor_only.audit.shared_ancestor_paths)
        self.assertIn(
            "shared_opening_ancestors_audit_only",
            ancestor_only.audit.fallback_reasons,
        )

    def test_zero_net_adjustment_preserves_baseline_exactly(self) -> None:
        profile_a, profile_b = _profiles(
            _history("player-a", 5, color=ProfileColor.WHITE, outcome=ProfileOutcome.DRAW),
            _history("player-b", 5, color=ProfileColor.BLACK, outcome=ProfileOutcome.DRAW),
        )
        score = score_player_matchup(profile_a, profile_b, _score_config())
        self.assertIsNot(score.baseline_probabilities, score.adjusted_probabilities)
        self.assertEqual(score.baseline_probabilities, score.adjusted_probabilities)
        self.assertEqual(0.0, score.raw_logit_adjustment)
        self.assertIn("paired_evidence_net_zero", score.audit.fallback_reasons)
        winning_a, losing_b = _profiles(
            _history("player-a", 5, color=ProfileColor.WHITE, outcome=ProfileOutcome.WIN),
            _history("player-b", 5, color=ProfileColor.BLACK, outcome=ProfileOutcome.LOSS),
        )
        disabled = score_player_matchup(winning_a, losing_b, _score_config(cap=0.0))
        self.assertEqual(0.0, disabled.raw_logit_adjustment)
        self.assertEqual(0.0, disabled.applied_logit_adjustment)
        self.assertEqual(disabled.baseline_probabilities, disabled.adjusted_probabilities)
        self.assertIsNot(disabled.baseline_probabilities, disabled.adjusted_probabilities)
        self.assertIn("adjustment_disabled_by_cap", disabled.audit.fallback_reasons)

    def test_adjustment_is_capped_and_probabilities_stay_finite(self) -> None:
        profile_a, profile_b = _profiles(
            _history("player-a", 100, color=ProfileColor.WHITE, outcome=ProfileOutcome.WIN),
            _history("player-b", 100, color=ProfileColor.BLACK, outcome=ProfileOutcome.LOSS),
        )
        score = score_player_matchup(
            profile_a,
            profile_b,
            _score_config(scales={"rating_residual": 2.0}, cap=0.05),
        )
        self.assertGreater(score.raw_logit_adjustment, 0.05)
        self.assertEqual(0.05, score.applied_logit_adjustment)
        values = score.adjusted_probabilities.ordered()
        self.assertTrue(all(math.isfinite(item) and 0.0 <= item <= 1.0 for item in values))
        self.assertAlmostEqual(1.0, sum(values))

    def test_unknown_metric_and_nonreciprocal_targets_fail_closed(self) -> None:
        profile_a, profile_b = _profiles(
            _history("player-a", 2, color=ProfileColor.WHITE, outcome=ProfileOutcome.WIN),
            _history("player-b", 2, color=ProfileColor.BLACK, outcome=ProfileOutcome.LOSS),
        )
        with self.assertRaisesRegex(DomainValidationError, "does not declare"):
            _score_config(scales={"invented_metric": 1.0})
        wrong_target = replace(profile_b.target, event_id="target-event:other")
        wrong_profile = replace(profile_b, target=wrong_target)
        with self.assertRaisesRegex(DomainValidationError, "reciprocal"):
            score_player_matchup(profile_a, wrong_profile, _score_config())
        with self.assertRaisesRegex(DomainValidationError, "opening_corpus_id"):
            replace(
                _score_config().calibration.context,
                opening_corpus_id="opening corpus with spaces",
            )
        with self.assertRaisesRegex(DomainValidationError, "work"):
            score_player_matchup(
                profile_a,
                profile_b,
                _score_config(max_work=1),
            )
        assert profile_b.target.player_rating_evidence is not None
        with self.assertRaisesRegex(DomainValidationError, "pregame"):
            replace(
                profile_b.target,
                player_rating_evidence=replace(
                    profile_b.target.player_rating_evidence,
                    as_of_utc=TARGET_TIME + timedelta(seconds=1),
                ),
            )

    def test_same_instant_rating_evidence_cannot_reach_a_score_or_audit(self) -> None:
        profile_a, profile_b = _profiles(
            _history("player-a", 2, color=ProfileColor.WHITE, outcome=ProfileOutcome.WIN),
            _history("player-b", 2, color=ProfileColor.BLACK, outcome=ProfileOutcome.LOSS),
        )
        score = score_player_matchup(profile_a, profile_b, _score_config())
        rating_a = score.audit.baseline_rating_evidence[0]
        equal_rating_a = replace(rating_a, as_of_utc=TARGET_TIME)

        with self.assertRaisesRegex(DomainValidationError, "pregame"):
            replace(
                score.audit,
                baseline_rating_evidence=(
                    equal_rating_a,
                    score.audit.baseline_rating_evidence[1],
                ),
            )

        # Simulate a corrupted in-memory graph that bypassed the public target
        # constructor.  The scorer remains an independent strict-time guard.
        object.__setattr__(rating_a, "as_of_utc", TARGET_TIME)
        with self.assertRaisesRegex(DomainValidationError, "post-event provenance"):
            score_player_matchup(profile_a, profile_b, _score_config())

    def test_deterministic_score_and_semantic_identity(self) -> None:
        history_a = _history("player-a", 6, color=ProfileColor.WHITE, outcome=ProfileOutcome.WIN)
        history_b = _history("player-b", 6, color=ProfileColor.BLACK, outcome=ProfileOutcome.LOSS)
        first_profiles = _profiles(history_a, history_b)
        second_profiles = _profiles(tuple(reversed(history_a)), tuple(reversed(history_b)))
        first = score_player_matchup(*first_profiles, _score_config())
        second = score_player_matchup(*second_profiles, _score_config())
        self.assertEqual(first, second)
        self.assertEqual(first.score_id, second.score_id)
        opening = first.opening_paths[0]
        contribution = first.contributions[0]
        for forged in (
            {"compatibility_weight": math.nan},
            {"side_a_count": -1},
            {"side_a_observation_ids": opening.side_a_observation_ids * 2},
            {"opening_path": (f"opening-{index}" for index in range(65))},
        ):
            with self.assertRaises(DomainValidationError):
                replace(opening, **forged)
        for forged in (
            {"quality_difference": math.inf},
            {"paired_evidence_weight": -0.1},
            {"side_a_observation_ids": contribution.side_a_observation_ids * 2},
            {"opening_path": (f"opening-{index}" for index in range(65))},
        ):
            with self.assertRaises(DomainValidationError):
                replace(contribution, **forged)
        with self.assertRaisesRegex(DomainValidationError, "remain separate"):
            replace(
                first,
                baseline_probabilities=first.adjusted_probabilities,
                adjusted_probabilities=first.adjusted_probabilities,
            )
        with self.assertRaisesRegex(DomainValidationError, "scoring formula"):
            replace(
                first,
                adjusted_probabilities=replace(first.baseline_probabilities),
            )
        with self.assertRaisesRegex(DomainValidationError, "distinct identifiers"):
            replace(
                first.audit,
                baseline_rating_evidence_ids=(
                    first.audit.baseline_rating_evidence_ids[0],
                    first.audit.baseline_rating_evidence_ids[0],
                ),
            )
        with self.assertRaisesRegex(DomainValidationError, "64-item bound"):
            replace(
                first.audit,
                shared_ancestor_paths=(
                    (f"opening-{index}" for index in range(65)),
                ),
            )

    def test_score_recomputes_exact_opening_and_metric_lineage_graph(self) -> None:
        history_a = list(
            _history("player-a", 4, color=ProfileColor.WHITE, outcome=ProfileOutcome.WIN)
        )
        history_b = list(
            _history("player-b", 4, color=ProfileColor.BLACK, outcome=ProfileOutcome.LOSS)
        )
        for history in (history_a, history_b):
            for index in range(2, 4):
                history[index] = replace(
                    history[index],
                    opening=_opening(("french", "french.winawer")),
                )
        profile_a, profile_b = _profiles(tuple(history_a), tuple(history_b))
        score = score_player_matchup(profile_a, profile_b, _score_config())
        self.assertEqual(2, len(score.opening_paths))
        self.assertEqual(2, len(score.contributions))

        first_opening, second_opening = score.opening_paths
        forged_opening = replace(
            first_opening,
            side_a_observation_ids=second_opening.side_a_observation_ids,
        )
        with self.assertRaisesRegex(DomainValidationError, "opening audits"):
            replace(
                score,
                opening_paths=(forged_opening, second_opening),
            )

        first_contribution, second_contribution = score.contributions
        forged_contribution = replace(
            first_contribution,
            side_a_eligible_observation_ids=(
                second_contribution.side_a_eligible_observation_ids
            ),
            side_a_observation_ids=second_contribution.side_a_observation_ids,
        )
        with self.assertRaisesRegex(DomainValidationError, "contributions disagree"):
            replace(
                score,
                contributions=(forged_contribution, second_contribution),
            )
        with self.assertRaisesRegex(DomainValidationError, "contributions disagree"):
            replace(
                score,
                contributions=(
                    replace(
                        first_contribution,
                        metric_definition_id="profile-metric-definition-v1:forged",
                    ),
                    second_contribution,
                ),
            )

    def test_audit_bindings_baseline_and_fallback_graph_are_fail_closed(self) -> None:
        profile_a, profile_b = _profiles(
            _history("player-a", 6, color=ProfileColor.WHITE, outcome=ProfileOutcome.WIN),
            _history("player-b", 6, color=ProfileColor.BLACK, outcome=ProfileOutcome.LOSS),
        )
        score = score_player_matchup(profile_a, profile_b, _score_config())
        opening = score.opening_paths[0]
        forged_prior = 8.0
        forged_reliability = opening.side_a_count / (
            opening.side_a_count + forged_prior
        )
        forged_opening = replace(
            opening,
            opening_prior_strength=forged_prior,
            side_a_smoothed_share=1.0,
            side_b_smoothed_share=1.0,
            compatibility_normalizer=1.0,
            reliability_weight=forged_reliability,
            compatibility_weight=forged_reliability,
        )
        with self.assertRaisesRegex(DomainValidationError, "opening audits"):
            replace(score, opening_paths=(forged_opening,))
        with self.assertRaisesRegex(DomainValidationError, "score audit disagrees"):
            replace(
                score,
                audit=replace(score.audit, event_id="target-event:forged"),
            )
        with self.assertRaisesRegex(DomainValidationError, "score audit disagrees"):
            replace(
                score,
                audit=replace(
                    score.audit,
                    fallback_reasons=tuple(
                        sorted((*score.audit.fallback_reasons, "forged_fallback"))
                    ),
                ),
            )
        with self.assertRaisesRegex(DomainValidationError, "exact v1"):
            replace(score.audit, formula="softmax(forged)")

        draw_a, draw_b = _profiles(
            _history("player-a", 3, color=ProfileColor.WHITE, outcome=ProfileOutcome.DRAW),
            _history("player-b", 3, color=ProfileColor.BLACK, outcome=ProfileOutcome.DRAW),
        )
        zero = score_player_matchup(draw_a, draw_b, _score_config())
        rating_a, rating_b = zero.audit.baseline_rating_evidence
        forged_rating_a = replace(
            rating_a,
            evidence_id="rating:forged:player-a",
            value=1800.0,
        )
        forged_audit = replace(
            zero.audit,
            baseline_rating_evidence=(forged_rating_a, rating_b),
            baseline_rating_evidence_ids=(forged_rating_a.evidence_id, rating_b.evidence_id),
            baseline_rating_values=(forged_rating_a.value, rating_b.value),
        )
        forged_baseline = rating_only_probabilities(1800.0, rating_b.value, zero.config)
        with self.assertRaisesRegex(DomainValidationError, "score audit disagrees"):
            replace(
                zero,
                baseline_probabilities=forged_baseline,
                adjusted_probabilities=replace(forged_baseline),
                audit=forged_audit,
            )

    def test_cross_profile_rating_collisions_and_aggregate_lineage_are_bounded(self) -> None:
        history_a = _history(
            "player-a",
            10,
            color=ProfileColor.WHITE,
            outcome=ProfileOutcome.WIN,
        )
        history_b = list(
            _history(
                "player-b",
                10,
                color=ProfileColor.BLACK,
                outcome=ProfileOutcome.LOSS,
            )
        )
        assert history_a[0].player_rating_evidence is not None
        assert history_b[0].player_rating_evidence is not None
        history_b[0] = replace(
            history_b[0],
            player_rating_evidence=replace(
                history_b[0].player_rating_evidence,
                evidence_id=history_a[0].player_rating_evidence.evidence_id,
            ),
        )
        collision_a, collision_b = _profiles(history_a, tuple(history_b))
        with self.assertRaisesRegex(DomainValidationError, "ID collision"):
            score_player_matchup(collision_a, collision_b, _score_config())

        bounded_a, bounded_b = _profiles(
            _history("player-a", 10, color=ProfileColor.WHITE, outcome=ProfileOutcome.WIN),
            _history("player-b", 10, color=ProfileColor.BLACK, outcome=ProfileOutcome.LOSS),
        )
        with patch(
            "probability_lab.matchup_scoring._opening_path_audits"
        ) as audit_builder, patch(
            "probability_lab.matchup_scoring._matchup_contributions"
        ) as contribution_builder:
            with self.assertRaisesRegex(DomainValidationError, "preflight aggregate lineage"):
                score_player_matchup(
                    bounded_a,
                    bounded_b,
                    _score_config(max_work=100),
                )
            audit_builder.assert_not_called()
            contribution_builder.assert_not_called()


if __name__ == "__main__":
    unittest.main()
