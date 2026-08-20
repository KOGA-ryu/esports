from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import math
import unittest
from unittest.mock import patch

from probability_lab.domain import DomainValidationError
from probability_lab.player_profiles import (
    ARITHMETIC_MEAN_AGGREGATION,
    MeasurementStatus,
    NORMALIZED_CONTROL_POLICY,
    OpeningEvidence,
    OpeningFrequency,
    OpeningStatus,
    PlayEnvironment,
    PlayerProfileConfig,
    PlayerProfileObservation,
    PlayerProfileTarget,
    ProfileColor,
    ProfileMeasurement,
    ProfileMetricSpec,
    ProfileOutcome,
    ProfileSegmentKey,
    RatingEvidence,
    compile_player_profile,
    compile_walk_forward_profiles,
)


T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
METRIC_VOCABULARY = "metric-vocabulary:test-v1"
GAME_AUTHORITY = "game-authority:test-v1"
RATING_AUTHORITY = "rating-authority:test-v1"
RATING_POOL = "rating-pool:test-blitz-v1"
RATING_CONTEXT = "rating-context:test-v1"
COMPETITION_CONTEXT = "competition-context:test-v1"
OPENING_VOCABULARY = "opening-vocabulary:test-v1"
OPENING_CORPUS = "opening-corpus:test-v1"
OPENING_CLASSIFIER = "opening-classifier:test-v1"


def _metric_spec() -> ProfileMetricSpec:
    return ProfileMetricSpec(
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
        phases=("opening", "middlegame", "endgame"),
    )


def _config(*, prior: float = 2.0) -> PlayerProfileConfig:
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
        metric_specs=(_metric_spec(),),
        global_prior_strength=prior,
        segment_prior_strength=prior,
    )


def _rating(
    subject: str,
    event_id: str,
    start: datetime,
    value: float = 1500.0,
    *,
    normalized_control_id: str = "blitz",
) -> RatingEvidence:
    return RatingEvidence(
        subject_player_id=subject,
        value=value,
        evidence_id=f"rating:{event_id}:{subject}",
        source_authority_id=RATING_AUTHORITY,
        rating_pool_id=RATING_POOL,
        competition_context_id=RATING_CONTEXT,
        normalized_control_policy_id=NORMALIZED_CONTROL_POLICY,
        normalized_control_id=normalized_control_id,
        as_of_utc=start - timedelta(minutes=1),
    )


def _opening(
    *,
    status: OpeningStatus = OpeningStatus.CLASSIFIED,
    path: tuple[str, ...] = ("sicilian", "sicilian.najdorf"),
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


def _measurements(
    *,
    opening: tuple[MeasurementStatus, float | None, str | None] = (
        MeasurementStatus.OBSERVED,
        0.2,
        None,
    ),
) -> tuple[ProfileMeasurement, ...]:
    result: list[ProfileMeasurement] = []
    for phase in ("opening", "middlegame", "endgame"):
        status, value, reason = opening if phase == "opening" else (
            MeasurementStatus.OBSERVED,
            0.2,
            None,
        )
        result.append(
            ProfileMeasurement(
                metric_name="severe_error_rate",
                phase=phase,
                status=status,
                numerator=value,
                denominator=1.0 if value is not None else None,
                value=value,
                reason=reason,
            )
        )
    return tuple(result)


def _observation(
    index: int,
    *,
    player: str = "player-a",
    opponent: str | None = None,
    event_id: str | None = None,
    source_record_id: str | None = None,
    start_hours: float | None = None,
    duration_hours: float = 0.5,
    normalized_control_id: str = "blitz",
    color: ProfileColor = ProfileColor.WHITE,
    outcome: ProfileOutcome = ProfileOutcome.WIN,
    opening: OpeningEvidence | None = None,
    ratings: bool = True,
    measurements: tuple[ProfileMeasurement, ...] | None = None,
) -> PlayerProfileObservation:
    start = T0 + timedelta(hours=index if start_hours is None else start_hours)
    resolved_event_id = event_id or f"event:{index}:{player}"
    resolved_opponent = opponent or f"opponent-{index}"
    return PlayerProfileObservation(
        source_record_id=source_record_id or f"source-{player}-{index}",
        event_id=resolved_event_id,
        source_authority_id=GAME_AUTHORITY,
        player_id=player,
        opponent_id=resolved_opponent,
        event_start_utc=start,
        observed_at_utc=start + timedelta(hours=duration_hours),
        environment=PlayEnvironment.ONLINE,
        competition_context_id=COMPETITION_CONTEXT,
        rated=True,
        normalized_control_policy_id=NORMALIZED_CONTROL_POLICY,
        normalized_control_id=normalized_control_id,
        color=color,
        outcome=outcome,
        opening=opening or _opening(),
        player_rating_evidence=_rating(
            player,
            resolved_event_id,
            start,
            normalized_control_id=normalized_control_id,
        ) if ratings else None,
        opponent_rating_evidence=_rating(
            resolved_opponent,
            resolved_event_id,
            start,
            normalized_control_id=normalized_control_id,
        ) if ratings else None,
        measurements=_measurements() if measurements is None else measurements,
    )


def _target(
    hours: float,
    *,
    player: str = "player-a",
    opponent: str = "player-b",
    normalized_control_id: str = "blitz",
    color: ProfileColor = ProfileColor.WHITE,
) -> PlayerProfileTarget:
    start = T0 + timedelta(hours=hours)
    event_id = f"target-event:{hours}"
    return PlayerProfileTarget(
        target_id=f"target-{player}-{hours}",
        event_id=event_id,
        source_authority_id=GAME_AUTHORITY,
        player_id=player,
        opponent_id=opponent,
        event_start_utc=start,
        environment=PlayEnvironment.ONLINE,
        competition_context_id=COMPETITION_CONTEXT,
        rated=True,
        normalized_control_policy_id=NORMALIZED_CONTROL_POLICY,
        normalized_control_id=normalized_control_id,
        color=color,
        opening=_opening(status=OpeningStatus.MISSING, reason="pregame-unavailable"),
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
    )


class PlayerProfileTests(unittest.TestCase):
    def test_rating_evidence_must_be_strictly_before_event_start(self) -> None:
        observation = _observation(0)
        assert observation.player_rating_evidence is not None
        with self.assertRaisesRegex(DomainValidationError, "pregame"):
            replace(
                observation,
                player_rating_evidence=replace(
                    observation.player_rating_evidence,
                    as_of_utc=observation.event_start_utc,
                ),
            )

        target = _target(1.0)
        assert target.player_rating_evidence is not None
        with self.assertRaisesRegex(DomainValidationError, "pregame"):
            replace(
                target,
                player_rating_evidence=replace(
                    target.player_rating_evidence,
                    as_of_utc=target.event_start_utc,
                ),
            )

    def test_strict_pregame_boundary_excludes_overlap_equal_and_future(self) -> None:
        spec = _metric_spec()
        self.assertEqual(ARITHMETIC_MEAN_AGGREGATION, spec.aggregation)
        self.assertTrue(spec.definition_id.startswith("profile-metric-definition-v1:"))
        for forged in (
            {"aggregation": "median-v1"},
            {"lower_bound": math.nan},
            {"formula": ""},
            {"phases": ("opening", "opening")},
        ):
            with self.assertRaises(DomainValidationError):
                replace(spec, **forged)
        with self.assertRaisesRegex(DomainValidationError, "exact numerator"):
            replace(
                _config(),
                metric_specs=(replace(spec, formula="denominator / numerator"),),
            )
        complete = _observation(0, duration_hours=0.25)
        overlaps = _observation(1, start_hours=0.5, duration_hours=2.0)
        equal = _observation(2, start_hours=0.25, duration_hours=0.75)
        future = _observation(3, start_hours=2.0)
        profile = compile_player_profile(
            (future, equal, overlaps, complete),
            _target(1.0),
            _config(),
        )
        self.assertEqual((complete.observation_id,), profile.eligible_observation_ids)

    def test_segments_keep_counts_missingness_uncertainty_and_shrinkage(self) -> None:
        observed = _observation(0, measurements=_measurements())
        missing = _observation(
            1,
            measurements=_measurements(
                opening=(MeasurementStatus.MISSING, None, "engine-evidence-unavailable")
            ),
        )
        not_applicable = _observation(
            2,
            measurements=_measurements(
                opening=(MeasurementStatus.NOT_APPLICABLE, None, "phase-has-no-moves")
            ),
        )
        profile = compile_player_profile(
            (not_applicable, missing, observed),
            _target(4),
            _config(prior=2.0),
        )

        segment = ProfileSegmentKey(
            normalized_control_id="blitz",
            color=ProfileColor.WHITE,
            opening_path=("sicilian", "sicilian.najdorf"),
            phase="opening",
        )
        estimate = profile.estimate(segment, "severe_error_rate")
        self.assertIsNotNone(estimate)
        assert estimate is not None
        self.assertEqual(3, estimate.eligible_count)
        self.assertEqual(1, estimate.observed_count)
        self.assertEqual(1, estimate.missing_count)
        self.assertEqual(1, estimate.not_applicable_count)
        self.assertEqual(0.2, estimate.raw_mean)
        self.assertAlmostEqual(1.0 / 3.0, estimate.shrinkage_weight)
        self.assertIsNone(estimate.sample_standard_error)
        self.assertFalse(estimate.higher_is_better)
        self.assertNotEqual(estimate.raw_mean, estimate.posterior_mean)

        self.assertIs(estimate, profile.estimate_index[(segment, "severe_error_rate")])
        with self.assertRaises(TypeError):
            profile.estimate_index[(segment, "score")] = estimate  # type: ignore[index]
        ancestor = ProfileSegmentKey(
            normalized_control_id="blitz",
            color=ProfileColor.WHITE,
            opening_path=("sicilian",),
            phase="opening",
        )
        self.assertIsNone(profile.estimate(ancestor, "severe_error_rate"))

    def test_rating_adjustment_is_missing_when_pregame_ratings_are_missing(self) -> None:
        item = _observation(0, ratings=False)
        profile = compile_player_profile((item,), _target(2), _config())
        estimate = profile.estimate(ProfileSegmentKey(), "rating_residual")
        assert estimate is not None
        self.assertEqual(1, estimate.eligible_count)
        self.assertEqual(0, estimate.observed_count)
        self.assertEqual(1, estimate.missing_count)
        self.assertIsNone(estimate.raw_mean)
        self.assertEqual(0.0, estimate.shrinkage_weight)
        with self.assertRaisesRegex(DomainValidationError, "equal numerator"):
            ProfileMeasurement(
                "severe_error_rate",
                "opening",
                MeasurementStatus.OBSERVED,
                numerator=1.0,
                denominator=2.0,
                value=0.6,
            )
        with self.assertRaisesRegex(DomainValidationError, "reason"):
            ProfileMeasurement(
                "severe_error_rate",
                "opening",
                MeasurementStatus.MISSING,
            )

    def test_unseen_normalized_control_is_explicit_zero_weight_fallback(self) -> None:
        history = tuple(_observation(index) for index in range(4))
        profile = compile_player_profile(
            history,
            _target(10, normalized_control_id="rapid"),
            _config(),
        )
        segment = ProfileSegmentKey(
            normalized_control_id="rapid",
            color=ProfileColor.WHITE,
        )
        estimate = profile.estimate(segment, "score")
        overall = profile.estimate(ProfileSegmentKey(), "score")
        assert estimate is not None and overall is not None
        self.assertEqual(0, estimate.eligible_count)
        self.assertEqual(0.0, estimate.shrinkage_weight)
        self.assertEqual(overall.posterior_mean, estimate.posterior_mean)
        self.assertEqual((), profile.comparable_context_observation_ids)
        self.assertEqual((), profile.opening_frequencies)

    def test_future_mutation_does_not_change_prior_walk_forward_snapshots(self) -> None:
        observations = [
            _observation(
                index,
                measurements=_measurements(
                    opening=(MeasurementStatus.OBSERVED, index / 10, None)
                ),
            )
            for index in range(7)
        ]
        original = compile_walk_forward_profiles(observations, _config())
        changed = list(observations)
        changed[-2] = replace(
            changed[-2],
            outcome=ProfileOutcome.LOSS,
            opening=_opening(path=("queens-gambit",)),
            measurements=_measurements(
                opening=(MeasurementStatus.OBSERVED, 1.0, None)
            ),
        )
        mutated = compile_walk_forward_profiles(changed, _config())
        self.assertEqual(
            [item.snapshot_id for item in original[:-1]],
            [item.snapshot_id for item in mutated[:-1]],
        )
        self.assertNotEqual(original[-1].snapshot_id, mutated[-1].snapshot_id)

    def test_duplicate_conflict_and_invalid_metric_fail_closed(self) -> None:
        item = _observation(0)
        with self.assertRaisesRegex(DomainValidationError, "duplicate"):
            compile_player_profile((item, item), _target(2), _config())
        with self.assertRaisesRegex(DomainValidationError, "conflicting"):
            compile_player_profile(
                (item, replace(item, outcome=ProfileOutcome.LOSS)),
                _target(2),
                _config(),
            )
        undeclared = replace(
            item,
            measurements=(
                *item.measurements,
                ProfileMeasurement(
                    "unknown_metric",
                    "opening",
                    MeasurementStatus.OBSERVED,
                    numerator=0.2,
                    denominator=1.0,
                    value=0.2,
                ),
            ),
        )
        with self.assertRaisesRegex(DomainValidationError, "undeclared"):
            compile_player_profile((undeclared,), _target(2), _config())
        out_of_range = replace(
            item,
            measurements=(
                ProfileMeasurement(
                    "severe_error_rate",
                    "opening",
                    MeasurementStatus.OBSERVED,
                    numerator=1.1,
                    denominator=1.0,
                    value=1.1,
                ),
                *(measurement for measurement in item.measurements if measurement.phase != "opening"),
            ),
        )
        with self.assertRaisesRegex(DomainValidationError, "outside"):
            compile_player_profile((out_of_range,), _target(2), _config())
        with self.assertRaisesRegex(DomainValidationError, "omits explicit"):
            compile_player_profile((replace(item, measurements=()),), _target(2), _config())
        wrong_opening = replace(
            item.opening,
            opening_corpus_id="opening-corpus:wrong-v1",
        )
        with self.assertRaisesRegex(DomainValidationError, "opening identities"):
            compile_player_profile(
                (replace(item, opening=wrong_opening),),
                _target(2),
                _config(),
            )

    def test_reciprocal_perspectives_must_agree_but_may_share_source_evidence(self) -> None:
        white = _observation(
            0,
            player="white",
            opponent="black",
            event_id="event:shared-game",
            source_record_id="shared-pgn",
            outcome=ProfileOutcome.WIN,
        )
        black = _observation(
            0,
            player="black",
            opponent="white",
            event_id="event:shared-game",
            source_record_id="shared-pgn",
            color=ProfileColor.BLACK,
            outcome=ProfileOutcome.LOSS,
        )
        profile = compile_player_profile(
            (black, white),
            _target(2, player="white", opponent="black"),
            _config(),
        )
        self.assertEqual((white.observation_id,), profile.eligible_observation_ids)
        with self.assertRaisesRegex(DomainValidationError, "conflicting player perspectives"):
            compile_player_profile(
                (replace(black, outcome=ProfileOutcome.DRAW), white),
                _target(2, player="white", opponent="black"),
                _config(),
            )

    def test_deterministic_replay_is_independent_of_input_order(self) -> None:
        history = tuple(_observation(index) for index in range(8))
        first = compile_player_profile(history, _target(20), _config())
        second = compile_player_profile(reversed(history), _target(20), _config())
        self.assertEqual(first, second)
        self.assertEqual(first.snapshot_id, second.snapshot_id)
        estimate = first.estimates[0]
        for forged in (
            {"lower_bound": math.nan},
            {"posterior_mean": math.inf},
            {"eligible_observation_ids": estimate.eligible_observation_ids * 2},
        ):
            with self.assertRaises(DomainValidationError):
                replace(estimate, **forged)
        with self.assertRaisesRegex(DomainValidationError, "duplicate"):
            replace(first, estimates=(first.estimates[0], first.estimates[0]))
        frequency = first.opening_frequencies[0]
        for forged in (
            {"count": -1},
            {"observation_ids": frequency.observation_ids * 2},
        ):
            with self.assertRaises(DomainValidationError):
                replace(frequency, **forged)
        with self.assertRaisesRegex(DomainValidationError, "context identities"):
            replace(
                first,
                target=replace(
                    first.target,
                    source_authority_id="game-authority:forged-v1",
                ),
            )
        with self.assertRaisesRegex(DomainValidationError, "64-item bound"):
            ProfileSegmentKey(
                normalized_control_id="blitz",
                color=ProfileColor.WHITE,
                opening_path=(f"opening-{index}" for index in range(65)),
            )
        with self.assertRaises(DomainValidationError):
            _opening(status=OpeningStatus.UNKNOWN)
        with self.assertRaises(DomainValidationError):
            OpeningEvidence(
                status=OpeningStatus.CLASSIFIED,
                opening_vocabulary_id=OPENING_VOCABULARY,
                opening_corpus_id=OPENING_CORPUS,
                opening_classifier_id=OPENING_CLASSIFIER,
            )
        with self.assertRaisesRegex(DomainValidationError, "duplicate metric names"):
            replace(_config(), metric_specs=(_metric_spec(), _metric_spec()))

    def test_stream_and_explicit_lineage_bounds_fail_before_unbounded_work(self) -> None:
        with patch("probability_lab.player_profiles.MAX_PROFILE_OBSERVATIONS", 2):
            values = (_observation(index) for index in range(3))
            with self.assertRaisesRegex(DomainValidationError, "2-item bound"):
                compile_player_profile(values, _target(10), _config())
        with patch("probability_lab.player_profiles.MAX_WALK_FORWARD_OBSERVATIONS", 2):
            with self.assertRaisesRegex(DomainValidationError, "2-item bound"):
                compile_walk_forward_profiles(
                    (_observation(index) for index in range(3)),
                    _config(),
                )
        with patch("probability_lab.player_profiles.MAX_PROFILE_WORK", 10):
            with self.assertRaisesRegex(DomainValidationError, "segment/metric work"):
                compile_player_profile((_observation(0),), _target(10), _config())
        evidence = _rating("player-a", "event:rating", T0 + timedelta(hours=1))
        for forged in ({"value": math.nan}, {"value": -1.0}):
            with self.assertRaises(DomainValidationError):
                replace(evidence, **forged)
        observation = _observation(0)
        with self.assertRaisesRegex(DomainValidationError, "wrong subject"):
            replace(
                observation,
                player_rating_evidence=replace(
                    observation.player_rating_evidence,
                    subject_player_id="somebody-else",
                ),
            )

    def test_snapshot_recomputes_exact_segment_frequency_and_prior_graph(self) -> None:
        first_observation = _observation(
            0,
            opening=_opening(path=("sicilian", "sicilian.najdorf")),
        )
        second_observation = _observation(
            1,
            opening=_opening(path=("queens-gambit", "queens-gambit.declined")),
        )
        profile = compile_player_profile(
            (first_observation, second_observation),
            _target(4),
            _config(),
        )
        najdorf = profile.estimate(
            ProfileSegmentKey(
                normalized_control_id="blitz",
                color=ProfileColor.WHITE,
                opening_path=("sicilian", "sicilian.najdorf"),
                phase="opening",
            ),
            "severe_error_rate",
        )
        queens_gambit = profile.estimate(
            ProfileSegmentKey(
                normalized_control_id="blitz",
                color=ProfileColor.WHITE,
                opening_path=("queens-gambit", "queens-gambit.declined"),
                phase="opening",
            ),
            "severe_error_rate",
        )
        assert najdorf is not None and queens_gambit is not None
        swapped_estimate = replace(
            najdorf,
            eligible_observation_ids=queens_gambit.eligible_observation_ids,
            observation_ids=queens_gambit.observation_ids,
        )
        with self.assertRaisesRegex(DomainValidationError, "exact segment eligibility"):
            replace(
                profile,
                estimates=tuple(
                    swapped_estimate if item == najdorf else item
                    for item in profile.estimates
                ),
            )

        context_score = profile.estimate(
            ProfileSegmentKey(
                normalized_control_id="blitz",
                color=ProfileColor.WHITE,
            ),
            "score",
        )
        assert context_score is not None and context_score.raw_mean is not None
        forged_parent = context_score.parent_prior - 0.1
        forged_posterior = (
            context_score.shrinkage_weight * context_score.raw_mean
            + (1.0 - context_score.shrinkage_weight) * forged_parent
        )
        forged_context = replace(
            context_score,
            parent_prior=forged_parent,
            posterior_mean=forged_posterior,
        )
        with self.assertRaisesRegex(DomainValidationError, "prior chain"):
            replace(
                profile,
                estimates=tuple(
                    forged_context if item == context_score else item
                    for item in profile.estimates
                ),
            )

        first_frequency, second_frequency = profile.opening_frequencies
        swapped_frequencies = (
            replace(first_frequency, observation_ids=second_frequency.observation_ids),
            replace(second_frequency, observation_ids=first_frequency.observation_ids),
        )
        with self.assertRaisesRegex(DomainValidationError, "opening frequencies"):
            replace(profile, opening_frequencies=swapped_frequencies)

    def test_rating_evidence_ids_are_exact_content_collision_guarded(self) -> None:
        first_observation = _observation(0)
        second_observation = _observation(1)
        assert first_observation.player_rating_evidence is not None
        assert second_observation.player_rating_evidence is not None
        conflicting_rating = replace(
            second_observation.player_rating_evidence,
            evidence_id=first_observation.player_rating_evidence.evidence_id,
            value=1600.0,
        )
        with self.assertRaisesRegex(DomainValidationError, "ID collision"):
            compile_player_profile(
                (
                    first_observation,
                    replace(
                        second_observation,
                        player_rating_evidence=conflicting_rating,
                    ),
                ),
                _target(4),
                _config(),
            )

    def test_repeated_opening_nodes_and_aggregate_lineage_fail_closed(self) -> None:
        with self.assertRaisesRegex(DomainValidationError, "unique"):
            ProfileSegmentKey(
                normalized_control_id="blitz",
                color=ProfileColor.WHITE,
                opening_path=("sicilian", "sicilian"),
            )
        with self.assertRaisesRegex(DomainValidationError, "unique"):
            OpeningFrequency(
                status=OpeningStatus.CLASSIFIED,
                terminal_path=("sicilian", "sicilian"),
                count=1,
                observation_ids=("observation:one",),
            )
        profile = compile_player_profile(
            tuple(_observation(index) for index in range(3)),
            _target(5),
            _config(),
        )
        with patch("probability_lab.player_profiles.MAX_PROFILE_WORK", 20):
            with self.assertRaisesRegex(DomainValidationError, "aggregate lineage"):
                replace(profile)

    def test_snapshot_exclusion_partitions_reconstruct_counts_and_identities(self) -> None:
        eligible = _observation(0, duration_hours=0.25)
        not_prior = _observation(1)
        foreign = _observation(0, player="player-foreign")
        profile = compile_player_profile(
            (not_prior, foreign, eligible),
            _target(1),
            _config(),
        )
        self.assertEqual(3, profile.input_observation_count)
        self.assertEqual(1, profile.foreign_perspective_count)
        self.assertEqual(1, profile.not_strictly_prior_count)
        self.assertEqual(
            (foreign.observation_id,),
            profile.foreign_perspective_observation_ids,
        )
        self.assertEqual(
            (not_prior.observation_id,),
            profile.not_strictly_prior_observation_ids,
        )
        for field_name, value in (
            ("input_observation_count", 2),
            ("foreign_perspective_count", 0),
            ("not_strictly_prior_count", 0),
        ):
            with self.assertRaisesRegex(DomainValidationError, "disagrees with"):
                replace(profile, **{field_name: value})
        with self.assertRaisesRegex(DomainValidationError, "input observation IDs"):
            replace(
                profile,
                foreign_perspective_observations=(),
                foreign_perspective_count=0,
                input_observation_count=2,
            )
        with self.assertRaisesRegex(DomainValidationError, "foreign-perspective partition"):
            replace(
                profile,
                foreign_perspective_observations=(not_prior,),
                not_strictly_prior_observations=(foreign,),
            )

    def test_same_event_is_unconditionally_excluded_and_exactly_audited(self) -> None:
        history = _observation(0, duration_hours=0.25)
        target_game = _observation(1, duration_hours=0.25)
        shifted_target = replace(
            _target(10, opponent=target_game.opponent_id),
            event_id=target_game.event_id,
        )
        profile = compile_player_profile(
            (target_game, history),
            shifted_target,
            _config(),
        )

        self.assertEqual((history.observation_id,), profile.eligible_observation_ids)
        self.assertEqual(1, profile.same_event_count)
        self.assertEqual(
            (target_game.observation_id,),
            profile.same_event_observation_ids,
        )
        self.assertEqual((target_game,), profile.same_event_observations)
        self.assertEqual(profile.snapshot_id, replace(profile).snapshot_id)

        with self.assertRaisesRegex(DomainValidationError, "same_event_count"):
            replace(profile, same_event_count=0)
        wrong_event = replace(target_game, event_id="event:not-the-target")
        with self.assertRaisesRegex(DomainValidationError, "same-event partition"):
            replace(
                profile,
                same_event_observations=(wrong_event,),
                input_observation_ids=tuple(
                    sorted((history.observation_id, wrong_event.observation_id))
                ),
            )
        with self.assertRaisesRegex(DomainValidationError, "target event"):
            replace(
                profile,
                eligible_observations=(history, target_game),
                eligible_observation_ids=tuple(
                    sorted((history.observation_id, target_game.observation_id))
                ),
                same_event_observations=(),
                same_event_count=0,
            )

        changed_target_game = replace(target_game, outcome=ProfileOutcome.LOSS)
        changed = compile_player_profile(
            (history, changed_target_game),
            shifted_target,
            _config(),
        )
        self.assertNotEqual(
            profile.same_event_observation_ids,
            changed.same_event_observation_ids,
        )
        self.assertEqual(profile.snapshot_id, changed.snapshot_id)
        self.assertEqual(
            profile.eligible_observation_ids,
            changed.eligible_observation_ids,
        )


if __name__ == "__main__":
    unittest.main()
