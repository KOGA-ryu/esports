from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import unittest

from probability_lab.canonical import semantic_id
from probability_lab.performance import (
    PerformancePosition,
    ValidatedPerformanceGame,
    derive_performance_game,
)
from probability_lab.player_profiles import (
    NORMALIZED_CONTROL_POLICY,
    OpeningEvidence,
    OpeningStatus,
    PlayEnvironment,
    PlayerProfileConfig,
    PlayerProfileTarget,
    ProfileColor,
    RatingEvidence,
    compile_player_profile,
)
from probability_lab.pregame_ratings import (
    CompactPregameRatingResolution,
    PregameRatingBounds,
    PregameRatingError,
    RatingAvailabilityPolicy,
    RatingCandidateDisposition,
    RatingEvidenceLineage,
    RatingMissingReason,
    RatingScope,
    WalkForwardRatingBatch,
    build_postgame_rating_observations,
    pregame_rating_context_id,
    pregame_rating_target,
    resolve_game_pregame_ratings,
    resolve_pregame_rating,
    resolve_walk_forward_pregame_ratings,
)
from probability_lab.stockfish import UciGame


T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _game(
    index: int,
    *,
    start_minutes: float | None = None,
    duration_minutes: float = 1.0,
    retrieved_minutes: float | None = None,
    white: str = "alpha",
    black: str | None = None,
    white_rating: int | None = None,
    black_rating: int = 1400,
    time_class: str = "blitz",
    time_control: str = "180+2",
    rated: bool = True,
    source_game_id: str | None = None,
) -> ValidatedPerformanceGame:
    source = source_game_id or f"game-{index:05d}"
    opponent = black or f"opponent-{index:05d}"
    start = T0 + timedelta(minutes=index * 3 if start_minutes is None else start_minutes)
    end = start + timedelta(minutes=duration_minutes)
    retrieved = (
        end + timedelta(seconds=30)
        if retrieved_minutes is None
        else T0 + timedelta(minutes=retrieved_minutes)
    )
    return ValidatedPerformanceGame(
        source_game_id=source,
        bundle_id=f"bundle-{source}",
        json_acquisition_id=f"json-{source}",
        pgn_acquisition_id=f"pgn-{source}",
        json_parser_version="json-parser-v2",
        pgn_parser_version="pgn-parser-v2",
        username=white.casefold(),
        canonical_game_url=f"https://example.invalid/{source}",
        start_time_utc=start,
        end_time_utc=end,
        json_source_retrieved_at_utc=retrieved,
        pgn_source_retrieved_at_utc=retrieved,
        start_time_source="fixture-utc",
        rated=rated,
        rules="chess",
        time_class=time_class,
        time_control=time_control,
        white_username=white,
        white_rating_postgame_observed=(1500 + index if white_rating is None else white_rating),
        black_username=opponent,
        black_rating_postgame_observed=black_rating,
        result="1-0",
        player_color="white",
        uci_game=UciGame(
            match_id=source,
            white_competitor_id=white.casefold(),
            black_competitor_id=opponent.casefold(),
            moves=("e2e4", "e7e5"),
        ),
    )


def _bounds(**overrides: int) -> PregameRatingBounds:
    values = {
        "max_games": 20,
        "max_observations": 40,
        "max_targets": 40,
        "max_candidate_checks": 2_000,
    }
    values.update(overrides)
    return PregameRatingBounds(**values)


def _analysis(game: ValidatedPerformanceGame):
    positions = tuple(
        PerformancePosition(
            source_game_id=game.source_game_id,
            position_index=index,
            fen=f"fixture-position-{index} {'w' if index % 2 == 0 else 'b'}",
            side_to_move="white" if index % 2 == 0 else "black",
            score_kind="cp",
            centipawns_white=0,
            mate_for_white=None,
            wdl_white=(250, 500, 250),
            best_move_uci=(game.uci_game.moves[index] if index < 2 else "g1f3"),
            depth=10,
            selective_depth=12,
            nodes=1_000,
            pv_uci=(game.uci_game.moves[index] if index < 2 else "g1f3"),
        )
        for index in range(3)
    )
    return derive_performance_game(
        game,
        positions,
        thresholds=(25_000, 50_000, 100_000),
        winning_expectation_millionths=750_000,
    )


class PregameRatingTests(unittest.TestCase):
    def test_compact_results_reject_forged_missing_reason_and_older_selection(self) -> None:
        old = _game(0, start_minutes=0, white_rating=1500)
        latest = _game(1, start_minutes=20, white_rating=1600)
        target = _game(2, start_minutes=40, white_rating=1700)
        result = resolve_walk_forward_pregame_ratings(
            (old, latest, target),
            availability_policy=RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED,
            bounds=_bounds(),
        )

        first_alpha = next(
            item
            for item in result.resolutions
            if item.target.source_game_id == old.source_game_id
            and item.target.subject_player_id == "alpha"
        )
        self.assertIs(
            first_alpha.missing_reason,
            RatingMissingReason.NO_STRICTLY_PRIOR_OBSERVATION,
        )
        with self.assertRaisesRegex(PregameRatingError, "missing reason disagrees"):
            replace(
                first_alpha,
                missing_reason=RatingMissingReason.NO_SUBJECT_OBSERVATION,
            )

        target_alpha = next(
            item
            for item in result.resolutions
            if item.target.source_game_id == target.source_game_id
            and item.target.subject_player_id == "alpha"
        )
        self.assertEqual(1600.0, target_alpha.evidence.value)
        older_observation = next(
            item
            for item in result.source_observations.observations
            if item.source_game_id == old.source_game_id
            and item.subject_player_id == "alpha"
        )
        forged_lineage = RatingEvidenceLineage(
            target=target_alpha.target,
            observation=older_observation,
            availability_policy=result.availability_policy,
            admitted_available_at_utc=older_observation.game_end_utc,
        )
        forged_resolution = replace(
            target_alpha,
            evidence=forged_lineage.rating_evidence,
            lineage=forged_lineage,
            audit=replace(
                target_alpha.audit,
                selected_observation_id=older_observation.observation_id,
            ),
        )
        forged_resolutions = tuple(
            forged_resolution if item is target_alpha else item
            for item in result.resolutions
        )
        with self.assertRaisesRegex(PregameRatingError, "deterministic source-batch replay"):
            replace(result, resolutions=forged_resolutions)

    def test_walk_forward_canonicalizes_participants_independent_of_color(self) -> None:
        games = (
            _game(0, white="zulu", black="alpha"),
            _game(1, white="zulu", black="alpha"),
        )

        result = resolve_walk_forward_pregame_ratings(
            games,
            availability_policy=RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED,
            bounds=_bounds(),
        )

        self.assertEqual(
            tuple(
                sorted(
                    result.resolutions,
                    key=lambda item: (
                        item.target.event_start_utc,
                        item.target.source_game_id,
                        item.target.subject_player_id,
                        item.target.target_id,
                    ),
                )
            ),
            result.resolutions,
        )

    def test_latest_prior_rating_excludes_target_equal_and_later_games(self) -> None:
        old = _game(0, start_minutes=0, white_rating=1501)
        latest = _game(1, start_minutes=20, white_rating=1517)
        equal = _game(2, start_minutes=39, duration_minutes=1, white_rating=1522)
        target = _game(3, start_minutes=40, white_rating=3999)
        later = _game(4, start_minutes=60, white_rating=1550)
        batch = build_postgame_rating_observations(
            (later, target, old, equal, latest),
            bounds=_bounds(),
        )
        target_row = pregame_rating_target(target, subject_player_id="alpha")
        result = resolve_pregame_rating(
            batch,
            target_row,
            availability_policy=RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED,
        )

        self.assertIsInstance(result.evidence, RatingEvidence)
        self.assertEqual(1517.0, result.evidence.value)
        self.assertEqual(latest.end_time_utc, result.evidence.as_of_utc)
        self.assertEqual(latest.source_game_id, result.lineage.observation.source_game_id)
        dispositions = {item.disposition for item in result.decisions}
        self.assertIn(RatingCandidateDisposition.TARGET_GAME, dispositions)
        self.assertIn(RatingCandidateDisposition.NOT_STRICTLY_PRIOR, dispositions)
        self.assertNotEqual(target.source_game_id, result.lineage.observation.source_game_id)

        # Changing the target game's own postgame field cannot change its target
        # identity or the selected pregame RatingEvidence.
        forged_target = replace(target, white_rating_postgame_observed=9999)
        forged_batch = build_postgame_rating_observations(
            (later, forged_target, old, equal, latest),
            bounds=_bounds(),
        )
        forged_result = resolve_pregame_rating(
            forged_batch,
            pregame_rating_target(forged_target, subject_player_id="alpha"),
            availability_policy=RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED,
        )
        self.assertEqual(target_row.target_id, forged_result.target.target_id)
        self.assertEqual(result.evidence, forged_result.evidence)

    def test_pool_and_exact_control_mismatches_fail_closed(self) -> None:
        rapid = _game(
            0,
            start_minutes=0,
            time_class="rapid",
            time_control="600",
        )
        wrong_blitz_control = _game(
            1,
            start_minutes=10,
            time_class="blitz",
            time_control="300",
        )
        target = _game(
            2,
            start_minutes=30,
            time_class="blitz",
            time_control="180+2",
        )
        batch = build_postgame_rating_observations(
            (target, rapid, wrong_blitz_control), bounds=_bounds()
        )
        result = resolve_pregame_rating(
            batch,
            pregame_rating_target(target, subject_player_id="alpha"),
            availability_policy=RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED,
        )

        self.assertIsNone(result.evidence)
        self.assertIs(
            result.missing_reason,
            RatingMissingReason.NO_STRICTLY_PRIOR_OBSERVATION,
        )
        dispositions = {item.disposition for item in result.decisions}
        self.assertIn(RatingCandidateDisposition.RATING_POOL_MISMATCH, dispositions)
        self.assertIn(RatingCandidateDisposition.CONTROL_MISMATCH, dispositions)

    def test_operational_availability_and_policy_context_cannot_be_interchanged(self) -> None:
        unavailable_prior = _game(
            0,
            start_minutes=0,
            retrieved_minutes=120,
            white_rating=1600,
        )
        target = _game(1, start_minutes=60)
        unavailable_batch = build_postgame_rating_observations(
            (unavailable_prior, target), bounds=_bounds()
        )
        target_row = pregame_rating_target(target, subject_player_id="alpha")
        retrospective = resolve_pregame_rating(
            unavailable_batch,
            target_row,
            availability_policy=RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED,
        )
        operational_missing = resolve_pregame_rating(
            unavailable_batch,
            target_row,
            availability_policy=RatingAvailabilityPolicy.OPERATIONAL_SOURCE,
        )
        self.assertEqual(1600.0, retrospective.evidence.value)
        self.assertIsNone(operational_missing.evidence)
        self.assertIs(
            operational_missing.missing_reason,
            RatingMissingReason.NOT_OPERATIONALLY_AVAILABLE,
        )

        available_prior = replace(
            unavailable_prior,
            json_source_retrieved_at_utc=T0 + timedelta(minutes=20),
            pgn_source_retrieved_at_utc=T0 + timedelta(minutes=20),
        )
        available_batch = build_postgame_rating_observations(
            (available_prior, target), bounds=_bounds()
        )
        retro_available = resolve_pregame_rating(
            available_batch,
            target_row,
            availability_policy=RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED,
        )
        operational = resolve_pregame_rating(
            available_batch,
            target_row,
            availability_policy=RatingAvailabilityPolicy.OPERATIONAL_SOURCE,
        )
        self.assertEqual(available_prior.end_time_utc, retro_available.evidence.as_of_utc)
        self.assertEqual(T0 + timedelta(minutes=20), operational.evidence.as_of_utc)
        self.assertNotEqual(retro_available.evidence.evidence_id, operational.evidence.evidence_id)
        self.assertNotEqual(
            retro_available.evidence.competition_context_id,
            operational.evidence.competition_context_id,
        )
        self.assertEqual(
            pregame_rating_context_id(
                target_row.scope,
                RatingAvailabilityPolicy.OPERATIONAL_SOURCE,
            ),
            operational.evidence.competition_context_id,
        )

        opening = OpeningEvidence(
            status=OpeningStatus.MISSING,
            opening_vocabulary_id="opening-vocabulary:test-v1",
            opening_corpus_id="opening-corpus:test-v1",
            opening_classifier_id="opening-classifier:test-v1",
            reason="pregame-unavailable",
        )
        profile_target = PlayerProfileTarget(
            target_id="profile-target:test-v1",
            event_id=target_row.event_id,
            source_authority_id="profile-source:test-v1",
            player_id="alpha",
            opponent_id=target.black_username.casefold(),
            event_start_utc=target.start_time_utc,
            environment=PlayEnvironment.ONLINE,
            competition_context_id="profile-context:test-v1",
            rated=True,
            normalized_control_policy_id=NORMALIZED_CONTROL_POLICY,
            normalized_control_id=target_row.scope.normalized_control_id,
            color=ProfileColor.WHITE,
            opening=opening,
            player_rating_evidence=retro_available.evidence,
            opponent_rating_evidence=None,
        )
        config = PlayerProfileConfig(
            metric_vocabulary_id="metric-vocabulary:test-v1",
            source_authority_id="profile-source:test-v1",
            environment=PlayEnvironment.ONLINE,
            competition_context_id="profile-context:test-v1",
            rated=True,
            normalized_control_policy_id=NORMALIZED_CONTROL_POLICY,
            rating_authority_id=retro_available.evidence.source_authority_id,
            rating_pool_id=retro_available.evidence.rating_pool_id,
            rating_context_id=retro_available.evidence.competition_context_id,
            opening_vocabulary_id=opening.opening_vocabulary_id,
            opening_corpus_id=opening.opening_corpus_id,
            opening_classifier_id=opening.opening_classifier_id,
        )
        compile_player_profile((), profile_target, config)
        with self.assertRaisesRegex(ValueError, "normalized control disagrees with target"):
            replace(
                profile_target,
                normalized_control_id=semantic_id(
                    "normalized-control-v1",
                    {"time_class": "blitz", "time_control": "300"},
                ),
            )
        with self.assertRaisesRegex(ValueError, "rating identities disagree"):
            compile_player_profile(
                (),
                replace(profile_target, player_rating_evidence=operational.evidence),
                config,
            )

    def test_environment_boundary_and_ambiguous_latest_are_explicit(self) -> None:
        first = _game(0, start_minutes=0, duration_minutes=5, white_rating=1501)
        second = _game(1, start_minutes=1, duration_minutes=4, white_rating=1502)
        target = _game(2, start_minutes=20)
        batch = build_postgame_rating_observations((first, second, target), bounds=_bounds())
        target_row = pregame_rating_target(target, subject_player_id="alpha")
        ambiguous = resolve_pregame_rating(
            batch,
            target_row,
            availability_policy=RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED,
        )
        self.assertIsNone(ambiguous.evidence)
        self.assertIs(ambiguous.missing_reason, RatingMissingReason.AMBIGUOUS_LATEST)
        self.assertEqual(
            2,
            sum(
                item.disposition is RatingCandidateDisposition.AMBIGUOUS_LATEST
                for item in ambiguous.decisions
            ),
        )

        otb_scope = RatingScope(
            source_authority_id=target_row.scope.source_authority_id,
            rating_pool_id=target_row.scope.rating_pool_id,
            competition_context_id=semantic_id(
                "rating-competition-context-v1",
                {"environment": "otb", "rated": True, "rules": "chess"},
            ),
            environment=PlayEnvironment.OTB,
            normalized_control_policy_id=target_row.scope.normalized_control_policy_id,
            normalized_control_id=target_row.scope.normalized_control_id,
        )
        otb = resolve_pregame_rating(
            batch,
            replace(target_row, scope=otb_scope),
            availability_policy=RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED,
        )
        self.assertIsNone(otb.evidence)
        self.assertIs(otb.missing_reason, RatingMissingReason.NO_EXACT_SCOPE_OBSERVATION)

    def test_input_order_pair_helper_serialization_and_bounds_are_deterministic(self) -> None:
        games = tuple(_game(index) for index in range(4))
        bounds = _bounds()
        first = build_postgame_rating_observations(games, bounds=bounds)
        mixed = (_analysis(games[-1]), games[2], games[1], games[0])
        second = build_postgame_rating_observations(mixed, bounds=bounds)
        self.assertEqual(first, second)
        self.assertEqual(first.batch_id, second.batch_id)
        self.assertEqual(first.batch_id, first.to_mapping()["batch_id"])
        self.assertEqual(tuple(sorted(game.source_game_id for game in games)), first.source_game_ids)

        pair = resolve_game_pregame_ratings(
            first,
            games[-1],
            availability_policy=RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED,
        )
        self.assertEqual(games[-1].source_game_id, pair.source_game_id)
        self.assertEqual("alpha", pair.white.target.subject_player_id)
        self.assertEqual(games[-1].black_username.casefold(), pair.black.target.subject_player_id)
        self.assertTrue(pair.pair_id.startswith("game-pregame-rating-pair-v1:"))

        walk_first = resolve_walk_forward_pregame_ratings(
            games,
            availability_policy=RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED,
            bounds=bounds,
        )
        walk_second = resolve_walk_forward_pregame_ratings(
            reversed(games),
            availability_policy=RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED,
            bounds=bounds,
        )
        self.assertEqual(walk_first, walk_second)
        self.assertEqual(walk_first.walk_forward_id, walk_second.walk_forward_id)

        with self.assertRaisesRegex(PregameRatingError, "duplicate source_game_id"):
            build_postgame_rating_observations((games[0], games[0]), bounds=bounds)
        with self.assertRaisesRegex(PregameRatingError, "games exceeds"):
            build_postgame_rating_observations(
                games[:2],
                bounds=_bounds(max_games=1, max_observations=2, max_targets=2),
            )
        with self.assertRaisesRegex(PregameRatingError, "indexed-work bound"):
            resolve_walk_forward_pregame_ratings(
                games[:2],
                availability_policy=RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED,
                bounds=_bounds(
                    max_games=2,
                    max_observations=4,
                    max_targets=4,
                    max_candidate_checks=5,
                ),
            )

    def test_large_walk_forward_shape_is_linear_and_compact(self) -> None:
        game_count = 1_500
        games = tuple(_game(index) for index in range(game_count))
        bounds = PregameRatingBounds(
            max_games=game_count,
            max_observations=game_count * 2,
            max_targets=game_count * 2,
            max_candidate_checks=game_count * 6,
        )
        result = resolve_walk_forward_pregame_ratings(
            reversed(games),
            availability_policy=RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED,
            bounds=bounds,
        )

        self.assertIsInstance(result, WalkForwardRatingBatch)
        self.assertEqual(game_count * 2, len(result.resolutions))
        self.assertEqual(game_count * 6, result.indexed_work)
        self.assertTrue(
            all(isinstance(item, CompactPregameRatingResolution) for item in result.resolutions)
        )
        self.assertTrue(all("decisions" not in item.to_mapping() for item in result.resolutions))
        self.assertIsNone(result.resolutions[0].evidence)
        self.assertEqual(1500.0, result.resolutions[2].evidence.value)


if __name__ == "__main__":
    unittest.main()
