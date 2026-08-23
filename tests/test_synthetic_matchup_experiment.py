from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from probability_lab.domain import Outcome
from probability_lab.synthetic_matchup_experiment import (
    MAX_SYNTHETIC_MATCHUP_ROWS,
    SyntheticMatchupExperimentCorpus,
    SyntheticMatchupExperimentError,
    SyntheticMatchupExperimentResult,
    SyntheticMatchupSimulationPolicy,
    build_synthetic_matchup_experiment_corpus,
    build_synthetic_matchup_experiment_result,
    default_synthetic_matchup_simulation_policy,
    load_synthetic_matchup_simulation_policy,
    parse_synthetic_matchup_experiment_corpus,
    render_synthetic_matchup_experiment_corpus_bytes,
    render_synthetic_matchup_simulation_policy_bytes,
    validate_synthetic_matchup_experiment_corpus_bytes,
    validate_synthetic_matchup_simulation_policy_bytes,
)
from test_matchup_experiment_seal import _seal


SEED = hashlib.sha256(b"probability-lab-synthetic-rehearsal-v1").hexdigest()


def _policy(seal, *, development: int = 80, evaluation: int = 40):
    return default_synthetic_matchup_simulation_policy(
        seal,
        seed_sha256=SEED,
        development_game_count=development,
        evaluation_game_count=evaluation,
    )


class SyntheticMatchupExperimentTests(unittest.TestCase):
    def test_deterministic_under_equivalent_player_and_unit_order(self) -> None:
        first_seal = _seal(player_order=("alpha", "beta"))
        second_seal = _seal(
            player_order=("beta", "alpha"),
            unit_order_reversed=True,
        )
        first = build_synthetic_matchup_experiment_corpus(
            first_seal,
            _policy(first_seal),
        )
        second = build_synthetic_matchup_experiment_corpus(
            second_seal,
            _policy(second_seal),
        )

        self.assertEqual(first.corpus_id, second.corpus_id)
        self.assertEqual(first.rows, second.rows)
        self.assertEqual(
            render_synthetic_matchup_experiment_corpus_bytes(first),
            render_synthetic_matchup_experiment_corpus_bytes(second),
        )

    def test_seed_changes_truth_schedule_outcomes_and_identity(self) -> None:
        seal = _seal()
        first = build_synthetic_matchup_experiment_corpus(seal, _policy(seal))
        changed_policy = replace(
            _policy(seal),
            seed_sha256=hashlib.sha256(b"other-seed").hexdigest(),
        )
        second = build_synthetic_matchup_experiment_corpus(seal, changed_policy)

        self.assertNotEqual(first.corpus_id, second.corpus_id)
        self.assertNotEqual(first.player_truths, second.player_truths)
        self.assertNotEqual(first.rows, second.rows)

    def test_chronology_and_development_history_carry_into_evaluation(self) -> None:
        seal = _seal()
        corpus = build_synthetic_matchup_experiment_corpus(seal, _policy(seal))
        development = tuple(row for row in corpus.rows if row.split == "development")
        evaluation = tuple(row for row in corpus.rows if row.split == "evaluation")

        self.assertEqual(80, len(development))
        self.assertEqual(40, len(evaluation))
        self.assertTrue(
            all(
                seal.estimand.development_start_utc
                <= row.event_start_utc
                < row.game_end_utc
                <= seal.estimand.development_end_utc
                for row in development
            )
        )
        self.assertTrue(
            all(
                seal.estimand.evaluation_start_utc
                <= row.event_start_utc
                < row.game_end_utc
                <= seal.estimand.evaluation_end_utc
                for row in evaluation
            )
        )
        for row in corpus.rows:
            self.assertLess(row.feature_available_at_utc, row.event_start_utc)
            self.assertEqual(row.game_end_utc, row.outcome_observed_at_utc)
            for available in (
                row.white_rating_available_at_utc,
                row.black_rating_available_at_utc,
                row.white_history_available_at_utc,
                row.black_history_available_at_utc,
            ):
                if available is not None:
                    self.assertLess(available, row.event_start_utc)
        self.assertGreater(evaluation[0].white_prior_game_count, 0)
        self.assertGreater(evaluation[0].black_prior_game_count, 0)

    def test_same_time_or_future_pregame_evidence_is_rejected(self) -> None:
        seal = _seal()
        corpus = build_synthetic_matchup_experiment_corpus(seal, _policy(seal))
        row = next(
            item
            for item in corpus.rows
            if item.white_rating_status == "observed"
            and item.white_history_status == "observed"
        )
        with self.assertRaisesRegex(
            SyntheticMatchupExperimentError,
            "strictly pregame",
        ):
            replace(
                row,
                white_rating_available_at_utc=row.event_start_utc,
            )
        with self.assertRaisesRegex(
            SyntheticMatchupExperimentError,
            "strictly pregame",
        ):
            replace(
                row,
                white_history_available_at_utc=row.event_start_utc,
            )
        with self.assertRaisesRegex(
            SyntheticMatchupExperimentError,
            "chronology",
        ):
            replace(
                row,
                feature_available_at_utc=row.event_start_utc,
            )

    def test_missingness_is_explicit_and_never_mislabeled_observed(self) -> None:
        seal = _seal()
        policy = replace(
            _policy(seal),
            missing_rating_ppm=1_000_000,
            missing_history_ppm=1_000_000,
        )
        corpus = build_synthetic_matchup_experiment_corpus(seal, policy)

        self.assertTrue(
            all(
                row.white_rating_status == "synthetic_missing"
                and row.black_rating_status == "synthetic_missing"
                and row.white_observed_rating is None
                and row.black_observed_rating is None
                and row.observed_baseline_probabilities_ppm is None
                and row.white_rating_available_at_utc is None
                and row.black_rating_available_at_utc is None
                for row in corpus.rows
            )
        )
        self.assertEqual(0, corpus.coverage.slices[0].complete_pregame_input_count)
        for row in corpus.rows:
            for feature in row.feature_values:
                if feature.status != "observed":
                    self.assertIsNone(feature.observed_value_ppm)

    def test_external_outcome_or_replayed_row_forgery_is_rejected(self) -> None:
        seal = _seal()
        corpus = build_synthetic_matchup_experiment_corpus(seal, _policy(seal))
        mapping = json.loads(json.dumps(corpus.to_mapping()))
        mapping["rows"][0]["outcome"] = (
            Outcome.SIDE_B_WIN.value
            if corpus.rows[0].outcome is not Outcome.SIDE_B_WIN
            else Outcome.SIDE_A_WIN.value
        )
        with self.assertRaises(SyntheticMatchupExperimentError):
            parse_synthetic_matchup_experiment_corpus(mapping)

        rows = list(corpus.rows)
        rows[0] = replace(
            rows[0],
            outcome=(
                Outcome.SIDE_B_WIN
                if rows[0].outcome is not Outcome.SIDE_B_WIN
                else Outcome.SIDE_A_WIN
            ),
        )
        with self.assertRaisesRegex(
            SyntheticMatchupExperimentError,
            "complete deterministic replay",
        ):
            replace(corpus, rows=tuple(rows))

    def test_feature_policy_must_exactly_match_seal(self) -> None:
        seal = _seal()
        policy = _policy(seal)
        with self.assertRaisesRegex(
            SyntheticMatchupExperimentError,
            "exactly match",
        ):
            build_synthetic_matchup_experiment_corpus(
                seal,
                replace(policy, feature_coefficients=policy.feature_coefficients[:-1]),
            )

    def test_public_claims_are_explicitly_synthetic_and_path_private(self) -> None:
        seal = _seal()
        result = build_synthetic_matchup_experiment_result(seal, _policy(seal))
        mapping = result.to_mapping()

        self.assertEqual("synthetic-dry-run", mapping["mode"])
        self.assertTrue(mapping["claim_boundary"]["result_is_synthetic_rehearsal_only"])
        self.assertFalse(mapping["claim_boundary"]["real_evidence_retained"])
        self.assertFalse(mapping["claim_boundary"]["fit_artifact_retained"])
        self.assertFalse(mapping["claim_boundary"]["holdout_evidence_retained"])
        self.assertFalse(
            mapping["claim_boundary"]["network_execution_receipt_retained"]
        )
        self.assertFalse(
            mapping["corpus"]["coverage"]["raw_n_is_effective_n"]
        )
        self.assertFalse(
            mapping["corpus"]["coverage"]["effective_sample_size_estimated"]
        )
        self.assertEqual(
            "synthetic-rehearsal-only",
            mapping["corpus"]["readiness"]["status"],
        )
        self.assertIn(
            "synthetic_player_count_below_policy_minimum",
            mapping["corpus"]["readiness"]["structural_blockers"],
        )
        self.assertIn(
            "synthetic_evaluation_outcomes_visible_not_sealed",
            mapping["corpus"]["readiness"]["scientific_blockers"],
        )
        self.assertNotIn("/", json.dumps(mapping))

    def test_policy_and_corpus_bytes_are_strict_canonical_replays(self) -> None:
        seal = _seal()
        policy = _policy(seal, development=30, evaluation=15)
        corpus = build_synthetic_matchup_experiment_corpus(seal, policy)
        policy_raw = render_synthetic_matchup_simulation_policy_bytes(policy)
        corpus_raw = render_synthetic_matchup_experiment_corpus_bytes(corpus)

        self.assertEqual(
            policy,
            validate_synthetic_matchup_simulation_policy_bytes(policy_raw),
        )
        self.assertEqual(
            corpus,
            validate_synthetic_matchup_experiment_corpus_bytes(corpus_raw),
        )
        duplicate = policy_raw.replace(
            b'{"contract_version":',
            b'{"policy_id":"x","contract_version":',
            1,
        )
        with self.assertRaises(SyntheticMatchupExperimentError):
            validate_synthetic_matchup_simulation_policy_bytes(duplicate)
        with self.assertRaises(SyntheticMatchupExperimentError):
            validate_synthetic_matchup_simulation_policy_bytes(policy_raw[:-1])
        with self.assertRaises(SyntheticMatchupExperimentError):
            validate_synthetic_matchup_simulation_policy_bytes(
                policy_raw.replace(b'"development_game_count":30', b'"development_game_count":30.0')
            )
        with self.assertRaises(SyntheticMatchupExperimentError):
            validate_synthetic_matchup_simulation_policy_bytes(
                policy_raw.replace(
                    b'"development_game_count":30',
                    b'"development_game_count":999999999999999999999999999999999999',
                )
            )
        with self.assertRaises(SyntheticMatchupExperimentError):
            validate_synthetic_matchup_simulation_policy_bytes(
                policy_raw.replace(b'"development_game_count":30', b'"development_game_count":NaN')
            )

    def test_bounds_fail_before_generation(self) -> None:
        seal = _seal()
        policy = _policy(seal)
        with self.assertRaisesRegex(SyntheticMatchupExperimentError, "preflight bound"):
            replace(
                policy,
                development_game_count=MAX_SYNTHETIC_MATCHUP_ROWS,
                evaluation_game_count=1,
            )

    def test_object_new_cannot_emit_policy_corpus_or_result(self) -> None:
        seal = _seal()
        policy = _policy(seal)
        corpus = build_synthetic_matchup_experiment_corpus(seal, policy)

        forged_policy = object.__new__(SyntheticMatchupSimulationPolicy)
        for name in SyntheticMatchupSimulationPolicy.__dataclass_fields__:
            object.__setattr__(forged_policy, name, getattr(policy, name))
        object.__setattr__(forged_policy, "seed_sha256", "0")
        with self.assertRaises(SyntheticMatchupExperimentError):
            forged_policy.to_mapping()

        forged_corpus = object.__new__(SyntheticMatchupExperimentCorpus)
        for name in SyntheticMatchupExperimentCorpus.__dataclass_fields__:
            object.__setattr__(forged_corpus, name, getattr(corpus, name))
        object.__setattr__(forged_corpus, "rows", corpus.rows[:-1])
        with self.assertRaises(SyntheticMatchupExperimentError):
            forged_corpus.to_mapping()
        with self.assertRaises(SyntheticMatchupExperimentError):
            forged_corpus.corpus_id  # noqa: B018

        forged_result = object.__new__(SyntheticMatchupExperimentResult)
        object.__setattr__(forged_result, "corpus", forged_corpus)
        with self.assertRaises(SyntheticMatchupExperimentError):
            forged_result.to_mapping()
        with self.assertRaises(SyntheticMatchupExperimentError):
            forged_result.result_id  # noqa: B018

    def test_coverage_is_exact_recomputation(self) -> None:
        seal = _seal()
        corpus = build_synthetic_matchup_experiment_corpus(seal, _policy(seal))
        slices = list(corpus.coverage.slices)
        slices[0] = replace(
            slices[0],
            largest_pair_game_count=slices[0].largest_pair_game_count - 1,
        )
        forged_coverage = replace(corpus.coverage, slices=tuple(slices))
        with self.assertRaisesRegex(
            SyntheticMatchupExperimentError,
            "complete deterministic replay",
        ):
            replace(corpus, coverage=forged_coverage)

    def test_real_shape_sizeable_run_is_balanced_and_lightweight(self) -> None:
        players = tuple(f"player-{index:02d}" for index in range(28))
        seal = _seal(player_order=players, unit_order_reversed=True)
        policy = _policy(seal, development=1_000, evaluation=500)
        result = build_synthetic_matchup_experiment_result(seal, policy)
        combined, development, evaluation = result.corpus.coverage.slices

        self.assertEqual(1_500, combined.row_count)
        self.assertEqual(1_000, development.row_count)
        self.assertEqual(500, evaluation.row_count)
        self.assertEqual(28, combined.unique_player_count)
        self.assertEqual(378, combined.unique_pair_count)
        self.assertLess(combined.largest_player_game_share_ppm, 100_000)
        self.assertLess(combined.largest_pair_game_share_ppm, 10_000)
        self.assertFalse(result.corpus.coverage.to_mapping()["raw_n_is_effective_n"])
        readiness = result.to_mapping()["corpus"]["readiness"]
        self.assertEqual("blocked", readiness["structural_gate_status"])
        self.assertIn(
            "synthetic_player_count_below_policy_minimum",
            readiness["structural_blockers"],
        )

    def test_structural_gates_can_pass_without_becoming_empirical_evidence(self) -> None:
        players = tuple(f"player-{index:02d}" for index in range(32))
        seal = _seal(player_order=players)
        policy = replace(
            _policy(seal, development=1_500, evaluation=500),
            missing_rating_ppm=0,
            missing_history_ppm=0,
        )
        readiness = build_synthetic_matchup_experiment_result(
            seal,
            policy,
        ).to_mapping()["corpus"]["readiness"]

        self.assertEqual("passed", readiness["structural_gate_status"])
        self.assertEqual([], readiness["structural_blockers"])
        self.assertEqual("synthetic-rehearsal-only", readiness["status"])
        self.assertIn("real_evidence_not_consumed", readiness["scientific_blockers"])

    def test_policy_loader_requires_direct_mode_0600_file(self) -> None:
        seal = _seal()
        policy = _policy(seal)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = root / "synthetic-policy.json"
            path.write_bytes(render_synthetic_matchup_simulation_policy_bytes(policy))
            path.chmod(0o600)
            self.assertEqual(policy, load_synthetic_matchup_simulation_policy(path))
            alias = root / "alias.json"
            alias.symlink_to(path)
            with self.assertRaises(SyntheticMatchupExperimentError):
                load_synthetic_matchup_simulation_policy(alias)
            path.chmod(0o644)
            with self.assertRaises(SyntheticMatchupExperimentError):
                load_synthetic_matchup_simulation_policy(path)


if __name__ == "__main__":
    unittest.main()
