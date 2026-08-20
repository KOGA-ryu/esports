from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from probability_lab import cohort_training as cohort_training_module
from probability_lab.cohort_training import (
    CohortTrainingChronologyMode,
    CohortTrainingError,
    build_cohort_matchup_training_dataset,
    build_cohort_matchup_training_dataset_from_file,
)
from probability_lab.matchup_training import MatchupChronologyMode
from probability_lab.pregame_ratings import (
    chesscom_normalized_control_id,
    pregame_rating_context_id,
)


UTC = timezone.utc
START = datetime(2026, 8, 1, tzinfo=UTC)
END = datetime(2026, 9, 1, tzinfo=UTC)


def _semantic(prefix: str, digit: str) -> str:
    return f"{prefix}:{digit * 64}"


def _vocabulary(*, suffix: str = "v1") -> SimpleNamespace:
    return SimpleNamespace(
        metric_vocabulary_id=f"metric-vocabulary:test-{suffix}",
        opening_vocabulary_id=f"opening-vocabulary:test-{suffix}",
        opening_corpus_id=f"opening-corpus:test-{suffix}",
        opening_classifier_id=f"opening-classifier:test-{suffix}",
        metric_specs=(),
    )


def _profile(
    username: str,
    digit: str,
    *,
    vocabulary: SimpleNamespace,
) -> SimpleNamespace:
    return SimpleNamespace(
        artifact_id=_semantic("player-profile-evidence-artifact-v1", digit),
        profile_batch=SimpleNamespace(
            vocabulary=vocabulary,
            selection=SimpleNamespace(tracked_username=username),
        ),
        verified_game_count=7,
        included_game_count=6,
        excluded_game_count=1,
    )


class _Dataset:
    dataset_id = _semantic("matchup-chronological-dataset-v1", "d")

    def __init__(self) -> None:
        self.features: tuple[object, ...] = ()
        self.context: object | None = None
        self.policy: object | None = None

    def to_mapping(self) -> dict[str, object]:
        assert self.context is not None
        assert self.policy is not None
        return {
            "context": self.context.to_mapping(),
            "counts": {
                "admitted_rows": 1,
                "blocked_candidates": 1,
                "candidate_events": 2,
                "feature_cells": len(self.features),
                "observation_views": 4,
                "outcomes": {"draw": 1, "side_a_win": 0, "side_b_win": 0},
            },
            "dataset_id": self.dataset_id,
            "features": [item.to_mapping() for item in self.features],
            "policy": self.policy.to_mapping(),
            "readiness": {
                "admitted_row_count": 1,
                "blocked_candidate_count": 1,
                "blockers": ["missing-pregame-rating"],
                "candidate_count": 2,
                "outcome_counts": {
                    "draw": 1,
                    "side_a_win": 0,
                    "side_b_win": 0,
                },
                "status": "rows_constructed",
            },
            "summary_blocker_counts": {"missing-pregame-rating": 1},
        }


class _Adapter:
    def __init__(self) -> None:
        self.dataset = _Dataset()
        self.build_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
        self.write_calls: list[tuple[Path, object]] = []

    def build(self, artifacts: tuple[object, ...], **kwargs: object) -> _Dataset:
        self.build_calls.append((artifacts, kwargs))
        self.dataset.features = kwargs["features"]  # type: ignore[assignment]
        self.dataset.context = kwargs["context"]
        self.dataset.policy = kwargs["policy"]
        return self.dataset

    def render(self, dataset: object) -> bytes:
        return b'{"dataset":"chronological"}\n'

    def write(self, path: Path, dataset: object) -> SimpleNamespace:
        self.write_calls.append((path, dataset))
        return SimpleNamespace(
            status=SimpleNamespace(value="created"),
            path=path,
            dataset_id=self.dataset.dataset_id,
            sha256="e" * 64,
            byte_count=28,
        )


class CohortTrainingTests(unittest.TestCase):
    def _manifest(self, root: Path, usernames: tuple[str, ...]) -> SimpleNamespace:
        return SimpleNamespace(
            manifest_id=_semantic("chess-cohort-manifest-v1", "c"),
            output_directory=root,
            players=tuple(SimpleNamespace(username=item) for item in usernames),
        )

    def test_next_gate_reports_nonvarying_development_features(self) -> None:
        base = {
            "counts": {
                "admitted_rows": 2,
                "candidate_events": 2,
                "outcomes": {"draw": 2, "side_a_win": 0, "side_b_win": 0},
            },
            "features": [{"metric_name": "mean_wdl_loss"}],
            "rows": [
                {"feature_values": {"mean_wdl_loss": 0.0}},
                {"feature_values": {"mean_wdl_loss": 0.0}},
            ],
        }

        constant = cohort_training_module._development_fit_gate(base)
        self.assertIn("nonvarying_development_features", constant["blockers"])
        self.assertEqual(
            ["mean_wdl_loss"],
            constant["nonvarying_feature_names"],
        )

        varied = cohort_training_module._development_fit_gate(
            {
                **base,
                "rows": [
                    {"feature_values": {"mean_wdl_loss": 0.0}},
                    {"feature_values": {"mean_wdl_loss": 0.1}},
                ],
            }
        )
        self.assertNotIn("nonvarying_development_features", varied["blockers"])
        self.assertEqual([], varied["nonvarying_feature_names"])

    def test_dry_run_rebuilds_each_profile_once_and_freezes_exact_context(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            manifest = self._manifest(root, ("beta", "alpha", "gamma"))
            vocabulary = _vocabulary()
            profiles = {
                "beta": _profile("beta", "3", vocabulary=vocabulary),
                "alpha": _profile("alpha", "1", vocabulary=vocabulary),
                "gamma": _profile("gamma", "2", vocabulary=vocabulary),
            }
            adapter = _Adapter()

            def rebuild(_manifest: object, username: str, **_kwargs: object) -> object:
                return profiles[username]

            with (
                patch(
                    "probability_lab.cohort_training.build_cohort_player_profile_evidence",
                    side_effect=rebuild,
                ) as build_profile,
                patch(
                    "probability_lab.cohort_training._DefaultMatchupTrainingAdapter",
                    return_value=adapter,
                ),
            ):
                result = build_cohort_matchup_training_dataset(
                    manifest,  # type: ignore[arg-type]
                    chronology_mode=(
                        CohortTrainingChronologyMode.RETROSPECTIVE_RESEARCH
                    ),
                    time_class="blitz",
                    time_control="300",
                    window_start_utc=START,
                    window_end_utc=END,
                    opening_book=object(),  # type: ignore[arg-type]
                )

        self.assertEqual(3, build_profile.call_count)
        self.assertEqual(
            ["beta", "alpha", "gamma"],
            [call.args[1] for call in build_profile.call_args_list],
        )
        self.assertEqual(1, len(adapter.build_calls))
        artifacts, arguments = adapter.build_calls[0]
        self.assertEqual(
            [profiles["alpha"], profiles["gamma"], profiles["beta"]],
            list(artifacts),
        )
        policy = arguments["policy"]
        config = arguments["profile_config"]
        context = arguments["context"]
        features = arguments["features"]
        self.assertEqual(
            MatchupChronologyMode.RETROSPECTIVE_RESEARCH,
            policy.chronology_mode,
        )
        self.assertEqual(
            pregame_rating_context_id(
                policy.rating_scope,
                MatchupChronologyMode.RETROSPECTIVE_RESEARCH.rating_policy,
            ),
            config.rating_context_id,
        )
        self.assertEqual(
            chesscom_normalized_control_id(
                time_class="blitz",
                time_control="300",
            ),
            context.normalized_control_id,
        )
        self.assertEqual(["rating_residual"], [item.metric_name for item in features])
        self.assertEqual([], adapter.write_calls)

        payload = result.to_mapping()
        self.assertEqual("dry-run-read-only", payload["mode"])
        self.assertEqual("retrospective-research", payload["chronology_mode"])
        self.assertEqual(
            ["beta", "alpha", "gamma"],
            [item["username"] for item in payload["profiles"]],
        )
        self.assertEqual(
            {"admitted": 1, "blocked": 1},
            payload["dataset"]["dispositions"],
        )
        self.assertEqual(
            "rows_constructed",
            payload["dataset"]["readiness"]["status"],
        )
        self.assertEqual("not-requested", payload["output"]["status"])
        self.assertIn(
            "insufficient_reciprocal_examples",
            payload["next_gate"]["blockers"],
        )
        self.assertIn(
            "feature_variation_not_audited",
            payload["next_gate"]["blockers"],
        )
        self.assertFalse(payload["permissions"]["output_write_permission"])
        self.assertFalse(payload["permissions"]["fit_performed"])
        self.assertFalse(payload["permissions"]["scoring_performed"])
        self.assertEqual(0, payload["permissions"]["network_requests"])
        self.assertNotIn("probabilities", payload)

    def test_operational_write_publishes_only_the_canonical_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            manifest = self._manifest(root, ("alpha", "beta"))
            vocabulary = _vocabulary()
            profiles = {
                "alpha": _profile("alpha", "1", vocabulary=vocabulary),
                "beta": _profile("beta", "2", vocabulary=vocabulary),
            }
            adapter = _Adapter()
            with (
                patch(
                    "probability_lab.cohort_training.build_cohort_player_profile_evidence",
                    side_effect=lambda _manifest, username, **_kwargs: profiles[username],
                ),
                patch(
                    "probability_lab.cohort_training._DefaultMatchupTrainingAdapter",
                    return_value=adapter,
                ),
            ):
                result = build_cohort_matchup_training_dataset(
                    manifest,  # type: ignore[arg-type]
                    chronology_mode=CohortTrainingChronologyMode.OPERATIONAL_REPLAY,
                    time_class="blitz",
                    time_control="300",
                    window_start_utc=START,
                    window_end_utc=END,
                    write_output=True,
                    opening_book=object(),  # type: ignore[arg-type]
                )

        _, arguments = adapter.build_calls[0]
        policy = arguments["policy"]
        config = arguments["profile_config"]
        self.assertEqual(MatchupChronologyMode.OPERATIONAL_REPLAY, policy.chronology_mode)
        self.assertEqual(
            pregame_rating_context_id(
                policy.rating_scope,
                MatchupChronologyMode.OPERATIONAL_REPLAY.rating_policy,
            ),
            config.rating_context_id,
        )
        expected_path = root / f"matchup-chronological-dataset-{'d' * 64}.json"
        self.assertEqual([(expected_path, adapter.dataset)], adapter.write_calls)
        payload = result.to_mapping()
        self.assertEqual("canonical-dataset-publication", payload["mode"])
        self.assertEqual("created", payload["output"]["status"])
        self.assertTrue(payload["permissions"]["output_write_permission"])
        self.assertFalse(payload["permissions"]["database_writes"])

    def test_at_least_two_players_are_required_before_reconstruction(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = self._manifest(Path(directory).resolve(), ("alpha",))
            with patch(
                "probability_lab.cohort_training.build_cohort_player_profile_evidence"
            ) as build_profile:
                with self.assertRaisesRegex(CohortTrainingError, "at least two players"):
                    build_cohort_matchup_training_dataset(
                        manifest,  # type: ignore[arg-type]
                        chronology_mode=(
                            CohortTrainingChronologyMode.RETROSPECTIVE_RESEARCH
                        ),
                        time_class="blitz",
                        time_control="300",
                        window_start_utc=START,
                        window_end_utc=END,
                    )
            build_profile.assert_not_called()

    def test_mixed_profile_vocabularies_fail_before_row_construction(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = self._manifest(Path(directory).resolve(), ("alpha", "beta"))
            profiles = {
                "alpha": _profile("alpha", "1", vocabulary=_vocabulary(suffix="a")),
                "beta": _profile("beta", "2", vocabulary=_vocabulary(suffix="b")),
            }
            adapter = _Adapter()
            with (
                patch(
                    "probability_lab.cohort_training.build_cohort_player_profile_evidence",
                    side_effect=lambda _manifest, username, **_kwargs: profiles[username],
                ),
                patch(
                    "probability_lab.cohort_training._DefaultMatchupTrainingAdapter",
                    return_value=adapter,
                ),
            ):
                with self.assertRaisesRegex(CohortTrainingError, "exact metric/opening"):
                    build_cohort_matchup_training_dataset(
                        manifest,  # type: ignore[arg-type]
                        chronology_mode=(
                            CohortTrainingChronologyMode.RETROSPECTIVE_RESEARCH
                        ),
                        time_class="blitz",
                        time_control="300",
                        window_start_utc=START,
                        window_end_utc=END,
                        opening_book=object(),  # type: ignore[arg-type]
                    )
        self.assertEqual([], adapter.build_calls)

    def test_file_boundary_requires_absolute_manifest_and_strict_loader(self) -> None:
        with self.assertRaisesRegex(CohortTrainingError, "absolute"):
            build_cohort_matchup_training_dataset_from_file(
                Path("manifest.json"),
                chronology_mode=CohortTrainingChronologyMode.RETROSPECTIVE_RESEARCH,
                time_class="blitz",
                time_control="300",
                window_start_utc=START,
                window_end_utc=END,
            )

        manifest_path = Path("/manifest.json")
        manifest = object()
        expected = object()
        with (
            patch(
                "probability_lab.cohort_training.load_cohort_manifest",
                return_value=manifest,
            ) as load,
            patch(
                "probability_lab.cohort_training.build_cohort_matchup_training_dataset",
                return_value=expected,
            ) as build,
        ):
            result = build_cohort_matchup_training_dataset_from_file(
                manifest_path,
                chronology_mode=CohortTrainingChronologyMode.OPERATIONAL_REPLAY,
                time_class="blitz",
                time_control="300",
                window_start_utc=START,
                window_end_utc=END,
                write_output=True,
            )
        self.assertIs(expected, result)
        load.assert_called_once_with(manifest_path)
        build.assert_called_once_with(
            manifest,
            chronology_mode=CohortTrainingChronologyMode.OPERATIONAL_REPLAY,
            time_class="blitz",
            time_control="300",
            window_start_utc=START,
            window_end_utc=END,
            write_output=True,
            opening_book=None,
        )


if __name__ == "__main__":
    unittest.main()
