from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime, timezone
import tempfile
import unittest
from unittest.mock import Mock, patch

from probability_lab.cohort_matchup import (
    COHORT_MATCHUP_READINESS_CONTEXT_VERSION,
    CohortMatchupError,
    _DefaultCalibrationReadinessAdapter,
    _calibration_metric_names,
    prepare_cohort_matchup,
    prepare_cohort_matchup_from_files,
)
from probability_lab.matchup_calibration import MatchupCalibrationError
from probability_lab.player_profiles import (
    NORMALIZED_CONTROL_POLICY,
    PlayEnvironment,
    PlayerProfileConfig,
)
from probability_lab.pregame_ratings import RatingAvailabilityPolicy


WHITE = "white-player"
BLACK = "black-player"


def _semantic(prefix: str, digit: str) -> str:
    return f"{prefix}:{digit * 64}"


def _profile_config() -> PlayerProfileConfig:
    return PlayerProfileConfig(
        metric_vocabulary_id="metric-vocabulary:test-v1",
        source_authority_id="source-authority:test-v1",
        environment=PlayEnvironment.ONLINE,
        competition_context_id="competition-context:test-v1",
        rated=True,
        normalized_control_policy_id=NORMALIZED_CONTROL_POLICY,
        rating_authority_id="rating-authority:test-v1",
        rating_pool_id="rating-pool:test-v1",
        rating_context_id="rating-context:test-v1",
        opening_vocabulary_id="opening-vocabulary:test-v1",
        opening_corpus_id="opening-corpus:test-v1",
        opening_classifier_id="opening-classifier:test-v1",
    )


def _profile(username: str, digit: str) -> SimpleNamespace:
    return SimpleNamespace(
        artifact_id=_semantic("player-profile-evidence-artifact-v1", digit),
        profile_batch=SimpleNamespace(
            selection=SimpleNamespace(tracked_username=username),
        ),
        verified_game_count=5,
        included_game_count=4,
        excluded_game_count=1,
    )


def _target() -> SimpleNamespace:
    return SimpleNamespace(
        artifact_id=_semantic("chesscom-target-event-artifact-v1", "3"),
        event_id=_semantic("chesscom-target-event-v1", "4"),
        normalized_control_id="normalized-control:test-v1",
        white_player_id=WHITE,
        black_player_id=BLACK,
        provenance=SimpleNamespace(kind=SimpleNamespace(value="declared-scenario")),
    )


def _prepared(config: PlayerProfileConfig) -> SimpleNamespace:
    return SimpleNamespace(
        artifact_id=_semantic("prepared-chesscom-matchup-v1", "5"),
        profile_config=config,
        readiness=SimpleNamespace(
            to_mapping=lambda: {
                "calibrated_scoring_blockers": [
                    "externally-fitted-calibration-required-v1"
                ],
                "calibrated_scoring_status": "blocked",
                "descriptive_profile_status": "ready",
                "missing_reasons": [],
                "rating_status": "complete",
            }
        ),
    )


class _FakeReadiness:
    artifact_id = _semantic("matchup-calibration-readiness-artifact-v1", "6")

    def to_mapping(self) -> dict[str, object]:
        return {
            "artifact_id": self.artifact_id,
            "blockers": [
                "reciprocal_feature_row_builder_not_implemented",
                "sealed_untouched_holdout_required",
            ],
            "context": {"base_draw_probability": 0.25},
            "corpus_audit": {
                "constructed_feature_row_count": 0,
                "shared_source_game_count": 2,
            },
            "feature_row_builder_available": False,
            "holdout": {"dataset_id": None, "status": "no_holdout"},
            "status": "blocked",
        }


class _FakeCalibrationAdapter:
    def __init__(self) -> None:
        self.assess_calls: list[tuple[object, ...]] = []
        self.write_calls: list[tuple[Path, object]] = []

    def assess(
        self,
        side_a_artifact: object,
        side_b_artifact: object,
        *,
        profile_config: PlayerProfileConfig,
        metric_names: tuple[str, ...],
        normalized_control_id: str,
    ) -> _FakeReadiness:
        self.assess_calls.append(
            (
                side_a_artifact,
                side_b_artifact,
                profile_config,
                metric_names,
                normalized_control_id,
            )
        )
        return _FakeReadiness()

    def render(self, artifact: object) -> bytes:
        return b'{"artifact":"readiness"}\n'

    def write(self, path: Path, artifact: object) -> SimpleNamespace:
        self.write_calls.append((path, artifact))
        raw = self.render(artifact)
        return SimpleNamespace(
            status="created",
            path=path,
            artifact_id=getattr(artifact, "artifact_id"),
            sha256="7" * 64,
            byte_count=len(raw),
        )


class CohortMatchupTests(unittest.TestCase):
    def _manifest(self, root: Path) -> SimpleNamespace:
        # Deliberately put black first. Target color, not manifest order, owns sides.
        return SimpleNamespace(
            manifest_id=_semantic("chess-cohort-manifest-v1", "8"),
            output_directory=root,
            players=(
                SimpleNamespace(username=BLACK),
                SimpleNamespace(username=WHITE),
            ),
        )

    def test_dry_run_rebuilds_each_player_once_and_never_publishes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            manifest = self._manifest(root)
            target = _target()
            white = _profile(WHITE, "1")
            black = _profile(BLACK, "2")
            config = _profile_config()
            prepared = _prepared(config)
            adapter = _FakeCalibrationAdapter()

            def build(_manifest: object, username: str, **_kwargs: object) -> object:
                return {WHITE: white, BLACK: black}[username]

            with (
                patch(
                    "probability_lab.cohort_matchup.build_cohort_player_profile_evidence",
                    side_effect=build,
                ) as build_profile,
                patch(
                    "probability_lab.cohort_matchup.prepare_player_matchup",
                    return_value=prepared,
                ) as prepare,
                patch(
                    "probability_lab.cohort_matchup.render_prepared_matchup",
                    return_value=b'{"artifact":"prepared"}\n',
                ),
                patch(
                    "probability_lab.cohort_matchup.write_prepared_matchup"
                ) as write_prepared,
                patch(
                    "probability_lab.cohort_matchup._DefaultCalibrationReadinessAdapter",
                    return_value=adapter,
                ),
            ):
                result = prepare_cohort_matchup(
                    manifest,  # type: ignore[arg-type]
                    target,  # type: ignore[arg-type]
                    opening_book=object(),  # type: ignore[arg-type]
                )

            self.assertEqual(2, build_profile.call_count)
            self.assertEqual(
                [BLACK, WHITE],
                [call.args[1] for call in build_profile.call_args_list],
            )
            prepare.assert_called_once_with(
                white,
                black,
                target_event=target,
                availability_policy=RatingAvailabilityPolicy.OPERATIONAL_SOURCE,
            )
            self.assertEqual(
                [
                    (
                        white,
                        black,
                        config,
                        ("rating_residual",),
                        target.normalized_control_id,
                    )
                ],
                adapter.assess_calls,
            )
            write_prepared.assert_not_called()
            self.assertEqual([], adapter.write_calls)
            payload = result.to_mapping()
            self.assertEqual("dry-run-read-only", payload["mode"])
            self.assertEqual(
                COHORT_MATCHUP_READINESS_CONTEXT_VERSION,
                payload["readiness_context_version"],
            )
            self.assertEqual([WHITE, BLACK], [row["username"] for row in payload["profiles"]])
            self.assertEqual(
                "not-requested",
                payload["outputs"]["prepared_matchup"]["status"],
            )
            self.assertFalse(payload["permissions"]["output_write_permission"])
            self.assertFalse(payload["permissions"]["engine_process_started"])
            self.assertEqual(0, payload["permissions"]["network_requests"])

    def test_write_publishes_only_prepared_and_readiness_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            manifest = self._manifest(root)
            target = _target()
            white = _profile(WHITE, "1")
            black = _profile(BLACK, "2")
            prepared = _prepared(_profile_config())
            adapter = _FakeCalibrationAdapter()

            with (
                patch(
                    "probability_lab.cohort_matchup.build_cohort_player_profile_evidence",
                    side_effect=lambda _manifest, username, **_kwargs: {
                        WHITE: white,
                        BLACK: black,
                    }[username],
                ),
                patch(
                    "probability_lab.cohort_matchup.prepare_player_matchup",
                    return_value=prepared,
                ),
                patch(
                    "probability_lab.cohort_matchup.render_prepared_matchup",
                    return_value=b"prepared\n",
                ),
                patch(
                    "probability_lab.cohort_matchup.write_prepared_matchup",
                    return_value=SimpleNamespace(
                        status=SimpleNamespace(value="created"),
                        path=root / f"prepared-matchup-{'5' * 64}.json",
                        artifact_id=prepared.artifact_id,
                        sha256="9" * 64,
                        byte_count=9,
                    ),
                ) as write_prepared,
                patch(
                    "probability_lab.cohort_matchup._DefaultCalibrationReadinessAdapter",
                    return_value=adapter,
                ),
            ):
                result = prepare_cohort_matchup(
                    manifest,  # type: ignore[arg-type]
                    target,  # type: ignore[arg-type]
                    write_outputs=True,
                    opening_book=object(),  # type: ignore[arg-type]
                )

            expected_prepared = root / f"prepared-matchup-{'5' * 64}.json"
            expected_readiness = (
                root / f"matchup-calibration-readiness-{'6' * 64}.json"
            )
            write_prepared.assert_called_once_with(expected_prepared, prepared)
            self.assertEqual([(expected_readiness, result.calibration_readiness)], adapter.write_calls)
            payload = result.to_mapping()
            self.assertEqual("canonical-output-publication", payload["mode"])
            self.assertEqual(
                {"created"},
                {
                    payload["outputs"]["prepared_matchup"]["status"],
                    payload["outputs"]["calibration_readiness"]["status"],
                },
            )
            self.assertTrue(payload["permissions"]["output_write_permission"])
            self.assertFalse(payload["permissions"]["profile_writes"])

    def test_exactly_two_and_exact_target_player_set_are_required(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            manifest = self._manifest(root)
            with self.assertRaisesRegex(CohortMatchupError, "exactly two"):
                prepare_cohort_matchup(
                    SimpleNamespace(
                        manifest_id=manifest.manifest_id,
                        output_directory=root,
                        players=(SimpleNamespace(username=WHITE),),
                    ),  # type: ignore[arg-type]
                    _target(),  # type: ignore[arg-type]
                    opening_book=object(),  # type: ignore[arg-type]
                )
            wrong = _target()
            wrong.black_player_id = "third-player"
            with patch(
                "probability_lab.cohort_matchup.build_cohort_player_profile_evidence"
            ) as build_profile:
                with self.assertRaisesRegex(CohortMatchupError, "exactly equal"):
                    prepare_cohort_matchup(
                        manifest,  # type: ignore[arg-type]
                        wrong,  # type: ignore[arg-type]
                        opening_book=object(),  # type: ignore[arg-type]
                    )
                build_profile.assert_not_called()

    def test_file_entrypoint_requires_absolute_paths_and_strict_loaders(self) -> None:
        with self.assertRaisesRegex(CohortMatchupError, "manifest path"):
            prepare_cohort_matchup_from_files(
                Path("manifest.json"),
                Path("/target.json"),
            )
        manifest = SimpleNamespace()
        target = SimpleNamespace()
        expected = object()
        with (
            patch(
                "probability_lab.cohort_matchup.load_cohort_manifest",
                return_value=manifest,
            ) as load_manifest,
            patch(
                "probability_lab.cohort_matchup.load_chesscom_target_event",
                return_value=target,
            ) as load_target,
            patch(
                "probability_lab.cohort_matchup.prepare_cohort_matchup",
                return_value=expected,
            ) as prepare,
        ):
            result = prepare_cohort_matchup_from_files(
                Path("/manifest.json"),
                Path("/target.json"),
                write_outputs=True,
            )
        self.assertIs(expected, result)
        load_manifest.assert_called_once_with(Path("/manifest.json"))
        load_target.assert_called_once_with(Path("/target.json"))
        self.assertTrue(prepare.call_args.kwargs["write_outputs"])

    def test_metric_set_is_deterministic_and_excludes_raw_score(self) -> None:
        self.assertEqual(("rating_residual",), _calibration_metric_names(_profile_config()))

    def test_real_preparation_and_calibration_seams_remain_blocked_without_fit(self) -> None:
        from test_matchup_preparation import (
            BLACK as FIXTURE_BLACK,
            WHITE as FIXTURE_WHITE,
            _declared_target,
            _profile_artifact,
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            white_store = root / "white.sqlite3"
            black_store = root / "black.sqlite3"
            white = _profile_artifact(white_store, FIXTURE_WHITE)
            black = _profile_artifact(black_store, FIXTURE_BLACK)
            target = _declared_target(
                white,
                event_start=datetime(2025, 3, 1, tzinfo=timezone.utc),
            )
            manifest = SimpleNamespace(
                manifest_id=_semantic("chess-cohort-manifest-v1", "8"),
                output_directory=root,
                players=(
                    SimpleNamespace(username=FIXTURE_BLACK),
                    SimpleNamespace(username=FIXTURE_WHITE),
                ),
            )
            store_state = {
                path: (path.read_bytes(), path.stat().st_mtime_ns)
                for path in (white_store, black_store)
            }
            names_before = {path.name for path in root.iterdir()}

            with patch(
                "probability_lab.cohort_matchup.build_cohort_player_profile_evidence",
                side_effect=lambda _manifest, username, **_kwargs: {
                    FIXTURE_WHITE: white,
                    FIXTURE_BLACK: black,
                }[username],
            ):
                result = prepare_cohort_matchup(
                    manifest,  # type: ignore[arg-type]
                    target,
                    opening_book=object(),  # type: ignore[arg-type]
                )

            payload = result.to_mapping()
            self.assertEqual("complete", payload["prepared_matchup"]["readiness"]["rating_status"])
            self.assertEqual("blocked", payload["calibration_readiness"]["status"])
            self.assertEqual(
                2,
                payload["calibration_readiness"]["corpus_audit"][
                    "shared_source_game_count"
                ],
            )
            self.assertEqual(
                1,
                payload["calibration_readiness"]["corpus_audit"][
                    "reciprocal_verified_game_count"
                ],
            )
            self.assertIn(
                "reciprocal_feature_row_builder_not_implemented",
                payload["calibration_readiness"]["blockers"],
            )
            self.assertIn(
                "sealed_untouched_holdout_required",
                payload["calibration_readiness"]["blockers"],
            )
            self.assertEqual(
                0.25,
                payload["calibration_readiness"]["context"][
                    "base_draw_probability"
                ],
            )
            self.assertEqual(
                COHORT_MATCHUP_READINESS_CONTEXT_VERSION,
                payload["calibration_readiness"]["context"]["audit_context_id"],
            )
            white_by_event = {
                item.event_id: item for item in white.profile_batch.observations
            }
            black_by_event = {
                item.event_id: item for item in black.profile_batch.observations
            }
            shared_event_id = next(
                event_id
                for event_id in sorted(set(white_by_event) & set(black_by_event))
                if white_by_event[event_id].normalized_control_id
                == target.normalized_control_id
            )
            forged_observations = tuple(
                replace(item, outcome=white_by_event[shared_event_id].outcome)
                if item.event_id == shared_event_id
                else item
                for item in black.profile_batch.observations
            )
            forged_black = replace(
                black,
                profile_batch=replace(
                    black.profile_batch,
                    observations=forged_observations,
                ),
            )
            with self.assertRaisesRegex(
                MatchupCalibrationError,
                "observation facts disagree",
            ):
                _DefaultCalibrationReadinessAdapter().assess(
                    white,
                    forged_black,
                    profile_config=result.prepared.profile_config,
                    metric_names=result.metric_names,
                    normalized_control_id=target.normalized_control_id,
                )
            self.assertEqual(names_before, {path.name for path in root.iterdir()})
            for path, (body, modified) in store_state.items():
                self.assertEqual(body, path.read_bytes())
                self.assertEqual(modified, path.stat().st_mtime_ns)

    def test_real_publication_creates_only_two_private_artifacts(self) -> None:
        from test_matchup_preparation import (
            BLACK as FIXTURE_BLACK,
            WHITE as FIXTURE_WHITE,
            _declared_target,
            _profile_artifact,
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            white = _profile_artifact(root / "white.sqlite3", FIXTURE_WHITE)
            black = _profile_artifact(root / "black.sqlite3", FIXTURE_BLACK)
            target = _declared_target(
                white,
                event_start=datetime(2025, 3, 1, tzinfo=timezone.utc),
            )
            manifest = SimpleNamespace(
                manifest_id=_semantic("chess-cohort-manifest-v1", "8"),
                output_directory=root,
                players=(
                    SimpleNamespace(username=FIXTURE_BLACK),
                    SimpleNamespace(username=FIXTURE_WHITE),
                ),
            )
            names_before = {path.name for path in root.iterdir()}

            with patch(
                "probability_lab.cohort_matchup.build_cohort_player_profile_evidence",
                side_effect=lambda _manifest, username, **_kwargs: {
                    FIXTURE_WHITE: white,
                    FIXTURE_BLACK: black,
                }[username],
            ):
                result = prepare_cohort_matchup(
                    manifest,  # type: ignore[arg-type]
                    target,
                    write_outputs=True,
                    opening_book=object(),  # type: ignore[arg-type]
                )

            payload = result.to_mapping()
            publications = tuple(payload["outputs"].values())
            self.assertEqual({"created"}, {item["status"] for item in publications})
            published_paths = {Path(item["path"]) for item in publications}
            self.assertEqual(2, len(published_paths))
            self.assertEqual(
                {path.name for path in published_paths},
                {path.name for path in root.iterdir()} - names_before,
            )
            for path in published_paths:
                self.assertEqual(0o600, path.stat().st_mode & 0o777)


if __name__ == "__main__":
    unittest.main()
