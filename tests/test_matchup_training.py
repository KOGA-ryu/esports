from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import PropertyMock, patch

from probability_lab import matchup_training as matchup_training_module
from probability_lab.matchup_calibration import (
    MATCHUP_CALIBRATION_AUDIT_CONTEXT_ID,
    MatchupCalibrationContext,
    MatchupCalibrationFeatureDefinition,
    MatchupCalibrationHoldout,
    MatchupCalibrationReadinessPolicy,
)
from probability_lab.matchup_training import (
    MatchupChronologyMode,
    MatchupDatasetPurpose,
    MatchupTrainingBounds,
    MatchupTrainingError,
    MatchupTrainingPolicy,
    MatchupTrainingWindow,
    MatchupTrainingWriteStatus,
    build_chronological_matchup_dataset,
    render_chronological_matchup_dataset_bytes,
    validate_chronological_matchup_dataset_bytes,
    write_chronological_matchup_dataset,
)
from probability_lab.matchup_features import MatchupFeatureKernel
from probability_lab.player_profiles import PlayerProfileConfig, ProfileColor
from probability_lab.pregame_ratings import pregame_rating_context_id
from test_matchup_preparation import (
    BLACK,
    WHITE,
    _profile_artifact,
    _two_player_bodies,
)
import test_matchup_preparation as matchup_preparation_fixtures


START = datetime(2025, 1, 1, tzinfo=timezone.utc)
END = datetime(2025, 1, 4, tzinfo=timezone.utc)


def _same_control_profile(path: Path, username: str):
    json_body, pgn_body = _two_player_bodies()
    json_body = json_body.replace(b'"time_control": "600"', b'"time_control": "180+2"')
    json_body = json_body.replace(b'"time_class": "rapid"', b'"time_class": "blitz"')
    with patch.object(
        matchup_preparation_fixtures,
        "_two_player_bodies",
        return_value=(json_body, pgn_body),
    ):
        return _profile_artifact(path, username)


def _scope(artifact):
    controls = {
        item.scope.normalized_control_id: item.scope
        for item in artifact.rating_observations.observations
    }
    if len(controls) != 1:
        raise AssertionError("same-control fixture produced multiple scopes")
    return next(iter(controls.values()))


def _config(artifact, mode: MatchupChronologyMode) -> PlayerProfileConfig:
    batch = artifact.profile_batch
    vocabulary = batch.vocabulary
    scope = _scope(artifact)
    observation = batch.observations[0]
    return PlayerProfileConfig(
        metric_vocabulary_id=vocabulary.metric_vocabulary_id,
        source_authority_id=observation.source_authority_id,
        environment=observation.environment,
        competition_context_id=observation.competition_context_id,
        rated=batch.selection.expected_rated,
        normalized_control_policy_id=observation.normalized_control_policy_id,
        rating_authority_id=scope.source_authority_id,
        rating_pool_id=scope.rating_pool_id,
        rating_context_id=pregame_rating_context_id(scope, mode.rating_policy),
        opening_vocabulary_id=vocabulary.opening_vocabulary_id,
        opening_corpus_id=vocabulary.opening_corpus_id,
        opening_classifier_id=vocabulary.opening_classifier_id,
        metric_specs=vocabulary.metric_specs,
    )


def _context(config: PlayerProfileConfig, normalized_control_id: str):
    return MatchupCalibrationContext.from_profile_config(
        config,
        audit_context_id=MATCHUP_CALIBRATION_AUDIT_CONTEXT_ID,
        normalized_control_id=normalized_control_id,
        base_draw_probability=0.25,
        draw_rating_decay=400.0,
        opening_prior_strength=20.0,
        max_abs_logit_adjustment=1.5,
    )


def _features(config: PlayerProfileConfig):
    spec = config.metric_spec("rating_residual")
    assert spec is not None
    return (MatchupCalibrationFeatureDefinition.from_metric_spec(spec),)


def _policy(artifact, mode: MatchupChronologyMode, *, end: datetime = END):
    return MatchupTrainingPolicy(
        chronology_mode=mode,
        window=MatchupTrainingWindow(
            start_utc=START,
            end_utc=end,
            purpose=MatchupDatasetPurpose.DEVELOPMENT,
        ),
        rating_scope=_scope(artifact),
    )


class _ChronologicalMatchupFixture:
    @classmethod
    def setUpClass(cls) -> None:
        cls._temporary = tempfile.TemporaryDirectory()
        root = Path(cls._temporary.name)
        cls.white = _same_control_profile(root / "white.sqlite3", WHITE)
        cls.black = _same_control_profile(root / "black.sqlite3", BLACK)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temporary.cleanup()

    def _dataset(
        self,
        mode: MatchupChronologyMode = MatchupChronologyMode.RETROSPECTIVE_RESEARCH,
        *,
        end: datetime = END,
        bounds: MatchupTrainingBounds = MatchupTrainingBounds(),
    ):
        config = _config(self.white, mode)
        scope = _scope(self.white)
        context = _context(config, scope.normalized_control_id)
        policy = _policy(self.white, mode, end=end)
        dataset = build_chronological_matchup_dataset(
            (self.black, self.white),
            profile_config=config,
            features=_features(config),
            context=context,
            policy=policy,
            bounds=bounds,
        )
        return dataset, config, context, policy


class ChronologicalMatchupDatasetTests(
    _ChronologicalMatchupFixture,
    unittest.TestCase,
):

    def test_retrospective_builds_one_canonical_white_side_row(self) -> None:
        dataset, _, _, _ = self._dataset()

        self.assertEqual(2, dataset.readiness.candidate_count)
        self.assertEqual(1, dataset.readiness.admitted_row_count)
        self.assertEqual("rows_constructed", dataset.readiness.status)
        self.assertEqual(1, len(dataset.rows))
        row = dataset.rows[0]
        self.assertIs(ProfileColor.WHITE, row.side_a.color)
        self.assertIs(ProfileColor.BLACK, row.side_b.color)
        self.assertEqual(BLACK, row.side_a.player_id)
        self.assertEqual(WHITE, row.side_b.player_id)
        self.assertEqual(row.event_start_utc, row.feature_freeze_at_utc)
        self.assertNotIn(row.side_a.target_observation_id, row.side_a.eligible_observation_ids)
        self.assertNotIn(row.side_b.target_observation_id, row.side_b.eligible_observation_ids)
        self.assertEqual({"rating_residual"}, set(row.feature_values))
        self.assertEqual("no_paired_evidence", row.feature_receipts[0].status)
        self.assertEqual(0, dataset.to_mapping()["counts"]["observed_feature_cells"])
        self.assertEqual(
            1,
            dataset.to_mapping()["counts"]["no_paired_evidence_feature_cells"],
        )
        self.assertEqual(1, dataset.to_mapping()["counts"]["incomplete_feature_rows"])
        with self.assertRaisesRegex(MatchupTrainingError, "paired observed evidence"):
            dataset.to_calibration_development_dataset(
                holdout=MatchupCalibrationHoldout.no_holdout(),
                readiness_policy=MatchupCalibrationReadinessPolicy(),
            )
        self.assertFalse(
            dataset.to_mapping()["claim_boundary"][
                "calibrated_matchup_probability_available"
            ]
        )
        self.assertFalse(
            dataset.to_mapping()["claim_boundary"][
                "content_addressing_authenticates_external_origin"
            ]
        )
        self.assertNotIn(
            "feature_rows_are_source_validated",
            dataset.to_mapping()["claim_boundary"],
        )
        self.assertNotIn("coefficients", render_chronological_matchup_dataset_bytes(dataset).decode())

    def test_public_dto_forgery_cannot_cross_calibration_conversion(self) -> None:
        dataset, _, _, _ = self._dataset()
        row = dataset.rows[0]
        forged_receipt = replace(
            row.feature_receipts[0],
            value=0.5,
            status="observed",
            component_ids=("matchup-feature-component-v1:forged",),
        )
        forged_row = replace(row, feature_receipts=(forged_receipt,))
        forged_audits = tuple(
            replace(item, row_id=forged_row.row_id)
            if item.row_id == row.row_id
            else item
            for item in dataset.candidate_audits
        )
        forged = replace(
            dataset,
            rows=(forged_row,),
            candidate_audits=forged_audits,
        )

        with self.assertRaisesRegex(
            MatchupTrainingError,
            "differs from deterministic source reconstruction",
        ):
            forged.to_calibration_development_dataset(
                holdout=MatchupCalibrationHoldout.no_holdout(),
                readiness_policy=MatchupCalibrationReadinessPolicy(),
            )

        with self.assertRaisesRegex(MatchupTrainingError, "exact zero"):
            replace(row.feature_receipts[0], value=0.5)

    def test_kernel_opening_audit_ids_are_canonicalized_for_row_receipts(self) -> None:
        with patch.object(
            MatchupFeatureKernel,
            "opening_path_audit_ids",
            new_callable=PropertyMock,
            return_value=("opening-audit:z", "opening-audit:a", "opening-audit:z"),
        ):
            dataset, _, _, _ = self._dataset()

        self.assertEqual(
            ("opening-audit:a", "opening-audit:z"),
            dataset.rows[0].opening_path_audit_ids,
        )

    def test_operational_posthoc_timestamps_do_not_backdate_history(self) -> None:
        retrospective, _, _, _ = self._dataset()
        operational, _, _, _ = self._dataset(MatchupChronologyMode.OPERATIONAL_REPLAY)

        self.assertEqual(1, len(retrospective.rows))
        self.assertEqual(0, len(operational.rows))
        self.assertEqual("blocked", operational.readiness.status)
        self.assertTrue(
            operational.to_mapping()["claim_boundary"][
                "operational_availability_policy_applied"
            ]
        )
        self.assertFalse(
            operational.to_mapping()["claim_boundary"][
                "retrospective_reconstruction_only"
            ]
        )

    def test_label_equal_to_window_end_is_not_admitted(self) -> None:
        second_end = max(item.game_end_utc for item in self.white.performance_replay)
        dataset, _, _, _ = self._dataset(end=second_end)

        self.assertEqual(0, len(dataset.rows))
        second = max(dataset.candidate_audits, key=lambda item: item.event_start_utc)
        self.assertIn("label-not-available-before-window-end", second.blockers)

    def test_exact_control_and_policy_specific_rating_context_are_required(self) -> None:
        config = _config(self.white, MatchupChronologyMode.RETROSPECTIVE_RESEARCH)
        scope = _scope(self.white)
        context = _context(config, scope.normalized_control_id)
        policy = _policy(self.white, MatchupChronologyMode.RETROSPECTIVE_RESEARCH)

        with self.assertRaisesRegex(MatchupTrainingError, "exact normalized control"):
            build_chronological_matchup_dataset(
                (self.white, self.black),
                profile_config=config,
                features=_features(config),
                context=replace(context, normalized_control_id="normalized-control:other-v1"),
                policy=policy,
            )
        with self.assertRaisesRegex(MatchupTrainingError, "rating scope"):
            build_chronological_matchup_dataset(
                (self.white, self.black),
                profile_config=config,
                features=_features(config),
                context=context,
                policy=_policy(self.white, MatchupChronologyMode.OPERATIONAL_REPLAY),
            )

    def test_feature_cell_bound_is_preflighted(self) -> None:
        with self.assertRaisesRegex(MatchupTrainingError, "projected feature cells"):
            self._dataset(bounds=MatchupTrainingBounds(max_feature_cells=1))

    def test_acquisition_fingerprints_may_differ_but_reciprocal_facts_may_not(self) -> None:
        white_replay = {item.source_game_id: item for item in self.white.performance_replay}
        black_replay = {item.source_game_id: item for item in self.black.performance_replay}
        shared = sorted(set(white_replay) & set(black_replay))
        self.assertTrue(shared)
        self.assertTrue(
            any(
                white_replay[game_id].source_game_fingerprint
                != black_replay[game_id].source_game_fingerprint
                for game_id in shared
            )
        )
        white_by_event = {
            item.event_id: item for item in self.white.profile_batch.observations
        }
        forged_event = self.black.profile_batch.observations[0].event_id
        forged_observations = tuple(
            replace(item, outcome=white_by_event[forged_event].outcome)
            if item.event_id == forged_event
            else item
            for item in self.black.profile_batch.observations
        )
        forged_black = replace(
            self.black,
            profile_batch=replace(
                self.black.profile_batch,
                observations=forged_observations,
            ),
        )
        config = _config(self.white, MatchupChronologyMode.RETROSPECTIVE_RESEARCH)
        scope = _scope(self.white)
        with self.assertRaisesRegex(MatchupTrainingError, "not reciprocal"):
            build_chronological_matchup_dataset(
                (self.white, forged_black),
                profile_config=config,
                features=_features(config),
                context=_context(config, scope.normalized_control_id),
                policy=_policy(
                    self.white,
                    MatchupChronologyMode.RETROSPECTIVE_RESEARCH,
                ),
            )

    def test_render_is_deterministic_and_validation_requires_exact_sources(self) -> None:
        dataset, config, context, policy = self._dataset()
        raw = render_chronological_matchup_dataset_bytes(dataset)
        second, _, _, _ = self._dataset()

        self.assertEqual(dataset, second)
        self.assertEqual(raw, render_chronological_matchup_dataset_bytes(second))
        self.assertEqual(
            dataset,
            validate_chronological_matchup_dataset_bytes(
                raw,
                source_profile_artifacts=(self.white, self.black),
                profile_config=config,
                features=_features(config),
                context=context,
                policy=policy,
            ),
        )
        with self.assertRaisesRegex(MatchupTrainingError, "differ"):
            validate_chronological_matchup_dataset_bytes(
                raw[:-2] + b" \n",
                source_profile_artifacts=(self.white, self.black),
                profile_config=config,
                features=_features(config),
                context=context,
                policy=policy,
            )


class ChronologicalMatchupWriterTests(
    _ChronologicalMatchupFixture,
    unittest.TestCase,
):
    def test_writer_create_reuse_conflict_wrong_mode_and_symlink(self) -> None:
        dataset, _, _, _ = self._dataset()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = root / "training.json"
            created = write_chronological_matchup_dataset(path, dataset)
            before = path.stat()
            reused = write_chronological_matchup_dataset(path, dataset)
            after = path.stat()
            self.assertIs(MatchupTrainingWriteStatus.CREATED, created.status)
            self.assertIs(MatchupTrainingWriteStatus.REUSED, reused.status)
            self.assertEqual(0o600, stat.S_IMODE(path.stat().st_mode))
            self.assertEqual(
                (before.st_ino, before.st_mtime_ns),
                (after.st_ino, after.st_mtime_ns),
            )

            path.write_bytes(b"different\n")
            with self.assertRaisesRegex(MatchupTrainingError, "different bytes"):
                write_chronological_matchup_dataset(path, dataset)

            wrong_mode = root / "wrong-mode.json"
            wrong_mode.write_bytes(render_chronological_matchup_dataset_bytes(dataset))
            wrong_mode.chmod(0o644)
            with self.assertRaisesRegex(MatchupTrainingError, "mode-0600"):
                write_chronological_matchup_dataset(wrong_mode, dataset)

            link_parent = root / "link-parent"
            os.symlink(root, link_parent)
            with self.assertRaisesRegex(MatchupTrainingError, "canonical|direct"):
                write_chronological_matchup_dataset(link_parent / "other.json", dataset)

    def test_parent_rebind_removes_new_destination(self) -> None:
        dataset, _, _, _ = self._dataset()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            requested = root / "requested"
            saved = root / "saved"
            replacement = root / "replacement"
            requested.mkdir()
            replacement.mkdir()
            path = requested / "training.json"
            real_token = matchup_training_module.secrets.token_hex
            swapped = False

            def swap_before_staging(length: int) -> str:
                nonlocal swapped
                if not swapped:
                    requested.rename(saved)
                    replacement.rename(requested)
                    swapped = True
                return real_token(length)

            try:
                with patch.object(
                    matchup_training_module.secrets,
                    "token_hex",
                    side_effect=swap_before_staging,
                ):
                    with self.assertRaisesRegex(MatchupTrainingError, "rebound"):
                        write_chronological_matchup_dataset(path, dataset)
                self.assertFalse(path.exists())
                self.assertFalse((saved / path.name).exists())
            finally:
                if swapped:
                    requested.rename(replacement)
                    saved.rename(requested)

    def test_existing_read_rejects_parent_swap(self) -> None:
        dataset, _, _, _ = self._dataset()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            requested = root / "requested"
            saved = root / "saved"
            replacement = root / "replacement"
            requested.mkdir()
            replacement.mkdir()
            path = requested / "training.json"
            write_chronological_matchup_dataset(path, dataset)
            real_read = os.read
            swapped = False

            def swap_during_read(descriptor: int, count: int) -> bytes:
                nonlocal swapped
                if not swapped:
                    requested.rename(saved)
                    replacement.rename(requested)
                    swapped = True
                return real_read(descriptor, count)

            try:
                with patch.object(
                    matchup_training_module.os,
                    "read",
                    side_effect=swap_during_read,
                ):
                    with self.assertRaisesRegex(MatchupTrainingError, "rebound"):
                        write_chronological_matchup_dataset(path, dataset)
                self.assertFalse(path.exists())
                self.assertTrue((saved / path.name).exists())
            finally:
                if swapped:
                    requested.rename(replacement)
                    saved.rename(requested)

    def test_staging_poison_cleans_destination_and_temporary(self) -> None:
        dataset, _, _, _ = self._dataset()
        raw = render_chronological_matchup_dataset_bytes(dataset)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = root / "training.json"
            real_link = os.link

            def poison_then_link(source, destination, *args, **kwargs):
                descriptor = os.open(
                    source,
                    os.O_WRONLY | os.O_TRUNC,
                    dir_fd=kwargs["src_dir_fd"],
                )
                try:
                    view = memoryview(b"X" * len(raw))
                    while view:
                        written = os.write(descriptor, view)
                        view = view[written:]
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
                return real_link(source, destination, *args, **kwargs)

            with patch.object(
                matchup_training_module.os,
                "link",
                side_effect=poison_then_link,
            ):
                with self.assertRaises(MatchupTrainingError):
                    write_chronological_matchup_dataset(path, dataset)
            self.assertFalse(path.exists())
            self.assertFalse(tuple(root.glob(".training.json.*.tmp")))


if __name__ == "__main__":
    unittest.main()
