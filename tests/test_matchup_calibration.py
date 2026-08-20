from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

from probability_lab import matchup_calibration as matchup_calibration_module
from probability_lab.matchup_calibration import (
    MATCHUP_CALIBRATION_FIT_CONTRACT_VERSION,
    MATCHUP_CALIBRATION_AUDIT_CONTEXT_ID,
    FittedMatchupCalibrationArtifact,
    MatchupCalibrationAlgorithmConfig,
    MATCHUP_CALIBRATION_READINESS_CONTRACT_VERSION,
    MatchupCalibrationContext,
    MatchupCalibrationCorpusAudit,
    MatchupCalibrationDevelopmentDataset,
    MatchupCalibrationDevelopmentRow,
    MatchupCalibrationError,
    MatchupCalibrationFeatureDefinition,
    MatchupCalibrationHoldout,
    MatchupCalibrationReadinessArtifact,
    MatchupCalibrationReadinessPolicy,
    MatchupCalibrationReadinessStatus,
    MatchupCalibrationWriteStatus,
    assess_profile_pair_calibration_readiness,
    fit_matchup_calibration,
    load_fitted_matchup_calibration_bytes,
    load_matchup_calibration_readiness_bytes,
    render_matchup_calibration_readiness_bytes,
    render_fitted_matchup_calibration_bytes,
    write_matchup_calibration_readiness_artifact,
)
from probability_lab.domain import Outcome, WdlProbabilities
from probability_lab.profile_evidence import build_player_profile_evidence
from test_profile_adapter import _bounds, _config, _fixture


def _context(profile_config, *, normalized_control_id="normalized-control:test-v1"):
    return MatchupCalibrationContext.from_profile_config(
        profile_config,
        audit_context_id=MATCHUP_CALIBRATION_AUDIT_CONTEXT_ID,
        normalized_control_id=normalized_control_id,
        base_draw_probability=0.25,
        draw_rating_decay=400.0,
        opening_prior_strength=20.0,
        max_abs_logit_adjustment=1.5,
    )


class MatchupCalibrationReadinessTests(unittest.TestCase):
    def _blocked_artifact(self):
        root = tempfile.TemporaryDirectory()
        path = Path(root.name) / "lab.sqlite3"
        _, book, selection = _fixture(path)
        rated = build_player_profile_evidence(
            path,
            selection=selection,
            opening_book=book,
            profile_bounds=_bounds(),
        )
        unrated = build_player_profile_evidence(
            path,
            selection=replace(selection, expected_rated=False),
            opening_book=book,
            profile_bounds=_bounds(),
        )
        profile_config = _config(rated.profile_batch)
        artifact = assess_profile_pair_calibration_readiness(
            rated,
            unrated,
            profile_config=profile_config,
            metric_names=("rating_residual",),
            context=_context(profile_config),
        )
        return root, rated, unrated, artifact

    def test_exact_corpora_derive_blocked_status_without_coefficients(self) -> None:
        root, rated, unrated, artifact = self._blocked_artifact()
        self.addCleanup(root.cleanup)

        self.assertIs(MatchupCalibrationReadinessStatus.BLOCKED, artifact.status)
        self.assertEqual(
            tuple(sorted((rated.artifact_id, unrated.artifact_id))),
            artifact.source_profile_artifact_ids,
        )
        self.assertEqual(2, artifact.corpus_audit.shared_source_game_count)
        self.assertEqual(0, artifact.corpus_audit.reciprocal_verified_game_count)
        self.assertEqual(0, artifact.corpus_audit.constructed_feature_row_count)
        self.assertIn("insufficient_reciprocal_examples", artifact.blockers)
        self.assertIn(
            "reciprocal_feature_row_builder_not_implemented",
            artifact.blockers,
        )
        mapping = artifact.to_mapping()
        self.assertEqual(
            MATCHUP_CALIBRATION_AUDIT_CONTEXT_ID,
            mapping["context"]["audit_context_id"],
        )
        self.assertNotIn("coefficients", mapping)
        self.assertFalse(
            mapping["claim_boundary"]["calibrated_matchup_probability_available"]
        )
        self.assertEqual(
            MatchupCalibrationHoldout.no_holdout().to_mapping(),
            mapping["holdout"],
        )

    def test_canonical_round_trip_rejects_identity_schema_and_byte_tampering(self) -> None:
        root, _, _, artifact = self._blocked_artifact()
        self.addCleanup(root.cleanup)
        rendered = render_matchup_calibration_readiness_bytes(artifact)

        self.assertEqual(artifact, load_matchup_calibration_readiness_bytes(rendered))
        self.assertEqual(artifact.to_mapping(), json.loads(rendered))
        mapping = artifact.to_mapping()
        mapping["artifact_id"] = "matchup-calibration-readiness-artifact-v1:" + "0" * 64
        forged = json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode() + b"\n"
        with self.assertRaisesRegex(MatchupCalibrationError, "identity"):
            load_matchup_calibration_readiness_bytes(forged)
        with self.assertRaisesRegex(MatchupCalibrationError, "canonical"):
            load_matchup_calibration_readiness_bytes(rendered[:-1] + b" \n")
        duplicate = rendered[:-2] + b',"status":"blocked"}\n'
        with self.assertRaisesRegex(MatchupCalibrationError, "duplicate JSON key"):
            load_matchup_calibration_readiness_bytes(duplicate)
        with self.assertRaisesRegex(MatchupCalibrationError, "non-finite"):
            load_matchup_calibration_readiness_bytes(b'{"value":NaN}\n')
        nested = b'{"value":' + b"[" * 40 + b"0" + b"]" * 40 + b"}\n"
        with self.assertRaisesRegex(MatchupCalibrationError, "nesting"):
            load_matchup_calibration_readiness_bytes(nested)
        huge_integer = b'{"value":' + b"1" * 10_000 + b"}\n"
        with self.assertRaisesRegex(MatchupCalibrationError, "valid UTF-8 JSON"):
            load_matchup_calibration_readiness_bytes(huge_integer)

    def test_blockers_and_counts_are_recomputed(self) -> None:
        root, _, _, artifact = self._blocked_artifact()
        self.addCleanup(root.cleanup)
        with self.assertRaisesRegex(MatchupCalibrationError, "blockers disagree"):
            replace(artifact, blockers=())
        with self.assertRaisesRegex(MatchupCalibrationError, "no reciprocal feature-row"):
            replace(artifact, feature_row_builder_available=True)
        with self.assertRaisesRegex(MatchupCalibrationError, "subset monotonicity"):
            MatchupCalibrationCorpusAudit(
                shared_source_game_count=1,
                reciprocal_verified_game_count=1,
                retrospective_rating_complete_count=0,
                actual_chronology_eligible_count=1,
                constructed_feature_row_count=0,
                side_a_win_count=0,
                draw_count=0,
                side_b_win_count=0,
                shared_source_game_ids=("game:one",),
                reciprocal_verified_game_ids=("game:one",),
                chronology_eligible_game_ids=("game:one",),
            )

    def test_safe_writer_creates_private_file_reuses_exact_and_rejects_conflict(self) -> None:
        source_root, _, _, artifact = self._blocked_artifact()
        self.addCleanup(source_root.cleanup)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            output = root / "readiness.json"
            created = write_matchup_calibration_readiness_artifact(output, artifact)
            self.assertIs(MatchupCalibrationWriteStatus.CREATED, created.status)
            self.assertEqual(artifact.artifact_id, created.artifact_id)
            before = output.stat()
            self.assertEqual(stat.S_IMODE(before.st_mode), 0o600)
            reused = write_matchup_calibration_readiness_artifact(output, artifact)
            self.assertIs(MatchupCalibrationWriteStatus.REUSED, reused.status)
            self.assertEqual(created.sha256, reused.sha256)
            after = output.stat()
            self.assertEqual(before.st_ino, after.st_ino)
            self.assertEqual(before.st_size, after.st_size)
            self.assertEqual(before.st_mtime_ns, after.st_mtime_ns)
            output.write_bytes(b"different\n")
            with self.assertRaisesRegex(MatchupCalibrationError, "different bytes"):
                write_matchup_calibration_readiness_artifact(output, artifact)
            relative = Path("readiness.json")
            with self.assertRaisesRegex(MatchupCalibrationError, "absolute"):
                write_matchup_calibration_readiness_artifact(relative, artifact)
            link_parent = root / "link-parent"
            os.symlink(root, link_parent)
            with self.assertRaisesRegex(MatchupCalibrationError, "canonical|symlink"):
                write_matchup_calibration_readiness_artifact(
                    link_parent / "other.json",
                    artifact,
                )
            wrong_mode = root / "wrong-mode.json"
            wrong_mode.write_bytes(render_matchup_calibration_readiness_bytes(artifact))
            os.chmod(wrong_mode, 0o644)
            with self.assertRaisesRegex(MatchupCalibrationError, "mode-0600"):
                write_matchup_calibration_readiness_artifact(wrong_mode, artifact)
            self.assertEqual(0o644, stat.S_IMODE(wrong_mode.stat().st_mode))

    def test_policy_requires_outcome_diversity_and_enough_rows_per_feature(self) -> None:
        policy = MatchupCalibrationReadinessPolicy()
        self.assertEqual(60, policy.required_examples(3))
        self.assertEqual(30, policy.required_examples(1))
        with self.assertRaisesRegex(MatchupCalibrationError, "must be positive"):
            MatchupCalibrationReadinessPolicy(minimum_each_outcome=0)

    def test_context_rejects_values_the_scorer_cannot_execute(self) -> None:
        root, rated, _, _ = self._blocked_artifact()
        self.addCleanup(root.cleanup)
        context = _context(_config(rated.profile_batch))
        with self.assertRaisesRegex(MatchupCalibrationError, "max_scoring_work"):
            replace(context, max_scoring_work=250_001)
        with self.assertRaisesRegex(MatchupCalibrationError, "finite number"):
            replace(context, draw_rating_decay=10**10_000)

    def test_reciprocal_replay_facts_ignore_acquisition_specific_fingerprint(self) -> None:
        root, rated, _, _ = self._blocked_artifact()
        self.addCleanup(root.cleanup)
        original = rated.performance_replay[0]
        perspective_copy = replace(
            original,
            source_game_fingerprint=(
                "0" * 64
                if original.source_game_fingerprint != "0" * 64
                else "1" * 64
            ),
        )
        self.assertTrue(
            matchup_calibration_module._same_replayed_game_facts(
                original,
                perspective_copy,
            )
        )

    def test_existing_read_rejects_parent_swap(self) -> None:
        source_root, _, _, artifact = self._blocked_artifact()
        self.addCleanup(source_root.cleanup)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            requested_parent = root / "requested"
            saved_parent = root / "saved"
            replacement_parent = root / "replacement"
            requested_parent.mkdir()
            replacement_parent.mkdir()
            path = requested_parent / "readiness.json"
            write_matchup_calibration_readiness_artifact(path, artifact)
            real_read = os.read
            swapped = False

            def swap_during_read(descriptor: int, count: int) -> bytes:
                nonlocal swapped
                if not swapped:
                    requested_parent.rename(saved_parent)
                    replacement_parent.rename(requested_parent)
                    swapped = True
                return real_read(descriptor, count)

            try:
                with patch.object(
                    matchup_calibration_module.os,
                    "read",
                    side_effect=swap_during_read,
                ):
                    with self.assertRaisesRegex(MatchupCalibrationError, "rebound"):
                        write_matchup_calibration_readiness_artifact(path, artifact)
                self.assertFalse(path.exists())
                self.assertTrue((saved_parent / path.name).exists())
            finally:
                if swapped:
                    requested_parent.rename(replacement_parent)
                    saved_parent.rename(requested_parent)

    def test_publication_parent_swap_removes_created_inode(self) -> None:
        source_root, _, _, artifact = self._blocked_artifact()
        self.addCleanup(source_root.cleanup)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            requested_parent = root / "requested"
            saved_parent = root / "saved"
            replacement_parent = root / "replacement"
            requested_parent.mkdir()
            replacement_parent.mkdir()
            path = requested_parent / "readiness.json"
            real_token_hex = matchup_calibration_module.secrets.token_hex
            swapped = False

            def swap_before_staging(length: int) -> str:
                nonlocal swapped
                if not swapped:
                    requested_parent.rename(saved_parent)
                    replacement_parent.rename(requested_parent)
                    swapped = True
                return real_token_hex(length)

            try:
                with patch.object(
                    matchup_calibration_module.secrets,
                    "token_hex",
                    side_effect=swap_before_staging,
                ):
                    with self.assertRaisesRegex(
                        MatchupCalibrationError,
                        "parent or pathname was rebound",
                    ):
                        write_matchup_calibration_readiness_artifact(path, artifact)
                self.assertFalse(path.exists())
                self.assertFalse((saved_parent / path.name).exists())
            finally:
                if swapped:
                    requested_parent.rename(replacement_parent)
                    saved_parent.rename(requested_parent)

    def test_staging_poison_removes_destination_and_temporary_file(self) -> None:
        source_root, _, _, artifact = self._blocked_artifact()
        self.addCleanup(source_root.cleanup)
        raw = render_matchup_calibration_readiness_bytes(artifact)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = root / "readiness.json"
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
                matchup_calibration_module.os,
                "link",
                side_effect=poison_then_link,
            ):
                with self.assertRaises(MatchupCalibrationError):
                    write_matchup_calibration_readiness_artifact(path, artifact)
            self.assertFalse(path.exists())
            self.assertFalse(tuple(root.glob(".readiness.json.*.tmp")))


def _synthetic_fit(
    profile_config=None,
    *,
    scales=None,
    opening_prior_strength=20.0,
    max_abs_logit_adjustment=1.5,
    max_scoring_work=250_000,
    normalized_control_id="blitz",
):
    if profile_config is None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            _, book, selection = _fixture(path)
            evidence = build_player_profile_evidence(
                path,
                selection=selection,
                opening_book=book,
                profile_bounds=_bounds(),
            )
            profile_config = _config(evidence.profile_batch)
    requested_scales = scales or {"rating_residual": 2.0}
    context = MatchupCalibrationContext.from_profile_config(
        profile_config,
        audit_context_id=MATCHUP_CALIBRATION_AUDIT_CONTEXT_ID,
        normalized_control_id=normalized_control_id,
        base_draw_probability=0.25,
        draw_rating_decay=400.0,
        opening_prior_strength=opening_prior_strength,
        max_abs_logit_adjustment=max_abs_logit_adjustment,
        max_scoring_work=max_scoring_work,
    )
    specs = []
    for metric_name in requested_scales:
        spec = profile_config.metric_spec(metric_name)
        if spec is None:
            raise MatchupCalibrationError(
                f"profile config does not declare metric {metric_name}"
            )
        specs.append(MatchupCalibrationFeatureDefinition.from_metric_spec(spec))
    features = tuple(sorted(specs, key=lambda item: item.metric_name))
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    source_ids = ("profile-artifact:side-a", "profile-artifact:side-b")
    rows = []
    outcome_cycle = (
        Outcome.SIDE_A_WIN,
        Outcome.DRAW,
        Outcome.SIDE_B_WIN,
    )
    for index in range(30):
        outcome = outcome_cycle[index % 3]
        base_feature = {
            Outcome.SIDE_A_WIN: 1.0,
            Outcome.DRAW: 0.1 if index % 2 else -0.1,
            Outcome.SIDE_B_WIN: -1.0,
        }[outcome]
        feature_values = {
            name: base_feature if scale > 0.0 else -base_feature
            for name, scale in requested_scales.items()
        }
        event_start = start + timedelta(days=index)
        rows.append(
            MatchupCalibrationDevelopmentRow(
                event_id=f"development-event:{index:03d}",
                event_start_utc=event_start,
                outcome_observed_at_utc=event_start + timedelta(hours=1),
                side_a_player_id=f"player-a-{index}",
                side_b_player_id=f"player-b-{index}",
                side_a_profile_snapshot_id=f"snapshot-a:{index}",
                side_b_profile_snapshot_id=f"snapshot-b:{index}",
                side_a_source_profile_artifact_id=source_ids[0],
                side_b_source_profile_artifact_id=source_ids[1],
                outcome=outcome,
                baseline_probabilities=WdlProbabilities(0.375, 0.25, 0.375),
                feature_values=feature_values,
                feature_evidence_ids=(f"feature-evidence:{index:03d}",),
            )
        )
    dataset = MatchupCalibrationDevelopmentDataset(
        context=context,
        features=features,
        source_profile_artifact_ids=source_ids,
        development_window_start_utc=start,
        development_window_end_utc=start + timedelta(days=30),
        holdout=MatchupCalibrationHoldout.no_holdout(),
        readiness_policy=MatchupCalibrationReadinessPolicy(),
        rows=tuple(rows),
    )
    magnitudes = {abs(float(value)) for value in requested_scales.values()}
    if 0.0 in magnitudes:
        magnitudes.add(1.0)
    candidates = tuple(sorted({0.0, *magnitudes, *(-value for value in magnitudes)}))
    algorithm = MatchupCalibrationAlgorithmConfig(
        coefficient_candidates=candidates,
        coordinate_rounds=4,
        l2_penalty=0.001,
    )
    return profile_config, fit_matchup_calibration(dataset, algorithm)


class FittedMatchupCalibrationTests(unittest.TestCase):
    def test_synthetic_development_fit_is_deterministic_replayable_and_unvalidated(self) -> None:
        _, artifact = _synthetic_fit()
        second = fit_matchup_calibration(artifact.dataset, artifact.algorithm)
        self.assertEqual(artifact, second)
        self.assertGreater(artifact.coefficients["rating_residual"], 0.0)
        self.assertLess(
            artifact.diagnostics.fitted_mean_log_loss,
            artifact.diagnostics.baseline_mean_log_loss,
        )
        self.assertFalse(
            artifact.to_mapping()["claim_boundary"][
                "calibrated_matchup_probability_available"
            ]
        )
        self.assertFalse(
            artifact.to_mapping()["claim_boundary"]["production_forecast_eligible"]
        )
        rendered = render_fitted_matchup_calibration_bytes(artifact)
        self.assertEqual(artifact, load_fitted_matchup_calibration_bytes(rendered))

    def test_coefficients_diagnostics_and_dataset_summaries_are_not_trusted_caches(self) -> None:
        _, artifact = _synthetic_fit()
        with self.assertRaisesRegex(MatchupCalibrationError, "do not replay"):
            replace(artifact, coefficients={"rating_residual": -2.0})
        with self.assertRaisesRegex(MatchupCalibrationError, "do not replay"):
            replace(
                artifact,
                diagnostics=replace(
                    artifact.diagnostics,
                    fitted_mean_log_loss=artifact.diagnostics.fitted_mean_log_loss + 0.01,
                ),
            )
        mapping = artifact.to_mapping()
        mapping["dataset"]["row_count"] = 31
        forged = json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode() + b"\n"
        with self.assertRaisesRegex(MatchupCalibrationError, "summaries"):
            load_fitted_matchup_calibration_bytes(forged)


if __name__ == "__main__":
    unittest.main()
