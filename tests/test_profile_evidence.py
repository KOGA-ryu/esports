from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from analysis_integration_support import tree_snapshot
from probability_lab import profile_evidence as profile_evidence_module
from probability_lab import profile_adapter as profile_adapter_module
from probability_lab.pregame_ratings import (
    RatingAvailabilityPolicy,
    resolve_walk_forward_pregame_ratings,
)
from probability_lab.profile_evidence import (
    PLAYER_PROFILE_EVIDENCE_CONTRACT_VERSION,
    ProfileEvidenceError,
    build_player_profile_evidence,
    render_player_profile_evidence_bytes,
)
from test_profile_adapter import _bounds, _fixture, _mixed_rated_fixture
from test_pregame_ratings import _bounds as _rating_bounds
from test_pregame_ratings import _game


class PlayerProfileEvidenceTests(unittest.TestCase):
    def test_builder_is_deterministic_read_only_and_exactly_replays_runs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            database_path = root / "lab.sqlite3"
            run, book, selection = _fixture(database_path)
            before = tree_snapshot(root)
            with (
                patch.object(
                    profile_adapter_module,
                    "read_persisted_performance_runs",
                    wraps=profile_adapter_module.read_persisted_performance_runs,
                ) as adapter_replay,
                patch.object(
                    profile_evidence_module,
                    "read_persisted_performance_runs",
                    wraps=profile_evidence_module.read_persisted_performance_runs,
                ) as artifact_replay,
                profile_evidence_module._capture_player_profile_evidence_replay_witnesses()
                as captured,
            ):
                first = build_player_profile_evidence(
                    database_path,
                    selection=selection,
                    opening_book=book,
                    profile_bounds=_bounds(),
                )
            second = build_player_profile_evidence(
                database_path,
                selection=selection,
                opening_book=book,
                profile_bounds=_bounds(),
            )
            after = tree_snapshot(root)

        self.assertEqual(before, after)
        self.assertEqual(1, adapter_replay.call_count)
        self.assertEqual(1, artifact_replay.call_count)
        self.assertEqual(1, len(captured))
        self.assertIs(first, captured[0].artifact)
        self.assertEqual(first, second)
        self.assertEqual(first.artifact_id, second.artifact_id)
        self.assertEqual(PLAYER_PROFILE_EVIDENCE_CONTRACT_VERSION, first.contract_version)
        self.assertEqual((2, 2, 0), (
            first.verified_game_count,
            first.included_game_count,
            first.excluded_game_count,
        ))
        self.assertEqual(
            {item.game.source_game_id for item in run.games},
            set(first.rating_observations.source_game_ids),
        )
        self.assertEqual(4, len(first.retrospective_ratings.resolutions))
        self.assertEqual(4, len(first.operational_ratings.resolutions))
        self.assertIs(
            RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED,
            first.retrospective_ratings.availability_policy,
        )
        self.assertIs(
            RatingAvailabilityPolicy.OPERATIONAL_SOURCE,
            first.operational_ratings.availability_policy,
        )

        mapping = first.to_mapping()
        rendered = render_player_profile_evidence_bytes(first)
        self.assertEqual(first.artifact_id, mapping["artifact_id"])
        self.assertTrue(rendered.endswith(b"\n"))
        self.assertEqual(mapping, json.loads(rendered))
        self.assertLessEqual(
            len(rendered),
            profile_evidence_module.MAX_PROFILE_EVIDENCE_MAPPING_BYTES,
        )
        self.assertEqual(
            first.profile_batch.rated_partition.partition_id,
            mapping["profile_observation_batch"]["rated_partition"]["partition_id"],
        )
        self.assertEqual(
            first.rating_observations.batch_id,
            mapping["rating_observation_batch"]["batch_id"],
        )
        self.assertEqual(
            [item.lineage_id for item in first.profile_batch.verified_lineage],
            [
                item["lineage_id"]
                for item in mapping["profile_observation_batch"]["verified_lineage"]
            ],
        )
        self.assertFalse(
            mapping["claim_boundary"]["calibrated_matchup_probability_available"]
        )
        self.assertFalse(mapping["claim_boundary"]["otb_context_supported"])
        self.assertFalse(mapping["claim_boundary"]["tournament_context_supported"])
        self.assertEqual("online", mapping["claim_boundary"]["environment"])
        self.assertEqual(
            json.dumps(mapping, sort_keys=True, separators=(",", ":")),
            json.dumps(first.to_mapping(), sort_keys=True, separators=(",", ":")),
        )
        with patch.object(
            profile_evidence_module,
            "MAX_PROFILE_EVIDENCE_MAPPING_BYTES",
            1,
        ):
            with self.assertRaisesRegex(ProfileEvidenceError, "serialization bound"):
                first.to_mapping()

    def test_excluded_game_stays_verified_but_cannot_enter_rating_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "lab.sqlite3"
            run, book, selection = _mixed_rated_fixture(database_path)
            artifact = build_player_profile_evidence(
                database_path,
                selection=selection,
                opening_book=book,
                profile_bounds=_bounds(),
            )
            unrated_artifact = build_player_profile_evidence(
                database_path,
                selection=replace(selection, expected_rated=False),
                opening_book=book,
                profile_bounds=_bounds(),
            )

        partition = artifact.profile_batch.rated_partition
        self.assertEqual((2, 1, 1), (
            artifact.verified_game_count,
            artifact.included_game_count,
            artifact.excluded_game_count,
        ))
        self.assertEqual(2, len(artifact.performance_replay))
        self.assertEqual(2, len(artifact.profile_batch.verified_lineage))
        self.assertEqual(1, artifact.rating_observations.source_game_count)
        self.assertEqual(set(partition.included_game_ids), set(
            artifact.rating_observations.source_game_ids
        ))
        self.assertTrue(
            set(partition.excluded_game_ids).isdisjoint(
                artifact.rating_observations.source_game_ids
            )
        )
        for batch in (artifact.retrospective_ratings, artifact.operational_ratings):
            self.assertEqual(2, len(batch.resolutions))
            self.assertEqual(
                set(partition.included_game_ids),
                {item.target.source_game_id for item in batch.resolutions},
            )
        self.assertEqual(
            {item.game.source_game_id for item in run.games},
            {item.source_game_id for item in artifact.performance_replay},
        )
        self.assertEqual(
            set(partition.excluded_game_ids),
            set(unrated_artifact.rating_observations.source_game_ids),
        )
        self.assertEqual(
            set(partition.included_game_ids),
            set(unrated_artifact.profile_batch.rated_partition.excluded_game_ids),
        )

    def test_all_excluded_selection_is_an_honest_empty_rating_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "lab.sqlite3"
            _, book, selection = _fixture(database_path)
            artifact = build_player_profile_evidence(
                database_path,
                selection=replace(selection, expected_rated=False),
                opening_book=book,
                profile_bounds=_bounds(),
            )

        self.assertEqual((2, 0, 2), (
            artifact.verified_game_count,
            artifact.included_game_count,
            artifact.excluded_game_count,
        ))
        self.assertEqual((), artifact.profile_batch.observations)
        self.assertEqual((), artifact.rating_observations.observations)
        self.assertEqual((), artifact.retrospective_ratings.resolutions)
        self.assertEqual((), artifact.operational_ratings.resolutions)
        mapping = artifact.to_mapping()
        self.assertEqual(0, mapping["counts"]["included_games"])
        self.assertEqual([], mapping["rating_observation_batch"]["source_game_ids"])

    def test_policy_or_corpus_substitution_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "lab.sqlite3"
            _, book, selection = _fixture(database_path)
            artifact = build_player_profile_evidence(
                database_path,
                selection=selection,
                opening_book=book,
                profile_bounds=_bounds(),
            )
            empty = build_player_profile_evidence(
                database_path,
                selection=replace(selection, expected_rated=False),
                opening_book=book,
                profile_bounds=_bounds(),
            )

        with self.assertRaisesRegex(ProfileEvidenceError, "policies are interchanged"):
            replace(
                artifact,
                retrospective_ratings=artifact.operational_ratings,
                operational_ratings=artifact.retrospective_ratings,
            )
        with self.assertRaisesRegex(ProfileEvidenceError, "rated inclusion set"):
            replace(artifact, rating_observations=empty.rating_observations)

    def test_selected_mapping_retains_complete_policy_and_source_lineage(self) -> None:
        old = _game(0, start_minutes=0, white_rating=1501)
        target = _game(1, start_minutes=30, white_rating=1517)
        batch = resolve_walk_forward_pregame_ratings(
            (target, old),
            availability_policy=RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED,
            bounds=_rating_bounds(),
        )
        mapping = profile_evidence_module._walk_forward_mapping(batch)
        selected = next(item for item in mapping["resolutions"] if item["status"] == "selected")

        self.assertEqual(batch.walk_forward_id, mapping["walk_forward_id"])
        self.assertEqual(
            RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED.value,
            selected["availability_policy"],
        )
        self.assertEqual(
            selected["evidence"]["evidence_id"],
            selected["lineage"]["evidence_id"],
        )
        self.assertEqual(
            selected["lineage"]["observation_id"],
            selected["lineage"]["source_observation"]["observation_id"],
        )
        self.assertEqual(
            selected["target"]["target_id"],
            selected["lineage"]["target"]["target_id"],
        )
        self.assertIn("lineage_id", selected["lineage"])
        self.assertIn("rating_fact_id", selected["lineage"]["source_observation"])
        self.assertIn("audit_id", selected["audit"])


if __name__ == "__main__":
    unittest.main()
