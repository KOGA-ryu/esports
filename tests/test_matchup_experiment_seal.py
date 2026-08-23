from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import hashlib
from itertools import permutations
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from probability_lab import matchup_experiment_seal as seal_module
import probability_lab.selective_game_report_publication as publication_module
from probability_lab.matchup_experiment_seal import (
    ChessMatchupEstimandPolicy,
    MatchupAcquisitionSchedulePolicy,
    MatchupAcquisitionUnit,
    MatchupDependenceEvaluationPolicy,
    MatchupExperimentSealError,
    MatchupFeaturePolicy,
    ProspectiveMatchupExperimentSeal,
    ProspectiveMatchupExperimentSealResult,
    build_prospective_matchup_experiment_seal_result,
    canonical_matchup_experiment_seal_filename,
    canonicalize_matchup_acquisition_units,
    canonicalize_matchup_player_ids,
    load_prospective_matchup_experiment_seal,
    parse_prospective_matchup_experiment_seal,
    render_prospective_matchup_experiment_seal_bytes,
    validate_prospective_matchup_experiment_seal_bytes,
    write_prospective_matchup_experiment_seal,
)


UTC = timezone.utc
INVENTORY_ID = "chess-game-candidate-inventory-v1:" + "a" * 64
PARTITION_SPEC_ID = "cohort-candidate-partition-spec-v1:" + "b" * 64


def _at(year: int, month: int, day: int, hour: int = 0) -> datetime:
    return datetime(year, month, day, hour, tzinfo=UTC)


def _seal(
    *,
    player_order: tuple[str, ...] = ("alpha", "beta"),
    unit_order_reversed: bool = False,
) -> ProspectiveMatchupExperimentSeal:
    players = canonicalize_matchup_player_ids(player_order)
    estimand = ChessMatchupEstimandPolicy(
        player_ids=players,
        development_start_utc=_at(2026, 8, 1),
        development_end_utc=_at(2026, 9, 1),
        evaluation_start_utc=_at(2026, 9, 1),
        evaluation_end_utc=_at(2026, 10, 1),
        time_class="blitz",
        time_control="300",
    )
    units = [
        MatchupAcquisitionUnit(
            player_id=player,
            month="2026-08",
            scheduled_retrieval_at_utc=_at(2026, 8, 31, 23),
            purpose="pregame-evidence-snapshot",
        )
        for player in players
    ] + [
        MatchupAcquisitionUnit(
            player_id=player,
            month="2026-09",
            scheduled_retrieval_at_utc=_at(2026, 10, 1),
            purpose="evaluation-label-capture",
        )
        for player in players
    ]
    if unit_order_reversed:
        units.reverse()
    schedule = MatchupAcquisitionSchedulePolicy(
        units=canonicalize_matchup_acquisition_units(units)
    )
    return ProspectiveMatchupExperimentSeal(
        planning_inventory_id=INVENTORY_ID,
        planning_partition_spec_id=PARTITION_SPEC_ID,
        declared_at_utc=_at(2026, 8, 22),
        estimand=estimand,
        acquisition_schedule=schedule,
        feature_policy=MatchupFeaturePolicy(),
        dependence_evaluation_policy=MatchupDependenceEvaluationPolicy(),
    )


class MatchupExperimentSealTests(unittest.TestCase):
    def test_policy_is_outcome_free_and_claim_boundary_is_honest(self) -> None:
        value = _seal()
        mapping = value.to_mapping()

        self.assertEqual("planning-only", mapping["readiness"]["status"])
        self.assertFalse(mapping["claim_boundary"]["evaluation_outcomes_retained"])
        self.assertFalse(mapping["claim_boundary"]["fit_artifact_retained"])
        self.assertFalse(
            mapping["claim_boundary"]["outcome_blind_human_choice_authenticated"]
        )
        self.assertEqual(
            "declared-not-authenticated",
            mapping["claim_boundary"]["prospective_timing_status"],
        )
        self.assertIn(
            "external_timestamp_attestation_not_bound",
            mapping["readiness"]["blockers"],
        )
        self.assertIn(
            "effective_sample_size_not_estimated",
            mapping["readiness"]["blockers"],
        )
        self.assertFalse(mapping["claim_boundary"]["coefficients_retained"])
        def keys(member):
            if isinstance(member, dict):
                return set(member) | {
                    nested
                    for value in member.values()
                    for nested in keys(value)
                }
            if isinstance(member, list):
                return {nested for value in member for nested in keys(value)}
            return set()

        self.assertNotIn("result", keys(mapping))
        self.assertNotIn("coefficients", keys(mapping))

    def test_input_order_and_external_outcome_permutation_do_not_change_seal(self) -> None:
        first = _seal(player_order=("alpha", "beta"))
        second = _seal(
            player_order=("beta", "alpha"),
            unit_order_reversed=True,
        )

        self.assertEqual(first.seal_id, second.seal_id)
        self.assertEqual(
            render_prospective_matchup_experiment_seal_bytes(first),
            render_prospective_matchup_experiment_seal_bytes(second),
        )
        base_id = first.seal_id
        base_units = tuple(unit.unit_id for unit in first.acquisition_schedule.units)
        for labels in permutations(("white_win", "draw", "black_win")):
            forged = json.loads(json.dumps(first.to_mapping()))
            forged["post_selection_audit"] = {
                "outcomes": list(labels),
                "score": labels.index("white_win"),
            }
            with self.subTest(labels=labels):
                with self.assertRaises(MatchupExperimentSealError):
                    parse_prospective_matchup_experiment_seal(forged)
                self.assertEqual(base_id, first.seal_id)
                self.assertEqual(
                    base_units,
                    tuple(unit.unit_id for unit in first.acquisition_schedule.units),
                )

    def test_v1_requires_one_consecutive_full_month_per_window(self) -> None:
        value = _seal()
        with self.assertRaisesRegex(
            MatchupExperimentSealError,
            "consecutive full UTC development and evaluation months",
        ):
            replace(
                value.estimand,
                evaluation_end_utc=_at(2026, 11, 1),
            )
        with self.assertRaisesRegex(
            MatchupExperimentSealError,
            "consecutive full UTC development and evaluation months",
        ):
            replace(
                value.estimand,
                development_start_utc=_at(2026, 7, 1),
            )

    def test_exact_scope_and_separate_operational_clocks_are_frozen(self) -> None:
        mapping = _seal().to_mapping()
        estimand = mapping["estimand"]
        feature = mapping["feature_policy"]

        self.assertEqual("blitz", estimand["time_class"])
        self.assertEqual("300", estimand["time_control"])
        self.assertEqual("online", estimand["environment"])
        self.assertEqual("chess", estimand["rules"])
        self.assertTrue(estimand["rated"])
        self.assertEqual(
            "source-only-operational-strictly-before-target-start-v1",
            feature["rating_evidence_clock"],
        )
        self.assertEqual(
            "complete-derived-operational-strictly-before-target-start-v1",
            feature["history_evidence_clock"],
        )
        self.assertEqual(
            "exclude-target-and-same-time-or-future-evidence-v1",
            feature["target_game_exclusion_policy"],
        )

    def test_strict_chronology_and_schedule_coverage_fail_closed(self) -> None:
        value = _seal()
        with self.assertRaises(MatchupExperimentSealError):
            replace(value, declared_at_utc=value.estimand.evaluation_start_utc)

        units = list(value.acquisition_schedule.units)
        snapshot_index = next(
            index
            for index, unit in enumerate(units)
            if unit.player_id == "alpha"
            and unit.purpose == "pregame-evidence-snapshot"
        )
        units[snapshot_index] = replace(
            units[snapshot_index],
            scheduled_retrieval_at_utc=value.estimand.evaluation_start_utc,
        )
        changed = MatchupAcquisitionSchedulePolicy(
            canonicalize_matchup_acquisition_units(units)
        )
        with self.assertRaisesRegex(
            MatchupExperimentSealError,
            "pre-evaluation evidence snapshot",
        ):
            replace(value, acquisition_schedule=changed)

        units = list(value.acquisition_schedule.units)
        units[snapshot_index] = replace(
            units[snapshot_index],
            month="2026-07",
        )
        with self.assertRaisesRegex(
            MatchupExperimentSealError,
            "pre-evaluation evidence snapshot",
        ):
            replace(
                value,
                acquisition_schedule=MatchupAcquisitionSchedulePolicy(
                    canonicalize_matchup_acquisition_units(units)
                ),
            )

        units = list(value.acquisition_schedule.units)
        label_index = next(
            index
            for index, unit in enumerate(units)
            if unit.purpose == "evaluation-label-capture"
        )
        units[label_index] = replace(
            units[label_index],
            scheduled_retrieval_at_utc=_at(2026, 9, 30, 23),
        )
        with self.assertRaisesRegex(MatchupExperimentSealError, "cannot precede"):
            replace(
                value,
                acquisition_schedule=MatchupAcquisitionSchedulePolicy(
                    canonicalize_matchup_acquisition_units(units)
                ),
            )

        future = replace(
            value.acquisition_schedule.units[0],
            month="2026-09",
            scheduled_retrieval_at_utc=_at(2026, 8, 31),
        )
        units = (future, *value.acquisition_schedule.units[1:])
        with self.assertRaisesRegex(MatchupExperimentSealError, "future player-month"):
            replace(
                value,
                acquisition_schedule=MatchupAcquisitionSchedulePolicy(
                    canonicalize_matchup_acquisition_units(units)
                ),
            )

    def test_parser_replays_all_ids_and_rejects_labels_or_coefficients(self) -> None:
        value = _seal()
        mapping = value.to_mapping()
        self.assertEqual(value, parse_prospective_matchup_experiment_seal(mapping))

        forged = json.loads(json.dumps(mapping))
        forged["result"] = "white_win"
        with self.assertRaises(MatchupExperimentSealError):
            parse_prospective_matchup_experiment_seal(forged)

        forged = json.loads(json.dumps(mapping))
        forged["feature_policy"]["coefficient"] = 0
        with self.assertRaises(MatchupExperimentSealError):
            parse_prospective_matchup_experiment_seal(forged)

        forged = json.loads(json.dumps(mapping))
        forged["matchup_score"] = 0
        with self.assertRaises(MatchupExperimentSealError):
            parse_prospective_matchup_experiment_seal(forged)

        forged = json.loads(json.dumps(mapping))
        forged["planning_inputs"]["inventory_id"] = (
            "chess-game-candidate-inventory-v1:" + "0" * 64
        )
        with self.assertRaisesRegex(MatchupExperimentSealError, "canonical replay"):
            parse_prospective_matchup_experiment_seal(forged)

    def test_bytes_are_strict_bounded_and_canonical(self) -> None:
        value = _seal()
        raw = render_prospective_matchup_experiment_seal_bytes(value)
        self.assertEqual(value, validate_prospective_matchup_experiment_seal_bytes(raw))

        duplicate = raw.replace(
            b'{"acquisition_schedule":',
            b'{"seal_id":"x","acquisition_schedule":',
            1,
        )
        with self.assertRaises(MatchupExperimentSealError):
            validate_prospective_matchup_experiment_seal_bytes(duplicate)
        with self.assertRaises(MatchupExperimentSealError):
            validate_prospective_matchup_experiment_seal_bytes(raw[:-1])
        with self.assertRaises(MatchupExperimentSealError):
            validate_prospective_matchup_experiment_seal_bytes(
                raw.replace(b'"unit_count":4', b'"unit_count":4.0', 1)
            )
        with self.assertRaises(MatchupExperimentSealError):
            validate_prospective_matchup_experiment_seal_bytes(
                raw.replace(
                    b'"unit_count":4',
                    b'"unit_count":999999999999999999999999999999999999999999',
                    1,
                )
            )
        with self.assertRaises(MatchupExperimentSealError):
            validate_prospective_matchup_experiment_seal_bytes(
                raw.replace(b'"unit_count":4', b'"unit_count":NaN', 1)
            )

    def test_dto_replace_and_object_new_forgery_cannot_emit(self) -> None:
        value = _seal()
        forged_estimand = object.__new__(ChessMatchupEstimandPolicy)
        for name in ChessMatchupEstimandPolicy.__dataclass_fields__:
            object.__setattr__(forged_estimand, name, getattr(value.estimand, name))
        object.__setattr__(forged_estimand, "rules", "atomic")
        with self.assertRaises(MatchupExperimentSealError):
            forged_estimand.to_mapping()

        forged_seal = object.__new__(ProspectiveMatchupExperimentSeal)
        for name in ProspectiveMatchupExperimentSeal.__dataclass_fields__:
            object.__setattr__(forged_seal, name, getattr(value, name))
        object.__setattr__(
            forged_seal,
            "planning_inventory_id",
            "fake-inventory-v1:" + "0" * 64,
        )
        with self.assertRaises(MatchupExperimentSealError):
            forged_seal.to_mapping()
        with self.assertRaises(MatchupExperimentSealError):
            forged_seal.seal_id  # noqa: B018

        forged_result = object.__new__(ProspectiveMatchupExperimentSealResult)
        object.__setattr__(forged_result, "seal", value)
        object.__setattr__(
            forged_result,
            "output_path",
            Path("/does/not/exist") / canonical_matchup_experiment_seal_filename(value),
        )
        object.__setattr__(forged_result, "write_output", True)
        with self.assertRaises(MatchupExperimentSealError):
            forged_result.to_mapping()
        with self.assertRaises(MatchupExperimentSealError):
            forged_result.result_id  # noqa: B018

    def test_dry_run_is_path_private_and_never_calls_writer(self) -> None:
        value = _seal()
        with tempfile.TemporaryDirectory() as first_directory, tempfile.TemporaryDirectory() as second_directory:
            first_root = Path(first_directory).resolve()
            second_root = Path(second_directory).resolve()
            with patch.object(
                seal_module,
                "write_prospective_matchup_experiment_seal",
            ) as writer:
                first = build_prospective_matchup_experiment_seal_result(
                    value,
                    first_root,
                )
                second = build_prospective_matchup_experiment_seal_result(
                    value,
                    second_root,
                )
            writer.assert_not_called()
            self.assertEqual(first.result_id, second.result_id)
            self.assertEqual(first.to_mapping(), second.to_mapping())
            self.assertNotIn(str(first_root), json.dumps(first.to_mapping()))
            self.assertEqual("not-requested", first.to_mapping()["output"]["status"])
            self.assertEqual([], list(first_root.iterdir()))
            self.assertEqual([], list(second_root.iterdir()))

    def test_writer_create_exact_reuse_conflict_mode_and_symlink(self) -> None:
        value = _seal()
        raw = render_prospective_matchup_experiment_seal_bytes(value)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = root / canonical_matchup_experiment_seal_filename(value)

            first = write_prospective_matchup_experiment_seal(path, value)
            second = write_prospective_matchup_experiment_seal(path, value)
            self.assertEqual(first, second)
            self.assertEqual(raw, path.read_bytes())
            self.assertEqual(0o600, path.stat().st_mode & 0o777)
            published = ProspectiveMatchupExperimentSealResult(value, path, True)
            self.assertEqual(
                "verified-present",
                published.to_mapping()["output"]["status"],
            )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = root / canonical_matchup_experiment_seal_filename(value)
            path.write_bytes(b"conflicting bytes\n")
            path.chmod(0o600)
            with self.assertRaises(MatchupExperimentSealError):
                write_prospective_matchup_experiment_seal(path, value)
            with self.assertRaises(MatchupExperimentSealError):
                ProspectiveMatchupExperimentSealResult(value, path, True)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = root / canonical_matchup_experiment_seal_filename(value)
            path.write_bytes(raw)
            path.chmod(0o644)
            with self.assertRaises(MatchupExperimentSealError):
                write_prospective_matchup_experiment_seal(path, value)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            direct = root / "direct"
            direct.mkdir()
            alias = root / "alias"
            alias.symlink_to(direct, target_is_directory=True)
            with self.assertRaises(MatchupExperimentSealError):
                build_prospective_matchup_experiment_seal_result(value, alias)

    def test_writer_parent_rebind_and_staging_poison_preserve_unowned_files(self) -> None:
        value = _seal()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            parent = root / "bound"
            parent.mkdir()
            output = parent / canonical_matchup_experiment_seal_filename(value)
            real_link = publication_module.os.link

            def rebind_after_link(*args, **kwargs):
                real_link(*args, **kwargs)
                parent.rename(root / "old-bound")
                parent.mkdir()

            with patch.object(
                publication_module.os,
                "link",
                side_effect=rebind_after_link,
            ):
                with self.assertRaises(MatchupExperimentSealError):
                    write_prospective_matchup_experiment_seal(output, value)
            self.assertFalse(output.exists())
            self.assertFalse((root / "old-bound" / output.name).exists())

            poison = parent / f".{output.name}.{'a' * 32}.tmp"
            poison.write_text("unowned")
            with patch.object(
                publication_module.secrets,
                "token_hex",
                return_value="a" * 32,
            ):
                with self.assertRaises(MatchupExperimentSealError):
                    write_prospective_matchup_experiment_seal(output, value)
            self.assertEqual("unowned", poison.read_text())
            self.assertFalse(output.exists())

    def test_result_builder_pins_parent_through_writer_entry(self) -> None:
        value = _seal()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            parent = root / "bound"
            parent.mkdir()
            old_parent = root / "old-bound"
            real_writer = seal_module._write_prospective_matchup_experiment_seal

            def rebind_before_writer(path, seal, *, expected_parent_identity):
                parent.rename(old_parent)
                parent.mkdir()
                return real_writer(
                    path,
                    seal,
                    expected_parent_identity=expected_parent_identity,
                )

            with patch.object(
                seal_module,
                "_write_prospective_matchup_experiment_seal",
                side_effect=rebind_before_writer,
            ):
                with self.assertRaises(MatchupExperimentSealError):
                    build_prospective_matchup_experiment_seal_result(
                        value,
                        parent,
                        write_output=True,
                    )
            self.assertEqual([], list(parent.iterdir()))
            self.assertEqual([], list(old_parent.iterdir()))

    def test_real_shape_player_universe_produces_exact_two_units_each(self) -> None:
        players = tuple(f"player-{index:02d}" for index in range(28))
        value = _seal(player_order=players, unit_order_reversed=True)
        mapping = value.to_mapping()

        self.assertEqual("planning-only", mapping["readiness"]["status"])
        self.assertEqual(56, mapping["acquisition_schedule"]["unit_count"])
        self.assertEqual(
            {player: 2 for player in players},
            {
                player: sum(
                    unit.player_id == player
                    for unit in value.acquisition_schedule.units
                )
                for player in players
            },
        )
        self.assertIn(
            "sealed_player_universe_below_minimum_distinct_players",
            mapping["readiness"]["blockers"],
        )
        self.assertFalse(mapping["readiness"]["raw_n_claimed_as_effective_n"])

    def test_loader_requires_direct_mode_0600_and_exact_bytes(self) -> None:
        value = _seal()
        raw = render_prospective_matchup_experiment_seal_bytes(value)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = root / "seal-spec.json"
            path.write_bytes(raw)
            path.chmod(0o600)
            self.assertEqual(value, load_prospective_matchup_experiment_seal(path))
            alias = root / "alias.json"
            alias.symlink_to(path)
            with self.assertRaises(MatchupExperimentSealError):
                load_prospective_matchup_experiment_seal(alias)
            path.chmod(0o644)
            with self.assertRaises(MatchupExperimentSealError):
                load_prospective_matchup_experiment_seal(path)

    def test_bounds_preflight_iterables_without_consuming_tail(self) -> None:
        consumed = 0

        def players():
            nonlocal consumed
            for index in range(10_000):
                consumed += 1
                yield f"player-{index}"

        with self.assertRaises(MatchupExperimentSealError):
            canonicalize_matchup_player_ids(players())
        self.assertEqual(seal_module.MAX_MATCHUP_SEAL_PLAYERS + 1, consumed)

    def test_file_name_digest_and_bytes_are_content_addressed(self) -> None:
        value = _seal()
        raw = render_prospective_matchup_experiment_seal_bytes(value)
        self.assertTrue(
            canonical_matchup_experiment_seal_filename(value).endswith(
                value.seal_id.rsplit(":", 1)[1] + ".json"
            )
        )
        self.assertRegex(hashlib.sha256(raw).hexdigest(), r"^[0-9a-f]{64}$")


if __name__ == "__main__":
    unittest.main()
