from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from analysis_integration_support import opening_book_for_moves
from probability_lab.analysis_pipeline import run_analysis_pipeline
from probability_lab import candidate_expansion as expansion_module
from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.candidate_expansion import (
    CandidateExpansionBounds,
    CandidateExpansionError,
    CandidateExpansionPolicy,
    ExpansionWriteStatus,
    FrozenPlayerMonthAudit,
    build_candidate_expansion_plan,
    load_candidate_expansion_policy,
    render_candidate_expansion_plan_bytes,
    validate_candidate_expansion_plan_bytes,
    write_candidate_expansion_plan,
)
from probability_lab.candidate_inventory import (
    CandidateAcquisition,
    build_game_candidate_inventory,
)
from probability_lab.classification_evidence import read_classification_evidence
from probability_lab.move_evidence import read_move_game_evidence
from probability_lab.move_vocabulary import MoveVocabularyParameters
from probability_lab.performance_evidence import run_performance_batch
from probability_lab.performance_replay import read_persisted_performance_runs
from probability_lab.profile_adapter import ProfileAdapterSelection
from probability_lab.profile_evidence import build_player_profile_evidence
from test_candidate_inventory import (
    MANIFEST_ID,
    _acquisitions,
    _bounds,
    _clone_acquisition,
)
from test_descriptive_analysis import _VariedLegalEngine
from test_performance_evidence import (
    MONTH_JSON,
    MONTH_PGN,
    RETRIEVED,
    USERNAME,
    _create_source_store,
)


def _outcome_bodies(*, flipped: bool) -> tuple[bytes, bytes]:
    if not flipped:
        return MONTH_JSON.read_bytes(), MONTH_PGN.read_bytes()
    blocks = MONTH_PGN.read_text().strip().split("\n\n[Event ")
    first = blocks[0]
    second = "[Event " + blocks[1]
    first_header, _ = first.rsplit("\n\n", 1)
    second_header, _ = second.rsplit("\n\n", 1)
    first = first_header.replace('[Result "0-1"]', '[Result "1-0"]') + (
        "\n\n1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# 1-0"
    )
    second = second_header.replace('[Result "1-0"]', '[Result "0-1"]') + (
        "\n\n1. f3 e5 2. g4 Qh4# 0-1"
    )
    pgn = first + "\n\n" + second + "\n"
    payload = json.loads(MONTH_JSON.read_text())
    payload["games"][0]["white"]["result"] = "win"
    payload["games"][0]["black"]["result"] = "checkmated"
    payload["games"][0]["pgn"] = first
    payload["games"][1]["white"]["result"] = "checkmated"
    payload["games"][1]["black"]["result"] = "win"
    payload["games"][1]["pgn"] = second
    return json.dumps(payload, separators=(",", ":")).encode(), pgn.encode()


def _variant_acquisitions(path: Path, *, flipped: bool) -> tuple[CandidateAcquisition, ...]:
    json_body, pgn_body = _outcome_bodies(flipped=flipped)
    json_id, _, _ = _create_source_store(
        path,
        json_body=json_body,
        pgn_body=pgn_body,
    )
    result = run_performance_batch(
        path,
        username=USERNAME,
        acquisition_id=json_id,
        engine=_VariedLegalEngine(),
        clock=lambda: RETRIEVED,
        max_games=2,
    )
    assert result.run_id is not None
    run = read_persisted_performance_runs(path, run_ids=(result.run_id,))[0]
    book = opening_book_for_moves(run.games[0].game.uci_game.moves)
    vocabulary = MoveVocabularyParameters()
    pipeline = run_analysis_pipeline(
        path,
        run_ids=(run.run_id,),
        opening_book=book,
        move_vocabulary=vocabulary,
        clock=lambda: datetime(2025, 2, 2, tzinfo=timezone.utc),
    )
    assert pipeline.error_games == 0
    selection = ProfileAdapterSelection(
        source_run_ids=(run.run_id,),
        tracked_username=run.username.casefold(),
        expected_engine_config_id=run.engine.config_id,
        move_vocabulary_id=vocabulary.vocabulary_id,
        opening_corpus_id=book.corpus_id,
        expected_rated=True,
    )
    artifact = build_player_profile_evidence(
        path,
        selection=selection,
        opening_book=book,
        profile_bounds=_bounds(),
    )
    lineages = {
        item.source_game_id: item for item in artifact.profile_batch.verified_lineage
    }
    partitions = {
        item.source_game_id: item
        for item in artifact.profile_batch.rated_partition.entries
    }
    return tuple(
        CandidateAcquisition(
            manifest_id=MANIFEST_ID,
            cohort_username=run.username.casefold(),
            store_path=path.resolve(),
            source_profile_artifact_id=artifact.artifact_id,
            source_profile_batch_id=artifact.profile_batch.batch_id,
            source_profile_selection_id=artifact.profile_batch.selection.selection_id,
            source_rated_partition_id=artifact.profile_batch.rated_partition.partition_id,
            run=run,
            analysis=analysis,
            profile_lineage=lineages[analysis.game.source_game_id],
            rated_partition_entry=partitions[analysis.game.source_game_id],
            move=read_move_game_evidence(
                path,
                lineages[analysis.game.source_game_id].move_evidence_id,
            ),
            classification=read_classification_evidence(
                path,
                lineages[analysis.game.source_game_id].classification_evidence_id,
                book=book,
            ),
        )
        for analysis in run.games
    )


def _decision_rows(plan) -> tuple[tuple[object, ...], ...]:
    return tuple(
        (
            item.rank,
            item.player_id,
            item.month,
            item.unit_kind,
            item.selection_status,
            item.known_reciprocal_overlap_opportunity_source_game_ids,
        )
        for item in plan.ranked_units
    )


class CandidateExpansionTests(unittest.TestCase):
    def test_outcome_permutation_does_not_change_plan_id_order_or_selection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline = build_game_candidate_inventory(
                _variant_acquisitions(root / "baseline.sqlite3", flipped=False),
                manifest_id=MANIFEST_ID,
            )
            flipped = build_game_candidate_inventory(
                _variant_acquisitions(root / "flipped.sqlite3", flipped=True),
                manifest_id=MANIFEST_ID,
            )
            first = build_candidate_expansion_plan(baseline)
            second = build_candidate_expansion_plan(flipped)

        self.assertNotEqual(baseline.inventory_id, flipped.inventory_id)
        self.assertEqual(first.source_structure_id, second.source_structure_id)
        self.assertEqual(first.plan_id, second.plan_id)
        self.assertEqual(_decision_rows(first), _decision_rows(second))
        self.assertNotEqual(first.artifact_id, second.artifact_id)

    def test_input_order_relocation_and_extra_consistent_lineage_are_decision_neutral(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            values = _acquisitions(root / "origin.sqlite3")
            baseline = build_game_candidate_inventory(values, manifest_id=MANIFEST_ID)
            reordered = build_game_candidate_inventory(
                tuple(reversed(values)), manifest_id=MANIFEST_ID
            )
            relocated = build_game_candidate_inventory(
                tuple(replace(item, store_path=root / "moved.sqlite3") for item in values),
                manifest_id=MANIFEST_ID,
            )
            duplicate = _clone_acquisition(
                values[0], profile_artifact_suffix="extra-retained-lineage"
            )
            extra_lineage = build_game_candidate_inventory(
                (*values, duplicate), manifest_id=MANIFEST_ID
            )
            plans = tuple(
                build_candidate_expansion_plan(item)
                for item in (baseline, reordered, relocated, extra_lineage)
            )

        self.assertEqual(1, len({item.plan_id for item in plans}))
        self.assertEqual(1, len({_decision_rows(item) for item in plans}))
        self.assertNotEqual(plans[0].artifact_id, plans[-1].artifact_id)
        self.assertNotIn(str(root), render_candidate_expansion_plan_bytes(plans[0]).decode())

    def test_frozen_months_are_excluded_and_revision_ambiguity_is_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            inventory = build_game_candidate_inventory(
                _acquisitions(Path(directory) / "lab.sqlite3"),
                manifest_id=MANIFEST_ID,
            )
            plan = build_candidate_expansion_plan(inventory)

        self.assertEqual(("hikaru-fixture", "2025-01"), (
            plan.frozen_player_months[0].player_id,
            plan.frozen_player_months[0].month,
        ))
        self.assertNotIn(
            ("hikaru-fixture", "2025-01"),
            {(item.player_id, item.month) for item in plan.ranked_units},
        )
        audit = FrozenPlayerMonthAudit(
            player_id="alpha",
            month="2025-01",
            bundle_ids=("chesscom-month-bundle-v2:" + "a" * 64, "chesscom-month-bundle-v2:" + "b" * 64),
            source_game_ids=("chesscom-game-v1:" + "a" * 64,),
            acquisition_lineage_ids=("candidate-acquisition-lineage-v1:" + "a" * 64,),
            exclusion_reason="already-frozen-multiple-exact-bundles-no-revision-preference",
        )
        self.assertIn("no-revision-preference", audit.exclusion_reason)

    def test_lookback_requires_strictly_earlier_month_and_never_guarantees_yield(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            inventory = build_game_candidate_inventory(
                _acquisitions(Path(directory) / "lab.sqlite3"),
                manifest_id=MANIFEST_ID,
            )
            plan = build_candidate_expansion_plan(inventory)

        units = {(item.player_id, item.month): item for item in plan.ranked_units}
        self.assertNotIn(("opponent-one", "2024-12"), units)
        lookback = units[("opponent-two", "2024-12")]
        self.assertEqual("strict-prior-lookback-month", lookback.unit_kind)
        self.assertEqual(
            (),
            lookback.known_reciprocal_overlap_opportunity_source_game_ids,
        )
        self.assertTrue(lookback.strictly_prior_target_game_ids)
        for justification in lookback.justifications:
            self.assertLess(
                datetime(2025, 1, 1, tzinfo=timezone.utc),
                justification.event_start_utc,
            )

    def test_claims_separate_known_overlap_from_unknown_yield_and_operational_zero(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            inventory = build_game_candidate_inventory(
                _acquisitions(Path(directory) / "lab.sqlite3"),
                manifest_id=MANIFEST_ID,
            )
            plan = build_candidate_expansion_plan(inventory)

        mapping = plan.to_mapping()
        self.assertEqual(
            "none-no-acquisition",
            mapping["claim_boundary"]["guaranteed_gain_scope"],
        )
        self.assertEqual(plan.coverage_before, plan.coverage_known_after_selected)
        self.assertGreaterEqual(
            plan.known_overlap_counterfactual_after_selected.reciprocal_game_count,
            plan.coverage_before.reciprocal_game_count,
        )
        self.assertEqual("unknown-not-estimated", mapping["claim_boundary"]["unseen_archive_yield"])
        for unit in mapping["ranked_units"]:
            boundary = unit["claim_boundary"]
            self.assertEqual(0, boundary["guaranteed_new_candidate_games"])
            self.assertEqual(0, boundary["guaranteed_operational_repairs"])
            self.assertEqual("impossible-posthoc", boundary["operational_repair_status"])
        self.assertFalse(plan.split_readiness.fit_unlock)
        self.assertIn("effective_sample_size_not_estimated", plan.split_readiness.blockers)
        self.assertIn("operational_evidence_unavailable", plan.split_readiness.blockers)
        self.assertIn("sealed_holdout_partition_not_bound", plan.split_readiness.blockers)
        self.assertIn("outcome_balance_unassessed", plan.split_readiness.blockers)

    def test_bounds_forgery_and_strict_bytes_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            inventory = build_game_candidate_inventory(
                _acquisitions(Path(directory) / "lab.sqlite3"),
                manifest_id=MANIFEST_ID,
            )
            with patch.object(expansion_module, "validate_game_candidate_inventory") as validate:
                with self.assertRaisesRegex(CandidateExpansionError, "preflight"):
                    build_candidate_expansion_plan(
                        inventory,
                        bounds=CandidateExpansionBounds(max_games=1),
                    )
                validate.assert_not_called()
            plan = build_candidate_expansion_plan(inventory)
            raw = render_candidate_expansion_plan_bytes(plan)
            forged = object.__new__(type(plan))
            for name in plan.__dataclass_fields__:
                object.__setattr__(forged, name, getattr(plan, name))
            object.__setattr__(
                forged,
                "source_structure_id",
                semantic_id(
                    "candidate-expansion-outcome-blind-structure-v1",
                    {"forged": True},
                ),
            )
            with self.assertRaises(CandidateExpansionError):
                forged.to_mapping()
            with self.assertRaises(CandidateExpansionError):
                _ = forged.plan_id
            with self.assertRaises(CandidateExpansionError):
                validate_candidate_expansion_plan_bytes(raw + b" ", replayed=plan)
            with self.assertRaisesRegex(CandidateExpansionError, "strict JSON"):
                validate_candidate_expansion_plan_bytes(
                    b'{"n":' + b"9" * 5000 + b"}\n",
                    replayed=plan,
                )
            with self.assertRaises(CandidateExpansionError):
                validate_candidate_expansion_plan_bytes(b'{"x":NaN}\n', replayed=plan)

            empty = object.__new__(type(plan))
            with self.assertRaises(CandidateExpansionError):
                empty.to_mapping()
            with self.assertRaises(CandidateExpansionError):
                _ = empty.plan_id

    def test_policy_reader_is_pinned_strict_and_work_is_preflight_bounded(self) -> None:
        def write_policy(path: Path, policy: CandidateExpansionPolicy) -> bytes:
            raw = (canonical_json(policy._content_mapping()) + "\n").encode()
            path.write_bytes(raw)
            path.chmod(0o600)
            return raw

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            policy_path = root / "policy.json"
            write_policy(policy_path, CandidateExpansionPolicy())
            self.assertEqual(
                CandidateExpansionPolicy(),
                load_candidate_expansion_policy(policy_path),
            )

            target = root / "target.json"
            write_policy(target, CandidateExpansionPolicy(lookback_months=2))
            link = root / "policy-link.json"
            link.symlink_to(target)
            with self.assertRaises(CandidateExpansionError):
                load_candidate_expansion_policy(link)

            bound = root / "bound"
            bound.mkdir()
            rebound_path = bound / "policy.json"
            write_policy(rebound_path, CandidateExpansionPolicy())
            original_open = expansion_module._open_direct_parent

            def rebind(path: Path) -> int:
                descriptor = original_open(path)
                bound.rename(root / "old-bound")
                bound.mkdir()
                write_policy(bound / "policy.json", CandidateExpansionPolicy(lookback_months=2))
                return descriptor

            with patch.object(expansion_module, "_open_direct_parent", side_effect=rebind):
                with self.assertRaises(CandidateExpansionError):
                    load_candidate_expansion_policy(rebound_path)

            mutation_path = root / "mutation.json"
            original_raw = write_policy(mutation_path, CandidateExpansionPolicy())
            changed_raw = (canonical_json(
                CandidateExpansionPolicy(lookback_months=2)._content_mapping()
            ) + "\n").encode()
            binding_calls = 0
            original_binding = expansion_module._binding_matches

            def mutate_same_inode(path, parent_fd, name, metadata):
                nonlocal binding_calls
                binding_calls += 1
                if binding_calls == 2:
                    path.write_bytes(changed_raw)
                    path.chmod(0o600)
                return original_binding(path, parent_fd, name, metadata)

            with patch.object(
                expansion_module,
                "_binding_matches",
                side_effect=mutate_same_inode,
            ):
                with self.assertRaisesRegex(CandidateExpansionError, "binding"):
                    load_candidate_expansion_policy(mutation_path)
            self.assertNotEqual(original_raw, mutation_path.read_bytes())

            invalid_values = (
                b'{"x":1,"x":2}\n',
                b'{"x":NaN}\n',
                b'[' * 40 + b'0' + b']' * 40,
                b' ' * (expansion_module.MAX_EXPANSION_POLICY_BYTES + 1),
            )
            for index, raw in enumerate(invalid_values):
                path = root / f"invalid-{index}.json"
                path.write_bytes(raw)
                path.chmod(0o600)
                with self.assertRaises(CandidateExpansionError):
                    load_candidate_expansion_policy(path)

            inventory = build_game_candidate_inventory(
                _acquisitions(root / "lab.sqlite3"), manifest_id=MANIFEST_ID
            )
            baseline = build_candidate_expansion_plan(inventory)
            reference_count = expansion_module._plan_evidence_reference_count(
                baseline.frozen_player_months,
                baseline.ranked_units,
            )
            self.assertEqual(53, reference_count)
            build_candidate_expansion_plan(
                inventory,
                bounds=CandidateExpansionBounds(
                    max_evidence_references=reference_count
                ),
            )
            with self.assertRaisesRegex(CandidateExpansionError, "evidence references"):
                build_candidate_expansion_plan(
                    inventory,
                    bounds=CandidateExpansionBounds(
                        max_evidence_references=reference_count - 1
                    ),
                )

            unit_count = len(baseline.ranked_units)
            ranked = min(unit_count, baseline.policy.max_ranked_units)
            comparisons = ranked * (2 * unit_count - ranked + 1) // 2
            exact_work_bound = comparisons * len(inventory.entries) * 24
            build_candidate_expansion_plan(
                inventory,
                bounds=CandidateExpansionBounds(max_rank_work=exact_work_bound),
            )
            with self.assertRaisesRegex(CandidateExpansionError, "ranking work"):
                build_candidate_expansion_plan(
                    inventory,
                    bounds=CandidateExpansionBounds(
                        max_rank_work=exact_work_bound - 1
                    ),
                )
            with patch.object(expansion_module, "_rank_units") as rank:
                with self.assertRaisesRegex(CandidateExpansionError, "ranking work"):
                    build_candidate_expansion_plan(
                        inventory,
                        bounds=CandidateExpansionBounds(max_rank_work=1),
                    )
                rank.assert_not_called()

            with self.assertRaisesRegex(CandidateExpansionError, "partition receipt"):
                CandidateExpansionPolicy(
                    sealed_holdout_partition_id=semantic_id(
                        "sealed-holdout-partition-v1", {"fake": True}
                    )
                )

    def test_serialized_plan_excludes_local_and_forbidden_game_payloads(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            inventory = build_game_candidate_inventory(
                _acquisitions(root / "private-store.sqlite3"), manifest_id=MANIFEST_ID
            )
            rendered = render_candidate_expansion_plan_bytes(
                build_candidate_expansion_plan(inventory)
            ).decode()

        self.assertNotIn(str(root), rendered)
        for forbidden in (
            "store_path",
            "canonical_game_url",
            "postgame_rating",
            "engine_score",
            '"result"',
        ):
            self.assertNotIn(forbidden, rendered)

    def test_writer_create_reuse_conflict_mode_and_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            inventory = build_game_candidate_inventory(
                _acquisitions(root / "lab.sqlite3"), manifest_id=MANIFEST_ID
            )
            plan = build_candidate_expansion_plan(inventory)
            output = root / "plan.json"
            created = write_candidate_expansion_plan(output, plan)
            self.assertIs(ExpansionWriteStatus.CREATED, created.status)
            self.assertFalse(hasattr(created, "to_mapping"))
            self.assertEqual(0o600, output.stat().st_mode & 0o777)
            reused = write_candidate_expansion_plan(output, plan)
            self.assertIs(ExpansionWriteStatus.REUSED, reused.status)
            output.write_bytes(b"conflict\n")
            output.chmod(0o600)
            with self.assertRaisesRegex(CandidateExpansionError, "conflicting"):
                write_candidate_expansion_plan(output, plan)
            output.unlink()
            output.write_bytes(render_candidate_expansion_plan_bytes(plan))
            output.chmod(0o644)
            with self.assertRaisesRegex(CandidateExpansionError, "0600"):
                write_candidate_expansion_plan(output, plan)
            output.unlink()
            target = root / "target.json"
            target.write_text("x")
            output.symlink_to(target)
            with self.assertRaises(CandidateExpansionError):
                write_candidate_expansion_plan(output, plan)
            output.unlink()

            poison = root / f".{output.name}.fixed.tmp"
            poison.symlink_to(target)
            with patch.object(expansion_module.secrets, "token_hex", return_value="fixed"):
                with self.assertRaisesRegex(CandidateExpansionError, "staging"):
                    write_candidate_expansion_plan(output, plan)
            self.assertTrue(poison.is_symlink())

            parent = root / "bound"
            parent.mkdir()
            rebound_output = parent / "plan.json"
            original_open = expansion_module._open_direct_parent

            def rebind(path: Path) -> int:
                descriptor = original_open(path)
                parent.rename(root / "old-bound")
                parent.mkdir()
                return descriptor

            with patch.object(expansion_module, "_open_direct_parent", side_effect=rebind):
                with self.assertRaises(CandidateExpansionError):
                    write_candidate_expansion_plan(rebound_output, plan)
            self.assertFalse(rebound_output.exists())

    def test_writer_preserves_replacement_cleans_failures_and_checks_final_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            inventory = build_game_candidate_inventory(
                _acquisitions(root / "lab.sqlite3"), manifest_id=MANIFEST_ID
            )
            plan = build_candidate_expansion_plan(inventory)
            output = root / "plan.json"
            original_read = expansion_module._read_direct_at
            calls = 0

            def replace_before_verify(parent_fd, path, maximum):
                nonlocal calls
                calls += 1
                if calls == 2:
                    output.unlink()
                    output.write_bytes(b"concurrent replacement\n")
                    output.chmod(0o600)
                return original_read(parent_fd, path, maximum)

            with patch.object(
                expansion_module,
                "_read_direct_at",
                side_effect=replace_before_verify,
            ):
                with self.assertRaisesRegex(CandidateExpansionError, "conflicting"):
                    write_candidate_expansion_plan(output, plan)
            self.assertEqual(b"concurrent replacement\n", output.read_bytes())
            output.unlink()

            for failure in ("write", "fsync", "final-fstat"):
                with self.subTest(failure=failure):
                    if failure == "write":
                        context = patch.object(
                            expansion_module.os,
                            "write",
                            side_effect=OSError("injected write failure"),
                        )
                    elif failure == "fsync":
                        context = patch.object(
                            expansion_module.os,
                            "fsync",
                            side_effect=OSError("injected fsync failure"),
                        )
                    else:
                        original_fstat = expansion_module.os.fstat
                        fstat_calls = 0

                        def fail_final_fstat(descriptor):
                            nonlocal fstat_calls
                            fstat_calls += 1
                            if fstat_calls == 2:
                                raise OSError("injected final fstat failure")
                            return original_fstat(descriptor)

                        context = patch.object(
                            expansion_module.os,
                            "fstat",
                            side_effect=fail_final_fstat,
                        )
                    with context:
                        with self.assertRaises(CandidateExpansionError):
                            write_candidate_expansion_plan(output, plan)
                    self.assertFalse(output.exists())
                    self.assertEqual([], list(root.glob(f".{output.name}.*.tmp")))

            original_binding = expansion_module._binding_matches

            def exercise(*, reuse: bool) -> None:
                binding_calls = 0

                def mutate_before_final(path, parent_fd, name, metadata):
                    nonlocal binding_calls
                    binding_calls += 1
                    if binding_calls == 2:
                        output.write_bytes(b"same-inode mutation\n")
                    return original_binding(path, parent_fd, name, metadata)

                with patch.object(
                    expansion_module,
                    "_binding_matches",
                    side_effect=mutate_before_final,
                ):
                    with self.assertRaisesRegex(
                        CandidateExpansionError,
                        "final pathname binding",
                    ):
                        write_candidate_expansion_plan(output, plan)
                if reuse:
                    self.assertEqual(b"same-inode mutation\n", output.read_bytes())
                else:
                    self.assertFalse(output.exists())

            exercise(reuse=False)
            output.write_bytes(render_candidate_expansion_plan_bytes(plan))
            output.chmod(0o600)
            exercise(reuse=True)


if __name__ == "__main__":
    unittest.main()
