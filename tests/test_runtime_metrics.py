from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from probability_lab import runtime_metrics as metrics
from probability_lab.canonical import (
    _identified_canonical_json_bytes,
    canonical_json,
    semantic_id,
)
from probability_lab.runtime_metrics import (
    RuntimeMetricsError,
    RuntimeMetricsReport,
    RuntimeMetricsSession,
    RuntimePhaseMetrics,
    active_runtime_metrics,
    record_counter,
    render_runtime_metrics_bytes,
)


def _counts(report: RuntimeMetricsReport) -> dict[str, int]:
    return dict(report.counters)


class RuntimeMetricsTests(unittest.TestCase):
    def test_identified_canonical_composition_is_byte_exact(self) -> None:
        content = {
            "alpha": {"snow": "雪", "values": [1, True, None]},
            "inventory_journal": "é",
            "zeta": [{"nested": 3.25}],
        }
        for id_key in ("aardvark_id", "inventory_id", "zzzz_id"):
            with self.subTest(id_key=id_key):
                expected_id = semantic_id("canonical-compose-v1", content)
                expected = (
                    canonical_json({id_key: expected_id, **content}) + "\n"
                ).encode("utf-8")
                observed_id, observed = _identified_canonical_json_bytes(
                    "canonical-compose-v1",
                    id_key,
                    content,
                )
                self.assertEqual(expected_id, observed_id)
                self.assertEqual(expected, observed)
                _, no_lf = _identified_canonical_json_bytes(
                    "canonical-compose-v1",
                    id_key,
                    content,
                    trailing_lf=False,
                )
                self.assertEqual(expected.removesuffix(b"\n"), no_lf)
        with self.assertRaises(ValueError):
            _identified_canonical_json_bytes(
                "canonical-compose-v1",
                "alpha",
                content,
            )

    def test_disabled_path_has_no_session_state_or_semantic_change(self) -> None:
        original = {"alpha": [1, 2], "beta": "é"}
        before_bytes = canonical_json(original)
        before_id = semantic_id("runtime-metrics-test-v1", original)
        record_counter("inventory_rebuilds")
        self.assertFalse(active_runtime_metrics())
        self.assertEqual(before_bytes, canonical_json(original))
        self.assertEqual(before_id, semantic_id("runtime-metrics-test-v1", original))
        self.assertEqual('{"surrogate":"\ud800"}', canonical_json({"surrogate": "\ud800"}))
        with RuntimeMetricsSession():
            self.assertEqual('{"surrogate":"\ud800"}', canonical_json({"surrogate": "\ud800"}))

    def test_nested_and_concurrent_sessions_are_isolated(self) -> None:
        with RuntimeMetricsSession() as outer:
            record_counter("inventory_rebuilds")
            with RuntimeMetricsSession() as inner:
                record_counter("expansion_rebuilds", 2)
            self.assertIsNotNone(inner.report)
            record_counter("inventory_rebuilds")
        self.assertIsNotNone(outer.report)
        assert outer.report is not None and inner.report is not None
        self.assertEqual(2, _counts(outer.report)["inventory_rebuilds"])
        self.assertEqual(0, _counts(outer.report)["expansion_rebuilds"])
        self.assertEqual(0, _counts(inner.report)["inventory_rebuilds"])
        self.assertEqual(2, _counts(inner.report)["expansion_rebuilds"])
        self.assertFalse(active_runtime_metrics())

        def collect(count: int) -> RuntimeMetricsReport:
            with RuntimeMetricsSession() as session:
                record_counter("binding_rebuilds", count)
            assert session.report is not None
            return session.report

        with ThreadPoolExecutor(max_workers=2) as workers:
            first, second = tuple(workers.map(collect, (3, 5)))
        self.assertEqual(3, _counts(first)["binding_rebuilds"])
        self.assertEqual(5, _counts(second)["binding_rebuilds"])
        self.assertFalse(active_runtime_metrics())

    def test_copied_context_cannot_mutate_closed_session(self) -> None:
        with RuntimeMetricsSession() as session:
            copied = copy_context()
            record_counter("inventory_rebuilds")
        self.assertIsNotNone(session.report)
        assert session.report is not None
        before = session.report
        copied.run(record_counter, "inventory_rebuilds", 99)
        self.assertEqual(before, session.snapshot())
        self.assertFalse(active_runtime_metrics())

    def test_reports_reject_forged_nonfinite_and_oversize_output(self) -> None:
        counters = tuple((name, 0) for name in metrics._COUNTERS)
        with self.assertRaises(RuntimeMetricsError):
            RuntimeMetricsReport(counters=(("wrong", 0),), phases=())
        with self.assertRaises(RuntimeMetricsError):
            RuntimePhaseMetrics(1, math.nan, 0.0, 0.0, 0)
        forged = object.__new__(RuntimeMetricsReport)
        with self.assertRaises(RuntimeMetricsError, msg="forged report must not render"):
            render_runtime_metrics_bytes(forged)
        report = RuntimeMetricsReport(counters=counters, phases=())
        with patch.object(metrics, "MAX_RUNTIME_METRICS_BYTES", 1):
            with self.assertRaisesRegex(RuntimeMetricsError, "exceeds"):
                render_runtime_metrics_bytes(report)

    def test_operation_and_canonical_metrics_are_bounded_and_observational(self) -> None:
        with RuntimeMetricsSession() as session:
            canonical_json({"value": "é"})
            with metrics.runtime_phase("render"):
                pass
        self.assertIsNotNone(session.report)
        assert session.report is not None
        counts = _counts(session.report)
        self.assertEqual(1, counts["canonical_encodes"])
        self.assertEqual(len('{"value":"é"}'.encode("utf-8")), counts["canonical_bytes"])
        phase = dict(session.report.phases)["render"]
        self.assertEqual(1, phase.calls)
        self.assertGreaterEqual(phase.wall_seconds, 0.0)
        self.assertGreaterEqual(phase.user_seconds, 0.0)
        self.assertGreaterEqual(phase.system_seconds, 0.0)
        self.assertGreaterEqual(phase.peak_rss_bytes, 0)

    def test_inventory_id_and_bytes_are_identical_with_metrics_enabled(self) -> None:
        from test_candidate_inventory import MANIFEST_ID, _acquisitions
        from probability_lab.candidate_inventory import (
            build_game_candidate_inventory,
            render_game_candidate_inventory_bytes,
        )

        with tempfile.TemporaryDirectory() as directory:
            values = _acquisitions(Path(directory) / "lab.sqlite3")
            baseline = build_game_candidate_inventory(values, manifest_id=MANIFEST_ID)
            baseline_bytes = render_game_candidate_inventory_bytes(baseline)
            with RuntimeMetricsSession() as session:
                observed = build_game_candidate_inventory(values, manifest_id=MANIFEST_ID)
                observed_bytes = render_game_candidate_inventory_bytes(observed)
        self.assertEqual(baseline.inventory_id, observed.inventory_id)
        self.assertEqual(baseline_bytes, observed_bytes)
        self.assertIsNotNone(session.report)
        assert session.report is not None
        counts = _counts(session.report)
        self.assertGreaterEqual(counts["inventory_rebuilds"], 2)
        self.assertGreaterEqual(counts["render_calls"], 1)
        self.assertGreater(counts["content_mapping_materializations"], 0)
        self.assertGreater(counts["canonical_encodes"], 0)

    def test_inventory_constructor_witness_is_lexical_and_path_private(self) -> None:
        from test_candidate_inventory import MANIFEST_ID, _acquisitions
        from probability_lab.candidate_inventory import (
            _capture_built_inventory_witnesses,
            build_game_candidate_inventory,
        )

        with tempfile.TemporaryDirectory() as directory:
            values = _acquisitions(Path(directory) / "lab.sqlite3")
            with _capture_built_inventory_witnesses() as captured:
                inventory = build_game_candidate_inventory(
                    values,
                    manifest_id=MANIFEST_ID,
                )
            self.assertEqual(1, len(captured))
            witness = captured[0]
            self.assertIs(inventory, witness.inventory)
            self.assertIsNone(witness.raw)
            self.assertEqual(
                semantic_id("chess-game-candidate-inventory-v1", witness.content),
                witness.inventory_id,
            )
            self.assertNotIn(str(Path(directory)), canonical_json(witness.content))

            build_game_candidate_inventory(values, manifest_id=MANIFEST_ID)
            self.assertEqual(1, len(captured), "closed capture must not retain later work")

    def test_private_validated_acquisition_rebuild_skips_duplicate_replay(self) -> None:
        from test_candidate_inventory import MANIFEST_ID, _acquisitions
        from probability_lab import candidate_inventory as inventory_module
        from probability_lab.candidate_inventory import (
            CandidateInventoryBounds,
            _rebuild_game_candidate_inventory_from_validated_acquisitions,
            build_game_candidate_inventory,
            render_game_candidate_inventory_bytes,
        )

        with tempfile.TemporaryDirectory() as directory:
            values = _acquisitions(Path(directory) / "lab.sqlite3")
            baseline = build_game_candidate_inventory(values, manifest_id=MANIFEST_ID)
            with patch.object(
                inventory_module,
                "_validate_acquisition",
                side_effect=AssertionError(
                    "same-call validated acquisitions must not replay twice"
                ),
            ):
                observed = _rebuild_game_candidate_inventory_from_validated_acquisitions(
                    values,
                    manifest_id=MANIFEST_ID,
                    bounds=CandidateInventoryBounds(),
                )
            self.assertEqual(baseline, observed)
            self.assertEqual(
                render_game_candidate_inventory_bytes(baseline),
                render_game_candidate_inventory_bytes(observed),
            )

    def test_binding_replay_reuses_the_compared_content_mapping(self) -> None:
        from test_candidate_inventory import MANIFEST_ID, _acquisitions
        from probability_lab.candidate_expansion import build_candidate_expansion_plan
        from probability_lab.candidate_expansion_source_binding import (
            CandidateExpansionSourceBindingPlan,
            build_candidate_expansion_source_binding_plan,
            render_candidate_expansion_source_binding_plan_bytes,
            validate_candidate_expansion_source_binding_plan,
            validate_candidate_expansion_source_binding_plan_bytes,
        )
        from probability_lab.candidate_inventory import build_game_candidate_inventory

        with tempfile.TemporaryDirectory() as directory:
            values = _acquisitions(Path(directory) / "lab.sqlite3")
            baseline = build_candidate_expansion_source_binding_plan(
                build_candidate_expansion_plan(
                    build_game_candidate_inventory(values, manifest_id=MANIFEST_ID)
                )
            )
            baseline_bytes = render_candidate_expansion_source_binding_plan_bytes(baseline)
            original_mapping = CandidateExpansionSourceBindingPlan._unchecked_to_mapping
            compared_mapping_calls: list[bool] = []

            def observed_mapping(value: CandidateExpansionSourceBindingPlan):
                compared_mapping_calls.append(value is baseline)
                return original_mapping(value)

            with patch.object(
                CandidateExpansionSourceBindingPlan,
                "_unchecked_to_mapping",
                observed_mapping,
            ):
                validate_candidate_expansion_source_binding_plan(baseline)
            with RuntimeMetricsSession() as session:
                inventory = build_game_candidate_inventory(values, manifest_id=MANIFEST_ID)
                expansion = build_candidate_expansion_plan(inventory)
                binding = build_candidate_expansion_source_binding_plan(expansion)
                observed_bytes = render_candidate_expansion_source_binding_plan_bytes(binding)
                self.assertEqual(
                    binding,
                    validate_candidate_expansion_source_binding_plan_bytes(
                        observed_bytes,
                        replayed=binding,
                    ),
                )
        self.assertEqual(baseline_bytes, observed_bytes)
        self.assertIsNotNone(session.report)
        assert session.report is not None
        counts = _counts(session.report)
        self.assertEqual(3, counts["binding_rebuilds"])
        self.assertEqual(4, counts["expansion_rebuilds"])
        self.assertEqual(5, counts["inventory_rebuilds"])
        self.assertEqual(2, counts["render_calls"])
        self.assertEqual(10, counts["validate_calls"])
        self.assertEqual(1, compared_mapping_calls.count(True))
        self.assertGreater(counts["content_mapping_materializations"], 0)

    def test_partition_root_emission_replays_one_shared_source_chain(self) -> None:
        from test_candidate_inventory import MANIFEST_ID, _acquisitions
        from test_candidate_partition import _utc
        from probability_lab.candidate_inventory import build_game_candidate_inventory
        from probability_lab.candidate_partition import (
            CandidatePartitionPolicy,
            ChessDyadicDependencePolicy,
            build_candidate_dependence_audit,
            build_candidate_partition_planning_artifact,
            build_retrospective_candidate_partition,
        )

        with tempfile.TemporaryDirectory() as directory:
            inventory = build_game_candidate_inventory(
                _acquisitions(Path(directory) / "lab.sqlite3"),
                manifest_id=MANIFEST_ID,
            )
            partition = build_retrospective_candidate_partition(
                CandidatePartitionPolicy(
                    source_inventory=inventory,
                    development_start_utc=_utc(1),
                    development_end_utc=_utc(2),
                    holdout_start_utc=_utc(2),
                    holdout_end_utc=_utc(4),
                )
            )
            audit = build_candidate_dependence_audit(
                ChessDyadicDependencePolicy(partition=partition)
            )
            artifact = build_candidate_partition_planning_artifact(
                partition,
                audit,
            )
            with RuntimeMetricsSession() as session:
                mapping = artifact.to_mapping()

        self.assertEqual(artifact.artifact_id, mapping["artifact_id"])
        self.assertIsNotNone(session.report)
        assert session.report is not None
        counts = _counts(session.report)
        self.assertEqual(1, counts["inventory_rebuilds"])
        self.assertEqual(1, counts["partition_rebuilds"])
        self.assertEqual(1, counts["dependence_rebuilds"])
        self.assertEqual(3, counts["validate_calls"])

    def test_source_binding_cohort_builder_skips_unemitted_wrapper_results(self) -> None:
        from types import SimpleNamespace

        from probability_lab import cohort_candidate_expansion as expansion_wrapper
        from probability_lab import (
            cohort_candidate_expansion_source_binding as binding_wrapper,
        )
        from probability_lab.candidate_inventory import build_game_candidate_inventory
        from test_candidate_inventory import MANIFEST_ID, _acquisitions

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            inventory = build_game_candidate_inventory(
                _acquisitions(root / "fixture.sqlite3"),
                manifest_id=MANIFEST_ID,
            )
            manifest = SimpleNamespace(
                manifest_id=MANIFEST_ID,
                output_directory=root,
            )
            with (
                patch.object(binding_wrapper, "CohortManifest", object),
                patch.object(
                    expansion_wrapper,
                    "_rebuild_cohort_game_candidate_inventory",
                    return_value=inventory,
                ) as source_replay,
                RuntimeMetricsSession() as session,
            ):
                result = (
                    binding_wrapper.build_cohort_candidate_expansion_source_binding(
                        manifest
                    )
                )
                mapping = result.to_mapping()

        self.assertEqual("dry-run-read-only", mapping["mode"])
        source_replay.assert_called_once_with(manifest)
        self.assertIsNotNone(session.report)
        assert session.report is not None
        counts = _counts(session.report)
        # One initial plan/binding derivation, one ordinary result validation,
        # and one public emission validation. Freshly validated source work is
        # not replayed between those adjacent private derivations.
        self.assertEqual(3, counts["binding_rebuilds"])
        self.assertEqual(3, counts["expansion_rebuilds"])
        self.assertEqual(3, counts["inventory_rebuilds"])
        self.assertEqual(7, counts["validate_calls"])

    def test_cohort_expansion_consumes_only_an_exact_fresh_inventory_witness(self) -> None:
        from types import SimpleNamespace

        from probability_lab import candidate_expansion as expansion_module
        from probability_lab import cohort_candidate_expansion as wrapper
        from probability_lab.candidate_inventory import build_game_candidate_inventory
        from test_candidate_inventory import MANIFEST_ID, _acquisitions

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            values = _acquisitions(root / "fixture.sqlite3")
            manifest = SimpleNamespace(manifest_id=MANIFEST_ID)

            def fresh_inventory(_manifest):
                return build_game_candidate_inventory(
                    values,
                    manifest_id=MANIFEST_ID,
                )

            with (
                patch.object(wrapper, "CohortManifest", object),
                patch.object(
                    wrapper,
                    "_rebuild_cohort_game_candidate_inventory",
                    side_effect=fresh_inventory,
                ),
                patch.object(
                    expansion_module,
                    "validate_game_candidate_inventory",
                    side_effect=AssertionError("fresh inventory replayed twice"),
                ),
            ):
                inventory, plan = wrapper._rebuild_cohort_candidate_expansion(
                    manifest,
                    policy=expansion_module.DEFAULT_CANDIDATE_EXPANSION_POLICY,
                    bounds=expansion_module.CandidateExpansionBounds(),
                )

        self.assertIs(plan.source_inventory, inventory)
