from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import PropertyMock, patch

from probability_lab import cli
from probability_lab import cohort_analysis_work_plan as work_planning
from probability_lab import cohort_derivation_slice as derivation
from probability_lab import cohort_performance_production as production
from probability_lab.analysis_pipeline import (
    AnalysisGameAudit,
    AnalysisLayerAudit,
    AnalysisPipelineResult,
)
from probability_lab.cohort_expanded_sources import (
    ExpandedCohortAnalysisReadiness,
    ExpandedCohortSourceContract,
)
from probability_lab.cohort_performance_slices import (
    CohortPerformanceSlicePermissions,
    CohortPerformanceSlicePolicy,
    build_cohort_analysis_store_clone_plan,
    build_cohort_performance_slice_plan,
    execute_cohort_performance_slice,
    prepare_cohort_analysis_stores,
)
from probability_lab.opening_classification import (
    BUNDLED_LICHESS_OPENING_CORPUS_ID,
)

from analysis_integration_support import LegalPositionEngine
from test_cohort_performance_slices import _fixture
from test_performance_evidence import RETRIEVED


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def _work_fixture(root: Path):
    source, manifest, clone_root, _unused_plan = _fixture(root)
    manifest = replace(
        manifest,
        analysis=replace(
            manifest.analysis,
            opening_corpus_id=BUNDLED_LICHESS_OPENING_CORPUS_ID,
        ),
    )
    clone_plan = build_cohort_analysis_store_clone_plan(manifest, clone_root)
    prepare_cohort_analysis_stores(clone_plan, write_output=True)
    pending = build_cohort_performance_slice_plan(
        clone_plan,
        clone_root / "analysis-manifest.json",
        slice_policy=CohortPerformanceSlicePolicy(max_windows_per_invocation=16),
    )

    def legal_engine_factory(_entry):
        engine = LegalPositionEngine(
            node_limit=pending.analysis_manifest.engine.contract.node_limit
        )
        engine._contract = pending.analysis_manifest.engine.contract
        return nullcontext(engine)

    persisted = execute_cohort_performance_slice(
        pending,
        permissions=CohortPerformanceSlicePermissions(allow_engine_writes=True),
        engine_factory=legal_engine_factory,
        clock=lambda: RETRIEVED,
    )
    if persisted.mode != "verified-persisted-slice-after-explicit-request":
        raise AssertionError("fixture performance slice did not persist")

    contract = object.__new__(ExpandedCohortSourceContract)
    readiness = object.__new__(ExpandedCohortAnalysisReadiness)
    object.__setattr__(readiness, "source_contract", contract)
    object.__setattr__(readiness, "runtime_manifest", manifest)
    object.__setattr__(readiness, "performance_plan", object())
    with (
        patch.object(
            production,
            "_require_ready_runtime",
            return_value=(contract, readiness, manifest),
        ),
        patch.object(
            ExpandedCohortSourceContract,
            "_unchecked_contract_id",
            new_callable=PropertyMock,
            return_value="synthetic-expanded-source-contract:" + "b" * 64,
        ),
        patch.object(
            work_planning,
            "validate_cohort_performance_production_slice_result",
            side_effect=lambda value: value,
        ),
    ):
        production_result = production.run_cohort_performance_production_slice(
            contract,
            clone_root,
            max_windows=16,
        )
        work_plan = (
            derivation._build_cohort_analysis_work_plan_from_validated_production(
                production_result,
                derivation.DEFAULT_COHORT_ANALYSIS_WORK_POLICY,
            )
        )
        yield source, clone_root, work_plan


def _slice(work_plan, *, username: str | None = None):
    return derivation._build_cohort_derivation_slice_plan_from_validated_work_plan(
        work_plan,
        derivation.CohortDerivationSlicePolicy(exact_username=username),
    )


def _error_outcome(plan) -> AnalysisPipelineResult:
    selected = next(
        item
        for item in plan.work_plan.players
        if item.username == plan.selected_username
    )
    games = []
    selected_run_ids = set(plan.selected_run_ids)
    failure_recorded = False
    for run in selected.run_audits:
        if run.run_id not in selected_run_ids:
            continue
        for game_id in run.source_game_ids:
            classification_failed = not failure_recorded
            failure_recorded = True
            games.append(
                AnalysisGameAudit(
                    source_run_id=run.run_id,
                    source_game_id=game_id,
                    status="error" if classification_failed else "existing",
                    move_vocabulary=AnalysisLayerAudit(
                        layer="move_vocabulary",
                        status="existing",
                        evidence_id="move-game-evidence-v1:" + "a" * 64,
                        inserted_rows=(),
                    ),
                    chess_classification=AnalysisLayerAudit(
                        layer="chess_classification",
                        status=("error" if classification_failed else "existing"),
                        evidence_id=(
                            None
                            if classification_failed
                            else "game-classification-evidence-v1:" + "b" * 64
                        ),
                        inserted_rows=(),
                        error_type=("SyntheticError" if classification_failed else None),
                        error_message=(
                            "synthetic classification failure"
                            if classification_failed
                            else None
                        ),
                    ),
                )
            )
    manifest = plan.work_plan.production_result.slice_result.slice_plan.analysis_manifest
    return AnalysisPipelineResult(
        requested_run_ids=plan.selected_run_ids,
        opening_corpus_id=manifest.analysis.opening_corpus_id,
        move_vocabulary_id=manifest.analysis.move_vocabulary_id,
        games=tuple(games),
    )


class CohortDerivationSliceTests(unittest.TestCase):
    def test_default_and_exact_selection_are_deterministic_and_path_private(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            with _work_fixture(root) as (_source, clone_root, work_plan):
                default = _slice(work_plan)
                exact = _slice(work_plan, username=default.selected_username)
                rendered = derivation.render_cohort_derivation_slice_plan_bytes(
                    default
                )
                mapping = json.loads(rendered)
                public_plan_id = default.plan_id
                default_plan_id = default._unchecked_plan_id
                exact_plan_id = exact._unchecked_plan_id

        self.assertEqual("selected-derivation", default.status)
        self.assertEqual(work_plan.players[0].username, default.selected_username)
        self.assertEqual(default.selected_run_ids, exact.selected_run_ids)
        self.assertEqual(default.selected_game_ids, exact.selected_game_ids)
        self.assertNotEqual(default.policy.policy_id, exact.policy.policy_id)
        self.assertNotEqual(default_plan_id, exact_plan_id)
        self.assertEqual(public_plan_id, mapping["plan_id"])
        self.assertTrue(rendered.endswith(b"\n"))
        self.assertNotIn(str(clone_root), str(mapping))
        self.assertFalse(mapping["claim_boundary"]["derived_pipeline_executed"])
        self.assertEqual(
            mapping["selection"]["run_ids"],
            [item["run_id"] for item in mapping["selection"]["runs"]],
        )
        self.assertEqual(
            mapping["selection"]["position_count"],
            sum(item["position_count"] for item in mapping["selection"]["runs"]),
        )

    def test_policy_selects_a_bounded_whole_run_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            with _work_fixture(root) as (_source, _clone_root, work_plan):
                player = next(
                    item
                    for item in work_plan.players
                    if item.selection_status == "selected-derivation"
                )
                required = tuple(
                    sorted(
                        (
                            item
                            for item in player.run_audits
                            if item.status == "derivation-required"
                        ),
                        key=lambda item: (
                            item.bundle_id,
                            item.requested_game_offset,
                            item.run_id,
                        ),
                    )
                )
                self.assertGreaterEqual(len(required), 2)
                first = required[0]
                one = derivation._build_cohort_derivation_slice_plan_from_validated_work_plan(
                    work_plan,
                    derivation.CohortDerivationSlicePolicy(
                        max_runs_per_invocation=1,
                        max_games_per_invocation=100,
                        max_positions_per_invocation=10_000,
                    ),
                )
                two_policy = derivation.CohortDerivationSlicePolicy(
                    max_runs_per_invocation=2,
                    max_games_per_invocation=sum(
                        len(item.source_game_ids) for item in required[:2]
                    ),
                    max_positions_per_invocation=sum(
                        item.position_count for item in required[:2]
                    ),
                )
                two = derivation._build_cohort_derivation_slice_plan_from_validated_work_plan(
                    work_plan,
                    two_policy,
                )
                one_plan_id = one._unchecked_plan_id
                two_plan_id = two._unchecked_plan_id
                with self.assertRaisesRegex(
                    derivation.CohortDerivationSliceError,
                    "first required whole run exceeds",
                ):
                    derivation._build_cohort_derivation_slice_plan_from_validated_work_plan(
                        work_plan,
                        derivation.CohortDerivationSlicePolicy(
                            max_positions_per_invocation=first.position_count - 1
                        ),
                    )

        self.assertEqual((first.run_id,), one.selected_run_ids)
        self.assertEqual(first.source_game_ids, one.selected_game_ids)
        self.assertEqual(first.position_count, one.selected_position_count)
        self.assertEqual(first.transition_count, one.selected_transition_count)
        self.assertEqual(len(required) - 1, one.remaining_run_count)
        self.assertEqual(
            sum(len(item.source_game_ids) for item in required[1:]),
            one.remaining_game_count,
        )
        self.assertEqual(tuple(item.run_id for item in required[:2]), two.selected_run_ids)
        self.assertNotEqual(one_plan_id, two_plan_id)

    def test_dry_execution_replays_but_never_reaches_pipeline_or_snapshots(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            with _work_fixture(root) as (_source, _clone_root, work_plan):
                plan = _slice(work_plan)
                with (
                    patch.object(
                        derivation,
                        "validate_cohort_derivation_slice_plan",
                        return_value=plan,
                    ) as replay,
                    patch.object(
                        derivation,
                        "run_analysis_pipeline",
                        side_effect=AssertionError("dry run reached writer"),
                    ),
                    patch.object(
                        derivation,
                        "_snapshot_cohort_analysis_store_origins_unchecked",
                        side_effect=AssertionError("dry run reached snapshots"),
                    ),
                ):
                    observed = derivation.execute_cohort_derivation_slice(plan)

        replay.assert_called_once_with(plan)
        self.assertIs(plan.work_plan, observed)

    def test_explicit_execution_derives_one_clone_and_returns_current_plan_only(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            with _work_fixture(root) as (source, _clone_root, work_plan):
                plan = _slice(work_plan)
                source_before = (source.stat(), _sha(source))
                final = derivation._execute_validated_cohort_derivation_slice(
                    plan,
                    derivation.CohortDerivationPermissions(
                        allow_derived_writes=True
                    ),
                    clock=lambda: RETRIEVED,
                )
                source_after = (source.stat(), _sha(source))
                with patch.object(
                    derivation,
                    "validate_cohort_analysis_work_plan",
                    return_value=final,
                ):
                    with self.assertRaises(derivation.CohortDerivationSliceError):
                        plan.to_mapping()

        target = next(
            item for item in final.players if item.username == plan.selected_username
        )
        before_target = next(
            item
            for item in work_plan.players
            if item.username == plan.selected_username
        )
        remaining = set(before_target.derivation_work_game_ids) - set(
            plan.selected_game_ids
        )
        self.assertEqual(remaining, set(target.derivation_work_game_ids))
        self.assertEqual(
            set(before_target.missing_move_game_ids) - set(plan.selected_game_ids),
            set(target.missing_move_game_ids),
        )
        self.assertEqual(
            set(before_target.missing_classification_game_ids)
            - set(plan.selected_game_ids),
            set(target.missing_classification_game_ids),
        )
        self.assertEqual(
            set(before_target.validated_derived_game_ids) | set(plan.selected_game_ids),
            set(target.validated_derived_game_ids),
        )
        self.assertEqual(source_before[1], source_after[1])
        self.assertEqual(source_before[0].st_ino, source_after[0].st_ino)
        self.assertFalse(hasattr(derivation, "CohortDerivationSliceResult"))
        self.assertIsInstance(final, derivation.CohortAnalysisWorkPlan)

    def test_partial_pipeline_result_fails_and_requires_rebuild(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            with _work_fixture(root) as (_source, _clone_root, work_plan):
                plan = _slice(work_plan)
                outcome = _error_outcome(plan)
                self.assertEqual(1, outcome.error_games)
                first = outcome.games[0]
                with (
                    patch.object(
                        derivation,
                        "run_analysis_pipeline",
                        return_value=outcome,
                    ),
                    patch.object(
                        derivation,
                        "_build_cohort_analysis_work_plan_from_validated_production",
                        side_effect=AssertionError(
                            "partial failure reached final work-plan replay"
                        ),
                    ) as final_replay,
                ):
                    with self.assertRaisesRegex(
                        derivation.CohortDerivationSliceError,
                        "partial progress",
                    ) as observed:
                        derivation._execute_validated_cohort_derivation_slice(
                            plan,
                            derivation.CohortDerivationPermissions(
                                allow_derived_writes=True
                            ),
                        )
                message = str(observed.exception)

        self.assertIn(first.source_run_id, message)
        self.assertIn(first.source_game_id, message)
        self.assertIn("chess_classification", message)
        self.assertIn("SyntheticError", message)
        self.assertIn("synthetic classification failure", message)
        self.assertNotIn("move_vocabulary", message)
        final_replay.assert_not_called()

    def test_non_target_workspace_mutation_and_target_replacement_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            with _work_fixture(root) as (_source, clone_root, work_plan):
                plan = _slice(work_plan)
                manifest_path = clone_root / "analysis-manifest.json"

                def mutate_manifest(*_args, **_kwargs):
                    manifest_path.write_bytes(manifest_path.read_bytes() + b" ")
                    raise RuntimeError("synthetic primary failure")

                with patch.object(
                    derivation,
                    "run_analysis_pipeline",
                    side_effect=mutate_manifest,
                ):
                    with self.assertRaisesRegex(
                        derivation.CohortDerivationSliceError,
                        "operation and postcondition",
                    ) as observed:
                        derivation._execute_validated_cohort_derivation_slice(
                            plan,
                            derivation.CohortDerivationPermissions(
                                allow_derived_writes=True
                            ),
                        )
                self.assertIsInstance(observed.exception.__cause__, ExceptionGroup)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            with _work_fixture(root) as (_source, _clone_root, work_plan):
                plan = _slice(work_plan)
                target = next(
                    item
                    for item in plan.work_plan.production_result.slice_result.slice_plan.analysis_manifest.players
                    if item.username == plan.selected_username
                ).store_path

                def replace_target(*_args, **_kwargs):
                    replacement = target.with_suffix(".replacement")
                    replacement.write_bytes(target.read_bytes())
                    replacement.chmod(0o600)
                    replacement.replace(target)
                    raise RuntimeError("synthetic replacement")

                with patch.object(
                    derivation,
                    "run_analysis_pipeline",
                    side_effect=replace_target,
                ):
                    with self.assertRaisesRegex(
                        derivation.CohortDerivationSliceError,
                        "operation and postcondition",
                    ):
                        derivation._execute_validated_cohort_derivation_slice(
                            plan,
                            derivation.CohortDerivationPermissions(
                                allow_derived_writes=True
                            ),
                        )

    def test_public_plan_forgery_and_policy_preflight_fail_closed(self) -> None:
        forged = object.__new__(derivation.CohortDerivationSlicePlan)
        for public_emission in (
            lambda: forged.plan_id,
            forged.to_mapping,
            lambda: derivation.render_cohort_derivation_slice_plan_bytes(forged),
        ):
            with self.subTest(public_emission=public_emission):
                with self.assertRaises(derivation.CohortDerivationSliceError):
                    public_emission()
        forged_policy = object.__new__(derivation.CohortDerivationSlicePolicy)
        with (
            patch.object(
                derivation,
                "validate_cohort_analysis_work_plan",
                side_effect=AssertionError("bad policy reached source replay"),
            ),
            self.assertRaises(derivation.CohortDerivationSliceError),
        ):
            derivation.build_cohort_derivation_slice_plan(
                object(),  # type: ignore[arg-type]
                policy=forged_policy,
            )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            with _work_fixture(root) as (_source, _clone_root, work_plan):
                plan = _slice(work_plan)
                with self.assertRaises(derivation.CohortDerivationSliceError):
                    replace(plan, selected_username="forged-player")
                with self.assertRaises(derivation.CohortDerivationSliceError):
                    replace(
                        plan,
                        selected_run_ids=(plan.selected_run_ids[0] + "x",),
                    )
                with self.assertRaises(derivation.CohortDerivationSliceError):
                    replace(
                        plan,
                        selected_position_count=plan.selected_position_count + 1,
                    )
                with self.assertRaises(derivation.CohortDerivationSliceError):
                    replace(
                        plan,
                        remaining_game_count=plan.remaining_game_count + 1,
                    )
                with self.assertRaises(derivation.CohortDerivationSliceError):
                    _slice(work_plan, username="not-selected")
                forged_permissions = object.__new__(
                    derivation.CohortDerivationPermissions
                )
                with self.assertRaises(derivation.CohortDerivationSliceError):
                    derivation.execute_cohort_derivation_slice(
                        plan,
                        permissions=forged_permissions,
                    )

    def test_cli_defaults_to_zero_write_permission(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            manifest = root / "manifest.json"
            policy = root / "policy.json"
            bindings = root / "bindings.json"
            clone_root = root / "analysis"
            clone_root.mkdir()
            before = tuple(root.iterdir())
            with (
                patch.object(cli, "load_cohort_manifest", return_value=object()),
                patch.object(
                    cli,
                    "load_candidate_expansion_source_binding_policy",
                    return_value=object(),
                ),
                patch.object(
                    cli,
                    "load_candidate_expansion_operator_store_bindings",
                    return_value={},
                ),
                patch.object(
                    cli,
                    "_run_cohort_derivation_slice_mapping_from_frozen_inputs",
                    return_value={"mode": "dry-run-read-only"},
                ) as runner,
            ):
                status = cli.main(
                    [
                        "derive-chess-cohort-analysis-slice",
                        "--manifest",
                        str(manifest),
                        "--binding-policy",
                        str(policy),
                        "--store-bindings",
                        str(bindings),
                        "--clone-root",
                        str(clone_root),
                    ]
                )
            self.assertEqual(0, status)
            self.assertEqual(before, tuple(root.iterdir()))
            self.assertFalse(runner.call_args.kwargs["allow_derived_writes"])
            self.assertIsNone(runner.call_args.kwargs["exact_username"])
            self.assertEqual(4, runner.call_args.kwargs["max_runs_per_invocation"])
            self.assertEqual(200, runner.call_args.kwargs["max_games_per_invocation"])
            self.assertEqual(
                20_000,
                runner.call_args.kwargs["max_positions_per_invocation"],
            )
            with (
                patch.object(cli, "load_cohort_manifest", return_value=object()),
                patch.object(
                    cli,
                    "load_candidate_expansion_source_binding_policy",
                    return_value=object(),
                ),
                patch.object(
                    cli,
                    "load_candidate_expansion_operator_store_bindings",
                    return_value={},
                ),
                patch.object(
                    cli,
                    "_run_cohort_derivation_slice_mapping_from_frozen_inputs",
                    return_value={"mode": "dry-run-read-only"},
                ) as bounded_runner,
            ):
                status = cli.main(
                    [
                        "derive-chess-cohort-analysis-slice",
                        "--manifest",
                        str(manifest),
                        "--binding-policy",
                        str(policy),
                        "--store-bindings",
                        str(bindings),
                        "--clone-root",
                        str(clone_root),
                        "--max-runs",
                        "2",
                        "--max-games",
                        "75",
                        "--max-positions",
                        "7000",
                    ]
                )
            self.assertEqual(0, status)
            self.assertEqual(2, bounded_runner.call_args.kwargs["max_runs_per_invocation"])
            self.assertEqual(75, bounded_runner.call_args.kwargs["max_games_per_invocation"])
            self.assertEqual(
                7000,
                bounded_runner.call_args.kwargs["max_positions_per_invocation"],
            )
            self.assertEqual(before, tuple(root.iterdir()))

    def test_public_api_has_no_durable_writer_outcome(self) -> None:
        self.assertNotIn("_run_cohort_derivation_slice_mapping_from_frozen_inputs", derivation.__all__)
        self.assertFalse(any("Result" in item or "Receipt" in item for item in derivation.__all__))
        self.assertNotIn("run_analysis_pipeline", derivation.__all__)


if __name__ == "__main__":
    unittest.main()
