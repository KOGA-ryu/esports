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
    for run in selected.run_audits:
        if run.status != "derivation-required":
            continue
        for game_id in run.source_game_ids:
            games.append(
                AnalysisGameAudit(
                    source_run_id=run.run_id,
                    source_game_id=game_id,
                    status="error",
                    move_vocabulary=AnalysisLayerAudit(
                        layer="move_vocabulary",
                        status="error",
                        evidence_id=None,
                        inserted_rows=(),
                        error_type="SyntheticError",
                        error_message="synthetic move failure",
                    ),
                    chess_classification=AnalysisLayerAudit(
                        layer="chess_classification",
                        status="error",
                        evidence_id=None,
                        inserted_rows=(),
                        error_type="SyntheticError",
                        error_message="synthetic classification failure",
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
        self.assertEqual((), target.derivation_work_game_ids)
        self.assertEqual((), target.missing_move_game_ids)
        self.assertEqual((), target.missing_classification_game_ids)
        self.assertEqual(
            target.performance_complete_game_ids,
            target.validated_derived_game_ids,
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
                with patch.object(
                    derivation,
                    "run_analysis_pipeline",
                    return_value=_error_outcome(plan),
                ):
                    with self.assertRaisesRegex(
                        derivation.CohortDerivationSliceError,
                        "partial progress",
                    ):
                        derivation._execute_validated_cohort_derivation_slice(
                            plan,
                            derivation.CohortDerivationPermissions(
                                allow_derived_writes=True
                            ),
                        )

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
                    replace(plan, selected_run_ids=tuple(reversed(plan.selected_run_ids)))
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

    def test_public_api_has_no_durable_writer_outcome(self) -> None:
        self.assertNotIn("_run_cohort_derivation_slice_mapping_from_frozen_inputs", derivation.__all__)
        self.assertFalse(any("Result" in item or "Receipt" in item for item in derivation.__all__))
        self.assertNotIn("run_analysis_pipeline", derivation.__all__)


if __name__ == "__main__":
    unittest.main()
