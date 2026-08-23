from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import PropertyMock, patch

from probability_lab import cli
from probability_lab import cohort_analysis_work_plan as work
from probability_lab import cohort_performance_production as production
from probability_lab import cohort_performance_routing as routing
from probability_lab import cohort_performance_slices as slices
from probability_lab.canonical import semantic_id
from probability_lab.cohort_expanded_sources import (
    ExpandedCohortAnalysisReadiness,
    ExpandedCohortSourceContract,
)
from probability_lab.cohort_performance_slices import (
    CohortPerformanceSlicePermissions,
    CohortPerformanceSlicePolicy,
    build_cohort_performance_slice_plan,
    execute_cohort_performance_slice,
    prepare_cohort_analysis_stores,
)

from test_cohort_performance_slices import _fixture
from test_performance_evidence import RETRIEVED, _FakeEngine


@contextmanager
def _completed_performance_result(root: Path):
    _source, manifest, clone_root, clone_plan = _fixture(root)
    prepare_cohort_analysis_stores(clone_plan, write_output=True)
    pending = build_cohort_performance_slice_plan(
        clone_plan,
        clone_root / "analysis-manifest.json",
        slice_policy=CohortPerformanceSlicePolicy(max_windows_per_invocation=16),
    )
    executed = execute_cohort_performance_slice(
        pending,
        permissions=CohortPerformanceSlicePermissions(allow_engine_writes=True),
        engine_factory=lambda _: nullcontext(
            _FakeEngine(pending.analysis_manifest.engine.contract)
        ),
        clock=lambda: RETRIEVED,
    )
    if executed.mode != "verified-persisted-slice-after-explicit-request":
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
            return_value="synthetic-expanded-source-contract:" + "a" * 64,
        ),
    ):
        result = production.run_cohort_performance_production_slice(
            contract,
            clone_root,
            max_windows=16,
        )
        yield result, clone_root


def _game(index: int) -> str:
    return semantic_id("chesscom-game-v1", {"index": index})


def _replay(username: str, count: int, *, shared: str | None = None):
    game_ids = tuple(
        sorted(
            {
                *(_game(index + (10_000 if username == "beta" else 0)) for index in range(count)),
                *((shared,) if shared is not None else ()),
            }
        )
    )
    run_id = semantic_id("performance-analysis-run-v1", {"username": username})
    audit = work.CohortDerivationRunAudit(
        run_id=run_id,
        bundle_id=semantic_id("chesscom-month-bundle-v2", {"username": username}),
        source_game_ids=game_ids,
        missing_move_game_ids=game_ids,
        missing_classification_game_ids=game_ids,
        status="derivation-required",
        requested_game_offset=0,
        requested_max_games=len(game_ids),
        position_count=len(game_ids) * 3,
        transition_count=len(game_ids) * 2,
    )
    return work._PlayerReplay(
        username=username,
        source_plan_ids=(
            semantic_id(
                "chess-cohort-routed-performance-source-plan-v2",
                {"username": username},
            ),
        ),
        selected_game_ids=game_ids,
        performance_complete_game_ids=game_ids,
        performance_pending_game_ids=(),
        missing_move_game_ids=game_ids,
        missing_classification_game_ids=game_ids,
        validated_derived_game_ids=(),
        derivation_work_game_ids=game_ids,
        provenance_deferred_game_ids=(),
        run_audits=(audit,),
        provenance_blocked=False,
    )


class CohortAnalysisWorkPlanTests(unittest.TestCase):
    def test_frozen_input_builder_owns_one_lexical_source_replay_scope(self) -> None:
        events: list[str] = []
        result = object()
        expected = object()

        @contextmanager
        def replay_scope():
            events.append("entered")
            try:
                yield
            finally:
                events.append("released")

        def fresh(*_args, **_kwargs):
            self.assertEqual(["entered"], events)
            return result

        def build(value, policy):
            self.assertIs(result, value)
            self.assertIs(work.DEFAULT_COHORT_ANALYSIS_WORK_POLICY, policy)
            self.assertEqual(["entered"], events)
            return expected

        with (
            patch.object(
                routing,
                "_reuse_validated_performance_source_replays",
                side_effect=replay_scope,
            ),
            patch.object(work, "_fresh_production_result", side_effect=fresh),
            patch.object(
                work,
                "_build_cohort_analysis_work_plan_from_validated_production",
                side_effect=build,
            ),
        ):
            observed = work.build_cohort_analysis_work_plan_from_frozen_inputs(
                object(),  # type: ignore[arg-type]
                object(),  # type: ignore[arg-type]
                {},
                Path("/tmp/probability-lab-analysis-clones"),
            )

        self.assertIs(expected, observed)
        self.assertEqual(["entered", "released"], events)

    def test_clone_replay_selects_exact_derivation_runs_without_outcomes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            with _completed_performance_result(root) as (result, clone_root):
                plan = work._build_cohort_analysis_work_plan_from_validated_production(
                    result,
                    work.DEFAULT_COHORT_ANALYSIS_WORK_POLICY,
                )
                mapping = plan._unchecked_mapping()

        player = plan.players[0]
        self.assertEqual(
            "deterministic-move-classification-derivation",
            plan.recommended_stage,
        )
        self.assertEqual("selected-derivation", player.selection_status)
        self.assertEqual(1, player.selection_rank)
        self.assertEqual(
            player.performance_complete_game_ids,
            player.derivation_work_game_ids,
        )
        self.assertTrue(player.run_audits)
        self.assertTrue(
            all(item.status == "derivation-required" for item in player.run_audits)
        )
        self.assertFalse(mapping["claim_boundary"]["engine_invoked"])
        self.assertFalse(mapping["claim_boundary"]["derivation_executed"])
        self.assertFalse(
            mapping["claim_boundary"]["outcomes_used_for_ranking_or_stopping"]
        )
        self.assertNotIn(str(clone_root), str(mapping))

    def test_player_audit_does_not_require_outcome_or_feature_values(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            with _completed_performance_result(root) as (result, _clone_root):
                slice_plan = result.slice_result.slice_plan
                player = slice_plan.analysis_manifest.players[0]
                complete_ids = tuple(
                    sorted(
                        game_id
                        for source in slice_plan.performance_plan.sources
                        for window in source.windows
                        for game_id in window.selected_game_ids
                    )
                )
                run_id = semantic_id(
                    "performance-analysis-run-v1",
                    {"outcome-blind": True},
                )
                persisted = (
                    SimpleNamespace(
                        run_id=run_id,
                        bundle_id=semantic_id(
                            "chesscom-month-bundle-v2",
                            {"outcome-blind": True},
                        ),
                        requested_game_offset=0,
                        requested_max_games=len(complete_ids),
                        games=tuple(
                            SimpleNamespace(
                                game=SimpleNamespace(source_game_id=game_id),
                                positions=(object(), object(), object()),
                                transitions=(object(), object()),
                            )
                            for game_id in complete_ids
                        ),
                    ),
                )
                with (
                    patch.object(work, "_provenance_run_ids", return_value=(run_id,)),
                    patch.object(
                        work,
                        "read_persisted_performance_runs",
                        return_value=persisted,
                    ),
                    patch.object(
                        work,
                        "_derived_row_game_ids_by_run",
                        return_value=({run_id: ()}, {run_id: ()}),
                    ),
                ):
                    audit = work._audit_analysis_player(
                        slice_plan.analysis_manifest,
                        slice_plan.performance_plan,
                        player,
                    )

        self.assertEqual(complete_ids, audit.derivation_work_game_ids)
        self.assertEqual((), audit.validated_derived_game_ids)

    def test_rank_is_input_order_deterministic_and_shared_games_are_not_double_claimed(self) -> None:
        shared = _game(99_999)
        alpha = _replay("alpha", 3, shared=shared)
        beta = _replay("beta", 1, shared=shared)
        policy = work.CohortAnalysisWorkPolicy(
            max_derivation_player_units=2,
            max_derivation_games_per_unit=100,
        )
        forward = work._selected_player_rows((alpha, beta), policy)
        reversed_rows = work._selected_player_rows((beta, alpha), policy)

        self.assertEqual(
            [item._mapping() for item in forward],
            [item._mapping() for item in reversed_rows],
        )
        selected = sorted(forward, key=lambda item: item.selection_rank or 99)
        self.assertEqual("beta", selected[0].username)
        self.assertEqual("alpha", selected[1].username)
        entry_count = sum(len(item.selected_game_ids) for item in forward)
        unique_count = len(
            {game_id for item in forward for game_id in item.selected_game_ids}
        )
        self.assertEqual(entry_count - 1, unique_count)

    def test_policy_cap_and_game_bound_are_explicit_not_hidden_cli_flags(self) -> None:
        rows = work._selected_player_rows(
            (_replay("alpha", 2), _replay("beta", 3)),
            work.CohortAnalysisWorkPolicy(
                max_derivation_player_units=1,
                max_derivation_games_per_unit=2,
            ),
        )
        by_name = {item.username: item for item in rows}
        self.assertEqual("selected-derivation", by_name["alpha"].selection_status)
        self.assertEqual(
            "deferred-derivation-game-bound",
            by_name["beta"].selection_status,
        )
        parser_help = cli.build_parser().format_help()
        self.assertNotIn("--max-derivation", parser_help)
        self.assertFalse(
            work.DEFAULT_COHORT_ANALYSIS_WORK_POLICY.to_mapping()[
                "automatic_execution"
            ]
        )
        forged = object.__new__(work.CohortAnalysisWorkPolicy)
        with (
            patch.object(
                work,
                "validate_cohort_performance_production_slice_result",
                side_effect=AssertionError("invalid bounds reached source replay"),
            ),
            self.assertRaises(work.CohortAnalysisWorkPlanError),
        ):
            work.build_cohort_analysis_work_plan(object(), policy=forged)  # type: ignore[arg-type]

    def test_public_mapping_replays_and_rejects_object_new_or_replacement(self) -> None:
        forged = object.__new__(work.CohortAnalysisWorkPlan)
        with self.assertRaises(work.CohortAnalysisWorkPlanError):
            forged.to_mapping()

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            with _completed_performance_result(root) as (result, _clone_root):
                plan = work._build_cohort_analysis_work_plan_from_validated_production(
                    result,
                    work.DEFAULT_COHORT_ANALYSIS_WORK_POLICY,
                )
                with patch.object(
                    work,
                    "validate_cohort_performance_production_slice_result",
                    return_value=result,
                ) as replay:
                    mapping = plan.to_mapping()
                replay.assert_called_once_with(result)
                self.assertEqual(plan._unchecked_plan_id, mapping["plan_id"])
                with patch.object(
                    work,
                    "validate_cohort_performance_production_slice_result",
                    return_value=result,
                ):
                    rendered = work.render_cohort_analysis_work_plan_bytes(plan)
                self.assertTrue(rendered.endswith(b"\n"))
                self.assertIn(plan._unchecked_plan_id.encode("utf-8"), rendered)
                with self.assertRaises(work.CohortAnalysisWorkPlanError):
                    replace(plan, recommended_stage="analysis-evidence-complete")
                wrong_player = replace(
                    plan.players[0],
                    username="forged-player",
                )
                with self.assertRaises(work.CohortAnalysisWorkPlanError):
                    replace(plan, players=(wrong_player,)).to_mapping()
                run = plan.players[0].run_audits[0]
                forged_run = replace(
                    run,
                    position_count=run.position_count + 1,
                    transition_count=run.transition_count + 1,
                )
                forged_player = replace(
                    plan.players[0],
                    run_audits=(forged_run, *plan.players[0].run_audits[1:]),
                )
                forged_plan = replace(plan, players=(forged_player,))
                with patch.object(
                    work,
                    "validate_cohort_performance_production_slice_result",
                    return_value=result,
                ):
                    with self.assertRaises(work.CohortAnalysisWorkPlanError):
                        forged_plan.to_mapping()

    def test_derived_state_drift_makes_old_public_plan_stale(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            with _completed_performance_result(root) as (result, _clone_root):
                plan = work._build_cohort_analysis_work_plan_from_validated_production(
                    result,
                    work.DEFAULT_COHORT_ANALYSIS_WORK_POLICY,
                )
                run_ids = tuple(item.run_id for item in plan.players[0].run_audits)
                with (
                    patch.object(
                        work,
                        "validate_cohort_performance_production_slice_result",
                        return_value=result,
                    ),
                    patch.object(
                        work,
                        "_derived_row_game_ids_by_run",
                        return_value=(
                            {
                                item.run_id: item.source_game_ids
                                for item in plan.players[0].run_audits
                            },
                            {
                                item.run_id: item.source_game_ids
                                for item in plan.players[0].run_audits
                            },
                        ),
                    ),
                    patch.object(
                        work,
                        "build_descriptive_report",
                        return_value=SimpleNamespace(
                            source_run_ids=run_ids,
                            lineage=tuple(
                                SimpleNamespace(source_game_id=game_id)
                                for game_id in plan.players[0].performance_complete_game_ids
                            ),
                        ),
                    ),
                ):
                    with self.assertRaises(work.CohortAnalysisWorkPlanError):
                        plan.to_mapping()

    def test_cli_is_dry_plan_only_and_passes_no_permission_object(self) -> None:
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
                    "_build_cohort_analysis_work_plan_mapping_from_frozen_inputs",
                    return_value={"recommended_stage": "dry-plan"},
                ) as planner,
                patch.object(
                    cli,
                    "run_analysis_pipeline",
                    side_effect=AssertionError("CLI reached derivation writer"),
                ),
            ):
                status = cli.main(
                    [
                        "plan-chess-cohort-analysis-work",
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
            self.assertEqual({}, planner.call_args.kwargs)

    def test_no_executor_or_writer_is_publicly_exported(self) -> None:
        self.assertNotIn("run_analysis_pipeline", work.__all__)
        self.assertFalse(any("execute" in item or "write" in item for item in work.__all__))
        self.assertFalse(hasattr(work, "execute_cohort_analysis_work_plan"))


if __name__ == "__main__":
    unittest.main()
