from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from analysis_integration_support import LegalPositionEngine
from probability_lab.cohort import (
    CohortEngine,
    CohortError,
    build_cohort_player_profile_evidence,
    inspect_cohort_status,
    load_cohort_manifest,
)
from probability_lab.cohort_automation import (
    CohortAutomationPermissions,
    automate_chess_cohort,
)
from probability_lab.cohort_candidate_inventory import (
    build_cohort_game_candidate_inventory_from_file,
)
from probability_lab.cohort_performance_routing import (
    CohortPerformanceRoutingError,
)
from probability_lab.performance_run_contracts import performance_run_version

from test_cohort import _opening_book
from test_cohort_automation import _spec
from test_performance_evidence import RETRIEVED, USERNAME
from test_cohort_performance_routing import _subset_store


class _EngineContext(AbstractContextManager[object]):
    def __init__(self, engine: LegalPositionEngine) -> None:
        self.engine = engine

    def __enter__(self) -> object:
        return self.engine

    def __exit__(self, *args: object) -> None:
        return None


class CohortV2RoutingIntegrationTests(unittest.TestCase):
    def test_subset_automation_reaches_profile_and_candidate_inventory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            store = root / "subset.sqlite3"
            bundle_id = _subset_store(store)
            engine_path = (root / "stockfish-fixture").resolve()
            engine_path.write_bytes(b"synthetic engine placeholder\n")
            engine_path.chmod(0o700)
            engine = LegalPositionEngine()
            spec = _spec(root, store, bundle_id)
            spec = replace(
                spec,
                engine=CohortEngine(
                    contract=replace(
                        engine.contract,
                        engine_resolved_path=str(engine_path),
                    ),
                    timeout_seconds=30.0,
                ),
            )
            engine._contract = spec.engine.contract

            result = automate_chess_cohort(
                spec,
                permissions=CohortAutomationPermissions(
                    allow_source_writes=True,
                    allow_engine_writes=True,
                    allow_derived_writes=True,
                ),
                collector_factory=lambda _: (_ for _ in ()).throw(
                    AssertionError("exact local subset attempted network collection")
                ),
                engine_factory=lambda _: _EngineContext(engine),
                clock=lambda: RETRIEVED,
            )
            self.assertIsNotNone(result.execution)
            assert result.execution is not None
            execution_mapping = result.execution.to_mapping()
            self.assertIn("performance_routing", execution_mapping)
            self.assertEqual(
                {
                    "current_source_and_status_replay_validated": True,
                    "execution_history_claimed": False,
                    "plan_id": result.execution.performance_routing_plan.plan_id,
                    "policy_id": (
                        result.execution.performance_routing_plan.policy.policy_id
                    ),
                },
                execution_mapping["performance_routing"],
            )
            player_execution = result.execution.players[0]
            self.assertEqual(1, len(player_execution.performance_results))
            performance_result = player_execution.performance_results[0]
            self.assertIsNotNone(performance_result.run_id)
            assert performance_result.run_id is not None
            self.assertEqual(2, performance_run_version(performance_result.run_id))
            self.assertEqual(
                "complete",
                result.execution.status.players[0].derived_state,
            )
            manifest = load_cohort_manifest(spec.frozen_manifest_path)
            self.assertEqual(
                "complete",
                inspect_cohort_status(
                    manifest,
                    opening_book=_opening_book(),
                ).players[0].derived_state,
            )
            profile = build_cohort_player_profile_evidence(
                manifest,
                USERNAME,
                opening_book=_opening_book(),
            )
            self.assertEqual(1, profile.verified_game_count)
            inventory_result = build_cohort_game_candidate_inventory_from_file(
                spec.frozen_manifest_path,
            )
            self.assertEqual("dry-run-read-only", inventory_result.mode)
            self.assertEqual(1, len(inventory_result.inventory.entries))
            entry = inventory_result.inventory.entries[0]
            self.assertEqual(
                ("white", "black"),
                tuple(
                    item.side_evidence.color for item in entry.perspectives
                ),
            )
            self.assertFalse(inventory_result.file_receipt.path.exists())

            forged_status = replace(
                result.execution.status,
                profile_state="forged-complete",
            )
            with self.assertRaisesRegex(
                CohortError,
                "differs from its public result",
            ):
                replace(result.execution, status=forged_status)

            routing_plan = result.execution.performance_routing_plan
            source = routing_plan.sources[0]
            window = source.windows[0]
            forged_window = replace(
                window,
                pending_game_ids=window.selected_game_ids,
            )
            forged_source = replace(source, windows=(forged_window,))
            forged_plan = replace(
                routing_plan,
                sources=(forged_source,),
                pending_game_count=len(window.selected_game_ids),
            )
            with self.assertRaises(CohortPerformanceRoutingError):
                replace(
                    result.execution,
                    performance_routing_plan=forged_plan,
                )

            bypassed = object.__new__(type(result.execution))
            for field_name in result.execution.__dataclass_fields__:
                object.__setattr__(
                    bypassed,
                    field_name,
                    getattr(result.execution, field_name),
                )
            object.__setattr__(bypassed, "status", forged_status)
            with self.assertRaisesRegex(
                CohortError,
                "differs from its public result",
            ):
                bypassed.to_mapping()


if __name__ == "__main__":
    unittest.main()
