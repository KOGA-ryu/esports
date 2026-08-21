from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from probability_lab import candidate_expansion_source_binding as binding_module
from probability_lab import cohort_expanded_sources as expanded_module
from probability_lab.canonical import semantic_id
from probability_lab.candidate_expansion import build_candidate_expansion_plan
from probability_lab.candidate_expansion_source_binding import (
    CandidateExpansionSourceBindingPolicy,
    ExactBundleSelection,
    build_candidate_expansion_source_binding_plan,
)
from probability_lab.candidate_inventory import build_game_candidate_inventory
from probability_lab.chesscom_bundle_contracts import (
    CHESSCOM_STANDARD_SUBSET_REPLAY_V1,
)
from probability_lab.cohort import CohortEngine
from probability_lab.cohort_expanded_sources import (
    ExpandedCohortAnalysisReadiness,
    ExpandedCohortBounds,
    ExpandedCohortError,
    build_expanded_cohort_analysis_readiness,
    build_expanded_cohort_source_contract,
    render_expanded_cohort_analysis_readiness_bytes,
    render_expanded_cohort_source_contract_bytes,
    validate_expanded_cohort_analysis_readiness_bytes,
    validate_expanded_cohort_source_contract_bytes,
)
from probability_lab.cohort_performance_routing import (
    DEFAULT_COHORT_PERFORMANCE_ROUTING_POLICY,
    CohortPerformancePlan,
    CohortPerformanceRoutingError,
    CohortPerformanceSourcePlan,
    CohortPerformanceWindowPlan,
)
from probability_lab.performance_persistence_contracts import (
    PERFORMANCE_SOURCE_RECEIPT_VERSION,
)
from test_candidate_expansion_source_binding import _bundle, _inventory
from test_candidate_inventory import _acquisitions
from test_cohort import _manifest
from test_performance_evidence import _create_source_store


def _pending_performance_plan(manifest, *, complete_player: str | None = None):
    policy = DEFAULT_COHORT_PERFORMANCE_ROUTING_POLICY
    route = policy.route_for(CHESSCOM_STANDARD_SUBSET_REPLAY_V1)
    sources = []
    for player in manifest.players:
        for source in player.sources:
            game_ids = tuple(
                semantic_id(
                    "chesscom-game-v1",
                    {
                        "bundle": source.bundle_id,
                        "index": index,
                        "month": source.month_key,
                        "player": player.username,
                    },
                )
                for index in range(source.game_count)
            )
            pending = () if player.username == complete_player else game_ids
            window = CohortPerformanceWindowPlan(
                username=player.username,
                bundle_id=source.bundle_id,
                route_id=route.route_id,
                persistence_route=route.persistence_route,
                game_offset=0,
                max_games=source.game_count,
                selected_game_ids=game_ids,
                pending_game_ids=pending,
                requested_positions=max(2, 2 * source.game_count),
            )
            sources.append(
                CohortPerformanceSourcePlan(
                    username=player.username,
                    month=source.month_key,
                    bundle_id=source.bundle_id,
                    json_acquisition_id=source.json_acquisition_id,
                    pgn_acquisition_id=source.pgn_acquisition_id,
                    source_contract_id=semantic_id(
                        "validated-performance-source-bundle-v1",
                        {"bundle": source.bundle_id},
                    ),
                    source_replay_strategy=route.source_replay_strategy,
                    source_replay_receipt_id=semantic_id(
                        PERFORMANCE_SOURCE_RECEIPT_VERSION,
                        {"bundle": source.bundle_id},
                    ),
                    route=route,
                    admitted_standard_game_count=source.game_count,
                    selected_game_count=source.game_count,
                    excluded_game_count=0,
                    quarantined_source_game_count=0,
                    chronology_overlap_pair_count=0,
                    exclusions=(),
                    windows=(window,),
                )
            )
    source_rows = tuple(
        sorted(sources, key=lambda item: (item.username, item.month, item.bundle_id))
    )
    return CohortPerformancePlan(
        manifest=manifest,
        policy=policy,
        sources=source_rows,
        declared_game_count=sum(item.selected_game_count for item in source_rows),
        selected_game_count=sum(item.selected_game_count for item in source_rows),
        excluded_game_count=0,
        pending_game_count=sum(
            len(window.pending_game_ids)
            for source in source_rows
            for window in source.windows
        ),
        total_positions=sum(
            window.requested_positions
            for source in source_rows
            for window in source.windows
        ),
    )


@contextmanager
def _contract_fixture(root: Path):
    acquisition_store = root / "candidate.sqlite3"
    acquisitions = _acquisitions(acquisition_store)
    base_store = root / "base.sqlite3"
    _create_source_store(base_store)
    manifest = _manifest(root, base_store)
    manifest = replace(
        manifest,
        engine=CohortEngine(
            contract=acquisitions[0].run.engine,
            timeout_seconds=30.0,
        ),
        analysis=replace(
            manifest.analysis,
            move_vocabulary_id=acquisitions[0].move.parameters.vocabulary_id,
            opening_corpus_id=acquisitions[0].classification.corpus.corpus_id,
        ),
    )
    acquisitions = tuple(
        replace(item, manifest_id=manifest.manifest_id) for item in acquisitions
    )
    inventory = build_game_candidate_inventory(
        acquisitions,
        manifest_id=manifest.manifest_id,
    )
    expansion = build_candidate_expansion_plan(inventory)
    selected = tuple(
        item for item in expansion.ranked_units if item.selection_status == "selected"
    )
    bundles = {
        (item.player_id, item.month): _bundle(
            item.player_id,
            item.month,
            f"{index + 1:x}",
        )
        for index, item in enumerate(selected)
    }
    policy = CandidateExpansionSourceBindingPolicy(
        exact_bundle_selections=tuple(
            ExactBundleSelection(
                player_id,
                month,
                bundle.bundle_id,
            )
            for (player_id, month), bundle in sorted(bundles.items())
        )
    )
    paths = {}
    for player_id, _month in sorted(bundles):
        path = root / f"{player_id}.sqlite3"
        path.touch(exist_ok=True)
        paths[player_id] = path

    def reader(_path, *, username, year, month, max_bundles):
        month_key = f"{year:04d}-{month:02d}"
        bundle = bundles[(username, month_key)]
        return _inventory(username, month_key, bundle)

    with patch.object(
        binding_module,
        "read_trusted_chesscom_bundle_inventory",
        side_effect=reader,
    ):
        binding = build_candidate_expansion_source_binding_plan(
            expansion,
            policy=policy,
            operator_store_bindings=paths,
        )
        contract = build_expanded_cohort_source_contract(manifest, binding)
        yield manifest, binding, contract


class ExpandedCohortSourcesTests(unittest.TestCase):
    def test_fresh_contract_readiness_handoff_is_single_use_and_poison_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with _contract_fixture(root) as (manifest, binding, _contract):
                with (
                    patch.object(
                        expanded_module,
                        "build_cohort_performance_plan",
                        side_effect=_pending_performance_plan,
                    ),
                    patch.object(
                        expanded_module,
                        "_provenance_run_ids",
                        return_value=(),
                    ),
                ):
                    with expanded_module._capture_built_expanded_source_contract_witnesses():
                        fresh = expanded_module._build_expanded_cohort_source_contract_from_validated_binding(
                            manifest,
                            binding,
                        )
                        with patch.object(
                            expanded_module,
                            "validate_expanded_cohort_source_contract",
                            side_effect=AssertionError(
                                "fresh expanded contract replayed twice"
                            ),
                        ):
                            readiness = build_expanded_cohort_analysis_readiness(
                                fresh
                            )
                    self.assertEqual("cohort_routing_ready", readiness.routing_status)

                    original = expanded_module.validate_expanded_cohort_source_contract
                    with patch.object(
                        expanded_module,
                        "validate_expanded_cohort_source_contract",
                        wraps=original,
                    ) as replay:
                        build_expanded_cohort_analysis_readiness(fresh)
                    replay.assert_called_once_with(fresh)

                    with expanded_module._capture_built_expanded_source_contract_witnesses() as captured:
                        poisoned = expanded_module._build_expanded_cohort_source_contract_from_validated_binding(
                            manifest,
                            binding,
                        )
                        captured.append(
                            object.__new__(
                                expanded_module._FreshExpandedSourceContractWitness
                            )
                        )
                        with patch.object(
                            expanded_module,
                            "validate_expanded_cohort_source_contract",
                            wraps=original,
                        ) as replay:
                            build_expanded_cohort_analysis_readiness(poisoned)
                        replay.assert_called_once_with(poisoned)

        self.assertNotIn(
            "_capture_built_expanded_source_contract_witnesses",
            expanded_module.__all__,
        )

    def test_public_source_contract_builder_keeps_complete_binding_replay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with _contract_fixture(root) as (manifest, binding, _contract):
                original = (
                    expanded_module.validate_candidate_expansion_source_binding_plan
                )
                with patch.object(
                    expanded_module,
                    "validate_candidate_expansion_source_binding_plan",
                    wraps=original,
                ) as replay:
                    observed = build_expanded_cohort_source_contract(
                        manifest,
                        binding,
                    )
                observed_id = observed._unchecked_contract_id
                expected_id = _contract._unchecked_contract_id

        self.assertEqual(expected_id, observed_id)
        replay.assert_called_once_with(binding)

    def test_exact_selected_sources_merge_and_public_identity_is_private(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with _contract_fixture(root) as (manifest, binding, contract):
                mapping = contract.to_mapping()
                raw = render_expanded_cohort_source_contract_bytes(contract)
                replayed = validate_expanded_cohort_source_contract_bytes(
                    raw,
                    replayed=contract,
                )
                contract_id = contract.contract_id
                replayed_contract_id = replayed.contract_id

        self.assertEqual(contract_id, replayed_contract_id)
        self.assertEqual(
            len(manifest.players) + len(binding.units),
            len(contract.players),
        )
        self.assertEqual(
            sum(
                source.source.game_count
                for player in contract.players
                for source in player.sources
            ),
            contract.declared_source_entry_count,
        )
        self.assertNotIn(str(root), raw.decode())
        self.assertFalse(
            mapping["claim_boundary"]["external_manifest_file_origin_authenticated"]
        )
        self.assertTrue(
            mapping["claim_boundary"]["portable_identity_excludes_local_paths"]
        )

    def test_relocation_preserves_contract_id_but_not_source_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as first_directory, tempfile.TemporaryDirectory() as second_directory:
            with _contract_fixture(Path(first_directory).resolve()) as (_, _, first):
                first_id = first.contract_id
                first_artifact_id = first.artifact_id
            with _contract_fixture(Path(second_directory).resolve()) as (_, _, second):
                second_id = second.contract_id
                second_artifact_id = second.artifact_id

        self.assertEqual(first_id, second_id)
        self.assertNotEqual(first_artifact_id, second_artifact_id)

    def test_forged_contract_and_object_new_cannot_emit_claims(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with _contract_fixture(root) as (_, _, contract):
                forged = replace(contract, cohort_key="forged-cohort")
                with self.assertRaises(ExpandedCohortError):
                    forged.to_mapping()
                with self.assertRaises(ExpandedCohortError):
                    _ = forged.contract_id
                with self.assertRaises(ExpandedCohortError):
                    render_expanded_cohort_source_contract_bytes(forged)
                raw = object.__new__(type(contract))
                with self.assertRaises(ExpandedCohortError):
                    raw.to_mapping()

    def test_unselected_bundle_and_tight_source_bound_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with _contract_fixture(root) as (manifest, binding, _contract):
                private_paths = {
                    item.player_id: item.path
                    for item in binding._operator_store_bindings
                }
                unselected = build_candidate_expansion_source_binding_plan(
                    binding.source_plan,
                    operator_store_bindings=private_paths,
                )
                with self.assertRaisesRegex(
                    ExpandedCohortError,
                    "every exact bundle selection",
                ):
                    build_expanded_cohort_source_contract(manifest, unselected)
                with self.assertRaisesRegex(
                    ExpandedCohortError,
                    "sources exceed",
                ):
                    build_expanded_cohort_source_contract(
                        manifest,
                        binding,
                        bounds=ExpandedCohortBounds(max_sources=1),
                    )

    def test_malformed_bytes_fail_before_source_replay(self) -> None:
        malformed = (
            b'{"value":NaN}\n',
            b'{"value":1,"value":2}\n',
            (b'{"value":' + b"9" * 5000 + b"}\n"),
            (b'{"value":' + b"[" * 40 + b"0" + b"]" * 40 + b"}\n"),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with _contract_fixture(root) as (_, _, contract):
                with patch.object(
                    expanded_module,
                    "validate_expanded_cohort_source_contract",
                    side_effect=AssertionError("source replay must not run"),
                ):
                    for raw in malformed:
                        with self.subTest(raw=raw[:24]):
                            with self.assertRaises(ExpandedCohortError):
                                validate_expanded_cohort_source_contract_bytes(
                                    raw,
                                    replayed=contract,
                                )

    def test_pending_readiness_is_exact_and_executes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with _contract_fixture(root) as (_, _, contract):
                with (
                    patch.object(
                        expanded_module,
                        "build_cohort_performance_plan",
                        side_effect=_pending_performance_plan,
                    ),
                    patch.object(
                        expanded_module,
                        "_provenance_run_ids",
                        return_value=(),
                    ),
                ):
                    readiness = build_expanded_cohort_analysis_readiness(contract)
                    mapping = readiness.to_mapping()
                    raw = render_expanded_cohort_analysis_readiness_bytes(readiness)
                    validate_expanded_cohort_analysis_readiness_bytes(
                        raw,
                        replayed=readiness,
                    )
                    forged_player = replace(readiness.players[0], blockers=())
                    forged = replace(
                        readiness,
                        players=(forged_player, *readiness.players[1:]),
                    )
                    with self.assertRaises(ExpandedCohortError):
                        forged.to_mapping()
                    raw_object = object.__new__(ExpandedCohortAnalysisReadiness)
                    with self.assertRaises(ExpandedCohortError):
                        raw_object.to_mapping()

        self.assertTrue(
            all(item.status == "performance_pending" for item in readiness.players)
        )
        self.assertEqual(
            readiness.source_contract.declared_source_entry_count,
            readiness.runtime_manifest.analysis.max_total_games,
        )
        self.assertEqual(
            readiness.performance_plan.total_positions,
            readiness.runtime_manifest.analysis.max_total_positions,
        )
        self.assertFalse(mapping["claim_boundary"]["engine_invoked"])
        self.assertFalse(mapping["claim_boundary"]["analysis_execution_authorized"])
        self.assertEqual(0, mapping["claim_boundary"]["database_writes"])

    def test_one_unroutable_source_is_a_typed_blocker_not_a_crash(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with _contract_fixture(root) as (_, _, contract):
                blocked_player = contract.players[0]
                blocked_source = blocked_player.sources[0]

                def plans(manifest):
                    if (
                        len(manifest.players) == 1
                        and len(manifest.players[0].sources) == 1
                        and manifest.players[0].sources[0].bundle_id
                        == blocked_source.source.bundle_id
                    ):
                        raise CohortPerformanceRoutingError(
                            "synthetic ambiguous chronology"
                        )
                    return _pending_performance_plan(manifest)

                with (
                    patch.object(
                        expanded_module,
                        "build_cohort_performance_plan",
                        side_effect=plans,
                    ),
                    patch.object(
                        expanded_module,
                        "_provenance_run_ids",
                        return_value=(),
                    ),
                ):
                    readiness = build_expanded_cohort_analysis_readiness(contract)
                    mapping = readiness.to_mapping()

        player = next(
            item
            for item in readiness.players
            if item.username == blocked_player.username
        )
        self.assertEqual("source_routing_blocked", readiness.routing_status)
        self.assertIsNone(readiness.runtime_manifest)
        self.assertIsNone(readiness.performance_plan)
        self.assertEqual("source_routing_blocked", player.status)
        self.assertEqual(
            (blocked_source._unchecked_source_id,),
            player.routing_blocked_source_ids,
        )
        self.assertEqual(
            blocked_source.source.game_count,
            player.routing_blocked_source_entries,
        )
        self.assertIn("source_performance_routing_blocked", player.blockers)
        self.assertFalse(mapping["claim_boundary"]["runtime_manifest_available"])
        self.assertIsNone(mapping["receipts"]["runtime_manifest_id"])
        self.assertIsNone(mapping["receipts"]["performance_plan_artifact_id"])

    def test_ambiguous_performance_provenance_defers_derived_claims(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with _contract_fixture(root) as (_, _, contract):
                complete_player = contract.players[0].username

                def provenance(_manifest, player, *, expected_run_versions):
                    if player.username == complete_player:
                        raise expanded_module.CohortError(
                            "synthetic repeated authoritative runs"
                        )
                    return ()

                with (
                    patch.object(
                        expanded_module,
                        "build_cohort_performance_plan",
                        side_effect=lambda manifest: _pending_performance_plan(
                            manifest,
                            complete_player=complete_player,
                        ),
                    ),
                    patch.object(
                        expanded_module,
                        "_provenance_run_ids",
                        side_effect=provenance,
                    ),
                    patch.object(
                        expanded_module,
                        "read_persisted_performance_runs",
                        side_effect=AssertionError(
                            "ambiguous provenance cannot be called evidence"
                        ),
                    ),
                ):
                    readiness = build_expanded_cohort_analysis_readiness(contract)

        player = next(
            item for item in readiness.players if item.username == complete_player
        )
        self.assertEqual("cohort_routing_ready", readiness.routing_status)
        self.assertIsNotNone(readiness.runtime_manifest)
        self.assertEqual("performance_provenance_blocked", player.status)
        self.assertEqual(
            player.performance_complete_game_ids,
            player.derived_audit_deferred_game_ids,
        )
        self.assertEqual((), player.move_missing_after_performance_game_ids)
        self.assertEqual(
            (),
            player.classification_missing_after_performance_game_ids,
        )
        self.assertEqual((), player.validated_derived_game_ids)
        self.assertIn(
            "performance_provenance_ambiguous_or_incomplete",
            player.blockers,
        )

    def test_complete_run_requires_typed_derived_replay(self) -> None:
        run_id = semantic_id("performance-analysis-run-v2", {"run": "fixture"})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with _contract_fixture(root) as (_, _, contract):
                complete_player = contract.players[0].username

                def provenance(_manifest, player, *, expected_run_versions):
                    return (run_id,) if player.username == complete_player else ()

                def persisted(_path, *, run_ids, bounds):
                    plan = _pending_performance_plan(
                        readiness_manifest[0],
                        complete_player=complete_player,
                    )
                    game_ids = tuple(
                        game_id
                        for source in plan.sources
                        if source.username == complete_player
                        for window in source.windows
                        for game_id in window.selected_game_ids
                    )
                    return (
                        SimpleNamespace(
                            run_id=run_id,
                            games=tuple(
                                SimpleNamespace(
                                    game=SimpleNamespace(source_game_id=game_id)
                                )
                                for game_id in game_ids
                            ),
                        ),
                    )

                readiness_manifest = [None]

                def plans(manifest):
                    readiness_manifest[0] = manifest
                    return _pending_performance_plan(
                        manifest,
                        complete_player=complete_player,
                    )

                def derived(_manifest, player, run_ids, *, maximum):
                    if not run_ids:
                        return {}, {}
                    game_ids = tuple(
                        item.game.source_game_id
                        for item in persisted(
                        player.store_path,
                        run_ids=run_ids,
                        bounds=None,
                        )[0].games
                    )
                    return {run_id: game_ids}, {run_id: game_ids}

                def report(_path, *, source_run_ids, tracked_username, **_kwargs):
                    game_ids = tuple(
                        item.game.source_game_id
                        for item in persisted(
                            Path("/unused"),
                            run_ids=source_run_ids,
                            bounds=None,
                        )[0].games
                    )
                    return SimpleNamespace(
                        source_run_ids=source_run_ids,
                        lineage=tuple(
                            SimpleNamespace(source_game_id=game_id)
                            for game_id in game_ids
                        ),
                    )

                with (
                    patch.object(
                        expanded_module,
                        "build_cohort_performance_plan",
                        side_effect=plans,
                    ),
                    patch.object(
                        expanded_module,
                        "_provenance_run_ids",
                        side_effect=provenance,
                    ),
                    patch.object(
                        expanded_module,
                        "read_persisted_performance_runs",
                        side_effect=persisted,
                    ),
                    patch.object(
                        expanded_module,
                        "_derived_row_game_ids_by_run",
                        side_effect=derived,
                    ),
                    patch.object(
                        expanded_module,
                        "build_descriptive_report",
                        side_effect=report,
                    ) as report_call,
                ):
                    readiness = build_expanded_cohort_analysis_readiness(contract)
                    complete_row = next(
                        item
                        for item in readiness.players
                        if item.username == complete_player
                    )
                    complete_ids = complete_row.performance_complete_game_ids
                    game_id = complete_ids[-1]
                    with (
                        patch.object(
                            expanded_module,
                            "_derived_row_game_ids_by_run",
                            side_effect=lambda _manifest, _player, run_ids, maximum: (
                                ({}, {})
                                if not run_ids
                                else (
                                    {run_id: complete_ids},
                                    {run_id: complete_ids[:-1]},
                                )
                            ),
                        ),
                        patch.object(
                            expanded_module,
                            "build_descriptive_report",
                            side_effect=AssertionError(
                                "incomplete rows cannot be called validated"
                            ),
                        ),
                    ):
                        missing_readiness = (
                            build_expanded_cohort_analysis_readiness(contract)
                        )

        complete = next(
            item for item in readiness.players if item.username == complete_player
        )
        self.assertEqual("analysis_evidence_complete", complete.status)
        self.assertEqual(complete.performance_complete_game_ids, complete.move_row_game_ids)
        self.assertEqual(
            complete.performance_complete_game_ids,
            complete.classification_row_game_ids,
        )
        self.assertEqual(
            complete.performance_complete_game_ids,
            complete.validated_derived_game_ids,
        )
        self.assertGreaterEqual(report_call.call_count, 1)
        missing = next(
            item
            for item in missing_readiness.players
            if item.username == complete_player
        )
        self.assertEqual("derived_pending", missing.status)
        self.assertEqual(complete_ids, missing.move_row_game_ids)
        self.assertEqual(complete_ids[:-1], missing.classification_row_game_ids)
        self.assertEqual((), missing.validated_derived_game_ids)
        self.assertEqual(
            (game_id,),
            missing.classification_missing_after_performance_game_ids,
        )
        self.assertIn(
            "move_classification_derivation_not_authorized",
            missing.blockers,
        )


if __name__ == "__main__":
    unittest.main()
