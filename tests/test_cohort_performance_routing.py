from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from probability_lab import cohort_performance_routing as routing_module
from probability_lab.chesscom import (
    ChessComCollector,
    ChessComEvidenceStore,
    ChessComRequest,
)
from probability_lab.chesscom_variant_quarantine import (
    ChessComStandardSubsetCollector,
    ChessComStandardSubsetEvidenceStore,
)
from probability_lab.canonical import semantic_id
from probability_lab.cohort import (
    CohortAnalysis,
    CohortEngine,
    CohortManifest,
    CohortPlayer,
    CohortSource,
    build_cohort_plan,
    write_cohort_manifest,
)
from probability_lab.cohort_performance_routing import (
    DEFAULT_COHORT_PERFORMANCE_ROUTING_POLICY,
    LEGACY_SOURCE_REPLAY_REQUIRED_V1,
    LEGACY_STRICT_BATCH_COMPATIBLE_V1,
    LEGACY_PERFORMANCE_PERSISTENCE_V1,
    SOURCE_REPLAYED_PERFORMANCE_PERSISTENCE_V2,
    CohortPerformanceExecutionPermissions,
    CohortPerformanceExecutionResult,
    CohortPerformancePlan,
    CohortPerformanceRoutingError,
    build_cohort_performance_plan,
    execute_cohort_performance,
    render_cohort_performance_plan_bytes,
)
from probability_lab.move_vocabulary import DEFAULT_MOVE_VOCABULARY
from probability_lab.performance import PerformanceEngineContract
from probability_lab.performance_run_contracts import performance_run_version

from test_cohort import _tree_snapshot
from test_performance_evidence import RETRIEVED, USERNAME, _FakeEngine
from test_performance_source_contracts import (
    MONTH_JSON,
    MONTH_PGN,
    _SequenceClient,
    _custom_start_bodies,
    _first_pgn_only,
    _mixed_json,
    _overlapping_bodies,
)


def _replace_username(raw: bytes, username: str) -> bytes:
    return raw.replace(USERNAME.encode("utf-8"), username.encode("utf-8"))


def _legacy_store(
    path: Path,
    username: str = USERNAME,
    *,
    json_body: bytes | None = None,
    pgn_body: bytes | None = None,
) -> str:
    store = ChessComEvidenceStore(path)
    collector = ChessComCollector(
        _SequenceClient(
            [
                _replace_username(
                    MONTH_JSON.read_bytes() if json_body is None else json_body,
                    username,
                ),
                _replace_username(
                    MONTH_PGN.read_bytes() if pgn_body is None else pgn_body,
                    username,
                ),
            ]
        ),
        store,
        clock=lambda: RETRIEVED,
    )
    json_result = collector.collect(ChessComRequest.month_json(username, 2025, 1))
    pgn_result = collector.collect(ChessComRequest.month_pgn(username, 2025, 1))
    return store.record_month_bundle(
        json_result,
        pgn_result,
        assessed_at_utc=RETRIEVED,
    )


def _subset_store(path: Path, username: str = USERNAME) -> str:
    store = ChessComStandardSubsetEvidenceStore(path)
    collector = ChessComStandardSubsetCollector(
        _SequenceClient(
            [
                _replace_username(_mixed_json(), username),
                _replace_username(_first_pgn_only(), username),
            ]
        ),  # type: ignore[arg-type]
        store,
        clock=lambda: RETRIEVED,
    )
    json_result = collector.collect(ChessComRequest.month_json(username, 2025, 1))
    pgn_result = collector.collect(ChessComRequest.month_pgn(username, 2025, 1))
    return store.record_month_bundle(
        json_result,
        pgn_result,
        assessed_at_utc=RETRIEVED,
    )


def _source(path: Path, username: str, bundle_id: str) -> CohortSource:
    from probability_lab.chesscom_inventory import (
        read_trusted_chesscom_bundle_inventory,
    )

    inventory = read_trusted_chesscom_bundle_inventory(
        path,
        username=username,
        year=2025,
        month=1,
        max_bundles=64,
    )
    row = next(item for item in inventory.bundles if item.bundle_id == bundle_id)
    return CohortSource(
        year=row.year,
        month=row.month,
        bundle_id=row.bundle_id,
        json_acquisition_id=row.json_acquisition_id,
        pgn_acquisition_id=row.pgn_acquisition_id,
        json_content_hash=row.json_content_hash,
        pgn_content_hash=row.pgn_content_hash,
        json_retrieved_at_utc="2025-02-01T00:00:00Z",
        pgn_retrieved_at_utc="2025-02-01T00:00:00Z",
        game_count=row.game_count,
    )


def _manifest(
    root: Path,
    players: tuple[tuple[str, Path, str], ...],
    *,
    batch_games: int = 20,
) -> CohortManifest:
    engine = replace(
        _FakeEngine().contract,
        engine_resolved_path=str((root / "stockfish-fake").resolve()),
    )
    engine_path = Path(engine.engine_resolved_path)
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(b"synthetic engine placeholder\n")
    engine_path.chmod(0o700)
    return CohortManifest(
        cohort_key="routing-fixture",
        resolved_source_id="chess-cohort-resolved-sources-v1:" + "c" * 64,
        output_directory=root.resolve(),
        engine=CohortEngine(contract=engine, timeout_seconds=30.0),
        analysis=CohortAnalysis(
            batch_games=batch_games,
            max_total_games=100,
            max_total_positions=10_000,
            max_runs_per_player=16,
            move_vocabulary_id=DEFAULT_MOVE_VOCABULARY.vocabulary_id,
            opening_corpus_id="opening-corpus-v1:" + "d" * 64,
            minimum_group_games=1,
            minimum_group_moves=1,
        ),
        players=tuple(
            CohortPlayer(
                username=username,
                store_path=path.resolve(),
                sources=(_source(path, username, bundle_id),),
            )
            for username, path, bundle_id in sorted(players)
        ),
    )


def _cache_source() -> CohortSource:
    return CohortSource(
        year=2025,
        month=1,
        bundle_id=semantic_id("chesscom-month-bundle-v2", {"cache": "bundle"}),
        json_acquisition_id=semantic_id(
            "source-observation-v2", {"cache": "json"}
        ),
        pgn_acquisition_id=semantic_id(
            "source-observation-v2", {"cache": "pgn"}
        ),
        json_content_hash="a" * 64,
        pgn_content_hash="b" * 64,
        json_retrieved_at_utc="2025-02-01T00:00:00Z",
        pgn_retrieved_at_utc="2025-02-01T00:00:01Z",
        game_count=1,
    )


class CohortPerformanceRoutingTests(unittest.TestCase):
    def test_policy_is_exact_content_addressed_and_forgery_closed(self) -> None:
        policy = DEFAULT_COHORT_PERFORMANCE_ROUTING_POLICY
        self.assertEqual(
            "chess-cohort-performance-routing-policy-v2:"
            "343431d8d1a22f5b5cf3bf295be3a85cf3f05a0238707936b11b82bb946c0400",
            policy.policy_id,
        )
        self.assertEqual(policy.policy_id, policy.to_mapping()["policy_id"])
        with self.assertRaises(CohortPerformanceRoutingError):
            replace(policy, routes=tuple(reversed(policy.routes)))
        forged = object.__new__(CohortPerformancePlan)
        with self.assertRaises(CohortPerformanceRoutingError):
            forged.to_mapping()
        forged_result = object.__new__(CohortPerformanceExecutionResult)
        with self.assertRaises(Exception):
            forged_result.to_mapping()

    def test_scoped_source_replay_reuses_only_one_exact_store_generation(self) -> None:
        path = Path("/tmp/probability-lab-scoped-source.sqlite3")
        source = _cache_source()
        replayed = object()
        generation = (1, 2, 3, 4, 5, 6, 7)
        with (
            patch.object(
                routing_module,
                "_source_replay_generation",
                return_value=generation,
            ),
            patch.object(
                routing_module,
                "_replay_source_uncached",
                return_value=replayed,
            ) as uncached,
        ):
            with routing_module._reuse_validated_performance_source_replays() as pool:
                first = routing_module._replay_source(
                    store_path=path,
                    username="alpha",
                    source=source,
                )
                second = routing_module._replay_source(
                    store_path=path,
                    username="alpha",
                    source=source,
                )
                self.assertIs(first, second)
                self.assertEqual(1, pool.hit_count)
                self.assertEqual(1, pool.miss_count)
            third = routing_module._replay_source(
                store_path=path,
                username="alpha",
                source=source,
            )

        self.assertIs(replayed, third)
        self.assertEqual(2, uncached.call_count)
        self.assertIsNone(routing_module._SCOPED_SOURCE_REPLAY_POOL.get())

    def test_scoped_source_replay_rejects_mid_scope_and_release_mutation(self) -> None:
        path = Path("/tmp/probability-lab-mutating-source.sqlite3")
        source = _cache_source()
        generation_a = (1, 2, 3, 4, 5, 6, 7)
        generation_b = (1, 2, 3, 4, 5, 8, 9)
        current = {"generation": generation_a}

        def generation(_path: Path, _source: CohortSource):
            return current["generation"]

        with (
            patch.object(
                routing_module,
                "_source_replay_generation",
                side_effect=generation,
            ),
            patch.object(
                routing_module,
                "_replay_source_uncached",
                return_value=object(),
            ),
        ):
            with self.assertRaises(CohortPerformanceRoutingError):
                with routing_module._reuse_validated_performance_source_replays():
                    routing_module._replay_source(
                        store_path=path,
                        username="alpha",
                        source=source,
                    )
                    current["generation"] = generation_b
                    routing_module._replay_source(
                        store_path=path,
                        username="alpha",
                        source=source,
                    )
            self.assertIsNone(routing_module._SCOPED_SOURCE_REPLAY_POOL.get())

            current["generation"] = generation_a
            with self.assertRaises(CohortPerformanceRoutingError):
                with routing_module._reuse_validated_performance_source_replays():
                    routing_module._replay_source(
                        store_path=path,
                        username="alpha",
                        source=source,
                    )
                    current["generation"] = generation_b
            self.assertIsNone(routing_module._SCOPED_SOURCE_REPLAY_POOL.get())

    def test_scoped_source_generation_rejects_symlink_and_sqlite_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            store = root / "source.sqlite3"
            store.write_bytes(b"bounded source placeholder")
            store.chmod(0o600)
            link = root / "source-link.sqlite3"
            link.symlink_to(store)
            with self.assertRaises(CohortPerformanceRoutingError):
                routing_module._source_store_generation(link)

            journal = root / "source.sqlite3-journal"
            journal.write_bytes(b"live sidecar")
            with self.assertRaises(CohortPerformanceRoutingError):
                routing_module._source_store_generation(store)

    def test_scoped_source_replay_rejects_retained_raw_member_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            store = root / "source.sqlite3"
            bundle_id = _legacy_store(store)
            source = _source(store, USERNAME, bundle_id)
            raw = (
                store.parent
                / f"{store.name}.evidence"
                / "raw"
                / "sha256"
                / source.json_content_hash[:2]
                / f"{source.json_content_hash}.bin"
            )
            with self.assertRaises(CohortPerformanceRoutingError):
                with routing_module._reuse_validated_performance_source_replays():
                    routing_module._replay_source(
                        store_path=store,
                        username=USERNAME,
                        source=source,
                    )
                    payload = raw.read_bytes()
                    raw.write_bytes(bytes((payload[0] ^ 1,)) + payload[1:])
                    routing_module._replay_source(
                        store_path=store,
                        username=USERNAME,
                        source=source,
                    )
            self.assertIsNone(
                routing_module._SCOPED_SOURCE_REPLAY_POOL.get()
            )

    def test_legacy_route_preserves_old_plan_and_is_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            store = root / "legacy.sqlite3"
            bundle_id = _legacy_store(store)
            manifest = _manifest(root, ((USERNAME, store, bundle_id),))
            legacy_before = build_cohort_plan(manifest)
            before = _tree_snapshot(root)

            first = build_cohort_performance_plan(manifest)
            second = build_cohort_performance_plan(manifest)
            rendered = render_cohort_performance_plan_bytes(first)

            self.assertEqual(before, _tree_snapshot(root))
            self.assertEqual(legacy_before, build_cohort_plan(manifest))
            self.assertEqual(legacy_before.plan_id, build_cohort_plan(manifest).plan_id)
            self.assertEqual(first, second)
            self.assertEqual(first.plan_id, second.plan_id)
            self.assertEqual(first.artifact_id, second.artifact_id)
            self.assertEqual(2, first.pending_game_count)
            self.assertEqual(2, first.selected_game_count)
            self.assertEqual(0, first.excluded_game_count)
            self.assertEqual(
                LEGACY_PERFORMANCE_PERSISTENCE_V1,
                first.sources[0].route.persistence_route,
            )
            self.assertEqual(
                LEGACY_STRICT_BATCH_COMPATIBLE_V1,
                first.sources[0].route.selection_condition,
            )
            self.assertNotIn(str(store).encode("utf-8"), rendered)
            self.assertTrue(rendered.endswith(b"\n"))

    def test_legacy_overlap_routes_to_v2_without_dropping_games(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            store = root / "legacy-overlap.sqlite3"
            json_body, pgn_body = _overlapping_bodies()
            bundle_id = _legacy_store(
                store,
                json_body=json_body,
                pgn_body=pgn_body,
            )
            manifest = _manifest(root, ((USERNAME, store, bundle_id),))
            before = _tree_snapshot(root)
            with patch(
                "probability_lab.cohort_performance_routing.plan_performance_batch",
                side_effect=AssertionError("overlap reached legacy planner"),
            ):
                plan = build_cohort_performance_plan(manifest)
                compatibility = build_cohort_plan(manifest)
            after = _tree_snapshot(root)

        source = plan.sources[0]
        self.assertEqual(before, after)
        self.assertEqual(2, source.admitted_standard_game_count)
        self.assertEqual(2, source.selected_game_count)
        self.assertEqual(0, source.excluded_game_count)
        self.assertEqual(1, source.chronology_overlap_pair_count)
        self.assertEqual(
            LEGACY_SOURCE_REPLAY_REQUIRED_V1,
            source.route.selection_condition,
        )
        self.assertEqual(
            SOURCE_REPLAYED_PERFORMANCE_PERSISTENCE_V2,
            source.route.persistence_route,
        )
        self.assertEqual("performance-analysis-run-v2", source.route.run_namespace)
        self.assertEqual(2, compatibility.total_games)
        self.assertEqual(
            source.windows[0].selected_game_ids,
            compatibility.players[0].windows[0].game_ids,
        )

    def test_legacy_typed_exclusion_routes_to_v2_and_is_conserved(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            store = root / "legacy-custom-start.sqlite3"
            json_body, pgn_body = _custom_start_bodies()
            bundle_id = _legacy_store(
                store,
                json_body=json_body,
                pgn_body=pgn_body,
            )
            manifest = _manifest(root, ((USERNAME, store, bundle_id),))
            with patch(
                "probability_lab.cohort_performance_routing.plan_performance_batch",
                side_effect=AssertionError("typed exclusion reached legacy planner"),
            ):
                plan = build_cohort_performance_plan(manifest)
                compatibility = build_cohort_plan(manifest)

        source = plan.sources[0]
        self.assertEqual(2, source.admitted_standard_game_count)
        self.assertEqual(1, source.selected_game_count)
        self.assertEqual(1, source.excluded_game_count)
        self.assertEqual(0, source.chronology_overlap_pair_count)
        self.assertEqual(
            "unsupported_nonstandard_start_position",
            source.exclusions[0].reason_code,
        )
        self.assertEqual(
            LEGACY_SOURCE_REPLAY_REQUIRED_V1,
            source.route.selection_condition,
        )
        self.assertEqual(
            SOURCE_REPLAYED_PERFORMANCE_PERSISTENCE_V2,
            source.route.persistence_route,
        )
        self.assertEqual(1, compatibility.total_games)

        with self.assertRaises(CohortPerformanceRoutingError):
            replace(
                source,
                route=DEFAULT_COHORT_PERFORMANCE_ROUTING_POLICY.route_for(
                    source.source_replay_strategy
                ),
            )

    def test_each_routed_source_replays_once_not_once_per_window(self) -> None:
        fixtures = (("clean", None), ("overlap", _overlapping_bodies()))
        for label, bodies in fixtures:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                store = root / f"legacy-{label}.sqlite3"
                bundle_id = _legacy_store(
                    store,
                    json_body=None if bodies is None else bodies[0],
                    pgn_body=None if bodies is None else bodies[1],
                )
                manifest = _manifest(
                    root,
                    ((USERNAME, store, bundle_id),),
                    batch_games=1,
                )
                original_reader = getattr(
                    routing_module,
                    "_read_validated_performance_source_bundle_with_inventory_receipt",
                )
                helper_name = (
                    "_plan_performance_batch_from_validated_source"
                    if label == "clean"
                    else "_plan_performance_source_batch_from_validated_receipt"
                )
                original_helper = getattr(routing_module, helper_name)
                with (
                    patch.object(
                        routing_module,
                        "_read_validated_performance_source_bundle_with_inventory_receipt",
                        wraps=original_reader,
                    ) as reader,
                    patch.object(
                        routing_module,
                        helper_name,
                        wraps=original_helper,
                    ) as helper,
                ):
                    plan = build_cohort_performance_plan(manifest)

            self.assertEqual(2, len(plan.sources[0].windows))
            self.assertEqual(1, reader.call_count)
            self.assertEqual(2, helper.call_count)

    def test_subset_route_never_calls_the_legacy_planner(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            store = root / "subset.sqlite3"
            bundle_id = _subset_store(store)
            manifest = _manifest(root, ((USERNAME, store, bundle_id),))
            with patch(
                "probability_lab.cohort_performance_routing.plan_performance_batch",
                side_effect=AssertionError("subset reached legacy planner"),
            ):
                plan = build_cohort_performance_plan(manifest)
                cohort_plan = build_cohort_plan(manifest)

        source = plan.sources[0]
        self.assertEqual(
            SOURCE_REPLAYED_PERFORMANCE_PERSISTENCE_V2,
            source.route.persistence_route,
        )
        self.assertEqual("performance-analysis-run-v2", source.route.run_namespace)
        self.assertEqual(1, source.quarantined_source_game_count)
        self.assertEqual(1, plan.selected_game_count)
        self.assertEqual(1, plan.pending_game_count)
        self.assertEqual(1, cohort_plan.total_games)
        self.assertEqual(
            plan.sources[0].windows[0].selected_game_ids,
            cohort_plan.players[0].windows[0].game_ids,
        )

    def test_mixed_v1_v2_plan_is_deterministic_and_exactly_routed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            legacy_path = root / "alpha.sqlite3"
            subset_path = root / "beta.sqlite3"
            legacy_user = "alpha-fixture"
            subset_user = "beta-fixture"
            legacy_id = _legacy_store(legacy_path, legacy_user)
            subset_id = _subset_store(subset_path, subset_user)
            manifest = _manifest(
                root,
                (
                    (subset_user, subset_path, subset_id),
                    (legacy_user, legacy_path, legacy_id),
                ),
            )
            plan = build_cohort_performance_plan(manifest)
            repeated = build_cohort_performance_plan(manifest)
            frozen = (root / "manifest.json").resolve()
            write_cohort_manifest(frozen, manifest)
            engine = _FakeEngine(manifest.engine.contract)
            executed = execute_cohort_performance(
                manifest,
                frozen_manifest_path=frozen,
                permissions=CohortPerformanceExecutionPermissions(
                    allow_engine_writes=True
                ),
                engine_factory=lambda _: nullcontext(engine),  # type: ignore[arg-type]
                clock=lambda: RETRIEVED,
            )

        self.assertEqual(plan, repeated)
        self.assertEqual(
            (LEGACY_PERFORMANCE_PERSISTENCE_V1, SOURCE_REPLAYED_PERFORMANCE_PERSISTENCE_V2),
            tuple(item.route.persistence_route for item in plan.sources),
        )
        self.assertEqual(3, plan.declared_game_count)
        self.assertEqual(3, plan.selected_game_count)
        self.assertEqual(
            (1, 2),
            tuple(
                performance_run_version(item.run_id)
                for item in executed.executions
                if item.run_id is not None
            ),
        )

    def test_public_plan_replay_rejects_pending_and_manifest_forgery(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            store = root / "legacy.sqlite3"
            bundle_id = _legacy_store(store)
            manifest = _manifest(root, ((USERNAME, store, bundle_id),))
            plan = build_cohort_performance_plan(manifest)
            window = plan.sources[0].windows[0]
            forged_window = replace(window, pending_game_ids=())
            forged_source = replace(plan.sources[0], windows=(forged_window,))
            forged_plan = replace(
                plan,
                sources=(forged_source,),
                pending_game_count=0,
            )
            with self.assertRaisesRegex(
                CohortPerformanceRoutingError, "differs from complete source replay"
            ):
                forged_plan.to_mapping()

            source = manifest.players[0].sources[0]
            fake_source = replace(
                source,
                bundle_id="chesscom-month-bundle-v2:" + "f" * 64,
            )
            fake_player = replace(manifest.players[0], sources=(fake_source,))
            fake_manifest = replace(manifest, players=(fake_player,))
            with self.assertRaises(CohortPerformanceRoutingError):
                build_cohort_performance_plan(fake_manifest)

            for fake_source in (
                replace(source, json_content_hash="0" * 64),
                replace(
                    source,
                    json_retrieved_at_utc="2025-02-01T00:00:01Z",
                ),
            ):
                with self.subTest(forgery=fake_source):
                    fake_player = replace(
                        manifest.players[0], sources=(fake_source,)
                    )
                    fake_manifest = replace(
                        manifest, players=(fake_player,)
                    )
                    with self.assertRaisesRegex(
                        CohortPerformanceRoutingError,
                        "metadata differs from the exact trusted inventory",
                    ):
                        build_cohort_performance_plan(fake_manifest)

    def test_dry_run_authenticates_frozen_manifest_without_engine_or_writes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            store = root / "subset.sqlite3"
            bundle_id = _subset_store(store)
            manifest = _manifest(root, ((USERNAME, store, bundle_id),))
            frozen = (root / "manifest.json").resolve()
            write_cohort_manifest(frozen, manifest)
            before = _tree_snapshot(root)
            with (
                patch(
                    "probability_lab.cohort_performance_routing.run_performance_batch",
                    side_effect=AssertionError("dry run called v1 writer"),
                ),
                patch(
                    "probability_lab.cohort_performance_routing.run_performance_source_batch",
                    side_effect=AssertionError("dry run called v2 writer"),
                ),
            ):
                result = execute_cohort_performance(
                    manifest,
                    frozen_manifest_path=frozen,
                    engine_factory=lambda _: (_ for _ in ()).throw(
                        AssertionError("dry run opened engine")
                    ),
                )
                mapping = result.to_mapping()
                with self.assertRaises(CohortPerformanceRoutingError):
                    replace(
                        result,
                        frozen_manifest_path=(root / "missing.json").resolve(),
                    ).to_mapping()
            after = _tree_snapshot(root)

        self.assertEqual(before, after)
        self.assertEqual("dry-run-read-only", result.mode)
        self.assertEqual([], mapping["executions"])
        self.assertEqual("not-requested", mapping["database_write_status"])
        self.assertFalse(mapping["engine_invocation_claimed"])
        self.assertFalse(mapping["writer_invocation_claimed"])

    def test_explicit_execution_uses_v1_and_v2_and_resumes_without_engine(self) -> None:
        for kind in ("legacy", "subset"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                store = root / f"{kind}.sqlite3"
                bundle_id = (
                    _legacy_store(store)
                    if kind == "legacy"
                    else _subset_store(store)
                )
                manifest = _manifest(root, ((USERNAME, store, bundle_id),))
                frozen = (root / "manifest.json").resolve()
                write_cohort_manifest(frozen, manifest)
                engine = _FakeEngine(manifest.engine.contract)
                result = execute_cohort_performance(
                    manifest,
                    frozen_manifest_path=frozen,
                    permissions=CohortPerformanceExecutionPermissions(
                        allow_engine_writes=True
                    ),
                    engine_factory=lambda _: nullcontext(engine),  # type: ignore[arg-type]
                    clock=lambda: RETRIEVED,
                )
                outcome = result.executions[0]
                self.assertEqual(
                    "verified-persisted-runs-after-explicit-request",
                    result.mode,
                )
                self.assertIsNotNone(outcome.run_id)
                assert outcome.run_id is not None
                self.assertEqual(1 if kind == "legacy" else 2, performance_run_version(outcome.run_id))
                self.assertEqual(0, result.plan.pending_game_count)
                mapping = result.to_mapping()
                self.assertEqual(
                    "persisted-runs-replayed-and-verified",
                    mapping["database_write_status"],
                )
                with self.assertRaises(CohortPerformanceRoutingError):
                    replace(
                        result,
                        executions=(
                            replace(
                                outcome,
                                analysed_game_count=0,
                                already_completed_count=(
                                    outcome.selected_game_count
                                ),
                            ),
                        ),
                    ).to_mapping()
                repeated = execute_cohort_performance(
                    manifest,
                    frozen_manifest_path=frozen,
                    permissions=CohortPerformanceExecutionPermissions(
                        allow_engine_writes=True
                    ),
                    engine_factory=lambda _: (_ for _ in ()).throw(
                        AssertionError("exact resume reopened engine")
                    ),
                    clock=lambda: RETRIEVED,
                )
                self.assertEqual(
                    "verified-no-pending-after-explicit-request",
                    repeated.mode,
                )
                self.assertEqual((), repeated.executions)


if __name__ == "__main__":
    unittest.main()
