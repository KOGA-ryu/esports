from __future__ import annotations

from dataclasses import fields, replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock

from probability_lab.canonical import canonical_json
from probability_lab.chesscom import ChessComCollector
from probability_lab.cohort import load_cohort_manifest, write_cohort_manifest
import probability_lab.chesscom_inventory as chesscom_inventory_module
import probability_lab.cohort_source_universe as universe_module
from probability_lab.cohort_source_universe import (
    BoardStructureChunkPlanError,
    CohortSourceChunkPlan,
    CohortSourceChunkPolicy,
    CohortPortablePartitionMember,
    DEFAULT_COHORT_SOURCE_CHUNK_POLICY,
    MAX_UNIVERSE_LINEAGES,
    PORTABLE_PARTITION_DECISION_VERSION,
    SOURCE_UNIVERSE_LINEAGE_VERSION,
    build_cohort_source_chunk_plan_from_file,
    estimate_chunk_canonical_bytes,
    render_cohort_source_chunk_plan_bytes,
    validate_cohort_source_chunk_plan_bytes,
)
from probability_lab.domain import parse_utc_text
from probability_lab.performance import (
    PerformanceEvidenceError,
    read_validated_performance_source_bundle,
)
from test_cohort import _manifest, _tree_snapshot
from test_performance_evidence import (
    MONTH_JSON,
    MONTH_PGN,
    USERNAME,
    _create_source_store,
)


_CUSTOM_START = (
    '[SetUp "1"]\n'
    '[FEN "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"]'
)


def _source_bodies(
    *,
    target_indexes: tuple[int, ...] = (0,),
    custom_start_second: bool = False,
    permute_outcome_and_ratings: bool = False,
    reverse_source_order: bool = False,
) -> tuple[bytes, bytes]:
    payload = json.loads(MONTH_JSON.read_text(encoding="utf-8"))
    pgn = MONTH_PGN.read_text(encoding="utf-8")

    for index in target_indexes:
        payload["games"][index]["time_class"] = "blitz"
        payload["games"][index]["time_control"] = "180"

    if custom_start_second:
        payload["games"][1]["pgn"] = payload["games"][1]["pgn"].replace(
            '[Round "2"]',
            f'[Round "2"]\n{_CUSTOM_START}',
            1,
        )
        pgn = pgn.replace(
            '[Round "2"]',
            f'[Round "2"]\n{_CUSTOM_START}',
            1,
        )

    if permute_outcome_and_ratings:
        game = payload["games"][0]
        game["white"]["rating"] += 333
        game["black"]["rating"] += 222
        game["white"]["result"] = "agreed"
        game["black"]["result"] = "agreed"
        game["pgn"] = game["pgn"].replace(
            '[Result "0-1"]',
            '[Result "1/2-1/2"]',
            1,
        ).replace("Qh4# 0-1", "Qh4# 1/2-1/2", 1)
        pgn = pgn.replace(
            '[Result "0-1"]',
            '[Result "1/2-1/2"]',
            1,
        ).replace("Qh4# 0-1", "Qh4# 1/2-1/2", 1)

    if reverse_source_order:
        # The monthly archive parser correctly refuses reordered games.  Vary
        # only irrelevant JSON object-key order/whitespace while preserving
        # the source-mandated chronological array order.
        json_body = json.dumps(payload, sort_keys=False, indent=1).encode("utf-8")
    else:
        json_body = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    return json_body, pgn.encode("utf-8")


def _prepare_manifest(
    root: Path,
    *,
    target_indexes: tuple[int, ...] = (0,),
    custom_start_second: bool = False,
    permute_outcome_and_ratings: bool = False,
    reverse_source_order: bool = False,
) -> Path:
    store = (root / "source.sqlite3").resolve()
    json_body, pgn_body = _source_bodies(
        target_indexes=target_indexes,
        custom_start_second=custom_start_second,
        permute_outcome_and_ratings=permute_outcome_and_ratings,
        reverse_source_order=reverse_source_order,
    )
    _create_source_store(store, json_body=json_body, pgn_body=pgn_body)
    manifest = _manifest(root, store)
    manifest_path = (root / "cohort.json").resolve()
    write_cohort_manifest(manifest_path, manifest)
    return manifest_path


def _partition_projection(value: CohortSourceChunkPlan) -> tuple[object, ...]:
    return (
        value.partition_decision._content_mapping(),
        tuple(chunk.member_source_game_ids for chunk in value.chunks),
    )


class _SpoofStr(str):
    """A string subclass that lies about equality in both directions."""

    def __eq__(self, other: object) -> bool:
        return True

    def __ne__(self, other: object) -> bool:
        return False

    __hash__ = str.__hash__


class _EvilBytes(bytes):
    """Garbage bytes that pretend to decode and compare as trusted bytes."""

    def __new__(cls, decoded_text: str) -> _EvilBytes:
        value = super().__new__(cls, b"underlying-garbage")
        value._decoded_text = decoded_text
        return value

    def decode(self, *args: object, **kwargs: object) -> str:
        return self._decoded_text

    def __ne__(self, other: object) -> bool:
        return False


def _unchecked_dataclass_copy(value: object, **changes: object) -> object:
    output = object.__new__(type(value))
    for item in fields(type(value)):
        object.__setattr__(
            output,
            item.name,
            changes.get(item.name, getattr(value, item.name)),
        )
    return output


def _recursive_public_strings(value: object) -> tuple[str, ...]:
    """Collect every scalar text value/key from a canonical public mapping."""

    if type(value) is str:
        return (value,)
    if type(value) is list or type(value) is tuple:
        return tuple(
            item
            for member in value
            for item in _recursive_public_strings(member)
        )
    if type(value) is dict:
        return tuple(
            item
            for key, member in value.items()
            for item in (
                *_recursive_public_strings(key),
                *_recursive_public_strings(member),
            )
        )
    return ()


def _structurally_consistent_source_fact_forgery(
    plan: CohortSourceChunkPlan,
) -> CohortSourceChunkPlan:
    """Alter one neutral source fact while preserving every structural receipt."""

    original_game = plan.source_universe.games[0]
    replacement_hash = "0" * 64
    if original_game.source_facts_sha256 == replacement_hash:
        replacement_hash = "1" * 64
    altered_game = replace(
        original_game,
        source_facts_sha256=replacement_hash,
    )
    altered_games = (altered_game, *plan.source_universe.games[1:])
    altered_universe = replace(plan.source_universe, games=altered_games)
    altered_by_source = {
        item.source_game_id: item for item in altered_universe.games
    }
    previous_chunk_receipt_id: str | None = None
    altered_chunks = []
    for chunk in plan.chunks:
        altered_chunk = replace(
            chunk,
            source_universe_id=altered_universe.source_universe_id,
            reference_history_universe_id=altered_universe.source_universe_id,
            member_universe_game_ids=tuple(
                altered_by_source[source_game_id].universe_game_id
                for source_game_id in chunk.member_source_game_ids
            ),
            previous_chunk_receipt_id=previous_chunk_receipt_id,
        )
        altered_chunks.append(altered_chunk)
        previous_chunk_receipt_id = altered_chunk.chunk_receipt_id
    return replace(
        plan,
        source_universe=altered_universe,
        chunks=tuple(altered_chunks),
    )


class CohortSourceUniverseContractTests(unittest.TestCase):
    def test_utc_fields_refuse_nonzero_offsets_at_construction(self) -> None:
        with self.assertRaisesRegex(BoardStructureChunkPlanError, "must use UTC"):
            CohortPortablePartitionMember(
                source_game_id=f"chesscom-game-v1:{'0' * 64}",
                event_start_utc=datetime(
                    2025,
                    1,
                    1,
                    tzinfo=timezone(timedelta(hours=1)),
                ),
                source_replay_status="replayable",
                target_status="target",
                reason_code=None,
            )

    def test_policy_estimator_and_only_game_cap_are_content_addressed(self) -> None:
        policy = DEFAULT_COHORT_SOURCE_CHUNK_POLICY
        self.assertEqual((400, 800, 400, 280_000, 280_400), (
            policy.max_chunk_bundles,
            policy.max_chunk_lineages,
            policy.max_chunk_games,
            policy.max_chunk_plies,
            policy.max_chunk_positions,
        ))
        expected = (
            policy.estimator_base_bytes
            + 2 * policy.estimator_bytes_per_bundle
            + 3 * policy.estimator_bytes_per_lineage
            + 4 * policy.estimator_bytes_per_game
            + 20 * policy.estimator_bytes_per_position
        )
        self.assertEqual(
            expected,
            estimate_chunk_canonical_bytes(
                policy,
                bundle_count=2,
                lineage_count=3,
                game_count=4,
                position_count=20,
            ),
        )

        one_game = replace(policy, max_chunk_games=1)
        self.assertNotEqual(policy.policy_id, one_game.policy_id)
        self.assertEqual(1, one_game.max_chunk_games)
        for invalid in (0, 401):
            with self.subTest(invalid=invalid), self.assertRaises(
                BoardStructureChunkPlanError
            ):
                replace(policy, max_chunk_games=invalid)
        with self.assertRaises(BoardStructureChunkPlanError):
            replace(policy, max_chunk_lineages=799)

    def test_bundle_overlap_count_uses_exact_replayable_pair_bound(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            manifest_path = _prepare_manifest(Path(temporary).resolve())
            plan = build_cohort_source_chunk_plan_from_file(manifest_path)
        bundle = plan.source_universe.bundles[0]
        game_count = 142
        maximum_pairs = game_count * (game_count - 1) // 2
        expanded = replace(
            bundle,
            manifest_declared_game_lineage_count=game_count,
            admitted_standard_game_lineage_count=game_count,
            replayable_game_lineage_count=game_count,
            json_raw_game_count=game_count,
            pgn_raw_game_count=game_count,
            chronology_overlap_pair_count=maximum_pairs,
        )
        self.assertEqual(10_011, expanded.chronology_overlap_pair_count)
        with self.assertRaisesRegex(
            BoardStructureChunkPlanError,
            "chronology_overlap_pair_count",
        ):
            replace(expanded, chronology_overlap_pair_count=maximum_pairs + 1)
        with self.assertRaisesRegex(
            BoardStructureChunkPlanError,
            "chronology_overlap_pair_count",
        ):
            replace(
                expanded,
                replayable_game_lineage_count=1,
                adapter_excluded_game_lineage_count=game_count - 1,
                chronology_overlap_pair_count=1,
            )

    def test_single_whole_game_over_lineage_cap_is_refused_not_split(self) -> None:
        policy = DEFAULT_COHORT_SOURCE_CHUNK_POLICY
        lineage_ids = tuple(
            f"{SOURCE_UNIVERSE_LINEAGE_VERSION}:{index:064x}"
            for index in range(policy.max_chunk_lineages + 1)
        )
        source_game = SimpleNamespace(
            supporting_bundle_receipt_ids=("bundle",),
            lineage_receipt_ids=lineage_ids,
            ply_count=4,
            position_count=5,
            ordering_key=(datetime(2025, 1, 1, tzinfo=timezone.utc), "game"),
        )
        self.assertFalse(
            universe_module._members_fit_chunk((source_game,), policy=policy)
        )
        with self.assertRaisesRegex(
            BoardStructureChunkPlanError,
            "exceeds a frozen bound",
        ):
            universe_module._make_chunk(
                (source_game,),
                source_universe_id="unused",
                partition_decision_id="unused",
                policy=policy,
                chunk_index=0,
                previous_chunk_receipt_id=None,
            )

    def test_declared_universe_oversize_fails_before_any_source_read(self) -> None:
        source = SimpleNamespace(game_count=MAX_UNIVERSE_LINEAGES + 1)
        manifest = SimpleNamespace(
            players=(
                SimpleNamespace(
                    username=USERNAME,
                    store_path=Path("/unused"),
                    sources=(source,),
                ),
            ),
        )
        with (
            mock.patch.object(
                universe_module,
                "_read_source_bundle_once",
            ) as replay,
            self.assertRaisesRegex(
                BoardStructureChunkPlanError,
                "source lineages exceed universe policy; input was not truncated",
            ),
        ):
            universe_module._load_source_universe(
                manifest,
                policy=DEFAULT_COHORT_SOURCE_CHUNK_POLICY,
            )
        replay.assert_not_called()

    def test_fixed_ordinal_group_refuses_other_cap_instead_of_repacking(self) -> None:
        policy = replace(
            DEFAULT_COHORT_SOURCE_CHUNK_POLICY,
            max_chunk_games=2,
        )
        start = datetime(2025, 1, 1, tzinfo=timezone.utc)

        def game(
            digit: str,
            *,
            offset: int,
            lineage_start: int,
        ) -> SimpleNamespace:
            source_game_id = "chesscom-game-v1:" + digit * 64
            return SimpleNamespace(
                source_game_id=source_game_id,
                event_start_utc=start.replace(day=1 + offset),
                source_replay_status="replayable",
                board_structure_population_status="admitted",
                reason_code=None,
                ordering_key=(start.replace(day=1 + offset), source_game_id),
                supporting_bundle_receipt_ids=("bundle",),
                lineage_receipt_ids=tuple(
                    f"{SOURCE_UNIVERSE_LINEAGE_VERSION}:{index:064x}"
                    for index in range(lineage_start, lineage_start + 401)
                ),
                ply_count=4,
                position_count=5,
                universe_game_id=(
                    universe_module.SOURCE_UNIVERSE_GAME_VERSION
                    + ":"
                    + digit * 64
                ),
            )

        first = game("a", offset=0, lineage_start=0)
        second = game("b", offset=1, lineage_start=401)
        self.assertTrue(
            universe_module._members_fit_chunk((first,), policy=policy)
        )
        self.assertTrue(
            universe_module._members_fit_chunk((second,), policy=policy)
        )
        self.assertFalse(
            universe_module._members_fit_chunk((first, second), policy=policy)
        )
        source_universe = SimpleNamespace(
            games=(first, second),
            source_universe_id=(
                universe_module.SOURCE_UNIVERSE_RECEIPT_VERSION
                + ":"
                + "c" * 64
            ),
        )
        with self.assertRaisesRegex(
            BoardStructureChunkPlanError,
            "smaller content-addressed max_chunk_games policy is required",
        ):
            universe_module._partition_source_universe(
                source_universe,
                policy=policy,
            )


class CohortSourceUniverseIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls._temporary.name).resolve()
        cls.base_root = (cls.root / "base").resolve()
        cls.permuted_root = (cls.root / "permuted").resolve()
        cls.reordered_root = (cls.root / "reordered").resolve()
        cls.two_target_root = (cls.root / "two-target").resolve()
        cls.adapter_root = (cls.root / "adapter").resolve()
        for root in (
            cls.base_root,
            cls.permuted_root,
            cls.reordered_root,
            cls.two_target_root,
            cls.adapter_root,
        ):
            root.mkdir()

        cls.base_manifest = _prepare_manifest(cls.base_root)
        cls.permuted_manifest = _prepare_manifest(
            cls.permuted_root,
            permute_outcome_and_ratings=True,
        )
        cls.reordered_manifest = _prepare_manifest(
            cls.reordered_root,
            reverse_source_order=True,
        )
        cls.two_target_manifest = _prepare_manifest(
            cls.two_target_root,
            target_indexes=(0, 1),
        )
        cls.adapter_manifest = _prepare_manifest(
            cls.adapter_root,
            custom_start_second=True,
        )

        cls.before = _tree_snapshot(cls.base_root)
        with (
            mock.patch.object(
                ChessComCollector,
                "collect",
                side_effect=AssertionError("source planner attempted acquisition"),
            ) as acquisition,
            mock.patch(
                "probability_lab.performance_evidence.run_performance_batch",
                side_effect=AssertionError("source planner attempted engine evidence"),
            ) as performance,
            mock.patch(
                "probability_lab.cohort.execute_cohort",
                side_effect=AssertionError("source planner attempted cohort writes"),
            ) as cohort,
            mock.patch(
                "subprocess.Popen",
                side_effect=AssertionError("source planner attempted a process"),
            ) as process,
        ):
            cls.base = build_cohort_source_chunk_plan_from_file(cls.base_manifest)
            cls.after_build = _tree_snapshot(cls.base_root)
            cls.mapping = cls.base.to_mapping()
            cls.after_mapping = _tree_snapshot(cls.base_root)
            cls.raw = render_cohort_source_chunk_plan_bytes(cls.base)
            cls.after_render = _tree_snapshot(cls.base_root)
            cls.replayed = validate_cohort_source_chunk_plan_bytes(
                cls.raw,
                manifest_path=cls.base_manifest,
            )
            cls.after_validate = _tree_snapshot(cls.base_root)
            acquisition.assert_not_called()
            performance.assert_not_called()
            cohort.assert_not_called()
            process.assert_not_called()

        cls.permuted = build_cohort_source_chunk_plan_from_file(
            cls.permuted_manifest
        )
        cls.reordered = build_cohort_source_chunk_plan_from_file(
            cls.reordered_manifest
        )
        cls.two_target = build_cohort_source_chunk_plan_from_file(
            cls.two_target_manifest,
            policy=replace(
                DEFAULT_COHORT_SOURCE_CHUNK_POLICY,
                max_chunk_games=1,
            ),
        )
        cls.adapter = build_cohort_source_chunk_plan_from_file(
            cls.adapter_manifest
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temporary.cleanup()

    def test_full_universe_decomposes_exhaustively_but_chunks_are_target_only(self) -> None:
        coverage = self.base.source_universe.coverage
        self.assertEqual((2, 2, 0, 1, 1, 2, 1, 1), (
            coverage.unique_game_count,
            coverage.replayable_game_count,
            coverage.adapter_excluded_game_count,
            coverage.board_population_admitted_game_count,
            coverage.board_population_excluded_game_count,
            coverage.admitted_standard_game_lineage_count,
            coverage.board_population_admitted_game_lineage_count,
            coverage.board_population_excluded_game_lineage_count,
        ))
        statuses = tuple(
            (
                game.source_replay_status,
                game.board_structure_population_status,
                game.reason_code,
            )
            for game in self.base.source_universe.games
        )
        self.assertEqual(
            (
                ("replayable", "admitted", None),
                (
                    "replayable",
                    "population_excluded",
                    "time_class_not_blitz",
                ),
            ),
            statuses,
        )
        self.assertEqual(
            (("target", None), ("non_target", "time_class_not_blitz")),
            tuple(
                (member.target_status, member.reason_code)
                for member in self.base.partition_decision.members
            ),
        )

        target = {
            game.source_game_id
            for game in self.base.source_universe.games
            if game.board_structure_population_status == "admitted"
        }
        non_target = {
            game.source_game_id
            for game in self.base.source_universe.games
            if game.board_structure_population_status == "population_excluded"
        }
        adapter = {
            game.source_game_id
            for game in self.base.source_universe.games
            if game.board_structure_population_status == "adapter_excluded"
        }
        chunk_union = {
            source_game_id
            for chunk in self.base.chunks
            for source_game_id in chunk.member_source_game_ids
        }
        self.assertEqual(target, chunk_union)
        self.assertFalse(target & non_target or target & adapter or non_target & adapter)
        self.assertEqual(
            target | non_target | adapter,
            {game.source_game_id for game in self.base.source_universe.games},
        )
        for chunk in self.base.chunks:
            self.assertEqual(chunk.source_universe_id, chunk.reference_history_universe_id)
            self.assertFalse(chunk.chunk_membership_may_define_reference_history)
            self.assertEqual(0, chunk.adapter_excluded_game_count)
            self.assertEqual(0, chunk.board_population_excluded_game_count)

        source_text = canonical_json(self.mapping["source_universe"])
        decision_text = canonical_json(self.mapping["partition_decision"])
        self.assertNotIn('"result"', source_text)
        self.assertNotIn("postgame_rating", source_text)
        self.assertNotIn('"result"', decision_text)
        self.assertNotIn("rating", decision_text)

    def test_fixed_ordinal_chunks_are_disjoint_chronological_and_exactly_bounded(self) -> None:
        plan = self.two_target
        self.assertEqual(1, plan.policy.max_chunk_games)
        self.assertEqual(2, len(plan.chunks))
        target_ids = tuple(
            member.source_game_id
            for member in plan.partition_decision.members
            if member.target_status == "target"
        )
        self.assertEqual(
            tuple((source_game_id,) for source_game_id in target_ids),
            plan.partition_decision.target_chunk_source_game_ids,
        )
        self.assertEqual(
            plan.partition_decision.target_chunk_source_game_ids,
            tuple(chunk.member_source_game_ids for chunk in plan.chunks),
        )
        self.assertIsNone(plan.chunks[0].previous_chunk_receipt_id)
        self.assertEqual(
            plan.chunks[0].chunk_receipt_id,
            plan.chunks[1].previous_chunk_receipt_id,
        )
        self.assertLess(
            (plan.chunks[0].last_event_start_utc, plan.chunks[0].last_source_game_id),
            (plan.chunks[1].first_event_start_utc, plan.chunks[1].first_source_game_id),
        )
        seen: set[str] = set()
        for chunk in plan.chunks:
            self.assertFalse(seen.intersection(chunk.member_source_game_ids))
            seen.update(chunk.member_source_game_ids)
            self.assertEqual(1, chunk.game_count)
            self.assertEqual(
                estimate_chunk_canonical_bytes(
                    plan.policy,
                    bundle_count=chunk.bundle_count,
                    lineage_count=chunk.lineage_count,
                    game_count=chunk.game_count,
                    position_count=chunk.position_count,
                ),
                chunk.estimated_canonical_bytes,
            )
            self.assertLessEqual(
                chunk.estimated_canonical_bytes,
                plan.policy.max_chunk_estimated_canonical_bytes,
            )

    def test_outcome_rating_and_raw_input_order_do_not_change_portable_assignment(self) -> None:
        baseline = self.base.partition_decision
        permuted = self.permuted.partition_decision
        reordered = self.reordered.partition_decision
        self.assertEqual(
            baseline.partition_decision_id,
            permuted.partition_decision_id,
        )
        self.assertEqual(
            baseline.partition_decision_id,
            reordered.partition_decision_id,
        )
        self.assertEqual(
            _partition_projection(self.base),
            _partition_projection(self.permuted),
        )
        self.assertEqual(
            _partition_projection(self.base),
            _partition_projection(self.reordered),
        )
        self.assertTrue(
            baseline.partition_decision_id.startswith(
                PORTABLE_PARTITION_DECISION_VERSION + ":"
            )
        )
        self.assertNotEqual(
            self.base.source_universe.source_universe_id,
            self.permuted.source_universe.source_universe_id,
        )
        self.assertNotEqual(self.mapping["plan_id"], self.permuted.to_mapping()["plan_id"])
        self.assertNotEqual(
            self.base.source_universe.source_universe_id,
            self.reordered.source_universe.source_universe_id,
        )

    def test_adapter_exclusion_is_typed_zero_and_retained_only_in_full_universe(self) -> None:
        coverage = self.adapter.source_universe.coverage
        self.assertEqual((2, 1, 1, 1, 0, 1, 0, 1), (
            coverage.unique_game_count,
            coverage.replayable_game_count,
            coverage.adapter_excluded_game_count,
            coverage.board_population_admitted_game_count,
            coverage.board_population_excluded_game_count,
            coverage.board_population_admitted_game_lineage_count,
            coverage.board_population_excluded_game_lineage_count,
            coverage.adapter_excluded_game_lineage_count,
        ))
        excluded = next(
            game
            for game in self.adapter.source_universe.games
            if game.source_replay_status == "adapter_excluded"
        )
        self.assertEqual(
            (
                "adapter_excluded",
                "unsupported_nonstandard_start_position",
                0,
                0,
                None,
                None,
                None,
            ),
            (
                excluded.board_structure_population_status,
                excluded.reason_code,
                excluded.ply_count,
                excluded.position_count,
                excluded.white_player_id,
                excluded.black_player_id,
                excluded.uci_mainline_sha256,
            ),
        )
        self.assertEqual(1, len(excluded.lineage_receipt_ids))
        self.assertEqual(
            "adapter_excluded",
            next(
                item
                for item in self.adapter.partition_decision.members
                if item.source_game_id == excluded.source_game_id
            ).target_status,
        )
        self.assertNotIn(
            excluded.source_game_id,
            {
                source_game_id
                for chunk in self.adapter.chunks
                for source_game_id in chunk.member_source_game_ids
            },
        )

    def test_manifest_bundle_provenance_and_all_lineages_are_exactly_conserved(self) -> None:
        manifest = load_cohort_manifest(self.base_manifest)
        source = manifest.players[0].sources[0]
        bundle = self.base.source_universe.bundles[0]
        self.assertEqual((
            manifest.players[0].username,
            source.bundle_id,
            source.json_acquisition_id,
            source.pgn_acquisition_id,
            source.json_content_hash,
            source.pgn_content_hash,
            parse_utc_text(source.json_retrieved_at_utc, "JSON retrieval"),
            parse_utc_text(source.pgn_retrieved_at_utc, "PGN retrieval"),
            source.game_count,
        ), (
            bundle.cohort_player_id,
            bundle.source_bundle_id,
            bundle.json_acquisition_id,
            bundle.pgn_acquisition_id,
            bundle.json_content_sha256,
            bundle.pgn_content_sha256,
            bundle.json_retrieved_at_utc,
            bundle.pgn_retrieved_at_utc,
            bundle.manifest_declared_game_lineage_count,
        ))
        universe = self.base.source_universe
        self.assertEqual(
            set(lineage.lineage_receipt_id for lineage in universe.lineages),
            {
                lineage_id
                for game in universe.games
                for lineage_id in game.lineage_receipt_ids
            },
        )
        self.assertEqual(
            universe.coverage.admitted_standard_game_lineage_count,
            sum(bundle.admitted_standard_game_lineage_count for bundle in universe.bundles),
        )
        self.assertEqual(
            universe.coverage.admitted_standard_game_lineage_count,
            universe.coverage.board_population_admitted_game_lineage_count
            + universe.coverage.board_population_excluded_game_lineage_count
            + universe.coverage.adapter_excluded_game_lineage_count,
        )
        for chunk in self.base.chunks:
            expected_bundles = {
                bundle_id
                for game in universe.games
                if game.source_game_id in chunk.member_source_game_ids
                for bundle_id in game.supporting_bundle_receipt_ids
            }
            self.assertEqual(
                expected_bundles,
                set(chunk.supporting_bundle_receipt_ids),
            )

    def test_read_only_build_render_validate_and_relocation_are_path_neutral(self) -> None:
        for snapshot in (
            self.after_build,
            self.after_mapping,
            self.after_render,
            self.after_validate,
        ):
            self.assertEqual(self.before, snapshot)
        self.assertFalse(tuple(self.base_root.rglob("*-wal")))
        self.assertFalse(tuple(self.base_root.rglob("*-shm")))
        self.assertFalse(tuple(self.base_root.rglob("*-journal")))
        self.assertNotIn(str(self.root), self.raw.decode("utf-8"))
        self.assertEqual(
            self.base._unchecked_content_mapping(),
            self.replayed._unchecked_content_mapping(),
        )
        claim = self.mapping["claim_boundary"]
        self.assertEqual((0, 0, 0, 0), (
            claim["network_requests"],
            claim["engine_processes_started"],
            claim["engine_evaluations_read"],
            claim["database_writes"],
        ))
        self.assertFalse(claim["chunks_define_temporal_reference_history"])
        self.assertFalse(
            claim["estimated_canonical_bytes_proves_eventual_board_artifact_size"]
        )
        self.assertTrue(claim["no_reduced_or_synthetic_cohort_manifest_constructed"])

        manifest = load_cohort_manifest(self.base_manifest)
        relocated_root = (self.base_root / "relocated").resolve()
        relocated_root.mkdir()
        original_store = manifest.players[0].store_path
        relocated_store = (relocated_root / original_store.name).resolve()
        shutil.copy2(original_store, relocated_store)
        shutil.copytree(
            original_store.parent / f"{original_store.name}.evidence",
            relocated_store.parent / f"{relocated_store.name}.evidence",
        )
        relocated_manifest = replace(
            manifest,
            resolved_source_id="chess-cohort-resolved-sources-v1:" + "d" * 64,
            output_directory=relocated_root,
            players=(
                replace(manifest.players[0], store_path=relocated_store),
            ),
        )
        relocated_path = (relocated_root / "cohort.json").resolve()
        write_cohort_manifest(relocated_path, relocated_manifest)
        relocated = build_cohort_source_chunk_plan_from_file(relocated_path)
        self.assertEqual(
            self.base._unchecked_content_mapping(),
            relocated._unchecked_content_mapping(),
        )
        self.assertEqual(
            self.raw,
            render_cohort_source_chunk_plan_bytes(relocated),
        )

    def test_public_mapping_recursively_excludes_private_runtime_locators(self) -> None:
        manifest = load_cohort_manifest(self.base_manifest)
        public_strings = _recursive_public_strings(self.mapping)
        private_locators = (
            str(self.base_manifest),
            str(manifest.players[0].store_path),
            str(manifest.output_directory),
            manifest.manifest_id,
            manifest.resolved_source_id,
        )
        for locator in private_locators:
            with self.subTest(locator=locator):
                self.assertFalse(
                    any(locator in value for value in public_strings),
                    "canonical public plan leaked private runtime authority",
                )

    def test_same_replay_inventory_receipt_and_binding_fail_closed(self) -> None:
        manifest = load_cohort_manifest(self.base_manifest)
        player = manifest.players[0]
        source = manifest.players[0].sources[0]
        replayed, inventory_receipt = (
            universe_module._read_validated_performance_source_bundle_with_inventory_receipt(
                player.store_path,
                username=player.username,
                acquisition_id=None,
                source_selector=universe_module.PerformanceSourceSelector(
                    bundle_id=source.bundle_id
                ),
            )
        )
        altered = replace(inventory_receipt, json_content_hash="0" * 64)
        with (
            mock.patch.object(
                universe_module,
                "_read_validated_performance_source_bundle_with_inventory_receipt",
                return_value=(replayed, altered),
            ),
            self.assertRaisesRegex(
                BoardStructureChunkPlanError,
                "same-replay inventory receipt and trusted source metadata disagree",
            ),
        ):
            build_cohort_source_chunk_plan_from_file(self.base_manifest)

        with (
            mock.patch.object(
                universe_module,
                "_read_validated_performance_source_bundle_with_inventory_receipt",
                side_effect=PerformanceEvidenceError("injected replay failure"),
            ),
            self.assertRaisesRegex(
                BoardStructureChunkPlanError,
                "exact paired source replay failed",
            ),
        ):
            build_cohort_source_chunk_plan_from_file(self.base_manifest)

        generation = universe_module._performance_source_database_generation(
            player.store_path
        )
        changed_generation = (*generation[:-1], generation[-1] + 1)
        with (
            mock.patch.object(
                universe_module,
                "_performance_source_database_generation",
                side_effect=(generation, changed_generation),
            ),
            self.assertRaisesRegex(
                BoardStructureChunkPlanError,
                "source database changed during complete bundle replay",
            ),
        ):
            build_cohort_source_chunk_plan_from_file(self.base_manifest)

    def test_each_selected_bundle_performs_one_complete_raw_inventory_replay(self) -> None:
        manifest = load_cohort_manifest(self.base_manifest)
        expected_sources = sum(len(player.sources) for player in manifest.players)
        with (
            mock.patch.object(
                universe_module,
                "_read_validated_performance_source_bundle_with_inventory_receipt",
                wraps=(
                    universe_module._read_validated_performance_source_bundle_with_inventory_receipt
                ),
            ) as source_replay,
            mock.patch.object(
                chesscom_inventory_module,
                "read_trusted_chesscom_bundle_inventory",
                wraps=chesscom_inventory_module.read_trusted_chesscom_bundle_inventory,
            ) as raw_inventory_replay,
        ):
            plan = build_cohort_source_chunk_plan_from_file(self.base_manifest)
        self.assertEqual(expected_sources, len(plan.source_universe.bundles))
        self.assertEqual(expected_sources, source_replay.call_count)
        self.assertEqual(expected_sources, raw_inventory_replay.call_count)

    def test_quarantined_source_rows_are_refused_not_absorbed_into_universe(self) -> None:
        manifest = load_cohort_manifest(self.base_manifest)
        player = manifest.players[0]
        source = player.sources[0]
        replayed = read_validated_performance_source_bundle(
            player.store_path,
            username=player.username,
            bundle_id=source.bundle_id,
        )
        trusted = chesscom_inventory_module.read_trusted_chesscom_bundle_inventory(
            player.store_path,
            username=player.username,
            year=source.year,
            month=source.month,
        ).bundles[0]
        bundle_values = {
            item.name: getattr(replayed, item.name)
            for item in fields(type(replayed))
        }
        trusted_values = {
            item.name: getattr(trusted, item.name)
            for item in fields(type(trusted))
        }
        quarantined_counts = {
            "json_raw_game_count": replayed.admitted_standard_game_count + 1,
            "pgn_raw_game_count": replayed.admitted_standard_game_count + 1,
            "json_quarantined_game_count": 1,
            "pgn_quarantined_game_count": 1,
            "quarantined_source_game_count": 1,
        }
        quarantined_bundle = SimpleNamespace(
            **{**bundle_values, **quarantined_counts}
        )
        quarantined_trusted = SimpleNamespace(
            **{**trusted_values, **quarantined_counts}
        )
        with self.assertRaisesRegex(
            BoardStructureChunkPlanError,
            "source bundle contains quarantined games",
        ):
            universe_module._verify_and_project_bundle(
                source,
                quarantined_bundle,
                quarantined_trusted,
                player_id=player.username,
            )

    def test_duplicate_game_retains_lineages_and_any_fact_conflict_is_fatal(self) -> None:
        manifest = load_cohort_manifest(self.base_manifest)
        source = replace(manifest.players[0].sources[0], game_count=1)
        replayed = read_validated_performance_source_bundle(
            manifest.players[0].store_path,
            username=USERNAME,
            bundle_id=source.bundle_id,
        )
        game = next(
            item for item in replayed.games if item.time_control == "180"
        )
        one_bundle = replace(
            replayed,
            admitted_standard_game_count=1,
            json_raw_game_count=1,
            pgn_raw_game_count=1,
            chronology_overlap_pair_count=0,
            exclusions=(),
            games=(game,),
        )
        opponent = game.black_username
        reciprocal_game = replace(
            game,
            username=opponent,
            player_color="black",
        )
        reciprocal_bundle = replace(
            one_bundle,
            username=opponent,
            games=(reciprocal_game,),
        )
        base_receipt = replace(
            self.base.source_universe.bundles[0],
            manifest_declared_game_lineage_count=1,
            admitted_standard_game_lineage_count=1,
            replayable_game_lineage_count=1,
            adapter_excluded_game_lineage_count=0,
            json_raw_game_count=1,
            pgn_raw_game_count=1,
            chronology_overlap_pair_count=0,
        )
        fake_manifest = SimpleNamespace(
            cohort_key=manifest.cohort_key,
            players=(
                SimpleNamespace(
                    username=USERNAME,
                    store_path=Path("/unused-a"),
                    sources=(source,),
                ),
                SimpleNamespace(
                    username=opponent,
                    store_path=Path("/unused-b"),
                    sources=(source,),
                ),
            ),
        )

        def reader(_path, *, username, bundle_id):
            self.assertEqual(source.bundle_id, bundle_id)
            selected = one_bundle if username == USERNAME else reciprocal_bundle
            return selected, SimpleNamespace()

        def projector(_source, _bundle, _trusted, *, player_id):
            return replace(base_receipt, cohort_player_id=player_id)

        with (
            mock.patch.object(
                universe_module,
                "_read_source_bundle_once",
                side_effect=reader,
            ),
            mock.patch.object(
                universe_module,
                "_verify_and_project_bundle",
                side_effect=projector,
            ),
        ):
            universe = universe_module._load_source_universe(
                fake_manifest,
                policy=DEFAULT_COHORT_SOURCE_CHUNK_POLICY,
            )
        self.assertEqual((1, 2, 2, 0, 1), (
            universe.coverage.unique_game_count,
            universe.coverage.admitted_standard_game_lineage_count,
            universe.coverage.board_population_admitted_game_lineage_count,
            universe.coverage.board_population_excluded_game_lineage_count,
            universe.coverage.duplicate_game_lineage_count,
        ))
        self.assertEqual(2, len(universe.games[0].lineage_receipt_ids))
        self.assertEqual(2, len(universe.games[0].supporting_bundle_receipt_ids))

        for changed in (
            replace(reciprocal_game, result="1/2-1/2"),
            replace(
                reciprocal_game,
                black_rating_postgame_observed=(
                    reciprocal_game.black_rating_postgame_observed + 1
                ),
            ),
            replace(reciprocal_game, time_control="300"),
        ):
            conflicting_bundle = replace(
                reciprocal_bundle,
                games=(changed,),
            )

            def conflicting_reader(_path, *, username, bundle_id):
                selected = (
                    one_bundle if username == USERNAME else conflicting_bundle
                )
                return selected, SimpleNamespace()

            with (
                self.subTest(changed=changed),
                mock.patch.object(
                    universe_module,
                    "_read_source_bundle_once",
                    side_effect=conflicting_reader,
                ),
                mock.patch.object(
                    universe_module,
                    "_verify_and_project_bundle",
                    side_effect=projector,
                ),
                self.assertRaisesRegex(
                    BoardStructureChunkPlanError,
                    "duplicate replayable game facts disagree",
                ),
            ):
                universe_module._load_source_universe(
                    fake_manifest,
                    policy=DEFAULT_COHORT_SOURCE_CHUNK_POLICY,
                )

    def test_forged_objects_and_reference_history_substitution_fail_closed(self) -> None:
        with self.assertRaisesRegex(
            BoardStructureChunkPlanError,
            "reference history is not the full universe",
        ):
            replace(
                self.base.chunks[0],
                reference_history_universe_id=self.base.chunks[0].chunk_receipt_id,
            )

        missing = replace(
            self.base,
            manifest_path=(self.base_root / "missing.json").resolve(),
        )
        with self.assertRaises(BoardStructureChunkPlanError):
            _ = missing.plan_id
        with self.assertRaises(BoardStructureChunkPlanError):
            missing.to_mapping()
        with self.assertRaises(BoardStructureChunkPlanError):
            render_cohort_source_chunk_plan_bytes(missing)

        bypass = object.__new__(CohortSourceChunkPlan)
        for item in fields(CohortSourceChunkPlan):
            object.__setattr__(bypass, item.name, getattr(self.base, item.name))
        object.__setattr__(
            bypass,
            "manifest_path",
            (self.base_root / "also-missing.json").resolve(),
        )
        with self.assertRaises(BoardStructureChunkPlanError):
            _ = bypass.plan_id

    def test_real_manifest_nested_fact_forgery_replays_before_public_claims(self) -> None:
        forged = _structurally_consistent_source_fact_forgery(self.two_target)
        self.assertEqual(self.two_target.manifest_path, forged.manifest_path)
        self.assertNotEqual(
            self.two_target._unchecked_content_mapping(),
            forged._unchecked_content_mapping(),
        )
        with mock.patch.object(
            universe_module,
            "_build_board_structure_source_chunk_plan_from_file",
            wraps=universe_module._build_board_structure_source_chunk_plan_from_file,
        ) as replay:
            for claim in (
                lambda: forged.plan_id,
                forged.to_mapping,
                lambda: render_cohort_source_chunk_plan_bytes(forged),
            ):
                with self.assertRaisesRegex(
                    BoardStructureChunkPlanError,
                    "differs from complete fresh replay",
                ):
                    claim()
        self.assertEqual(3, replay.call_count)

    def test_spoofed_fixed_policy_text_cannot_build_or_render_a_plan(self) -> None:
        spoofed_policy = _unchecked_dataclass_copy(
            DEFAULT_COHORT_SOURCE_CHUNK_POLICY,
            population_rules=_SpoofStr("future"),
        )
        with (
            mock.patch.object(universe_module, "load_cohort_manifest") as load,
            self.assertRaises(BoardStructureChunkPlanError),
        ):
            build_cohort_source_chunk_plan_from_file(
                self.base_manifest,
                policy=spoofed_policy,
            )
        load.assert_not_called()

        spoofed_plan = _unchecked_dataclass_copy(
            self.base,
            policy=spoofed_policy,
        )
        with self.assertRaises(BoardStructureChunkPlanError):
            render_cohort_source_chunk_plan_bytes(spoofed_plan)

    def test_hostile_bytes_and_oversize_refuse_before_source_replay(self) -> None:
        evil = _EvilBytes(self.raw.decode("utf-8"))
        with mock.patch.object(
            universe_module,
            "_build_board_structure_source_chunk_plan_from_file",
            side_effect=AssertionError("hostile bytes started source replay"),
        ) as rebuild:
            with self.assertRaises(BoardStructureChunkPlanError):
                validate_cohort_source_chunk_plan_bytes(
                    evil,
                    manifest_path=self.base_manifest,
                )
            oversized = b"x" * (universe_module.MAX_PLAN_BYTES + 1)
            with self.assertRaises(BoardStructureChunkPlanError):
                validate_cohort_source_chunk_plan_bytes(
                    oversized,
                    manifest_path=self.base_manifest,
                )
        rebuild.assert_not_called()

    def test_strict_json_preflight_rejects_before_complete_source_replay(self) -> None:
        parsed = json.loads(self.raw)
        parsed["contract_version"] = "future"
        invalid_values = (
            (canonical_json(parsed) + "\n").encode("utf-8"),
            b'{"x":1,"x":2}\n',
            b'{"x":1.5}\n',
            b'{"x":NaN}\n',
            ('{"x":' + "9" * 100 + '}\n').encode("utf-8"),
            ("[" * 40 + "0" + "]" * 40).encode("utf-8"),
            b"\xff",
        )
        with mock.patch.object(
            universe_module,
            "_build_board_structure_source_chunk_plan_from_file",
            side_effect=AssertionError("invalid bytes started source replay"),
        ) as rebuild:
            for raw in invalid_values:
                with self.subTest(raw=raw[:20]), self.assertRaises(
                    BoardStructureChunkPlanError
                ):
                    validate_cohort_source_chunk_plan_bytes(
                        raw,
                        manifest_path=self.base_manifest,
                    )
        rebuild.assert_not_called()


if __name__ == "__main__":
    unittest.main()
