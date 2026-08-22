from __future__ import annotations

from contextlib import closing, redirect_stderr, redirect_stdout
from dataclasses import replace
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sqlite3
import stat
import tempfile
import textwrap
import unittest
from unittest.mock import patch

import probability_lab.engine_event_plan as event_plan_module
from probability_lab.canonical import semantic_id
from probability_lab.chess_classification import replay_uci_positions
from probability_lab.cli import main
from probability_lab.domain import DomainValidationError
from probability_lab.engine_deep_execution import (
    ENGINE_DEEP_ENGINE_CONTRACT_VERSION,
    EngineDeepBatch,
    EngineDeepBatchResult,
    EngineDeepEngineContract,
    EngineDeepEvidenceSet,
    EngineDeepExecutionError,
    EngineDeepExecutionPolicy,
    EngineDeepLineObservation,
    build_engine_deep_batch_plan,
    build_engine_deep_evidence_set,
    execute_engine_deep_batch,
    render_engine_deep_batch_result_bytes,
    select_engine_deep_batch,
    validate_engine_deep_batch_result_bytes,
)
from probability_lab.engine_deep_store import (
    read_completed_engine_deep_request_ids,
    read_engine_deep_evidence_set,
    record_engine_deep_batch,
)
from probability_lab.engine_deep_workflow import (
    execute_stockfish_deep_batch_workflow,
)
from probability_lab.engine_episode_plan import (
    EngineEpisodePlan,
    build_engine_episode_plan,
)
from probability_lab.engine_event_plan import (
    EngineOpeningPrefixIndex,
    build_engine_event_plan,
)
from probability_lab.engine_screening import (
    EngineScreenEngineContract,
    EngineScreenExecutionPolicy,
    EngineScreenWorkPlan,
    build_engine_screen_evidence_set,
    build_engine_screen_work_plan,
    execute_engine_screen_batch,
    select_engine_screen_batch,
)
from probability_lab.engine_screen_store import record_engine_screen_batch
from probability_lab.opening_classification import load_lichess_opening_tsv
from probability_lab.stockfish import (
    EngineIdentity,
    PositionEvaluation,
    StockfishProtocolError,
    UciGame,
)
from probability_lab.tactical_pgn import load_tactical_pgn


PGN_FIXTURE = Path(__file__).parent / "fixtures" / "tactical_games.pgn"


def _opening_index() -> EngineOpeningPrefixIndex:
    moves = ("e2e4", "e7e5", "g1f3", "b8c6")
    epd = replay_uci_positions(moves, match_id="deep-opening")[-1].position_key
    raw = (
        "eco\tname\tpgn\tuci\tepd\n"
        f"C50\tOpen Game\t1. e4 e5\t{' '.join(moves)}\t{epd}\n"
    ).encode("utf-8")
    book = load_lichess_opening_tsv(
        raw,
        corpus_version="test-deep-opening-v1",
        expected_sha256=hashlib.sha256(raw).hexdigest(),
        corpus_name="test/deep-opening",
    )
    return EngineOpeningPrefixIndex.from_opening_book(book)


def _games() -> tuple[UciGame, ...]:
    return (
        UciGame(
            "game-a",
            "white-a",
            "black-a",
            ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5"),
        ),
        UciGame(
            "game-b",
            "white-b",
            "black-b",
            ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4"),
        ),
    )


def _screen_work(batch_size: int = 2) -> EngineScreenWorkPlan:
    event_plan = build_engine_event_plan(_games(), opening_index=_opening_index())
    return build_engine_screen_work_plan(
        event_plan,
        execution_policy=EngineScreenExecutionPolicy(
            request_batch_size=batch_size
        ),
    )


def _wdl_for_ply(ply: int) -> tuple[int, int, int]:
    if ply == 4:
        return (950, 0, 50)
    if ply == 5:
        return (600, 0, 400)
    return (500, 0, 500)


class _ScreenEvaluator:
    def __init__(self, work_plan: EngineScreenWorkPlan) -> None:
        self._contract = EngineScreenEngineContract.from_identity(
            EngineIdentity(
                name="Stockfish Screen Fake",
                author="Tests",
                binary_sha256="a" * 64,
                resolved_path="/private/screen-stockfish",
            ),
            node_limit=(
                work_plan._event_plan.policy.screen_search_nodes_per_position
            ),
            execution_policy=work_plan.execution_policy,
        )

    @property
    def contract(self) -> EngineScreenEngineContract:
        return self._contract

    def evaluate(self, request) -> PositionEvaluation:
        return PositionEvaluation(
            match_id=request.representative_game_id,
            position_index=request.ply,
            fen=request.fen,
            side_to_move=request.side_to_move,
            score_kind="cp",
            centipawns_white=0,
            mate_for_white=None,
            numeric_white=0,
            wdl_white=_wdl_for_ply(request.ply),
            best_move_uci="a2a3",
            depth=7,
            selective_depth=9,
            nodes=request.node_limit,
            pv_uci="a2a3 a7a6",
        )


def _episode_plan() -> EngineEpisodePlan:
    work = _screen_work()
    evaluator = _ScreenEvaluator(work)
    count = math.ceil(
        len(work.requests) / work.execution_policy.request_batch_size
    )
    results = tuple(
        execute_engine_screen_batch(
            select_engine_screen_batch(work, batch_index=index), evaluator
        )
        for index in range(count)
    )
    return build_engine_episode_plan(build_engine_screen_evidence_set(results))


def _position_for_request(request, rank: int, root: str) -> PositionEvaluation:
    fields = request.root_fen.split()
    ply = (int(fields[5]) - 1) * 2 + int(fields[1] == "b")
    side = "white" if fields[1] == "w" else "black"
    centipawns_white = rank if side == "white" else -rank
    return PositionEvaluation(
        match_id=request.request_id,
        position_index=ply,
        fen=request.root_fen,
        side_to_move=side,
        score_kind="cp",
        centipawns_white=centipawns_white,
        mate_for_white=None,
        numeric_white=centipawns_white,
        wdl_white=(500, 0, 500),
        best_move_uci=root,
        depth=12,
        selective_depth=15,
        nodes=request.node_limit,
        pv_uci=f"{root} a2a3",
    )


class _DeepEvaluator:
    def __init__(
        self,
        episode_plan: EngineEpisodePlan,
        *,
        binary_sha256: str = "b" * 64,
    ) -> None:
        self._contract = EngineDeepEngineContract.from_identity(
            EngineIdentity(
                name="Stockfish Deep Fake",
                author="Tests",
                binary_sha256=binary_sha256,
                resolved_path="/private/deep-stockfish",
            ),
            episode_policy=episode_plan.policy,
        )

    @property
    def contract(self) -> EngineDeepEngineContract:
        return self._contract

    def evaluate(self, request) -> tuple[PositionEvaluation, ...]:
        roots = (
            ("g8f6", "d7d6", "f8c5")
            if request.request_kind == "root_multipv_alternatives"
            else request.search_moves
        )
        return tuple(
            _position_for_request(request, rank, root)
            for rank, root in enumerate(roots, start=1)
        )


def _deep_result(
    plan: EngineEpisodePlan,
    *,
    batch_index: int = 0,
    batch_size: int = 16,
    binary_sha256: str = "b" * 64,
):
    batch = select_engine_deep_batch(
        plan,
        batch_index=batch_index,
        execution_policy=EngineDeepExecutionPolicy(
            request_batch_size=batch_size
        ),
    )
    return execute_engine_deep_batch(
        batch, _DeepEvaluator(plan, binary_sha256=binary_sha256)
    )


def _write_fake_engine(path: Path) -> None:
    path.write_text(
        textwrap.dedent(
            """\
            #!/usr/bin/env python3
            import sys
            fen = ""
            multipv = 1
            for raw in sys.stdin:
                command = raw.strip()
                if command == "uci":
                    print("id name Stockfish Workflow Fake", flush=True)
                    print("id author Tests", flush=True)
                    print("option name Threads type spin default 1 min 1 max 1", flush=True)
                    print("option name Hash type spin default 16 min 1 max 32", flush=True)
                    print("option name Clear Hash type button", flush=True)
                    print("option name UCI_ShowWDL type check default false", flush=True)
                    print("option name MultiPV type spin default 1 min 1 max 10", flush=True)
                    print("uciok", flush=True)
                elif command.startswith("setoption name MultiPV value "):
                    multipv = int(command.rsplit(" ", 1)[1])
                elif command.startswith("position fen "):
                    fen = command.removeprefix("position fen ")
                elif command == "d":
                    print(f"Fen: {fen}", flush=True)
                elif command == "isready":
                    print("readyok", flush=True)
                elif command.startswith("go nodes "):
                    search = command.split(" searchmoves ", 1)
                    roots = ["g8f6", "d7d6", "f8c5"][:multipv]
                    if len(search) == 2:
                        roots = [search[1].split()[0]]
                    for rank, root in enumerate(roots, 1):
                        print(f"info depth 12 seldepth 15 multipv {rank} score cp {rank} wdl 500 0 500 nodes 50000 pv {root} a2a3", flush=True)
                    print(f"bestmove {roots[0]}", flush=True)
                elif command == "quit":
                    break
            """
        ),
        encoding="utf-8",
    )
    path.chmod(0o700)


class EngineDeepExecutionTests(unittest.TestCase):
    def test_legacy_v1_contract_remains_replayable_but_new_contract_is_v2(
        self,
    ) -> None:
        plan = _episode_plan()
        current = _DeepEvaluator(plan).contract
        self.assertEqual("stockfish-uci-deep-lines-v2", current.adapter_version)

        legacy_content = current.to_mapping()
        legacy_content.pop("contract_id")
        legacy_content["adapter_version"] = "stockfish-uci-deep-lines-v1"
        legacy = replace(
            current,
            contract_id=semantic_id(
                ENGINE_DEEP_ENGINE_CONTRACT_VERSION, legacy_content
            ),
            adapter_version="stockfish-uci-deep-lines-v1",
        )
        self.assertEqual(
            "stockfish-uci-deep-lines-v1",
            legacy.to_mapping()["adapter_version"],
        )
        self.assertNotEqual(current.contract_id, legacy.contract_id)

        unsupported_content = dict(legacy_content)
        unsupported_content["adapter_version"] = "stockfish-uci-deep-lines-v0"
        with self.assertRaisesRegex(
            EngineDeepExecutionError, "deterministic contract"
        ):
            replace(
                current,
                contract_id=semantic_id(
                    ENGINE_DEEP_ENGINE_CONTRACT_VERSION,
                    unsupported_content,
                ),
                adapter_version="stockfish-uci-deep-lines-v0",
            )

    def test_batch_execution_binds_ranked_lines_and_played_constraint(self) -> None:
        plan = _episode_plan()
        batch, mapping = build_engine_deep_batch_plan(plan, batch_index=0)
        result = execute_engine_deep_batch(batch, _DeepEvaluator(plan))
        emitted = result.to_mapping()

        self.assertEqual(2, mapping["pending_request_count"])
        self.assertEqual(4, len(result.observations))
        self.assertEqual([1, 2, 3, 1], [line.line_rank for line in result.observations])
        self.assertEqual(
            plan.deep_requests[1].played_move_uci,
            result.observations[-1].root_move_uci,
        )
        self.assertTrue(emitted["claim_boundary"]["deep_analysis_performed"])
        self.assertFalse(emitted["claim_boundary"]["outcomes_used"])
        self.assertFalse(emitted["claim_boundary"]["persistence_performed"])
        self.assertNotIn("/private/deep-stockfish", json.dumps(emitted))

    def test_resume_and_result_input_order_are_deterministic(self) -> None:
        plan = _episode_plan()
        first = _deep_result(plan, batch_index=0, batch_size=1)
        second = _deep_result(plan, batch_index=1, batch_size=1)
        forward = build_engine_deep_evidence_set((first, second))
        reversed_set = build_engine_deep_evidence_set((second, first))

        self.assertEqual(forward.evidence_set_id, reversed_set.evidence_set_id)
        self.assertEqual(forward.observations, reversed_set.observations)
        forged_second = replace(
            second,
            batch=replace(second.batch, batch_index=0),
        )
        with self.assertRaisesRegex(
            EngineDeepExecutionError, "complete episode-plan replay"
        ):
            build_engine_deep_evidence_set((first, forged_second))
        completed = (plan.deep_requests[0].request_id,)
        resumed = select_engine_deep_batch(
            plan,
            batch_index=0,
            completed_request_ids=completed,
            execution_policy=EngineDeepExecutionPolicy(request_batch_size=1),
        )
        self.assertEqual((), resumed.pending_requests)

    def test_public_mapping_render_and_bytes_fail_closed(self) -> None:
        plan = _episode_plan()
        result = _deep_result(plan)
        raw = render_engine_deep_batch_result_bytes(result)
        self.assertEqual(
            result,
            validate_engine_deep_batch_result_bytes(
                raw,
                batch=result.batch,
                engine_contract=result.engine_contract,
                observations=result.observations,
            ),
        )

        with self.assertRaises(EngineDeepExecutionError):
            replace(
                result.batch,
                requests=tuple(reversed(result.batch.requests)),
            )
        forged_batch = replace(
            result.batch,
            requests=result.batch.requests[:1],
        )
        with self.assertRaises(EngineDeepExecutionError):
            forged_batch.to_mapping()

        forged_plan = replace(
            plan,
            evidence_set_id=(
                "chess-engine-screen-evidence-set-v1:" + "f" * 64
            ),
        )
        replay_mismatched_batch = replace(
            result.batch,
            episode_plan=forged_plan,
        )
        replay_mismatched_result = replace(
            result,
            batch=replay_mismatched_batch,
        )
        with self.assertRaisesRegex(
            DomainValidationError,
            "source replay|episode-plan replay|complete",
        ):
            replay_mismatched_result.to_mapping()

        with self.assertRaises(EngineDeepExecutionError):
            replace(
                result.observations[-1],
                root_move_uci="h2h3",
                pv_uci=("h2h3", "a7a6"),
                observation_id=result.observations[-1].observation_id,
            )

        forged_result = object.__new__(EngineDeepBatchResult)
        with self.assertRaises(EngineDeepExecutionError):
            EngineDeepBatchResult.to_mapping(forged_result)
        forged_evidence = object.__new__(EngineDeepEvidenceSet)
        with self.assertRaises(EngineDeepExecutionError):
            EngineDeepEvidenceSet.to_mapping(forged_evidence)
        forged_batch_object = object.__new__(EngineDeepBatch)
        with self.assertRaises(EngineDeepExecutionError):
            EngineDeepBatch.to_mapping(forged_batch_object)
        forged_contract = object.__new__(EngineDeepEngineContract)
        with self.assertRaises(EngineDeepExecutionError):
            EngineDeepEngineContract.to_mapping(forged_contract)

        huge = raw.replace(
            b'"observation_count":4',
            b'"observation_count":' + b"9" * 5_000,
            1,
        )
        with self.assertRaisesRegex(EngineDeepExecutionError, "malformed"):
            validate_engine_deep_batch_result_bytes(
                huge,
                batch=result.batch,
                engine_contract=result.engine_contract,
                observations=result.observations,
            )

    def test_evaluator_rejects_partial_duplicate_and_foreign_lineage(self) -> None:
        plan = _episode_plan()
        batch = select_engine_deep_batch(plan, batch_index=0)
        ordinary = _DeepEvaluator(plan)

        class ProtocolFailure(_DeepEvaluator):
            def evaluate(self, request):
                raise StockfishProtocolError("safe protocol marker")

        with self.assertRaises(EngineDeepExecutionError) as raised:
            execute_engine_deep_batch(batch, ProtocolFailure(plan))
        failure = str(raised.exception)
        first = batch.pending_requests[0]
        self.assertIn("index=0", failure)
        self.assertIn(first.request_id, failure)
        self.assertIn(first.request_kind, failure)
        self.assertIn(first.transition_id, failure)
        self.assertIn(first.root_node_id, failure)
        self.assertIn("StockfishProtocolError: safe protocol marker", failure)
        self.assertNotIn(first.root_fen, failure)

        class Partial(_DeepEvaluator):
            def evaluate(self, request):
                return super().evaluate(request)[:1]

        with self.assertRaisesRegex(EngineDeepExecutionError, "ranked line set"):
            execute_engine_deep_batch(batch, Partial(plan))

        class Duplicate(_DeepEvaluator):
            def evaluate(self, request):
                values = super().evaluate(request)
                if len(values) == 1:
                    return values
                return (values[0], replace(values[1], best_move_uci=values[0].best_move_uci, pv_uci=values[0].pv_uci), values[2])

        with self.assertRaisesRegex(EngineDeepExecutionError, "repeats a root move"):
            execute_engine_deep_batch(batch, Duplicate(plan))

        class IllegalPv(_DeepEvaluator):
            def evaluate(self, request):
                values = super().evaluate(request)
                first = values[0]
                return (
                    replace(first, pv_uci=f"{first.best_move_uci} a7a6"),
                    *values[1:],
                )

        with self.assertRaisesRegex(EngineDeepExecutionError, "illegal PV"):
            execute_engine_deep_batch(batch, IllegalPv(plan))

        foreign = _DeepEvaluator(plan, binary_sha256="c" * 64)
        result = execute_engine_deep_batch(batch, ordinary)
        with self.assertRaisesRegex(EngineDeepExecutionError, "foreign request lineage"):
            EngineDeepBatchResult(
                batch=batch,
                engine_contract=foreign.contract,
                observations=result.observations,
            )

    def test_store_exact_reuse_readback_and_contract_selection(self) -> None:
        plan = _episode_plan()
        first = _deep_result(plan, binary_sha256="b" * 64)
        second = _deep_result(plan, binary_sha256="c" * 64)
        with tempfile.TemporaryDirectory() as temporary:
            store = Path(temporary).resolve() / "deep.sqlite3"
            initial = record_engine_deep_batch(store, first)
            reused = record_engine_deep_batch(store, first)
            self.assertEqual((2, 0, 4, 0), initial[1:])
            self.assertEqual((0, 2, 0, 4), reused[1:])
            self.assertEqual(0o600, stat.S_IMODE(store.stat().st_mode))
            self.assertEqual(
                tuple(request.request_id for request in plan.deep_requests),
                read_completed_engine_deep_request_ids(
                    store, plan, first.engine_contract
                ),
            )
            evidence = read_engine_deep_evidence_set(store, plan)
            self.assertEqual(4, len(evidence.observations))

            record_engine_deep_batch(store, second)
            with self.assertRaisesRegex(EngineDeepExecutionError, "multiple runs"):
                read_engine_deep_evidence_set(store, plan)
            selected = read_engine_deep_evidence_set(
                store,
                plan,
                engine_contract_id=first.engine_contract.contract_id,
            )
            self.assertEqual(evidence.evidence_set_id, selected.evidence_set_id)

    def test_store_rejects_arbitrary_mode_link_sidecar_and_schema_state(self) -> None:
        plan = _episode_plan()
        result = _deep_result(plan)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            arbitrary = root / "arbitrary.sqlite3"
            with closing(sqlite3.connect(arbitrary)) as connection:
                connection.execute("CREATE TABLE unrelated(value TEXT)")
            arbitrary.chmod(0o600)
            with self.assertRaisesRegex(EngineDeepExecutionError, "dedicated"):
                record_engine_deep_batch(arbitrary, result)

            store = root / "deep.sqlite3"
            record_engine_deep_batch(store, result)
            store.chmod(0o644)
            with self.assertRaisesRegex(EngineDeepExecutionError, "mode-0600"):
                read_engine_deep_evidence_set(store, plan)
            store.chmod(0o600)

            sidecar = Path(str(store) + "-wal")
            sidecar.write_bytes(b"poison")
            with self.assertRaisesRegex(EngineDeepExecutionError, "sidecar"):
                read_engine_deep_evidence_set(store, plan)
            sidecar.unlink()

            symlink = root / "deep-link.sqlite3"
            symlink.symlink_to(store)
            with self.assertRaisesRegex(EngineDeepExecutionError, "symlink"):
                read_engine_deep_evidence_set(symlink, plan)

            hardlink = root / "deep-hardlink.sqlite3"
            os.link(store, hardlink)
            with self.assertRaisesRegex(EngineDeepExecutionError, "single-link"):
                read_engine_deep_evidence_set(store, plan)
            hardlink.unlink()

            with closing(sqlite3.connect(store)) as connection:
                connection.execute(
                    "DROP TRIGGER engine_deep_line_observations_v1_no_update"
                )
            with self.assertRaisesRegex(EngineDeepExecutionError, "dedicated|schema"):
                read_engine_deep_evidence_set(store, plan)

    def test_store_append_only_and_parent_rebind_detection(self) -> None:
        plan = _episode_plan()
        result = _deep_result(plan)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            store = root / "deep.sqlite3"
            record_engine_deep_batch(store, result)
            with closing(sqlite3.connect(store)) as connection:
                with self.assertRaisesRegex(sqlite3.IntegrityError, "append-only"):
                    connection.execute(
                        "UPDATE engine_deep_line_observations_v1 "
                        "SET nodes = nodes"
                    )

            rebound = root / "rebound.sqlite3"
            with patch(
                "probability_lab.engine_deep_store._parent_identity",
                side_effect=((1, 1), (2, 2)),
            ), self.assertRaisesRegex(EngineDeepExecutionError, "rebound"):
                record_engine_deep_batch(rebound, result)

    def test_fake_stockfish_workflow_runs_one_process_and_resumes(self) -> None:
        plan = _episode_plan()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            engine = root / "fake-stockfish"
            store = root / "deep.sqlite3"
            _write_fake_engine(engine)
            first = execute_stockfish_deep_batch_workflow(
                plan,
                batch_index=0,
                engine_path=engine,
                store_path=store,
            )
            second = execute_stockfish_deep_batch_workflow(
                plan,
                batch_index=0,
                engine_path=engine,
                store_path=store,
            )

            self.assertEqual(1, first["engine_processes"])
            self.assertEqual(1, first["writes_performed"])
            self.assertEqual(2, first["store"]["inserted_request_count"])
            self.assertEqual(4, first["store"]["inserted_line_count"])
            self.assertFalse(first["store"]["path_published"])
            self.assertEqual(0, second["writes_performed"])
            self.assertIsNone(second["result"])
            self.assertEqual(2, second["store"]["completed_before_count"])
            self.assertNotIn(str(root), json.dumps(first))

    def test_cli_explicit_gate_runs_fake_engine_once_and_dry_errors_write_nothing(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            pgn = root / "games.pgn"
            pgn.write_bytes(PGN_FIXTURE.read_bytes())
            source = load_tactical_pgn(
                pgn,
                source_id="deep-cli-fixture",
                max_games=100,
                game_offset=0,
            )
            event_plan = build_engine_event_plan(
                source.games, opening_index=_opening_index()
            )
            work = build_engine_screen_work_plan(event_plan)
            screen_store = root / "screen.sqlite3"
            screen_evaluator = _ScreenEvaluator(work)
            count = math.ceil(
                len(work.requests) / work.execution_policy.request_batch_size
            )
            for index in range(count):
                record_engine_screen_batch(
                    screen_store,
                    execute_engine_screen_batch(
                        select_engine_screen_batch(work, batch_index=index),
                        screen_evaluator,
                    ),
                )
            engine = root / "fake-stockfish"
            deep_store = root / "deep.sqlite3"
            _write_fake_engine(engine)

            stdout = io.StringIO()
            stderr = io.StringIO()
            with patch(
                "probability_lab.cli.load_bundled_engine_opening_prefix_index",
                return_value=_opening_index(),
            ), patch.object(
                event_plan_module,
                "_derive_plan",
                wraps=event_plan_module._derive_plan,
            ) as derive_plan, redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(
                    [
                        "plan-stockfish-deep-requests-pgn",
                        str(pgn),
                        "--source-id",
                        "deep-cli-fixture",
                        "--screen-store",
                        str(screen_store),
                        "--engine",
                        str(engine),
                        "--deep-store",
                        str(deep_store),
                        "--run-engine",
                    ]
                )
            self.assertEqual(0, code, stderr.getvalue())
            self.assertEqual(1, derive_plan.call_count)
            output = json.loads(stdout.getvalue())
            self.assertEqual(
                "local-pgn-stockfish-deep-batch-recorded", output["mode"]
            )
            self.assertEqual(1, output["engine_processes"])
            self.assertEqual(1, output["writes_performed"])
            self.assertFalse(output["store"]["path_published"])
            self.assertTrue(output["store"]["screen_store_read_only"])
            self.assertNotIn(str(root), json.dumps(output))
            self.assertEqual(0o600, stat.S_IMODE(deep_store.stat().st_mode))

            missing = root / "must-not-exist.sqlite3"
            stdout = io.StringIO()
            stderr = io.StringIO()
            with patch(
                "probability_lab.cli.load_bundled_engine_opening_prefix_index"
            ) as opening, redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(
                    [
                        "plan-stockfish-deep-requests-pgn",
                        str(pgn),
                        "--screen-store",
                        str(screen_store),
                        "--engine",
                        str(engine),
                        "--deep-store",
                        str(missing),
                    ]
                )
            self.assertEqual(2, code)
            self.assertIn("explicit --run-engine", stderr.getvalue())
            self.assertFalse(missing.exists())
            opening.assert_not_called()


if __name__ == "__main__":
    unittest.main()
