from __future__ import annotations

from contextlib import closing, redirect_stderr, redirect_stdout
from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import stat
import tempfile
import textwrap
import unittest
from unittest.mock import patch

import probability_lab.engine_event_plan as event_plan_module
import probability_lab.engine_screening as screening_module
from probability_lab.canonical import semantic_id
from probability_lab.chess_classification import replay_uci_positions
from probability_lab.cli import main
from probability_lab.engine_event_plan import (
    EngineEventPlan,
    EngineEventPlanError,
    EngineOpeningPrefixIndex,
    build_engine_event_plan,
)
from probability_lab.engine_screening import (
    ENGINE_SCREEN_REQUEST_VERSION,
    EngineScreenBatchResult,
    EngineScreenEngineContract,
    EngineScreenExecutionPolicy,
    EngineScreenWorkPlan,
    EngineScreeningError,
    StockfishScreenEvaluator,
    build_engine_screen_work_plan,
    execute_engine_screen_batch,
    render_engine_screen_batch_result_bytes,
    select_engine_screen_batch,
)
from probability_lab.engine_screen_store import (
    read_completed_engine_screen_request_ids,
    record_engine_screen_batch,
)
from probability_lab.engine_screen_workflow import (
    execute_stockfish_screen_batch_workflow,
)
from probability_lab.opening_classification import load_lichess_opening_tsv
from probability_lab.stockfish import EngineIdentity, PositionEvaluation, UciGame


PGN_FIXTURE = Path(__file__).parent / "fixtures" / "tactical_games.pgn"


def _opening_index() -> EngineOpeningPrefixIndex:
    moves = ("e2e4", "e7e5", "g1f3", "b8c6")
    epd = replay_uci_positions(moves, match_id="screen-opening")[-1].position_key
    raw = (
        "eco\tname\tpgn\tuci\tepd\n"
        f"C50\tOpen Game\t1. e4 e5\t{' '.join(moves)}\t{epd}\n"
    ).encode("utf-8")
    book = load_lichess_opening_tsv(
        raw,
        corpus_version="test-screen-opening-v1",
        expected_sha256=hashlib.sha256(raw).hexdigest(),
        corpus_name="test/screen-opening",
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


def _work_plan(*, batch_size: int = 3) -> EngineScreenWorkPlan:
    event_plan = build_engine_event_plan(
        _games(), opening_index=_opening_index()
    )
    return build_engine_screen_work_plan(
        event_plan,
        execution_policy=EngineScreenExecutionPolicy(
            request_batch_size=batch_size
        ),
    )


def _contract(work_plan: EngineScreenWorkPlan) -> EngineScreenEngineContract:
    return EngineScreenEngineContract.from_identity(
        EngineIdentity(
            name="Stockfish Fake",
            author="Tests",
            binary_sha256="a" * 64,
            resolved_path="/private/fake-stockfish",
        ),
        node_limit=work_plan._event_plan.policy.screen_search_nodes_per_position,
        execution_policy=work_plan.execution_policy,
    )


def _position(request, *, fen: str | None = None) -> PositionEvaluation:
    return PositionEvaluation(
        match_id=request.representative_game_id,
        position_index=request.ply,
        fen=fen or request.fen,
        side_to_move=request.side_to_move,
        score_kind="cp",
        centipawns_white=25,
        mate_for_white=None,
        numeric_white=25,
        wdl_white=(200, 600, 200),
        best_move_uci="e2e4",
        depth=7,
        selective_depth=9,
        nodes=request.node_limit,
        pv_uci="e2e4 e7e5",
    )


def _fake_stockfish_script() -> str:
    return textwrap.dedent(
        """\
        #!/usr/bin/env python3
        import sys
        current_fen = ""
        for raw in sys.stdin:
            command = raw.strip()
            if command == "uci":
                print("id name Stockfish Fake", flush=True)
                print("id author Tests", flush=True)
                print("option name Threads type spin default 1 min 1 max 1", flush=True)
                print("option name Hash type spin default 16 min 1 max 32", flush=True)
                print("option name Clear Hash type button", flush=True)
                print("option name UCI_ShowWDL type check default false", flush=True)
                print("uciok", flush=True)
            elif command.startswith("position fen "):
                current_fen = command.removeprefix("position fen ")
            elif command == "d":
                print(f"Fen: {current_fen}", flush=True)
            elif command == "isready":
                print("readyok", flush=True)
            elif command.startswith("go nodes "):
                print("info depth 7 seldepth 9 score cp 25 wdl 200 600 200 nodes 1000 pv e2e4 e7e5", flush=True)
                print("bestmove e2e4", flush=True)
            elif command == "quit":
                break
        """
    )


class _FakeEvaluator:
    def __init__(self, work_plan: EngineScreenWorkPlan) -> None:
        self._contract = _contract(work_plan)
        self.calls = []

    @property
    def contract(self) -> EngineScreenEngineContract:
        return self._contract

    def evaluate(self, request):
        self.calls.append(request.request_id)
        return _position(request)


class EngineScreeningTests(unittest.TestCase):
    def test_work_plan_is_source_replayed_order_independent_and_compact(self) -> None:
        policy = EngineScreenExecutionPolicy(request_batch_size=3)
        first_event = build_engine_event_plan(
            _games(), opening_index=_opening_index()
        )
        second_event = build_engine_event_plan(
            reversed(_games()), opening_index=_opening_index()
        )
        first = build_engine_screen_work_plan(
            first_event, execution_policy=policy
        )
        second = build_engine_screen_work_plan(
            second_event, execution_policy=policy
        )
        self.assertEqual(first.work_plan_id, second.work_plan_id)
        self.assertEqual(first.requests, second.requests)
        self.assertEqual(
            first_event.coverage.unique_screen_nodes, len(first.requests)
        )
        self.assertEqual(
            tuple(sorted(item.node_id for item in first.requests)),
            tuple(item.node_id for item in first.requests),
        )
        shared = next(item for item in first.requests if len(item.screen_game_ids) == 2)
        self.assertEqual("game-a", shared.representative_game_id)
        self.assertEqual(("game-a", "game-b"), shared.screen_game_ids)
        mapping = first.to_mapping()
        self.assertFalse(mapping["claim_boundary"]["engine_process_started"])
        self.assertTrue(
            mapping["claim_boundary"]["event_plan_source_replayed"]
        )
        self.assertFalse(mapping["claim_boundary"]["outcomes_used"])
        self.assertNotIn("fen", json.dumps(mapping))
        self.assertNotIn("resolved_path", json.dumps(mapping))

    def test_fixed_batches_and_completed_filter_are_deterministic(self) -> None:
        work = _work_plan(batch_size=3)
        original = select_engine_screen_batch(work, batch_index=0)
        completed = original.requests[0].request_id
        resumed = select_engine_screen_batch(
            work,
            batch_index=0,
            completed_request_ids=(completed,),
        )
        self.assertEqual(original.batch_id, resumed.batch_id)
        self.assertNotEqual(original.selection_id, resumed.selection_id)
        self.assertEqual(original.requests[1:], resumed.pending_requests)
        self.assertEqual(3, original.to_mapping()["pending_request_count"])
        self.assertEqual(2, resumed.to_mapping()["pending_request_count"])

        with self.assertRaisesRegex(EngineScreeningError, "foreign work"):
            select_engine_screen_batch(
                work,
                batch_index=0,
                completed_request_ids=("chess-engine-screen-request-v1:" + "f" * 64,),
            )
        with self.assertRaisesRegex(EngineScreeningError, "duplicates"):
            select_engine_screen_batch(
                work,
                batch_index=0,
                completed_request_ids=(completed, completed),
            )
        with self.assertRaises(EngineScreeningError):
            select_engine_screen_batch(work, batch_index=999)

    def test_public_work_and_batch_emission_reject_complete_replay_tampering(self) -> None:
        work = _work_plan()
        request = work.requests[0]
        fen_fields = request.fen.split()
        fen_fields[4] = str(int(fen_fields[4]) + 1)
        forged_fen = " ".join(fen_fields)
        content = request._identity_mapping()
        content["fen"] = forged_fen
        forged_request = replace(
            request,
            fen=forged_fen,
            request_id=semantic_id(ENGINE_SCREEN_REQUEST_VERSION, content),
        )
        forged_work = replace(
            work, requests=(forged_request, *work.requests[1:])
        )
        with self.assertRaisesRegex(
            EngineScreeningError, "complete event-plan replay"
        ):
            forged_work.to_mapping()

        forged_event = object.__new__(EngineEventPlan)
        with self.assertRaises(EngineScreeningError):
            replace(work, _event_plan=forged_event).to_mapping()

        raw_work = object.__new__(EngineScreenWorkPlan)
        with self.assertRaisesRegex(EngineScreeningError, "structurally"):
            EngineScreenWorkPlan.to_mapping(raw_work)

        raw_policy = object.__new__(EngineScreenExecutionPolicy)
        with self.assertRaisesRegex(EngineScreeningError, "structurally"):
            EngineScreenExecutionPolicy.to_mapping(raw_policy)

        batch = select_engine_screen_batch(work, batch_index=0)
        with self.assertRaises(EngineScreeningError):
            replace(batch, requests=tuple(reversed(batch.requests)))
        raw_batch = object.__new__(screening_module.EngineScreenBatch)
        with self.assertRaisesRegex(EngineScreeningError, "structurally"):
            screening_module.EngineScreenBatch.to_mapping(raw_batch)

    def test_fake_engine_execution_is_request_bound_and_claims_are_honest(self) -> None:
        work = _work_plan(batch_size=2)
        batch = select_engine_screen_batch(work, batch_index=0)
        evaluator = _FakeEvaluator(work)
        result = execute_engine_screen_batch(batch, evaluator)
        self.assertEqual(
            [item.request_id for item in batch.pending_requests], evaluator.calls
        )
        self.assertEqual(2, len(result.observations))
        mapping = result.to_mapping()
        self.assertTrue(
            mapping["claim_boundary"]["event_plan_source_replayed"]
        )
        self.assertFalse(
            mapping["claim_boundary"]["engine_origin_independently_authenticated"]
        )
        self.assertFalse(mapping["claim_boundary"]["outcomes_used"])
        raw = render_engine_screen_batch_result_bytes(result)
        self.assertEqual(mapping, json.loads(raw))
        self.assertNotIn(b"resolved_path", raw)

        with self.assertRaises(EngineScreeningError):
            replace(
                result.observations[0],
                observation_id="chess-engine-screen-observation-v1:" + "f" * 64,
            )
        raw_result = object.__new__(EngineScreenBatchResult)
        with self.assertRaisesRegex(EngineScreeningError, "structurally"):
            EngineScreenBatchResult.to_mapping(raw_result)

        with patch.object(screening_module, "MAX_ENGINE_SCREEN_RESULT_BYTES", 1):
            with self.assertRaisesRegex(EngineScreeningError, "byte bound"):
                result.to_mapping()
            with self.assertRaisesRegex(EngineScreeningError, "byte bound"):
                _ = result.result_id
            with self.assertRaisesRegex(EngineScreeningError, "byte bound"):
                render_engine_screen_batch_result_bytes(result)

    def test_engine_mismatch_and_empty_resume_fail_before_evaluation(self) -> None:
        work = _work_plan(batch_size=2)
        batch = select_engine_screen_batch(work, batch_index=0)

        class WrongPosition(_FakeEvaluator):
            def evaluate(self, request):
                return _position(request, fen=work.requests[-1].fen)

        with self.assertRaisesRegex(EngineScreeningError, "disagrees"):
            execute_engine_screen_batch(batch, WrongPosition(work))

        wrong_contract = EngineScreenEngineContract.from_identity(
            EngineIdentity(
                name="Stockfish Fake",
                author="Tests",
                binary_sha256="a" * 64,
                resolved_path="/private/fake-stockfish",
            ),
            node_limit=2_000,
            execution_policy=work.execution_policy,
        )

        class WrongContract(_FakeEvaluator):
            @property
            def contract(self):
                return wrong_contract

        with self.assertRaises(EngineScreeningError):
            execute_engine_screen_batch(batch, WrongContract(work))

        completed = tuple(item.request_id for item in batch.requests)
        empty = select_engine_screen_batch(
            work, batch_index=0, completed_request_ids=completed
        )
        evaluator = _FakeEvaluator(work)
        with self.assertRaisesRegex(EngineScreeningError, "no pending"):
            execute_engine_screen_batch(empty, evaluator)
        self.assertEqual([], evaluator.calls)

    def test_stockfish_evaluator_uses_exact_fen_without_prefix_retransmission(self) -> None:
        script = _fake_stockfish_script()
        work = _work_plan(batch_size=1)
        batch = select_engine_screen_batch(work, batch_index=0)
        with tempfile.TemporaryDirectory() as temporary:
            engine = Path(temporary) / "fake-stockfish"
            engine.write_text(script, encoding="utf-8")
            engine.chmod(0o700)
            with StockfishScreenEvaluator(work, engine) as evaluator:
                result = execute_engine_screen_batch(batch, evaluator)
        self.assertEqual(batch.requests[0].fen, result.observations[0].fen)
        self.assertEqual(1_000, result.observations[0].nodes)

    def test_public_workflow_replays_once_and_rejects_forged_event_plan(self) -> None:
        event_plan = build_engine_event_plan(
            _games(), opening_index=_opening_index()
        )
        policy = EngineScreenExecutionPolicy(request_batch_size=1)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            engine = root / "fake-stockfish"
            engine.write_text(_fake_stockfish_script(), encoding="utf-8")
            engine.chmod(0o700)
            store = root / "screen.sqlite3"
            with patch.object(
                event_plan_module,
                "_derive_plan",
                wraps=event_plan_module._derive_plan,
            ) as derive_plan:
                mapping = execute_stockfish_screen_batch_workflow(
                    event_plan,
                    batch_index=0,
                    engine_path=engine,
                    store_path=store,
                    execution_policy=policy,
                )
            self.assertEqual(1, derive_plan.call_count)
            self.assertEqual(1, mapping["engine_processes"])
            self.assertEqual(1, mapping["writes_performed"])
            self.assertNotIn(str(root), json.dumps(mapping))

            forged = object.__new__(EngineEventPlan)
            with patch(
                "probability_lab.stockfish.subprocess.Popen"
            ) as process, self.assertRaises(EngineEventPlanError):
                execute_stockfish_screen_batch_workflow(
                    forged,
                    batch_index=0,
                    engine_path=engine,
                    store_path=root / "unused.sqlite3",
                    execution_policy=policy,
                )
            process.assert_not_called()

    def test_cli_is_dry_relocation_private_and_starts_no_engine(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = root / "first.pgn"
            relocated = root / "relocated.pgn"
            first.write_bytes(PGN_FIXTURE.read_bytes())
            relocated.write_bytes(PGN_FIXTURE.read_bytes())
            outputs = []
            with patch(
                "probability_lab.cli.load_bundled_engine_opening_prefix_index",
                return_value=_opening_index(),
            ), patch.object(
                event_plan_module,
                "_derive_plan",
                wraps=event_plan_module._derive_plan,
            ) as derive_plan, patch(
                "probability_lab.stockfish.subprocess.Popen"
            ) as process:
                for path in (first, relocated):
                    stdout = io.StringIO()
                    stderr = io.StringIO()
                    with redirect_stdout(stdout), redirect_stderr(stderr):
                        code = main(
                            [
                                "plan-stockfish-screen-batch-pgn",
                                str(path),
                                "--source-id",
                                "portable-screen-fixture",
                                "--max-games",
                                "2",
                                "--request-batch-size",
                                "2",
                            ]
                        )
                    self.assertEqual(0, code, stderr.getvalue())
                    outputs.append(json.loads(stdout.getvalue()))
                process.assert_not_called()
                self.assertEqual(2, derive_plan.call_count)

            self.assertEqual(
                outputs[0]["screening"]["work_plan"]["work_plan_id"],
                outputs[1]["screening"]["work_plan"]["work_plan_id"],
            )
            self.assertEqual(
                outputs[0]["screening"]["batch"]["selection_id"],
                outputs[1]["screening"]["batch"]["selection_id"],
            )
            self.assertEqual(0, outputs[0]["engine_processes"])
            self.assertEqual(0, outputs[0]["writes_performed"])
            self.assertEqual(0, outputs[0]["network_requests"])
            self.assertNotIn(str(root), json.dumps(outputs))
            self.assertNotIn("fen", json.dumps(outputs))

            stdout = io.StringIO()
            stderr = io.StringIO()
            with patch(
                "probability_lab.cli.load_bundled_engine_opening_prefix_index",
                return_value=_opening_index(),
            ), redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(
                    [
                        "plan-stockfish-screen-batch-pgn",
                        str(first),
                        "--source-id",
                        "portable-screen-fixture",
                        "--batch-index",
                        "999",
                    ]
                )
            self.assertEqual(2, code)
            self.assertEqual("", stdout.getvalue())
            self.assertIn("batch_index", stderr.getvalue())

    def test_dedicated_store_is_private_atomic_append_only_and_resumable(self) -> None:
        work = _work_plan(batch_size=2)
        batch = select_engine_screen_batch(work, batch_index=0)
        result = execute_engine_screen_batch(batch, _FakeEvaluator(work))
        with tempfile.TemporaryDirectory() as temporary:
            store = Path(temporary).resolve() / "screen.sqlite3"
            self.assertEqual(
                (),
                read_completed_engine_screen_request_ids(
                    store, work, result.engine_contract
                ),
            )
            self.assertFalse(store.exists())

            run_id, inserted, reused = record_engine_screen_batch(store, result)
            self.assertTrue(run_id.startswith("chess-engine-screen-run-v1:"))
            self.assertEqual((2, 0), (inserted, reused))
            item = store.lstat()
            self.assertTrue(stat.S_ISREG(item.st_mode))
            self.assertEqual(0o600, stat.S_IMODE(item.st_mode))
            self.assertEqual(1, item.st_nlink)
            for suffix in ("-wal", "-shm", "-journal"):
                self.assertFalse(Path(str(store) + suffix).exists())

            completed = read_completed_engine_screen_request_ids(
                store, work, result.engine_contract
            )
            self.assertEqual(
                tuple(sorted(item.request_id for item in batch.requests)),
                completed,
            )
            same_run, inserted, reused = record_engine_screen_batch(store, result)
            self.assertEqual(run_id, same_run)
            self.assertEqual((0, 2), (inserted, reused))

            resumed = select_engine_screen_batch(
                work,
                batch_index=0,
                completed_request_ids=completed,
            )
            self.assertEqual((), resumed.pending_requests)
            with closing(sqlite3.connect(store)) as connection:
                with self.assertRaisesRegex(sqlite3.IntegrityError, "append-only"):
                    connection.execute(
                        "UPDATE engine_screen_runs_v1 SET run_id = run_id"
                    )

    def test_store_rejects_arbitrary_database_symlink_hardlink_and_wrong_mode(self) -> None:
        work = _work_plan(batch_size=1)
        result = execute_engine_screen_batch(
            select_engine_screen_batch(work, batch_index=0),
            _FakeEvaluator(work),
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            arbitrary = root / "source.sqlite3"
            with closing(sqlite3.connect(arbitrary)) as connection:
                connection.execute("CREATE TABLE source_data(value TEXT)")
                connection.execute("INSERT INTO source_data VALUES ('preserve-me')")
                connection.commit()
            arbitrary.chmod(0o600)
            before = arbitrary.read_bytes()
            with self.assertRaisesRegex(
                EngineScreeningError, "not the dedicated"
            ):
                record_engine_screen_batch(arbitrary, result)
            self.assertEqual(before, arbitrary.read_bytes())
            with closing(sqlite3.connect(arbitrary)) as connection:
                self.assertEqual(
                    "preserve-me",
                    connection.execute("SELECT value FROM source_data").fetchone()[0],
                )

            link = root / "linked.sqlite3"
            os.symlink(arbitrary, link)
            with self.assertRaisesRegex(EngineScreeningError, "no symlink"):
                record_engine_screen_batch(link, result)

            hardlink = root / "hardlink.sqlite3"
            os.link(arbitrary, hardlink)
            with self.assertRaisesRegex(EngineScreeningError, "single-link|unsafe"):
                record_engine_screen_batch(hardlink, result)
            hardlink.unlink()

            arbitrary.chmod(0o644)
            with self.assertRaisesRegex(EngineScreeningError, "mode-0600"):
                record_engine_screen_batch(arbitrary, result)
            self.assertEqual(0o644, stat.S_IMODE(arbitrary.lstat().st_mode))

            arbitrary.chmod(0o600)
            sidecar = Path(str(arbitrary) + "-wal")
            os.symlink(arbitrary, sidecar)
            with self.assertRaisesRegex(EngineScreeningError, "sidecar"):
                record_engine_screen_batch(arbitrary, result)

    def test_store_schema_and_observation_corruption_fail_closed(self) -> None:
        work = _work_plan(batch_size=1)
        result = execute_engine_screen_batch(
            select_engine_screen_batch(work, batch_index=0),
            _FakeEvaluator(work),
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            store = root / "screen.sqlite3"
            record_engine_screen_batch(store, result)
            with closing(sqlite3.connect(store)) as connection:
                trigger_sql = connection.execute(
                    "SELECT sql FROM sqlite_master "
                    "WHERE name = 'engine_screen_observations_v1_no_update'"
                ).fetchone()[0]
                connection.execute(
                    "DROP TRIGGER engine_screen_observations_v1_no_update"
                )
                connection.execute(
                    "UPDATE engine_screen_observations_v1 "
                    "SET fen = 'forged-but-present'"
                )
                connection.execute(trigger_sql)
                connection.commit()
            with self.assertRaisesRegex(
                EngineScreeningError, "observation identity|observation disagrees"
            ):
                read_completed_engine_screen_request_ids(
                    store, work, result.engine_contract
                )

            schema_store = root / "schema.sqlite3"
            record_engine_screen_batch(schema_store, result)
            with closing(sqlite3.connect(schema_store)) as connection:
                connection.execute("DROP TRIGGER engine_screen_runs_v1_no_update")
                connection.execute(
                    "CREATE TRIGGER engine_screen_runs_v1_no_update "
                    "BEFORE UPDATE ON engine_screen_runs_v1 BEGIN SELECT 1; END"
                )
                connection.commit()
            with self.assertRaisesRegex(EngineScreeningError, "definitions"):
                read_completed_engine_screen_request_ids(
                    schema_store, work, result.engine_contract
                )

    def test_cli_engine_execution_is_explicit_and_exactly_resumes_fake_batch(self) -> None:
        script = _fake_stockfish_script()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            pgn = root / "game.pgn"
            pgn.write_bytes(PGN_FIXTURE.read_bytes())
            engine = root / "fake-stockfish"
            engine.write_text(script, encoding="utf-8")
            engine.chmod(0o700)
            store = root / "screen.sqlite3"
            command = [
                "plan-stockfish-screen-batch-pgn",
                str(pgn),
                "--source-id",
                "explicit-screen-fixture",
                "--request-batch-size",
                "1",
                "--engine",
                str(engine),
                "--store",
                str(store),
                "--run-engine",
            ]
            outputs = []
            with patch(
                "probability_lab.cli.load_bundled_engine_opening_prefix_index",
                return_value=_opening_index(),
            ), patch.object(
                event_plan_module,
                "_derive_plan",
                wraps=event_plan_module._derive_plan,
            ) as derive_plan:
                for _ in range(2):
                    stdout = io.StringIO()
                    stderr = io.StringIO()
                    with redirect_stdout(stdout), redirect_stderr(stderr):
                        code = main(command)
                    self.assertEqual(0, code, stderr.getvalue())
                    outputs.append(json.loads(stdout.getvalue()))
            self.assertEqual(2, derive_plan.call_count)

            first, second = outputs
            self.assertEqual(
                "local-pgn-stockfish-screen-batch-recorded", first["mode"]
            )
            self.assertEqual(1, first["engine_processes"])
            self.assertEqual(1, first["writes_performed"])
            self.assertEqual(1, first["store"]["inserted_observation_count"])
            self.assertIsNotNone(first["result"])
            self.assertEqual(
                "local-pgn-stockfish-screen-batch-already-complete",
                second["mode"],
            )
            self.assertEqual(0, second["writes_performed"])
            self.assertEqual(1, second["store"]["completed_before_count"])
            self.assertIsNone(second["result"])
            self.assertEqual(first["store"]["run_id"], second["store"]["run_id"])
            self.assertNotIn(str(root), json.dumps(outputs))
            self.assertEqual(0o600, stat.S_IMODE(store.lstat().st_mode))

            stdout = io.StringIO()
            stderr = io.StringIO()
            with patch(
                "probability_lab.cli.load_bundled_engine_opening_prefix_index",
                return_value=_opening_index(),
            ), patch("probability_lab.stockfish.subprocess.Popen") as process, redirect_stdout(
                stdout
            ), redirect_stderr(stderr):
                code = main(
                    [
                        "plan-stockfish-screen-batch-pgn",
                        str(pgn),
                        "--source-id",
                        "explicit-screen-fixture",
                        "--run-engine",
                    ]
                )
            self.assertEqual(2, code)
            self.assertEqual("", stdout.getvalue())
            self.assertIn("requires absolute", stderr.getvalue())
            process.assert_not_called()


if __name__ == "__main__":
    unittest.main()
