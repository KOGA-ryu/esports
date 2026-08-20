from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch


MODULE_PATH = Path(__file__).parents[1] / "tools" / "benchmark_candidate_pipeline.py"
SPEC = importlib.util.spec_from_file_location("benchmark_candidate_pipeline", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
benchmark = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = benchmark
SPEC.loader.exec_module(benchmark)


EXPECTED_FIXED_RECEIPTS = {
    "binding": {
        "artifact_id": "chess-candidate-expansion-source-binding-artifact-v1:f55bf8192f0ab215711588a53de64dd1480310372e0e01abd39128c51a0fd006",
        "byte_count": 3548,
        "decision_id": "chess-candidate-expansion-source-binding-plan-v1:d1744bf3d153180d1fd04c7e2121be7a0678cb0052a502148a0dcf0bb2afce92",
        "sha256": "d731e658d4b5e304d481a77d443095e9fbd39b067647ba5b7520299d88a7737a",
    },
    "expansion": {
        "artifact_id": "chess-candidate-expansion-plan-artifact-v1:f69744b1aa703f06aaa76c6b8ad0379f7f4720e67f8332ddc48bae74e11eee66",
        "byte_count": 15184,
        "decision_id": "chess-candidate-expansion-plan-v1:fc6af29e7066d84edb0427163aedaef4148003bd919af5251849c17137054d89",
        "sha256": "ce6052ab470f780969a677a3f05d02a1f5b43c5b821fcbd20f3def26af85052d",
    },
    "inventory": {
        "artifact_id": "chess-game-candidate-inventory-v1:2074e60fad2396c415606082d8fd9f284cf062ee0ab57f647ee181347f4c3293",
        "byte_count": 55423,
        "decision_id": "chess-game-candidate-inventory-v1:2074e60fad2396c415606082d8fd9f284cf062ee0ab57f647ee181347f4c3293",
        "sha256": "f36edfc7d1ac244582741ed92b1a23b8ac5f2a1eb2e57d0d988c643e87cb3ead",
    },
    "partition": {
        "artifact_id": "chess-candidate-partition-planning-artifact-v1:2ed3fca51f85d28757a935a1ec47cbefe43454c140d9a722493676e0fa733eca",
        "byte_count": 7453,
        "decision_id": "chess-candidate-partition-decision-v1:e710576c7b41b98feec0071943716ccf6710e0321e952779252db6b7635c78e1",
        "sha256": "bc633c25ed0b1df1e3f1ebe1ba973d303cea44af7860413ad7f3b8e1d4e1cdff",
    },
}


def _receipts(*, changed: bool = False) -> dict[str, dict[str, object]]:
    return {
        name: {
            "artifact_id": f"{name}-artifact-v1:" + ("a" * 64),
            "byte_count": 100 + index,
            "decision_id": f"{name}-decision-v1:" + ("b" * 64),
            "sha256": ("d" if changed and name == "binding" else "c") * 64,
        }
        for index, name in enumerate(benchmark.ARTIFACT_NAMES)
    }


def _worker_row(mode: str, *, changed: bool = False) -> dict[str, object]:
    row: dict[str, object] = {
        "artifact_receipts": _receipts(changed=changed),
        "contract_version": benchmark.WORKER_RESULT_VERSION,
        "fixture_name": benchmark.WORKLOADS["micro"].fixture_name,
        "mode": mode,
        "peak_rss_bytes": 50_000_000,
        "workload_iterations": 1,
    }
    if mode == "timing":
        row.update({"cpu_seconds": 1.0, "wall_seconds": 1.1})
    else:
        row["runtime_metrics"] = {
            "contract_version": "probability-lab-runtime-metrics-v1",
            "counters": {name: 1 for name in benchmark.EXPECTED_COUNTERS},
            "phases": {
                name: {
                    "calls": 1,
                    "peak_rss_bytes": 50_000_000,
                    "system_seconds": 0.01,
                    "user_seconds": 0.1,
                    "wall_seconds": 0.11,
                }
                for name in benchmark.EXPECTED_PHASES
            },
        }
    return row


class CandidatePipelineBenchmarkTests(unittest.TestCase):
    def _request(self, root: Path, **changes: object) -> object:
        values: dict[str, object] = {
            "fixture": "micro",
            "output_directory": root / "benchmark-output",
            "execute": False,
            "create_output_directory": False,
        }
        values.update(changes)
        return benchmark.BenchmarkRequest(**values)

    def test_fixed_workload_contract_and_relocation_private_plan(self) -> None:
        self.assertEqual((5, 1, 1), (
            benchmark.WORKLOADS["micro"].sample_count,
            benchmark.WORKLOADS["micro"].workload_iterations,
            benchmark.WORKLOADS["micro"].warmup_iterations,
        ))
        self.assertEqual((7, 5, 1), (
            benchmark.WORKLOADS["medium"].sample_count,
            benchmark.WORKLOADS["medium"].workload_iterations,
            benchmark.WORKLOADS["medium"].warmup_iterations,
        ))
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            requests = (
                self._request(Path(first).resolve()),
                self._request(Path(second).resolve()),
            )
            plans = tuple(benchmark.build_benchmark_plan(item) for item in requests)
        self.assertEqual(plans[0].plan_id, plans[1].plan_id)
        mapping = plans[0].to_mapping()
        self.assertNotIn(str(requests[0].output_directory), str(mapping))
        self.assertFalse(mapping["claim_boundary"]["acceptance_corpus_read"])
        self.assertFalse(mapping["claim_boundary"]["arbitrary_command_available"])

    def test_dry_plan_runs_no_worker_and_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = self._request(root)
            with patch.object(
                benchmark,
                "_run_worker",
                side_effect=AssertionError("dry plan must not launch workers"),
            ):
                plan = benchmark.build_benchmark_plan(request)
        self.assertFalse(request.output_directory.exists())
        self.assertTrue(plan.to_mapping()["dry_run"])

    def test_worker_command_is_fixed_and_contains_no_external_action(self) -> None:
        command = benchmark._worker_command(benchmark.WORKLOADS["micro"], "timing")
        joined = " ".join(command).casefold()
        self.assertEqual(sys.executable, command[0])
        self.assertEqual(str(MODULE_PATH.resolve()), command[2])
        self.assertNotIn("--manifest", command)
        self.assertNotIn("--write", command)
        self.assertNotIn("stockfish", joined)
        self.assertNotIn("chess.com", joined)
        self.assertNotIn("acquire", joined)

    def test_real_fixed_workers_agree_on_receipts_and_emit_useful_counts(self) -> None:
        workload = benchmark.WORKLOADS["micro"]
        timing = benchmark._run_worker(workload, "timing")
        metrics = benchmark._run_worker(workload, "metrics")
        self.assertEqual(timing["artifact_receipts"], metrics["artifact_receipts"])
        self.assertEqual(EXPECTED_FIXED_RECEIPTS, timing["artifact_receipts"])
        counters = metrics["runtime_metrics"]["counters"]
        self.assertGreater(counters["inventory_rebuilds"], 0)
        self.assertGreater(counters["canonical_encodes"], 0)
        self.assertGreater(counters["canonical_bytes"], 0)
        serialized = benchmark._canonical_json(metrics)
        self.assertNotIn("fixture.sqlite3", serialized)
        self.assertNotIn(str(Path.home()), serialized)

    def test_strict_worker_parser_rejects_malformed_or_hostile_json(self) -> None:
        workload = benchmark.WORKLOADS["micro"]
        valid = (benchmark._canonical_json(_worker_row("timing")) + "\n").encode()
        self.assertEqual(
            _worker_row("timing"),
            benchmark._parse_worker_output(valid, expected_mode="timing", workload=workload),
        )
        metrics = _worker_row("metrics")
        metrics_raw = (benchmark._canonical_json(metrics) + "\n").encode()
        self.assertEqual(
            metrics,
            benchmark._parse_worker_output(
                metrics_raw,
                expected_mode="metrics",
                workload=workload,
            ),
        )
        del metrics["runtime_metrics"]["phases"]["validate"]
        with self.assertRaisesRegex(benchmark.CandidateBenchmarkError, "phases"):
            benchmark._parse_worker_output(
                (benchmark._canonical_json(metrics) + "\n").encode(),
                expected_mode="metrics",
                workload=workload,
            )
        hostile = (
            b'{"a":1,"a":2}\n',
            b'{"value":NaN}\n',
            b'{"value":' + (b"9" * 65) + b'}\n',
            b'{"value":' + (b"[" * 20) + b"0" + (b"]" * 20) + b'}\n',
            b'{}\ntrailing\n',
            b"x" * (benchmark.MAX_WORKER_OUTPUT_BYTES + 1),
        )
        for raw in hostile:
            with self.subTest(raw=raw[:24]):
                with self.assertRaises(benchmark.CandidateBenchmarkError):
                    benchmark._parse_worker_output(
                        raw,
                        expected_mode="timing",
                        workload=workload,
                    )

    def test_execute_writes_one_private_path_free_canonical_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = self._request(
                root,
                execute=True,
                create_output_directory=True,
            )
            with patch.object(
                benchmark,
                "_run_worker",
                side_effect=lambda _workload, mode: _worker_row(mode),
            ):
                result = benchmark.execute_benchmark(request)
            report_path = Path(result["report_path"])
            raw = report_path.read_bytes()
            parsed = json.loads(raw)
            self.assertEqual(result["benchmark_id"], parsed["benchmark_id"])
            self.assertNotIn(str(root), raw.decode())
            self.assertEqual(0o700, stat.S_IMODE(request.output_directory.stat().st_mode))
            self.assertEqual(0o700, stat.S_IMODE(report_path.parent.stat().st_mode))
            self.assertEqual(0o600, stat.S_IMODE(report_path.stat().st_mode))
            self.assertEqual("written-private-diagnostic", result["status"])

    def test_worker_disagreement_fails_before_output_creation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = self._request(
                root,
                execute=True,
                create_output_directory=True,
            )
            calls = 0

            def inconsistent(_workload: object, mode: str) -> dict[str, object]:
                nonlocal calls
                calls += 1
                return _worker_row(mode, changed=calls == 2)

            with (
                patch.object(benchmark, "_run_worker", side_effect=inconsistent),
                self.assertRaisesRegex(
                    benchmark.CandidateBenchmarkError,
                    "disagree",
                ),
            ):
                benchmark.execute_benchmark(request)
            self.assertFalse(request.output_directory.exists())

    def test_predictable_run_directory_poison_is_never_followed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            output = root / "benchmark-output"
            output.mkdir(mode=0o700)
            output.chmod(0o700)
            outside = root / "outside"
            outside.mkdir(mode=0o700)
            poisoned = output / "benchmark-run-poison"
            poisoned.symlink_to(outside, target_is_directory=True)
            request = self._request(root, execute=True, output_directory=output)
            with (
                patch.object(
                    benchmark,
                    "_run_worker",
                    side_effect=lambda _workload, mode: _worker_row(mode),
                ),
                patch.object(benchmark.secrets, "token_hex", return_value="poison"),
                self.assertRaisesRegex(
                    benchmark.CandidateBenchmarkError,
                    "names were exhausted",
                ),
            ):
                benchmark.execute_benchmark(request)
            self.assertEqual([], list(outside.iterdir()))
            self.assertTrue(poisoned.is_symlink())

    def test_root_refusal_precedes_workers_and_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = self._request(
                root,
                execute=True,
                create_output_directory=True,
            )
            with (
                patch.object(benchmark.os, "geteuid", return_value=0),
                patch.object(
                    benchmark,
                    "_build_report",
                    side_effect=AssertionError("root refusal must precede workers"),
                ),
                self.assertRaisesRegex(
                    benchmark.CandidateBenchmarkError,
                    "unprivileged",
                ),
            ):
                benchmark.execute_benchmark(request)
            self.assertFalse(request.output_directory.exists())

    def test_relative_symlink_and_permissive_output_roots_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with self.assertRaisesRegex(benchmark.CandidateBenchmarkError, "absolute"):
                benchmark.build_benchmark_plan(
                    self._request(root, output_directory=Path("benchmark-output"))
                )
            target = root / "target"
            target.mkdir(mode=0o700)
            linked = root / "linked"
            linked.symlink_to(target, target_is_directory=True)
            with self.assertRaisesRegex(benchmark.CandidateBenchmarkError, "symlink"):
                benchmark.build_benchmark_plan(self._request(root, output_directory=linked))
            permissive = root / "permissive"
            permissive.mkdir(mode=0o755)
            permissive.chmod(0o755)
            with self.assertRaisesRegex(benchmark.CandidateBenchmarkError, "0700"):
                benchmark.build_benchmark_plan(
                    self._request(root, output_directory=permissive)
                )

    def test_cli_dry_run_is_path_private_and_zero_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            output = root / "benchmark-output"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = benchmark.main(["--fixture", "micro", "--output-dir", str(output)])
            self.assertEqual(0, code)
            self.assertFalse(output.exists())
            self.assertNotIn(str(output), stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
