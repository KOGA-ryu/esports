#!/usr/bin/env python3
"""Benchmark the synthetic candidate pipeline without touching frozen sources.

The public operator path is dry-run by default.  Execution launches only this
file's fixed worker against the repository's two-game synthetic evidence
fixture; it never accepts a manifest, arbitrary module, command, engine, or
network/acquisition route.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import secrets
import signal
import stat
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter
from typing import Mapping, Sequence


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
TEST_ROOT = REPOSITORY_ROOT / "tests"
BENCHMARK_CONTRACT_VERSION = "candidate-pipeline-benchmark-v1"
BENCHMARK_PLAN_VERSION = "candidate-pipeline-benchmark-plan-v1"
WORKER_RESULT_VERSION = "candidate-pipeline-benchmark-worker-v1"
REPORT_NAME = "candidate-pipeline-benchmark.json"
MAX_WORKER_OUTPUT_BYTES = 65_536
MAX_REPORT_BYTES = 131_072
MAX_JSON_DEPTH = 16
MAX_COLLECTION_ITEMS = 256
MAX_TEXT_BYTES = 4_096
WORKER_TIMEOUT_SECONDS = 180
EXPECTED_COUNTERS = (
    "binding_rebuilds",
    "canonical_bytes",
    "canonical_encodes",
    "content_mapping_materializations",
    "dependence_rebuilds",
    "expansion_rebuilds",
    "inventory_rebuilds",
    "partition_rebuilds",
    "render_calls",
    "validate_calls",
)
EXPECTED_PHASES = (
    "binding_rebuild",
    "dependence_rebuild",
    "expansion_rebuild",
    "inventory_rebuild",
    "partition_rebuild",
    "render",
    "validate",
)
ARTIFACT_NAMES = ("binding", "expansion", "inventory", "partition")


class CandidateBenchmarkError(ValueError):
    """Raised when a benchmark request or result is unsafe or inconsistent."""


@dataclass(frozen=True, slots=True)
class WorkloadSpec:
    name: str
    fixture_name: str
    sample_count: int
    workload_iterations: int
    warmup_iterations: int

    def __post_init__(self) -> None:
        if self.name not in {"micro", "medium"}:
            raise CandidateBenchmarkError("benchmark workload name is unsupported")
        if self.fixture_name != "candidate-two-game-synthetic-v1":
            raise CandidateBenchmarkError("benchmark fixture is unsupported")
        for value, label, maximum in (
            (self.sample_count, "sample_count", 15),
            (self.workload_iterations, "workload_iterations", 10),
            (self.warmup_iterations, "warmup_iterations", 3),
        ):
            if type(value) is not int or not 1 <= value <= maximum:
                raise CandidateBenchmarkError(f"benchmark {label} is outside its bound")

    def to_mapping(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "fixture_name": self.fixture_name,
            "name": self.name,
            "sample_count": self.sample_count,
            "warmup_iterations_per_process": self.warmup_iterations,
            "workload_iterations_per_sample": self.workload_iterations,
        }


WORKLOADS: Mapping[str, WorkloadSpec] = {
    "micro": WorkloadSpec(
        name="micro",
        fixture_name="candidate-two-game-synthetic-v1",
        sample_count=5,
        workload_iterations=1,
        warmup_iterations=1,
    ),
    "medium": WorkloadSpec(
        name="medium",
        fixture_name="candidate-two-game-synthetic-v1",
        sample_count=7,
        workload_iterations=5,
        warmup_iterations=1,
    ),
}


@dataclass(frozen=True, slots=True)
class BenchmarkRequest:
    fixture: str
    output_directory: Path
    execute: bool
    create_output_directory: bool


@dataclass(frozen=True, slots=True)
class BenchmarkPlan:
    workload: WorkloadSpec

    @property
    def plan_id(self) -> str:
        return _semantic_id(BENCHMARK_PLAN_VERSION, self._content_mapping())

    def _content_mapping(self) -> dict[str, object]:
        return {
            "claim_boundary": {
                "acceptance_corpus_read": False,
                "arbitrary_command_available": False,
                "engine_processes": 0,
                "network_requests": 0,
                "scientific_artifact": False,
                "source_store_writes": 0,
                "training_or_scoring": False,
            },
            "contract_version": BENCHMARK_PLAN_VERSION,
            "timing_and_metrics_are_separate_processes": True,
            "worker_target": "fixed-candidate-two-game-synthetic-v1",
            "workload": self.workload.to_mapping(),
        }

    def to_mapping(self) -> dict[str, object]:
        return {"dry_run": True, "plan_id": self.plan_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class _DirectoryIdentity:
    device: int
    inode: int


@dataclass(frozen=True, slots=True)
class _FileIdentity:
    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int


def _canonical_json(value: object) -> str:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise CandidateBenchmarkError("benchmark value is not strict canonical JSON") from exc


def _semantic_id(prefix: str, value: object) -> str:
    return f"{prefix}:{hashlib.sha256(_canonical_json(value).encode('utf-8')).hexdigest()}"


def _absolute_direct_path(path: Path, label: str, *, must_exist: bool) -> Path:
    if not isinstance(path, Path) or not path.is_absolute():
        raise CandidateBenchmarkError(f"{label} must be an absolute path")
    if path != path.resolve(strict=False):
        raise CandidateBenchmarkError(f"{label} must be canonical and contain no symlink")
    cursor = Path(path.anchor)
    for part in path.parts[1:]:
        cursor /= part
        try:
            item = cursor.lstat()
        except FileNotFoundError:
            if must_exist:
                raise CandidateBenchmarkError(f"{label} must exist") from None
            break
        if stat.S_ISLNK(item.st_mode):
            raise CandidateBenchmarkError(f"{label} must not traverse a symlink")
    if must_exist and not path.exists():
        raise CandidateBenchmarkError(f"{label} must exist")
    return path


def _direct_directory(path: Path, label: str) -> _DirectoryIdentity:
    _absolute_direct_path(path, label, must_exist=True)
    item = path.lstat()
    if not stat.S_ISDIR(item.st_mode):
        raise CandidateBenchmarkError(f"{label} must be a direct directory")
    if stat.S_IMODE(item.st_mode) != 0o700:
        raise CandidateBenchmarkError(f"{label} must have mode 0700")
    return _DirectoryIdentity(item.st_dev, item.st_ino)


def _direct_private_file(path: Path, label: str) -> _FileIdentity:
    _absolute_direct_path(path, label, must_exist=True)
    item = path.lstat()
    if (
        not stat.S_ISREG(item.st_mode)
        or stat.S_IMODE(item.st_mode) != 0o600
        or item.st_nlink != 1
    ):
        raise CandidateBenchmarkError(f"{label} must be a direct mode-0600 single-link file")
    return _FileIdentity(
        item.st_dev,
        item.st_ino,
        item.st_size,
        item.st_mtime_ns,
        item.st_ctime_ns,
    )


def build_benchmark_plan(request: BenchmarkRequest) -> BenchmarkPlan:
    if not isinstance(request, BenchmarkRequest):
        raise CandidateBenchmarkError("benchmark request must be typed")
    if request.fixture not in WORKLOADS:
        raise CandidateBenchmarkError("benchmark fixture is unsupported")
    if type(request.execute) is not bool or type(request.create_output_directory) is not bool:
        raise CandidateBenchmarkError("benchmark execution flags must be bool")
    _absolute_direct_path(request.output_directory, "benchmark output directory", must_exist=False)
    if request.output_directory.exists():
        _direct_directory(request.output_directory, "benchmark output directory")
    elif not request.create_output_directory and request.execute:
        raise CandidateBenchmarkError(
            "benchmark output directory does not exist; use --create-output-dir"
        )
    return BenchmarkPlan(WORKLOADS[request.fixture])


def _strict_json_tree(value: object, *, depth: int = 0) -> None:
    if depth > MAX_JSON_DEPTH:
        raise CandidateBenchmarkError("benchmark JSON exceeds its depth bound")
    if value is None or type(value) in {bool, int}:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise CandidateBenchmarkError("benchmark JSON contains a non-finite number")
        return
    if type(value) is str:
        if not value or len(value.encode("utf-8")) > MAX_TEXT_BYTES or "\x00" in value:
            raise CandidateBenchmarkError("benchmark JSON text is invalid")
        return
    if type(value) is list:
        if len(value) > MAX_COLLECTION_ITEMS:
            raise CandidateBenchmarkError("benchmark JSON collection exceeds its bound")
        for item in value:
            _strict_json_tree(item, depth=depth + 1)
        return
    if type(value) is dict:
        if len(value) > MAX_COLLECTION_ITEMS:
            raise CandidateBenchmarkError("benchmark JSON mapping exceeds its bound")
        for key, item in value.items():
            if type(key) is not str or not key or len(key.encode("utf-8")) > 256:
                raise CandidateBenchmarkError("benchmark JSON key is invalid")
            _strict_json_tree(item, depth=depth + 1)
        return
    raise CandidateBenchmarkError("benchmark JSON contains an unsupported value")


def _parse_worker_output(raw: bytes, *, expected_mode: str, workload: WorkloadSpec) -> dict[str, object]:
    if type(raw) is not bytes or not 1 <= len(raw) <= MAX_WORKER_OUTPUT_BYTES:
        raise CandidateBenchmarkError("benchmark worker output exceeds its byte bound")
    if not raw.endswith(b"\n") or raw.count(b"\n") != 1:
        raise CandidateBenchmarkError("benchmark worker output must be one JSON line")

    def reject_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, item in pairs:
            if key in result:
                raise CandidateBenchmarkError(f"duplicate benchmark JSON key: {key}")
            result[key] = item
        return result

    def reject_constant(value: str) -> object:
        raise CandidateBenchmarkError(f"non-finite benchmark JSON value: {value}")

    def bounded_int(value: str) -> int:
        if len(value.lstrip("-")) > 64:
            raise CandidateBenchmarkError("benchmark JSON integer is oversized")
        return int(value)

    try:
        value = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=reject_pairs,
            parse_constant=reject_constant,
            parse_int=bounded_int,
        )
    except CandidateBenchmarkError:
        raise
    except (UnicodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise CandidateBenchmarkError("benchmark worker output is invalid JSON") from exc
    if type(value) is not dict:
        raise CandidateBenchmarkError("benchmark worker output must be a mapping")
    _strict_json_tree(value)
    required = {
        "artifact_receipts",
        "contract_version",
        "fixture_name",
        "mode",
        "peak_rss_bytes",
        "workload_iterations",
    }
    if expected_mode == "timing":
        required |= {"cpu_seconds", "wall_seconds"}
    elif expected_mode == "metrics":
        required |= {"runtime_metrics"}
    else:
        raise CandidateBenchmarkError("benchmark worker mode is unsupported")
    if set(value) != required:
        raise CandidateBenchmarkError("benchmark worker output keys are not exact")
    if (
        value["contract_version"] != WORKER_RESULT_VERSION
        or value["fixture_name"] != workload.fixture_name
        or value["mode"] != expected_mode
        or value["workload_iterations"] != workload.workload_iterations
    ):
        raise CandidateBenchmarkError("benchmark worker output does not match its request")
    peak = value["peak_rss_bytes"]
    if type(peak) is not int or peak <= 0:
        raise CandidateBenchmarkError("benchmark worker peak RSS is invalid")
    receipts = value["artifact_receipts"]
    if type(receipts) is not dict or tuple(sorted(receipts)) != ARTIFACT_NAMES:
        raise CandidateBenchmarkError("benchmark artifact receipts are incomplete")
    for name in ARTIFACT_NAMES:
        receipt = receipts[name]
        if type(receipt) is not dict or set(receipt) != {
            "artifact_id", "byte_count", "decision_id", "sha256"
        }:
            raise CandidateBenchmarkError("benchmark artifact receipt is malformed")
        if (
            type(receipt["artifact_id"]) is not str
            or type(receipt["decision_id"]) is not str
            or ":" not in receipt["artifact_id"]
            or ":" not in receipt["decision_id"]
            or type(receipt["byte_count"]) is not int
            or receipt["byte_count"] <= 0
            or type(receipt["sha256"]) is not str
            or len(receipt["sha256"]) != 64
        ):
            raise CandidateBenchmarkError("benchmark artifact receipt values are invalid")
    if expected_mode == "timing":
        for key in ("cpu_seconds", "wall_seconds"):
            if type(value[key]) is not float or not math.isfinite(value[key]) or value[key] < 0.0:
                raise CandidateBenchmarkError("benchmark timing value is invalid")
    else:
        metrics = value["runtime_metrics"]
        if type(metrics) is not dict or set(metrics) != {"contract_version", "counters", "phases"}:
            raise CandidateBenchmarkError("runtime metrics mapping is malformed")
        if metrics["contract_version"] != "probability-lab-runtime-metrics-v1":
            raise CandidateBenchmarkError("runtime metrics contract version is unsupported")
        counters = metrics["counters"]
        if type(counters) is not dict or tuple(sorted(counters)) != EXPECTED_COUNTERS:
            raise CandidateBenchmarkError("runtime metrics counters are incomplete")
        if any(type(item) is not int or not 0 <= item <= 1_000_000_000_000 for item in counters.values()):
            raise CandidateBenchmarkError("runtime metrics counter is invalid")
        phases = metrics["phases"]
        if type(phases) is not dict or tuple(sorted(phases)) != EXPECTED_PHASES:
            raise CandidateBenchmarkError("runtime metrics phases are incomplete")
        for phase in phases.values():
            if type(phase) is not dict or set(phase) != {
                "calls",
                "peak_rss_bytes",
                "system_seconds",
                "user_seconds",
                "wall_seconds",
            }:
                raise CandidateBenchmarkError("runtime metrics phase is malformed")
            if (
                type(phase["calls"]) is not int
                or phase["calls"] < 0
                or type(phase["peak_rss_bytes"]) is not int
                or phase["peak_rss_bytes"] < 0
            ):
                raise CandidateBenchmarkError("runtime metrics phase count is invalid")
            for key in ("system_seconds", "user_seconds", "wall_seconds"):
                item = phase[key]
                if type(item) is not float or not math.isfinite(item) or item < 0.0:
                    raise CandidateBenchmarkError("runtime metrics phase time is invalid")
    return value


def _worker_command(workload: WorkloadSpec, mode: str) -> tuple[str, ...]:
    if mode not in {"timing", "metrics"}:
        raise CandidateBenchmarkError("benchmark worker mode is unsupported")
    return (
        sys.executable,
        "-B",
        str(Path(__file__).resolve()),
        "--worker-mode",
        mode,
        "--fixture",
        workload.name,
    )


def _worker_environment() -> dict[str, str]:
    environment = {
        key: value
        for key, value in os.environ.items()
        if key not in {
            "PYTHONHOME",
            "PYTHONINSPECT",
            "PYTHONSTARTUP",
            "PYTHONUSERBASE",
        }
    }
    environment.update(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
            "PYTHONNOUSERSITE": "1",
            "PYTHONPATH": os.pathsep.join((str(SOURCE_ROOT), str(TEST_ROOT))),
        }
    )
    return environment


def _run_worker(workload: WorkloadSpec, mode: str) -> dict[str, object]:
    command = _worker_command(workload, mode)
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            cwd=REPOSITORY_ROOT,
            env=_worker_environment(),
            start_new_session=True,
        )
    except OSError as exc:
        raise CandidateBenchmarkError("benchmark worker could not be launched") from exc
    try:
        stdout, _stderr = process.communicate(timeout=WORKER_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.communicate()
        raise CandidateBenchmarkError("benchmark worker process group timed out") from None
    if process.returncode != 0:
        raise CandidateBenchmarkError("benchmark worker failed without a usable result")
    return _parse_worker_output(stdout, expected_mode=mode, workload=workload)


def _receipt(raw: bytes, *, artifact_key: str, decision_key: str) -> dict[str, object]:
    mapping = json.loads(raw)
    return {
        "artifact_id": mapping[artifact_key],
        "byte_count": len(raw),
        "decision_id": mapping[decision_key],
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _run_synthetic_pipeline(acquisitions: tuple[object, ...], manifest_id: str) -> dict[str, dict[str, object]]:
    from probability_lab.candidate_expansion import (
        build_candidate_expansion_plan,
        render_candidate_expansion_plan_bytes,
        validate_candidate_expansion_plan_bytes,
    )
    from probability_lab.candidate_expansion_source_binding import (
        build_candidate_expansion_source_binding_plan,
        render_candidate_expansion_source_binding_plan_bytes,
        validate_candidate_expansion_source_binding_plan_bytes,
    )
    from probability_lab.candidate_inventory import (
        build_game_candidate_inventory,
        render_game_candidate_inventory_bytes,
        validate_game_candidate_inventory_bytes,
    )
    from probability_lab.candidate_partition import (
        CandidatePartitionPolicy,
        ChessDyadicDependencePolicy,
        build_candidate_dependence_audit,
        build_candidate_partition_planning_artifact,
        build_retrospective_candidate_partition,
        render_candidate_partition_planning_artifact_bytes,
        validate_candidate_partition_planning_artifact_bytes,
    )

    inventory = build_game_candidate_inventory(acquisitions, manifest_id=manifest_id)
    inventory_raw = render_game_candidate_inventory_bytes(inventory)
    validate_game_candidate_inventory_bytes(inventory_raw, replayed=inventory)

    expansion = build_candidate_expansion_plan(inventory)
    expansion_raw = render_candidate_expansion_plan_bytes(expansion)
    validate_candidate_expansion_plan_bytes(expansion_raw, replayed=expansion)

    binding = build_candidate_expansion_source_binding_plan(expansion)
    binding_raw = render_candidate_expansion_source_binding_plan_bytes(binding)
    validate_candidate_expansion_source_binding_plan_bytes(binding_raw, replayed=binding)

    development_start = min(item.event_start_utc for item in inventory.entries) - timedelta(seconds=1)
    development_end = max(
        item.retrospective_label_available_at_utc for item in inventory.entries
    ) + timedelta(seconds=1)
    partition = build_retrospective_candidate_partition(
        CandidatePartitionPolicy(
            source_inventory=inventory,
            development_start_utc=development_start,
            development_end_utc=development_end,
            holdout_start_utc=development_end,
            holdout_end_utc=development_end + timedelta(days=1),
        )
    )
    dependence = build_candidate_dependence_audit(
        ChessDyadicDependencePolicy(partition=partition)
    )
    partition_artifact = build_candidate_partition_planning_artifact(partition, dependence)
    partition_raw = render_candidate_partition_planning_artifact_bytes(partition_artifact)
    validate_candidate_partition_planning_artifact_bytes(
        partition_raw,
        replayed=partition_artifact,
    )

    return {
        "binding": _receipt(binding_raw, artifact_key="artifact_id", decision_key="plan_id"),
        "expansion": _receipt(expansion_raw, artifact_key="artifact_id", decision_key="plan_id"),
        "inventory": _receipt(
            inventory_raw,
            artifact_key="inventory_id",
            decision_key="inventory_id",
        ),
        "partition": _receipt(
            partition_raw,
            artifact_key="artifact_id",
            decision_key="decision_id",
        ),
    }


def _peak_rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def _worker_result(workload: WorkloadSpec, mode: str) -> dict[str, object]:
    if os.geteuid() == 0:
        raise CandidateBenchmarkError("benchmark worker refuses elevated execution")
    for path in (SOURCE_ROOT, TEST_ROOT):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)
    from probability_lab.runtime_metrics import RuntimeMetricsSession
    from test_candidate_inventory import MANIFEST_ID, _acquisitions

    with tempfile.TemporaryDirectory(prefix="candidate-pipeline-benchmark-") as directory:
        acquisitions = _acquisitions(Path(directory) / "fixture.sqlite3")
        receipts: dict[str, dict[str, object]] = {}
        for _ in range(workload.warmup_iterations):
            receipts = _run_synthetic_pipeline(acquisitions, MANIFEST_ID)
        if mode == "timing":
            before = resource.getrusage(resource.RUSAGE_SELF)
            started = perf_counter()
            for _ in range(workload.workload_iterations):
                receipts = _run_synthetic_pipeline(acquisitions, MANIFEST_ID)
            wall = perf_counter() - started
            after = resource.getrusage(resource.RUSAGE_SELF)
            return {
                "artifact_receipts": receipts,
                "contract_version": WORKER_RESULT_VERSION,
                "cpu_seconds": float(
                    max(0.0, after.ru_utime - before.ru_utime)
                    + max(0.0, after.ru_stime - before.ru_stime)
                ),
                "fixture_name": workload.fixture_name,
                "mode": mode,
                "peak_rss_bytes": _peak_rss_bytes(),
                "wall_seconds": float(max(0.0, wall)),
                "workload_iterations": workload.workload_iterations,
            }
        if mode != "metrics":
            raise CandidateBenchmarkError("benchmark worker mode is unsupported")
        with RuntimeMetricsSession() as session:
            for _ in range(workload.workload_iterations):
                receipts = _run_synthetic_pipeline(acquisitions, MANIFEST_ID)
        if session.report is None:
            raise CandidateBenchmarkError("runtime metrics session produced no report")
        return {
            "artifact_receipts": receipts,
            "contract_version": WORKER_RESULT_VERSION,
            "fixture_name": workload.fixture_name,
            "mode": mode,
            "peak_rss_bytes": _peak_rss_bytes(),
            "runtime_metrics": session.report.to_mapping(),
            "workload_iterations": workload.workload_iterations,
        }


def _statistics(values: list[float]) -> dict[str, object]:
    if not values or any(not math.isfinite(item) or item < 0.0 for item in values):
        raise CandidateBenchmarkError("benchmark samples are invalid")
    median = statistics.median(values)
    deviations = [abs(item - median) for item in values]
    return {
        "maximum": max(values),
        "median": median,
        "median_absolute_deviation": statistics.median(deviations),
        "minimum": min(values),
        "samples": values,
    }


def _integer_statistics(values: list[int]) -> dict[str, object]:
    if not values or any(type(item) is not int or item < 0 for item in values):
        raise CandidateBenchmarkError("benchmark integer samples are invalid")
    median = int(statistics.median(values))
    deviations = [abs(item - median) for item in values]
    return {
        "maximum": max(values),
        "median": median,
        "median_absolute_deviation": int(statistics.median(deviations)),
        "minimum": min(values),
        "samples": values,
    }


def _build_report(plan: BenchmarkPlan) -> dict[str, object]:
    workload = plan.workload
    timing_rows = [_run_worker(workload, "timing") for _ in range(workload.sample_count)]
    metrics_row = _run_worker(workload, "metrics")
    receipts = timing_rows[0]["artifact_receipts"]
    if any(item["artifact_receipts"] != receipts for item in (*timing_rows[1:], metrics_row)):
        raise CandidateBenchmarkError("benchmark workers disagree on canonical artifacts")
    wall_values = [float(item["wall_seconds"]) for item in timing_rows]
    cpu_values = [float(item["cpu_seconds"]) for item in timing_rows]
    rss_values = [int(item["peak_rss_bytes"]) for item in timing_rows]
    content = {
        "artifact_receipts": receipts,
        "claim_boundary": {
            "acceptance_corpus_read": False,
            "diagnostic_not_scientific_evidence": True,
            "engine_processes": 0,
            "network_requests": 0,
            "source_store_writes": 0,
            "timing_includes_runtime_metrics_overhead": False,
            "training_or_scoring": False,
        },
        "contract_version": BENCHMARK_CONTRACT_VERSION,
        "environment": {
            "implementation": platform.python_implementation(),
            "platform": sys.platform,
            "python_version": platform.python_version(),
        },
        "plan_id": plan.plan_id,
        "runtime_metrics": metrics_row["runtime_metrics"],
        "timing": {
            "cpu_seconds": _statistics(cpu_values),
            "peak_rss_bytes": _integer_statistics(rss_values),
            "peak_rss_scope": "worker-process-including-synthetic-fixture-setup",
            "wall_seconds": _statistics(wall_values),
        },
        "workload": workload.to_mapping(),
    }
    _strict_json_tree(content)
    return {"benchmark_id": _semantic_id(BENCHMARK_CONTRACT_VERSION, content), **content}


def _open_direct_directory_fd(path: Path, label: str) -> int:
    _absolute_direct_path(path, label, must_exist=True)
    expected = path.lstat()
    if stat.S_ISLNK(expected.st_mode) or not stat.S_ISDIR(expected.st_mode):
        raise CandidateBenchmarkError(f"{label} must be a direct directory")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    descriptor = os.open(os.sep, flags)
    try:
        for component in path.parts[1:]:
            next_descriptor = os.open(component, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = next_descriptor
        opened = os.fstat(descriptor)
        if (
            not stat.S_ISDIR(opened.st_mode)
            or (opened.st_dev, opened.st_ino) != (expected.st_dev, expected.st_ino)
        ):
            raise CandidateBenchmarkError(f"{label} was rebound while opening")
        return descriptor
    except Exception:
        os.close(descriptor)
        raise


def _directory_binding_matches(path: Path, descriptor: int, *, mode: int) -> bool:
    try:
        reopened = _open_direct_directory_fd(path, "benchmark directory")
        expected = os.fstat(descriptor)
        observed = os.fstat(reopened)
        absolute = path.lstat()
        return (
            stat.S_ISDIR(expected.st_mode)
            and stat.S_IMODE(expected.st_mode) == mode
            and (expected.st_dev, expected.st_ino)
            == (observed.st_dev, observed.st_ino)
            == (absolute.st_dev, absolute.st_ino)
        )
    except (CandidateBenchmarkError, OSError):
        return False
    finally:
        if "reopened" in locals():
            os.close(reopened)


def _open_output_root(request: BenchmarkRequest) -> tuple[int, _DirectoryIdentity]:
    root = request.output_directory
    parent_descriptor = _open_direct_directory_fd(root.parent, "benchmark output parent")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        try:
            existing = os.stat(root.name, dir_fd=parent_descriptor, follow_symlinks=False)
        except FileNotFoundError:
            existing = None
        if existing is None:
            if not request.create_output_directory:
                raise CandidateBenchmarkError("benchmark output directory does not exist")
            os.mkdir(root.name, mode=0o700, dir_fd=parent_descriptor)
        elif request.create_output_directory:
            raise CandidateBenchmarkError(
                "benchmark output directory already exists; omit --create-output-dir"
            )
        descriptor = os.open(root.name, flags, dir_fd=parent_descriptor)
        opened = os.fstat(descriptor)
        if not stat.S_ISDIR(opened.st_mode):
            os.close(descriptor)
            raise CandidateBenchmarkError("benchmark output root is not a directory")
        if existing is None:
            os.fchmod(descriptor, 0o700)
            opened = os.fstat(descriptor)
        elif stat.S_IMODE(opened.st_mode) != 0o700:
            os.close(descriptor)
            raise CandidateBenchmarkError("benchmark output directory must have mode 0700")
        identity = _DirectoryIdentity(opened.st_dev, opened.st_ino)
        if not _directory_binding_matches(root, descriptor, mode=0o700):
            os.close(descriptor)
            raise CandidateBenchmarkError("benchmark output directory was rebound")
        return descriptor, identity
    finally:
        os.close(parent_descriptor)


def _create_run_directory(root: Path, root_descriptor: int) -> tuple[Path, int, _DirectoryIdentity]:
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    run_name = ""
    for _ in range(8):
        run_name = f"benchmark-run-{secrets.token_hex(16)}"
        try:
            os.mkdir(run_name, mode=0o700, dir_fd=root_descriptor)
            break
        except FileExistsError:
            continue
    else:
        raise CandidateBenchmarkError("benchmark run directory names were exhausted")
    descriptor = os.open(run_name, flags, dir_fd=root_descriptor)
    os.fchmod(descriptor, 0o700)
    opened = os.fstat(descriptor)
    identity = _DirectoryIdentity(opened.st_dev, opened.st_ino)
    path = root / run_name
    if not _directory_binding_matches(path, descriptor, mode=0o700):
        os.close(descriptor)
        raise CandidateBenchmarkError("benchmark run directory was rebound")
    return path, descriptor, identity


def _write_report(request: BenchmarkRequest, report: dict[str, object]) -> tuple[Path, bytes]:
    raw = (_canonical_json(report) + "\n").encode("utf-8")
    if len(raw) > MAX_REPORT_BYTES:
        raise CandidateBenchmarkError("benchmark report exceeds its byte bound")
    root_descriptor, root_identity = _open_output_root(request)
    run_directory: Path | None = None
    run_descriptor: int | None = None
    try:
        run_directory, run_descriptor, run_identity = _create_run_directory(
            request.output_directory,
            root_descriptor,
        )
        path = run_directory / REPORT_NAME
        descriptor = os.open(
            path.name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
            0o600,
            dir_fd=run_descriptor,
        )
        try:
            os.fchmod(descriptor, 0o600)
            view = memoryview(raw)
            offset = 0
            while offset < len(raw):
                written = os.write(descriptor, view[offset:])
                if written <= 0:
                    raise CandidateBenchmarkError("benchmark report write made no progress")
                offset += written
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.fsync(run_descriptor)
        os.fsync(root_descriptor)
        root_metadata = os.fstat(root_descriptor)
        if not _directory_binding_matches(
            request.output_directory,
            root_descriptor,
            mode=0o700,
        ) or root_identity != _DirectoryIdentity(
            root_metadata.st_dev,
            root_metadata.st_ino,
        ):
            raise CandidateBenchmarkError("benchmark output directory was rebound")
        if not _directory_binding_matches(run_directory, run_descriptor, mode=0o700):
            raise CandidateBenchmarkError("benchmark run directory was rebound")
        read_descriptor = os.open(
            path.name,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
            dir_fd=run_descriptor,
        )
        try:
            before = os.fstat(read_descriptor)
            observed = bytearray()
            while len(observed) <= MAX_REPORT_BYTES:
                chunk = os.read(read_descriptor, min(65_536, MAX_REPORT_BYTES + 1 - len(observed)))
                if not chunk:
                    break
                observed.extend(chunk)
            after = os.fstat(read_descriptor)
        finally:
            os.close(read_descriptor)
        if (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
            before.st_ctime_ns,
        ) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        ):
            raise CandidateBenchmarkError("benchmark report changed while being read")
        identity = _direct_private_file(path, "benchmark report")
        if (
            identity.device,
            identity.inode,
            identity.size,
            identity.mtime_ns,
            identity.ctime_ns,
        ) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        ):
            raise CandidateBenchmarkError("benchmark report path was rebound")
        if identity.size != len(raw) or bytes(observed) != raw:
            raise CandidateBenchmarkError("benchmark report bytes changed after publication")
    finally:
        if run_descriptor is not None:
            os.close(run_descriptor)
        os.close(root_descriptor)
    return path, raw


def execute_benchmark(request: BenchmarkRequest) -> dict[str, object]:
    if os.geteuid() == 0:
        raise CandidateBenchmarkError("benchmark runner must be an unprivileged operator")
    if not request.execute:
        raise CandidateBenchmarkError("benchmark execution requires --execute")
    try:
        plan = build_benchmark_plan(request)
        report = _build_report(plan)
        path, raw = _write_report(request, report)
    except CandidateBenchmarkError:
        raise
    except OSError as exc:
        raise CandidateBenchmarkError("benchmark diagnostic publication failed") from exc
    return {
        "benchmark_id": report["benchmark_id"],
        "byte_count": len(raw),
        "fixture": plan.workload.name,
        "report_path": str(path),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "status": "written-private-diagnostic",
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark a fixed synthetic candidate pipeline in fresh processes."
    )
    parser.add_argument("--fixture", choices=tuple(WORKLOADS), default="micro")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--create-output-dir", action="store_true")
    parser.add_argument("--worker-mode", choices=("timing", "metrics"), help=argparse.SUPPRESS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.worker_mode is not None:
            result = _worker_result(WORKLOADS[args.fixture], args.worker_mode)
            print(_canonical_json(result))
            return 0
        if args.output_dir is None:
            raise CandidateBenchmarkError("--output-dir is required")
        request = BenchmarkRequest(
            fixture=args.fixture,
            output_directory=args.output_dir,
            execute=args.execute,
            create_output_directory=args.create_output_dir,
        )
        if args.execute:
            print(_canonical_json(execute_benchmark(request)))
        else:
            print(_canonical_json(build_benchmark_plan(request).to_mapping()))
        return 0
    except CandidateBenchmarkError as exc:
        print(f"benchmark rejected: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
