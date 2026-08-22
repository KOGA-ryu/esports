#!/usr/bin/env python3
"""Record bounded process-tree and host resource samples as private CSV.

The monitor is an operator tool, not part of the probability_lab package.  It
can attach to one PID or launch a literal argv command without a shell.  The
target's complete descendant tree is aggregated on every sample so persistent
engine workers are not mistaken for unrelated load.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import stat
import subprocess
import sys
from time import monotonic, sleep
from typing import Sequence, TextIO


MIN_INTERVAL_SECONDS = 0.2
MAX_INTERVAL_SECONDS = 60.0
MAX_DURATION_SECONDS = 7 * 24 * 60 * 60
CSV_COLUMNS = (
    "timestamp_utc",
    "elapsed_seconds",
    "root_pid",
    "root_alive",
    "process_count",
    "tree_cpu_percent_one_core",
    "tree_cpu_percent_machine",
    "tree_rss_bytes",
    "tree_vsz_bytes",
    "system_process_cpu_percent_sum",
    "system_process_cpu_percent_machine",
    "logical_cpu_count",
    "load_1m",
    "load_5m",
    "load_15m",
    "memory_total_bytes",
    "memory_available_estimate_bytes",
    "memory_used_estimate_bytes",
    "memory_compressed_bytes",
    "swap_used_bytes",
    "disk_free_bytes",
)


class ResourceMonitorError(ValueError):
    """The monitor request or an operating-system sample is invalid."""


@dataclass(frozen=True, slots=True)
class ProcessRow:
    pid: int
    ppid: int
    cpu_percent: float
    rss_kib: int
    vsz_kib: int


@dataclass(frozen=True, slots=True)
class MemorySnapshot:
    total_bytes: int
    available_estimate_bytes: int
    used_estimate_bytes: int
    compressed_bytes: int
    swap_used_bytes: int


@dataclass(frozen=True, slots=True)
class MonitorSummary:
    mode: str
    root_pid: int
    samples: int
    elapsed_seconds: float
    peak_tree_cpu_percent_one_core: float
    peak_tree_rss_bytes: int
    target_exit_code: int | None

    def to_mapping(self) -> dict[str, object]:
        return {
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "mode": self.mode,
            "peak_tree_cpu_percent_one_core": round(
                self.peak_tree_cpu_percent_one_core, 3
            ),
            "peak_tree_rss_bytes": self.peak_tree_rss_bytes,
            "root_pid": self.root_pid,
            "samples": self.samples,
            "target_exit_code": self.target_exit_code,
        }


def _bounded_float(
    value: object, label: str, minimum: float, maximum: float
) -> float:
    if isinstance(value, bool):
        raise ResourceMonitorError(f"{label} is outside its bound")
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ResourceMonitorError(f"{label} is outside its bound") from None
    if not math.isfinite(parsed) or not minimum <= parsed <= maximum:
        raise ResourceMonitorError(f"{label} is outside its bound")
    return parsed


def _parse_process_table(raw: str) -> tuple[ProcessRow, ...]:
    rows: list[ProcessRow] = []
    for line in raw.splitlines():
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 6:
            raise ResourceMonitorError("ps returned a malformed process row")
        try:
            pid = int(fields[0])
            ppid = int(fields[1])
            cpu_percent = float(fields[2].replace(",", "."))
            rss_kib = int(fields[3])
            vsz_kib = int(fields[4])
        except (ValueError, OverflowError):
            raise ResourceMonitorError("ps returned a malformed process row") from None
        if (
            pid <= 0
            or ppid < 0
            or not math.isfinite(cpu_percent)
            or cpu_percent < 0
            or rss_kib < 0
            or vsz_kib < 0
            or not fields[5]
        ):
            raise ResourceMonitorError("ps returned an invalid process row")
        rows.append(ProcessRow(pid, ppid, cpu_percent, rss_kib, vsz_kib))
    if not rows:
        raise ResourceMonitorError("ps returned no process rows")
    return tuple(rows)


def _read_process_table() -> tuple[ProcessRow, ...]:
    completed = subprocess.run(
        ["ps", "-axo", "pid=,ppid=,%cpu=,rss=,vsz=,state="],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or "process table unavailable"
        raise ResourceMonitorError(f"cannot sample processes: {detail}")
    return _parse_process_table(completed.stdout)


def _process_tree(
    rows: Sequence[ProcessRow], root_pid: int
) -> tuple[ProcessRow, ...]:
    by_pid = {row.pid: row for row in rows}
    if root_pid not in by_pid:
        return ()
    children: dict[int, list[int]] = {}
    for row in rows:
        children.setdefault(row.ppid, []).append(row.pid)
    selected: list[ProcessRow] = []
    pending = [root_pid]
    seen: set[int] = set()
    while pending:
        pid = pending.pop()
        if pid in seen:
            raise ResourceMonitorError("process table contains a parent cycle")
        seen.add(pid)
        row = by_pid.get(pid)
        if row is None:
            continue
        selected.append(row)
        pending.extend(children.get(pid, ()))
    return tuple(selected)


def _run_text(command: Sequence[str], label: str) -> str:
    completed = subprocess.run(
        list(command),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or f"{label} unavailable"
        raise ResourceMonitorError(f"cannot sample {label}: {detail}")
    return completed.stdout


def _parse_macos_memory(raw: str, total_bytes: int) -> MemorySnapshot:
    page_match = re.search(r"page size of ([0-9]+) bytes", raw)
    if page_match is None:
        raise ResourceMonitorError("vm_stat omitted its page size")
    page_size = int(page_match.group(1))
    pages: dict[str, int] = {}
    for line in raw.splitlines()[1:]:
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        token = value.strip().rstrip(".")
        if token.isdigit():
            pages[key.strip().strip('"')] = int(token)
    required = (
        "Pages free",
        "Pages inactive",
        "Pages speculative",
        "Pages active",
        "Pages wired down",
        "Pages occupied by compressor",
    )
    if any(name not in pages for name in required):
        raise ResourceMonitorError("vm_stat omitted required memory counters")
    available_pages = (
        pages["Pages free"]
        + pages["Pages inactive"]
        + pages["Pages speculative"]
    )
    available = min(total_bytes, available_pages * page_size)
    compressed = pages["Pages occupied by compressor"] * page_size
    return MemorySnapshot(
        total_bytes=total_bytes,
        available_estimate_bytes=available,
        used_estimate_bytes=total_bytes - available,
        compressed_bytes=compressed,
        swap_used_bytes=0,
    )


def _macos_total_memory() -> int:
    raw = _run_text(["sysctl", "-n", "hw.memsize"], "physical memory").strip()
    try:
        total = int(raw)
    except ValueError:
        raise ResourceMonitorError("sysctl returned malformed physical memory") from None
    if total <= 0:
        raise ResourceMonitorError("sysctl returned invalid physical memory")
    return total


def _parse_macos_swap_used(raw: str) -> int:
    match = re.search(r"\bused\s*=\s*([0-9]+(?:\.[0-9]+)?)([KMG])\b", raw)
    if match is None:
        raise ResourceMonitorError("sysctl returned malformed swap usage")
    multiplier = {"K": 1024, "M": 1024**2, "G": 1024**3}[match.group(2)]
    return int(float(match.group(1)) * multiplier)


def _linux_memory() -> MemorySnapshot:
    try:
        raw = Path("/proc/meminfo").read_text(encoding="ascii")
    except OSError as exc:
        raise ResourceMonitorError("cannot read Linux memory counters") from exc
    values: dict[str, int] = {}
    for line in raw.splitlines():
        fields = line.replace(":", "").split()
        if len(fields) >= 2 and fields[1].isdigit():
            values[fields[0]] = int(fields[1]) * 1024
    for name in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
        if name not in values:
            raise ResourceMonitorError("Linux memory counters are incomplete")
    total = values["MemTotal"]
    available = min(total, values["MemAvailable"])
    return MemorySnapshot(
        total_bytes=total,
        available_estimate_bytes=available,
        used_estimate_bytes=total - available,
        compressed_bytes=0,
        swap_used_bytes=max(0, values["SwapTotal"] - values["SwapFree"]),
    )


def _memory_snapshot(macos_total_bytes: int | None) -> MemorySnapshot:
    if sys.platform == "darwin":
        if macos_total_bytes is None:
            raise ResourceMonitorError("macOS physical-memory baseline is missing")
        memory = _parse_macos_memory(
            _run_text(["vm_stat"], "virtual memory"), macos_total_bytes
        )
        return MemorySnapshot(
            total_bytes=memory.total_bytes,
            available_estimate_bytes=memory.available_estimate_bytes,
            used_estimate_bytes=memory.used_estimate_bytes,
            compressed_bytes=memory.compressed_bytes,
            swap_used_bytes=_parse_macos_swap_used(
                _run_text(["sysctl", "-n", "vm.swapusage"], "swap usage")
            ),
        )
    if sys.platform.startswith("linux"):
        return _linux_memory()
    raise ResourceMonitorError(f"unsupported monitor platform: {platform.system()}")


def _validate_output_path(path: Path) -> Path:
    if not path.is_absolute() or path != path.resolve(strict=False):
        raise ResourceMonitorError(
            "output must be an absolute canonical path with no symlink"
        )
    parent = path.parent
    try:
        parent_item = parent.lstat()
    except OSError as exc:
        raise ResourceMonitorError("output parent must already exist") from exc
    if not stat.S_ISDIR(parent_item.st_mode) or stat.S_ISLNK(parent_item.st_mode):
        raise ResourceMonitorError("output parent must be a direct directory")
    return path


def _open_private_output(path: Path) -> TextIO:
    path = _validate_output_path(path)
    directory_flags = os.O_RDONLY
    directory_flags |= getattr(os, "O_DIRECTORY", 0)
    directory_flags |= getattr(os, "O_NOFOLLOW", 0)
    directory_fd = os.open(path.parent, directory_flags)
    try:
        parent_before = os.fstat(directory_fd)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        flags |= getattr(os, "O_NOFOLLOW", 0)
        file_fd = os.open(path.name, flags, 0o600, dir_fd=directory_fd)
        try:
            os.fchmod(file_fd, 0o600)
            item = os.fstat(file_fd)
            parent_after = os.fstat(directory_fd)
            if (
                not stat.S_ISREG(item.st_mode)
                or stat.S_IMODE(item.st_mode) != 0o600
                or item.st_nlink != 1
                or (parent_before.st_dev, parent_before.st_ino)
                != (parent_after.st_dev, parent_after.st_ino)
            ):
                raise ResourceMonitorError(
                    "output or its parent changed during private creation"
                )
        except BaseException:
            os.close(file_fd)
            raise
    except FileExistsError:
        raise ResourceMonitorError("output already exists; refusing overwrite") from None
    finally:
        os.close(directory_fd)
    return os.fdopen(
        file_fd, "w", buffering=1, encoding="utf-8", newline=""
    )


def _sample_mapping(
    *,
    root_pid: int,
    started: float,
    output_parent: Path,
    logical_cpu_count: int,
    macos_total_bytes: int | None,
) -> dict[str, object]:
    rows = _read_process_table()
    tree = _process_tree(rows, root_pid)
    memory = _memory_snapshot(macos_total_bytes)
    load_1m, load_5m, load_15m = os.getloadavg()
    tree_cpu = sum(row.cpu_percent for row in tree)
    system_cpu = sum(row.cpu_percent for row in rows)
    elapsed = monotonic() - started
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(
            timespec="milliseconds"
        ).replace("+00:00", "Z"),
        "elapsed_seconds": f"{elapsed:.3f}",
        "root_pid": root_pid,
        "root_alive": int(bool(tree)),
        "process_count": len(tree),
        "tree_cpu_percent_one_core": f"{tree_cpu:.3f}",
        "tree_cpu_percent_machine": f"{tree_cpu / logical_cpu_count:.3f}",
        "tree_rss_bytes": sum(row.rss_kib for row in tree) * 1024,
        "tree_vsz_bytes": sum(row.vsz_kib for row in tree) * 1024,
        "system_process_cpu_percent_sum": f"{system_cpu:.3f}",
        "system_process_cpu_percent_machine": (
            f"{system_cpu / logical_cpu_count:.3f}"
        ),
        "logical_cpu_count": logical_cpu_count,
        "load_1m": f"{load_1m:.3f}",
        "load_5m": f"{load_5m:.3f}",
        "load_15m": f"{load_15m:.3f}",
        "memory_total_bytes": memory.total_bytes,
        "memory_available_estimate_bytes": memory.available_estimate_bytes,
        "memory_used_estimate_bytes": memory.used_estimate_bytes,
        "memory_compressed_bytes": memory.compressed_bytes,
        "swap_used_bytes": memory.swap_used_bytes,
        "disk_free_bytes": shutil.disk_usage(output_parent).free,
    }


def monitor(
    *,
    root_pid: int,
    output_path: Path,
    interval_seconds: float,
    duration_seconds: float | None,
    child: subprocess.Popen[bytes] | None,
) -> MonitorSummary:
    interval = _bounded_float(
        interval_seconds,
        "sample interval",
        MIN_INTERVAL_SECONDS,
        MAX_INTERVAL_SECONDS,
    )
    duration = (
        None
        if duration_seconds is None
        else _bounded_float(
            duration_seconds,
            "monitor duration",
            MIN_INTERVAL_SECONDS,
            MAX_DURATION_SECONDS,
        )
    )
    logical_cpu_count = os.cpu_count() or 1
    if not 1 <= logical_cpu_count <= 4096:
        raise ResourceMonitorError("logical CPU count is invalid")
    macos_total_bytes = _macos_total_memory() if sys.platform == "darwin" else None
    started = monotonic()
    next_sample = started
    samples = 0
    peak_cpu = 0.0
    peak_rss = 0
    with _open_private_output(output_path) as output:
        writer = csv.DictWriter(output, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        while True:
            sample = _sample_mapping(
                root_pid=root_pid,
                started=started,
                output_parent=output_path.parent,
                logical_cpu_count=logical_cpu_count,
                macos_total_bytes=macos_total_bytes,
            )
            writer.writerow(sample)
            samples += 1
            peak_cpu = max(peak_cpu, float(sample["tree_cpu_percent_one_core"]))
            peak_rss = max(peak_rss, int(sample["tree_rss_bytes"]))
            now = monotonic()
            child_done = child is not None and child.poll() is not None
            target_gone = not bool(sample["root_alive"])
            duration_done = duration is not None and now - started >= duration
            if child_done or target_gone or duration_done:
                break
            next_sample += interval
            sleep(max(0.0, next_sample - monotonic()))
        output.flush()
        os.fsync(output.fileno())
    exit_code = child.wait() if child is not None else None
    return MonitorSummary(
        mode="command" if child is not None else "attach",
        root_pid=root_pid,
        samples=samples,
        elapsed_seconds=monotonic() - started,
        peak_tree_cpu_percent_one_core=peak_cpu,
        peak_tree_rss_bytes=peak_rss,
        target_exit_code=exit_code,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Record one PID tree or a literal argv command as private CSV; "
            "no shell is used."
        )
    )
    parser.add_argument("--pid", type=int, help="existing root process ID")
    parser.add_argument(
        "--output", required=True, type=Path, help="new absolute CSV path"
    )
    parser.add_argument(
        "--interval-seconds", type=float, default=1.0, help="0.2 through 60"
    )
    parser.add_argument(
        "--duration-seconds",
        type=float,
        help="attach-mode limit; omitted means monitor until target exit",
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="literal command after --; mutually exclusive with --pid",
    )
    return parser


def _target_from_args(
    args: argparse.Namespace,
) -> tuple[int, subprocess.Popen[bytes] | None]:
    command = list(args.command)
    if command[:1] == ["--"]:
        command = command[1:]
    if (args.pid is None) == (not command):
        raise ResourceMonitorError("provide exactly one of --pid or a command")
    if args.pid is not None:
        if type(args.pid) is not int or args.pid <= 0:
            raise ResourceMonitorError("pid must be a positive integer")
        if not _process_tree(_read_process_table(), args.pid):
            raise ResourceMonitorError("pid does not identify a running process")
        return args.pid, None
    if args.duration_seconds is not None:
        raise ResourceMonitorError(
            "duration is attach-only; command monitoring ends with the command"
        )
    try:
        child = subprocess.Popen(command, shell=False)
    except (OSError, ValueError) as exc:
        raise ResourceMonitorError(f"cannot start monitored command: {exc}") from exc
    return child.pid, child


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    child: subprocess.Popen[bytes] | None = None
    try:
        interval = _bounded_float(
            args.interval_seconds,
            "sample interval",
            MIN_INTERVAL_SECONDS,
            MAX_INTERVAL_SECONDS,
        )
        duration = (
            None
            if args.duration_seconds is None
            else _bounded_float(
                args.duration_seconds,
                "monitor duration",
                MIN_INTERVAL_SECONDS,
                MAX_DURATION_SECONDS,
            )
        )
        _validate_output_path(args.output)
        root_pid, child = _target_from_args(args)
        summary = monitor(
            root_pid=root_pid,
            output_path=args.output,
            interval_seconds=interval,
            duration_seconds=duration,
            child=child,
        )
    except KeyboardInterrupt:
        if child is not None and child.poll() is None:
            child.send_signal(signal.SIGINT)
            child.wait()
        print("error: resource monitoring interrupted", file=sys.stderr)
        return 130
    except ResourceMonitorError as exc:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait()
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(summary.to_mapping(), sort_keys=True, separators=(",", ":")),
        file=sys.stderr,
    )
    return summary.target_exit_code or 0


if __name__ == "__main__":
    raise SystemExit(main())
