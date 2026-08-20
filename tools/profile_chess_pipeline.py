#!/usr/bin/env python3
"""Plan or run bounded, local-only profiles of the chess source-binding audit.

This is deliberately an operator tool, not part of the probability_lab package.
It never accepts an arbitrary command: the only non-smoke target is the
read-only ``audit-chess-candidate-expansion-sources`` CLI action.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import stat
import subprocess
import sys
from typing import Sequence


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOOL_DIRECTORY = REPOSITORY_ROOT / "work" / "profiling-tools-venv" / "bin"
SMOKE_TARGET = REPOSITORY_ROOT / "tools" / "profile_smoke_target.py"
MAX_TIMEOUT_SECONDS = 900
MIN_TIMEOUT_SECONDS = 1
PROFILE_MODES = ("py-spy", "memray", "scalene", "cprofile")


class ProfilePlanError(ValueError):
    """The requested operator profile would cross a safety boundary."""


class ProfileToolUnavailable(ProfilePlanError):
    """An optional profiler executable is not installed for an execute run."""


@dataclass(frozen=True, slots=True)
class FileIdentity:
    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int


@dataclass(frozen=True, slots=True)
class DirectoryIdentity:
    device: int
    inode: int


@dataclass(frozen=True, slots=True)
class ProfileRequest:
    mode: str
    output_directory: Path
    manifest_path: Path | None
    execute: bool
    create_output_directory: bool
    smoke: bool
    timeout_seconds: int
    tool_directory: Path


@dataclass(frozen=True, slots=True)
class ProfilePlan:
    mode: str
    command: tuple[str, ...]
    artifact_name: str
    smoke: bool
    timeout_seconds: int
    executable: Path | None

    def to_public_mapping(self) -> dict[str, object]:
        """Return a stdout-safe plan; paths and command arguments are private."""

        return {
            "artifact_name": self.artifact_name,
            "dry_run": True,
            "executable_available": self.executable is not None,
            "mode": self.mode,
            "network_engine_acquisition": "disabled-by-fixed-command",
            "smoke": self.smoke,
            "timeout_seconds": self.timeout_seconds,
        }


def _absolute_direct_path(path: Path, label: str, *, must_exist: bool) -> Path:
    if not isinstance(path, Path) or not path.is_absolute():
        raise ProfilePlanError(f"{label} must be an absolute path")
    if path != path.resolve(strict=False):
        raise ProfilePlanError(f"{label} must be canonical and contain no symlink")

    cursor = Path(path.anchor)
    for part in path.parts[1:]:
        cursor /= part
        try:
            item = cursor.lstat()
        except FileNotFoundError:
            if must_exist:
                raise ProfilePlanError(f"{label} must exist") from None
            break
        if stat.S_ISLNK(item.st_mode):
            raise ProfilePlanError(f"{label} must not traverse a symlink")
    if must_exist and not path.exists():
        raise ProfilePlanError(f"{label} must exist")
    return path


def _direct_regular_file(path: Path, label: str) -> FileIdentity:
    _absolute_direct_path(path, label, must_exist=True)
    item = path.lstat()
    if not stat.S_ISREG(item.st_mode) or item.st_nlink != 1:
        raise ProfilePlanError(f"{label} must be a direct singly-linked regular file")
    return FileIdentity(item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns, item.st_ctime_ns)


def _direct_directory(path: Path, label: str) -> DirectoryIdentity:
    _absolute_direct_path(path, label, must_exist=True)
    item = path.lstat()
    if not stat.S_ISDIR(item.st_mode):
        raise ProfilePlanError(f"{label} must be a direct directory")
    if stat.S_IMODE(item.st_mode) != 0o700:
        raise ProfilePlanError(f"{label} must have mode 0700")
    return DirectoryIdentity(item.st_dev, item.st_ino)


def _assert_same_file(path: Path, expected: FileIdentity, label: str) -> None:
    observed = _direct_regular_file(path, label)
    if observed != expected:
        raise ProfilePlanError(f"{label} changed or was rebound during profiling")


def _assert_same_directory(path: Path, expected: DirectoryIdentity, label: str) -> None:
    observed = _direct_directory(path, label)
    if observed != expected:
        raise ProfilePlanError(f"{label} was rebound during profiling")


def _tool_name(mode: str) -> str | None:
    return {"py-spy": "py-spy", "memray": "memray", "scalene": "scalene", "cprofile": None}[mode]


def _find_executable(mode: str, tool_directory: Path) -> Path | None:
    name = _tool_name(mode)
    if name is None:
        candidate = Path(sys.executable).resolve()
    else:
        candidate = tool_directory / name
        if not (candidate.is_file() and os.access(candidate, os.X_OK)):
            located = shutil.which(name)
            if located is None:
                return None
            candidate = Path(located).resolve()
        else:
            candidate = candidate.resolve()
    _absolute_direct_path(candidate, "profiler executable", must_exist=True)
    item = candidate.lstat()
    if not stat.S_ISREG(item.st_mode) or not os.access(candidate, os.X_OK):
        raise ProfileToolUnavailable("profiler executable is not a direct executable file")
    return candidate


def _artifact_name(mode: str) -> str:
    return {
        "py-spy": "cpu.svg",
        "memray": "memory.bin",
        "scalene": "scalene.json",
        "cprofile": "calls.pstats",
    }[mode]


def _py_spy_requires_manual_macos_run() -> bool:
    """Do not execute an elevated third-party tracer from this wrapper."""

    return sys.platform == "darwin"


def _target_command(request: ProfileRequest) -> list[str]:
    if request.smoke:
        return [sys.executable, str(SMOKE_TARGET)]
    assert request.manifest_path is not None
    return [
        sys.executable,
        "-m",
        "probability_lab",
        "audit-chess-candidate-expansion-sources",
        "--manifest",
        str(request.manifest_path),
    ]


def _command_for(
    request: ProfileRequest, executable: Path | None, artifact: Path
) -> tuple[str, ...]:
    target = _target_command(request)
    if request.mode == "cprofile":
        return tuple(
            [
                sys.executable,
                "-m",
                "cProfile",
                "-o",
                str(artifact),
                *target[1:],
            ]
        )
    if executable is None:
        return ()
    if request.mode == "py-spy":
        return tuple(
            [
                str(executable),
                "record",
                "--output",
                str(artifact),
                "--duration",
                str(request.timeout_seconds),
                "--rate",
                "100",
                "--",
                *target,
            ]
        )
    if request.mode == "memray":
        if request.smoke:
            return tuple([str(executable), "run", "--output", str(artifact), str(SMOKE_TARGET)])
        return tuple(
            [
                str(executable),
                "run",
                "--output",
                str(artifact),
                "-m",
                "probability_lab",
                *target[3:],
            ]
        )
    if request.smoke:
        return tuple(
            [str(executable), "run", "--outfile", str(artifact), str(SMOKE_TARGET)]
        )
    return tuple(
        [
            str(executable),
            "run",
            "--outfile",
            str(artifact),
            sys.executable,
            "---",
            "-m",
            "probability_lab",
            *target[3:],
        ]
    )


def build_profile_plan(request: ProfileRequest) -> ProfilePlan:
    if request.mode not in PROFILE_MODES:
        raise ProfilePlanError("profile mode is unsupported")
    if not MIN_TIMEOUT_SECONDS <= request.timeout_seconds <= MAX_TIMEOUT_SECONDS:
        raise ProfilePlanError(
            f"timeout_seconds must be between {MIN_TIMEOUT_SECONDS} and {MAX_TIMEOUT_SECONDS}"
        )
    _absolute_direct_path(request.output_directory, "output directory", must_exist=False)
    _absolute_direct_path(request.tool_directory, "tool directory", must_exist=False)
    if request.smoke:
        if request.manifest_path is not None:
            raise ProfilePlanError("smoke mode must not receive a manifest")
        if not SMOKE_TARGET.is_file():
            raise ProfilePlanError("fixed smoke target is missing")
    elif request.manifest_path is None:
        raise ProfilePlanError("--manifest is required except for --smoke")
    else:
        _direct_regular_file(request.manifest_path, "manifest")
    executable = _find_executable(request.mode, request.tool_directory)
    return ProfilePlan(
        mode=request.mode,
        command=_command_for(
            request, executable, request.output_directory / _artifact_name(request.mode)
        ),
        artifact_name=_artifact_name(request.mode),
        smoke=request.smoke,
        timeout_seconds=request.timeout_seconds,
        executable=executable,
    )


def _prepare_run_directory(
    request: ProfileRequest,
) -> tuple[Path, DirectoryIdentity, DirectoryIdentity]:
    root = request.output_directory
    if root.exists():
        if request.create_output_directory:
            raise ProfilePlanError("output directory already exists; omit --create-output-dir")
        identity = _direct_directory(root, "output directory")
    else:
        if not request.create_output_directory:
            raise ProfilePlanError(
                "output directory does not exist; use --create-output-dir explicitly"
            )
        root.mkdir(mode=0o700, parents=False)
        os.chmod(root, 0o700)
        identity = _direct_directory(root, "output directory")
    run_directory = root / f"profile-run-{secrets.token_hex(16)}"
    run_directory.mkdir(mode=0o700)
    os.chmod(run_directory, 0o700)
    run_identity = _direct_directory(run_directory, "profile run directory")
    return run_directory, identity, run_identity


def _probe_version(executable: Path) -> str:
    completed = subprocess.run(
        [str(executable), "--version"],
        check=False,
        capture_output=True,
        text=True,
        timeout=5,
        shell=False,
    )
    text = (completed.stdout or completed.stderr).strip().splitlines()
    if completed.returncode != 0 or not text:
        raise ProfileToolUnavailable("profiler version probe failed")
    return text[0]


def _run_bounded(command: tuple[str, ...], environment: dict[str, str], timeout: int) -> subprocess.CompletedProcess[str]:
    """Run a fixed argv command and terminate its whole session on timeout."""

    process = subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        shell=False,
        cwd=REPOSITORY_ROOT,
        env=environment,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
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
        raise ProfilePlanError("profile timeout reached; profiling process group terminated") from None
    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


def execute_profile(request: ProfileRequest) -> dict[str, object]:
    if not request.execute:
        raise ProfilePlanError("execution requires --execute")
    if os.geteuid() == 0:
        raise ProfileToolUnavailable(
            "profile wrapper must run as an unprivileged operator; elevated execution is refused"
        )
    plan = build_profile_plan(request)
    if plan.executable is None or not plan.command:
        raise ProfileToolUnavailable(
            f"{_tool_name(request.mode)} is unavailable; install it in "
            f"{request.tool_directory} or make it available on PATH"
        )
    if request.mode == "py-spy" and _py_spy_requires_manual_macos_run():
        raise ProfileToolUnavailable(
            "py-spy record on macOS is outside this wrapper's trust boundary; run it manually"
        )
    manifest_identity = (
        None
        if request.smoke
        else _direct_regular_file(request.manifest_path, "manifest")  # type: ignore[arg-type]
    )
    run_directory, output_identity, run_identity = _prepare_run_directory(request)
    artifact = run_directory / plan.artifact_name
    command = _command_for(request, plan.executable, artifact)
    environment = dict(os.environ)
    environment.update({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"})
    previous_umask = os.umask(0o077)
    completed: subprocess.CompletedProcess[str] | None = None
    execution_error: ProfilePlanError | None = None
    version = "unavailable"
    try:
        version = _probe_version(plan.executable)
        completed = _run_bounded(command, environment, request.timeout_seconds + 15)
    except OSError as exc:
        execution_error = ProfileToolUnavailable("profiler executable could not be launched")
        execution_error.__cause__ = exc
    except ProfilePlanError as exc:
        execution_error = exc
    finally:
        os.umask(previous_umask)
    _assert_same_directory(request.output_directory, output_identity, "output directory")
    _assert_same_directory(run_directory, run_identity, "profile run directory")
    if manifest_identity is not None:
        _assert_same_file(request.manifest_path, manifest_identity, "manifest")  # type: ignore[arg-type]
    if execution_error is not None:
        raise execution_error
    assert completed is not None
    if completed.returncode != 0:
        raise ProfilePlanError("profiler exited without a successful capture")
    try:
        artifact_identity = _direct_regular_file(artifact, "profile artifact")
    except ProfilePlanError as exc:
        raise ProfilePlanError("profiler did not produce a direct mode-0600 artifact") from exc
    artifact_item = artifact.lstat()
    if stat.S_IMODE(artifact_item.st_mode) != 0o600 or artifact_identity.inode != artifact_item.st_ino:
        raise ProfilePlanError("profiler did not produce a direct mode-0600 artifact")
    return {
        "artifact": str(artifact),
        "artifact_mode": "0600",
        "exit_code": completed.returncode,
        "mode": request.mode,
        "profiler_version": version,
        "smoke": request.smoke,
    }


def _request_from_args(args: argparse.Namespace) -> ProfileRequest:
    manifest = Path(args.manifest) if args.manifest else None
    return ProfileRequest(
        mode=args.mode,
        output_directory=Path(args.output_dir),
        manifest_path=manifest,
        execute=args.execute,
        create_output_directory=args.create_output_dir,
        smoke=args.smoke,
        timeout_seconds=args.timeout_seconds,
        tool_directory=Path(args.tool_dir),
    )


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=PROFILE_MODES, default="py-spy")
    parser.add_argument("--manifest", help="absolute direct frozen manifest (not for --smoke)")
    parser.add_argument("--output-dir", required=True, help="absolute mode-0700 profile root")
    parser.add_argument("--tool-dir", default=str(DEFAULT_TOOL_DIRECTORY))
    parser.add_argument("--timeout-seconds", type=int, default=120)
    parser.add_argument("--smoke", action="store_true", help="profile only a fixed synthetic target")
    parser.add_argument("--execute", action="store_true", help="run the profiler; otherwise plan only")
    parser.add_argument("--create-output-dir", action="store_true", help="create the 0700 output root")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argument_parser().parse_args(argv)
    request = _request_from_args(args)
    try:
        if request.execute:
            print(json.dumps(execute_profile(request), sort_keys=True))
        else:
            print(json.dumps(build_profile_plan(request).to_public_mapping(), sort_keys=True))
    except ProfilePlanError as exc:
        raise SystemExit(f"profile setup rejected: {exc}") from exc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
