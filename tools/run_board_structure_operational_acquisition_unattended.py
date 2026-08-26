#!/usr/bin/env python3
"""Launch and inspect one unattended bounded Chess.com acquisition run.

This is private operator housekeeping.  Its status files are not source
evidence and never substitute for the existing runner's exact bundle replay.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import secrets
import shutil
import stat
import subprocess
import sys
from time import monotonic
from typing import Iterator, Mapping


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from probability_lab.board_structure_operational_acquisition_handoff import (
    build_board_structure_operational_acquisition_handoff_from_file,
)
from probability_lab.board_structure_operational_acquisition_runner import (
    MAXIMUM_SOURCE_STORE_BYTES,
    MAXIMUM_UNITS_PER_RUN,
    BoardStructureOperationalAcquisitionRunResult,
    execute_board_structure_operational_acquisition_run,
)
from probability_lab.board_structure_operational_reference import (
    BoardStructureOperationalReferenceSummary,
    build_board_structure_operational_reference,
)
from probability_lab.candidate_expansion_acquisition import (
    CandidateExpansionAcquisitionPermissions,
)
from probability_lab.chesscom import ChessComHttpClient
from probability_lab.chesscom_variant_quarantine import (
    ChessComStandardSubsetCollector,
    ChessComStandardSubsetEvidenceStore,
)
from probability_lab.cohort_source_universe_v2 import (
    _snapshot_manifest_and_generations,
    build_cohort_source_chunk_plan_v2_from_file,
)
from probability_lab.performance import MAX_CHESSCOM_RAW_OBSERVATION_BYTES
from probability_lab.domain import utc_text


VERSION = "chess-board-structure-operational-acquisition-supervisor-v1"
MAX_STATE_BYTES = 1024 * 1024
ACTIVE_STATES = {"launching", "running"}


class UnattendedAcquisitionError(ValueError):
    """The unattended operator request or private state is unsafe."""


@dataclass(frozen=True, slots=True)
class _CoreResult:
    acquisition: BoardStructureOperationalAcquisitionRunResult
    operational_reference: Mapping[str, object]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace(
        "+00:00", "Z"
    )


def _json_bytes(value: Mapping[str, object]) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        + "\n"
    ).encode("utf-8")


def _directory(path: Path, label: str, *, mode: int | None = None) -> Path:
    if not path.is_absolute() or path != path.resolve(strict=True):
        raise UnattendedAcquisitionError(f"{label} must be a canonical absolute path")
    item = path.lstat()
    if (
        not stat.S_ISDIR(item.st_mode)
        or stat.S_ISLNK(item.st_mode)
        or item.st_uid != os.geteuid()
        or bool(stat.S_IMODE(item.st_mode) & 0o022)
        or (mode is not None and stat.S_IMODE(item.st_mode) != mode)
    ):
        raise UnattendedAcquisitionError(f"{label} is not a private direct directory")
    return path


def _file(path: Path, label: str, *, maximum: int = MAX_STATE_BYTES) -> Path:
    if not path.is_absolute() or path != path.resolve(strict=True):
        raise UnattendedAcquisitionError(f"{label} must be a canonical absolute path")
    item = path.lstat()
    if (
        not stat.S_ISREG(item.st_mode)
        or stat.S_ISLNK(item.st_mode)
        or item.st_uid != os.geteuid()
        or bool(stat.S_IMODE(item.st_mode) & 0o022)
        or not 1 <= item.st_size <= maximum
    ):
        raise UnattendedAcquisitionError(f"{label} is not a bounded direct file")
    return path


def _write_new(path: Path, raw: bytes) -> None:
    if not 1 <= len(raw) <= MAX_STATE_BYTES:
        raise UnattendedAcquisitionError("private status exceeds its byte bound")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags, 0o600)
    except OSError as exc:
        raise UnattendedAcquisitionError("private status could not be created") from exc
    try:
        os.fchmod(descriptor, 0o600)
        offset = 0
        while offset < len(raw):
            offset += os.write(descriptor, raw[offset:])
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _replace(path: Path, value: Mapping[str, object]) -> None:
    temporary = path.parent / f".{path.name}.{secrets.token_hex(8)}.tmp"
    _write_new(temporary, _json_bytes(value))
    try:
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _read(path: Path) -> dict[str, object]:
    raw = _file(path, "private status").read_bytes()
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise UnattendedAcquisitionError("private status is malformed") from exc
    if type(value) is not dict:
        raise UnattendedAcquisitionError("private status must be an object")
    return value


@contextmanager
def _lock(path: Path) -> Iterator[None]:
    flags = os.O_RDWR | os.O_CREAT
    flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags, 0o600)
    try:
        os.fchmod(descriptor, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise UnattendedAcquisitionError(
                "another unattended acquisition is active"
            ) from None
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _git_state(root: Path) -> tuple[str, bool]:
    def run(*arguments: str) -> str:
        try:
            completed = subprocess.run(
                ["git", "-C", str(root), *arguments],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
                timeout=15,
                shell=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise UnattendedAcquisitionError("repository state is unavailable") from exc
        if completed.returncode != 0:
            raise UnattendedAcquisitionError("repository state is unavailable")
        return completed.stdout.strip()

    revision = run("rev-parse", "HEAD")
    if len(revision) != 40 or any(character not in "0123456789abcdef" for character in revision):
        raise UnattendedAcquisitionError("repository revision is malformed")
    return revision, not bool(run("status", "--porcelain=v1"))


def _manual_runner_active() -> bool:
    try:
        completed = subprocess.run(
            ["pgrep", "-f", "[r]un_board_structure_operational_acquisition[.]py"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=5,
            shell=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise UnattendedAcquisitionError("active-run inspection failed") from exc
    if completed.returncode not in (0, 1):
        raise UnattendedAcquisitionError("active-run inspection failed")
    return completed.returncode == 0


def _snapshot_digest(snapshot: object) -> str:
    rows = getattr(snapshot, "generation_rows")

    def portable(value: object) -> object:
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, tuple):
            return [portable(item) for item in value]
        return value

    raw = json.dumps(portable(rows), separators=(",", ":"), sort_keys=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _latest(state_root: Path) -> tuple[Path, dict[str, object]] | None:
    pointer = state_root / "latest.json"
    if not pointer.exists():
        return None
    run_id = _read(pointer).get("run_id")
    if type(run_id) is not str or not run_id.startswith("run-") or "/" in run_id:
        raise UnattendedAcquisitionError("latest-run pointer is invalid")
    run_directory = _directory(state_root / run_id, "run directory", mode=0o700)
    return run_directory, _read(run_directory / "status.json")


def _launch_tmux(run_directory: Path, session_name: str) -> None:
    tmux = shutil.which("tmux")
    if tmux is None:
        raise UnattendedAcquisitionError("tmux is required for detached execution")
    environment = {
        key: value
        for key, value in os.environ.items()
        if key
        not in {
            "PROBABILITY_LAB_CHESSCOM_CONTACT",
            "PYTHONHOME",
            "PYTHONINSPECT",
            "PYTHONSTARTUP",
            "PYTHONUSERBASE",
        }
    }
    environment.update(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTHONWARNINGS": "error::ResourceWarning",
        }
    )
    command = [
        tmux,
        "new-session",
        "-d",
        "-s",
        session_name,
        "-c",
        str(REPOSITORY_ROOT),
        str(Path(sys.executable).resolve(strict=True)),
        str(Path(__file__).resolve(strict=True)),
        "_worker",
        "--run-directory",
        str(run_directory),
    ]
    completed = subprocess.run(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
        timeout=15,
        shell=False,
        env=environment,
    )
    if completed.returncode != 0:
        raise UnattendedAcquisitionError("detached tmux launch failed")


def _tmux_session_exists(session_name: object) -> bool:
    if type(session_name) is not str or not session_name.startswith("chess-acq-"):
        raise UnattendedAcquisitionError("active tmux session identity is invalid")
    tmux = shutil.which("tmux")
    if tmux is None:
        raise UnattendedAcquisitionError("tmux is required for run-state inspection")
    completed = subprocess.run(
        [tmux, "has-session", "-t", session_name],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
        timeout=5,
        shell=False,
    )
    if completed.returncode not in (0, 1):
        raise UnattendedAcquisitionError("active tmux session could not be inspected")
    return completed.returncode == 0


def start(
    *,
    manifest: Path,
    output_root: Path,
    state_root: Path,
    maximum_units: int,
    live_source: bool,
    write_sources: bool,
    contact: str | None,
) -> dict[str, object]:
    if not sys.platform.startswith("linux"):
        raise UnattendedAcquisitionError("unattended launch is Linux-only")
    if type(maximum_units) is not int or not 1 <= maximum_units <= MAXIMUM_UNITS_PER_RUN:
        raise UnattendedAcquisitionError("maximum units must be from one through three")
    if live_source != write_sources:
        raise UnattendedAcquisitionError(
            "live execution requires network and source-write permission"
        )
    if live_source:
        if type(contact) is not str or not contact.strip() or "\n" in contact:
            raise UnattendedAcquisitionError("live execution requires a valid contact")
    elif contact is not None:
        raise UnattendedAcquisitionError("dry run must not receive a contact")
    manifest = _file(manifest, "manifest")
    output_root = _directory(output_root, "output root", mode=0o700)
    state_root = _directory(state_root, "state root", mode=0o700)
    revision, clean = _git_state(REPOSITORY_ROOT)
    if not clean:
        raise UnattendedAcquisitionError("unattended execution requires a clean checkout")
    if _manual_runner_active():
        raise UnattendedAcquisitionError("a manual acquisition runner is already active")
    required_free_bytes = maximum_units * (
        MAXIMUM_SOURCE_STORE_BYTES + 2 * MAX_CHESSCOM_RAW_OBSERVATION_BYTES
    )
    if live_source and shutil.disk_usage(output_root).free < required_free_bytes:
        raise UnattendedAcquisitionError(
            "output filesystem lacks worst-case space for the bounded run"
        )
    with _lock(state_root / "launch.lock"):
        previous = _latest(state_root)
        if previous is not None and previous[1].get("state") in ACTIVE_STATES:
            previous_run, previous_status = previous
            if _tmux_session_exists(previous_status.get("tmux_session")):
                raise UnattendedAcquisitionError("an unattended run is already active")
            with _lock(state_root / "worker.lock"):
                previous_status.update(
                    state="interrupted-resumable", updated_at_utc=_now()
                )
                _replace(previous_run / "status.json", previous_status)
                (previous_run / "contact.txt").unlink(missing_ok=True)
        run_id = datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%SZ-") + secrets.token_hex(8)
        run_directory = state_root / run_id
        run_directory.mkdir(mode=0o700)
        os.chmod(run_directory, 0o700)
        session_name = f"chess-acq-{run_id[-16:]}"
        spec = {
            "contact_filename": "contact.txt" if live_source else None,
            "created_at_utc": _now(),
            "live_source": live_source,
            "manifest": str(manifest),
            "maximum_units": maximum_units,
            "output_root": str(output_root),
            "repository_revision": revision,
            "run_id": run_id,
            "version": VERSION,
            "write_sources": write_sources,
        }
        _write_new(run_directory / "spec.json", _json_bytes(spec))
        if contact is not None:
            _write_new(run_directory / "contact.txt", (contact + "\n").encode())
        status = {
            "mode": "live" if live_source else "dry-run",
            "result_filename": None,
            "run_id": run_id,
            "state": "launching",
            "tmux_session": session_name,
            "updated_at_utc": _now(),
            "version": VERSION,
            "worker_pid": None,
        }
        _write_new(run_directory / "status.json", _json_bytes(status))
        pointer = {"run_id": run_id}
        if (state_root / "latest.json").exists():
            _replace(state_root / "latest.json", pointer)
        else:
            _write_new(state_root / "latest.json", _json_bytes(pointer))
        try:
            _launch_tmux(run_directory, session_name)
        except BaseException:
            if contact is not None:
                (run_directory / "contact.txt").unlink(missing_ok=True)
            status["state"] = "failed-closed"
            status["updated_at_utc"] = _now()
            _replace(run_directory / "status.json", status)
            raise
    return _read(run_directory / "status.json")


def _unavailable_reference_summary(
    handoff: object,
) -> dict[str, object]:
    return {
        "claim_boundary": {
            "compact_operator_summary_only": True,
            "evidence_authority": False,
            "full_player_game_vectors_persisted": False,
            "historical_operational_repairs": 0,
        },
        "handoff_id": getattr(handoff, "handoff_id"),
        "source_plan_v2_id": getattr(handoff, "source_plan_v2_id"),
        "status": "not-available-no-completed-store",
    }


def _reference_operator_summary(
    value: BoardStructureOperationalReferenceSummary,
    handoff: object,
) -> dict[str, object]:
    global_statistics = value.statistics.global_statistics
    statistics_by_player = {
        item.player_id: item for item in value.statistics.players
    }
    coverage_by_player = {item.player_id: item for item in value.player_coverage}
    unit_counts: dict[str, list[int]] = {}
    for item in value.units:
        counts = unit_counts.setdefault(item.player_id, [0, 0])
        counts[0] += 1
        counts[1] += item.status == "completed"
    planned_players = sorted(
        {
            item.source_unit.player_id
            for item in getattr(handoff, "units")
        }
    )
    highlights: list[dict[str, object]] = []
    for player_id in planned_players:
        player_statistics = statistics_by_player.get(player_id)
        player_coverage = coverage_by_player.get(player_id)
        source_units = unit_counts.get(player_id, [0, 0])
        highlights.append(
            {
                "black_game_count": (
                    0 if player_statistics is None else player_statistics.black_game_count
                ),
                "complete_10_game_all_color_window": (
                    False
                    if player_coverage is None
                    else player_coverage.complete_10_game_all_color_window
                ),
                "complete_10_game_black_window": (
                    False
                    if player_coverage is None
                    else player_coverage.complete_10_game_black_window
                ),
                "complete_10_game_white_window": (
                    False
                    if player_coverage is None
                    else player_coverage.complete_10_game_white_window
                ),
                "completed_source_unit_count": source_units[1],
                "distinct_opponent_count": (
                    0
                    if player_statistics is None
                    else player_statistics.distinct_opponent_count
                ),
                "draw_count": (
                    0 if player_statistics is None else player_statistics.draw_count
                ),
                "game_count": (
                    0 if player_statistics is None else player_statistics.game_count
                ),
                "largest_opponent_game_share_ppm": (
                    None
                    if player_statistics is None
                    else player_statistics.largest_opponent_game_share_ppm
                ),
                "loss_count": (
                    0 if player_statistics is None else player_statistics.loss_count
                ),
                "player_id": player_id,
                "score_rate_ppm": (
                    None
                    if player_statistics is None
                    else player_statistics.score_rate_ppm
                ),
                "source_unit_count": source_units[0],
                "white_game_count": (
                    0 if player_statistics is None else player_statistics.white_game_count
                ),
                "win_count": (
                    0 if player_statistics is None else player_statistics.win_count
                ),
            }
        )
    return {
        "claim_boundary": {
            "board_metrics_are_postgame_mechanical_descriptions": True,
            "compact_operator_summary_only": True,
            "effective_sample_size_model_probability_or_score": False,
            "evidence_authority": False,
            "full_player_game_vectors_persisted": False,
            "historical_operational_repairs": 0,
            "outcomes_are_retrospective_descriptions_only": True,
            "strictly_future_target_required": True,
            "style_intent_skill_quality_or_causality": False,
        },
        "coverage": value.coverage.to_mapping(),
        "descriptive_metric_registry_id": (
            value.statistics.descriptive_metric_registry_id
        ),
        "global_statistics": {
            "black_win_game_count": global_statistics.black_win_game_count,
            "distinct_player_count": global_statistics.distinct_player_count,
            "draw_game_count": global_statistics.draw_game_count,
            "game_count": global_statistics.game_count,
            "largest_pair_game_count": global_statistics.largest_pair_game_count,
            "largest_pair_game_share_ppm": (
                global_statistics.largest_pair_game_share_ppm
            ),
            "largest_pair_player_ids": list(
                global_statistics.largest_pair_player_ids
            ),
            "largest_player_exposure_share_ppm": (
                global_statistics.largest_player_exposure_share_ppm
            ),
            "largest_player_game_count": global_statistics.largest_player_game_count,
            "largest_player_game_share_ppm": (
                global_statistics.largest_player_game_share_ppm
            ),
            "largest_player_id": global_statistics.largest_player_id,
            "pair_hhi_ppm": global_statistics.pair_hhi_ppm,
            "player_exposure_hhi_ppm": global_statistics.player_exposure_hhi_ppm,
            "player_game_count": global_statistics.player_game_count,
            "unordered_pair_count": global_statistics.unordered_pair_count,
            "utc_day_count": global_statistics.utc_day_count,
            "white_win_game_count": global_statistics.white_win_game_count,
        },
        "handoff_id": value.handoff_id,
        "planned_player_highlights": highlights,
        "reference_ready_after_utc": utc_text(value.reference_ready_after_utc),
        "source_plan_v2_id": value.source_plan_v2_id,
        "status": "ready",
    }


def _core(spec: Mapping[str, object], contact: str | None) -> _CoreResult:
    manifest = Path(str(spec["manifest"]))
    source_plan = build_cohort_source_chunk_plan_v2_from_file(manifest)
    handoff = build_board_structure_operational_acquisition_handoff_from_file(
        manifest, source_plan=source_plan
    )
    live = spec["live_source"] is True

    def factory(player: str, store: Path) -> ChessComStandardSubsetCollector:
        if contact is None:
            raise UnattendedAcquisitionError("live contact is unavailable")
        return ChessComStandardSubsetCollector(
            ChessComHttpClient(live=True, contact=contact),
            ChessComStandardSubsetEvidenceStore(store),
        )

    acquisition = execute_board_structure_operational_acquisition_run(
        handoff,
        output_root=Path(str(spec["output_root"])),
        maximum_units=int(spec["maximum_units"]),
        permissions=CandidateExpansionAcquisitionPermissions(
            allow_source_writes=live, allow_network=live
        ),
        collector_factory=factory if live else None,
    )
    if acquisition.completed_unit_count_after_run == 0:
        reference = _unavailable_reference_summary(handoff)
    else:
        full_reference = build_board_structure_operational_reference(
            handoff,
            output_root=Path(str(spec["output_root"])),
        )
        reference = _reference_operator_summary(full_reference, handoff)
    return _CoreResult(
        acquisition=acquisition,
        operational_reference=reference,
    )


def worker(run_directory: Path) -> int:
    run_directory = _directory(run_directory, "run directory", mode=0o700)
    spec = _read(run_directory / "spec.json")
    if spec.get("version") != VERSION or spec.get("run_id") != run_directory.name:
        raise UnattendedAcquisitionError("run specification identity is invalid")
    contact: str | None = None
    status = _read(run_directory / "status.json")
    started = monotonic()
    usage_before = resource.getrusage(resource.RUSAGE_SELF)
    try:
        with _lock(run_directory.parent / "worker.lock"):
            status.update(state="running", worker_pid=os.getpid(), updated_at_utc=_now())
            _replace(run_directory / "status.json", status)
            if spec.get("contact_filename") is not None:
                contact_path = _file(run_directory / "contact.txt", "contact", maximum=512)
                contact = contact_path.read_text(encoding="utf-8").rstrip("\n")
                contact_path.unlink()
            revision_before, clean_before = _git_state(REPOSITORY_ROOT)
            if not clean_before or revision_before != spec.get("repository_revision"):
                raise UnattendedAcquisitionError("checkout changed after launch")
            manifest = Path(str(spec["manifest"]))
            before = _snapshot_manifest_and_generations(manifest)
            result = _core(spec, contact)
            after = _snapshot_manifest_and_generations(manifest)
            revision_after, clean_after = _git_state(REPOSITORY_ROOT)
            if (
                before.manifest_bytes != after.manifest_bytes
                or before.generation_rows != after.generation_rows
            ):
                raise UnattendedAcquisitionError("frozen source generation changed during the run")
            if not clean_after or revision_after != revision_before:
                raise UnattendedAcquisitionError("checkout changed during the run")
            usage = resource.getrusage(resource.RUSAGE_SELF)
            rss_scale = 1024 if platform.system() == "Linux" else 1
            report = {
                "claim_boundary": {
                    "evidence_authority": False,
                    "operator_status_only": True,
                },
                "cpu_seconds": round(
                    usage.ru_utime
                    + usage.ru_stime
                    - usage_before.ru_utime
                    - usage_before.ru_stime,
                    6,
                ),
                "elapsed_seconds": round(monotonic() - started, 3),
                "finished_at_utc": _now(),
                "manifest_sha256": hashlib.sha256(before.manifest_bytes).hexdigest(),
                "peak_rss_bytes": int(usage.ru_maxrss * rss_scale),
                "repository_revision": revision_after,
                "run_id": spec["run_id"],
                "operational_reference": result.operational_reference,
                "run_result": result.acquisition.to_mapping(),
                "source_generation_sha256": _snapshot_digest(before),
                "source_unchanged": True,
                "version": VERSION,
            }
            raw = _json_bytes(report)
            _write_new(run_directory / "result.json", raw)
            status.update(
                state="completed",
                result_filename="result.json",
                result_sha256=hashlib.sha256(raw).hexdigest(),
                result_byte_count=len(raw),
                updated_at_utc=_now(),
            )
            _replace(run_directory / "status.json", status)
            return 0
    except BaseException as exc:
        if spec.get("contact_filename") is not None:
            (run_directory / "contact.txt").unlink(missing_ok=True)
        message = str(exc).replace(contact, "[redacted]") if contact else str(exc)
        failure = {
            "error": message[:2048],
            "error_type": type(exc).__name__,
            "failed_at_utc": _now(),
            "run_id": spec.get("run_id"),
            "version": VERSION,
        }
        raw = _json_bytes(failure)
        try:
            _write_new(run_directory / "failure.json", raw)
            status.update(
                result_filename="failure.json",
                result_sha256=hashlib.sha256(raw).hexdigest(),
                result_byte_count=len(raw),
            )
        except BaseException:
            pass
        status.update(state="failed-closed", updated_at_utc=_now())
        try:
            _replace(run_directory / "status.json", status)
        except BaseException:
            pass
        return 1


def status(state_root: Path) -> dict[str, object]:
    state_root = _directory(state_root, "state root", mode=0o700)
    latest = _latest(state_root)
    if latest is None:
        raise UnattendedAcquisitionError("no unattended run exists")
    run_directory, value = latest
    filename = value.get("result_filename")
    if filename is not None:
        if filename not in {"result.json", "failure.json"}:
            raise UnattendedAcquisitionError("result filename is invalid")
        raw = _file(run_directory / filename, "result").read_bytes()
        if (
            value.get("result_byte_count") != len(raw)
            or value.get("result_sha256") != hashlib.sha256(raw).hexdigest()
        ):
            raise UnattendedAcquisitionError("result binding is invalid")
        return {**value, "result": _read(run_directory / filename)}
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    start_parser = commands.add_parser("start", help="launch one detached run")
    start_parser.add_argument("--manifest", type=Path, required=True)
    start_parser.add_argument("--output-root", type=Path, required=True)
    start_parser.add_argument("--state-root", type=Path, required=True)
    start_parser.add_argument("--maximum-units", type=int, default=MAXIMUM_UNITS_PER_RUN)
    start_parser.add_argument("--write-sources", action="store_true")
    start_parser.add_argument("--live-source", action="store_true")
    start_parser.add_argument("--contact")
    status_parser = commands.add_parser("status", help="read latest private status")
    status_parser.add_argument("--state-root", type=Path, required=True)
    worker_parser = commands.add_parser("_worker", help="internal detached worker")
    worker_parser.add_argument("--run-directory", type=Path, required=True)
    return parser


def main() -> int:
    arguments = _parser().parse_args()
    try:
        if arguments.command == "start":
            contact = (
                arguments.contact
                or os.environ.get("PROBABILITY_LAB_CHESSCOM_CONTACT")
                if arguments.live_source
                else arguments.contact
            )
            value = start(
                manifest=arguments.manifest,
                output_root=arguments.output_root,
                state_root=arguments.state_root,
                maximum_units=arguments.maximum_units,
                live_source=arguments.live_source,
                write_sources=arguments.write_sources,
                contact=contact,
            )
        elif arguments.command == "status":
            value = status(arguments.state_root)
        else:
            return worker(arguments.run_directory)
    except (OSError, UnattendedAcquisitionError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
