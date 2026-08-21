"""Immutable analysis-store clones and bounded cohort engine slices.

The frozen acquisition stores are never execution destinations.  A clone plan
binds their exact bytes to a separate private analysis workspace.  Slice plans
then select a bounded canonical subset of currently pending routed windows.
Dry-run is the default; explicit execution may append only performance evidence
to the analysis copies and may truthfully finish with additional work pending.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import secrets
import stat
from typing import Callable, Final, Iterator

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.cohort import (
    MAX_COHORT_PLAYERS,
    CohortManifest,
    CohortPlayer,
    CohortError,
    load_cohort_manifest,
    render_cohort_manifest,
)
from probability_lab.cohort_performance_routing import (
    DEFAULT_COHORT_PERFORMANCE_ROUTING_POLICY,
    LEGACY_PERFORMANCE_PERSISTENCE_V1,
    SOURCE_REPLAYED_PERFORMANCE_PERSISTENCE_V2,
    CohortPerformanceEngineContextFactory,
    CohortPerformanceRoutingError,
    CohortPerformanceRoutingPolicy,
    CohortPerformanceWindowExecution,
    CohortPerformanceWindowPlan,
    CohortPerformancePlan,
    _default_engine_factory,
    _execution,
    build_cohort_performance_plan,
    validate_cohort_performance_plan,
)
from probability_lab.domain import DomainValidationError
from probability_lab.performance import (
    CompleteStockfishPerformanceEngine,
    PerformanceSourceSelector,
    read_validated_performance_source_bundle,
)
from probability_lab.performance_evidence import (
    run_performance_batch,
    run_performance_source_batch,
)
from probability_lab.performance_replay import read_persisted_performance_runs
from probability_lab.stockfish import StockfishConfig


ANALYSIS_STORE_CLONE_POLICY_VERSION: Final = (
    "chess-cohort-analysis-store-clone-policy-v1"
)
ANALYSIS_STORE_CLONE_PLAN_VERSION: Final = (
    "chess-cohort-analysis-store-clone-plan-v1"
)
PERFORMANCE_SLICE_POLICY_VERSION: Final = (
    "chess-cohort-performance-slice-policy-v1"
)
PERFORMANCE_SLICE_PLAN_VERSION: Final = (
    "chess-cohort-performance-slice-plan-v1"
)
PERFORMANCE_SLICE_RESULT_VERSION: Final = (
    "chess-cohort-performance-slice-result-v1"
)
MAX_ANALYSIS_STORE_BYTES: Final = 2 * 1024 * 1024 * 1024
MAX_ANALYSIS_TOTAL_CLONE_BYTES: Final = 8 * 1024 * 1024 * 1024
MAX_ANALYSIS_EVIDENCE_MEMBERS: Final = 1_024
MAX_SLICE_WINDOWS: Final = 16
MAX_SLICE_GAME_IDS: Final = 800
_SIDECARS: Final = ("-wal", "-shm", "-journal")
_HASH_CHUNK: Final = 1024 * 1024


class CohortPerformanceSliceError(DomainValidationError):
    """An analysis workspace or bounded execution cannot be trusted."""


_DirectoryAuthority = tuple[int, int, int, int, int]


def _directory_authority(metadata: os.stat_result) -> _DirectoryAuthority:
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_uid,
        stat.S_IFMT(metadata.st_mode),
        stat.S_IMODE(metadata.st_mode),
    )


def _canonical_absolute(path: object, name: str) -> Path:
    if not isinstance(path, Path) or not path.is_absolute():
        raise CohortPerformanceSliceError(f"{name} must be an absolute Path")
    if Path(os.path.normpath(str(path))) != path:
        raise CohortPerformanceSliceError(f"{name} must be lexically canonical")
    return path


def _open_direct_parent(path: Path) -> tuple[int, _DirectoryAuthority]:
    path = _canonical_absolute(path, "filesystem path")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    descriptor = os.open(path.anchor, flags)
    try:
        for component in path.parent.parts[1:]:
            next_descriptor = os.open(component, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = next_descriptor
        metadata = os.fstat(descriptor)
        if not stat.S_ISDIR(metadata.st_mode):
            raise CohortPerformanceSliceError("filesystem parent is not a directory")
        return descriptor, _directory_authority(metadata)
    except Exception:
        os.close(descriptor)
        raise


def _open_private_directory(path: Path) -> tuple[int, _DirectoryAuthority]:
    path = _canonical_absolute(path, "analysis clone directory")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    descriptor = os.open(path.anchor, flags)
    try:
        for component in path.parts[1:]:
            next_descriptor = os.open(component, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = next_descriptor
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISDIR(metadata.st_mode)
            or metadata.st_uid != os.geteuid()
            or stat.S_IMODE(metadata.st_mode) != 0o700
        ):
            raise CohortPerformanceSliceError(
                "analysis clone directory must be direct, owned, and mode 0700"
            )
        return descriptor, _directory_authority(metadata)
    except Exception:
        os.close(descriptor)
        raise


def _directory_still_bound(
    path: Path,
    descriptor: int,
    expected: _DirectoryAuthority,
) -> bool:
    reopened: int | None = None
    try:
        reopened, current = _open_private_directory(path)
        return current == expected == _directory_authority(os.fstat(descriptor))
    except (OSError, CohortPerformanceSliceError):
        return False
    finally:
        if reopened is not None:
            os.close(reopened)


@dataclass(frozen=True, slots=True)
class _StoreSnapshot:
    device: int
    inode: int
    uid: int
    mode: int
    byte_count: int
    mtime_ns: int
    ctime_ns: int
    sha256: str

    @property
    def binding(self) -> tuple[int, int, int, int, int, int, int]:
        return (
            self.device,
            self.inode,
            self.uid,
            self.mode,
            self.byte_count,
            self.mtime_ns,
            self.ctime_ns,
        )


def _metadata_binding(metadata: os.stat_result) -> tuple[int, int, int, int, int, int, int]:
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_uid,
        metadata.st_mode,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


def _sidecars_absent(parent_fd: int, name: str) -> bool:
    for suffix in _SIDECARS:
        try:
            os.stat(name + suffix, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            continue
        return False
    return True


def _path_binding_matches(
    path: Path,
    parent_fd: int,
    parent_authority: _DirectoryAuthority,
    metadata: os.stat_result,
) -> bool:
    reopened: int | None = None
    try:
        reopened, current_parent = _open_direct_parent(path)
        if (
            current_parent != parent_authority
            or _directory_authority(os.fstat(parent_fd)) != parent_authority
        ):
            return False
        by_parent = os.stat(path.name, dir_fd=parent_fd, follow_symlinks=False)
        by_path = os.lstat(path)
    except (OSError, CohortPerformanceSliceError):
        return False
    finally:
        if reopened is not None:
            os.close(reopened)
    expected = _metadata_binding(metadata)
    return all(_metadata_binding(item) == expected for item in (by_parent, by_path))


def _snapshot_store(
    path: Path,
    *,
    maximum: int,
    require_private: bool = False,
    check_sidecars: bool = True,
) -> _StoreSnapshot:
    parent_fd, parent_authority = _open_direct_parent(path)
    descriptor: int | None = None
    try:
        if check_sidecars and not _sidecars_absent(parent_fd, path.name):
            raise CohortPerformanceSliceError("SQLite source has a live sidecar")
        flags = (
            os.O_RDONLY
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        descriptor = os.open(path.name, flags, dir_fd=parent_fd)
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_uid != os.geteuid()
            or (
                stat.S_IMODE(before.st_mode) != 0o600
                if require_private
                else bool(stat.S_IMODE(before.st_mode) & 0o022)
            )
            or not 1 <= before.st_size <= maximum
        ):
            raise CohortPerformanceSliceError(
                "SQLite store must be a direct owned mode-0600 bounded file"
            )
        digest = hashlib.sha256()
        while True:
            chunk = os.read(descriptor, _HASH_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
        after = os.fstat(descriptor)
        if _metadata_binding(before) != _metadata_binding(after):
            raise CohortPerformanceSliceError("SQLite store changed while hashing")
        if (
            (check_sidecars and not _sidecars_absent(parent_fd, path.name))
            or not _path_binding_matches(path, parent_fd, parent_authority, after)
        ):
            raise CohortPerformanceSliceError("SQLite store path changed while hashing")
        return _StoreSnapshot(
            device=after.st_dev,
            inode=after.st_ino,
            uid=after.st_uid,
            mode=after.st_mode,
            byte_count=after.st_size,
            mtime_ns=after.st_mtime_ns,
            ctime_ns=after.st_ctime_ns,
            sha256=digest.hexdigest(),
        )
    finally:
        if descriptor is not None:
            os.close(descriptor)
        os.close(parent_fd)


@dataclass(frozen=True, slots=True)
class AnalysisStoreClonePolicy:
    max_store_bytes: int = MAX_ANALYSIS_STORE_BYTES
    max_total_clone_bytes: int = MAX_ANALYSIS_TOTAL_CLONE_BYTES
    max_evidence_members: int = MAX_ANALYSIS_EVIDENCE_MEMBERS
    contract_version: str = ANALYSIS_STORE_CLONE_POLICY_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != ANALYSIS_STORE_CLONE_POLICY_VERSION:
            raise CohortPerformanceSliceError("clone policy version is unsupported")
        if (
            type(self.max_store_bytes) is not int
            or not 1024 <= self.max_store_bytes <= MAX_ANALYSIS_STORE_BYTES
        ):
            raise CohortPerformanceSliceError("clone store byte bound is invalid")
        if (
            type(self.max_total_clone_bytes) is not int
            or not self.max_store_bytes
            <= self.max_total_clone_bytes
            <= MAX_ANALYSIS_TOTAL_CLONE_BYTES
        ):
            raise CohortPerformanceSliceError("clone aggregate byte bound is invalid")
        if (
            type(self.max_evidence_members) is not int
            or not 1
            <= self.max_evidence_members
            <= MAX_ANALYSIS_EVIDENCE_MEMBERS
        ):
            raise CohortPerformanceSliceError(
                "clone evidence-member bound is invalid"
            )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "contract_version": self.contract_version,
            "max_evidence_members": self.max_evidence_members,
            "max_store_bytes": self.max_store_bytes,
            "max_total_clone_bytes": self.max_total_clone_bytes,
            "origin_policy": "byte-exact-private-analysis-copy-v1",
        }

    @property
    def policy_id(self) -> str:
        self.__post_init__()
        return semantic_id(ANALYSIS_STORE_CLONE_POLICY_VERSION, self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {"policy_id": self.policy_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class AnalysisStoreCloneEntry:
    username: str
    destination_name: str
    source_sha256: str
    source_byte_count: int
    bundle_ids: tuple[str, ...]
    evidence_members: tuple["AnalysisStoreEvidenceMember", ...]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.username, str)
            or not self.username
            or self.destination_name != f"{self.username}.sqlite3"
            or "/" in self.destination_name
            or "\x00" in self.destination_name
        ):
            raise CohortPerformanceSliceError("clone entry identity is invalid")
        if (
            not isinstance(self.source_sha256, str)
            or len(self.source_sha256) != 64
            or any(item not in "0123456789abcdef" for item in self.source_sha256)
            or type(self.source_byte_count) is not int
            or not 1 <= self.source_byte_count <= MAX_ANALYSIS_STORE_BYTES
        ):
            raise CohortPerformanceSliceError("clone entry source fingerprint is invalid")
        if (
            type(self.bundle_ids) is not tuple
            or not self.bundle_ids
            or self.bundle_ids != tuple(sorted(set(self.bundle_ids)))
            or not all(isinstance(item, str) and item for item in self.bundle_ids)
        ):
            raise CohortPerformanceSliceError("clone entry bundle identities are invalid")
        if (
            type(self.evidence_members) is not tuple
            or not self.evidence_members
            or not all(
                isinstance(item, AnalysisStoreEvidenceMember)
                for item in self.evidence_members
            )
        ):
            raise CohortPerformanceSliceError("clone evidence members are invalid")
        for item in self.evidence_members:
            item.__post_init__()
        if self.evidence_members != tuple(
            sorted(set(self.evidence_members), key=lambda item: item.content_hash)
        ):
            raise CohortPerformanceSliceError("clone evidence members are not canonical")

    def _mapping(self) -> dict[str, object]:
        return {
            "bundle_ids": list(self.bundle_ids),
            "destination_name": self.destination_name,
            "evidence_members": [item._mapping() for item in self.evidence_members],
            "source_byte_count": self.source_byte_count,
            "source_sha256": self.source_sha256,
            "username": self.username,
        }


@dataclass(frozen=True, slots=True)
class AnalysisStoreEvidenceMember:
    content_hash: str
    byte_count: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.content_hash, str)
            or len(self.content_hash) != 64
            or any(item not in "0123456789abcdef" for item in self.content_hash)
            or type(self.byte_count) is not int
            or not 1 <= self.byte_count <= MAX_ANALYSIS_STORE_BYTES
        ):
            raise CohortPerformanceSliceError("clone evidence member is invalid")

    @property
    def relative_path(self) -> Path:
        return (
            Path("raw")
            / "sha256"
            / self.content_hash[:2]
            / f"{self.content_hash}.bin"
        )

    def _mapping(self) -> dict[str, object]:
        return {
            "byte_count": self.byte_count,
            "content_hash": self.content_hash,
            "relative_path": self.relative_path.as_posix(),
        }


def _analysis_cohort_key(source: CohortManifest) -> str:
    candidate = f"{source.cohort_key}-analysis-copy"
    if len(candidate) <= 128:
        return candidate
    return "analysis-copy-" + source.manifest_id.rsplit(":", 1)[1][:32]


def _validate_manifest_structure(manifest: object) -> CohortManifest:
    if not isinstance(manifest, CohortManifest):
        raise CohortPerformanceSliceError("clone source manifest must be typed")
    try:
        manifest.__post_init__()
        manifest.engine.__post_init__()
        manifest.analysis.__post_init__()
        for player in manifest.players:
            player.__post_init__()
            for source in player.sources:
                source.__post_init__()
    except Exception as exc:
        raise CohortPerformanceSliceError("clone source manifest is structurally forged") from exc
    return manifest


@dataclass(frozen=True, slots=True)
class CohortAnalysisStoreClonePlan:
    source_manifest: CohortManifest = field(repr=False, compare=False)
    analysis_manifest: CohortManifest = field(repr=False, compare=False)
    policy: AnalysisStoreClonePolicy
    entries: tuple[AnalysisStoreCloneEntry, ...]
    clone_root: Path = field(repr=False, compare=False)
    contract_version: str = ANALYSIS_STORE_CLONE_PLAN_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != ANALYSIS_STORE_CLONE_PLAN_VERSION:
            raise CohortPerformanceSliceError("clone plan version is unsupported")
        _validate_manifest_structure(self.source_manifest)
        _validate_manifest_structure(self.analysis_manifest)
        if not isinstance(self.policy, AnalysisStoreClonePolicy):
            raise CohortPerformanceSliceError("clone plan policy is not typed")
        self.policy.__post_init__()
        _canonical_absolute(self.clone_root, "clone root")
        if (
            type(self.entries) is not tuple
            or not 1 <= len(self.entries) <= MAX_COHORT_PLAYERS
            or not all(isinstance(item, AnalysisStoreCloneEntry) for item in self.entries)
        ):
            raise CohortPerformanceSliceError("clone plan entries are invalid")
        for item in self.entries:
            item.__post_init__()
        if self.entries != tuple(sorted(self.entries, key=lambda item: item.username)):
            raise CohortPerformanceSliceError("clone entries are not canonical")
        if tuple(item.username for item in self.entries) != tuple(
            item.username for item in self.source_manifest.players
        ):
            raise CohortPerformanceSliceError("clone entries differ from source players")
        if sum(len(item.evidence_members) for item in self.entries) > (
            self.policy.max_evidence_members
        ):
            raise CohortPerformanceSliceError("clone evidence workload exceeds policy")
        if sum(
            item.source_byte_count
            + sum(member.byte_count for member in item.evidence_members)
            for item in self.entries
        ) > self.policy.max_total_clone_bytes:
            raise CohortPerformanceSliceError("clone byte workload exceeds policy")
        expected_paths = tuple(
            self.clone_root / item.destination_name for item in self.entries
        )
        if tuple(item.store_path for item in self.analysis_manifest.players) != expected_paths:
            raise CohortPerformanceSliceError("analysis manifest paths differ from clone plan")
        if any(
            source != target
            for source, target in zip(
                (item.sources for item in self.source_manifest.players),
                (item.sources for item in self.analysis_manifest.players),
            )
        ):
            raise CohortPerformanceSliceError("analysis manifest changes exact sources")
        if (
            self.analysis_manifest.engine != self.source_manifest.engine
            or self.analysis_manifest.analysis != self.source_manifest.analysis
            or self.analysis_manifest.output_directory != self.clone_root / "reports"
        ):
            raise CohortPerformanceSliceError("analysis manifest changes frozen analysis policy")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "analysis_manifest_id": self.analysis_manifest.manifest_id,
            "contract_version": self.contract_version,
            "entries": [item._mapping() for item in self.entries],
            "policy_id": self.policy.policy_id,
            "source_manifest_id": self.source_manifest.manifest_id,
        }

    @property
    def _unchecked_plan_id(self) -> str:
        return semantic_id(ANALYSIS_STORE_CLONE_PLAN_VERSION, self._content_mapping())

    @property
    def plan_id(self) -> str:
        validate_cohort_analysis_store_clone_plan(self)
        return self._unchecked_plan_id

    def _unchecked_mapping(self) -> dict[str, object]:
        return {
            "claim_boundary": {
                "clone_files_written": False,
                "engine_invoked": False,
                "network_requests": 0,
                "origin_stores_written": False,
            },
            "plan_id": self._unchecked_plan_id,
            "policy": self.policy.to_mapping(),
            **self._content_mapping(),
        }

    def to_mapping(self) -> dict[str, object]:
        validate_cohort_analysis_store_clone_plan(self)
        return self._unchecked_mapping()


@dataclass(frozen=True, slots=True)
class CohortAnalysisOriginStoreSnapshot:
    """One exact source-store receipt, including a sidecar-free observation.

    This is deliberately smaller than the private filesystem snapshot used by
    clone publication. It is the public orchestration bridge for proving that
    an engine invocation did not change an origin SQLite store.
    """

    username: str
    path: Path = field(repr=False, compare=True)
    device: int
    inode: int
    uid: int
    file_type: int
    mode: int
    sha256: str
    byte_count: int
    mtime_ns: int
    ctime_ns: int

    def __post_init__(self) -> None:
        if not isinstance(self.username, str) or not self.username:
            raise CohortPerformanceSliceError("origin snapshot username is invalid")
        _canonical_absolute(self.path, "origin snapshot path")
        if (
            any(type(item) is not int or item < 0 for item in (
                self.device,
                self.inode,
                self.uid,
                self.file_type,
                self.mode,
                self.mtime_ns,
                self.ctime_ns,
            ))
            or self.file_type != stat.S_IFREG
            or self.mode != stat.S_IFREG | stat.S_IMODE(self.mode)
        ):
            raise CohortPerformanceSliceError("origin snapshot binding is invalid")
        if (
            not isinstance(self.sha256, str)
            or len(self.sha256) != 64
            or any(character not in "0123456789abcdef" for character in self.sha256)
        ):
            raise CohortPerformanceSliceError("origin snapshot digest is invalid")
        if type(self.byte_count) is not int or not 1 <= self.byte_count <= MAX_ANALYSIS_STORE_BYTES:
            raise CohortPerformanceSliceError("origin snapshot byte count is invalid")

    def _mapping(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "byte_count": self.byte_count,
            "sha256": self.sha256,
            "username": self.username,
        }


def _snapshot_cohort_analysis_store_origins_unchecked(
    plan: CohortAnalysisStoreClonePlan,
) -> tuple[CohortAnalysisOriginStoreSnapshot, ...]:
    """Read every origin store after its clone plan was completely replayed.

    This private hot-path helper intentionally performs structural validation
    only. Callers must have just built or completely replayed ``plan`` and use
    it immediately before/after a bounded operation. Public callers use the
    fail-closed wrapper below instead.
    """

    try:
        if not isinstance(plan, CohortAnalysisStoreClonePlan):
            raise CohortPerformanceSliceError("origin snapshot clone plan is not typed")
        plan.__post_init__()
        snapshots: list[CohortAnalysisOriginStoreSnapshot] = []
        for player, entry in zip(plan.source_manifest.players, plan.entries):
            current = _snapshot_store(
                player.store_path,
                maximum=plan.policy.max_store_bytes,
                check_sidecars=True,
            )
            if (
                current.sha256 != entry.source_sha256
                or current.byte_count != entry.source_byte_count
            ):
                raise CohortPerformanceSliceError("origin store differs from clone plan")
            snapshots.append(
                CohortAnalysisOriginStoreSnapshot(
                    username=player.username,
                    path=player.store_path,
                    device=current.device,
                    inode=current.inode,
                    uid=current.uid,
                    file_type=stat.S_IFMT(current.mode),
                    mode=current.mode,
                    sha256=current.sha256,
                    byte_count=current.byte_count,
                    mtime_ns=current.mtime_ns,
                    ctime_ns=current.ctime_ns,
                )
            )
        return tuple(snapshots)
    except CohortPerformanceSliceError:
        raise
    except OSError as exc:
        raise CohortPerformanceSliceError("origin store snapshot failed") from exc


def snapshot_cohort_analysis_store_origins(
    plan: CohortAnalysisStoreClonePlan,
) -> tuple[CohortAnalysisOriginStoreSnapshot, ...]:
    """Replay the complete clone authority, then snapshot every origin store.

    Public origin receipts must not be obtainable from a merely structural
    clone-plan DTO. Complete replay binds every source bundle and evidence
    member before the smaller origin-only observation is returned.
    """

    validate_cohort_analysis_store_clone_plan(plan)
    return _snapshot_cohort_analysis_store_origins_unchecked(plan)


def _build_clone_plan(
    source_manifest: CohortManifest,
    clone_root: Path,
    *,
    policy: AnalysisStoreClonePolicy,
) -> CohortAnalysisStoreClonePlan:
    source_manifest = _validate_manifest_structure(source_manifest)
    if not isinstance(policy, AnalysisStoreClonePolicy):
        raise CohortPerformanceSliceError("clone policy must be typed")
    policy.__post_init__()
    root_fd, _ = _open_private_directory(clone_root)
    os.close(root_fd)
    entries: list[AnalysisStoreCloneEntry] = []
    analysis_players: list[CohortPlayer] = []
    evidence_count = sum(
        len(
            {
                value
                for source in player.sources
                for value in (source.json_content_hash, source.pgn_content_hash)
            }
        )
        for player in source_manifest.players
    )
    if evidence_count > policy.max_evidence_members:
        raise CohortPerformanceSliceError(
            "clone evidence workload exceeds policy before hashing"
        )
    total_clone_bytes = 0
    for player in source_manifest.players:
        snapshot = _snapshot_store(player.store_path, maximum=policy.max_store_bytes)
        total_clone_bytes += snapshot.byte_count
        if total_clone_bytes > policy.max_total_clone_bytes:
            raise CohortPerformanceSliceError(
                "clone byte workload exceeds policy while hashing"
            )
        evidence_members: list[AnalysisStoreEvidenceMember] = []
        for content_hash in sorted(
            {
                value
                for source in player.sources
                for value in (source.json_content_hash, source.pgn_content_hash)
            }
        ):
            evidence_path = (
                player.store_path.parent
                / f"{player.store_path.name}.evidence"
                / "raw"
                / "sha256"
                / content_hash[:2]
                / f"{content_hash}.bin"
            )
            evidence_snapshot = _snapshot_store(
                evidence_path,
                maximum=policy.max_store_bytes,
                check_sidecars=False,
            )
            if evidence_snapshot.sha256 != content_hash:
                raise CohortPerformanceSliceError(
                    "source evidence member differs from its content hash"
                )
            total_clone_bytes += evidence_snapshot.byte_count
            if total_clone_bytes > policy.max_total_clone_bytes:
                raise CohortPerformanceSliceError(
                    "clone byte workload exceeds policy while hashing"
                )
            evidence_members.append(
                AnalysisStoreEvidenceMember(
                    content_hash=content_hash,
                    byte_count=evidence_snapshot.byte_count,
                )
            )
        entry = AnalysisStoreCloneEntry(
            username=player.username,
            destination_name=f"{player.username}.sqlite3",
            source_sha256=snapshot.sha256,
            source_byte_count=snapshot.byte_count,
            bundle_ids=tuple(sorted(item.bundle_id for item in player.sources)),
            evidence_members=tuple(evidence_members),
        )
        entries.append(entry)
        analysis_players.append(
            CohortPlayer(
                username=player.username,
                store_path=clone_root / entry.destination_name,
                sources=player.sources,
            )
        )
    entry_tuple = tuple(entries)
    resolved_source_id = semantic_id(
        "chess-cohort-resolved-sources-v1",
        {
            "clone_policy_id": policy.policy_id,
            "entries": [item._mapping() for item in entry_tuple],
            "source_manifest_id": source_manifest.manifest_id,
        },
    )
    analysis_manifest = CohortManifest(
        cohort_key=_analysis_cohort_key(source_manifest),
        resolved_source_id=resolved_source_id,
        output_directory=clone_root / "reports",
        engine=source_manifest.engine,
        analysis=source_manifest.analysis,
        players=tuple(analysis_players),
    )
    return CohortAnalysisStoreClonePlan(
        source_manifest=source_manifest,
        analysis_manifest=analysis_manifest,
        policy=policy,
        entries=entry_tuple,
        clone_root=clone_root,
    )


def build_cohort_analysis_store_clone_plan(
    source_manifest: CohortManifest,
    clone_root: Path,
    *,
    policy: AnalysisStoreClonePolicy = AnalysisStoreClonePolicy(),
) -> CohortAnalysisStoreClonePlan:
    """Hash exact source stores and plan separate analysis copies without writes."""

    try:
        return _build_clone_plan(source_manifest, clone_root, policy=policy)
    except CohortPerformanceSliceError:
        raise
    except Exception as exc:
        raise CohortPerformanceSliceError("clone plan source replay failed") from exc


def validate_cohort_analysis_store_clone_plan(
    value: CohortAnalysisStoreClonePlan,
) -> CohortAnalysisStoreClonePlan:
    if not isinstance(value, CohortAnalysisStoreClonePlan):
        raise CohortPerformanceSliceError("clone plan must be typed")
    try:
        value.__post_init__()
        rebuilt = _build_clone_plan(
            value.source_manifest,
            value.clone_root,
            policy=value.policy,
        )
    except CohortPerformanceSliceError:
        raise
    except Exception as exc:
        raise CohortPerformanceSliceError("clone plan source replay failed") from exc
    if rebuilt._content_mapping() != value._content_mapping():
        raise CohortPerformanceSliceError("clone plan differs from source replay")
    return value


def _stage_name(destination_name: str) -> str:
    return f".{destination_name}.{secrets.token_hex(16)}.tmp"


def _unlink_owned_stage(root_fd: int, name: str, identity: tuple[int, int]) -> None:
    try:
        current = os.stat(name, dir_fd=root_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    if (current.st_dev, current.st_ino) == identity:
        os.unlink(name, dir_fd=root_fd)


def _copy_source_to_stage(
    source_path: Path,
    root_fd: int,
    stage_name: str,
    *,
    expected_sha256: str,
    expected_byte_count: int,
    maximum: int,
    check_sidecars: bool = True,
) -> tuple[int, int]:
    source_parent, source_authority = _open_direct_parent(source_path)
    source_fd: int | None = None
    stage_fd: int | None = None
    stage_identity: tuple[int, int] | None = None
    try:
        if check_sidecars and not _sidecars_absent(source_parent, source_path.name):
            raise CohortPerformanceSliceError("source sidecar appeared before copy")
        read_flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
        source_fd = os.open(source_path.name, read_flags, dir_fd=source_parent)
        source_before = os.fstat(source_fd)
        if (
            not stat.S_ISREG(source_before.st_mode)
            or source_before.st_uid != os.geteuid()
            or bool(stat.S_IMODE(source_before.st_mode) & 0o022)
            or source_before.st_size != expected_byte_count
            or source_before.st_size > maximum
        ):
            raise CohortPerformanceSliceError("source store changed before copy")
        write_flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        stage_fd = os.open(stage_name, write_flags, 0o600, dir_fd=root_fd)
        stage_meta = os.fstat(stage_fd)
        stage_identity = (stage_meta.st_dev, stage_meta.st_ino)
        digest = hashlib.sha256()
        copied = 0
        while True:
            chunk = os.read(source_fd, _HASH_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
            copied += len(chunk)
            view = memoryview(chunk)
            while view:
                written = os.write(stage_fd, view)
                if written <= 0:
                    raise CohortPerformanceSliceError("clone write made no progress")
                view = view[written:]
        os.fsync(stage_fd)
        source_after = os.fstat(source_fd)
        if (
            _metadata_binding(source_before) != _metadata_binding(source_after)
            or copied != expected_byte_count
            or digest.hexdigest() != expected_sha256
            or (check_sidecars and not _sidecars_absent(source_parent, source_path.name))
            or not _path_binding_matches(
                source_path,
                source_parent,
                source_authority,
                source_after,
            )
        ):
            raise CohortPerformanceSliceError("source store changed during copy")
        final_stage = os.fstat(stage_fd)
        if (
            not stat.S_ISREG(final_stage.st_mode)
            or stat.S_IMODE(final_stage.st_mode) != 0o600
            or final_stage.st_size != expected_byte_count
        ):
            raise CohortPerformanceSliceError("clone staging file is invalid")
        return stage_identity
    except Exception:
        if stage_identity is not None:
            _unlink_owned_stage(root_fd, stage_name, stage_identity)
        raise
    finally:
        if stage_fd is not None:
            os.close(stage_fd)
        if source_fd is not None:
            os.close(source_fd)
        os.close(source_parent)


def _verify_exact_clone(
    path: Path,
    *,
    expected_sha256: str,
    expected_byte_count: int,
    maximum: int,
    check_sidecars: bool = True,
) -> None:
    current = _snapshot_store(
        path,
        maximum=maximum,
        require_private=True,
        check_sidecars=check_sidecars,
    )
    if (
        current.sha256 != expected_sha256
        or current.byte_count != expected_byte_count
    ):
        raise CohortPerformanceSliceError("existing clone differs from exact source bytes")


def _publish_store_clone(
    source_path: Path,
    destination_path: Path,
    *,
    expected_sha256: str,
    expected_byte_count: int,
    maximum: int,
    check_sidecars: bool = True,
) -> None:
    root_fd, root_authority = _open_private_directory(destination_path.parent)
    stage_name = _stage_name(destination_path.name)
    stage_identity: tuple[int, int] | None = None
    try:
        try:
            os.stat(destination_path.name, dir_fd=root_fd, follow_symlinks=False)
        except FileNotFoundError:
            stage_identity = _copy_source_to_stage(
                source_path,
                root_fd,
                stage_name,
                expected_sha256=expected_sha256,
                expected_byte_count=expected_byte_count,
                maximum=maximum,
                check_sidecars=check_sidecars,
            )
            if not _directory_still_bound(destination_path.parent, root_fd, root_authority):
                raise CohortPerformanceSliceError("clone directory was rebound during copy")
            try:
                os.link(
                    stage_name,
                    destination_path.name,
                    src_dir_fd=root_fd,
                    dst_dir_fd=root_fd,
                    follow_symlinks=False,
                )
            except FileExistsError:
                pass
            os.fsync(root_fd)
        _verify_exact_clone(
            destination_path,
            expected_sha256=expected_sha256,
            expected_byte_count=expected_byte_count,
            maximum=maximum,
            check_sidecars=check_sidecars,
        )
        if not _directory_still_bound(destination_path.parent, root_fd, root_authority):
            raise CohortPerformanceSliceError("clone directory changed after publication")
    finally:
        if stage_identity is not None:
            _unlink_owned_stage(root_fd, stage_name, stage_identity)
        os.close(root_fd)


def _publish_bytes(root: Path, name: str, raw: bytes, *, maximum: int) -> None:
    if not 1 <= len(raw) <= maximum or "/" in name or "\x00" in name:
        raise CohortPerformanceSliceError("analysis manifest publication is invalid")
    root_fd, authority = _open_private_directory(root)
    stage_name = _stage_name(name)
    descriptor: int | None = None
    identity: tuple[int, int] | None = None
    reuse = False
    try:
        try:
            existing = os.open(
                name,
                os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0),
                dir_fd=root_fd,
            )
        except FileNotFoundError:
            existing = None
        if existing is not None:
            try:
                metadata = os.fstat(existing)
                data = bytearray()
                while len(data) <= maximum:
                    chunk = os.read(existing, min(64 * 1024, maximum + 1 - len(data)))
                    if not chunk:
                        break
                    data.extend(chunk)
                if (
                    not stat.S_ISREG(metadata.st_mode)
                    or stat.S_IMODE(metadata.st_mode) != 0o600
                    or bytes(data) != raw
                ):
                    raise CohortPerformanceSliceError("existing analysis manifest conflicts")
            finally:
                os.close(existing)
            reuse = True
        if not reuse:
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
            descriptor = os.open(stage_name, flags, 0o600, dir_fd=root_fd)
            metadata = os.fstat(descriptor)
            identity = (metadata.st_dev, metadata.st_ino)
            view = memoryview(raw)
            while view:
                written = os.write(descriptor, view)
                if written <= 0:
                    raise CohortPerformanceSliceError("analysis manifest write made no progress")
                view = view[written:]
            os.fsync(descriptor)
            os.close(descriptor)
            descriptor = None
            if not _directory_still_bound(root, root_fd, authority):
                raise CohortPerformanceSliceError("clone directory was rebound before manifest publish")
            try:
                os.link(stage_name, name, src_dir_fd=root_fd, dst_dir_fd=root_fd, follow_symlinks=False)
            except FileExistsError:
                pass
            os.fsync(root_fd)
    finally:
        if descriptor is not None:
            os.close(descriptor)
        if identity is not None:
            _unlink_owned_stage(root_fd, stage_name, identity)
        os.close(root_fd)
    loaded = load_cohort_manifest(root / name)
    if render_cohort_manifest(loaded) != raw:
        raise CohortPerformanceSliceError("published analysis manifest differs from canonical bytes")


def _ensure_private_reports_directory(root: Path) -> None:
    root_fd, authority = _open_private_directory(root)
    try:
        try:
            os.mkdir("reports", 0o700, dir_fd=root_fd)
            os.fsync(root_fd)
        except FileExistsError:
            pass
        metadata = os.stat("reports", dir_fd=root_fd, follow_symlinks=False)
        if (
            not stat.S_ISDIR(metadata.st_mode)
            or metadata.st_uid != os.geteuid()
            or stat.S_IMODE(metadata.st_mode) != 0o700
            or not _directory_still_bound(root, root_fd, authority)
        ):
            raise CohortPerformanceSliceError("analysis reports directory is not private")
    finally:
        os.close(root_fd)


def _ensure_private_relative_directory(root: Path, relative: Path) -> None:
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise CohortPerformanceSliceError("clone evidence directory is invalid")
    root_fd, authority = _open_private_directory(root)
    current_fd = root_fd
    opened: list[int] = []
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        for component in relative.parts:
            try:
                os.mkdir(component, 0o700, dir_fd=current_fd)
                os.fsync(current_fd)
            except FileExistsError:
                pass
            next_fd = os.open(component, flags, dir_fd=current_fd)
            metadata = os.fstat(next_fd)
            if (
                not stat.S_ISDIR(metadata.st_mode)
                or metadata.st_uid != os.geteuid()
                or stat.S_IMODE(metadata.st_mode) != 0o700
            ):
                os.close(next_fd)
                raise CohortPerformanceSliceError(
                    "clone evidence directory is not private"
                )
            opened.append(next_fd)
            current_fd = next_fd
        if not _directory_still_bound(root, root_fd, authority):
            raise CohortPerformanceSliceError(
                "clone root was rebound while creating evidence directories"
            )
    finally:
        for descriptor in reversed(opened):
            os.close(descriptor)
        os.close(root_fd)


@dataclass(frozen=True, slots=True)
class CohortAnalysisStoreCloneResult:
    plan: CohortAnalysisStoreClonePlan
    write_output: bool
    status: str

    def __post_init__(self) -> None:
        if not isinstance(self.plan, CohortAnalysisStoreClonePlan):
            raise CohortPerformanceSliceError("clone result plan is not typed")
        if type(self.write_output) is not bool:
            raise CohortPerformanceSliceError("clone result write flag is invalid")
        expected = "verified-present" if self.write_output else "not-requested"
        if self.status != expected:
            raise CohortPerformanceSliceError("clone result status differs from permission")

    def _unchecked_mapping(self) -> dict[str, object]:
        return {
            "analysis_manifest_id": self.plan.analysis_manifest.manifest_id,
            "claim_boundary": {
                "engine_invoked": False,
                "network_requests": 0,
                "origin_stores_written": False,
                "performance_rows_written": False,
            },
            "clone_count": len(self.plan.entries),
            "plan_id": self.plan._unchecked_plan_id,
            "status": self.status,
            "write_requested": self.write_output,
        }

    @property
    def result_id(self) -> str:
        validate_cohort_analysis_store_clone_result(self)
        return semantic_id(
            "chess-cohort-analysis-store-clone-result-v1",
            self._unchecked_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        validate_cohort_analysis_store_clone_result(self)
        mapping = self._unchecked_mapping()
        return {"result_id": semantic_id("chess-cohort-analysis-store-clone-result-v1", mapping), **mapping}


def prepare_cohort_analysis_stores(
    plan: CohortAnalysisStoreClonePlan,
    *,
    write_output: bool = False,
) -> CohortAnalysisStoreCloneResult:
    """Dry-run by default; explicitly create exact independent store copies."""

    validate_cohort_analysis_store_clone_plan(plan)
    if type(write_output) is not bool:
        raise CohortPerformanceSliceError("clone write_output must be boolean")
    if write_output:
        try:
            for source_player, entry in zip(plan.source_manifest.players, plan.entries):
                _publish_store_clone(
                    source_player.store_path,
                    plan.clone_root / entry.destination_name,
                    expected_sha256=entry.source_sha256,
                    expected_byte_count=entry.source_byte_count,
                    maximum=plan.policy.max_store_bytes,
                )
                evidence_source_root = (
                    source_player.store_path.parent
                    / f"{source_player.store_path.name}.evidence"
                )
                evidence_destination_root = (
                    plan.clone_root / f"{entry.destination_name}.evidence"
                )
                for member in entry.evidence_members:
                    _ensure_private_relative_directory(
                        plan.clone_root,
                        Path(f"{entry.destination_name}.evidence")
                        / member.relative_path.parent,
                    )
                    _publish_store_clone(
                        evidence_source_root / member.relative_path,
                        evidence_destination_root / member.relative_path,
                        expected_sha256=member.content_hash,
                        expected_byte_count=member.byte_count,
                        maximum=plan.policy.max_store_bytes,
                        check_sidecars=False,
                    )
            _ensure_private_reports_directory(plan.clone_root)
            _publish_bytes(
                plan.clone_root,
                "analysis-manifest.json",
                render_cohort_manifest(plan.analysis_manifest),
                maximum=1024 * 1024,
            )
        except CohortPerformanceSliceError:
            raise
        except Exception as exc:
            raise CohortPerformanceSliceError(
                "analysis store materialization failed"
            ) from exc
    result = CohortAnalysisStoreCloneResult(
        plan=plan,
        write_output=write_output,
        status="verified-present" if write_output else "not-requested",
    )
    validate_cohort_analysis_store_clone_result(result)
    return result


def validate_cohort_analysis_store_clone_result(
    value: CohortAnalysisStoreCloneResult,
) -> CohortAnalysisStoreCloneResult:
    if not isinstance(value, CohortAnalysisStoreCloneResult):
        raise CohortPerformanceSliceError("clone result must be typed")
    try:
        value.__post_init__()
        validate_cohort_analysis_store_clone_plan(value.plan)
        if value.write_output:
            loaded = load_cohort_manifest(value.plan.clone_root / "analysis-manifest.json")
            if loaded != value.plan.analysis_manifest:
                raise CohortPerformanceSliceError("analysis manifest file differs from clone plan")
            for entry in value.plan.entries:
                _verify_exact_clone(
                    value.plan.clone_root / entry.destination_name,
                    expected_sha256=entry.source_sha256,
                    expected_byte_count=entry.source_byte_count,
                    maximum=value.plan.policy.max_store_bytes,
                )
                for member in entry.evidence_members:
                    _verify_exact_clone(
                        value.plan.clone_root
                        / f"{entry.destination_name}.evidence"
                        / member.relative_path,
                        expected_sha256=member.content_hash,
                        expected_byte_count=member.byte_count,
                        maximum=value.plan.policy.max_store_bytes,
                        check_sidecars=False,
                    )
    except CohortPerformanceSliceError:
        raise
    except Exception as exc:
        raise CohortPerformanceSliceError("clone result replay failed") from exc
    return value


def _metadata_only(path: Path) -> tuple[int, int, int, int, int, int]:
    parent, authority = _open_direct_parent(path)
    descriptor: int | None = None
    try:
        if not _sidecars_absent(parent, path.name):
            raise CohortPerformanceSliceError("analysis store has a live sidecar")
        descriptor = os.open(
            path.name,
            os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0),
            dir_fd=parent,
        )
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_uid != os.geteuid()
            or stat.S_IMODE(metadata.st_mode) != 0o600
            or not _path_binding_matches(path, parent, authority, metadata)
        ):
            raise CohortPerformanceSliceError("analysis store is not a direct private file")
        return _metadata_binding(metadata)
    finally:
        if descriptor is not None:
            os.close(descriptor)
        os.close(parent)


def _replay_exact_player_sources(
    origin_player: CohortPlayer,
    analysis_player: CohortPlayer,
) -> None:
    for source in origin_player.sources:
        try:
            origin = read_validated_performance_source_bundle(
                origin_player.store_path,
                username=origin_player.username,
                bundle_id=source.bundle_id,
            )
            copied = read_validated_performance_source_bundle(
                analysis_player.store_path,
                username=analysis_player.username,
                bundle_id=source.bundle_id,
            )
        except DomainValidationError as exc:
            raise CohortPerformanceSliceError(
                "analysis raw-source replay failed"
            ) from exc
        if copied != origin:
            raise CohortPerformanceSliceError(
                "analysis raw sources differ from origin"
            )


def _validate_analysis_workspace(
    clone_plan: CohortAnalysisStoreClonePlan,
    manifest_path: Path,
) -> CohortManifest:
    validate_cohort_analysis_store_clone_plan(clone_plan)
    manifest_path = _canonical_absolute(manifest_path, "analysis manifest path")
    if manifest_path != clone_plan.clone_root / "analysis-manifest.json":
        raise CohortPerformanceSliceError("analysis manifest path differs from clone plan")
    try:
        analysis_manifest = load_cohort_manifest(manifest_path)
    except CohortError as exc:
        raise CohortPerformanceSliceError("analysis manifest file cannot be authenticated") from exc
    if analysis_manifest != clone_plan.analysis_manifest:
        raise CohortPerformanceSliceError("analysis manifest file changed")
    for origin_player, analysis_player in zip(
        clone_plan.source_manifest.players,
        analysis_manifest.players,
    ):
        before = _metadata_only(analysis_player.store_path)
        _replay_exact_player_sources(origin_player, analysis_player)
        after = _metadata_only(analysis_player.store_path)
        if before != after:
            # APFS may attach ``com.apple.provenance`` shortly after a newly
            # linked file appears.  That changes ctime only.  Permit one fresh
            # replay from the new ctime receipt, while still rejecting any
            # device, inode, mode, size, or mtime change and any second churn.
            if before[:5] != after[:5]:
                raise CohortPerformanceSliceError(
                    "analysis store changed during source replay"
                )
            _replay_exact_player_sources(origin_player, analysis_player)
            stable_after = _metadata_only(analysis_player.store_path)
            if after != stable_after:
                raise CohortPerformanceSliceError(
                    "analysis store metadata did not stabilize after replay"
                )
    return analysis_manifest


@dataclass(frozen=True, slots=True)
class CohortPerformanceSlicePolicy:
    max_windows_per_invocation: int = 1
    exact_window_ids: tuple[str, ...] = ()
    contract_version: str = PERFORMANCE_SLICE_POLICY_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != PERFORMANCE_SLICE_POLICY_VERSION:
            raise CohortPerformanceSliceError("slice policy version is unsupported")
        if (
            type(self.max_windows_per_invocation) is not int
            or not 1 <= self.max_windows_per_invocation <= MAX_SLICE_WINDOWS
        ):
            raise CohortPerformanceSliceError("slice window cap is invalid")
        if (
            type(self.exact_window_ids) is not tuple
            or len(self.exact_window_ids) > self.max_windows_per_invocation
            or self.exact_window_ids != tuple(sorted(set(self.exact_window_ids)))
            or not all(isinstance(item, str) and item for item in self.exact_window_ids)
        ):
            raise CohortPerformanceSliceError("exact slice windows are not canonical")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "contract_version": self.contract_version,
            "exact_window_ids": list(self.exact_window_ids),
            "max_windows_per_invocation": self.max_windows_per_invocation,
            "selection_order": "username-month-bundle-offset-window-id-v1",
        }

    @property
    def policy_id(self) -> str:
        self.__post_init__()
        return semantic_id(PERFORMANCE_SLICE_POLICY_VERSION, self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {"policy_id": self.policy_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class CohortPerformanceSliceWindow:
    username: str
    month: str
    bundle_id: str
    game_offset: int
    window_id: str
    persistence_route: str
    pending_game_ids: tuple[str, ...]
    requested_positions_upper_bound: int

    def __post_init__(self) -> None:
        if not all(
            isinstance(item, str) and item
            for item in (
                self.username,
                self.month,
                self.bundle_id,
                self.window_id,
                self.persistence_route,
            )
        ):
            raise CohortPerformanceSliceError("slice window lineage is invalid")
        if (
            type(self.game_offset) is not int
            or self.game_offset < 0
            or type(self.pending_game_ids) is not tuple
            or not self.pending_game_ids
            or len(self.pending_game_ids) > MAX_SLICE_GAME_IDS
            or len(set(self.pending_game_ids)) != len(self.pending_game_ids)
            or type(self.requested_positions_upper_bound) is not int
            or self.requested_positions_upper_bound < 2
        ):
            raise CohortPerformanceSliceError("slice window bounds are invalid")

    def _mapping(self) -> dict[str, object]:
        return {
            "bundle_id": self.bundle_id,
            "game_offset": self.game_offset,
            "month": self.month,
            "pending_game_ids": list(self.pending_game_ids),
            "persistence_route": self.persistence_route,
            "requested_positions_upper_bound": self.requested_positions_upper_bound,
            "username": self.username,
            "window_id": self.window_id,
        }


def _window_rows(plan: CohortPerformancePlan) -> tuple[tuple[tuple[object, ...], object, CohortPerformanceWindowPlan], ...]:
    rows = []
    for source in plan.sources:
        for window in source.windows:
            if window.pending_game_ids:
                key = (
                    source.username,
                    source.month,
                    source.bundle_id,
                    window.game_offset,
                    window._unchecked_window_id,
                )
                rows.append((key, source, window))
    return tuple(sorted(rows, key=lambda item: item[0]))


def _slice_window(source: object, window: CohortPerformanceWindowPlan) -> CohortPerformanceSliceWindow:
    return CohortPerformanceSliceWindow(
        username=window.username,
        month=source.month,
        bundle_id=window.bundle_id,
        game_offset=window.game_offset,
        window_id=window._unchecked_window_id,
        persistence_route=window.persistence_route,
        pending_game_ids=window.pending_game_ids,
        requested_positions_upper_bound=window.requested_positions,
    )


@dataclass(frozen=True, slots=True)
class CohortPerformanceSlicePlan:
    clone_plan: CohortAnalysisStoreClonePlan = field(repr=False, compare=False)
    analysis_manifest_path: Path = field(repr=False, compare=False)
    analysis_manifest: CohortManifest = field(repr=False, compare=False)
    routing_policy: CohortPerformanceRoutingPolicy
    slice_policy: CohortPerformanceSlicePolicy
    performance_plan: CohortPerformancePlan = field(repr=False, compare=False)
    windows: tuple[CohortPerformanceSliceWindow, ...]
    contract_version: str = PERFORMANCE_SLICE_PLAN_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != PERFORMANCE_SLICE_PLAN_VERSION:
            raise CohortPerformanceSliceError("slice plan version is unsupported")
        if not isinstance(self.clone_plan, CohortAnalysisStoreClonePlan):
            raise CohortPerformanceSliceError("slice clone plan is not typed")
        _canonical_absolute(self.analysis_manifest_path, "analysis manifest path")
        _validate_manifest_structure(self.analysis_manifest)
        if not isinstance(self.routing_policy, CohortPerformanceRoutingPolicy):
            raise CohortPerformanceSliceError("slice routing policy is not typed")
        self.routing_policy.__post_init__()
        if not isinstance(self.slice_policy, CohortPerformanceSlicePolicy):
            raise CohortPerformanceSliceError("slice policy is not typed")
        self.slice_policy.__post_init__()
        if not isinstance(self.performance_plan, CohortPerformancePlan):
            raise CohortPerformanceSliceError("slice performance plan is not typed")
        self.performance_plan.__post_init__()
        if self.performance_plan.manifest != self.analysis_manifest:
            raise CohortPerformanceSliceError("slice performance manifest differs")
        if (
            type(self.windows) is not tuple
            or len(self.windows) > self.slice_policy.max_windows_per_invocation
            or not all(isinstance(item, CohortPerformanceSliceWindow) for item in self.windows)
        ):
            raise CohortPerformanceSliceError("slice windows exceed policy")
        for item in self.windows:
            item.__post_init__()

    def _content_mapping(self) -> dict[str, object]:
        return {
            "analysis_manifest_id": self.analysis_manifest.manifest_id,
            "clone_plan_id": self.clone_plan._unchecked_plan_id,
            "contract_version": self.contract_version,
            "performance_plan_artifact_id": self.performance_plan._unchecked_artifact_id,
            "routing_policy_id": self.routing_policy.policy_id,
            "slice_policy_id": self.slice_policy.policy_id,
            "total_pending_games_before": self.performance_plan.pending_game_count,
            "windows": [item._mapping() for item in self.windows],
        }

    @property
    def _unchecked_plan_id(self) -> str:
        return semantic_id(PERFORMANCE_SLICE_PLAN_VERSION, self._content_mapping())

    @property
    def plan_id(self) -> str:
        validate_cohort_performance_slice_plan(self)
        return self._unchecked_plan_id

    def _unchecked_mapping(self) -> dict[str, object]:
        return {
            "claim_boundary": {
                "database_writes": 0,
                "engine_invoked": False,
                "fitting_or_scoring": False,
                "network_requests": 0,
                "origin_stores_written": False,
            },
            "plan_id": self._unchecked_plan_id,
            "slice_policy": self.slice_policy.to_mapping(),
            **self._content_mapping(),
        }

    def to_mapping(self) -> dict[str, object]:
        validate_cohort_performance_slice_plan(self)
        return self._unchecked_mapping()


_FileMetadataBinding = tuple[int, int, int, int, int, int, int]
_WorkspaceFileBinding = tuple[Path, bool, bool, _FileMetadataBinding]


def _direct_file_metadata_binding(
    path: Path,
    *,
    require_private: bool,
    check_sidecars: bool,
) -> _FileMetadataBinding:
    """Return one cheap direct-file generation receipt without rehashing."""

    parent_fd, parent_authority = _open_direct_parent(path)
    descriptor: int | None = None
    try:
        if check_sidecars and not _sidecars_absent(parent_fd, path.name):
            raise CohortPerformanceSliceError(
                "fresh slice workspace has a live SQLite sidecar"
            )
        descriptor = os.open(
            path.name,
            os.O_RDONLY
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0),
            dir_fd=parent_fd,
        )
        metadata = os.fstat(descriptor)
        mode = stat.S_IMODE(metadata.st_mode)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_uid != os.geteuid()
            or (mode != 0o600 if require_private else bool(mode & 0o022))
            or not 1 <= metadata.st_size <= MAX_ANALYSIS_STORE_BYTES
            or not _path_binding_matches(
                path,
                parent_fd,
                parent_authority,
                metadata,
            )
        ):
            raise CohortPerformanceSliceError(
                "fresh slice workspace file binding is invalid"
            )
        return _metadata_binding(metadata)
    finally:
        if descriptor is not None:
            os.close(descriptor)
        os.close(parent_fd)


def _slice_workspace_file_specs_from_clone_plan(
    clone_plan: CohortAnalysisStoreClonePlan,
    analysis_manifest_path: Path,
) -> tuple[tuple[Path, bool, bool], ...]:
    """List every file whose exact generation was replayed for one slice plan."""

    clone_plan.__post_init__()
    specs: dict[Path, tuple[bool, bool]] = {}

    def add(path: Path, *, require_private: bool, check_sidecars: bool) -> None:
        path = _canonical_absolute(path, "fresh slice workspace file")
        value = (require_private, check_sidecars)
        if path in specs and specs[path] != value:
            raise CohortPerformanceSliceError(
                "fresh slice workspace repeats a file with conflicting policy"
            )
        specs[path] = value

    add(analysis_manifest_path, require_private=True, check_sidecars=False)
    for origin, analysis, entry in zip(
        clone_plan.source_manifest.players,
        clone_plan.analysis_manifest.players,
        clone_plan.entries,
    ):
        add(origin.store_path, require_private=False, check_sidecars=True)
        add(analysis.store_path, require_private=True, check_sidecars=True)
        for member in entry.evidence_members:
            add(
                origin.store_path.parent
                / f"{origin.store_path.name}.evidence"
                / member.relative_path,
                require_private=False,
                check_sidecars=False,
            )
            add(
                clone_plan.clone_root
                / f"{entry.destination_name}.evidence"
                / member.relative_path,
                require_private=True,
                check_sidecars=False,
            )
    return tuple(
        (path, *specs[path])
        for path in sorted(specs, key=lambda item: str(item))
    )


def _slice_workspace_file_specs(
    plan: CohortPerformanceSlicePlan,
) -> tuple[tuple[Path, bool, bool], ...]:
    return _slice_workspace_file_specs_from_clone_plan(
        plan.clone_plan,
        plan.analysis_manifest_path,
    )


def _slice_workspace_binding_from_clone_plan(
    clone_plan: CohortAnalysisStoreClonePlan,
    analysis_manifest_path: Path,
) -> tuple[_WorkspaceFileBinding, ...]:
    return tuple(
        (
            path,
            require_private,
            check_sidecars,
            _direct_file_metadata_binding(
                path,
                require_private=require_private,
                check_sidecars=check_sidecars,
            ),
        )
        for path, require_private, check_sidecars in (
            _slice_workspace_file_specs_from_clone_plan(
                clone_plan,
                analysis_manifest_path,
            )
        )
    )


def _slice_workspace_binding(
    plan: CohortPerformanceSlicePlan,
) -> tuple[_WorkspaceFileBinding, ...]:
    return _slice_workspace_binding_from_clone_plan(
        plan.clone_plan,
        plan.analysis_manifest_path,
    )


@dataclass(frozen=True, slots=True)
class _FreshSlicePlanWitness:
    """Private one-use receipt for a plan built in this lexical call stack."""

    plan: CohortPerformanceSlicePlan
    plan_id: str
    workspace: tuple[_WorkspaceFileBinding, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.plan, CohortPerformanceSlicePlan):
            raise CohortPerformanceSliceError("fresh slice witness plan is not typed")
        self.plan.__post_init__()
        if (
            not isinstance(self.plan_id, str)
            or not self.plan_id.startswith(f"{PERFORMANCE_SLICE_PLAN_VERSION}:")
        ):
            raise CohortPerformanceSliceError(
                "fresh slice witness plan identity is invalid"
            )
        if (
            type(self.workspace) is not tuple
            or tuple(item[:3] for item in self.workspace)
            != _slice_workspace_file_specs(self.plan)
            or any(
                type(item[3]) is not tuple
                or len(item[3]) != 7
                or any(type(value) is not int for value in item[3])
                for item in self.workspace
            )
        ):
            raise CohortPerformanceSliceError(
                "fresh slice witness workspace is invalid"
            )


_FRESH_SLICE_PLAN_CAPTURE: ContextVar[list[_FreshSlicePlanWitness] | None] = (
    ContextVar("cohort_performance_fresh_slice_plan_capture", default=None)
)


@contextmanager
def _capture_built_cohort_performance_slice_plan_witnesses() -> Iterator[
    list[_FreshSlicePlanWitness]
]:
    """Capture exact freshly built plans only within one private lexical stack."""

    captured: list[_FreshSlicePlanWitness] = []
    token = _FRESH_SLICE_PLAN_CAPTURE.set(captured)
    try:
        yield captured
    finally:
        _FRESH_SLICE_PLAN_CAPTURE.reset(token)


def _record_fresh_slice_plan(
    plan: CohortPerformanceSlicePlan,
    workspace: tuple[_WorkspaceFileBinding, ...],
) -> None:
    captured = _FRESH_SLICE_PLAN_CAPTURE.get()
    if captured is None:
        return
    captured.append(
        _FreshSlicePlanWitness(
            plan=plan,
            plan_id=plan._unchecked_plan_id,
            workspace=workspace,
        )
    )


def _consume_fresh_slice_plan(plan: CohortPerformanceSlicePlan) -> bool:
    captured = _FRESH_SLICE_PLAN_CAPTURE.get()
    if captured is None:
        return False
    if any(not isinstance(witness, _FreshSlicePlanWitness) for witness in captured):
        return False
    try:
        matching = tuple(
            (index, witness)
            for index, witness in enumerate(captured)
            if witness.plan is plan
        )
    except AttributeError:
        return False
    if len(matching) > 1:
        raise CohortPerformanceSliceError(
            "fresh slice plan emitted multiple lexical witnesses"
        )
    if not matching:
        return False
    index, witness = matching[0]
    del captured[index]
    try:
        witness.__post_init__()
        return (
            witness.plan_id == plan._unchecked_plan_id
            and witness.workspace == _slice_workspace_binding(plan)
        )
    except (AttributeError, CohortPerformanceSliceError, OSError, TypeError, ValueError):
        return False


def _build_slice_plan(
    clone_plan: CohortAnalysisStoreClonePlan,
    analysis_manifest_path: Path,
    *,
    slice_policy: CohortPerformanceSlicePolicy,
    routing_policy: CohortPerformanceRoutingPolicy,
) -> CohortPerformanceSlicePlan:
    analysis_manifest = _validate_analysis_workspace(clone_plan, analysis_manifest_path)
    if not isinstance(slice_policy, CohortPerformanceSlicePolicy):
        raise CohortPerformanceSliceError("slice policy must be typed")
    slice_policy.__post_init__()
    if not isinstance(routing_policy, CohortPerformanceRoutingPolicy):
        raise CohortPerformanceSliceError("routing policy must be typed")
    routing_policy.__post_init__()
    try:
        performance_plan = build_cohort_performance_plan(
            analysis_manifest,
            policy=routing_policy,
        )
    except CohortPerformanceRoutingError as exc:
        raise CohortPerformanceSliceError("analysis performance routing failed") from exc
    candidates = _window_rows(performance_plan)
    if slice_policy.exact_window_ids:
        requested = set(slice_policy.exact_window_ids)
        available = {item[2]._unchecked_window_id for item in candidates}
        if not requested <= available:
            raise CohortPerformanceSliceError("one exact slice window is not pending")
        chosen = tuple(item for item in candidates if item[2]._unchecked_window_id in requested)
    else:
        chosen = candidates[: slice_policy.max_windows_per_invocation]
    windows = tuple(_slice_window(source, window) for _, source, window in chosen)
    return CohortPerformanceSlicePlan(
        clone_plan=clone_plan,
        analysis_manifest_path=analysis_manifest_path,
        analysis_manifest=analysis_manifest,
        routing_policy=routing_policy,
        slice_policy=slice_policy,
        performance_plan=performance_plan,
        windows=windows,
    )


def build_cohort_performance_slice_plan(
    clone_plan: CohortAnalysisStoreClonePlan,
    analysis_manifest_path: Path,
    *,
    slice_policy: CohortPerformanceSlicePolicy = CohortPerformanceSlicePolicy(),
    routing_policy: CohortPerformanceRoutingPolicy = DEFAULT_COHORT_PERFORMANCE_ROUTING_POLICY,
) -> CohortPerformanceSlicePlan:
    """Replay current analysis copies and select a bounded pending window slice."""

    try:
        capturing = _FRESH_SLICE_PLAN_CAPTURE.get() is not None
        workspace_before = (
            _slice_workspace_binding_from_clone_plan(
                clone_plan,
                analysis_manifest_path,
            )
            if capturing
            else ()
        )
        plan = _build_slice_plan(
            clone_plan,
            analysis_manifest_path,
            slice_policy=slice_policy,
            routing_policy=routing_policy,
        )
        if capturing:
            workspace_after = _slice_workspace_binding(plan)
            if workspace_before != workspace_after:
                plan = _build_slice_plan(
                    clone_plan,
                    analysis_manifest_path,
                    slice_policy=slice_policy,
                    routing_policy=routing_policy,
                )
                workspace_stable = _slice_workspace_binding(plan)
                if workspace_after != workspace_stable:
                    raise CohortPerformanceSliceError(
                        "fresh slice workspace did not stabilize after replay"
                    )
                workspace_after = workspace_stable
            _record_fresh_slice_plan(plan, workspace_after)
        return plan
    except CohortPerformanceSliceError:
        raise
    except Exception as exc:
        raise CohortPerformanceSliceError("slice plan source replay failed") from exc


def validate_cohort_performance_slice_plan(
    value: CohortPerformanceSlicePlan,
) -> CohortPerformanceSlicePlan:
    if not isinstance(value, CohortPerformanceSlicePlan):
        raise CohortPerformanceSliceError("slice plan must be typed")
    try:
        value.__post_init__()
        rebuilt = _build_slice_plan(
            value.clone_plan,
            value.analysis_manifest_path,
            slice_policy=value.slice_policy,
            routing_policy=value.routing_policy,
        )
    except CohortPerformanceSliceError:
        raise
    except Exception as exc:
        raise CohortPerformanceSliceError("slice plan replay failed") from exc
    if rebuilt._content_mapping() != value._content_mapping():
        raise CohortPerformanceSliceError("slice plan differs from current pending replay")
    return value


@dataclass(frozen=True, slots=True)
class CohortPerformanceSlicePermissions:
    allow_engine_writes: bool = False

    def __post_init__(self) -> None:
        if type(self.allow_engine_writes) is not bool:
            raise CohortPerformanceSliceError("slice execution permission is invalid")


def _static_performance_shape(plan: CohortPerformancePlan) -> tuple[object, ...]:
    return (
        plan.manifest.manifest_id,
        plan.policy.policy_id,
        plan.declared_game_count,
        plan.selected_game_count,
        plan.excluded_game_count,
        plan.total_positions,
        tuple(
            (
                source._unchecked_selection_mapping(),
                tuple(window._unchecked_selection_mapping() for window in source.windows),
            )
            for source in plan.sources
        ),
    )


def _pending_tokens(
    plan: CohortPerformancePlan,
) -> set[tuple[str, str, str]]:
    return {
        (source.username, source.bundle_id, game_id)
        for source in plan.sources
        for window in source.windows
        for game_id in window.pending_game_ids
    }


@dataclass(frozen=True, slots=True)
class CohortPerformanceSliceResult:
    slice_plan: CohortPerformanceSlicePlan = field(repr=False, compare=False)
    final_performance_plan: CohortPerformancePlan = field(repr=False, compare=False)
    mode: str
    executions: tuple[CohortPerformanceWindowExecution, ...]
    contract_version: str = PERFORMANCE_SLICE_RESULT_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != PERFORMANCE_SLICE_RESULT_VERSION:
            raise CohortPerformanceSliceError("slice result version is unsupported")
        if not isinstance(self.slice_plan, CohortPerformanceSlicePlan):
            raise CohortPerformanceSliceError("slice result plan is not typed")
        if not isinstance(self.final_performance_plan, CohortPerformancePlan):
            raise CohortPerformanceSliceError("slice final plan is not typed")
        if self.mode not in {
            "dry-run-read-only",
            "verified-no-pending-slice",
            "verified-persisted-slice-after-explicit-request",
        }:
            raise CohortPerformanceSliceError("slice result mode is unsupported")
        if (
            type(self.executions) is not tuple
            or not all(isinstance(item, CohortPerformanceWindowExecution) for item in self.executions)
        ):
            raise CohortPerformanceSliceError("slice executions are invalid")
        for item in self.executions:
            item.__post_init__()

    def _content_mapping(self) -> dict[str, object]:
        return {
            "analysis_manifest_id": self.slice_plan.analysis_manifest.manifest_id,
            "contract_version": self.contract_version,
            "executions": [item._unchecked_mapping() for item in self.executions],
            "final_performance_plan_artifact_id": self.final_performance_plan._unchecked_artifact_id,
            "mode": self.mode,
            "remaining_pending_game_count": self.final_performance_plan.pending_game_count,
            "slice_plan_id": self.slice_plan._unchecked_plan_id,
        }

    @property
    def result_id(self) -> str:
        validate_cohort_performance_slice_result(self)
        return semantic_id(PERFORMANCE_SLICE_RESULT_VERSION, self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        validate_cohort_performance_slice_result(self)
        content = self._content_mapping()
        return {
            "claim_boundary": {
                "database_write_status": (
                    "persisted-runs-replayed-and-verified"
                    if self.executions
                    else (
                        "no-pending-state-verified"
                        if self.mode == "verified-no-pending-slice"
                        else "not-requested"
                    )
                ),
                "engine_invocation_claimed": False,
                "fitting_or_scoring": False,
                "network_requests": 0,
                "origin_stores_written": False,
                "remaining_work_may_exist": True,
            },
            "result_id": semantic_id(PERFORMANCE_SLICE_RESULT_VERSION, content),
            **content,
        }


def _structural_before_plan(plan: CohortPerformancePlan) -> None:
    try:
        plan.__post_init__()
        plan.policy.__post_init__()
        for source in plan.sources:
            source.__post_init__()
    except Exception as exc:
        raise CohortPerformanceSliceError("pre-execution performance plan is forged") from exc


def _verify_execution_replay(
    slice_plan: CohortPerformanceSlicePlan,
    final_plan: CohortPerformancePlan,
    executions: tuple[CohortPerformanceWindowExecution, ...],
) -> None:
    before = slice_plan.performance_plan
    _structural_before_plan(before)
    try:
        validate_cohort_performance_plan(final_plan)
    except CohortPerformanceRoutingError as exc:
        raise CohortPerformanceSliceError("final performance replay failed") from exc
    if _static_performance_shape(before) != _static_performance_shape(final_plan):
        raise CohortPerformanceSliceError("slice execution changed routed source facts")
    selected = {item.window_id: item for item in slice_plan.windows}
    before_windows = {
        window._unchecked_window_id: (source, window)
        for source in before.sources
        for window in source.windows
    }
    if any(
        item.window_id not in before_windows
        or item != _slice_window(*before_windows[item.window_id])
        for item in slice_plan.windows
    ):
        raise CohortPerformanceSliceError(
            "slice selection differs from its pre-execution routed windows"
        )
    if len(executions) != len(selected) or {item.window_id for item in executions} != set(selected):
        raise CohortPerformanceSliceError("slice executions differ from selected windows")
    player_paths = {
        item.username: item.store_path for item in slice_plan.analysis_manifest.players
    }
    executed_tokens: set[tuple[str, str, str]] = set()
    for execution in executions:
        window = selected[execution.window_id]
        source_plan, routed_window = before_windows[execution.window_id]
        if execution.run_id is None:
            raise CohortPerformanceSliceError("slice execution has no persisted run")
        try:
            persisted = read_persisted_performance_runs(
                player_paths[window.username],
                run_ids=(execution.run_id,),
            )[0]
        except (DomainValidationError, IndexError) as exc:
            raise CohortPerformanceSliceError("slice persisted run cannot be replayed") from exc
        game_ids = tuple(item.game.source_game_id for item in persisted.games)
        if (
            game_ids != window.pending_game_ids
            or persisted.username != window.username
            or persisted.bundle_id != window.bundle_id
            or persisted.requested_game_offset != window.game_offset
            or persisted.requested_max_games != routed_window.max_games
            or persisted.engine.config_id != before.manifest.engine.contract.config_id
            or execution.username != window.username
            or execution.persistence_route != window.persistence_route
            or execution.config_id != persisted.engine.config_id
            or execution.selected_game_count != len(routed_window.selected_game_ids)
            or execution.analysed_game_count != len(persisted.games)
            or execution.selected_game_count
            != execution.analysed_game_count + execution.already_completed_count
            or execution.inserted_positions != sum(len(item.positions) for item in persisted.games)
            or execution.inserted_transitions != sum(len(item.transitions) for item in persisted.games)
            or execution.inserted_player_summaries
            != sum(len(item.player_summaries) for item in persisted.games)
            or not execution.inserted_run
            or execution.source_bundle_receipt_id
            != (
                None
                if persisted.source_receipt is None
                else persisted.source_receipt.receipt_id
            )
            or execution.excluded_game_count != source_plan.excluded_game_count
            or execution.chronology_overlap_pair_count
            != source_plan.chronology_overlap_pair_count
        ):
            raise CohortPerformanceSliceError("slice execution differs from persisted replay")
        executed_tokens.update(
            (window.username, window.bundle_id, game_id) for game_id in game_ids
        )
    if _pending_tokens(final_plan) != _pending_tokens(before) - executed_tokens:
        raise CohortPerformanceSliceError("slice pending delta differs from persisted runs")


def validate_cohort_performance_slice_result(
    value: CohortPerformanceSliceResult,
) -> CohortPerformanceSliceResult:
    if not isinstance(value, CohortPerformanceSliceResult):
        raise CohortPerformanceSliceError("slice result must be typed")
    try:
        value.__post_init__()
        if value.mode == "dry-run-read-only":
            # The complete slice-plan replay below already validates this exact
            # workspace.  Do not replay it once immediately before that read-only
            # validation path.
            validate_cohort_performance_slice_plan(value.slice_plan)
            validate_cohort_performance_plan(value.final_performance_plan)
            if value.executions or value.final_performance_plan != value.slice_plan.performance_plan:
                raise CohortPerformanceSliceError("dry slice result contains execution state")
        else:
            _validate_analysis_workspace(
                value.slice_plan.clone_plan,
                value.slice_plan.analysis_manifest_path,
            )
        if value.mode == "verified-no-pending-slice":
            validate_cohort_performance_slice_plan(value.slice_plan)
            if value.slice_plan.windows or value.executions:
                raise CohortPerformanceSliceError("no-pending slice contains work")
            validate_cohort_performance_plan(value.final_performance_plan)
        elif value.mode == "verified-persisted-slice-after-explicit-request":
            _verify_execution_replay(
                value.slice_plan,
                value.final_performance_plan,
                value.executions,
            )
    except CohortPerformanceSliceError:
        raise
    except Exception as exc:
        raise CohortPerformanceSliceError("slice result complete replay failed") from exc
    return value


def execute_cohort_performance_slice(
    plan: CohortPerformanceSlicePlan,
    *,
    permissions: CohortPerformanceSlicePermissions = CohortPerformanceSlicePermissions(),
    engine_factory: CohortPerformanceEngineContextFactory = _default_engine_factory,
    clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> CohortPerformanceSliceResult:
    """Dry-run or explicitly persist only the exact selected pending windows."""

    if not _consume_fresh_slice_plan(plan):
        validate_cohort_performance_slice_plan(plan)
    if not isinstance(permissions, CohortPerformanceSlicePermissions):
        raise CohortPerformanceSliceError("slice permissions are not typed")
    permissions.__post_init__()
    if not permissions.allow_engine_writes:
        return CohortPerformanceSliceResult(
            slice_plan=plan,
            final_performance_plan=plan.performance_plan,
            mode="dry-run-read-only",
            executions=(),
        )
    if not plan.windows:
        return CohortPerformanceSliceResult(
            slice_plan=plan,
            final_performance_plan=plan.performance_plan,
            mode="verified-no-pending-slice",
            executions=(),
        )
    manifest = plan.analysis_manifest
    config = StockfishConfig(
        engine_path=Path(manifest.engine.contract.engine_resolved_path),
        node_limit=manifest.engine.contract.node_limit,
        hash_mebibytes=manifest.engine.contract.hash_mebibytes,
        timeout_seconds=manifest.engine.timeout_seconds,
    )
    engine_context: AbstractContextManager[CompleteStockfishPerformanceEngine] = (
        _default_engine_factory(
            config,
            wdl_loss_thresholds=manifest.engine.contract.wdl_loss_thresholds,
            winning_expectation_millionths=manifest.engine.contract.winning_expectation_millionths,
        )
        if engine_factory is _default_engine_factory
        else engine_factory(config)
    )
    players = {item.username: item for item in manifest.players}
    sources = {
        (player.username, source.bundle_id): source
        for player in manifest.players
        for source in player.sources
    }
    routed_windows = {
        window._unchecked_window_id: (source_plan, window)
        for source_plan in plan.performance_plan.sources
        for window in source_plan.windows
    }
    outcomes: list[CohortPerformanceWindowExecution] = []
    with engine_context as engine:
        if engine.contract != manifest.engine.contract:
            raise CohortPerformanceSliceError("runtime engine differs from frozen contract")
        for selected in plan.windows:
            source_plan, window = routed_windows[selected.window_id]
            player = players[window.username]
            source = sources[(window.username, window.bundle_id)]
            if source_plan.route.persistence_route == LEGACY_PERFORMANCE_PERSISTENCE_V1:
                result = run_performance_batch(
                    player.store_path,
                    username=player.username,
                    acquisition_id=source.json_acquisition_id,
                    source_selector=PerformanceSourceSelector(
                        bundle_id=source.bundle_id,
                        pgn_acquisition_id=source.pgn_acquisition_id,
                    ),
                    engine=engine,
                    clock=clock,
                    game_offset=window.game_offset,
                    max_games=window.max_games,
                )
            elif source_plan.route.persistence_route == SOURCE_REPLAYED_PERFORMANCE_PERSISTENCE_V2:
                result = run_performance_source_batch(
                    player.store_path,
                    username=player.username,
                    bundle_id=source.bundle_id,
                    engine=engine,
                    clock=clock,
                    game_offset=window.game_offset,
                    max_games=window.max_games,
                    policy=plan.routing_policy.v2_persistence_policy,
                )
            else:
                raise CohortPerformanceSliceError("slice persistence route is unsupported")
            if result.run_id is None:
                raise CohortPerformanceSliceError("selected pending slice produced no run")
            outcomes.append(_execution(window, result))
    final_plan = build_cohort_performance_plan(manifest, policy=plan.routing_policy)
    result = CohortPerformanceSliceResult(
        slice_plan=plan,
        final_performance_plan=final_plan,
        mode="verified-persisted-slice-after-explicit-request",
        executions=tuple(outcomes),
    )
    validate_cohort_performance_slice_result(result)
    return result


__all__ = [
    "ANALYSIS_STORE_CLONE_PLAN_VERSION",
    "ANALYSIS_STORE_CLONE_POLICY_VERSION",
    "MAX_ANALYSIS_EVIDENCE_MEMBERS",
    "MAX_ANALYSIS_STORE_BYTES",
    "MAX_ANALYSIS_TOTAL_CLONE_BYTES",
    "PERFORMANCE_SLICE_PLAN_VERSION",
    "PERFORMANCE_SLICE_POLICY_VERSION",
    "PERFORMANCE_SLICE_RESULT_VERSION",
    "AnalysisStoreCloneEntry",
    "AnalysisStoreClonePolicy",
    "AnalysisStoreEvidenceMember",
    "CohortAnalysisOriginStoreSnapshot",
    "CohortAnalysisStoreClonePlan",
    "CohortAnalysisStoreCloneResult",
    "CohortPerformanceSliceError",
    "CohortPerformanceSlicePermissions",
    "CohortPerformanceSlicePlan",
    "CohortPerformanceSlicePolicy",
    "CohortPerformanceSliceResult",
    "CohortPerformanceSliceWindow",
    "build_cohort_analysis_store_clone_plan",
    "build_cohort_performance_slice_plan",
    "execute_cohort_performance_slice",
    "prepare_cohort_analysis_stores",
    "snapshot_cohort_analysis_store_origins",
    "validate_cohort_analysis_store_clone_plan",
    "validate_cohort_analysis_store_clone_result",
    "validate_cohort_performance_slice_plan",
    "validate_cohort_performance_slice_result",
]
