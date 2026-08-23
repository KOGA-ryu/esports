"""Direct, crash-safe publication for canonical selective-game report bytes.

This boundary deliberately returns only a private immediate outcome.  Its
receipt verifier proves a current direct file's bytes and binding, not report
meaning or whether this invocation created or reused the file.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import secrets
import stat

from probability_lab.domain import DomainValidationError
from probability_lab.selective_game_report import (
    MAX_SELECTIVE_GAME_ANALYSIS_REPORT_BYTES,
    SelectiveGameAnalysisReport,
    render_selective_game_analysis_report_bytes,
)


_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class SelectiveGameReportPublicationError(DomainValidationError):
    """A direct report file cannot be safely created, reused, or verified."""


@dataclass(frozen=True, slots=True)
class _SelectiveGameReportWriteOutcome:
    """Private, immediate writer outcome; intentionally carries no history claim."""

    path: Path
    sha256: str
    byte_count: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.path, Path)
            or not self.path.is_absolute()
            or self.path != self.path.resolve(strict=False)
            or not self.path.name
        ):
            raise SelectiveGameReportPublicationError(
                "selective report write path must be canonical and direct"
            )
        if not isinstance(self.sha256, str) or _SHA256_RE.fullmatch(self.sha256) is None:
            raise SelectiveGameReportPublicationError("selective report write sha256 is malformed")
        if (
            isinstance(self.byte_count, bool)
            or not isinstance(self.byte_count, int)
            or not 1 <= self.byte_count <= MAX_SELECTIVE_GAME_ANALYSIS_REPORT_BYTES
        ):
            raise SelectiveGameReportPublicationError(
                "selective report write byte_count is outside its bound"
            )


def _open_direct_parent(path: Path) -> int:
    """Open and pin every parent component, refusing symlinks and rebinding."""

    if (
        not isinstance(path, Path)
        or not path.is_absolute()
        or path != path.resolve(strict=False)
        or not path.name
    ):
        raise SelectiveGameReportPublicationError(
            "selective report publication path must be canonical and direct"
        )
    try:
        expected = os.lstat(path.parent)
    except OSError as exc:
        raise SelectiveGameReportPublicationError(
            "selective report publication parent is unavailable"
        ) from exc
    if stat.S_ISLNK(expected.st_mode) or not stat.S_ISDIR(expected.st_mode):
        raise SelectiveGameReportPublicationError(
            "selective report publication parent must be a direct directory"
        )
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    descriptor: int | None = None
    try:
        descriptor = os.open(path.anchor, flags)
        for component in path.parent.parts[1:]:
            child = os.open(component, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        opened = os.fstat(descriptor)
        if (
            not stat.S_ISDIR(opened.st_mode)
            or (opened.st_dev, opened.st_ino) != (expected.st_dev, expected.st_ino)
        ):
            raise SelectiveGameReportPublicationError(
                "selective report publication parent was rebound while opening"
            )
        return descriptor
    except SelectiveGameReportPublicationError:
        if descriptor is not None:
            os.close(descriptor)
        raise
    except OSError as exc:
        if descriptor is not None:
            os.close(descriptor)
        raise SelectiveGameReportPublicationError(
            "selective report publication parent cannot be opened directly"
        ) from exc


def _metadata_key(
    metadata: os.stat_result,
) -> tuple[int, int, int, int, int, int, int]:
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_mode,
        metadata.st_nlink,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


def _binding_matches(path: Path, parent_fd: int, metadata: os.stat_result) -> bool:
    """Rewalk the path and prove it still names this direct mode-0600 inode."""

    try:
        rebound_fd = _open_direct_parent(path)
    except SelectiveGameReportPublicationError:
        return False
    try:
        if (os.fstat(parent_fd).st_dev, os.fstat(parent_fd).st_ino) != (
            os.fstat(rebound_fd).st_dev,
            os.fstat(rebound_fd).st_ino,
        ):
            return False
        current = os.stat(path.name, dir_fd=rebound_fd, follow_symlinks=False)
        return (
            stat.S_ISREG(current.st_mode)
            and stat.S_IMODE(current.st_mode) == 0o600
            and current.st_nlink == 1
            and _metadata_key(current) == _metadata_key(metadata)
        )
    except OSError:
        return False
    finally:
        os.close(rebound_fd)


def _read_direct_at(
    parent_fd: int,
    path: Path,
    *,
    maximum: int,
) -> tuple[bytes, os.stat_result]:
    descriptor = os.open(
        path.name,
        os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0),
        dir_fd=parent_fd,
    )
    try:
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or stat.S_IMODE(before.st_mode) != 0o600
            or before.st_nlink != 1
        ):
            raise SelectiveGameReportPublicationError(
                "selective report file must be direct single-link mode 0600"
            )
        if not 1 <= before.st_size <= maximum:
            raise SelectiveGameReportPublicationError(
                "selective report file size is outside its bound"
            )
        content = bytearray()
        while len(content) <= maximum:
            piece = os.read(descriptor, min(64 * 1024, maximum + 1 - len(content)))
            if not piece:
                break
            content.extend(piece)
        after = os.fstat(descriptor)
        if (
            len(content) != before.st_size
            or _metadata_key(before) != _metadata_key(after)
            or not _binding_matches(path, parent_fd, after)
        ):
            raise SelectiveGameReportPublicationError(
                "selective report file changed during direct read"
            )
        return bytes(content), after
    finally:
        os.close(descriptor)


def validate_selective_game_analysis_report_file_receipt(
    path: Path,
    *,
    expected_sha256: str,
    expected_byte_count: int,
    maximum: int = MAX_SELECTIVE_GAME_ANALYSIS_REPORT_BYTES,
) -> bytes:
    """Verify current direct file bytes only; this makes no report/history claim."""

    if not isinstance(expected_sha256, str) or _SHA256_RE.fullmatch(expected_sha256) is None:
        raise SelectiveGameReportPublicationError("selective report receipt sha256 is malformed")
    if (
        isinstance(maximum, bool)
        or not isinstance(maximum, int)
        or not 1 <= maximum <= MAX_SELECTIVE_GAME_ANALYSIS_REPORT_BYTES
    ):
        raise SelectiveGameReportPublicationError("selective report receipt maximum is invalid")
    if (
        isinstance(expected_byte_count, bool)
        or not isinstance(expected_byte_count, int)
        or not 1 <= expected_byte_count <= maximum
    ):
        raise SelectiveGameReportPublicationError(
            "selective report receipt byte_count is invalid"
        )
    parent_fd: int | None = None
    try:
        parent_fd = _open_direct_parent(path)
        raw, metadata = _read_direct_at(parent_fd, path, maximum=maximum)
        if (
            len(raw) != expected_byte_count
            or hashlib.sha256(raw).hexdigest() != expected_sha256
            or not _binding_matches(path, parent_fd, metadata)
        ):
            raise SelectiveGameReportPublicationError(
                "selective report file differs from its receipt"
            )
        return raw
    except SelectiveGameReportPublicationError:
        raise
    except OSError as exc:
        raise SelectiveGameReportPublicationError(
            "selective report receipt path is not a verified direct file"
        ) from exc
    finally:
        if parent_fd is not None:
            os.close(parent_fd)


def _unlink_if_inode(parent_fd: int, name: str, metadata: os.stat_result) -> None:
    try:
        current = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    if (current.st_dev, current.st_ino) == (metadata.st_dev, metadata.st_ino):
        os.unlink(name, dir_fd=parent_fd)


def _write_direct_canonical_bytes(
    path: Path,
    raw: bytes,
    *,
    maximum: int,
    expected_parent_identity: tuple[int, int] | None = None,
) -> _SelectiveGameReportWriteOutcome:
    """Create or exactly reuse bounded bytes through the pinned direct writer."""

    if (
        type(raw) is not bytes
        or not raw
        or isinstance(maximum, bool)
        or not isinstance(maximum, int)
        or not 1 <= len(raw) <= maximum <= MAX_SELECTIVE_GAME_ANALYSIS_REPORT_BYTES
    ):
        raise SelectiveGameReportPublicationError(
            "direct canonical publication bytes are empty or oversized"
        )
    if (
        expected_parent_identity is not None
        and (
            type(expected_parent_identity) is not tuple
            or len(expected_parent_identity) != 2
            or any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in expected_parent_identity
            )
        )
    ):
        raise SelectiveGameReportPublicationError(
            "direct canonical publication parent identity is malformed"
        )
    digest = hashlib.sha256(raw).hexdigest()
    parent_fd = _open_direct_parent(path)
    stage_name: str | None = None
    stage_metadata: os.stat_result | None = None
    published_owned: os.stat_result | None = None
    try:
        opened_parent = os.fstat(parent_fd)
        if expected_parent_identity is not None and (
            opened_parent.st_dev,
            opened_parent.st_ino,
        ) != expected_parent_identity:
            raise SelectiveGameReportPublicationError(
                "selective report publication parent differs from its pinned identity"
            )
        try:
            existing, existing_metadata = _read_direct_at(
                parent_fd, path, maximum=maximum
            )
        except FileNotFoundError:
            existing = None
            existing_metadata = None
        if existing is not None:
            if existing != raw:
                raise SelectiveGameReportPublicationError(
                    "selective report publication path has conflicting bytes"
                )
            if existing_metadata is None or not _binding_matches(
                path, parent_fd, existing_metadata
            ):
                raise SelectiveGameReportPublicationError(
                    "selective report exact reuse lost pathname binding"
                )
            return _SelectiveGameReportWriteOutcome(path, digest, len(raw))

        descriptor: int | None = None
        for _ in range(32):
            candidate = f".{path.name}.{secrets.token_hex(16)}.tmp"
            try:
                descriptor = os.open(
                    candidate,
                    os.O_WRONLY
                    | os.O_CREAT
                    | os.O_EXCL
                    | getattr(os, "O_CLOEXEC", 0)
                    | getattr(os, "O_NOFOLLOW", 0),
                    0o600,
                    dir_fd=parent_fd,
                )
            except FileExistsError:
                continue
            stage_name = candidate
            break
        if descriptor is None or stage_name is None:
            raise SelectiveGameReportPublicationError(
                "unable to allocate selective report staging name"
            )
        try:
            stage_metadata = os.fstat(descriptor)
            if (
                not stat.S_ISREG(stage_metadata.st_mode)
                or stat.S_IMODE(stage_metadata.st_mode) != 0o600
                or stage_metadata.st_nlink != 1
                or stage_metadata.st_size != 0
            ):
                raise SelectiveGameReportPublicationError(
                    "selective report staging inode is invalid"
                )
            view = memoryview(raw)
            offset = 0
            while offset < len(raw):
                written = os.write(descriptor, view[offset:])
                if written <= 0:
                    raise SelectiveGameReportPublicationError(
                        "selective report staging write made no progress"
                    )
                offset += written
            os.fsync(descriptor)
            completed = os.fstat(descriptor)
            if (
                not stat.S_ISREG(completed.st_mode)
                or stat.S_IMODE(completed.st_mode) != 0o600
                or completed.st_nlink != 1
                or completed.st_size != len(raw)
                or (completed.st_dev, completed.st_ino)
                != (stage_metadata.st_dev, stage_metadata.st_ino)
            ):
                raise SelectiveGameReportPublicationError(
                    "selective report staging inode is invalid"
                )
        finally:
            os.close(descriptor)
        try:
            os.link(
                stage_name,
                path.name,
                src_dir_fd=parent_fd,
                dst_dir_fd=parent_fd,
                follow_symlinks=False,
            )
            published_owned = stage_metadata
        except FileExistsError:
            pass
        if stage_metadata is None:
            raise SelectiveGameReportPublicationError(
                "selective report staging state was lost"
            )
        _unlink_if_inode(parent_fd, stage_name, stage_metadata)
        stage_name = None
        os.fsync(parent_fd)
        published, published_metadata = _read_direct_at(
            parent_fd, path, maximum=maximum
        )
        if published != raw:
            raise SelectiveGameReportPublicationError(
                "selective report publication has conflicting bytes"
            )
        if not _binding_matches(path, parent_fd, published_metadata):
            raise SelectiveGameReportPublicationError(
                "selective report publication lost pathname binding"
            )
        result = _SelectiveGameReportWriteOutcome(path, digest, len(raw))
        published_owned = None
        return result
    except OSError as exc:
        raise SelectiveGameReportPublicationError(
            "selective report publication failed"
        ) from exc
    finally:
        if stage_name is not None and stage_metadata is not None:
            _unlink_if_inode(parent_fd, stage_name, stage_metadata)
        if published_owned is not None:
            _unlink_if_inode(parent_fd, path.name, published_owned)
            os.fsync(parent_fd)
        os.close(parent_fd)


def write_selective_game_analysis_report(
    path: Path,
    value: SelectiveGameAnalysisReport,
) -> _SelectiveGameReportWriteOutcome:
    """Crash-safely create or exactly reuse canonical report bytes, never overwrite."""

    if type(value) is not SelectiveGameAnalysisReport:
        raise SelectiveGameReportPublicationError(
            "selective report publication value must be SelectiveGameAnalysisReport"
        )
    return _write_direct_canonical_bytes(
        path,
        render_selective_game_analysis_report_bytes(value),
        maximum=MAX_SELECTIVE_GAME_ANALYSIS_REPORT_BYTES,
    )


__all__ = [
    "SelectiveGameReportPublicationError",
    "validate_selective_game_analysis_report_file_receipt",
    "write_selective_game_analysis_report",
]
