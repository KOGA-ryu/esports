from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import stat
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .availability import (
    MAXIMUM_ARCHIVE_BYTES,
    ChessComArchiveBindingReport,
    _bind_chesscom_archive_bytes,
)
from .storage import AnalysisStore, canonical_json


CHESSCOM_ACQUISITION_SCHEMA = "clean-chess-chesscom-https-acquisition-v1"
CHESSCOM_ACQUISITION_REPORT_SCHEMA = (
    "clean-chess-chesscom-https-acquisition-report-v1"
)
CHESSCOM_ACQUISITION_ID_PREFIX = "chesscom-https-acquisition:"
MAXIMUM_RECEIPT_BYTES = 64 * 1024
DEFAULT_TIMEOUT_SECONDS = 30
MAXIMUM_TIMEOUT_SECONDS = 120
_PLAYER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,49}\Z")
_RECEIPT_CLAIM_BOUNDARY = {
    "contact_email_persisted": False,
    "format_authenticates_historical_https_execution": False,
    "format_is_server_signed": False,
    "request_url_and_response_digest_bound": True,
    "retrieval_clock_is_self_reported_local_utc": True,
}
_HEADER_NAMES = (
    "cache-control",
    "content-encoding",
    "content-type",
    "date",
    "etag",
    "last-modified",
)


class ChessComAcquisitionError(ValueError):
    """The bounded Chess.com acquisition could not be completed safely."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical_utc(value: object) -> str:
    if type(value) is not str:
        raise ChessComAcquisitionError("retrieval timestamp must be a string")
    try:
        parsed = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        raise ChessComAcquisitionError(
            "retrieval timestamp must be canonical UTC"
        ) from None
    return parsed.strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalized_player(value: object) -> str:
    if (
        type(value) is not str
        or value != value.strip()
        or not _PLAYER_RE.fullmatch(value)
    ):
        raise ChessComAcquisitionError(
            "Chess.com player must use 1-50 letters, digits, underscores, or hyphens"
        )
    return value.casefold()


def _validated_month(year: object, month: object) -> tuple[int, int]:
    if type(year) is not int or type(month) is not int:
        raise ChessComAcquisitionError("archive year and month must be integers")
    now = datetime.now(timezone.utc)
    if year < 2007 or year > now.year or month < 1 or month > 12:
        raise ChessComAcquisitionError("archive year or month is outside its range")
    if year == now.year and month > now.month:
        raise ChessComAcquisitionError(
            "a future Chess.com archive month cannot be fetched"
        )
    return year, month


def _validated_contact_email(value: object) -> str:
    if (
        type(value) is not str
        or value != value.strip()
        or not value.isascii()
        or len(value) > 254
        or value.count("@") != 1
        or any(character.isspace() or ord(character) < 32 for character in value)
    ):
        raise ChessComAcquisitionError("contact email is invalid")
    local, domain = value.rsplit("@", 1)
    if (
        not local
        or "." not in domain
        or domain.startswith(".")
        or domain.endswith(".")
    ):
        raise ChessComAcquisitionError("contact email is invalid")
    return value


def _request_url(player: str, year: int, month: int) -> str:
    return (
        f"https://api.chess.com/pub/player/{player}/games/"
        f"{year:04d}/{month:02d}"
    )


def _valid_sha256(value: object) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _header_value(value: object) -> str | None:
    if value is None:
        return None
    if type(value) is not str or len(value.encode("utf-8")) > 2_048:
        raise ChessComAcquisitionError("Chess.com response header is invalid")
    if any(ord(character) < 32 or ord(character) == 127 for character in value):
        raise ChessComAcquisitionError("Chess.com response header contains control data")
    return value


@dataclass(frozen=True, slots=True)
class ChessComArchiveRetrievalReceipt:
    player: str
    year: int
    month: int
    request_url: str
    final_url: str
    retrieved_at_utc: str
    http_status: int
    response_sha256: str
    response_byte_count: int
    response_headers: tuple[tuple[str, str | None], ...]

    def __post_init__(self) -> None:
        player = _normalized_player(self.player)
        year, month = _validated_month(self.year, self.month)
        expected_url = _request_url(player, year, month)
        if self.player != player:
            raise ChessComAcquisitionError("receipt player must be normalized")
        if type(self.request_url) is not str or self.request_url != expected_url:
            raise ChessComAcquisitionError("receipt request URL is invalid")
        if type(self.final_url) is not str or self.final_url != expected_url:
            raise ChessComAcquisitionError("receipt final URL differs from the request URL")
        if _canonical_utc(self.retrieved_at_utc) != self.retrieved_at_utc:
            raise ChessComAcquisitionError("receipt retrieval timestamp is invalid")
        if type(self.http_status) is not int or self.http_status != 200:
            raise ChessComAcquisitionError("receipt HTTP status must be 200")
        if not _valid_sha256(self.response_sha256):
            raise ChessComAcquisitionError("receipt response SHA-256 is invalid")
        if (
            type(self.response_byte_count) is not int
            or self.response_byte_count <= 0
            or self.response_byte_count > MAXIMUM_ARCHIVE_BYTES
        ):
            raise ChessComAcquisitionError("receipt response byte count is invalid")
        if type(self.response_headers) is not tuple or tuple(
            key for key, _ in self.response_headers
        ) != _HEADER_NAMES:
            raise ChessComAcquisitionError("receipt response headers are incomplete")
        for key, value in self.response_headers:
            if type(key) is not str or key not in _HEADER_NAMES:
                raise ChessComAcquisitionError("receipt response header name is invalid")
            _header_value(value)
        encoding = dict(self.response_headers)["content-encoding"]
        if encoding is not None and encoding.casefold() != "identity":
            raise ChessComAcquisitionError("compressed Chess.com responses are unsupported")

    def _payload_mapping(self) -> dict[str, Any]:
        self.__post_init__()
        return {
            "claim_boundary": dict(_RECEIPT_CLAIM_BOUNDARY),
            "http": {
                "final_url": self.final_url,
                "request_url": self.request_url,
                "response_headers": dict(self.response_headers),
                "status": self.http_status,
            },
            "request": {
                "month": self.month,
                "player": self.player,
                "year": self.year,
            },
            "response": {
                "byte_count": self.response_byte_count,
                "sha256": self.response_sha256,
            },
            "retrieved_at_utc": self.retrieved_at_utc,
            "schema": CHESSCOM_ACQUISITION_SCHEMA,
        }

    @property
    def acquisition_id(self) -> str:
        digest = hashlib.sha256(
            canonical_json(self._payload_mapping()).encode("utf-8")
        ).hexdigest()
        return f"{CHESSCOM_ACQUISITION_ID_PREFIX}{digest}"

    def to_mapping(self) -> dict[str, Any]:
        value = self._payload_mapping()
        value["acquisition_id"] = self.acquisition_id
        return value

    def to_bytes(self) -> bytes:
        return (canonical_json(self.to_mapping()) + "\n").encode("utf-8")


@dataclass(frozen=True, slots=True)
class ChessComArchiveAcquisitionReport:
    archive_path: str
    receipt_path: str
    database_path: str
    request_url: str
    dry_run: bool
    status: str
    network_request_count: int
    archive_file_status: str
    receipt_file_status: str
    receipt: ChessComArchiveRetrievalReceipt | None
    binding: ChessComArchiveBindingReport | None

    def to_mapping(self) -> dict[str, Any]:
        return {
            "archive_file_status": self.archive_file_status,
            "archive_path": self.archive_path,
            "binding": None if self.binding is None else self.binding.to_mapping(),
            "claim_boundary": {
                "contact_email_persisted_or_printed": False,
                "dry_run_uses_network": False,
                "dry_run_writes_files_or_database": False,
                "engine_used": False,
                "execution_uses_python_default_https_verification": True,
                "exact_existing_pair_can_avoid_network": True,
                "parallel_or_automatic_retry_used": False,
                "receipt_reuse_authenticates_past_network_execution": False,
            },
            "database_path": self.database_path,
            "dry_run": self.dry_run,
            "network_request_count": self.network_request_count,
            "receipt": None if self.receipt is None else self.receipt.to_mapping(),
            "receipt_file_status": self.receipt_file_status,
            "receipt_path": self.receipt_path,
            "request_url": self.request_url,
            "schema": CHESSCOM_ACQUISITION_REPORT_SCHEMA,
            "status": self.status,
        }


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    value: dict[str, object] = {}
    for key, item in pairs:
        if key in value:
            raise ChessComAcquisitionError(f"receipt repeats JSON key {key!r}")
        value[key] = item
    return value


def _reject_constant(value: str) -> None:
    raise ChessComAcquisitionError(f"receipt contains non-finite value {value}")


def _exact_keys(value: object, keys: set[str], label: str) -> dict[str, object]:
    if type(value) is not dict or set(value) != keys:
        raise ChessComAcquisitionError(f"receipt {label} fields are invalid")
    return value


def _receipt_from_bytes(raw: bytes) -> ChessComArchiveRetrievalReceipt:
    if type(raw) is not bytes or not raw or len(raw) > MAXIMUM_RECEIPT_BYTES:
        raise ChessComAcquisitionError("receipt size is outside the supported bound")
    try:
        value = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        if isinstance(exc, ChessComAcquisitionError):
            raise
        raise ChessComAcquisitionError("receipt must be valid UTF-8 JSON") from exc
    root = _exact_keys(
        value,
        {
            "acquisition_id",
            "claim_boundary",
            "http",
            "request",
            "response",
            "retrieved_at_utc",
            "schema",
        },
        "root",
    )
    if root["schema"] != CHESSCOM_ACQUISITION_SCHEMA:
        raise ChessComAcquisitionError("receipt schema is unsupported")
    if root["claim_boundary"] != _RECEIPT_CLAIM_BOUNDARY:
        raise ChessComAcquisitionError("receipt claim boundary is invalid")
    request = _exact_keys(root["request"], {"month", "player", "year"}, "request")
    http_value = _exact_keys(
        root["http"],
        {"final_url", "request_url", "response_headers", "status"},
        "HTTP",
    )
    response = _exact_keys(root["response"], {"byte_count", "sha256"}, "response")
    headers = _exact_keys(
        http_value["response_headers"], set(_HEADER_NAMES), "response header"
    )
    receipt = ChessComArchiveRetrievalReceipt(
        player=request["player"],
        year=request["year"],
        month=request["month"],
        request_url=http_value["request_url"],
        final_url=http_value["final_url"],
        retrieved_at_utc=root["retrieved_at_utc"],
        http_status=http_value["status"],
        response_sha256=response["sha256"],
        response_byte_count=response["byte_count"],
        response_headers=tuple((name, headers[name]) for name in _HEADER_NAMES),
    )
    if root["acquisition_id"] != receipt.acquisition_id:
        raise ChessComAcquisitionError("receipt acquisition ID does not match its content")
    if raw != receipt.to_bytes():
        raise ChessComAcquisitionError("receipt bytes are not canonical")
    return receipt


def _receipt_matches(
    receipt: ChessComArchiveRetrievalReceipt,
    *,
    player: str,
    year: int,
    month: int,
    request_url: str,
    archive: bytes,
) -> None:
    if (
        receipt.player != player
        or receipt.year != year
        or receipt.month != month
        or receipt.request_url != request_url
        or receipt.final_url != request_url
    ):
        raise ChessComAcquisitionError("existing receipt belongs to another request")
    if (
        receipt.response_byte_count != len(archive)
        or receipt.response_sha256 != hashlib.sha256(archive).hexdigest()
    ):
        raise ChessComAcquisitionError("existing archive does not match its receipt")


def _read_response(response: object) -> bytes:
    headers = getattr(response, "headers", None)
    content_length = None if headers is None else headers.get("Content-Length")
    if content_length is not None:
        if (
            not str(content_length).isdigit()
            or int(content_length) > MAXIMUM_ARCHIVE_BYTES
        ):
            raise ChessComAcquisitionError(
                "Chess.com response Content-Length is invalid or oversized"
            )
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = response.read(64 * 1024)
        if not chunk:
            break
        if type(chunk) is not bytes:
            raise ChessComAcquisitionError("Chess.com response did not return bytes")
        total += len(chunk)
        if total > MAXIMUM_ARCHIVE_BYTES:
            raise ChessComAcquisitionError("Chess.com response exceeds 64 MiB")
        chunks.append(chunk)
    raw = b"".join(chunks)
    if not raw:
        raise ChessComAcquisitionError("Chess.com response is empty")
    if content_length is not None and int(content_length) != len(raw):
        raise ChessComAcquisitionError("Chess.com response length is incomplete")
    return raw


def _fetch(
    *,
    player: str,
    year: int,
    month: int,
    request_url: str,
    contact_email: str,
    timeout_seconds: int,
) -> tuple[bytes, ChessComArchiveRetrievalReceipt]:
    user_agent = f"clean-chess-analysis-engine/0.1 (contact: {contact_email})"
    request = urllib.request.Request(
        request_url,
        headers={
            "Accept": "application/json",
            "Accept-Encoding": "identity",
            "User-Agent": user_agent,
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            status = getattr(response, "status", None)
            if type(status) is not int or status != 200:
                raise ChessComAcquisitionError(
                    f"Chess.com returned unsupported HTTP status {status!r}"
                )
            final_url = response.geturl()
            if type(final_url) is not str or final_url != request_url:
                raise ChessComAcquisitionError(
                    "Chess.com redirected the request to a different URL"
                )
            raw = _read_response(response)
            response_headers = tuple(
                (name, _header_value(response.headers.get(name)))
                for name in _HEADER_NAMES
            )
    except urllib.error.HTTPError as exc:
        retry_after = exc.headers.get("Retry-After") if exc.headers is not None else None
        exc.close()
        detail = f"; Retry-After={retry_after}" if retry_after else ""
        raise ChessComAcquisitionError(
            f"Chess.com returned HTTP {exc.code}{detail}; no automatic retry was made"
        ) from None
    except urllib.error.URLError as exc:
        raise ChessComAcquisitionError(f"Chess.com request failed: {exc.reason}") from None
    except TimeoutError:
        raise ChessComAcquisitionError("Chess.com request timed out") from None
    receipt = ChessComArchiveRetrievalReceipt(
        player=player,
        year=year,
        month=month,
        request_url=request_url,
        final_url=final_url,
        retrieved_at_utc=_utc_now(),
        http_status=200,
        response_sha256=hashlib.sha256(raw).hexdigest(),
        response_byte_count=len(raw),
        response_headers=response_headers,
    )
    return raw, receipt


def _open_parent(path: Path) -> int:
    flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise ChessComAcquisitionError(
            "archive output parent must be an existing non-symlink directory"
        ) from exc
    if not stat.S_ISDIR(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise ChessComAcquisitionError("archive output parent is not a directory")
    return descriptor


def _assert_parent_binding(parent_fd: int, parent: Path) -> None:
    opened = os.fstat(parent_fd)
    current = os.stat(parent, follow_symlinks=False)
    if not stat.S_ISDIR(current.st_mode) or (opened.st_dev, opened.st_ino) != (
        current.st_dev,
        current.st_ino,
    ):
        raise ChessComAcquisitionError("archive output parent changed during acquisition")


def _validated_parent_identity(
    value: tuple[int, int] | None,
) -> tuple[int, int] | None:
    if value is None:
        return None
    if (
        type(value) is not tuple
        or len(value) != 2
        or any(type(item) is not int or item < 0 for item in value)
    ):
        raise TypeError("expected parent identity must be an exact device/inode pair")
    return value


def _assert_expected_parent_identity(
    parent_fd: int,
    expected: tuple[int, int] | None,
) -> None:
    if expected is None:
        return
    opened = os.fstat(parent_fd)
    if not stat.S_ISDIR(opened.st_mode) or (opened.st_dev, opened.st_ino) != expected:
        raise ChessComAcquisitionError(
            "opened acquisition parent differs from the runner's retained root"
        )


def _entry_exists(parent_fd: int, name: str) -> bool:
    try:
        metadata = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(metadata.st_mode):
        raise ChessComAcquisitionError("archive output target must be a regular file")
    if stat.S_IMODE(metadata.st_mode) != 0o600:
        raise ChessComAcquisitionError("existing acquisition files must use mode 0600")
    return True


def _read_direct(parent_fd: int, name: str, maximum_bytes: int) -> bytes:
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    descriptor = os.open(name, flags, dir_fd=parent_fd)
    try:
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or stat.S_IMODE(metadata.st_mode) != 0o600
        ):
            raise ChessComAcquisitionError("acquisition file type or mode changed")
        if metadata.st_size <= 0 or metadata.st_size > maximum_bytes:
            raise ChessComAcquisitionError("acquisition file size is outside its bound")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(descriptor, min(64 * 1024, maximum_bytes + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > maximum_bytes:
                raise ChessComAcquisitionError("acquisition file exceeds its bound")
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def _cleanup_stale_staging(parent_fd: int, name: str) -> None:
    """Remove only same-target staging files whose recorded process is gone."""

    name_digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:16]
    pattern = re.compile(
        rf"\.chess-acq-{name_digest}-([1-9][0-9]{{0,18}})-[0-9a-f]{{24}}\.tmp\Z"
    )
    removed = False
    for candidate in os.listdir(parent_fd):
        match = pattern.fullmatch(candidate)
        if match is None:
            continue
        process_id = int(match.group(1))
        if process_id == os.getpid():
            continue
        try:
            os.kill(process_id, 0)
        except ProcessLookupError:
            pass
        except PermissionError:
            continue
        else:
            continue
        try:
            metadata = os.stat(
                candidate,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            continue
        if (
            not stat.S_ISREG(metadata.st_mode)
            or stat.S_IMODE(metadata.st_mode) != 0o600
        ):
            raise ChessComAcquisitionError(
                "stale acquisition staging entry is not a private regular file"
            )
        os.unlink(candidate, dir_fd=parent_fd)
        removed = True
    if removed:
        os.fsync(parent_fd)


def _create_direct(parent_fd: int, name: str, raw: bytes) -> None:
    name_digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:16]
    staging_name = (
        f".chess-acq-{name_digest}-{os.getpid()}-{secrets.token_hex(12)}.tmp"
    )
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(staging_name, flags, 0o600, dir_fd=parent_fd)
    link_created = False
    primary_error: BaseException | None = None
    try:
        view = memoryview(raw)
        offset = 0
        while offset < len(view):
            written = os.write(descriptor, view[offset:])
            if written <= 0:
                raise ChessComAcquisitionError(
                    "acquisition staging write made no progress"
                )
            offset += written
        os.fsync(descriptor)
        opened = os.fstat(descriptor)
        named = os.stat(staging_name, dir_fd=parent_fd, follow_symlinks=False)
        expected_identity = (opened.st_dev, opened.st_ino)
        if (
            not stat.S_ISREG(opened.st_mode)
            or stat.S_IMODE(opened.st_mode) != 0o600
            or opened.st_size != len(raw)
            or (named.st_dev, named.st_ino) != expected_identity
            or not stat.S_ISREG(named.st_mode)
            or stat.S_IMODE(named.st_mode) != 0o600
            or named.st_size != len(raw)
        ):
            raise ChessComAcquisitionError("created acquisition file is not mode 0600")
        os.link(
            staging_name,
            name,
            src_dir_fd=parent_fd,
            dst_dir_fd=parent_fd,
            follow_symlinks=False,
        )
        link_created = True
        published = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if (
            (published.st_dev, published.st_ino) != expected_identity
            or not stat.S_ISREG(published.st_mode)
            or stat.S_IMODE(published.st_mode) != 0o600
            or published.st_size != len(raw)
        ):
            raise ChessComAcquisitionError(
                "published acquisition file differs from its staged inode"
            )
        os.fsync(parent_fd)
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        cleanup_error: OSError | None = None
        try:
            descriptor_to_close = descriptor
            descriptor = -1
            os.close(descriptor_to_close)
        except OSError as exc:
            cleanup_error = exc
        try:
            try:
                os.unlink(staging_name, dir_fd=parent_fd)
            except FileNotFoundError:
                pass
        except OSError as exc:
            cleanup_error = cleanup_error or exc
        finally:
            if link_created:
                try:
                    os.fsync(parent_fd)
                except OSError as exc:
                    cleanup_error = cleanup_error or exc
        if primary_error is None and cleanup_error is not None:
            raise ChessComAcquisitionError(
                "could not finish acquisition staging cleanup"
            ) from cleanup_error


def _read_mode_0600_file(
    path: Path,
    *,
    maximum_bytes: int,
    _expected_parent_identity: tuple[int, int] | None = None,
) -> bytes:
    """Read one bounded regular file through a pinned non-symlink parent."""
    if not isinstance(path, Path) or not path.is_absolute():
        raise TypeError("exact file path must be an absolute Path")
    if type(maximum_bytes) is not int or maximum_bytes <= 0:
        raise TypeError("exact file size bound must be a positive integer")
    expected_parent_identity = _validated_parent_identity(
        _expected_parent_identity
    )
    parent_fd = _open_parent(path.parent)
    try:
        _assert_expected_parent_identity(parent_fd, expected_parent_identity)
        if not _entry_exists(parent_fd, path.name):
            raise ChessComAcquisitionError("exact file does not exist")
        raw = _read_direct(parent_fd, path.name, maximum_bytes)
        _assert_parent_binding(parent_fd, path.parent)
        return raw
    finally:
        os.close(parent_fd)


def _plan_or_create_mode_0600_file(
    path: Path,
    raw: bytes,
    *,
    maximum_bytes: int,
    execute: bool,
    _expected_parent_identity: tuple[int, int] | None = None,
) -> str:
    """Plan, exact-reuse, or crash-safely publish one bounded private artifact."""
    if not isinstance(path, Path) or not path.is_absolute():
        raise TypeError("exact file path must be an absolute Path")
    if type(raw) is not bytes or not raw or len(raw) > maximum_bytes:
        raise ChessComAcquisitionError("exact file bytes are outside their bound")
    if type(execute) is not bool:
        raise TypeError("exact file execute flag must be boolean")
    expected_parent_identity = _validated_parent_identity(
        _expected_parent_identity
    )
    parent_fd = _open_parent(path.parent)
    try:
        _assert_expected_parent_identity(parent_fd, expected_parent_identity)
        if execute:
            _cleanup_stale_staging(parent_fd, path.name)
        exists = _entry_exists(parent_fd, path.name)
        if exists:
            if _read_direct(parent_fd, path.name, maximum_bytes) != raw:
                raise ChessComAcquisitionError(
                    "existing exact file differs from the required bytes"
                )
            _assert_parent_binding(parent_fd, path.parent)
            return "reused"
        if not execute:
            _assert_parent_binding(parent_fd, path.parent)
            return "would-create"
        _assert_parent_binding(parent_fd, path.parent)
        try:
            _create_direct(parent_fd, path.name, raw)
            status = "created"
        except FileExistsError:
            status = "reused"
        _assert_parent_binding(parent_fd, path.parent)
        if _read_direct(parent_fd, path.name, maximum_bytes) != raw:
            raise ChessComAcquisitionError(
                "published exact file differs from the required bytes"
            )
        return status
    finally:
        os.close(parent_fd)


def acquire_chesscom_archive(
    store: AnalysisStore,
    *,
    player: str,
    year: int,
    month: int,
    archive_path: Path,
    contact_email: str,
    execute: bool = False,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    _require_structured_scope: bool = False,
    _expected_parent_identity: tuple[int, int] | None = None,
    _defer_database_binding: bool = False,
) -> ChessComArchiveAcquisitionReport:
    """Plan or perform one serial Chess.com monthly archive retrieval."""
    if not isinstance(store, AnalysisStore):
        raise TypeError("Chess.com acquisition store must be an AnalysisStore")
    if store.path.is_symlink() or not store.path.is_file():
        raise ChessComAcquisitionError(
            "analysis database must be an existing non-symlink file"
        )
    if type(execute) is not bool:
        raise TypeError("Chess.com acquisition execute flag must be boolean")
    if type(_require_structured_scope) is not bool:
        raise TypeError("structured Chess.com scope requirement must be boolean")
    if type(_defer_database_binding) is not bool:
        raise TypeError("deferred Chess.com binding flag must be boolean")
    expected_parent_identity = _validated_parent_identity(
        _expected_parent_identity
    )
    if (
        type(timeout_seconds) is not int
        or not 1 <= timeout_seconds <= MAXIMUM_TIMEOUT_SECONDS
    ):
        raise ChessComAcquisitionError("HTTP timeout must be between 1 and 120 seconds")
    normalized_player = _normalized_player(player)
    year, month = _validated_month(year, month)
    contact = _validated_contact_email(contact_email)
    if not isinstance(archive_path, Path):
        raise TypeError("archive output path must be a Path")
    archive = archive_path.expanduser().absolute()
    if archive.name in {"", ".", ".."}:
        raise ChessComAcquisitionError("archive output filename is invalid")
    receipt_path = Path(f"{archive}.receipt.json")
    request_url = _request_url(normalized_player, year, month)
    parent_fd = _open_parent(archive.parent)
    try:
        _assert_expected_parent_identity(parent_fd, expected_parent_identity)
        if execute:
            _cleanup_stale_staging(parent_fd, archive.name)
            _cleanup_stale_staging(parent_fd, receipt_path.name)
        archive_exists = _entry_exists(parent_fd, archive.name)
        receipt_exists = _entry_exists(parent_fd, receipt_path.name)
        if archive_exists != receipt_exists and not execute:
            raise ChessComAcquisitionError(
                "dry run found an incomplete archive/receipt pair; execute may repair it"
            )

        raw: bytes | None = None
        receipt: ChessComArchiveRetrievalReceipt | None = None
        binding: ChessComArchiveBindingReport | None = None
        network_count = 0

        if archive_exists and receipt_exists:
            raw = _read_direct(parent_fd, archive.name, MAXIMUM_ARCHIVE_BYTES)
            receipt_raw = _read_direct(
                parent_fd, receipt_path.name, MAXIMUM_RECEIPT_BYTES
            )
            receipt = _receipt_from_bytes(receipt_raw)
            _receipt_matches(
                receipt,
                player=normalized_player,
                year=year,
                month=month,
                request_url=request_url,
                archive=raw,
            )
            binding = _bind_chesscom_archive_bytes(
                store,
                archive_path=archive,
                raw=raw,
                dry_run=not execute or _defer_database_binding,
                expected_player=normalized_player,
                expected_year=year,
                expected_month=month,
                require_structured_scope=_require_structured_scope,
            )
            if not execute:
                status = "exact-reuse-planned"
            elif _defer_database_binding:
                status = "exact-reuse-binding-deferred"
            else:
                status = "reused-and-bound"
            archive_status = receipt_status = "reused"
        elif not execute:
            status = "planned"
            archive_status = receipt_status = "absent"
        else:
            fetched_raw, fetched_receipt = _fetch(
                player=normalized_player,
                year=year,
                month=month,
                request_url=request_url,
                contact_email=contact,
                timeout_seconds=timeout_seconds,
            )
            network_count = 1
            raw = fetched_raw
            if archive_exists:
                existing_raw = _read_direct(
                    parent_fd, archive.name, MAXIMUM_ARCHIVE_BYTES
                )
                if existing_raw != fetched_raw:
                    raise ChessComAcquisitionError(
                        "incomplete existing archive differs from the current response"
                    )
                raw = existing_raw
            if receipt_exists:
                existing_receipt_raw = _read_direct(
                    parent_fd, receipt_path.name, MAXIMUM_RECEIPT_BYTES
                )
                receipt = _receipt_from_bytes(existing_receipt_raw)
                _receipt_matches(
                    receipt,
                    player=normalized_player,
                    year=year,
                    month=month,
                    request_url=request_url,
                    archive=fetched_raw,
                )
            else:
                receipt = fetched_receipt

            _bind_chesscom_archive_bytes(
                store,
                archive_path=archive,
                raw=raw,
                dry_run=True,
                expected_player=normalized_player,
                expected_year=year,
                expected_month=month,
                require_structured_scope=_require_structured_scope,
            )
            _assert_parent_binding(parent_fd, archive.parent)
            if not archive_exists:
                _create_direct(parent_fd, archive.name, raw)
            if not receipt_exists:
                _create_direct(parent_fd, receipt_path.name, receipt.to_bytes())
            _assert_parent_binding(parent_fd, archive.parent)
            if _read_direct(parent_fd, archive.name, MAXIMUM_ARCHIVE_BYTES) != raw:
                raise ChessComAcquisitionError("published archive bytes changed")
            if _read_direct(
                parent_fd, receipt_path.name, MAXIMUM_RECEIPT_BYTES
            ) != receipt.to_bytes():
                raise ChessComAcquisitionError("published receipt bytes changed")
            binding = _bind_chesscom_archive_bytes(
                store,
                archive_path=archive,
                raw=raw,
                dry_run=_defer_database_binding,
                expected_player=normalized_player,
                expected_year=year,
                expected_month=month,
                require_structured_scope=_require_structured_scope,
            )
            repaired = archive_exists or receipt_exists
            if _defer_database_binding:
                status = (
                    "repaired-binding-deferred"
                    if repaired
                    else "created-binding-deferred"
                )
            else:
                status = "repaired-and-bound" if repaired else "created-and-bound"
            archive_status = "reused" if archive_exists else "created"
            receipt_status = "reused" if receipt_exists else "created"

        return ChessComArchiveAcquisitionReport(
            archive_path=str(archive),
            receipt_path=str(receipt_path),
            database_path=str(store.path),
            request_url=request_url,
            dry_run=not execute,
            status=status,
            network_request_count=network_count,
            archive_file_status=archive_status,
            receipt_file_status=receipt_status,
            receipt=receipt,
            binding=binding,
        )
    finally:
        os.close(parent_fd)
