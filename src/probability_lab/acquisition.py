"""Exact-byte source acquisitions linked to the probability ledger."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
import hashlib
import os
from pathlib import Path
import sqlite3
import tempfile
from typing import Iterable

from probability_lab.canonical import semantic_id
from probability_lab.domain import parse_utc_text, require_nonempty, require_utc, utc_text
from probability_lab.ledger import LedgerConflictError, LedgerNotFoundError, ProbabilityLedger
from probability_lab.lichess import LichessHttpResponse


_MIGRATION_ID = "2026-08-15-source-acquisitions-v1"
_DISPOSITIONS = frozenset({"candidate", "validated", "parser_error", "blocked"})


_MIGRATION = """
CREATE TABLE source_acquisitions (
    acquisition_id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL,
    source_kind TEXT NOT NULL,
    canonical_url TEXT NOT NULL,
    retrieved_at_utc TEXT NOT NULL,
    status_code INTEGER NOT NULL,
    content_type TEXT NOT NULL,
    content_length INTEGER,
    retry_after TEXT,
    final_url TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    raw_content_path TEXT NOT NULL,
    UNIQUE(request_id, status_code, final_url, content_hash)
) STRICT;

CREATE TABLE source_acquisition_assessments (
    id INTEGER PRIMARY KEY,
    acquisition_id TEXT NOT NULL REFERENCES source_acquisitions(acquisition_id),
    disposition TEXT NOT NULL CHECK (
        disposition IN ('candidate', 'validated', 'parser_error', 'blocked')
    ),
    reason_code TEXT NOT NULL,
    classifier_version TEXT NOT NULL,
    detail TEXT NOT NULL,
    assessed_at_utc TEXT NOT NULL,
    UNIQUE(acquisition_id, disposition, reason_code, classifier_version)
) STRICT;

CREATE TABLE match_source_links (
    acquisition_id TEXT NOT NULL REFERENCES source_acquisitions(acquisition_id),
    match_id TEXT NOT NULL REFERENCES match_observations(match_id),
    parser_version TEXT NOT NULL,
    linked_at_utc TEXT NOT NULL,
    PRIMARY KEY(acquisition_id, match_id)
) STRICT;

CREATE INDEX source_acquisitions_request_order
ON source_acquisitions(request_id, retrieved_at_utc, acquisition_id);

CREATE TRIGGER source_acquisitions_append_only_update
BEFORE UPDATE ON source_acquisitions
BEGIN SELECT RAISE(ABORT, 'source_acquisitions is append-only'); END;
CREATE TRIGGER source_acquisitions_append_only_delete
BEFORE DELETE ON source_acquisitions
BEGIN SELECT RAISE(ABORT, 'source_acquisitions is append-only'); END;
CREATE TRIGGER source_assessments_append_only_update
BEFORE UPDATE ON source_acquisition_assessments
BEGIN SELECT RAISE(ABORT, 'source acquisition assessments are append-only'); END;
CREATE TRIGGER source_assessments_append_only_delete
BEFORE DELETE ON source_acquisition_assessments
BEGIN SELECT RAISE(ABORT, 'source acquisition assessments are append-only'); END;
CREATE TRIGGER match_source_links_append_only_update
BEFORE UPDATE ON match_source_links
BEGIN SELECT RAISE(ABORT, 'match source links are append-only'); END;
CREATE TRIGGER match_source_links_append_only_delete
BEFORE DELETE ON match_source_links
BEGIN SELECT RAISE(ABORT, 'match source links are append-only'); END;

CREATE TRIGGER source_validated_requires_candidate
BEFORE INSERT ON source_acquisition_assessments
WHEN NEW.disposition = 'validated' AND NOT EXISTS (
    SELECT 1 FROM source_acquisition_assessments
    WHERE acquisition_id = NEW.acquisition_id AND disposition = 'candidate'
)
BEGIN SELECT RAISE(ABORT, 'validated acquisition requires candidate assessment'); END;

CREATE TRIGGER source_terminal_trust_conflict
BEFORE INSERT ON source_acquisition_assessments
WHEN (
    NEW.disposition = 'blocked' AND EXISTS (
        SELECT 1 FROM source_acquisition_assessments
        WHERE acquisition_id = NEW.acquisition_id AND disposition = 'validated'
    )
) OR (
    NEW.disposition = 'validated' AND EXISTS (
        SELECT 1 FROM source_acquisition_assessments
        WHERE acquisition_id = NEW.acquisition_id AND disposition = 'blocked'
    )
)
BEGIN SELECT RAISE(ABORT, 'source acquisition trust state conflicts'); END;

CREATE TRIGGER source_blocked_is_terminal
BEFORE INSERT ON source_acquisition_assessments
WHEN NEW.disposition <> 'blocked' AND EXISTS (
    SELECT 1 FROM source_acquisition_assessments
    WHERE acquisition_id = NEW.acquisition_id AND disposition = 'blocked'
)
BEGIN SELECT RAISE(ABORT, 'blocked source acquisition is terminal'); END;

CREATE TRIGGER match_source_links_require_validated
BEFORE INSERT ON match_source_links
WHEN NOT EXISTS (
    SELECT 1 FROM source_acquisition_assessments
    WHERE acquisition_id = NEW.acquisition_id AND disposition = 'validated'
) OR EXISTS (
    SELECT 1 FROM source_acquisition_assessments
    WHERE acquisition_id = NEW.acquisition_id AND disposition = 'blocked'
)
BEGIN SELECT RAISE(ABORT, 'match source link requires validated acquisition'); END;
"""


@dataclass(frozen=True, slots=True)
class SourceAcquisition:
    acquisition_id: str
    request_id: str
    source_kind: str
    canonical_url: str
    retrieved_at_utc: datetime
    status_code: int
    content_type: str
    content_length: int | None
    retry_after: str | None
    final_url: str
    content_hash: str
    raw_content_path: str


def _row_to_acquisition(row: sqlite3.Row) -> SourceAcquisition:
    return SourceAcquisition(
        acquisition_id=row["acquisition_id"],
        request_id=row["request_id"],
        source_kind=row["source_kind"],
        canonical_url=row["canonical_url"],
        retrieved_at_utc=parse_utc_text(row["retrieved_at_utc"], "retrieved_at_utc"),
        status_code=row["status_code"],
        content_type=row["content_type"],
        content_length=row["content_length"],
        retry_after=row["retry_after"],
        final_url=row["final_url"],
        content_hash=row["content_hash"],
        raw_content_path=row["raw_content_path"],
    )


class AcquisitionStore:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        with ProbabilityLedger(database_path):
            pass
        self.evidence_root = database_path.parent / f"{database_path.name}.evidence"
        self.evidence_root.mkdir(parents=True, exist_ok=True)
        os.chmod(self.evidence_root, 0o700)
        with closing(self._connect()) as connection:
            with connection:
                applied = connection.execute(
                    "SELECT 1 FROM schema_migrations WHERE migration_id = ?",
                    (_MIGRATION_ID,),
                ).fetchone()
                if applied is None:
                    connection.executescript(
                        "BEGIN IMMEDIATE;\n"
                        + _MIGRATION
                        + "\nINSERT INTO schema_migrations(migration_id) VALUES "
                        + f"('{_MIGRATION_ID}');\nCOMMIT;"
                    )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        return connection

    def _raw_path(self, content_hash: str) -> tuple[Path, str]:
        relative = Path("raw") / "sha256" / content_hash[:2] / f"{content_hash}.bin"
        return self.evidence_root / relative, str(relative)

    def _save_raw(self, content_hash: str, body: bytes) -> str:
        path, relative = self._raw_path(content_hash)
        path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(path.parent.parent, 0o700)
        os.chmod(path.parent, 0o700)
        if path.exists():
            if path.read_bytes() != body:
                raise LedgerConflictError("content-addressed acquisition bytes conflict")
            return relative
        descriptor, temporary_name = tempfile.mkstemp(prefix="acquisition-", dir=path.parent)
        try:
            with os.fdopen(descriptor, "wb") as output:
                output.write(body)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary_name, path)
            os.chmod(path, 0o600)
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)
        return relative

    def preserve_lichess_response(
        self,
        response: LichessHttpResponse,
        *,
        retrieved_at_utc: datetime,
    ) -> SourceAcquisition:
        require_utc(retrieved_at_utc, "retrieved_at_utc")
        content_hash = hashlib.sha256(response.body).hexdigest()
        raw_path = self._save_raw(content_hash, response.body)
        identity = {
            "content_hash": content_hash,
            "final_url": response.final_url,
            "request_id": response.request.request_id,
            "status_code": response.status_code,
        }
        acquisition_id = semantic_id("source-acquisition-v1", identity)
        values = (
            acquisition_id,
            response.request.request_id,
            "lichess_user_game_export",
            response.request.canonical_url,
            utc_text(retrieved_at_utc),
            response.status_code,
            response.content_type,
            response.content_length,
            response.retry_after,
            response.final_url,
            content_hash,
            raw_path,
        )
        with closing(self._connect()) as connection:
            with connection:
                existing = connection.execute(
                    "SELECT * FROM source_acquisitions WHERE acquisition_id = ?",
                    (acquisition_id,),
                ).fetchone()
                if existing is None:
                    connection.execute(
                        """
                        INSERT INTO source_acquisitions(
                            acquisition_id, request_id, source_kind, canonical_url,
                            retrieved_at_utc, status_code, content_type, content_length,
                            retry_after, final_url, content_hash, raw_content_path
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        values,
                    )
                    existing = connection.execute(
                        "SELECT * FROM source_acquisitions WHERE acquisition_id = ?",
                        (acquisition_id,),
                    ).fetchone()
                assert existing is not None
                if existing["content_hash"] != content_hash:
                    raise LedgerConflictError("source acquisition identity conflict")
                return _row_to_acquisition(existing)

    def assess(
        self,
        acquisition: SourceAcquisition,
        *,
        disposition: str,
        reason_code: str,
        classifier_version: str,
        detail: str,
        assessed_at_utc: datetime,
    ) -> bool:
        if disposition not in _DISPOSITIONS:
            raise ValueError("unsupported source acquisition disposition")
        for value, name in (
            (reason_code, "reason_code"),
            (classifier_version, "classifier_version"),
            (detail, "detail"),
        ):
            require_nonempty(value, name)
        require_utc(assessed_at_utc, "assessed_at_utc")
        with closing(self._connect()) as connection:
            with connection:
                cursor = connection.execute(
                    """
                    INSERT OR IGNORE INTO source_acquisition_assessments(
                        acquisition_id, disposition, reason_code, classifier_version,
                        detail, assessed_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        acquisition.acquisition_id,
                        disposition,
                        reason_code,
                        classifier_version,
                        detail,
                        utc_text(assessed_at_utc),
                    ),
                )
                return cursor.rowcount == 1

    def link_matches(
        self,
        acquisition: SourceAcquisition,
        match_ids: Iterable[str],
        *,
        parser_version: str,
        linked_at_utc: datetime,
    ) -> int:
        require_nonempty(parser_version, "parser_version")
        require_utc(linked_at_utc, "linked_at_utc")
        unique_ids = tuple(sorted(set(match_ids)))
        inserted = 0
        with closing(self._connect()) as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                for match_id in unique_ids:
                    require_nonempty(match_id, "match_id")
                    cursor = connection.execute(
                        """
                        INSERT OR IGNORE INTO match_source_links(
                            acquisition_id, match_id, parser_version, linked_at_utc
                        ) VALUES (?, ?, ?, ?)
                        """,
                        (
                            acquisition.acquisition_id,
                            match_id,
                            parser_version,
                            utc_text(linked_at_utc),
                        ),
                    )
                    inserted += cursor.rowcount
        return inserted

    def load_raw(self, acquisition: SourceAcquisition) -> bytes:
        path = self.evidence_root / acquisition.raw_content_path
        body = path.read_bytes()
        if hashlib.sha256(body).hexdigest() != acquisition.content_hash:
            raise LedgerConflictError("source acquisition raw bytes failed hash verification")
        return body

    def get(self, acquisition_id: str) -> SourceAcquisition:
        require_nonempty(acquisition_id, "acquisition_id")
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT * FROM source_acquisitions WHERE acquisition_id = ?",
                (acquisition_id,),
            ).fetchone()
        if row is None:
            raise LedgerNotFoundError("source acquisition does not exist")
        return _row_to_acquisition(row)

    def require_validated(self, acquisition: SourceAcquisition) -> None:
        with closing(self._connect()) as connection:
            dispositions = {
                row[0]
                for row in connection.execute(
                    "SELECT disposition FROM source_acquisition_assessments "
                    "WHERE acquisition_id = ?",
                    (acquisition.acquisition_id,),
                ).fetchall()
            }
        if "validated" not in dispositions or "blocked" in dispositions:
            raise LedgerConflictError("source acquisition is not validated for promotion")


def read_acquisition_rows(database_path: Path) -> tuple[dict[str, object], ...]:
    if not database_path.is_file():
        raise LedgerNotFoundError(f"ledger does not exist: {database_path}")
    with closing(sqlite3.connect(f"file:{database_path}?mode=ro", uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        try:
            rows = connection.execute(
                """
                SELECT a.*, COUNT(DISTINCT l.match_id) AS linked_matches,
                       GROUP_CONCAT(DISTINCT s.disposition) AS dispositions
                FROM source_acquisitions AS a
                LEFT JOIN match_source_links AS l USING(acquisition_id)
                LEFT JOIN source_acquisition_assessments AS s USING(acquisition_id)
                GROUP BY a.acquisition_id
                ORDER BY a.retrieved_at_utc, a.acquisition_id
                """
            ).fetchall()
        except sqlite3.OperationalError as exc:
            raise LedgerNotFoundError("ledger has no source acquisition migration") from exc
        return tuple(
            {
                "acquisition_id": row["acquisition_id"],
                "canonical_url": row["canonical_url"],
                "content_hash": row["content_hash"],
                "content_type": row["content_type"],
                "dispositions": sorted((row["dispositions"] or "").split(",")),
                "linked_matches": row["linked_matches"],
                "retrieved_at_utc": row["retrieved_at_utc"],
                "status_code": row["status_code"],
            }
            for row in rows
        )
