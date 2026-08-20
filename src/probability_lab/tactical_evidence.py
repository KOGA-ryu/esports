"""Append-only exact-source and two-stage tactical extraction evidence."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
import tempfile

from probability_lab.canonical import semantic_id
from probability_lab.domain import DomainValidationError, require_utc, utc_text
from probability_lab.ledger import LedgerConflictError, LedgerNotFoundError, ProbabilityLedger
from probability_lab.san import SAN_CONVERTER_VERSION
from probability_lab.stockfish import MAX_ENGINE_OUTPUT_BYTES, STOCKFISH_ADAPTER_VERSION
from probability_lab.tactical import (
    TACTICAL_EXTRACTOR_VERSION,
    TacticalExtraction,
    TacticalStageEvidence,
)
from probability_lab.tactical_pgn import TACTICAL_PGN_PARSER_VERSION, TacticalPgnBatch


_MIGRATION_ID = "2026-08-15-tactical-extraction-v1"
_SOURCE_PRESERVATION_MIGRATION_ID = (
    "2026-08-15-tactical-source-preservations-v1"
)
_LINK_CLAIM_MIGRATION_ID = "2026-08-15-tactical-pgn-link-claims-v1"


_MIGRATION = """
CREATE TABLE tactical_pgn_sources (
    source_record_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    source_content_sha256 TEXT NOT NULL,
    source_byte_length INTEGER NOT NULL CHECK(source_byte_length >= 1),
    parser_version TEXT NOT NULL,
    san_converter_version TEXT NOT NULL,
    raw_content_path TEXT NOT NULL,
    response_game_count INTEGER NOT NULL CHECK(response_game_count >= 1),
    content_hash TEXT NOT NULL,
    UNIQUE(source_id, source_content_sha256)
) STRICT;

CREATE TABLE tactical_extraction_runs (
    run_id TEXT PRIMARY KEY,
    source_record_id TEXT NOT NULL REFERENCES tactical_pgn_sources(source_record_id),
    extractor_version TEXT NOT NULL,
    engine_adapter_version TEXT NOT NULL,
    cheap_run_id TEXT NOT NULL,
    deep_run_id TEXT,
    engine_name TEXT NOT NULL,
    engine_author TEXT NOT NULL,
    engine_binary_sha256 TEXT NOT NULL,
    engine_resolved_path TEXT NOT NULL,
    scan_node_limit INTEGER NOT NULL CHECK(scan_node_limit BETWEEN 1000 AND 1000000),
    validation_node_limit INTEGER NOT NULL CHECK(validation_node_limit BETWEEN 1000 AND 1000000),
    threads INTEGER NOT NULL CHECK(threads = 1),
    clear_hash_each_position INTEGER NOT NULL CHECK(clear_hash_each_position = 1),
    uci_show_wdl INTEGER NOT NULL CHECK(uci_show_wdl = 1),
    hash_mebibytes INTEGER NOT NULL CHECK(hash_mebibytes BETWEEN 1 AND 1024),
    max_engine_output_bytes INTEGER NOT NULL CHECK(max_engine_output_bytes >= 1),
    timeout_seconds REAL NOT NULL CHECK(timeout_seconds BETWEEN 2.0 AND 120.0),
    scan_minimum_loss_cp INTEGER NOT NULL CHECK(scan_minimum_loss_cp BETWEEN 1 AND 10000),
    validation_minimum_loss_cp INTEGER NOT NULL
        CHECK(validation_minimum_loss_cp BETWEEN 1 AND 10000),
    max_candidates INTEGER NOT NULL CHECK(max_candidates BETWEEN 1 AND 1000),
    source_game_offset INTEGER NOT NULL CHECK(source_game_offset >= 0),
    game_count INTEGER NOT NULL CHECK(game_count >= 1),
    input_position_count INTEGER NOT NULL CHECK(input_position_count >= game_count),
    shallow_shortlist_count INTEGER NOT NULL CHECK(shallow_shortlist_count >= 0),
    candidate_count INTEGER NOT NULL CHECK(candidate_count >= 0),
    validated_candidate_count INTEGER NOT NULL CHECK(validated_candidate_count >= 0),
    content_hash TEXT NOT NULL,
    CHECK(validation_node_limit > scan_node_limit),
    CHECK(candidate_count = shallow_shortlist_count),
    CHECK(validated_candidate_count <= candidate_count),
    CHECK((candidate_count = 0 AND deep_run_id IS NULL)
       OR (candidate_count > 0 AND deep_run_id IS NOT NULL))
) STRICT;

CREATE TABLE tactical_candidates (
    run_id TEXT NOT NULL REFERENCES tactical_extraction_runs(run_id),
    candidate_id TEXT NOT NULL,
    match_id TEXT NOT NULL,
    ply INTEGER NOT NULL CHECK(ply >= 1),
    side_to_move TEXT NOT NULL CHECK(side_to_move IN ('white', 'black')),
    pre_move_fen TEXT NOT NULL,
    played_move_uci TEXT NOT NULL,
    cheap_run_id TEXT NOT NULL,
    cheap_best_move_uci TEXT NOT NULL,
    cheap_pv_uci TEXT NOT NULL,
    cheap_pre_score_kind TEXT NOT NULL CHECK(cheap_pre_score_kind IN ('cp', 'mate')),
    cheap_pre_centipawns_for_mover INTEGER,
    cheap_pre_mate_for_mover INTEGER,
    cheap_post_score_kind TEXT NOT NULL CHECK(cheap_post_score_kind IN ('cp', 'mate')),
    cheap_post_centipawns_for_mover INTEGER,
    cheap_post_mate_for_mover INTEGER,
    cheap_centipawn_loss INTEGER CHECK(cheap_centipawn_loss >= 0),
    cheap_mate_transition INTEGER NOT NULL CHECK(cheap_mate_transition IN (0, 1)),
    cheap_ordering_loss INTEGER NOT NULL CHECK(cheap_ordering_loss >= 0),
    cheap_pre_depth INTEGER NOT NULL CHECK(cheap_pre_depth >= 1),
    cheap_post_depth INTEGER NOT NULL CHECK(cheap_post_depth >= 1),
    cheap_pre_nodes INTEGER NOT NULL CHECK(cheap_pre_nodes >= 1),
    cheap_post_nodes INTEGER NOT NULL CHECK(cheap_post_nodes >= 1),
    deep_run_id TEXT NOT NULL,
    deep_best_move_uci TEXT NOT NULL,
    deep_pv_uci TEXT NOT NULL,
    deep_pre_score_kind TEXT NOT NULL CHECK(deep_pre_score_kind IN ('cp', 'mate')),
    deep_pre_centipawns_for_mover INTEGER,
    deep_pre_mate_for_mover INTEGER,
    deep_post_score_kind TEXT NOT NULL CHECK(deep_post_score_kind IN ('cp', 'mate')),
    deep_post_centipawns_for_mover INTEGER,
    deep_post_mate_for_mover INTEGER,
    deep_centipawn_loss INTEGER CHECK(deep_centipawn_loss >= 0),
    deep_mate_transition INTEGER NOT NULL CHECK(deep_mate_transition IN (0, 1)),
    deep_ordering_loss INTEGER NOT NULL CHECK(deep_ordering_loss >= 0),
    deep_pre_depth INTEGER NOT NULL CHECK(deep_pre_depth >= 1),
    deep_post_depth INTEGER NOT NULL CHECK(deep_post_depth >= 1),
    deep_pre_nodes INTEGER NOT NULL CHECK(deep_pre_nodes >= 1),
    deep_post_nodes INTEGER NOT NULL CHECK(deep_post_nodes >= 1),
    status TEXT NOT NULL CHECK(status IN ('validated', 'rejected')),
    reason_code TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    PRIMARY KEY(run_id, candidate_id),
    CHECK(
        (cheap_pre_score_kind = 'cp' AND cheap_pre_centipawns_for_mover IS NOT NULL
         AND cheap_pre_mate_for_mover IS NULL)
        OR
        (cheap_pre_score_kind = 'mate' AND cheap_pre_centipawns_for_mover IS NULL
         AND cheap_pre_mate_for_mover IS NOT NULL)
    ),
    CHECK(
        (cheap_post_score_kind = 'cp' AND cheap_post_centipawns_for_mover IS NOT NULL
         AND cheap_post_mate_for_mover IS NULL)
        OR
        (cheap_post_score_kind = 'mate' AND cheap_post_centipawns_for_mover IS NULL
         AND cheap_post_mate_for_mover IS NOT NULL)
    ),
    CHECK(
        (deep_pre_score_kind = 'cp' AND deep_pre_centipawns_for_mover IS NOT NULL
         AND deep_pre_mate_for_mover IS NULL)
        OR
        (deep_pre_score_kind = 'mate' AND deep_pre_centipawns_for_mover IS NULL
         AND deep_pre_mate_for_mover IS NOT NULL)
    ),
    CHECK(
        (deep_post_score_kind = 'cp' AND deep_post_centipawns_for_mover IS NOT NULL
         AND deep_post_mate_for_mover IS NULL)
        OR
        (deep_post_score_kind = 'mate' AND deep_post_centipawns_for_mover IS NULL
         AND deep_post_mate_for_mover IS NOT NULL)
    ),
    CHECK(
        (cheap_mate_transition = 1 AND cheap_centipawn_loss IS NULL)
        OR (cheap_mate_transition = 0 AND cheap_centipawn_loss IS NOT NULL)
    ),
    CHECK(
        (deep_mate_transition = 1 AND deep_centipawn_loss IS NULL)
        OR (deep_mate_transition = 0 AND deep_centipawn_loss IS NOT NULL)
    )
) STRICT;

CREATE INDEX tactical_candidate_status_order
ON tactical_candidates(run_id, status, deep_ordering_loss DESC, candidate_id);

CREATE TRIGGER tactical_pgn_sources_append_only_update
BEFORE UPDATE ON tactical_pgn_sources
BEGIN SELECT RAISE(ABORT, 'tactical PGN sources are append-only'); END;
CREATE TRIGGER tactical_pgn_sources_append_only_delete
BEFORE DELETE ON tactical_pgn_sources
BEGIN SELECT RAISE(ABORT, 'tactical PGN sources are append-only'); END;
CREATE TRIGGER tactical_extraction_runs_append_only_update
BEFORE UPDATE ON tactical_extraction_runs
BEGIN SELECT RAISE(ABORT, 'tactical extraction runs are append-only'); END;
CREATE TRIGGER tactical_extraction_runs_append_only_delete
BEFORE DELETE ON tactical_extraction_runs
BEGIN SELECT RAISE(ABORT, 'tactical extraction runs are append-only'); END;
CREATE TRIGGER tactical_candidates_append_only_update
BEFORE UPDATE ON tactical_candidates
BEGIN SELECT RAISE(ABORT, 'tactical candidates are append-only'); END;
CREATE TRIGGER tactical_candidates_append_only_delete
BEFORE DELETE ON tactical_candidates
BEGIN SELECT RAISE(ABORT, 'tactical candidates are append-only'); END;
CREATE TRIGGER tactical_candidate_requires_matching_stage_runs
BEFORE INSERT ON tactical_candidates
WHEN NOT EXISTS (
    SELECT 1 FROM tactical_extraction_runs
    WHERE run_id = NEW.run_id
      AND cheap_run_id = NEW.cheap_run_id
      AND deep_run_id = NEW.deep_run_id
)
BEGIN SELECT RAISE(ABORT, 'tactical candidate stage runs do not match extraction'); END;
"""


_SOURCE_PRESERVATION_MIGRATION = """
CREATE TABLE tactical_source_preservations (
    source_record_id TEXT PRIMARY KEY
        REFERENCES tactical_pgn_sources(source_record_id),
    source_content_sha256 TEXT NOT NULL,
    preserved_at_utc TEXT NOT NULL,
    content_hash TEXT NOT NULL
) STRICT;

CREATE TRIGGER tactical_source_preservation_requires_exact_source
BEFORE INSERT ON tactical_source_preservations
WHEN NOT EXISTS (
    SELECT 1 FROM tactical_pgn_sources
    WHERE source_record_id = NEW.source_record_id
      AND source_content_sha256 = NEW.source_content_sha256
)
BEGIN SELECT RAISE(ABORT, 'tactical source preservation must match exact source'); END;
CREATE TRIGGER tactical_source_preservations_append_only_update
BEFORE UPDATE ON tactical_source_preservations
BEGIN SELECT RAISE(ABORT, 'tactical source preservations are append-only'); END;
CREATE TRIGGER tactical_source_preservations_append_only_delete
BEFORE DELETE ON tactical_source_preservations
BEGIN SELECT RAISE(ABORT, 'tactical source preservations are append-only'); END;
"""


_LINK_CLAIM_MIGRATION = """
CREATE TABLE tactical_pgn_link_claims (
    source_record_id TEXT NOT NULL REFERENCES tactical_pgn_sources(source_record_id),
    tactical_match_id TEXT NOT NULL,
    game_number INTEGER NOT NULL CHECK(game_number >= 1),
    claimed_url TEXT NOT NULL,
    trust_state TEXT NOT NULL CHECK(trust_state = 'untrusted_pgn_header'),
    content_hash TEXT NOT NULL,
    PRIMARY KEY(source_record_id, tactical_match_id)
) STRICT;

CREATE INDEX tactical_pgn_link_claim_url
ON tactical_pgn_link_claims(claimed_url, source_record_id, tactical_match_id);

CREATE TRIGGER tactical_pgn_link_claims_append_only_update
BEFORE UPDATE ON tactical_pgn_link_claims
BEGIN SELECT RAISE(ABORT, 'tactical PGN Link claims are append-only'); END;
CREATE TRIGGER tactical_pgn_link_claims_append_only_delete
BEFORE DELETE ON tactical_pgn_link_claims
BEGIN SELECT RAISE(ABORT, 'tactical PGN Link claims are append-only'); END;
"""


@dataclass(frozen=True, slots=True)
class TacticalRecordResult:
    run_id: str
    inserted_source: bool
    inserted_source_preservation: bool
    inserted_link_claims: int
    inserted_run: bool
    inserted_candidates: int


@dataclass(frozen=True, slots=True)
class TacticalSourcePreservationResult:
    source_record_id: str
    inserted: bool
    preserved_at_utc: str


def _row_hash(values: dict[str, object]) -> str:
    return semantic_id("row-v1", values)


def _insert_idempotent(
    connection: sqlite3.Connection,
    *,
    table: str,
    key_columns: tuple[str, ...],
    values: dict[str, object],
) -> bool:
    where = " AND ".join(f"{column} = ?" for column in key_columns)
    keys = tuple(values[column] for column in key_columns)
    existing = connection.execute(
        f"SELECT content_hash FROM {table} WHERE {where}", keys
    ).fetchone()
    content_hash = _row_hash(values)
    if existing is not None:
        if existing["content_hash"] != content_hash:
            raise LedgerConflictError(f"conflicting redefinition of {table}")
        return False
    columns = (*values.keys(), "content_hash")
    connection.execute(
        f"INSERT INTO {table} ({', '.join(columns)}) VALUES "
        f"({', '.join('?' for _ in columns)})",
        (*values.values(), content_hash),
    )
    return True


def _stage_values(prefix: str, stage: TacticalStageEvidence) -> dict[str, object]:
    return {
        f"{prefix}_run_id": stage.run_id,
        f"{prefix}_best_move_uci": stage.best_move_uci,
        f"{prefix}_pv_uci": stage.pv_uci,
        f"{prefix}_pre_score_kind": stage.pre_score_kind,
        f"{prefix}_pre_centipawns_for_mover": stage.pre_centipawns_for_mover,
        f"{prefix}_pre_mate_for_mover": stage.pre_mate_for_mover,
        f"{prefix}_post_score_kind": stage.post_score_kind,
        f"{prefix}_post_centipawns_for_mover": stage.post_centipawns_for_mover,
        f"{prefix}_post_mate_for_mover": stage.post_mate_for_mover,
        f"{prefix}_centipawn_loss": stage.centipawn_loss,
        f"{prefix}_mate_transition": int(stage.mate_transition),
        f"{prefix}_ordering_loss": stage.ordering_loss,
        f"{prefix}_pre_depth": stage.pre_depth,
        f"{prefix}_post_depth": stage.post_depth,
        f"{prefix}_pre_nodes": stage.pre_nodes,
        f"{prefix}_post_nodes": stage.post_nodes,
    }


class TacticalEvidenceStore:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        with ProbabilityLedger(database_path):
            pass
        self.evidence_root = database_path.parent / f"{database_path.name}.tactical-evidence"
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
                preservation_applied = connection.execute(
                    "SELECT 1 FROM schema_migrations WHERE migration_id = ?",
                    (_SOURCE_PRESERVATION_MIGRATION_ID,),
                ).fetchone()
                if preservation_applied is None:
                    connection.executescript(
                        "BEGIN IMMEDIATE;\n"
                        + _SOURCE_PRESERVATION_MIGRATION
                        + "\nINSERT INTO schema_migrations(migration_id) VALUES "
                        + f"('{_SOURCE_PRESERVATION_MIGRATION_ID}');\nCOMMIT;"
                    )
                link_claim_applied = connection.execute(
                    "SELECT 1 FROM schema_migrations WHERE migration_id = ?",
                    (_LINK_CLAIM_MIGRATION_ID,),
                ).fetchone()
                if link_claim_applied is None:
                    connection.executescript(
                        "BEGIN IMMEDIATE;\n"
                        + _LINK_CLAIM_MIGRATION
                        + "\nINSERT INTO schema_migrations(migration_id) VALUES "
                        + f"('{_LINK_CLAIM_MIGRATION_ID}');\nCOMMIT;"
                    )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        return connection

    def _preserve_raw(self, batch: TacticalPgnBatch) -> str:
        relative = (
            Path("raw")
            / "sha256"
            / batch.source_content_sha256[:2]
            / f"{batch.source_content_sha256}.pgn"
        )
        path = self.evidence_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(path.parent.parent, 0o700)
        os.chmod(path.parent, 0o700)
        if path.exists():
            if path.read_bytes() != batch.raw_content:
                raise LedgerConflictError("content-addressed PGN evidence conflicts")
            return str(relative)
        descriptor, temporary_name = tempfile.mkstemp(prefix="tactical-pgn-", dir=path.parent)
        try:
            with os.fdopen(descriptor, "wb") as output:
                output.write(batch.raw_content)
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
        return str(relative)

    @staticmethod
    def _insert_source_preservation(
        connection: sqlite3.Connection,
        *,
        source_record_id: str,
        source_content_sha256: str,
        proposed_preserved_at_utc: str,
    ) -> tuple[bool, str]:
        existing = connection.execute(
            "SELECT preserved_at_utc FROM tactical_source_preservations "
            "WHERE source_record_id = ?",
            (source_record_id,),
        ).fetchone()
        first_preservation = (
            existing["preserved_at_utc"]
            if existing is not None
            else proposed_preserved_at_utc
        )
        inserted = _insert_idempotent(
            connection,
            table="tactical_source_preservations",
            key_columns=("source_record_id",),
            values={
                "source_record_id": source_record_id,
                "source_content_sha256": source_content_sha256,
                "preserved_at_utc": first_preservation,
            },
        )
        return inserted, first_preservation

    @staticmethod
    def _require_exact_existing_source(
        source: sqlite3.Row,
        *,
        batch: TacticalPgnBatch,
        raw_content_path: str,
    ) -> None:
        stored_values = {
            column: source[column]
            for column in source.keys()
            if column != "content_hash"
        }
        if source["content_hash"] != _row_hash(stored_values):
            raise LedgerConflictError("stored tactical source row hash conflicts")
        expected = {
            "source_id": batch.source_id,
            "source_content_sha256": batch.source_content_sha256,
            "source_byte_length": batch.source_byte_length,
            "raw_content_path": raw_content_path,
            "response_game_count": batch.response_game_count,
        }
        if any(source[field] != value for field, value in expected.items()):
            raise LedgerConflictError(
                "exact PGN replay does not match the stored tactical source"
            )

    def record_source_preservation(
        self,
        batch: TacticalPgnBatch,
        *,
        preserved_at_utc: datetime | None = None,
    ) -> TacticalSourcePreservationResult:
        """Record only exact-byte provenance for an already stored source.

        This is the honest upgrade path for released v1 sources: it verifies
        their immutable database row and content-addressed bytes without
        relabelling their parser or attaching a current-parser extraction.
        """

        observed_at = preserved_at_utc or datetime.now(timezone.utc)
        require_utc(observed_at, "preserved_at_utc")
        raw_path = self._preserve_raw(batch)
        source_record_id = semantic_id(
            "tactical-pgn-source-v1",
            {
                "source_content_sha256": batch.source_content_sha256,
                "source_id": batch.source_id,
            },
        )
        with closing(self._connect()) as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                source = connection.execute(
                    "SELECT * FROM tactical_pgn_sources WHERE source_record_id = ?",
                    (source_record_id,),
                ).fetchone()
                if source is None:
                    raise LedgerNotFoundError(
                        "tactical source does not exist; use record for a fresh source"
                    )
                self._require_exact_existing_source(
                    source, batch=batch, raw_content_path=raw_path
                )
                inserted, first_preservation = self._insert_source_preservation(
                    connection,
                    source_record_id=source_record_id,
                    source_content_sha256=batch.source_content_sha256,
                    proposed_preserved_at_utc=utc_text(observed_at),
                )
        return TacticalSourcePreservationResult(
            source_record_id=source_record_id,
            inserted=inserted,
            preserved_at_utc=first_preservation,
        )

    def record(
        self,
        batch: TacticalPgnBatch,
        extraction: TacticalExtraction,
        *,
        preserved_at_utc: datetime | None = None,
    ) -> TacticalRecordResult:
        if extraction.games != batch.games:
            raise DomainValidationError(
                "tactical extraction games do not match the preserved PGN batch"
            )
        game_ids = {game.match_id for game in extraction.games}
        if any(claim.tactical_match_id not in game_ids for claim in batch.link_claims):
            raise DomainValidationError(
                "PGN Link claim references a game outside the selected batch"
            )
        first_preservation = preserved_at_utc or datetime.now(timezone.utc)
        require_utc(first_preservation, "preserved_at_utc")
        raw_path = self._preserve_raw(batch)
        source_record_id = semantic_id(
            "tactical-pgn-source-v1",
            {
                "source_content_sha256": batch.source_content_sha256,
                "source_id": batch.source_id,
            },
        )
        run_id = extraction.run_id_for(
            source_id=batch.source_id,
            source_content_sha256=batch.source_content_sha256,
        )
        source_values: dict[str, object] = {
            "source_record_id": source_record_id,
            "source_id": batch.source_id,
            "source_content_sha256": batch.source_content_sha256,
            "source_byte_length": batch.source_byte_length,
            "parser_version": TACTICAL_PGN_PARSER_VERSION,
            "san_converter_version": SAN_CONVERTER_VERSION,
            "raw_content_path": raw_path,
            "response_game_count": batch.response_game_count,
        }
        config = extraction.config
        run_values: dict[str, object] = {
            "run_id": run_id,
            "source_record_id": source_record_id,
            "extractor_version": TACTICAL_EXTRACTOR_VERSION,
            "engine_adapter_version": STOCKFISH_ADAPTER_VERSION,
            "cheap_run_id": extraction.cheap_run_id,
            "deep_run_id": extraction.deep_run_id,
            "engine_name": extraction.cheap_engine.name,
            "engine_author": extraction.cheap_engine.author,
            "engine_binary_sha256": extraction.cheap_engine.binary_sha256,
            "engine_resolved_path": extraction.cheap_engine.resolved_path,
            "scan_node_limit": config.scan_node_limit,
            "validation_node_limit": config.validation_node_limit,
            "threads": 1,
            "clear_hash_each_position": 1,
            "uci_show_wdl": 1,
            "hash_mebibytes": config.hash_mebibytes,
            "max_engine_output_bytes": MAX_ENGINE_OUTPUT_BYTES,
            "timeout_seconds": config.timeout_seconds,
            "scan_minimum_loss_cp": config.scan_minimum_loss_cp,
            "validation_minimum_loss_cp": config.validation_minimum_loss_cp,
            "max_candidates": config.max_candidates,
            "source_game_offset": batch.game_offset,
            "game_count": len(extraction.games),
            "input_position_count": sum(len(game.moves) for game in extraction.games),
            "shallow_shortlist_count": extraction.shallow_shortlist_count,
            "candidate_count": len(extraction.candidates),
            "validated_candidate_count": len(extraction.validated_candidates),
        }
        inserted_source = False
        inserted_source_preservation = False
        inserted_link_claims = 0
        inserted_run = False
        inserted_candidates = 0
        with closing(self._connect()) as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                inserted_source = _insert_idempotent(
                    connection,
                    table="tactical_pgn_sources",
                    key_columns=("source_record_id",),
                    values=source_values,
                )
                inserted_source_preservation, _ = self._insert_source_preservation(
                    connection,
                    source_record_id=source_record_id,
                    source_content_sha256=batch.source_content_sha256,
                    proposed_preserved_at_utc=utc_text(first_preservation),
                )
                for claim in batch.link_claims:
                    inserted_link_claims += _insert_idempotent(
                        connection,
                        table="tactical_pgn_link_claims",
                        key_columns=("source_record_id", "tactical_match_id"),
                        values={
                            "source_record_id": source_record_id,
                            "tactical_match_id": claim.tactical_match_id,
                            "game_number": claim.game_number,
                            "claimed_url": claim.claimed_url,
                            "trust_state": claim.trust_state,
                        },
                    )
                inserted_run = _insert_idempotent(
                    connection,
                    table="tactical_extraction_runs",
                    key_columns=("run_id",),
                    values=run_values,
                )
                for candidate in extraction.candidates:
                    values: dict[str, object] = {
                        "run_id": run_id,
                        "candidate_id": candidate.candidate_id,
                        "match_id": candidate.match_id,
                        "ply": candidate.ply,
                        "side_to_move": candidate.side_to_move,
                        "pre_move_fen": candidate.pre_move_fen,
                        "played_move_uci": candidate.played_move_uci,
                        **_stage_values("cheap", candidate.cheap),
                        **_stage_values("deep", candidate.deep),
                        "status": candidate.status,
                        "reason_code": candidate.reason_code,
                    }
                    inserted_candidates += _insert_idempotent(
                        connection,
                        table="tactical_candidates",
                        key_columns=("run_id", "candidate_id"),
                        values=values,
                    )
        return TacticalRecordResult(
            run_id=run_id,
            inserted_source=inserted_source,
            inserted_source_preservation=inserted_source_preservation,
            inserted_link_claims=inserted_link_claims,
            inserted_run=inserted_run,
            inserted_candidates=inserted_candidates,
        )


def read_tactical_report(
    database_path: Path, *, run_id: str | None = None
) -> dict[str, object]:
    if not database_path.is_file():
        raise LedgerNotFoundError(f"ledger does not exist: {database_path}")
    with closing(sqlite3.connect(f"file:{database_path}?mode=ro", uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        try:
            if run_id is None:
                run = connection.execute(
                    "SELECT rowid, * FROM tactical_extraction_runs ORDER BY rowid DESC LIMIT 1"
                ).fetchone()
            else:
                run = connection.execute(
                    "SELECT * FROM tactical_extraction_runs WHERE run_id = ?", (run_id,)
                ).fetchone()
        except sqlite3.OperationalError as exc:
            raise LedgerNotFoundError("ledger has no tactical extraction migration") from exc
        if run is None:
            raise LedgerNotFoundError("tactical extraction run does not exist")
        source = connection.execute(
            "SELECT * FROM tactical_pgn_sources WHERE source_record_id = ?",
            (run["source_record_id"],),
        ).fetchone()
        if source is None:
            raise LedgerNotFoundError("tactical extraction source does not exist")
        preservation_table = connection.execute(
            "SELECT 1 FROM sqlite_master "
            "WHERE type = 'table' AND name = 'tactical_source_preservations'"
        ).fetchone()
        if preservation_table is not None:
            preservation = connection.execute(
                "SELECT preserved_at_utc FROM tactical_source_preservations "
                "WHERE source_record_id = ?",
                (run["source_record_id"],),
            ).fetchone()
        else:
            preservation = None
        rows = connection.execute(
            "SELECT * FROM tactical_candidates WHERE run_id = ? "
            "ORDER BY status DESC, deep_ordering_loss DESC, candidate_id",
            (run["run_id"],),
        ).fetchall()
        try:
            claim_rows = connection.execute(
                "SELECT tactical_match_id, game_number, claimed_url, trust_state "
                "FROM tactical_pgn_link_claims WHERE source_record_id = ? "
                "ORDER BY game_number, tactical_match_id",
                (run["source_record_id"],),
            ).fetchall()
        except sqlite3.OperationalError:
            claim_rows = []
    claims_by_match = {row["tactical_match_id"]: dict(row) for row in claim_rows}
    candidates = []
    for row in rows:
        candidates.append(
            {
                "candidate_id": row["candidate_id"],
                "match_id": row["match_id"],
                "ply": row["ply"],
                "side_to_move": row["side_to_move"],
                "pre_move_fen": row["pre_move_fen"],
                "played_move_uci": row["played_move_uci"],
                "status": row["status"],
                "reason_code": row["reason_code"],
                "source_link_claim": claims_by_match.get(row["match_id"]),
                "cheap": {
                    "run_id": row["cheap_run_id"],
                    "best_move_uci": row["cheap_best_move_uci"],
                    "pv_uci": row["cheap_pv_uci"],
                    "centipawn_loss": row["cheap_centipawn_loss"],
                    "mate_transition": bool(row["cheap_mate_transition"]),
                    "ordering_loss": row["cheap_ordering_loss"],
                    "pre": {
                        "score_kind": row["cheap_pre_score_kind"],
                        "centipawns_for_mover": row[
                            "cheap_pre_centipawns_for_mover"
                        ],
                        "mate_for_mover": row["cheap_pre_mate_for_mover"],
                        "depth": row["cheap_pre_depth"],
                        "nodes": row["cheap_pre_nodes"],
                    },
                    "post": {
                        "score_kind": row["cheap_post_score_kind"],
                        "centipawns_for_mover": row[
                            "cheap_post_centipawns_for_mover"
                        ],
                        "mate_for_mover": row["cheap_post_mate_for_mover"],
                        "depth": row["cheap_post_depth"],
                        "nodes": row["cheap_post_nodes"],
                    },
                },
                "deep": {
                    "run_id": row["deep_run_id"],
                    "best_move_uci": row["deep_best_move_uci"],
                    "pv_uci": row["deep_pv_uci"],
                    "centipawn_loss": row["deep_centipawn_loss"],
                    "mate_transition": bool(row["deep_mate_transition"]),
                    "ordering_loss": row["deep_ordering_loss"],
                    "pre": {
                        "score_kind": row["deep_pre_score_kind"],
                        "centipawns_for_mover": row[
                            "deep_pre_centipawns_for_mover"
                        ],
                        "mate_for_mover": row["deep_pre_mate_for_mover"],
                        "depth": row["deep_pre_depth"],
                        "nodes": row["deep_pre_nodes"],
                    },
                    "post": {
                        "score_kind": row["deep_post_score_kind"],
                        "centipawns_for_mover": row[
                            "deep_post_centipawns_for_mover"
                        ],
                        "mate_for_mover": row["deep_post_mate_for_mover"],
                        "depth": row["deep_post_depth"],
                        "nodes": row["deep_post_nodes"],
                    },
                },
            }
        )
    return {
        "run_id": run["run_id"],
        "source": {
            "source_id": source["source_id"],
            "content_sha256": source["source_content_sha256"],
            "byte_length": source["source_byte_length"],
            "raw_content_path": source["raw_content_path"],
            "preserved_at_utc": (
                preservation["preserved_at_utc"]
                if preservation is not None
                else None
            ),
            "preservation_status": (
                "recorded"
                if preservation is not None
                else "missing_exact_replay_required"
            ),
            "response_game_count": source["response_game_count"],
            "selected_game_count": run["game_count"],
            "game_offset": run["source_game_offset"],
            "link_claims": [dict(row) for row in claim_rows],
        },
        "engine": {
            "name": run["engine_name"],
            "author": run["engine_author"],
            "binary_sha256": run["engine_binary_sha256"],
            "resolved_path": run["engine_resolved_path"],
        },
        "limits": {
            "scan_node_limit": run["scan_node_limit"],
            "validation_node_limit": run["validation_node_limit"],
            "threads": run["threads"],
            "clear_hash_each_position": bool(run["clear_hash_each_position"]),
            "uci_show_wdl": bool(run["uci_show_wdl"]),
            "hash_mebibytes": run["hash_mebibytes"],
            "max_engine_output_bytes": run["max_engine_output_bytes"],
            "timeout_seconds": run["timeout_seconds"],
            "max_candidates": run["max_candidates"],
        },
        "thresholds": {
            "scan_minimum_loss_cp": run["scan_minimum_loss_cp"],
            "validation_minimum_loss_cp": run["validation_minimum_loss_cp"],
        },
        "game_count": run["game_count"],
        "input_position_count": run["input_position_count"],
        "shallow_shortlist_count": run["shallow_shortlist_count"],
        "validated_candidate_count": run["validated_candidate_count"],
        "candidates": candidates,
        "scope_note": (
            "Candidates are reproducible outputs of the recorded engine binary, "
            "options, node limits, and thresholds; they are not objective chess truth. "
            "Any PGN Link is an untrusted header claim until a separate validated "
            "source bridge promotes it."
        ),
    }
