"""Append-only evidence for deterministic board and opening classification."""

from __future__ import annotations

from contextlib import closing, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
import json
from itertools import islice
import os
from pathlib import Path
import re
import sqlite3
import stat
from types import MappingProxyType
from typing import Iterable, Iterator, Mapping, Sequence

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.chesscom import CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION
from probability_lab.chess_classification import (
    CHESS_POSITION_CLASSIFIER_VERSION,
    PositionFacts,
    SidePositionFacts,
    replay_uci_positions,
)
from probability_lab.domain import parse_utc_text, require_nonempty, require_utc, utc_text
from probability_lab.ledger import LedgerConflictError, LedgerNotFoundError
from probability_lab.opening_classification import (
    LICHESS_OPENING_TSV_SCHEMA_VERSION,
    OPENING_CLASSIFIER_VERSION,
    OpeningBook,
    OpeningClassification,
    OpeningPathMatch,
    OpeningRecord,
    classify_opening_positions,
)
from probability_lab.performance import (
    PERFORMANCE_ADAPTER_VERSION,
    PERFORMANCE_CONTRACT_VERSION,
    PerformanceEngineContract,
    PerformanceGameAnalysis,
    derive_performance_game,
    _performance_source_generation,
    performance_game_fingerprint,
)
from probability_lab.performance_replay import (
    PerformanceReplayError,
    PersistedPerformanceRun,
    performance_analysis_digest,
    performance_row_content_hash,
    read_persisted_performance_runs,
)
from probability_lab.performance_run_contracts import (
    PERFORMANCE_RUN_ID_RE,
    PerformanceRunContractError,
    performance_run_version,
)


CLASSIFICATION_EVIDENCE_MIGRATION_ID = (
    "2026-08-16-chess-opening-classification-evidence-v1"
)
CLASSIFICATION_EVIDENCE_INSERT_GUARD_MIGRATION_ID = (
    "2026-08-16-chess-opening-classification-insert-guards-v2"
)
CLASSIFICATION_EVIDENCE_CONTRACT_VERSION = "chess-classification-evidence-v1"
MAX_CLASSIFICATION_POSITIONS = 701
MAX_CLASSIFICATION_MOVES = 700
MAX_CLASSIFICATION_PATH_MATCHES = 701
MAX_CLASSIFICATION_RECORD_SNAPSHOTS = 512
MAX_CLASSIFICATION_JSON_CELL_BYTES = 64 * 1024
MAX_CLASSIFICATION_TEXT_CELL_BYTES = 256 * 1024
MAX_CLASSIFICATION_RESOLUTION_GAMES = 100
MAX_CLASSIFICATION_RUN_REPLAY_BATCH = 100

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_RUN_ID_RE = PERFORMANCE_RUN_ID_RE
_SNAPSHOT_ID_RE = re.compile(r"^performance-game-snapshot-v1:[0-9a-f]{64}$")
_EVIDENCE_ID_RE = re.compile(r"^game-classification-evidence-v1:[0-9a-f]{64}$")


class ClassificationEvidenceError(LedgerConflictError):
    """Classification evidence violates its pinned deterministic contract."""


@dataclass(frozen=True, slots=True)
class _ClassificationEvidenceBatchGenerationReceipt:
    """Immediate source generation binding for one private batch scope."""

    database_path: Path
    database_device: int
    database_inode: int
    database_uid: int
    database_mode: int
    json_content_hash: str
    pgn_content_hash: str
    json_generation: tuple[int, int, int, int, int, int, int]
    pgn_generation: tuple[int, int, int, int, int, int, int]


@dataclass(slots=True)
class _ValidatedClassificationEvidenceRunBatch:
    """Private immediate v2 replay proof scoped to one store and one book."""

    store: object
    run_id: str
    book: OpeningBook
    expected_pairs: Mapping[str, tuple["GameClassificationEvidence", PerformanceGameAnalysis]]
    remaining_source_game_ids: set[str]
    generation_receipt: _ClassificationEvidenceBatchGenerationReceipt
    entry_persisted_run: PersistedPerformanceRun

    def require_current_generation(self, database_path: Path) -> None:
        _require_classification_batch_generation_current(
            database_path,
            self.generation_receipt,
        )

    def require_clean_exit(self, database_path: Path) -> None:
        """Close the scope with one fresh complete replay and generation check."""

        self.require_current_generation(database_path)
        try:
            replayed = read_persisted_performance_runs(
                self.generation_receipt.database_path,
                run_ids=(self.run_id,),
            )
        except (PerformanceReplayError, LedgerNotFoundError) as exc:
            raise ClassificationEvidenceError(
                "classification evidence batch exit source replay failed"
            ) from exc
        if len(replayed) != 1 or replayed[0] != self.entry_persisted_run:
            raise ClassificationEvidenceError(
                "classification evidence batch source replay changed before exit"
            )
        self.require_current_generation(database_path)

    def consume(
        self,
        store: object,
        evidence: "GameClassificationEvidence",
        source_analysis: PerformanceGameAnalysis,
        book: OpeningBook,
    ) -> None:
        if (
            _ACTIVE_CLASSIFICATION_EVIDENCE_RUN_BATCH.get() is not self
            or _TRUSTED_CLASSIFICATION_EVIDENCE_RUN_BATCHES.get(id(self)) is not self
        ):
            raise ClassificationEvidenceError(
                "classification evidence batch is untrusted or expired"
            )
        if self.store is not store:
            raise ClassificationEvidenceError(
                "classification evidence batch belongs to another store"
            )
        self.require_current_generation(store.database_path)
        if self.book is not book:
            raise ClassificationEvidenceError(
                "classification evidence batch belongs to another book"
            )
        expected = self.expected_pairs.get(evidence.source_game_id)
        if (
            expected is None
            or expected[0] is not evidence
            or expected[1] is not source_analysis
        ):
            raise ClassificationEvidenceError(
                "classification evidence is outside the validated batch"
            )
        if evidence.source_game_id not in self.remaining_source_game_ids:
            raise ClassificationEvidenceError(
                "classification evidence batch entry was already consumed"
            )
        self.remaining_source_game_ids.remove(evidence.source_game_id)


_ACTIVE_CLASSIFICATION_EVIDENCE_RUN_BATCH: ContextVar[
    _ValidatedClassificationEvidenceRunBatch | None
] = ContextVar("active_classification_evidence_run_batch", default=None)
# A lexical context alone is not enough to distinguish the object created by
# ``_validated_run_batch`` from a structurally copied private dataclass.  This
# registry is deliberately short-lived: it contains only the batch currently
# owned by a live context manager and is removed on every exit path.
_TRUSTED_CLASSIFICATION_EVIDENCE_RUN_BATCHES: dict[
    int, _ValidatedClassificationEvidenceRunBatch
] = {}


@dataclass(frozen=True, slots=True)
class OpeningCorpusProvenance:
    corpus_id: str
    corpus_name: str
    corpus_version: str
    content_sha256: str
    schema_version: str
    record_count: int
    duplicate_row_count: int

    def __post_init__(self) -> None:
        for value, name in (
            (self.corpus_id, "corpus_id"),
            (self.corpus_name, "corpus_name"),
            (self.corpus_version, "corpus_version"),
            (self.content_sha256, "content_sha256"),
            (self.schema_version, "schema_version"),
        ):
            require_nonempty(value, name)
        if not _SHA256_RE.fullmatch(self.content_sha256):
            raise ClassificationEvidenceError("corpus content hash is malformed")
        if self.schema_version != LICHESS_OPENING_TSV_SCHEMA_VERSION:
            raise ClassificationEvidenceError("opening schema version is unsupported")
        if (
            isinstance(self.record_count, bool)
            or not isinstance(self.record_count, int)
            or not 1 <= self.record_count <= 20_000
            or isinstance(self.duplicate_row_count, bool)
            or not isinstance(self.duplicate_row_count, int)
            or not 0 <= self.duplicate_row_count <= 20_000
        ):
            raise ClassificationEvidenceError("opening corpus counts are invalid")
        expected = semantic_id(
            "opening-corpus-v1",
            {
                "content_sha256": self.content_sha256,
                "corpus_name": self.corpus_name,
                "corpus_version": self.corpus_version,
                "schema_version": self.schema_version,
            },
        )
        if expected != self.corpus_id:
            raise ClassificationEvidenceError("corpus identity disagrees with metadata")

    @classmethod
    def from_book(cls, book: OpeningBook) -> "OpeningCorpusProvenance":
        if not isinstance(book, OpeningBook):
            raise ClassificationEvidenceError("book must be an OpeningBook")
        return cls(
            corpus_id=book.corpus_id,
            corpus_name=book.corpus_name,
            corpus_version=book.corpus_version,
            content_sha256=book.content_sha256,
            schema_version=book.schema_version,
            record_count=len(book.records),
            duplicate_row_count=book.duplicate_row_count,
        )


@dataclass(frozen=True, slots=True)
class GameClassificationEvidence:
    source_run_id: str
    source_engine_config_id: str
    source_bundle_id: str
    json_acquisition_id: str
    pgn_acquisition_id: str
    json_parser_version: str
    pgn_parser_version: str
    source_game_id: str
    source_game_fingerprint: str
    source_performance_digest: str
    white_username: str
    black_username: str
    result: str
    game_end_utc: datetime
    json_source_retrieved_at_utc: datetime
    pgn_source_retrieved_at_utc: datetime
    derived_at_utc: datetime
    moves: tuple[str, ...]
    corpus: OpeningCorpusProvenance
    positions: tuple[PositionFacts, ...]
    opening: OpeningClassification
    matched_records: tuple[OpeningRecord, ...]

    def __post_init__(self) -> None:
        for value, name in (
            (self.source_run_id, "source_run_id"),
            (self.source_engine_config_id, "source_engine_config_id"),
            (self.source_bundle_id, "source_bundle_id"),
            (self.json_acquisition_id, "json_acquisition_id"),
            (self.pgn_acquisition_id, "pgn_acquisition_id"),
            (self.json_parser_version, "json_parser_version"),
            (self.pgn_parser_version, "pgn_parser_version"),
            (self.source_game_id, "source_game_id"),
            (self.white_username, "white_username"),
            (self.black_username, "black_username"),
        ):
            require_nonempty(value, name)
        if not _RUN_ID_RE.fullmatch(self.source_run_id):
            raise ClassificationEvidenceError("source_run_id is malformed")
        if not _SHA256_RE.fullmatch(self.source_game_fingerprint):
            raise ClassificationEvidenceError("source game fingerprint is malformed")
        if not _SNAPSHOT_ID_RE.fullmatch(self.source_performance_digest):
            raise ClassificationEvidenceError("source performance digest is malformed")
        if self.white_username.casefold() == self.black_username.casefold():
            raise ClassificationEvidenceError("classification players must differ")
        if self.result not in {"1-0", "0-1", "1/2-1/2"}:
            raise ClassificationEvidenceError("classification result is unresolved")
        for value, name in (
            (self.game_end_utc, "game_end_utc"),
            (self.json_source_retrieved_at_utc, "json_source_retrieved_at_utc"),
            (self.pgn_source_retrieved_at_utc, "pgn_source_retrieved_at_utc"),
            (self.derived_at_utc, "derived_at_utc"),
        ):
            require_utc(value, name)
        if self.derived_at_utc < max(
            self.game_end_utc,
            self.json_source_retrieved_at_utc,
            self.pgn_source_retrieved_at_utc,
        ):
            raise ClassificationEvidenceError(
                "classification predates its complete source"
            )
        if not isinstance(self.corpus, OpeningCorpusProvenance):
            raise ClassificationEvidenceError("corpus provenance is invalid")
        if not 2 <= len(self.moves) <= MAX_CLASSIFICATION_MOVES:
            raise ClassificationEvidenceError("classification moves exceed the bound")
        if len(self.positions) != len(self.moves) + 1:
            raise ClassificationEvidenceError("classification positions are incomplete")
        independently_replayed = replay_uci_positions(
            self.moves,
            match_id=self.source_game_id,
            expected_fens=tuple(item.fen for item in self.positions),
        )
        if independently_replayed != self.positions:
            raise ClassificationEvidenceError(
                "stored position facts are not the deterministic replay"
            )
        if (
            self.opening.match_id != self.source_game_id
            or self.opening.corpus_id != self.corpus.corpus_id
            or self.opening.classifier_version != OPENING_CLASSIFIER_VERSION
        ):
            raise ClassificationEvidenceError("opening classification lineage differs")
        record_ids = tuple(sorted({
            record_id
            for path in self.opening.path_matches
            for record_id in path.record_ids
        }))
        if tuple(record.record_id for record in self.matched_records) != record_ids:
            raise ClassificationEvidenceError(
                "matched record snapshots do not exactly cover classification paths"
            )
        if len(self.matched_records) > MAX_CLASSIFICATION_RECORD_SNAPSHOTS:
            raise ClassificationEvidenceError("matched opening records exceed the bound")
        by_id = {record.record_id: record for record in self.matched_records}
        if len(by_id) != len(self.matched_records):
            raise ClassificationEvidenceError("matched opening records are duplicated")
        for record in self.matched_records:
            if record.corpus_content_sha256 != self.corpus.content_sha256:
                raise ClassificationEvidenceError("matched record belongs to another corpus")
        for path in self.opening.path_matches:
            source_position = self.positions[path.game_position_index]
            if (
                path.position_id != source_position.position_id
                or path.epd != source_position.position_key
            ):
                raise ClassificationEvidenceError(
                    "opening path does not identify its replayed game position"
                )
            records = tuple(by_id[record_id] for record_id in path.record_ids)
            if any(
                record.position_id != path.position_id or record.epd != path.epd
                for record in records
            ) or tuple(sorted({record.label for record in records})) != path.labels:
                raise ClassificationEvidenceError(
                    "matched record snapshots disagree with an opening path"
                )

    @property
    def evidence_id(self) -> str:
        return semantic_id(
            "game-classification-evidence-v1",
            {
                "classification_id": self.opening.classification_id,
                "contract_version": CLASSIFICATION_EVIDENCE_CONTRACT_VERSION,
                "corpus_id": self.corpus.corpus_id,
                "moves": list(self.moves),
                "opening_classifier_version": self.opening.classifier_version,
                "position_classifier_version": CHESS_POSITION_CLASSIFIER_VERSION,
                "position_replay_ids": [
                    item.replay_state_id for item in self.positions
                ],
                "source_bundle_id": self.source_bundle_id,
                "source_engine_config_id": self.source_engine_config_id,
                "source_game_fingerprint": self.source_game_fingerprint,
                "source_game_id": self.source_game_id,
                "game_end_utc": utc_text(self.game_end_utc),
                "json_acquisition_id": self.json_acquisition_id,
                "json_parser_version": self.json_parser_version,
                "json_source_retrieved_at_utc": utc_text(
                    self.json_source_retrieved_at_utc
                ),
                "pgn_acquisition_id": self.pgn_acquisition_id,
                "pgn_parser_version": self.pgn_parser_version,
                "pgn_source_retrieved_at_utc": utc_text(
                    self.pgn_source_retrieved_at_utc
                ),
                "white_username": self.white_username,
                "black_username": self.black_username,
                "result": self.result,
                "source_performance_digest": self.source_performance_digest,
                "source_run_id": self.source_run_id,
            },
        )


def derive_game_classification_evidence(
    analysis: PerformanceGameAnalysis,
    *,
    source_run_id: str,
    engine_contract: PerformanceEngineContract,
    book: OpeningBook,
    derived_at_utc: datetime,
) -> GameClassificationEvidence:
    """Derive exact board/opening facts from an existing performance analysis."""

    if not isinstance(analysis, PerformanceGameAnalysis):
        raise ClassificationEvidenceError("analysis must be PerformanceGameAnalysis")
    if not isinstance(engine_contract, PerformanceEngineContract):
        raise ClassificationEvidenceError(
            "engine_contract must be PerformanceEngineContract"
        )
    if not isinstance(book, OpeningBook):
        raise ClassificationEvidenceError("book must be an OpeningBook")
    require_nonempty(source_run_id, "source_run_id")
    if _RUN_ID_RE.fullmatch(source_run_id) is None:
        raise ClassificationEvidenceError("source_run_id is malformed")
    require_utc(derived_at_utc, "derived_at_utc")
    deterministic = derive_performance_game(
        analysis.game,
        analysis.positions,
        thresholds=engine_contract.wdl_loss_thresholds,
        winning_expectation_millionths=(
            engine_contract.winning_expectation_millionths
        ),
    )
    if deterministic != analysis:
        raise ClassificationEvidenceError(
            "performance analysis does not match the engine contract"
        )
    positions = replay_uci_positions(
        analysis.game.uci_game.moves,
        match_id=analysis.game.source_game_id,
        expected_fens=tuple(item.fen for item in analysis.positions),
    )
    opening = classify_opening_positions(positions, book=book)
    required_ids = tuple(
        sorted(
            {
                record_id
                for path in opening.path_matches
                for record_id in path.record_ids
            }
        )
    )
    book_records = {record.record_id: record for record in book.records}
    try:
        matched = tuple(book_records[record_id] for record_id in required_ids)
    except KeyError as exc:
        raise ClassificationEvidenceError(
            "opening classification references an absent corpus record"
        ) from exc
    game = analysis.game
    return GameClassificationEvidence(
        source_run_id=source_run_id,
        source_engine_config_id=engine_contract.config_id,
        source_bundle_id=game.bundle_id,
        json_acquisition_id=game.json_acquisition_id,
        pgn_acquisition_id=game.pgn_acquisition_id,
        json_parser_version=game.json_parser_version,
        pgn_parser_version=game.pgn_parser_version,
        source_game_id=game.source_game_id,
        source_game_fingerprint=performance_game_fingerprint(game),
        source_performance_digest=performance_analysis_digest(analysis),
        white_username=game.white_username,
        black_username=game.black_username,
        result=game.result,
        game_end_utc=game.end_time_utc,
        json_source_retrieved_at_utc=game.json_source_retrieved_at_utc,
        pgn_source_retrieved_at_utc=game.pgn_source_retrieved_at_utc,
        derived_at_utc=derived_at_utc,
        moves=game.uci_game.moves,
        corpus=OpeningCorpusProvenance.from_book(book),
        positions=positions,
        opening=opening,
        matched_records=matched,
    )


_MIGRATION = r"""
CREATE TABLE opening_corpus_provenance_v1 (
    corpus_id TEXT PRIMARY KEY,
    corpus_name TEXT NOT NULL,
    corpus_version TEXT NOT NULL,
    content_sha256 TEXT NOT NULL CHECK(
        length(content_sha256) = 64 AND content_sha256 NOT GLOB '*[^0-9a-f]*'
    ),
    schema_version TEXT NOT NULL,
    record_count INTEGER NOT NULL CHECK(record_count BETWEEN 1 AND 20000),
    duplicate_row_count INTEGER NOT NULL CHECK(duplicate_row_count BETWEEN 0 AND 20000),
    content_hash TEXT NOT NULL
) STRICT;

CREATE TABLE game_classification_evidence_sets_v1 (
    evidence_id TEXT PRIMARY KEY,
    contract_version TEXT NOT NULL,
    source_run_id TEXT NOT NULL REFERENCES performance_analysis_runs_v1(run_id),
    source_engine_config_id TEXT NOT NULL REFERENCES performance_engine_configs_v1(config_id),
    source_bundle_id TEXT NOT NULL,
    json_acquisition_id TEXT NOT NULL,
    pgn_acquisition_id TEXT NOT NULL,
    json_parser_version TEXT NOT NULL,
    pgn_parser_version TEXT NOT NULL,
    source_game_id TEXT NOT NULL,
    source_game_fingerprint TEXT NOT NULL CHECK(
        length(source_game_fingerprint) = 64
        AND source_game_fingerprint NOT GLOB '*[^0-9a-f]*'
    ),
    source_performance_digest TEXT NOT NULL,
    white_username TEXT NOT NULL,
    black_username TEXT NOT NULL,
    result TEXT NOT NULL CHECK(result IN ('1-0', '0-1', '1/2-1/2')),
    game_end_utc TEXT NOT NULL,
    json_source_retrieved_at_utc TEXT NOT NULL,
    pgn_source_retrieved_at_utc TEXT NOT NULL,
    derived_at_utc TEXT NOT NULL,
    moves_json TEXT NOT NULL,
    position_count INTEGER NOT NULL CHECK(position_count BETWEEN 3 AND 701),
    move_count INTEGER NOT NULL CHECK(move_count BETWEEN 2 AND 700),
    opening_corpus_id TEXT NOT NULL REFERENCES opening_corpus_provenance_v1(corpus_id),
    position_classifier_version TEXT NOT NULL,
    opening_classifier_version TEXT NOT NULL,
    opening_classification_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('classified', 'unknown', 'ambiguous')),
    selected_game_position_index INTEGER CHECK(
        selected_game_position_index BETWEEN 0 AND 700
    ),
    selected_position_id TEXT,
    eco TEXT,
    name TEXT,
    matched_record_ids_json TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    UNIQUE(
        source_run_id, source_game_id, opening_corpus_id,
        position_classifier_version, opening_classifier_version
    ),
    UNIQUE(evidence_id, source_game_id),
    FOREIGN KEY(source_run_id, source_game_id)
        REFERENCES performance_games_v1(run_id, source_game_id),
    CHECK(position_count = move_count + 1),
    CHECK(white_username <> black_username),
    CHECK(derived_at_utc >= game_end_utc),
    CHECK(derived_at_utc >= json_source_retrieved_at_utc),
    CHECK(derived_at_utc >= pgn_source_retrieved_at_utc),
    CHECK(
        (status = 'unknown' AND selected_game_position_index IS NULL
         AND selected_position_id IS NULL AND eco IS NULL AND name IS NULL
         AND matched_record_ids_json = '[]')
        OR
        (status = 'classified' AND selected_game_position_index IS NOT NULL
         AND selected_position_id IS NOT NULL AND eco IS NOT NULL AND name IS NOT NULL
         AND matched_record_ids_json <> '[]')
        OR
        (status = 'ambiguous' AND selected_game_position_index IS NOT NULL
         AND selected_position_id IS NOT NULL AND eco IS NULL AND name IS NULL
         AND matched_record_ids_json <> '[]')
    )
) STRICT;

CREATE TABLE game_position_facts_v1 (
    evidence_id TEXT NOT NULL,
    source_game_id TEXT NOT NULL,
    position_index INTEGER NOT NULL CHECK(position_index BETWEEN 0 AND 700),
    position_id TEXT NOT NULL,
    replay_state_id TEXT NOT NULL,
    position_key TEXT NOT NULL,
    fen TEXT NOT NULL,
    side_to_move TEXT NOT NULL CHECK(side_to_move IN ('white', 'black')),
    castling_rights TEXT NOT NULL,
    en_passant_square TEXT NOT NULL,
    halfmove_clock INTEGER NOT NULL CHECK(halfmove_clock BETWEEN 0 AND 700),
    fullmove_number INTEGER NOT NULL CHECK(fullmove_number BETWEEN 1 AND 351),
    phase TEXT NOT NULL CHECK(phase IN ('opening', 'middlegame', 'endgame')),
    phase_rule TEXT NOT NULL,
    white_facts_json TEXT NOT NULL,
    black_facts_json TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    PRIMARY KEY(evidence_id, position_index),
    FOREIGN KEY(evidence_id, source_game_id)
        REFERENCES game_classification_evidence_sets_v1(evidence_id, source_game_id)
) STRICT;

CREATE TABLE opening_path_matches_v1 (
    evidence_id TEXT NOT NULL REFERENCES game_classification_evidence_sets_v1(evidence_id),
    path_ordinal INTEGER NOT NULL CHECK(path_ordinal BETWEEN 0 AND 700),
    game_position_index INTEGER NOT NULL CHECK(game_position_index BETWEEN 0 AND 700),
    position_id TEXT NOT NULL,
    epd TEXT NOT NULL,
    record_ids_json TEXT NOT NULL,
    labels_json TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    PRIMARY KEY(evidence_id, path_ordinal),
    UNIQUE(evidence_id, game_position_index)
) STRICT;

CREATE TABLE opening_record_snapshots_v1 (
    evidence_id TEXT NOT NULL REFERENCES game_classification_evidence_sets_v1(evidence_id),
    record_id TEXT NOT NULL,
    eco TEXT NOT NULL,
    name TEXT NOT NULL,
    pgn TEXT NOT NULL,
    uci_json TEXT NOT NULL,
    epd TEXT NOT NULL,
    position_id TEXT NOT NULL,
    corpus_content_sha256 TEXT NOT NULL,
    first_source_row INTEGER NOT NULL CHECK(first_source_row BETWEEN 2 AND 20001),
    content_hash TEXT NOT NULL,
    PRIMARY KEY(evidence_id, record_id)
) STRICT;

CREATE INDEX game_classification_source_v1
ON game_classification_evidence_sets_v1(
    source_run_id, source_game_id, opening_corpus_id
);

CREATE TRIGGER game_classification_source_matches_v1
BEFORE INSERT ON game_classification_evidence_sets_v1
WHEN NOT EXISTS (
    SELECT 1 FROM performance_analysis_runs_v1 AS r
    JOIN performance_games_v1 AS g
      ON g.run_id = r.run_id AND g.source_game_id = NEW.source_game_id
    WHERE r.run_id = NEW.source_run_id
      AND r.config_id = NEW.source_engine_config_id
      AND r.bundle_id = NEW.source_bundle_id
      AND r.json_acquisition_id = NEW.json_acquisition_id
      AND r.pgn_acquisition_id = NEW.pgn_acquisition_id
      AND r.json_parser_version = NEW.json_parser_version
      AND r.pgn_parser_version = NEW.pgn_parser_version
      AND g.source_game_fingerprint = NEW.source_game_fingerprint
)
BEGIN SELECT RAISE(ABORT, 'classification source lineage differs'); END;
"""

_TABLES = (
    "opening_corpus_provenance_v1",
    "game_classification_evidence_sets_v1",
    "game_position_facts_v1",
    "opening_path_matches_v1",
    "opening_record_snapshots_v1",
)

_INSERT_GUARD_KEYS: dict[str, tuple[tuple[str, ...], ...]] = {
    "opening_corpus_provenance_v1": (("corpus_id",),),
    "game_classification_evidence_sets_v1": (
        ("evidence_id",),
        (
            "source_run_id",
            "source_game_id",
            "opening_corpus_id",
            "position_classifier_version",
            "opening_classifier_version",
        ),
        ("evidence_id", "source_game_id"),
    ),
    "game_position_facts_v1": (("evidence_id", "position_index"),),
    "opening_path_matches_v1": (
        ("evidence_id", "path_ordinal"),
        ("evidence_id", "game_position_index"),
    ),
    "opening_record_snapshots_v1": (("evidence_id", "record_id"),),
}


def _append_only_sql() -> str:
    return "\n".join(
        f"CREATE TRIGGER {table}_append_only_{operation.lower()} "
        f"BEFORE {operation} ON {table} "
        f"BEGIN SELECT RAISE(ABORT, '{table} is append-only'); END;"
        for table in _TABLES
        for operation in ("UPDATE", "DELETE")
    )


def _insert_guard_sql() -> str:
    return "\n".join(
        f"CREATE TRIGGER {table}_insert_guard_v2_{index} "
        f"BEFORE INSERT ON {table} "
        f"WHEN EXISTS (SELECT 1 FROM {table} AS existing WHERE "
        + " AND ".join(
            f"existing.{column} = NEW.{column}" for column in columns
        )
        + f") BEGIN SELECT RAISE(ABORT, '{table} append-only key conflict'); END;"
        for table, key_sets in _INSERT_GUARD_KEYS.items()
        for index, columns in enumerate(key_sets, start=1)
    )


def _regular_database_path(path: Path) -> Path:
    try:
        metadata = os.lstat(path)
    except OSError as exc:
        raise LedgerNotFoundError(
            "classification evidence database does not exist"
        ) from exc
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
        raise ClassificationEvidenceError(
            "classification database path must be a direct regular file"
        )
    try:
        return path.resolve(strict=True)
    except OSError as exc:
        raise ClassificationEvidenceError(
            "classification database path is not canonical"
        ) from exc


def _connect(path: Path, *, read_only: bool) -> sqlite3.Connection:
    resolved = _regular_database_path(path)
    if read_only:
        connection = sqlite3.connect(resolved.as_uri() + "?mode=ro", uri=True)
        connection.execute("PRAGMA query_only = ON")
    else:
        connection = sqlite3.connect(resolved)
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
    connection.row_factory = sqlite3.Row
    return connection


def _row_hash(values: Mapping[str, object]) -> str:
    return semantic_id("classification-evidence-row-v1", dict(values))


def _insert_idempotent(
    connection: sqlite3.Connection,
    *,
    table: str,
    key_columns: Sequence[str],
    values: dict[str, object],
) -> bool:
    where = " AND ".join(f"{column} = ?" for column in key_columns)
    existing = connection.execute(
        f"SELECT content_hash FROM {table} WHERE {where}",
        tuple(values[column] for column in key_columns),
    ).fetchone()
    content_hash = _row_hash(values)
    if existing is not None:
        if str(existing["content_hash"]) != content_hash:
            raise ClassificationEvidenceError(f"conflicting redefinition of {table}")
        return False
    columns = (*values.keys(), "content_hash")
    connection.execute(
        f"INSERT INTO {table} ({', '.join(columns)}) VALUES "
        f"({', '.join('?' for _ in columns)})",
        (*values.values(), content_hash),
    )
    return True


def _check_hash(row: sqlite3.Row, label: str) -> None:
    values = {key: row[key] for key in row.keys() if key != "content_hash"}
    if str(row["content_hash"]) != _row_hash(values):
        raise ClassificationEvidenceError(f"{label} row content hash is inconsistent")


def _require_cell_bounds(
    connection: sqlite3.Connection,
    *,
    table: str,
    columns: Sequence[tuple[str, int]],
    where: str,
    parameters: Sequence[object],
) -> None:
    for column, maximum in columns:
        row = connection.execute(
            f"SELECT max(length(CAST({column} AS BLOB))) "
            f"FROM {table} WHERE {where}",
            tuple(parameters),
        ).fetchone()
        if row is not None and row[0] is not None and int(row[0]) > maximum:
            raise ClassificationEvidenceError(
                f"{table}.{column} exceeds its cell-size bound"
            )


def _require_snapshot_cell_bounds(
    connection: sqlite3.Connection, *, evidence_id: str, corpus_id: str
) -> None:
    small = MAX_CLASSIFICATION_JSON_CELL_BYTES
    text = MAX_CLASSIFICATION_TEXT_CELL_BYTES
    _require_cell_bounds(
        connection,
        table="opening_corpus_provenance_v1",
        columns=(
            ("corpus_id", small),
            ("corpus_name", text),
            ("corpus_version", small),
            ("content_sha256", small),
            ("schema_version", small),
            ("content_hash", small),
        ),
        where="corpus_id = ?",
        parameters=(corpus_id,),
    )
    _require_cell_bounds(
        connection,
        table="game_position_facts_v1",
        columns=(
            ("source_game_id", small),
            ("position_id", small),
            ("replay_state_id", small),
            ("position_key", small),
            ("fen", small),
            ("phase_rule", text),
            ("white_facts_json", small),
            ("black_facts_json", small),
            ("content_hash", small),
        ),
        where="evidence_id = ?",
        parameters=(evidence_id,),
    )
    _require_cell_bounds(
        connection,
        table="opening_path_matches_v1",
        columns=(
            ("position_id", small),
            ("epd", small),
            ("record_ids_json", small),
            ("labels_json", small),
            ("content_hash", small),
        ),
        where="evidence_id = ?",
        parameters=(evidence_id,),
    )
    _require_cell_bounds(
        connection,
        table="opening_record_snapshots_v1",
        columns=(
            ("record_id", small),
            ("eco", small),
            ("name", text),
            ("pgn", text),
            ("uci_json", small),
            ("epd", small),
            ("position_id", small),
            ("corpus_content_sha256", small),
            ("content_hash", small),
        ),
        where="evidence_id = ?",
        parameters=(evidence_id,),
    )


def _require_exact_row_values(
    row: sqlite3.Row | None, values: Mapping[str, object], label: str
) -> None:
    if row is None:
        raise ClassificationEvidenceError(f"{label} row is missing")
    actual = {key: row[key] for key in row.keys() if key != "content_hash"}
    if actual != dict(values) or str(row["content_hash"]) != _row_hash(values):
        raise ClassificationEvidenceError(f"{label} row differs from exact evidence")


def _check_performance_hash(
    row: sqlite3.Row, label: str, *, omit: Sequence[str] = ()
) -> None:
    values = {key: row[key] for key in row.keys() if key != "content_hash"}
    if str(row["content_hash"]) != performance_row_content_hash(values, omit=omit):
        raise ClassificationEvidenceError(f"upstream {label} hash is inconsistent")


def _side_payload(side: SidePositionFacts) -> dict[str, object]:
    return {
        "bishops": side.bishops,
        "castling_status": side.castling_status,
        "doubled_pawn_excess": side.doubled_pawn_excess,
        "friendly_pawnless_king_files": side.friendly_pawnless_king_files,
        "isolated_pawns": side.isolated_pawns,
        "king_in_check": side.king_in_check,
        "king_pawn_shield": side.king_pawn_shield,
        "king_square": side.king_square,
        "knights": side.knights,
        "material_points": side.material_points,
        "non_pawn_material_points": side.non_pawn_material_points,
        "passed_pawns": side.passed_pawns,
        "pawn_islands": side.pawn_islands,
        "pawns": side.pawns,
        "queens": side.queens,
        "rooks": side.rooks,
        "side": side.side,
    }


def _corpus_values(value: OpeningCorpusProvenance) -> dict[str, object]:
    return {
        "corpus_id": value.corpus_id,
        "corpus_name": value.corpus_name,
        "corpus_version": value.corpus_version,
        "content_sha256": value.content_sha256,
        "schema_version": value.schema_version,
        "record_count": value.record_count,
        "duplicate_row_count": value.duplicate_row_count,
    }


def _evidence_values(
    evidence: GameClassificationEvidence, *, derived_at_text: str
) -> dict[str, object]:
    opening = evidence.opening
    return {
        "evidence_id": evidence.evidence_id,
        "contract_version": CLASSIFICATION_EVIDENCE_CONTRACT_VERSION,
        "source_run_id": evidence.source_run_id,
        "source_engine_config_id": evidence.source_engine_config_id,
        "source_bundle_id": evidence.source_bundle_id,
        "json_acquisition_id": evidence.json_acquisition_id,
        "pgn_acquisition_id": evidence.pgn_acquisition_id,
        "json_parser_version": evidence.json_parser_version,
        "pgn_parser_version": evidence.pgn_parser_version,
        "source_game_id": evidence.source_game_id,
        "source_game_fingerprint": evidence.source_game_fingerprint,
        "source_performance_digest": evidence.source_performance_digest,
        "white_username": evidence.white_username,
        "black_username": evidence.black_username,
        "result": evidence.result,
        "game_end_utc": utc_text(evidence.game_end_utc),
        "json_source_retrieved_at_utc": utc_text(
            evidence.json_source_retrieved_at_utc
        ),
        "pgn_source_retrieved_at_utc": utc_text(
            evidence.pgn_source_retrieved_at_utc
        ),
        "derived_at_utc": derived_at_text,
        "moves_json": canonical_json(list(evidence.moves)),
        "position_count": len(evidence.positions),
        "move_count": len(evidence.moves),
        "opening_corpus_id": evidence.corpus.corpus_id,
        "position_classifier_version": CHESS_POSITION_CLASSIFIER_VERSION,
        "opening_classifier_version": opening.classifier_version,
        "opening_classification_id": opening.classification_id,
        "status": opening.status,
        "selected_game_position_index": opening.selected_game_position_index,
        "selected_position_id": opening.selected_position_id,
        "eco": opening.eco,
        "name": opening.name,
        "matched_record_ids_json": canonical_json(list(opening.matched_record_ids)),
    }


def _position_values(evidence_id: str, value: PositionFacts) -> dict[str, object]:
    return {
        "evidence_id": evidence_id,
        "source_game_id": value.match_id,
        "position_index": value.position_index,
        "position_id": value.position_id,
        "replay_state_id": value.replay_state_id,
        "position_key": value.position_key,
        "fen": value.fen,
        "side_to_move": value.side_to_move,
        "castling_rights": value.castling_rights,
        "en_passant_square": value.en_passant_square,
        "halfmove_clock": value.halfmove_clock,
        "fullmove_number": value.fullmove_number,
        "phase": value.phase,
        "phase_rule": value.phase_rule,
        "white_facts_json": canonical_json(_side_payload(value.white)),
        "black_facts_json": canonical_json(_side_payload(value.black)),
    }


def _path_values(
    evidence_id: str, ordinal: int, value: OpeningPathMatch
) -> dict[str, object]:
    return {
        "evidence_id": evidence_id,
        "path_ordinal": ordinal,
        "game_position_index": value.game_position_index,
        "position_id": value.position_id,
        "epd": value.epd,
        "record_ids_json": canonical_json(list(value.record_ids)),
        "labels_json": canonical_json([list(item) for item in value.labels]),
    }


def _record_values(evidence_id: str, value: OpeningRecord) -> dict[str, object]:
    return {
        "evidence_id": evidence_id,
        "record_id": value.record_id,
        "eco": value.eco,
        "name": value.name,
        "pgn": value.pgn,
        "uci_json": canonical_json(list(value.uci)),
        "epd": value.epd,
        "position_id": value.position_id,
        "corpus_content_sha256": value.corpus_content_sha256,
        "first_source_row": value.first_source_row,
    }


def _performance_position_tuple(row: sqlite3.Row) -> tuple[object, ...]:
    return (
        str(row["source_game_id"]),
        int(row["position_index"]),
        str(row["fen"]),
        str(row["side_to_move"]),
        str(row["score_kind"]),
        int(row["centipawns_white"]) if row["centipawns_white"] is not None else None,
        int(row["mate_for_white"]) if row["mate_for_white"] is not None else None,
        (int(row["wdl_white_win"]), int(row["wdl_draw"]), int(row["wdl_white_loss"])),
        str(row["best_move_uci"]) if row["best_move_uci"] is not None else None,
        int(row["depth"]),
        int(row["selective_depth"]),
        int(row["nodes"]),
        str(row["pv_uci"]),
        bool(row["terminal"]),
    )


def _analysis_position_tuple(value: object) -> tuple[object, ...]:
    return (
        value.source_game_id,
        value.position_index,
        value.fen,
        value.side_to_move,
        value.score_kind,
        value.centipawns_white,
        value.mate_for_white,
        value.wdl_white,
        value.best_move_uci,
        value.depth,
        value.selective_depth,
        value.nodes,
        value.pv_uci,
        value.terminal,
    )


def _performance_transition_tuple(row: sqlite3.Row) -> tuple[object, ...]:
    return (
        str(row["source_game_id"]),
        int(row["ply"]),
        str(row["played_move_uci"]),
        str(row["mover"]),
        int(row["expected_before_millionths"]),
        int(row["expected_after_millionths"]),
        int(row["wdl_loss_millionths"]),
        int(row["centipawn_loss"]) if row["centipawn_loss"] is not None else None,
        bool(row["missed_winning_advantage"]),
        bool(row["missed_forced_mate"]),
    )


def _analysis_transition_tuple(value: object) -> tuple[object, ...]:
    return (
        value.source_game_id,
        value.ply,
        value.played_move_uci,
        value.mover,
        value.expected_before_millionths,
        value.expected_after_millionths,
        value.wdl_loss_millionths,
        value.centipawn_loss,
        value.missed_winning_advantage,
        value.missed_forced_mate,
    )


def _performance_summary_tuple(row: sqlite3.Row) -> tuple[object, ...]:
    raw_thresholds = row["wdl_loss_threshold_counts_json"]
    if not isinstance(raw_thresholds, str):
        raise ClassificationEvidenceError("upstream summary thresholds are invalid")
    if len(raw_thresholds.encode("utf-8")) > MAX_CLASSIFICATION_JSON_CELL_BYTES:
        raise ClassificationEvidenceError(
            "upstream summary thresholds exceed their cell-size bound"
        )
    try:
        parsed_thresholds = json.loads(raw_thresholds)
    except (json.JSONDecodeError, TypeError, RecursionError):
        raise ClassificationEvidenceError("upstream summary thresholds are invalid") from None
    if (
        not isinstance(parsed_thresholds, list)
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in parsed_thresholds
        )
        or canonical_json(parsed_thresholds) != raw_thresholds
    ):
        raise ClassificationEvidenceError("upstream summary thresholds are invalid")
    threshold_counts = tuple(parsed_thresholds)
    return (
        str(row["source_game_id"]),
        str(row["player_color"]),
        str(row["player_username"]),
        str(row["opponent_username"]),
        int(row["move_count"]),
        float(row["mean_wdl_loss_millionths"]),
        int(row["max_wdl_loss_millionths"]),
        int(row["p90_wdl_loss_millionths"]),
        float(row["mean_centipawn_loss"])
        if row["mean_centipawn_loss"] is not None
        else None,
        int(row["max_centipawn_loss"])
        if row["max_centipawn_loss"] is not None
        else None,
        threshold_counts,
        int(row["missed_winning_advantages"]),
        int(row["missed_forced_mates"]),
    )


def _analysis_summary_tuple(value: object) -> tuple[object, ...]:
    return (
        value.source_game_id,
        value.player_color,
        value.player_username,
        value.opponent_username,
        value.move_count,
        value.mean_wdl_loss_millionths,
        value.max_wdl_loss_millionths,
        value.p90_wdl_loss_millionths,
        value.mean_centipawn_loss,
        value.max_centipawn_loss,
        value.wdl_loss_threshold_counts,
        value.missed_winning_advantages,
        value.missed_forced_mates,
    )


def _require_source_analysis_metadata(
    evidence: GameClassificationEvidence,
    source_analysis: PerformanceGameAnalysis,
) -> None:
    if performance_analysis_digest(source_analysis) != evidence.source_performance_digest:
        raise ClassificationEvidenceError("source analysis digest differs from evidence")
    game = source_analysis.game
    expected_source_metadata = (
        evidence.source_bundle_id,
        evidence.json_acquisition_id,
        evidence.pgn_acquisition_id,
        evidence.json_parser_version,
        evidence.pgn_parser_version,
        evidence.source_game_id,
        evidence.source_game_fingerprint,
        evidence.white_username,
        evidence.black_username,
        evidence.result,
        evidence.game_end_utc,
        evidence.json_source_retrieved_at_utc,
        evidence.pgn_source_retrieved_at_utc,
        evidence.moves,
    )
    actual_source_metadata = (
        game.bundle_id,
        game.json_acquisition_id,
        game.pgn_acquisition_id,
        game.json_parser_version,
        game.pgn_parser_version,
        game.source_game_id,
        performance_game_fingerprint(game),
        game.white_username,
        game.black_username,
        game.result,
        game.end_time_utc,
        game.json_source_retrieved_at_utc,
        game.pgn_source_retrieved_at_utc,
        game.uci_game.moves,
    )
    if actual_source_metadata != expected_source_metadata:
        raise ClassificationEvidenceError(
            "source analysis metadata differs from classification evidence"
        )
    if (
        game.source_game_id != evidence.source_game_id
        or performance_game_fingerprint(game) != evidence.source_game_fingerprint
        or game.uci_game.moves != evidence.moves
    ):
        raise ClassificationEvidenceError("source analysis differs from classification")


def _verify_upstream(
    connection: sqlite3.Connection,
    evidence: GameClassificationEvidence,
    source_analysis: PerformanceGameAnalysis,
) -> None:
    _require_source_analysis_metadata(evidence, source_analysis)
    game = source_analysis.game
    _require_cell_bounds(
        connection,
        table="performance_engine_configs_v1",
        columns=(("wdl_loss_thresholds_json", MAX_CLASSIFICATION_JSON_CELL_BYTES),),
        where="config_id = ?",
        parameters=(evidence.source_engine_config_id,),
    )
    _require_cell_bounds(
        connection,
        table="performance_games_v1",
        columns=(("moves_json", MAX_CLASSIFICATION_JSON_CELL_BYTES),),
        where="run_id = ? AND source_game_id = ?",
        parameters=(evidence.source_run_id, evidence.source_game_id),
    )
    _require_cell_bounds(
        connection,
        table="performance_positions_v1",
        columns=(("fen", 512), ("pv_uci", MAX_CLASSIFICATION_TEXT_CELL_BYTES)),
        where="run_id = ? AND source_game_id = ?",
        parameters=(evidence.source_run_id, evidence.source_game_id),
    )
    _require_cell_bounds(
        connection,
        table="performance_player_game_aggregates_v1",
        columns=(
            (
                "wdl_loss_threshold_counts_json",
                MAX_CLASSIFICATION_JSON_CELL_BYTES,
            ),
        ),
        where="run_id = ? AND source_game_id = ?",
        parameters=(evidence.source_run_id, evidence.source_game_id),
    )
    run = connection.execute(
        "SELECT * FROM performance_analysis_runs_v1 WHERE run_id = ?",
        (evidence.source_run_id,),
    ).fetchone()
    game_row = connection.execute(
        "SELECT * FROM performance_games_v1 WHERE run_id = ? AND source_game_id = ?",
        (evidence.source_run_id, evidence.source_game_id),
    ).fetchone()
    config = connection.execute(
        "SELECT * FROM performance_engine_configs_v1 WHERE config_id = ?",
        (evidence.source_engine_config_id,),
    ).fetchone()
    completion = connection.execute(
        "SELECT * FROM performance_completed_games_v1 "
        "WHERE config_id = ? AND bundle_id = ? AND source_game_id = ?",
        (
            evidence.source_engine_config_id,
            evidence.source_bundle_id,
            evidence.source_game_id,
        ),
    ).fetchone()
    if run is None or game_row is None or config is None or completion is None:
        raise ClassificationEvidenceError("classification upstream is missing")
    _check_performance_hash(run, "run", omit=("recorded_at_utc",))
    _check_performance_hash(game_row, "game")
    _check_performance_hash(config, "engine config")
    _check_performance_hash(completion, "completion")
    if (
        str(completion["config_id"]) != evidence.source_engine_config_id
        or str(completion["bundle_id"]) != evidence.source_bundle_id
        or str(completion["source_game_id"]) != evidence.source_game_id
        or str(completion["run_id"]) != evidence.source_run_id
    ):
        raise ClassificationEvidenceError(
            "classification completion lineage differs"
        )
    raw_thresholds = config["wdl_loss_thresholds_json"]
    if not isinstance(raw_thresholds, str):
        raise ClassificationEvidenceError("upstream engine thresholds are invalid")
    try:
        parsed_thresholds = json.loads(raw_thresholds)
    except (json.JSONDecodeError, RecursionError):
        raise ClassificationEvidenceError("upstream engine thresholds are invalid") from None
    if (
        not isinstance(parsed_thresholds, list)
        or not parsed_thresholds
        or any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in parsed_thresholds
        )
        or canonical_json(parsed_thresholds) != raw_thresholds
    ):
        raise ClassificationEvidenceError("upstream engine thresholds are invalid")
    try:
        reconstructed_engine = PerformanceEngineContract(
            engine_name=str(config["engine_name"]),
            engine_author=str(config["engine_author"]),
            engine_binary_sha256=str(config["engine_binary_sha256"]),
            engine_resolved_path=str(config["engine_resolved_path"]),
            node_limit=int(config["node_limit"]),
            threads=int(config["threads"]),
            hash_mebibytes=int(config["hash_mebibytes"]),
            wdl_loss_thresholds=tuple(parsed_thresholds),
            winning_expectation_millionths=int(
                config["winning_expectation_millionths"]
            ),
            adapter_version=str(config["adapter_version"]),
        )
    except (TypeError, ValueError) as exc:
        raise ClassificationEvidenceError("upstream engine config is invalid") from exc
    if (
        str(config["contract_version"]) != PERFORMANCE_CONTRACT_VERSION
        or reconstructed_engine.config_id != evidence.source_engine_config_id
        or str(config["config_id"]) != evidence.source_engine_config_id
    ):
        raise ClassificationEvidenceError("upstream engine identity is inconsistent")
    deterministic_analysis = derive_performance_game(
        source_analysis.game,
        source_analysis.positions,
        thresholds=reconstructed_engine.wdl_loss_thresholds,
        winning_expectation_millionths=(
            reconstructed_engine.winning_expectation_millionths
        ),
    )
    if deterministic_analysis != source_analysis:
        raise ClassificationEvidenceError(
            "source analysis does not match the upstream engine contract"
        )
    expected_run = (
        evidence.source_engine_config_id,
        evidence.source_bundle_id,
        evidence.json_acquisition_id,
        evidence.pgn_acquisition_id,
        evidence.json_parser_version,
        evidence.pgn_parser_version,
    )
    actual_run = tuple(
        str(run[key])
        for key in (
            "config_id",
            "bundle_id",
            "json_acquisition_id",
            "pgn_acquisition_id",
            "json_parser_version",
            "pgn_parser_version",
        )
    )
    if actual_run != expected_run:
        raise ClassificationEvidenceError("classification run lineage differs")
    run_version = performance_run_version(evidence.source_run_id)
    if (
        str(run["username"]).casefold() != game.username.casefold()
        or (
            run_version == 1
            and str(run["trust_contract_version"])
            != CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION
        )
        or str(run["source_adapter_version"]) != PERFORMANCE_ADAPTER_VERSION
    ):
        raise ClassificationEvidenceError("classification run contract differs")
    run_game_rows = connection.execute(
        "SELECT * FROM performance_games_v1 WHERE run_id = ? "
        "ORDER BY end_time_utc, source_game_id LIMIT 101",
        (evidence.source_run_id,),
    ).fetchall()
    if len(run_game_rows) != int(run["game_count"]) or not 1 <= len(run_game_rows) <= 100:
        raise ClassificationEvidenceError("upstream run game count is inconsistent")
    for item in run_game_rows:
        _check_performance_hash(item, "run game")
    if run_version == 1:
        reconstructed_run_id = semantic_id(
            "performance-analysis-run-v1",
            {
                "bundle_id": str(run["bundle_id"]),
                "config_id": str(run["config_id"]),
                "games": [
                    {
                        "fingerprint": str(item["source_game_fingerprint"]),
                        "source_game_id": str(item["source_game_id"]),
                    }
                    for item in run_game_rows
                ],
                "requested_game_offset": int(run["requested_game_offset"]),
                "requested_max_games": int(run["requested_max_games"]),
            },
        )
        if reconstructed_run_id != evidence.source_run_id:
            raise ClassificationEvidenceError("upstream run identity is inconsistent")
    child_counts = (
        connection.execute(
            "SELECT count(*) FROM performance_positions_v1 WHERE run_id = ?",
            (evidence.source_run_id,),
        ).fetchone()[0],
        connection.execute(
            "SELECT count(*) FROM performance_move_transitions_v1 WHERE run_id = ?",
            (evidence.source_run_id,),
        ).fetchone()[0],
    )
    if child_counts != (int(run["position_count"]), int(run["transition_count"])):
        raise ClassificationEvidenceError("upstream run child counts are inconsistent")
    if parse_utc_text(str(run["recorded_at_utc"]), "recorded_at_utc") > evidence.derived_at_utc:
        raise ClassificationEvidenceError("classification predates upstream analysis")
    expected_game = (
        evidence.source_game_fingerprint,
        game.canonical_game_url,
        utc_text(game.start_time_utc),
        utc_text(game.end_time_utc),
        utc_text(game.end_time_utc),
        game.start_time_source,
        int(game.rated),
        game.rules,
        game.time_class,
        game.time_control,
        game.white_username,
        game.white_rating_postgame_observed,
        game.black_username,
        game.black_rating_postgame_observed,
        game.result,
        game.player_color,
        canonical_json(list(game.uci_game.moves)),
    )
    actual_game = tuple(
        game_row[key]
        for key in (
            "source_game_fingerprint",
            "canonical_game_url",
            "start_time_utc",
            "end_time_utc",
            "ratings_available_at_utc",
            "start_time_source",
            "rated",
            "rules",
            "time_class",
            "time_control",
            "white_username",
            "white_rating_postgame_observed",
            "black_username",
            "black_rating_postgame_observed",
            "result",
            "requested_player_color",
            "moves_json",
        )
    )
    if actual_game != expected_game:
        raise ClassificationEvidenceError("classification game differs from upstream")
    observation_rows = connection.execute(
        "SELECT acquisition_id, retrieved_at_utc FROM source_observations_v2 "
        "WHERE acquisition_id IN (?, ?) ORDER BY acquisition_id LIMIT 3",
        (evidence.json_acquisition_id, evidence.pgn_acquisition_id),
    ).fetchall()
    retrievals = {
        str(row["acquisition_id"]): str(row["retrieved_at_utc"])
        for row in observation_rows
    }
    if retrievals != {
        evidence.json_acquisition_id: utc_text(evidence.json_source_retrieved_at_utc),
        evidence.pgn_acquisition_id: utc_text(evidence.pgn_source_retrieved_at_utc),
    }:
        raise ClassificationEvidenceError("classification source retrievals differ")

    position_rows = connection.execute(
        "SELECT * FROM performance_positions_v1 "
        "WHERE run_id = ? AND source_game_id = ? ORDER BY position_index LIMIT 702",
        (evidence.source_run_id, evidence.source_game_id),
    ).fetchall()
    transition_rows = connection.execute(
        "SELECT * FROM performance_move_transitions_v1 "
        "WHERE run_id = ? AND source_game_id = ? ORDER BY ply LIMIT 701",
        (evidence.source_run_id, evidence.source_game_id),
    ).fetchall()
    summary_rows = connection.execute(
        "SELECT * FROM performance_player_game_aggregates_v1 "
        "WHERE run_id = ? AND source_game_id = ? "
        "ORDER BY CASE player_color WHEN 'white' THEN 0 ELSE 1 END LIMIT 3",
        (evidence.source_run_id, evidence.source_game_id),
    ).fetchall()
    for row in position_rows:
        _check_performance_hash(row, "position")
    for row in transition_rows:
        _check_performance_hash(row, "transition")
    for row in summary_rows:
        _check_performance_hash(row, "summary")
    if len(position_rows) != len(source_analysis.positions) or any(
        _performance_position_tuple(row) != _analysis_position_tuple(value)
        for row, value in zip(position_rows, source_analysis.positions, strict=True)
    ):
        raise ClassificationEvidenceError("classification positions differ upstream")
    if len(transition_rows) != len(source_analysis.transitions) or any(
        _performance_transition_tuple(row) != _analysis_transition_tuple(value)
        for row, value in zip(transition_rows, source_analysis.transitions, strict=True)
    ):
        raise ClassificationEvidenceError("classification moves differ upstream")
    if len(summary_rows) != len(source_analysis.player_summaries) or any(
        _performance_summary_tuple(row) != _analysis_summary_tuple(value)
        for row, value in zip(summary_rows, source_analysis.player_summaries, strict=True)
    ):
        raise ClassificationEvidenceError("classification summaries differ upstream")


def _verify_book(evidence: GameClassificationEvidence, book: OpeningBook) -> None:
    if OpeningCorpusProvenance.from_book(book) != evidence.corpus:
        raise ClassificationEvidenceError("recording book differs from corpus provenance")
    positions = replay_uci_positions(
        evidence.moves,
        match_id=evidence.source_game_id,
        expected_fens=tuple(item.fen for item in evidence.positions),
    )
    expected_opening = classify_opening_positions(positions, book=book)
    if positions != evidence.positions or expected_opening != evidence.opening:
        raise ClassificationEvidenceError("classification is not reproducible from book")
    by_id = {record.record_id: record for record in book.records}
    expected_records = tuple(
        by_id[record_id]
        for record_id in sorted(
            {
                record_id
                for path in expected_opening.path_matches
                for record_id in path.record_ids
            }
        )
    )
    if expected_records != evidence.matched_records:
        raise ClassificationEvidenceError("matched record snapshots differ from book")


def _verify_complete_recorded_snapshot(
    connection: sqlite3.Connection,
    evidence: GameClassificationEvidence,
    book: OpeningBook,
) -> None:
    """Verify exact key sets, rows, hashes, and deterministic derivation in-transaction."""

    _require_snapshot_cell_bounds(
        connection,
        evidence_id=evidence.evidence_id,
        corpus_id=evidence.corpus.corpus_id,
    )
    corpus_row = connection.execute(
        "SELECT * FROM opening_corpus_provenance_v1 WHERE corpus_id = ?",
        (evidence.corpus.corpus_id,),
    ).fetchone()
    _require_exact_row_values(corpus_row, _corpus_values(evidence.corpus), "corpus")
    evidence_row = connection.execute(
        "SELECT * FROM game_classification_evidence_sets_v1 WHERE evidence_id = ?",
        (evidence.evidence_id,),
    ).fetchone()
    if evidence_row is None:
        raise ClassificationEvidenceError("classification evidence row is missing")
    persisted_derived_at = str(evidence_row["derived_at_utc"])
    expected_evidence = _evidence_values(
        evidence, derived_at_text=persisted_derived_at
    )
    _require_exact_row_values(
        evidence_row, expected_evidence, "classification evidence"
    )

    position_rows = connection.execute(
        "SELECT * FROM game_position_facts_v1 WHERE evidence_id = ? "
        "ORDER BY position_index LIMIT 702",
        (evidence.evidence_id,),
    ).fetchall()
    expected_positions = [
        _position_values(evidence.evidence_id, item) for item in evidence.positions
    ]
    if len(position_rows) != len(expected_positions):
        raise ClassificationEvidenceError("classification position key set differs")
    for row, values in zip(position_rows, expected_positions, strict=True):
        _require_exact_row_values(row, values, "classification position")

    path_rows = connection.execute(
        "SELECT * FROM opening_path_matches_v1 WHERE evidence_id = ? "
        "ORDER BY path_ordinal LIMIT 702",
        (evidence.evidence_id,),
    ).fetchall()
    expected_paths = [
        _path_values(evidence.evidence_id, ordinal, item)
        for ordinal, item in enumerate(evidence.opening.path_matches)
    ]
    if len(path_rows) != len(expected_paths):
        raise ClassificationEvidenceError("classification path key set differs")
    for row, values in zip(path_rows, expected_paths, strict=True):
        _require_exact_row_values(row, values, "classification path")

    record_rows = connection.execute(
        "SELECT * FROM opening_record_snapshots_v1 WHERE evidence_id = ? "
        "ORDER BY record_id LIMIT 513",
        (evidence.evidence_id,),
    ).fetchall()
    expected_records = [
        _record_values(evidence.evidence_id, item)
        for item in evidence.matched_records
    ]
    if len(record_rows) != len(expected_records):
        raise ClassificationEvidenceError("opening record key set differs")
    for row, values in zip(record_rows, expected_records, strict=True):
        _require_exact_row_values(row, values, "opening record snapshot")

    # Re-run the independent chess replay and exact book lookup while the
    # database transaction still owns the snapshot being accepted.
    _verify_book(evidence, book)


def _verify_v2_persisted_pair(
    persisted: PersistedPerformanceRun,
    evidence: GameClassificationEvidence,
    *,
    source_analysis: PerformanceGameAnalysis,
    book: OpeningBook,
) -> None:
    """Verify one exact pair against a previously complete v2 run replay."""

    if (
        persisted.run_id != evidence.source_run_id
        or persisted.source_receipt is None
        or persisted.engine.config_id != evidence.source_engine_config_id
    ):
        raise ClassificationEvidenceError(
            "v2 classification is not bound to one source-replayed run"
        )
    current = next(
        (
            item
            for item in persisted.games
            if item.game.source_game_id == evidence.source_game_id
        ),
        None,
    )
    if current is None or current != source_analysis:
        raise ClassificationEvidenceError(
            "v2 classification source analysis differs from complete replay"
        )
    expected = derive_game_classification_evidence(
        current,
        source_run_id=persisted.run_id,
        engine_contract=persisted.engine,
        book=book,
        derived_at_utc=evidence.derived_at_utc,
    )
    if expected != evidence:
        raise ClassificationEvidenceError(
            "v2 classification differs from its complete source replay"
        )


def _verify_v2_source_replay(
    database_path: Path,
    evidence: GameClassificationEvidence,
    *,
    source_analysis: PerformanceGameAnalysis,
    book: OpeningBook,
) -> None:
    """Require the complete v2 receipt before persisting derived evidence."""

    try:
        version = performance_run_version(evidence.source_run_id)
    except PerformanceRunContractError as exc:
        raise ClassificationEvidenceError("source_run_id is malformed") from exc
    if version == 1:
        return
    try:
        persisted = read_persisted_performance_runs(
            database_path,
            run_ids=(evidence.source_run_id,),
        )[0]
    except (PerformanceReplayError, LedgerNotFoundError) as exc:
        raise ClassificationEvidenceError(
            "v2 classification source replay failed"
        ) from exc
    _verify_v2_persisted_pair(
        persisted,
        evidence,
        source_analysis=source_analysis,
        book=book,
    )


def _classification_batch_generation_receipt(
    database_path: Path,
    persisted: PersistedPerformanceRun,
) -> _ClassificationEvidenceBatchGenerationReceipt:
    """Bind one just-replayed v2 lineage to direct source generations."""

    if persisted.source_receipt is None:
        raise ClassificationEvidenceError(
            "classification evidence batch requires a v2 source receipt"
        )
    resolved_database_path = _regular_database_path(database_path)
    acquisition_ids = (
        persisted.json_acquisition_id,
        persisted.pgn_acquisition_id,
    )
    try:
        with closing(_connect(resolved_database_path, read_only=True)) as connection:
            rows = connection.execute(
                "SELECT acquisition_id, content_hash FROM source_observations_v2 "
                "WHERE acquisition_id IN (?, ?) ORDER BY acquisition_id LIMIT 3",
                acquisition_ids,
            ).fetchall()
        hashes = {
            str(row["acquisition_id"]): str(row["content_hash"])
            for row in rows
        }
        if set(hashes) != set(acquisition_ids):
            raise ClassificationEvidenceError(
                "classification evidence batch source content lineage is incomplete"
            )
        generation = _performance_source_generation(
            resolved_database_path,
            json_content_hash=hashes[persisted.json_acquisition_id],
            pgn_content_hash=hashes[persisted.pgn_acquisition_id],
        )
    except ClassificationEvidenceError:
        raise
    except Exception as exc:
        raise ClassificationEvidenceError(
            "classification evidence batch source generation is unavailable"
        ) from exc
    database_generation, json_generation, pgn_generation = generation
    return _ClassificationEvidenceBatchGenerationReceipt(
        database_path=resolved_database_path,
        database_device=database_generation[0],
        database_inode=database_generation[1],
        database_uid=database_generation[2],
        database_mode=database_generation[3],
        json_content_hash=hashes[persisted.json_acquisition_id],
        pgn_content_hash=hashes[persisted.pgn_acquisition_id],
        json_generation=json_generation,
        pgn_generation=pgn_generation,
    )


def _require_classification_batch_generation_current(
    database_path: Path,
    receipt: _ClassificationEvidenceBatchGenerationReceipt,
) -> None:
    """Reject path rebinds and source changes without rejecting our DB writes."""

    try:
        current_path = _regular_database_path(database_path)
        if current_path != receipt.database_path:
            raise ClassificationEvidenceError(
                "classification evidence batch database path changed"
            )
        database_generation, json_generation, pgn_generation = (
            _performance_source_generation(
                current_path,
                json_content_hash=receipt.json_content_hash,
                pgn_content_hash=receipt.pgn_content_hash,
            )
        )
        if (
            database_generation[:4]
            != (
                receipt.database_device,
                receipt.database_inode,
                receipt.database_uid,
                receipt.database_mode,
            )
            or json_generation != receipt.json_generation
            or pgn_generation != receipt.pgn_generation
        ):
            raise ClassificationEvidenceError(
                "classification evidence batch source generation changed"
            )
    except ClassificationEvidenceError:
        raise
    except Exception as exc:
        raise ClassificationEvidenceError(
            "classification evidence batch source generation is unavailable"
        ) from exc


def _validate_classification_evidence_run_batch(
    database_path: Path,
    *,
    evidence_pairs: tuple[tuple[GameClassificationEvidence, PerformanceGameAnalysis], ...],
    book: OpeningBook,
) -> tuple[
    str,
    dict[str, tuple[GameClassificationEvidence, PerformanceGameAnalysis]],
    PersistedPerformanceRun,
    _ClassificationEvidenceBatchGenerationReceipt,
]:
    """Authenticate one bounded v2 run and each exact evidence/analysis pair."""

    resolved_database_path = _regular_database_path(database_path)
    if not isinstance(book, OpeningBook):
        raise ClassificationEvidenceError("classification evidence batch book is invalid")
    if (
        type(evidence_pairs) is not tuple
        or not evidence_pairs
        or len(evidence_pairs) > MAX_CLASSIFICATION_RUN_REPLAY_BATCH
    ):
        raise ClassificationEvidenceError(
            "classification evidence batch exceeds its bound"
        )

    pairs: dict[str, tuple[GameClassificationEvidence, PerformanceGameAnalysis]] = {}
    source_run_id: str | None = None
    for item in evidence_pairs:
        if (
            type(item) is not tuple
            or len(item) != 2
            or not isinstance(item[0], GameClassificationEvidence)
            or not isinstance(item[1], PerformanceGameAnalysis)
        ):
            raise ClassificationEvidenceError(
                "classification evidence batch pair is invalid"
            )
        evidence, source_analysis = item
        try:
            evidence.__post_init__()
        except ClassificationEvidenceError:
            raise
        except (AttributeError, TypeError, ValueError) as exc:
            raise ClassificationEvidenceError(
                "classification evidence batch evidence is structurally invalid"
            ) from exc
        if source_run_id is None:
            source_run_id = evidence.source_run_id
        elif evidence.source_run_id != source_run_id:
            raise ClassificationEvidenceError(
                "classification evidence batch mixes source runs"
            )
        if evidence.source_game_id in pairs:
            raise ClassificationEvidenceError(
                "classification evidence batch repeats a source game"
            )
        if any(
            evidence.evidence_id == other.evidence_id
            for other, _ in pairs.values()
        ):
            raise ClassificationEvidenceError(
                "classification evidence batch repeats an evidence ID"
            )
        pairs[evidence.source_game_id] = (evidence, source_analysis)

    assert source_run_id is not None
    try:
        version = performance_run_version(source_run_id)
    except PerformanceRunContractError as exc:
        raise ClassificationEvidenceError(
            "classification evidence batch source run is malformed"
        ) from exc
    if version != 2:
        raise ClassificationEvidenceError(
            "classification evidence batch requires one v2 source run"
        )
    try:
        persisted_runs = read_persisted_performance_runs(
            resolved_database_path,
            run_ids=(source_run_id,),
        )
        if len(persisted_runs) != 1 or persisted_runs[0].run_id != source_run_id:
            raise ClassificationEvidenceError(
                "classification evidence batch source replay is inconsistent"
            )
        persisted = persisted_runs[0]
        for evidence, source_analysis in pairs.values():
            _verify_book(evidence, book)
            _verify_v2_persisted_pair(
                persisted,
                evidence,
                source_analysis=source_analysis,
                book=book,
            )
        receipt = _classification_batch_generation_receipt(
            resolved_database_path,
            persisted,
        )
        return source_run_id, pairs, persisted, receipt
    except (
        ClassificationEvidenceError,
        PerformanceReplayError,
        LedgerNotFoundError,
    ) as exc:
        raise ClassificationEvidenceError(
            "classification evidence batch source replay failed"
        ) from exc


class ClassificationEvidenceStore:
    """Install the additive schema and record exact classification evidence."""

    def __init__(self, database_path: Path) -> None:
        if not database_path.is_file():
            raise LedgerNotFoundError(
                "classification evidence requires an existing performance store"
            )
        self.database_path = database_path
        with closing(_connect(database_path, read_only=False)) as connection:
            required = {
                "schema_migrations",
                "source_observations_v2",
                "source_observation_assessments_v2",
                "chesscom_parsed_observations_v2",
                "chesscom_month_json_games_v2",
                "chesscom_month_pgn_games_v2",
                "chesscom_month_bundles_v3",
                "chesscom_month_bundle_games_v3",
                "chesscom_month_bundle_assessments_v3",
                "performance_engine_configs_v1",
                "performance_analysis_runs_v1",
                "performance_games_v1",
                "performance_positions_v1",
                "performance_move_transitions_v1",
                "performance_player_game_aggregates_v1",
                "performance_completed_games_v1",
            }
            present = {
                str(row[0])
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
            if not required.issubset(present):
                raise LedgerNotFoundError(
                    "classification evidence requires performance evidence v1"
                )
            applied = connection.execute(
                "SELECT 1 FROM schema_migrations WHERE migration_id = ?",
                (CLASSIFICATION_EVIDENCE_MIGRATION_ID,),
            ).fetchone()
            if applied is None:
                connection.executescript(
                    "BEGIN IMMEDIATE;\n"
                    + _MIGRATION
                    + "\n"
                    + _append_only_sql()
                    + "\nINSERT INTO schema_migrations(migration_id) VALUES "
                    + f"('{CLASSIFICATION_EVIDENCE_MIGRATION_ID}');\nCOMMIT;"
                )
            guards_applied = connection.execute(
                "SELECT 1 FROM schema_migrations WHERE migration_id = ?",
                (CLASSIFICATION_EVIDENCE_INSERT_GUARD_MIGRATION_ID,),
            ).fetchone()
            if guards_applied is None:
                connection.executescript(
                    "BEGIN IMMEDIATE;\n"
                    + _insert_guard_sql()
                    + "\nINSERT INTO schema_migrations(migration_id) VALUES "
                    + f"('{CLASSIFICATION_EVIDENCE_INSERT_GUARD_MIGRATION_ID}');\nCOMMIT;"
                )

    @contextmanager
    def _validated_run_batch(
        self,
        evidence_pairs: tuple[
            tuple[GameClassificationEvidence, PerformanceGameAnalysis], ...
        ],
        *,
        book: OpeningBook,
    ) -> Iterator["ClassificationEvidenceStore"]:
        """Replay one exact v2 source run once, then consume exact writes.

        This private one-use scope replaces only the repeated complete source
        replay.  Each ordinary ``record`` call retains its transaction and
        existing upstream/persisted-snapshot validation.
        """

        if _ACTIVE_CLASSIFICATION_EVIDENCE_RUN_BATCH.get() is not None:
            raise ClassificationEvidenceError(
                "classification evidence run batches cannot be nested"
            )
        (
            run_id,
            expected_pairs,
            entry_persisted_run,
            generation_receipt,
        ) = _validate_classification_evidence_run_batch(
            self.database_path,
            evidence_pairs=evidence_pairs,
            book=book,
        )
        batch = _ValidatedClassificationEvidenceRunBatch(
            store=self,
            run_id=run_id,
            book=book,
            expected_pairs=MappingProxyType(dict(expected_pairs)),
            remaining_source_game_ids=set(expected_pairs),
            generation_receipt=generation_receipt,
            entry_persisted_run=entry_persisted_run,
        )
        _TRUSTED_CLASSIFICATION_EVIDENCE_RUN_BATCHES[id(batch)] = batch
        token = _ACTIVE_CLASSIFICATION_EVIDENCE_RUN_BATCH.set(batch)
        try:
            yield self
        except BaseException:
            raise
        else:
            if batch.remaining_source_game_ids:
                raise ClassificationEvidenceError(
                    "classification evidence batch exited before every entry was consumed"
                )
            batch.require_clean_exit(self.database_path)
        finally:
            _ACTIVE_CLASSIFICATION_EVIDENCE_RUN_BATCH.reset(token)
            _TRUSTED_CLASSIFICATION_EVIDENCE_RUN_BATCHES.pop(id(batch), None)

    def record(
        self,
        evidence: GameClassificationEvidence,
        *,
        source_analysis: PerformanceGameAnalysis,
        book: OpeningBook,
    ) -> dict[str, int]:
        if not isinstance(evidence, GameClassificationEvidence):
            raise ClassificationEvidenceError(
                "record requires GameClassificationEvidence"
            )
        if not isinstance(source_analysis, PerformanceGameAnalysis):
            raise ClassificationEvidenceError("source_analysis has the wrong type")
        active_batch = _ACTIVE_CLASSIFICATION_EVIDENCE_RUN_BATCH.get()
        if active_batch is None:
            _verify_book(evidence, book)
            _verify_v2_source_replay(
                self.database_path,
                evidence,
                source_analysis=source_analysis,
                book=book,
            )
        else:
            active_batch.consume(self, evidence, source_analysis, book)
        counts = {
            "corpus": 0,
            "evidence_set": 0,
            "positions": 0,
            "path_matches": 0,
            "record_snapshots": 0,
        }
        with closing(_connect(self.database_path, read_only=False)) as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                _verify_upstream(connection, evidence, source_analysis)
                counts["corpus"] = int(
                    _insert_idempotent(
                        connection,
                        table="opening_corpus_provenance_v1",
                        key_columns=("corpus_id",),
                        values=_corpus_values(evidence.corpus),
                    )
                )
                existing = connection.execute(
                    "SELECT derived_at_utc FROM game_classification_evidence_sets_v1 "
                    "WHERE evidence_id = ?",
                    (evidence.evidence_id,),
                ).fetchone()
                derived_text = (
                    str(existing["derived_at_utc"])
                    if existing is not None
                    else utc_text(evidence.derived_at_utc)
                )
                counts["evidence_set"] = int(
                    _insert_idempotent(
                        connection,
                        table="game_classification_evidence_sets_v1",
                        key_columns=("evidence_id",),
                        values=_evidence_values(
                            evidence, derived_at_text=derived_text
                        ),
                    )
                )
                for position in evidence.positions:
                    counts["positions"] += int(
                        _insert_idempotent(
                            connection,
                            table="game_position_facts_v1",
                            key_columns=("evidence_id", "position_index"),
                            values=_position_values(evidence.evidence_id, position),
                        )
                    )
                for ordinal, path in enumerate(evidence.opening.path_matches):
                    counts["path_matches"] += int(
                        _insert_idempotent(
                            connection,
                            table="opening_path_matches_v1",
                            key_columns=("evidence_id", "path_ordinal"),
                            values=_path_values(evidence.evidence_id, ordinal, path),
                        )
                    )
                for record in evidence.matched_records:
                    counts["record_snapshots"] += int(
                        _insert_idempotent(
                            connection,
                            table="opening_record_snapshots_v1",
                            key_columns=("evidence_id", "record_id"),
                            values=_record_values(evidence.evidence_id, record),
                        )
                    )
                _verify_complete_recorded_snapshot(connection, evidence, book)
        if active_batch is not None:
            active_batch.require_current_generation(self.database_path)
        return counts


def _canonical_json(value: object, field: str, expected_type: type) -> object:
    if not isinstance(value, str):
        raise ClassificationEvidenceError(f"{field} is not JSON text")
    if len(value.encode("utf-8")) > MAX_CLASSIFICATION_JSON_CELL_BYTES:
        raise ClassificationEvidenceError(f"{field} exceeds its cell-size bound")
    try:
        parsed = json.loads(value)
    except (json.JSONDecodeError, RecursionError):
        raise ClassificationEvidenceError(f"{field} is invalid JSON") from None
    if not isinstance(parsed, expected_type) or canonical_json(parsed) != value:
        raise ClassificationEvidenceError(f"{field} is not canonical JSON")
    return parsed


def _side_from_json(value: object, field: str) -> SidePositionFacts:
    parsed = _canonical_json(value, field, dict)
    expected_keys = set(_side_payload(
        SidePositionFacts(
            side="white",
            king_square="e1",
            pawns=0,
            knights=0,
            bishops=0,
            rooks=0,
            queens=0,
            material_points=0,
            non_pawn_material_points=0,
            doubled_pawn_excess=0,
            isolated_pawns=0,
            passed_pawns=0,
            pawn_islands=0,
            king_pawn_shield=0,
            friendly_pawnless_king_files=0,
            king_in_check=False,
            castling_status="no_rights",
        )
    ))
    if set(parsed) != expected_keys:
        raise ClassificationEvidenceError(f"{field} keys are inconsistent")
    try:
        return SidePositionFacts(**parsed)
    except (TypeError, ValueError) as exc:
        raise ClassificationEvidenceError(f"{field} is invalid") from exc


def _read_classification_evidence_after_performance_replay(
    database_path: Path,
    evidence_id: str,
    *,
    book: OpeningBook,
    current_run: PersistedPerformanceRun | None,
) -> GameClassificationEvidence:
    """Read one snapshot, optionally reusing a same-call source-run replay."""

    evidence_id = require_nonempty(evidence_id, "evidence_id")
    if not _EVIDENCE_ID_RE.fullmatch(evidence_id):
        raise ClassificationEvidenceError("classification evidence_id is malformed")
    if not isinstance(book, OpeningBook):
        raise ClassificationEvidenceError(
            "read_classification_evidence requires the exact OpeningBook"
        )
    with closing(_connect(database_path, read_only=True)) as connection:
        connection.execute("BEGIN")
        _require_cell_bounds(
            connection,
            table="game_classification_evidence_sets_v1",
            columns=tuple(
                (column, MAX_CLASSIFICATION_JSON_CELL_BYTES)
                for column in (
                    "evidence_id",
                    "contract_version",
                    "source_run_id",
                    "source_engine_config_id",
                    "source_bundle_id",
                    "json_acquisition_id",
                    "pgn_acquisition_id",
                    "json_parser_version",
                    "pgn_parser_version",
                    "source_game_id",
                    "source_game_fingerprint",
                    "source_performance_digest",
                    "white_username",
                    "black_username",
                    "result",
                    "game_end_utc",
                    "json_source_retrieved_at_utc",
                    "pgn_source_retrieved_at_utc",
                    "derived_at_utc",
                    "moves_json",
                    "opening_corpus_id",
                    "position_classifier_version",
                    "opening_classifier_version",
                    "opening_classification_id",
                    "status",
                    "selected_position_id",
                    "eco",
                    "name",
                    "matched_record_ids_json",
                    "content_hash",
                )
            ),
            where="evidence_id = ?",
            parameters=(evidence_id,),
        )
        row = connection.execute(
            "SELECT * FROM game_classification_evidence_sets_v1 WHERE evidence_id = ?",
            (evidence_id,),
        ).fetchone()
        if row is None:
            raise LedgerNotFoundError("classification evidence was not found")
        _check_hash(row, "classification evidence")
        _require_snapshot_cell_bounds(
            connection,
            evidence_id=evidence_id,
            corpus_id=str(row["opening_corpus_id"]),
        )
        corpus_row = connection.execute(
            "SELECT * FROM opening_corpus_provenance_v1 WHERE corpus_id = ?",
            (str(row["opening_corpus_id"]),),
        ).fetchone()
        if corpus_row is None:
            raise ClassificationEvidenceError("classification corpus is missing")
        _check_hash(corpus_row, "opening corpus")
        position_rows = connection.execute(
            "SELECT * FROM game_position_facts_v1 WHERE evidence_id = ? "
            "ORDER BY position_index LIMIT 702",
            (evidence_id,),
        ).fetchall()
        path_rows = connection.execute(
            "SELECT * FROM opening_path_matches_v1 WHERE evidence_id = ? "
            "ORDER BY path_ordinal LIMIT 702",
            (evidence_id,),
        ).fetchall()
        record_rows = connection.execute(
            "SELECT * FROM opening_record_snapshots_v1 WHERE evidence_id = ? "
            "ORDER BY record_id LIMIT 513",
            (evidence_id,),
        ).fetchall()
        connection.rollback()
    if (
        len(position_rows) > MAX_CLASSIFICATION_POSITIONS
        or len(path_rows) > MAX_CLASSIFICATION_PATH_MATCHES
        or len(record_rows) > MAX_CLASSIFICATION_RECORD_SNAPSHOTS
    ):
        raise ClassificationEvidenceError("classification evidence exceeds a row bound")
    for item in (*position_rows, *path_rows, *record_rows):
        _check_hash(item, "classification child")
    try:
        corpus = OpeningCorpusProvenance(
            corpus_id=str(corpus_row["corpus_id"]),
            corpus_name=str(corpus_row["corpus_name"]),
            corpus_version=str(corpus_row["corpus_version"]),
            content_sha256=str(corpus_row["content_sha256"]),
            schema_version=str(corpus_row["schema_version"]),
            record_count=int(corpus_row["record_count"]),
            duplicate_row_count=int(corpus_row["duplicate_row_count"]),
        )
        moves_raw = _canonical_json(row["moves_json"], "moves_json", list)
        moves = tuple(moves_raw)
        if any(not isinstance(item, str) for item in moves):
            raise ClassificationEvidenceError("moves_json contains non-text moves")
        positions = tuple(
            PositionFacts(
                match_id=str(item["source_game_id"]),
                position_index=int(item["position_index"]),
                position_id=str(item["position_id"]),
                replay_state_id=str(item["replay_state_id"]),
                position_key=str(item["position_key"]),
                fen=str(item["fen"]),
                side_to_move=str(item["side_to_move"]),
                castling_rights=str(item["castling_rights"]),
                en_passant_square=str(item["en_passant_square"]),
                halfmove_clock=int(item["halfmove_clock"]),
                fullmove_number=int(item["fullmove_number"]),
                phase=str(item["phase"]),
                phase_rule=str(item["phase_rule"]),
                white=_side_from_json(item["white_facts_json"], "white_facts_json"),
                black=_side_from_json(item["black_facts_json"], "black_facts_json"),
            )
            for item in position_rows
        )
        paths: list[OpeningPathMatch] = []
        for expected_ordinal, item in enumerate(path_rows):
            if int(item["path_ordinal"]) != expected_ordinal:
                raise ClassificationEvidenceError(
                    "opening path ordinals are not contiguous"
                )
            record_ids_raw = _canonical_json(
                item["record_ids_json"], "record_ids_json", list
            )
            labels_raw = _canonical_json(item["labels_json"], "labels_json", list)
            paths.append(
                OpeningPathMatch(
                    game_position_index=int(item["game_position_index"]),
                    position_id=str(item["position_id"]),
                    epd=str(item["epd"]),
                    record_ids=tuple(record_ids_raw),
                    labels=tuple(tuple(label) for label in labels_raw),
                )
            )
        matched_ids_raw = _canonical_json(
            row["matched_record_ids_json"], "matched_record_ids_json", list
        )
        opening = OpeningClassification(
            classification_id=str(row["opening_classification_id"]),
            match_id=str(row["source_game_id"]),
            corpus_id=str(row["opening_corpus_id"]),
            classifier_version=str(row["opening_classifier_version"]),
            status=str(row["status"]),
            selected_game_position_index=(
                int(row["selected_game_position_index"])
                if row["selected_game_position_index"] is not None
                else None
            ),
            selected_position_id=(
                str(row["selected_position_id"])
                if row["selected_position_id"] is not None
                else None
            ),
            eco=str(row["eco"]) if row["eco"] is not None else None,
            name=str(row["name"]) if row["name"] is not None else None,
            matched_record_ids=tuple(matched_ids_raw),
            path_matches=tuple(paths),
        )
        records: list[OpeningRecord] = []
        for item in record_rows:
            uci_raw = _canonical_json(item["uci_json"], "uci_json", list)
            records.append(
                OpeningRecord(
                    record_id=str(item["record_id"]),
                    eco=str(item["eco"]),
                    name=str(item["name"]),
                    pgn=str(item["pgn"]),
                    uci=tuple(uci_raw),
                    epd=str(item["epd"]),
                    position_id=str(item["position_id"]),
                    corpus_content_sha256=str(item["corpus_content_sha256"]),
                    first_source_row=int(item["first_source_row"]),
                )
            )
        evidence = GameClassificationEvidence(
            source_run_id=str(row["source_run_id"]),
            source_engine_config_id=str(row["source_engine_config_id"]),
            source_bundle_id=str(row["source_bundle_id"]),
            json_acquisition_id=str(row["json_acquisition_id"]),
            pgn_acquisition_id=str(row["pgn_acquisition_id"]),
            json_parser_version=str(row["json_parser_version"]),
            pgn_parser_version=str(row["pgn_parser_version"]),
            source_game_id=str(row["source_game_id"]),
            source_game_fingerprint=str(row["source_game_fingerprint"]),
            source_performance_digest=str(row["source_performance_digest"]),
            white_username=str(row["white_username"]),
            black_username=str(row["black_username"]),
            result=str(row["result"]),
            game_end_utc=parse_utc_text(str(row["game_end_utc"]), "game_end_utc"),
            json_source_retrieved_at_utc=parse_utc_text(
                str(row["json_source_retrieved_at_utc"]),
                "json_source_retrieved_at_utc",
            ),
            pgn_source_retrieved_at_utc=parse_utc_text(
                str(row["pgn_source_retrieved_at_utc"]),
                "pgn_source_retrieved_at_utc",
            ),
            derived_at_utc=parse_utc_text(
                str(row["derived_at_utc"]), "derived_at_utc"
            ),
            moves=moves,
            corpus=corpus,
            positions=positions,
            opening=opening,
            matched_records=tuple(records),
        )
    except ClassificationEvidenceError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise ClassificationEvidenceError(
            "stored classification evidence is invalid"
        ) from exc
    if evidence.evidence_id != evidence_id:
        raise ClassificationEvidenceError("classification evidence_id is inconsistent")
    if (
        str(row["contract_version"]) != CLASSIFICATION_EVIDENCE_CONTRACT_VERSION
        or str(row["position_classifier_version"])
        != CHESS_POSITION_CLASSIFIER_VERSION
        or int(row["position_count"]) != len(positions)
        or int(row["move_count"]) != len(moves)
    ):
        raise ClassificationEvidenceError("classification evidence metadata differs")
    _verify_book(evidence, book)
    if current_run is None:
        current_runs = read_persisted_performance_runs(
            database_path, run_ids=(evidence.source_run_id,)
        )
        current_run = current_runs[0]
    elif (
        type(current_run) is not PersistedPerformanceRun
        or current_run.run_id != evidence.source_run_id
    ):
        raise ClassificationEvidenceError(
            "classification same-call source run differs from its lineage"
        )
    if current_run.engine.config_id != evidence.source_engine_config_id:
        raise ClassificationEvidenceError(
            "classification engine config differs from current source"
        )
    current_analysis = next(
        (
            item
            for item in current_run.games
            if item.game.source_game_id == evidence.source_game_id
        ),
        None,
    )
    if current_analysis is None:
        raise ClassificationEvidenceError(
            "classification game is absent from the current source run"
        )
    _require_source_analysis_metadata(evidence, current_analysis)
    return evidence


def read_classification_evidence(
    database_path: Path, evidence_id: str, *, book: OpeningBook
) -> GameClassificationEvidence:
    """Read one snapshot under its exact book and current strict source trust."""

    return _read_classification_evidence_after_performance_replay(
        database_path,
        evidence_id,
        book=book,
        current_run=None,
    )


def resolve_classification_evidence_ids(
    database_path: Path,
    source_run_id: str,
    source_game_ids: Iterable[str],
    *,
    book: OpeningBook,
) -> Mapping[str, str]:
    """Resolve current exact-policy classification IDs for bounded run games.

    Absence is represented by an omitted game ID. Contradictory duplicates,
    malformed rows, and foreign classifier/corpus versions fail closed. The
    returned IDs remain selectors only; callers must use
    :func:`read_classification_evidence` before making evidence claims.
    """

    if (
        not isinstance(source_run_id, str)
        or _RUN_ID_RE.fullmatch(source_run_id) is None
    ):
        raise ClassificationEvidenceError(
            "classification source run ID is malformed"
        )
    if type(book) is not OpeningBook:
        raise ClassificationEvidenceError(
            "classification resolver book is not typed"
        )
    try:
        book.__post_init__()
    except ClassificationEvidenceError:
        raise
    except (AttributeError, TypeError, ValueError) as exc:
        raise ClassificationEvidenceError(
            "classification resolver book is structurally invalid"
        ) from exc
    if isinstance(source_game_ids, (str, bytes)):
        raise ClassificationEvidenceError(
            "classification game IDs must be iterable"
        )
    try:
        requested = tuple(
            islice(iter(source_game_ids), MAX_CLASSIFICATION_RESOLUTION_GAMES + 1)
        )
    except TypeError:
        raise ClassificationEvidenceError(
            "classification game IDs must be iterable"
        ) from None
    if not requested or len(requested) > MAX_CLASSIFICATION_RESOLUTION_GAMES:
        raise ClassificationEvidenceError(
            "classification game IDs are empty or exceed their bound"
        )
    if len(set(requested)) != len(requested):
        raise ClassificationEvidenceError("classification game IDs repeat")
    for source_game_id in requested:
        if (
            not isinstance(source_game_id, str)
            or not source_game_id
            or len(source_game_id.encode("utf-8")) > 512
            or "\x00" in source_game_id
            or any(character in "\r\n" for character in source_game_id)
        ):
            raise ClassificationEvidenceError(
                "classification source game ID is malformed"
            )

    placeholders = ", ".join("?" for _ in requested)
    parameters = (
        source_run_id,
        book.corpus_id,
        CHESS_POSITION_CLASSIFIER_VERSION,
        OPENING_CLASSIFIER_VERSION,
        *requested,
    )
    try:
        with closing(_connect(database_path, read_only=True)) as connection:
            rows = connection.execute(
                "SELECT source_game_id, "
                "substr(evidence_id, 1, 513) AS evidence_id, "
                "length(CAST(evidence_id AS BLOB)) AS evidence_id_byte_count "
                "FROM game_classification_evidence_sets_v1 "
                "WHERE source_run_id = ? AND opening_corpus_id = ? "
                "AND position_classifier_version = ? "
                "AND opening_classifier_version = ? "
                f"AND source_game_id IN ({placeholders}) "
                "ORDER BY source_game_id, evidence_id LIMIT ?",
                (*parameters, len(requested) + 1),
            ).fetchall()
    except sqlite3.Error as exc:
        raise ClassificationEvidenceError(
            "classification ID resolution failed"
        ) from exc
    if len(rows) > len(requested):
        raise ClassificationEvidenceError(
            "classification ID resolution exceeds its game bound"
        )
    resolved: dict[str, str] = {}
    for row in rows:
        try:
            source_game_id = str(row["source_game_id"])
            evidence_id = str(row["evidence_id"])
            evidence_id_byte_count = int(row["evidence_id_byte_count"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ClassificationEvidenceError(
                "classification ID resolution row is malformed"
            ) from exc
        if (
            source_game_id not in requested
            or source_game_id in resolved
            or evidence_id_byte_count != len(evidence_id.encode("utf-8"))
            or evidence_id_byte_count > 512
            or _EVIDENCE_ID_RE.fullmatch(evidence_id) is None
        ):
            raise ClassificationEvidenceError(
                "classification ID resolution is contradictory"
            )
        resolved[source_game_id] = evidence_id
    return MappingProxyType(dict(sorted(resolved.items())))


__all__ = [
    "CLASSIFICATION_EVIDENCE_CONTRACT_VERSION",
    "CLASSIFICATION_EVIDENCE_INSERT_GUARD_MIGRATION_ID",
    "CLASSIFICATION_EVIDENCE_MIGRATION_ID",
    "MAX_CLASSIFICATION_RESOLUTION_GAMES",
    "ClassificationEvidenceError",
    "ClassificationEvidenceStore",
    "GameClassificationEvidence",
    "OpeningCorpusProvenance",
    "derive_game_classification_evidence",
    "read_classification_evidence",
    "resolve_classification_evidence_ids",
]
