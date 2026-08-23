"""Strict, serial Chess.com PubAPI archive acquisition and normalization."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from email.message import Message
from email.utils import parsedate_to_datetime
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import tempfile
from threading import Lock
import time
from types import MappingProxyType
from typing import Callable, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

from probability_lab import __version__
from probability_lab.acquisition import AcquisitionStore, SourceAcquisition
from probability_lab.canonical import semantic_id
from probability_lab.domain import DomainValidationError, require_nonempty, require_utc, utc_text
from probability_lab.ledger import LedgerConflictError


CHESSCOM_API_ORIGIN = "https://api.chess.com"
CHESSCOM_ARCHIVE_INDEX_PARSER_VERSION = "chesscom-archive-index-v1"
CHESSCOM_MONTH_JSON_PARSER_VERSION = "chesscom-month-json-v1"
CHESSCOM_MONTH_PGN_PARSER_VERSION = "chesscom-month-pgn-v1"
CHESSCOM_CLASSIFIER_VERSION = "chesscom-pubapi-response-v1"
CHESSCOM_BUNDLE_ASSESSOR_VERSION = "chesscom-json-pgn-pair-v1"
CHESSCOM_STRICT_BUNDLE_ASSESSOR_VERSION = "chesscom-json-pgn-pair-v2"
CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION = (
    "chesscom-standard-normalized-mainline-pair-v1"
)
CHESSCOM_JSON_CONTENT_TYPES = frozenset({"application/json", "application/ld+json"})
CHESSCOM_PGN_CONTENT_TYPES = frozenset(
    {"application/x-chess-pgn", "application/vnd.chess-pgn"}
)
MAX_RESPONSE_BYTES = 64 * 1024 * 1024
MAX_ARCHIVE_MONTHS = 2_000
MAX_MONTH_GAMES = 100_000
MAX_PGN_GAME_BYTES = 2 * 1024 * 1024
MAX_JSON_NESTING = 64
MAX_RETRY_SECONDS = 60.0
MAX_ATTEMPTS = 2

_MIGRATION_ID = "2026-08-15-chesscom-archives-v1"
_TRUST_V2_MIGRATION_ID = "2026-08-15-chesscom-paired-trust-v2"
_BUNDLE_SCOPE_MIGRATION_ID = "2026-08-15-chesscom-parser-scoped-bundles-v2"
_STRICT_BUNDLE_MIGRATION_ID = "2026-08-15-chesscom-standard-mainline-trust-v3"
_USERNAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,50}$")
_GAME_PATH_RE = re.compile(r"^/game/(?:live|daily)/[0-9]+$")
_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_CONTENT_HASH_RE = re.compile(r"^[0-9a-f]{64}$")
_PGN_TAG_RE = re.compile(r'^\[([A-Za-z0-9_]+)\s+"((?:\\.|[^"\\])*)"\]\s*$')
_PGN_START_RE = re.compile(r"(?m)^\[Event\s+")
_PGN_NAG_RE = re.compile(r"^\$[0-9]+$")
_PGN_RESULT_TOKENS = frozenset({"1-0", "0-1", "1/2-1/2", "*"})
_RESULT_CODES = frozenset(
    {
        "win",
        "checkmated",
        "agreed",
        "repetition",
        "timeout",
        "resigned",
        "stalemate",
        "lose",
        "insufficient",
        "50move",
        "abandoned",
        "kingofthehill",
        "threecheck",
        "timevsinsufficient",
        "bughousepartnerlose",
    }
)
_LOSS_RESULT_CODES = frozenset(
    {
        "checkmated",
        "timeout",
        "resigned",
        "lose",
        "abandoned",
        "kingofthehill",
        "threecheck",
        "bughousepartnerlose",
    }
)
_DRAW_RESULT_CODES = frozenset(
    {
        "agreed",
        "repetition",
        "stalemate",
        "insufficient",
        "50move",
        "timevsinsufficient",
    }
)
_RULES = frozenset(
    {"chess", "chess960", "bughouse", "kingofthehill", "threecheck", "crazyhouse"}
)
_TIME_CLASSES = frozenset({"daily", "rapid", "blitz", "bullet"})


_MIGRATION = """
CREATE TABLE chesscom_parsed_acquisitions (
    acquisition_id TEXT NOT NULL REFERENCES source_acquisitions(acquisition_id),
    parser_version TEXT NOT NULL,
    response_kind TEXT NOT NULL CHECK (
        response_kind IN ('archive_index_json', 'month_json', 'month_pgn')
    ),
    username TEXT NOT NULL,
    year INTEGER,
    month INTEGER,
    item_count INTEGER NOT NULL CHECK (item_count >= 0),
    parsed_at_utc TEXT NOT NULL,
    PRIMARY KEY(acquisition_id, parser_version)
) STRICT;

CREATE TABLE chesscom_archive_months (
    acquisition_id TEXT NOT NULL,
    parser_version TEXT NOT NULL,
    username TEXT NOT NULL,
    year INTEGER NOT NULL,
    month INTEGER NOT NULL,
    canonical_month_url TEXT NOT NULL,
    PRIMARY KEY(acquisition_id, parser_version, year, month),
    FOREIGN KEY(acquisition_id, parser_version)
        REFERENCES chesscom_parsed_acquisitions(acquisition_id, parser_version)
) STRICT;

CREATE TABLE chesscom_month_json_games (
    acquisition_id TEXT NOT NULL,
    parser_version TEXT NOT NULL,
    source_game_id TEXT NOT NULL,
    username TEXT NOT NULL,
    year INTEGER NOT NULL,
    month INTEGER NOT NULL,
    canonical_game_url TEXT NOT NULL,
    source_uuid TEXT,
    end_time_utc TEXT NOT NULL,
    rated INTEGER NOT NULL CHECK (rated IN (0, 1)),
    rules TEXT NOT NULL,
    time_class TEXT NOT NULL,
    time_control TEXT NOT NULL,
    white_username TEXT NOT NULL,
    white_rating INTEGER NOT NULL,
    white_result TEXT NOT NULL,
    black_username TEXT NOT NULL,
    black_rating INTEGER NOT NULL,
    black_result TEXT NOT NULL,
    pgn_text TEXT NOT NULL,
    moves_text TEXT NOT NULL,
    normalized_hash TEXT NOT NULL,
    PRIMARY KEY(acquisition_id, parser_version, source_game_id),
    FOREIGN KEY(acquisition_id, parser_version)
        REFERENCES chesscom_parsed_acquisitions(acquisition_id, parser_version)
) STRICT;

CREATE TABLE chesscom_month_pgn_games (
    acquisition_id TEXT NOT NULL,
    parser_version TEXT NOT NULL,
    source_game_id TEXT NOT NULL,
    username TEXT NOT NULL,
    year INTEGER NOT NULL,
    month INTEGER NOT NULL,
    canonical_game_url TEXT NOT NULL,
    pgn_text TEXT NOT NULL,
    moves_text TEXT NOT NULL,
    normalized_hash TEXT NOT NULL,
    PRIMARY KEY(acquisition_id, parser_version, source_game_id),
    FOREIGN KEY(acquisition_id, parser_version)
        REFERENCES chesscom_parsed_acquisitions(acquisition_id, parser_version)
) STRICT;

CREATE INDEX chesscom_json_game_history
ON chesscom_month_json_games(source_game_id, acquisition_id);
CREATE INDEX chesscom_pgn_game_history
ON chesscom_month_pgn_games(source_game_id, acquisition_id);

CREATE TRIGGER chesscom_parsed_requires_validated
BEFORE INSERT ON chesscom_parsed_acquisitions
WHEN NOT EXISTS (
    SELECT 1 FROM source_acquisition_assessments
    WHERE acquisition_id = NEW.acquisition_id AND disposition = 'validated'
) OR EXISTS (
    SELECT 1 FROM source_acquisition_assessments
    WHERE acquisition_id = NEW.acquisition_id AND disposition = 'blocked'
)
BEGIN SELECT RAISE(ABORT, 'Chess.com normalization requires validated acquisition'); END;

CREATE TRIGGER chesscom_parsed_append_only_update
BEFORE UPDATE ON chesscom_parsed_acquisitions
BEGIN SELECT RAISE(ABORT, 'chesscom_parsed_acquisitions is append-only'); END;
CREATE TRIGGER chesscom_parsed_append_only_delete
BEFORE DELETE ON chesscom_parsed_acquisitions
BEGIN SELECT RAISE(ABORT, 'chesscom_parsed_acquisitions is append-only'); END;
CREATE TRIGGER chesscom_months_append_only_update
BEFORE UPDATE ON chesscom_archive_months
BEGIN SELECT RAISE(ABORT, 'chesscom_archive_months is append-only'); END;
CREATE TRIGGER chesscom_months_append_only_delete
BEFORE DELETE ON chesscom_archive_months
BEGIN SELECT RAISE(ABORT, 'chesscom_archive_months is append-only'); END;
CREATE TRIGGER chesscom_json_games_append_only_update
BEFORE UPDATE ON chesscom_month_json_games
BEGIN SELECT RAISE(ABORT, 'chesscom_month_json_games is append-only'); END;
CREATE TRIGGER chesscom_json_games_append_only_delete
BEFORE DELETE ON chesscom_month_json_games
BEGIN SELECT RAISE(ABORT, 'chesscom_month_json_games is append-only'); END;
CREATE TRIGGER chesscom_pgn_games_append_only_update
BEFORE UPDATE ON chesscom_month_pgn_games
BEGIN SELECT RAISE(ABORT, 'chesscom_month_pgn_games is append-only'); END;
CREATE TRIGGER chesscom_pgn_games_append_only_delete
BEFORE DELETE ON chesscom_month_pgn_games
BEGIN SELECT RAISE(ABORT, 'chesscom_month_pgn_games is append-only'); END;
"""


_TRUST_V2_MIGRATION = """
CREATE TABLE chesscom_parsed_observations_v2 (
    acquisition_id TEXT NOT NULL REFERENCES source_observations_v2(acquisition_id),
    parser_version TEXT NOT NULL,
    response_kind TEXT NOT NULL CHECK (
        response_kind IN ('archive_index_json', 'month_json', 'month_pgn')
    ),
    username TEXT NOT NULL,
    year INTEGER,
    month INTEGER,
    item_count INTEGER NOT NULL CHECK (item_count >= 0),
    parsed_at_utc TEXT NOT NULL,
    PRIMARY KEY(acquisition_id, parser_version)
) STRICT;

CREATE TABLE chesscom_archive_months_v2 (
    acquisition_id TEXT NOT NULL,
    parser_version TEXT NOT NULL,
    username TEXT NOT NULL,
    year INTEGER NOT NULL,
    month INTEGER NOT NULL,
    canonical_month_url TEXT NOT NULL,
    PRIMARY KEY(acquisition_id, parser_version, year, month),
    FOREIGN KEY(acquisition_id, parser_version)
        REFERENCES chesscom_parsed_observations_v2(acquisition_id, parser_version)
) STRICT;

CREATE TABLE chesscom_month_json_games_v2 (
    acquisition_id TEXT NOT NULL,
    parser_version TEXT NOT NULL,
    source_game_id TEXT NOT NULL,
    username TEXT NOT NULL,
    year INTEGER NOT NULL,
    month INTEGER NOT NULL,
    canonical_game_url TEXT NOT NULL,
    source_uuid TEXT,
    end_time_utc TEXT NOT NULL,
    rated INTEGER NOT NULL CHECK (rated IN (0, 1)),
    rules TEXT NOT NULL,
    time_class TEXT NOT NULL,
    time_control TEXT NOT NULL,
    white_username TEXT NOT NULL,
    white_rating INTEGER NOT NULL,
    white_result TEXT NOT NULL,
    black_username TEXT NOT NULL,
    black_rating INTEGER NOT NULL,
    black_result TEXT NOT NULL,
    pgn_result TEXT NOT NULL CHECK (pgn_result IN ('1-0', '0-1', '1/2-1/2')),
    pgn_text TEXT NOT NULL,
    moves_text TEXT NOT NULL,
    normalized_hash TEXT NOT NULL,
    PRIMARY KEY(acquisition_id, parser_version, source_game_id),
    FOREIGN KEY(acquisition_id, parser_version)
        REFERENCES chesscom_parsed_observations_v2(acquisition_id, parser_version)
) STRICT;

CREATE TABLE chesscom_month_pgn_games_v2 (
    acquisition_id TEXT NOT NULL,
    parser_version TEXT NOT NULL,
    source_game_id TEXT NOT NULL,
    username TEXT NOT NULL,
    year INTEGER NOT NULL,
    month INTEGER NOT NULL,
    canonical_game_url TEXT NOT NULL,
    white_username TEXT NOT NULL,
    black_username TEXT NOT NULL,
    pgn_result TEXT NOT NULL CHECK (pgn_result IN ('1-0', '0-1', '1/2-1/2')),
    pgn_text TEXT NOT NULL,
    moves_text TEXT NOT NULL,
    normalized_hash TEXT NOT NULL,
    PRIMARY KEY(acquisition_id, parser_version, source_game_id),
    FOREIGN KEY(acquisition_id, parser_version)
        REFERENCES chesscom_parsed_observations_v2(acquisition_id, parser_version)
) STRICT;

CREATE TABLE chesscom_month_bundles_v1 (
    bundle_id TEXT PRIMARY KEY,
    username TEXT NOT NULL,
    year INTEGER NOT NULL,
    month INTEGER NOT NULL,
    json_acquisition_id TEXT NOT NULL REFERENCES source_observations_v2(acquisition_id),
    pgn_acquisition_id TEXT NOT NULL REFERENCES source_observations_v2(acquisition_id),
    json_parser_version TEXT NOT NULL,
    pgn_parser_version TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    UNIQUE(json_acquisition_id, pgn_acquisition_id),
    CHECK(json_acquisition_id <> pgn_acquisition_id)
) STRICT;

CREATE TABLE chesscom_month_bundle_assessments_v1 (
    id INTEGER PRIMARY KEY,
    bundle_id TEXT NOT NULL REFERENCES chesscom_month_bundles_v1(bundle_id),
    disposition TEXT NOT NULL CHECK (
        disposition IN ('candidate', 'validated', 'divergent')
    ),
    reason_code TEXT NOT NULL,
    assessor_version TEXT NOT NULL,
    detail TEXT NOT NULL,
    assessed_at_utc TEXT NOT NULL,
    UNIQUE(bundle_id, disposition, reason_code, assessor_version)
) STRICT;

CREATE INDEX chesscom_json_game_history_v2
ON chesscom_month_json_games_v2(source_game_id, acquisition_id);
CREATE INDEX chesscom_pgn_game_history_v2
ON chesscom_month_pgn_games_v2(source_game_id, acquisition_id);
CREATE INDEX chesscom_bundle_pgn_lookup_v1
ON chesscom_month_bundles_v1(pgn_acquisition_id, bundle_id);

CREATE TRIGGER chesscom_parsed_observation_v2_requires_validated
BEFORE INSERT ON chesscom_parsed_observations_v2
WHEN NOT EXISTS (
    SELECT 1 FROM source_observation_assessments_v2
    WHERE acquisition_id = NEW.acquisition_id AND disposition = 'validated'
) OR EXISTS (
    SELECT 1 FROM source_observation_assessments_v2
    WHERE acquisition_id = NEW.acquisition_id AND disposition = 'blocked'
)
BEGIN SELECT RAISE(ABORT, 'Chess.com v2 normalization requires validated observation'); END;

CREATE TRIGGER chesscom_bundle_v1_requires_matching_members
BEFORE INSERT ON chesscom_month_bundles_v1
WHEN NOT EXISTS (
    SELECT 1 FROM chesscom_parsed_observations_v2
    WHERE acquisition_id = NEW.json_acquisition_id
      AND parser_version = NEW.json_parser_version
      AND response_kind = 'month_json'
      AND username = NEW.username AND year = NEW.year AND month = NEW.month
) OR NOT EXISTS (
    SELECT 1 FROM chesscom_parsed_observations_v2
    WHERE acquisition_id = NEW.pgn_acquisition_id
      AND parser_version = NEW.pgn_parser_version
      AND response_kind = 'month_pgn'
      AND username = NEW.username AND year = NEW.year AND month = NEW.month
)
BEGIN SELECT RAISE(ABORT, 'Chess.com bundle requires matching parsed members'); END;

CREATE TRIGGER chesscom_bundle_v1_terminal_requires_candidate
BEFORE INSERT ON chesscom_month_bundle_assessments_v1
WHEN NEW.disposition IN ('validated', 'divergent') AND NOT EXISTS (
    SELECT 1 FROM chesscom_month_bundle_assessments_v1
    WHERE bundle_id = NEW.bundle_id AND disposition = 'candidate'
)
BEGIN SELECT RAISE(ABORT, 'Chess.com bundle terminal assessment requires candidate'); END;

CREATE TRIGGER chesscom_bundle_v1_validated_requires_contract_agreement
BEFORE INSERT ON chesscom_month_bundle_assessments_v1
WHEN NEW.disposition = 'validated' AND (
    EXISTS (
        SELECT source_game_id
        FROM chesscom_month_json_games_v2
        WHERE acquisition_id = (
            SELECT json_acquisition_id FROM chesscom_month_bundles_v1
            WHERE bundle_id = NEW.bundle_id
        )
          AND parser_version = (
            SELECT json_parser_version FROM chesscom_month_bundles_v1
            WHERE bundle_id = NEW.bundle_id
          )
        EXCEPT
        SELECT source_game_id
        FROM chesscom_month_pgn_games_v2
        WHERE acquisition_id = (
            SELECT pgn_acquisition_id FROM chesscom_month_bundles_v1
            WHERE bundle_id = NEW.bundle_id
        )
          AND parser_version = (
            SELECT pgn_parser_version FROM chesscom_month_bundles_v1
            WHERE bundle_id = NEW.bundle_id
          )
    ) OR EXISTS (
        SELECT source_game_id
        FROM chesscom_month_pgn_games_v2
        WHERE acquisition_id = (
            SELECT pgn_acquisition_id FROM chesscom_month_bundles_v1
            WHERE bundle_id = NEW.bundle_id
        )
          AND parser_version = (
            SELECT pgn_parser_version FROM chesscom_month_bundles_v1
            WHERE bundle_id = NEW.bundle_id
          )
        EXCEPT
        SELECT source_game_id
        FROM chesscom_month_json_games_v2
        WHERE acquisition_id = (
            SELECT json_acquisition_id FROM chesscom_month_bundles_v1
            WHERE bundle_id = NEW.bundle_id
        )
          AND parser_version = (
            SELECT json_parser_version FROM chesscom_month_bundles_v1
            WHERE bundle_id = NEW.bundle_id
          )
    ) OR EXISTS (
        SELECT 1
        FROM chesscom_month_json_games_v2 AS j
        JOIN chesscom_month_pgn_games_v2 AS p USING(source_game_id)
        WHERE j.acquisition_id = (
            SELECT json_acquisition_id FROM chesscom_month_bundles_v1
            WHERE bundle_id = NEW.bundle_id
        )
          AND p.acquisition_id = (
            SELECT pgn_acquisition_id FROM chesscom_month_bundles_v1
            WHERE bundle_id = NEW.bundle_id
        )
          AND j.parser_version = (
            SELECT json_parser_version FROM chesscom_month_bundles_v1
            WHERE bundle_id = NEW.bundle_id
          )
          AND p.parser_version = (
            SELECT pgn_parser_version FROM chesscom_month_bundles_v1
            WHERE bundle_id = NEW.bundle_id
          )
          AND (
              j.canonical_game_url <> p.canonical_game_url
              OR lower(j.white_username) <> lower(p.white_username)
              OR lower(j.black_username) <> lower(p.black_username)
              OR j.pgn_result <> p.pgn_result
          )
    )
)
BEGIN SELECT RAISE(ABORT, 'Chess.com validated bundle requires contract agreement'); END;

CREATE TRIGGER chesscom_bundle_v1_trust_conflict
BEFORE INSERT ON chesscom_month_bundle_assessments_v1
WHEN (
    NEW.disposition = 'validated' AND EXISTS (
        SELECT 1 FROM chesscom_month_bundle_assessments_v1
        WHERE bundle_id = NEW.bundle_id AND disposition = 'divergent'
    )
) OR (
    NEW.disposition = 'divergent' AND EXISTS (
        SELECT 1 FROM chesscom_month_bundle_assessments_v1
        WHERE bundle_id = NEW.bundle_id AND disposition = 'validated'
    )
)
BEGIN SELECT RAISE(ABORT, 'Chess.com bundle trust state conflicts'); END;

CREATE TRIGGER chesscom_parsed_observations_v2_append_only_update
BEFORE UPDATE ON chesscom_parsed_observations_v2
BEGIN SELECT RAISE(ABORT, 'chesscom_parsed_observations_v2 is append-only'); END;
CREATE TRIGGER chesscom_parsed_observations_v2_append_only_delete
BEFORE DELETE ON chesscom_parsed_observations_v2
BEGIN SELECT RAISE(ABORT, 'chesscom_parsed_observations_v2 is append-only'); END;
CREATE TRIGGER chesscom_archive_months_v2_append_only_update
BEFORE UPDATE ON chesscom_archive_months_v2
BEGIN SELECT RAISE(ABORT, 'chesscom_archive_months_v2 is append-only'); END;
CREATE TRIGGER chesscom_archive_months_v2_append_only_delete
BEFORE DELETE ON chesscom_archive_months_v2
BEGIN SELECT RAISE(ABORT, 'chesscom_archive_months_v2 is append-only'); END;
CREATE TRIGGER chesscom_json_games_v2_append_only_update
BEFORE UPDATE ON chesscom_month_json_games_v2
BEGIN SELECT RAISE(ABORT, 'chesscom_month_json_games_v2 is append-only'); END;
CREATE TRIGGER chesscom_json_games_v2_append_only_delete
BEFORE DELETE ON chesscom_month_json_games_v2
BEGIN SELECT RAISE(ABORT, 'chesscom_month_json_games_v2 is append-only'); END;
CREATE TRIGGER chesscom_pgn_games_v2_append_only_update
BEFORE UPDATE ON chesscom_month_pgn_games_v2
BEGIN SELECT RAISE(ABORT, 'chesscom_month_pgn_games_v2 is append-only'); END;
CREATE TRIGGER chesscom_pgn_games_v2_append_only_delete
BEFORE DELETE ON chesscom_month_pgn_games_v2
BEGIN SELECT RAISE(ABORT, 'chesscom_month_pgn_games_v2 is append-only'); END;
CREATE TRIGGER chesscom_bundles_v1_append_only_update
BEFORE UPDATE ON chesscom_month_bundles_v1
BEGIN SELECT RAISE(ABORT, 'chesscom_month_bundles_v1 is append-only'); END;
CREATE TRIGGER chesscom_bundles_v1_append_only_delete
BEFORE DELETE ON chesscom_month_bundles_v1
BEGIN SELECT RAISE(ABORT, 'chesscom_month_bundles_v1 is append-only'); END;
CREATE TRIGGER chesscom_bundle_assessments_v1_append_only_update
BEFORE UPDATE ON chesscom_month_bundle_assessments_v1
BEGIN SELECT RAISE(ABORT, 'chesscom_month_bundle_assessments_v1 is append-only'); END;
CREATE TRIGGER chesscom_bundle_assessments_v1_append_only_delete
BEFORE DELETE ON chesscom_month_bundle_assessments_v1
BEGIN SELECT RAISE(ABORT, 'chesscom_month_bundle_assessments_v1 is append-only'); END;
"""


_BUNDLE_SCOPE_MIGRATION = """
CREATE TABLE chesscom_month_bundles_v2 (
    bundle_id TEXT PRIMARY KEY,
    username TEXT NOT NULL,
    year INTEGER NOT NULL,
    month INTEGER NOT NULL,
    json_acquisition_id TEXT NOT NULL REFERENCES source_observations_v2(acquisition_id),
    pgn_acquisition_id TEXT NOT NULL REFERENCES source_observations_v2(acquisition_id),
    json_parser_version TEXT NOT NULL,
    pgn_parser_version TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    UNIQUE(
        json_acquisition_id, pgn_acquisition_id,
        json_parser_version, pgn_parser_version
    ),
    CHECK(json_acquisition_id <> pgn_acquisition_id)
) STRICT;

CREATE TABLE chesscom_month_bundle_assessments_v2 (
    id INTEGER PRIMARY KEY,
    bundle_id TEXT NOT NULL REFERENCES chesscom_month_bundles_v2(bundle_id),
    disposition TEXT NOT NULL CHECK (
        disposition IN ('candidate', 'validated', 'divergent')
    ),
    reason_code TEXT NOT NULL,
    assessor_version TEXT NOT NULL,
    detail TEXT NOT NULL,
    assessed_at_utc TEXT NOT NULL,
    UNIQUE(bundle_id, disposition, reason_code, assessor_version)
) STRICT;

INSERT INTO chesscom_month_bundles_v2(
    bundle_id, username, year, month, json_acquisition_id,
    pgn_acquisition_id, json_parser_version, pgn_parser_version,
    created_at_utc
)
SELECT bundle_id, username, year, month, json_acquisition_id,
       pgn_acquisition_id, json_parser_version, pgn_parser_version,
       created_at_utc
FROM chesscom_month_bundles_v1;

INSERT INTO chesscom_month_bundle_assessments_v2(
    bundle_id, disposition, reason_code, assessor_version, detail,
    assessed_at_utc
)
SELECT bundle_id, disposition, reason_code, assessor_version, detail,
       assessed_at_utc
FROM chesscom_month_bundle_assessments_v1
ORDER BY id;

CREATE INDEX chesscom_bundle_pgn_lookup_v2
ON chesscom_month_bundles_v2(
    pgn_acquisition_id, pgn_parser_version, bundle_id
);
CREATE INDEX chesscom_bundle_json_lookup_v2
ON chesscom_month_bundles_v2(
    json_acquisition_id, json_parser_version, bundle_id
);

CREATE TRIGGER chesscom_bundle_v2_requires_matching_members
BEFORE INSERT ON chesscom_month_bundles_v2
WHEN NOT EXISTS (
    SELECT 1 FROM chesscom_parsed_observations_v2
    WHERE acquisition_id = NEW.json_acquisition_id
      AND parser_version = NEW.json_parser_version
      AND response_kind = 'month_json'
      AND username = NEW.username AND year = NEW.year AND month = NEW.month
) OR NOT EXISTS (
    SELECT 1 FROM chesscom_parsed_observations_v2
    WHERE acquisition_id = NEW.pgn_acquisition_id
      AND parser_version = NEW.pgn_parser_version
      AND response_kind = 'month_pgn'
      AND username = NEW.username AND year = NEW.year AND month = NEW.month
)
BEGIN SELECT RAISE(ABORT, 'Chess.com bundle requires matching parsed members'); END;

CREATE TRIGGER chesscom_bundle_v2_terminal_requires_candidate
BEFORE INSERT ON chesscom_month_bundle_assessments_v2
WHEN NEW.disposition IN ('validated', 'divergent') AND NOT EXISTS (
    SELECT 1 FROM chesscom_month_bundle_assessments_v2
    WHERE bundle_id = NEW.bundle_id AND disposition = 'candidate'
)
BEGIN SELECT RAISE(ABORT, 'Chess.com bundle terminal assessment requires candidate'); END;

CREATE TRIGGER chesscom_bundle_v2_validated_requires_contract_agreement
BEFORE INSERT ON chesscom_month_bundle_assessments_v2
WHEN NEW.disposition = 'validated' AND (
    EXISTS (
        SELECT source_game_id
        FROM chesscom_month_json_games_v2
        WHERE acquisition_id = (
            SELECT json_acquisition_id FROM chesscom_month_bundles_v2
            WHERE bundle_id = NEW.bundle_id
        )
          AND parser_version = (
            SELECT json_parser_version FROM chesscom_month_bundles_v2
            WHERE bundle_id = NEW.bundle_id
          )
        EXCEPT
        SELECT source_game_id
        FROM chesscom_month_pgn_games_v2
        WHERE acquisition_id = (
            SELECT pgn_acquisition_id FROM chesscom_month_bundles_v2
            WHERE bundle_id = NEW.bundle_id
        )
          AND parser_version = (
            SELECT pgn_parser_version FROM chesscom_month_bundles_v2
            WHERE bundle_id = NEW.bundle_id
          )
    ) OR EXISTS (
        SELECT source_game_id
        FROM chesscom_month_pgn_games_v2
        WHERE acquisition_id = (
            SELECT pgn_acquisition_id FROM chesscom_month_bundles_v2
            WHERE bundle_id = NEW.bundle_id
        )
          AND parser_version = (
            SELECT pgn_parser_version FROM chesscom_month_bundles_v2
            WHERE bundle_id = NEW.bundle_id
          )
        EXCEPT
        SELECT source_game_id
        FROM chesscom_month_json_games_v2
        WHERE acquisition_id = (
            SELECT json_acquisition_id FROM chesscom_month_bundles_v2
            WHERE bundle_id = NEW.bundle_id
        )
          AND parser_version = (
            SELECT json_parser_version FROM chesscom_month_bundles_v2
            WHERE bundle_id = NEW.bundle_id
          )
    ) OR EXISTS (
        SELECT 1
        FROM chesscom_month_json_games_v2 AS j
        JOIN chesscom_month_pgn_games_v2 AS p USING(source_game_id)
        WHERE j.acquisition_id = (
            SELECT json_acquisition_id FROM chesscom_month_bundles_v2
            WHERE bundle_id = NEW.bundle_id
        )
          AND p.acquisition_id = (
            SELECT pgn_acquisition_id FROM chesscom_month_bundles_v2
            WHERE bundle_id = NEW.bundle_id
        )
          AND j.parser_version = (
            SELECT json_parser_version FROM chesscom_month_bundles_v2
            WHERE bundle_id = NEW.bundle_id
          )
          AND p.parser_version = (
            SELECT pgn_parser_version FROM chesscom_month_bundles_v2
            WHERE bundle_id = NEW.bundle_id
          )
          AND (
              j.canonical_game_url <> p.canonical_game_url
              OR lower(j.white_username) <> lower(p.white_username)
              OR lower(j.black_username) <> lower(p.black_username)
              OR j.pgn_result <> p.pgn_result
          )
    )
)
BEGIN SELECT RAISE(ABORT, 'Chess.com validated bundle requires contract agreement'); END;

CREATE TRIGGER chesscom_bundle_v2_trust_conflict
BEFORE INSERT ON chesscom_month_bundle_assessments_v2
WHEN (
    NEW.disposition = 'validated' AND EXISTS (
        SELECT 1 FROM chesscom_month_bundle_assessments_v2
        WHERE bundle_id = NEW.bundle_id AND disposition = 'divergent'
    )
) OR (
    NEW.disposition = 'divergent' AND EXISTS (
        SELECT 1 FROM chesscom_month_bundle_assessments_v2
        WHERE bundle_id = NEW.bundle_id AND disposition = 'validated'
    )
)
BEGIN SELECT RAISE(ABORT, 'Chess.com bundle trust state conflicts'); END;

CREATE TRIGGER chesscom_bundles_v2_append_only_update
BEFORE UPDATE ON chesscom_month_bundles_v2
BEGIN SELECT RAISE(ABORT, 'chesscom_month_bundles_v2 is append-only'); END;
CREATE TRIGGER chesscom_bundles_v2_append_only_delete
BEFORE DELETE ON chesscom_month_bundles_v2
BEGIN SELECT RAISE(ABORT, 'chesscom_month_bundles_v2 is append-only'); END;
CREATE TRIGGER chesscom_bundle_assessments_v2_append_only_update
BEFORE UPDATE ON chesscom_month_bundle_assessments_v2
BEGIN SELECT RAISE(ABORT, 'chesscom_month_bundle_assessments_v2 is append-only'); END;
CREATE TRIGGER chesscom_bundle_assessments_v2_append_only_delete
BEFORE DELETE ON chesscom_month_bundle_assessments_v2
BEGIN SELECT RAISE(ABORT, 'chesscom_month_bundle_assessments_v2 is append-only'); END;
"""


_STRICT_BUNDLE_MIGRATION = """
CREATE TABLE chesscom_month_bundles_v3 (
    bundle_id TEXT PRIMARY KEY,
    username TEXT NOT NULL,
    year INTEGER NOT NULL,
    month INTEGER NOT NULL,
    json_acquisition_id TEXT NOT NULL REFERENCES source_observations_v2(acquisition_id),
    pgn_acquisition_id TEXT NOT NULL REFERENCES source_observations_v2(acquisition_id),
    json_parser_version TEXT NOT NULL,
    pgn_parser_version TEXT NOT NULL,
    trust_contract_version TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    UNIQUE(
        json_acquisition_id, pgn_acquisition_id,
        json_parser_version, pgn_parser_version, trust_contract_version
    ),
    CHECK(json_acquisition_id <> pgn_acquisition_id)
) STRICT;

CREATE TABLE chesscom_month_bundle_games_v3 (
    bundle_id TEXT NOT NULL REFERENCES chesscom_month_bundles_v3(bundle_id),
    source_game_id TEXT NOT NULL,
    json_mainline_hash TEXT NOT NULL CHECK (
        length(json_mainline_hash) = 64
        AND json_mainline_hash NOT GLOB '*[^0-9a-f]*'
    ),
    pgn_mainline_hash TEXT NOT NULL CHECK (
        length(pgn_mainline_hash) = 64
        AND pgn_mainline_hash NOT GLOB '*[^0-9a-f]*'
    ),
    json_rules TEXT NOT NULL,
    json_variant_semantics TEXT NOT NULL CHECK (
        json_variant_semantics IN (
            'standard_default', 'standard_declared', 'nonstandard'
        )
    ),
    pgn_variant_semantics TEXT NOT NULL CHECK (
        pgn_variant_semantics IN (
            'standard_default', 'standard_declared', 'nonstandard'
        )
    ),
    PRIMARY KEY(bundle_id, source_game_id)
) STRICT;

CREATE TABLE chesscom_month_bundle_assessments_v3 (
    id INTEGER PRIMARY KEY,
    bundle_id TEXT NOT NULL REFERENCES chesscom_month_bundles_v3(bundle_id),
    disposition TEXT NOT NULL CHECK (
        disposition IN ('candidate', 'validated', 'divergent')
    ),
    reason_code TEXT NOT NULL,
    assessor_version TEXT NOT NULL,
    detail TEXT NOT NULL,
    assessed_at_utc TEXT NOT NULL,
    UNIQUE(bundle_id, disposition, reason_code, assessor_version)
) STRICT;

CREATE INDEX chesscom_bundle_pgn_lookup_v3
ON chesscom_month_bundles_v3(
    pgn_acquisition_id, pgn_parser_version, trust_contract_version, bundle_id
);
CREATE INDEX chesscom_bundle_json_lookup_v3
ON chesscom_month_bundles_v3(
    json_acquisition_id, json_parser_version, trust_contract_version, bundle_id
);

CREATE TRIGGER chesscom_bundle_v3_requires_matching_members
BEFORE INSERT ON chesscom_month_bundles_v3
WHEN NOT EXISTS (
    SELECT 1 FROM chesscom_parsed_observations_v2
    WHERE acquisition_id = NEW.json_acquisition_id
      AND parser_version = NEW.json_parser_version
      AND response_kind = 'month_json'
      AND username = NEW.username AND year = NEW.year AND month = NEW.month
) OR NOT EXISTS (
    SELECT 1 FROM chesscom_parsed_observations_v2
    WHERE acquisition_id = NEW.pgn_acquisition_id
      AND parser_version = NEW.pgn_parser_version
      AND response_kind = 'month_pgn'
      AND username = NEW.username AND year = NEW.year AND month = NEW.month
)
BEGIN SELECT RAISE(ABORT, 'Chess.com v3 bundle requires matching parsed members'); END;

CREATE TRIGGER chesscom_bundle_game_v3_requires_exact_members
BEFORE INSERT ON chesscom_month_bundle_games_v3
WHEN NOT EXISTS (
    SELECT 1
    FROM chesscom_month_bundles_v3 AS b
    JOIN chesscom_month_json_games_v2 AS j
      ON j.acquisition_id = b.json_acquisition_id
     AND j.parser_version = b.json_parser_version
     AND j.source_game_id = NEW.source_game_id
    WHERE b.bundle_id = NEW.bundle_id
      AND j.rules = NEW.json_rules
) OR NOT EXISTS (
    SELECT 1
    FROM chesscom_month_bundles_v3 AS b
    JOIN chesscom_month_pgn_games_v2 AS p
      ON p.acquisition_id = b.pgn_acquisition_id
     AND p.parser_version = b.pgn_parser_version
     AND p.source_game_id = NEW.source_game_id
    WHERE b.bundle_id = NEW.bundle_id
)
BEGIN SELECT RAISE(ABORT, 'Chess.com v3 game contract requires exact parsed members'); END;

CREATE TRIGGER chesscom_bundle_v3_terminal_requires_candidate
BEFORE INSERT ON chesscom_month_bundle_assessments_v3
WHEN NEW.disposition IN ('validated', 'divergent') AND NOT EXISTS (
    SELECT 1 FROM chesscom_month_bundle_assessments_v3
    WHERE bundle_id = NEW.bundle_id
      AND disposition = 'candidate'
      AND assessor_version = NEW.assessor_version
)
BEGIN SELECT RAISE(ABORT, 'Chess.com v3 terminal assessment requires candidate'); END;

CREATE TRIGGER chesscom_bundle_v3_validated_requires_strict_agreement
BEFORE INSERT ON chesscom_month_bundle_assessments_v3
WHEN NEW.disposition = 'validated' AND (
    EXISTS (
        SELECT source_game_id
        FROM chesscom_month_json_games_v2
        WHERE acquisition_id = (
            SELECT json_acquisition_id FROM chesscom_month_bundles_v3
            WHERE bundle_id = NEW.bundle_id
        )
          AND parser_version = (
            SELECT json_parser_version FROM chesscom_month_bundles_v3
            WHERE bundle_id = NEW.bundle_id
          )
        EXCEPT
        SELECT source_game_id FROM chesscom_month_bundle_games_v3
        WHERE bundle_id = NEW.bundle_id
    ) OR EXISTS (
        SELECT source_game_id FROM chesscom_month_bundle_games_v3
        WHERE bundle_id = NEW.bundle_id
        EXCEPT
        SELECT source_game_id
        FROM chesscom_month_json_games_v2
        WHERE acquisition_id = (
            SELECT json_acquisition_id FROM chesscom_month_bundles_v3
            WHERE bundle_id = NEW.bundle_id
        )
          AND parser_version = (
            SELECT json_parser_version FROM chesscom_month_bundles_v3
            WHERE bundle_id = NEW.bundle_id
          )
    ) OR EXISTS (
        SELECT source_game_id
        FROM chesscom_month_pgn_games_v2
        WHERE acquisition_id = (
            SELECT pgn_acquisition_id FROM chesscom_month_bundles_v3
            WHERE bundle_id = NEW.bundle_id
        )
          AND parser_version = (
            SELECT pgn_parser_version FROM chesscom_month_bundles_v3
            WHERE bundle_id = NEW.bundle_id
          )
        EXCEPT
        SELECT source_game_id FROM chesscom_month_bundle_games_v3
        WHERE bundle_id = NEW.bundle_id
    ) OR EXISTS (
        SELECT source_game_id FROM chesscom_month_bundle_games_v3
        WHERE bundle_id = NEW.bundle_id
        EXCEPT
        SELECT source_game_id
        FROM chesscom_month_pgn_games_v2
        WHERE acquisition_id = (
            SELECT pgn_acquisition_id FROM chesscom_month_bundles_v3
            WHERE bundle_id = NEW.bundle_id
        )
          AND parser_version = (
            SELECT pgn_parser_version FROM chesscom_month_bundles_v3
            WHERE bundle_id = NEW.bundle_id
          )
    ) OR EXISTS (
        SELECT 1
        FROM chesscom_month_bundle_games_v3 AS c
        JOIN chesscom_month_bundles_v3 AS b USING(bundle_id)
        JOIN chesscom_month_json_games_v2 AS j
          ON j.acquisition_id = b.json_acquisition_id
         AND j.parser_version = b.json_parser_version
         AND j.source_game_id = c.source_game_id
        JOIN chesscom_month_pgn_games_v2 AS p
          ON p.acquisition_id = b.pgn_acquisition_id
         AND p.parser_version = b.pgn_parser_version
         AND p.source_game_id = c.source_game_id
        WHERE c.bundle_id = NEW.bundle_id
          AND (
              j.canonical_game_url <> p.canonical_game_url
              OR lower(j.white_username) <> lower(p.white_username)
              OR lower(j.black_username) <> lower(p.black_username)
              OR j.pgn_result <> p.pgn_result
              OR c.json_mainline_hash <> c.pgn_mainline_hash
              OR c.json_rules <> 'chess'
              OR c.json_variant_semantics = 'nonstandard'
              OR c.pgn_variant_semantics = 'nonstandard'
          )
    )
)
BEGIN SELECT RAISE(ABORT, 'Chess.com v3 validated bundle requires standard mainline agreement'); END;

CREATE TRIGGER chesscom_bundle_v3_trust_conflict
BEFORE INSERT ON chesscom_month_bundle_assessments_v3
WHEN (
    NEW.disposition = 'validated' AND EXISTS (
        SELECT 1 FROM chesscom_month_bundle_assessments_v3
        WHERE bundle_id = NEW.bundle_id AND disposition = 'divergent'
    )
) OR (
    NEW.disposition = 'divergent' AND EXISTS (
        SELECT 1 FROM chesscom_month_bundle_assessments_v3
        WHERE bundle_id = NEW.bundle_id AND disposition = 'validated'
    )
)
BEGIN SELECT RAISE(ABORT, 'Chess.com v3 bundle trust state conflicts'); END;

CREATE TRIGGER chesscom_bundles_v3_append_only_update
BEFORE UPDATE ON chesscom_month_bundles_v3
BEGIN SELECT RAISE(ABORT, 'chesscom_month_bundles_v3 is append-only'); END;
CREATE TRIGGER chesscom_bundles_v3_append_only_delete
BEFORE DELETE ON chesscom_month_bundles_v3
BEGIN SELECT RAISE(ABORT, 'chesscom_month_bundles_v3 is append-only'); END;
CREATE TRIGGER chesscom_bundle_games_v3_append_only_update
BEFORE UPDATE ON chesscom_month_bundle_games_v3
BEGIN SELECT RAISE(ABORT, 'chesscom_month_bundle_games_v3 is append-only'); END;
CREATE TRIGGER chesscom_bundle_games_v3_append_only_delete
BEFORE DELETE ON chesscom_month_bundle_games_v3
BEGIN SELECT RAISE(ABORT, 'chesscom_month_bundle_games_v3 is append-only'); END;
CREATE TRIGGER chesscom_bundle_assessments_v3_append_only_update
BEFORE UPDATE ON chesscom_month_bundle_assessments_v3
BEGIN SELECT RAISE(ABORT, 'chesscom_month_bundle_assessments_v3 is append-only'); END;
CREATE TRIGGER chesscom_bundle_assessments_v3_append_only_delete
BEFORE DELETE ON chesscom_month_bundle_assessments_v3
BEGIN SELECT RAISE(ABORT, 'chesscom_month_bundle_assessments_v3 is append-only'); END;
"""


class ChessComError(RuntimeError):
    """Safe base error for the Chess.com public adapter."""


class ChessComTransportError(ChessComError):
    """A bounded request returned no preservable response."""


class ChessComResponseError(ChessComError):
    """A preserved response was not eligible for parsing."""


class ChessComParseError(DomainValidationError):
    """Preserved PubAPI bytes violated the strict response contract."""


class ChessComConsistencyError(ChessComError):
    """Independently valid JSON and PGN views did not identify the same games."""


class ChessComRequestKind(str, Enum):
    ARCHIVE_INDEX_JSON = "archive_index_json"
    MONTH_JSON = "month_json"
    MONTH_PGN = "month_pgn"


@dataclass(frozen=True, slots=True)
class ChessComRequest:
    username: str
    kind: ChessComRequestKind
    year: int | None = None
    month: int | None = None

    def __post_init__(self) -> None:
        username = require_nonempty(self.username, "username")
        if not _USERNAME_RE.fullmatch(username):
            raise DomainValidationError("Chess.com username contains unsupported characters")
        object.__setattr__(self, "username", username.casefold())
        if not isinstance(self.kind, ChessComRequestKind):
            raise DomainValidationError("kind must be a ChessComRequestKind")
        if self.kind is ChessComRequestKind.ARCHIVE_INDEX_JSON:
            if self.year is not None or self.month is not None:
                raise DomainValidationError("archive-index requests cannot include a month")
            return
        if isinstance(self.year, bool) or not isinstance(self.year, int):
            raise DomainValidationError("year must be an integer")
        if isinstance(self.month, bool) or not isinstance(self.month, int):
            raise DomainValidationError("month must be an integer")
        if not 2007 <= self.year <= 9999:
            raise DomainValidationError("year must be between 2007 and 9999")
        if not 1 <= self.month <= 12:
            raise DomainValidationError("month must be between 1 and 12")

    @classmethod
    def archives(cls, username: str) -> "ChessComRequest":
        return cls(username, ChessComRequestKind.ARCHIVE_INDEX_JSON)

    @classmethod
    def month_json(cls, username: str, year: int, month: int) -> "ChessComRequest":
        return cls(username, ChessComRequestKind.MONTH_JSON, year, month)

    @classmethod
    def month_pgn(cls, username: str, year: int, month: int) -> "ChessComRequest":
        return cls(username, ChessComRequestKind.MONTH_PGN, year, month)

    @property
    def canonical_username(self) -> str:
        return self.username.casefold()

    @property
    def canonical_url(self) -> str:
        base = f"{CHESSCOM_API_ORIGIN}/pub/player/{quote(self.canonical_username, safe='')}"
        if self.kind is ChessComRequestKind.ARCHIVE_INDEX_JSON:
            return f"{base}/games/archives"
        assert self.year is not None and self.month is not None
        suffix = f"/games/{self.year:04d}/{self.month:02d}"
        if self.kind is ChessComRequestKind.MONTH_PGN:
            suffix += "/pgn"
        return base + suffix

    @property
    def accept(self) -> str:
        if self.kind is ChessComRequestKind.MONTH_PGN:
            return "application/x-chess-pgn"
        return "application/json"

    @property
    def source_kind(self) -> str:
        return {
            ChessComRequestKind.ARCHIVE_INDEX_JSON: "chesscom_player_archive_index",
            ChessComRequestKind.MONTH_JSON: "chesscom_player_month_json",
            ChessComRequestKind.MONTH_PGN: "chesscom_player_month_pgn",
        }[self.kind]

    @property
    def request_id(self) -> str:
        return semantic_id(
            "chesscom-pubapi-request-v1",
            {"canonical_url": self.canonical_url, "response_kind": self.kind.value},
        )


@dataclass(frozen=True, slots=True)
class ChessComHttpResponse:
    request: ChessComRequest
    attempt: int
    status_code: int
    content_type: str
    content_length: int | None
    retry_after: str | None
    final_url: str
    body: bytes


@dataclass(frozen=True, slots=True, order=True)
class ChessComArchiveMonth:
    year: int
    month: int
    canonical_url: str


@dataclass(frozen=True, slots=True)
class ChessComArchiveIndex:
    username: str
    months: tuple[ChessComArchiveMonth, ...]


@dataclass(frozen=True, slots=True)
class ChessComPlayer:
    username: str
    rating: int
    result: str


@dataclass(frozen=True, slots=True)
class ChessComGame:
    source_game_id: str
    canonical_game_url: str
    source_uuid: str | None
    end_time_utc: datetime
    rated: bool
    rules: str
    time_class: str
    time_control: str
    white: ChessComPlayer
    black: ChessComPlayer
    pgn_text: str
    moves_text: str
    pgn_headers: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class ChessComMonthlyJson:
    username: str
    year: int
    month: int
    games: tuple[ChessComGame, ...]


@dataclass(frozen=True, slots=True)
class ChessComPgnGame:
    source_game_id: str
    canonical_game_url: str
    pgn_text: str
    moves_text: str
    pgn_headers: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class ChessComMonthlyPgn:
    username: str
    year: int
    month: int
    games: tuple[ChessComPgnGame, ...]


ChessComParsedResponse = ChessComArchiveIndex | ChessComMonthlyJson | ChessComMonthlyPgn


@dataclass(frozen=True, slots=True)
class ChessComCollectedResponse:
    acquisition: SourceAcquisition
    parsed: ChessComParsedResponse
    attempts: int


@dataclass(frozen=True, slots=True)
class ChessComMonthBundle:
    bundle_id: str
    month: ChessComArchiveMonth
    json: ChessComCollectedResponse
    pgn: ChessComCollectedResponse


@dataclass(frozen=True, slots=True)
class ChessComPlayerIngest:
    index: ChessComCollectedResponse
    months: tuple[ChessComMonthBundle, ...]
    network_requests: int


@dataclass(frozen=True, slots=True)
class ChessComPgnExportPlan:
    acquisition_id: str
    byte_count: int
    content_hash: str
    output_path: Path
    would_create_output: bool


class ChessComHttpClient:
    """One-request-at-a-time client; retry policy belongs to the collector."""

    def __init__(
        self,
        *,
        live: bool,
        contact: str,
        opener: Callable[..., object] = urlopen,
        timeout_seconds: float = 30.0,
    ) -> None:
        if not live:
            raise ValueError("Chess.com network access requires explicit live=True")
        contact = require_nonempty(contact, "contact")
        if len(contact) > 160 or any(ord(character) < 32 for character in contact):
            raise DomainValidationError("contact contains unsupported characters")
        if not 1.0 <= timeout_seconds <= 60.0:
            raise ValueError("timeout_seconds must be between 1 and 60")
        self._user_agent = (
            f"esports-probability-lab/{__version__} "
            f"(public archive research; contact: {contact})"
        )
        self._opener = opener
        self._timeout_seconds = timeout_seconds
        self._request_lock = Lock()

    @staticmethod
    def _read_bounded(response: object) -> bytes:
        body = response.read(MAX_RESPONSE_BYTES + 1)  # type: ignore[attr-defined]
        if len(body) > MAX_RESPONSE_BYTES:
            raise ChessComTransportError(
                "Chess.com response exceeded the configured size limit"
            )
        return body

    @staticmethod
    def _header(headers: Message | Mapping[str, str], name: str) -> str | None:
        value = headers.get(name)
        return str(value).strip() if value is not None else None

    def fetch_once(
        self, request_contract: ChessComRequest, *, attempt: int
    ) -> ChessComHttpResponse:
        if not 1 <= attempt <= MAX_ATTEMPTS:
            raise ValueError("attempt is outside the bounded retry contract")
        if not self._request_lock.acquire(blocking=False):
            raise ChessComTransportError("parallel Chess.com requests are prohibited")
        try:
            return self._fetch_once_unlocked(request_contract, attempt=attempt)
        finally:
            self._request_lock.release()

    def _fetch_once_unlocked(
        self, request_contract: ChessComRequest, *, attempt: int
    ) -> ChessComHttpResponse:
        request = Request(
            request_contract.canonical_url,
            headers={"Accept": request_contract.accept, "User-Agent": self._user_agent},
            method="GET",
        )
        try:
            with self._opener(request, timeout=self._timeout_seconds) as response:
                body = self._read_bounded(response)
                headers = response.headers
                status = int(response.getcode())
                final_url = str(response.geturl())
        except HTTPError as error:
            try:
                body = self._read_bounded(error)
                headers = error.headers
                status = int(error.code)
                final_url = str(error.geturl())
            finally:
                error.close()
        except (OSError, TimeoutError, URLError):
            raise ChessComTransportError(
                "Chess.com request did not return a response"
            ) from None
        content_length_text = self._header(headers, "Content-Length")
        try:
            content_length = int(content_length_text) if content_length_text else None
        except ValueError:
            content_length = None
        return ChessComHttpResponse(
            request=request_contract,
            attempt=attempt,
            status_code=status,
            content_type=self._header(headers, "Content-Type") or "",
            content_length=content_length,
            retry_after=self._header(headers, "Retry-After"),
            final_url=final_url,
            body=body,
        )


def classify_chesscom_response(response: ChessComHttpResponse) -> tuple[str, str]:
    expected = urlsplit(response.request.canonical_url)
    try:
        actual = urlsplit(response.final_url)
        actual_hostname = actual.hostname
        actual_port = actual.port
    except ValueError:
        return "blocked", "malformed_final_authority"
    if actual.scheme != "https" or actual_hostname != "api.chess.com":
        return "blocked", "unexpected_final_host"
    if (
        actual.username is not None
        or actual.password is not None
        or actual_port is not None
        or actual.netloc.casefold() != "api.chess.com"
    ):
        return "blocked", "unexpected_final_authority"
    if actual.path != expected.path:
        return "blocked", "unexpected_final_path"
    if actual.query or actual.fragment:
        return "blocked", "unexpected_final_query"
    if response.status_code == 429:
        return "blocked", "rate_limited_bounded_retry"
    if response.status_code != 200:
        return "blocked", "unexpected_http_status"
    media_type = response.content_type.split(";", 1)[0].strip().lower()
    accepted = (
        CHESSCOM_PGN_CONTENT_TYPES
        if response.request.kind is ChessComRequestKind.MONTH_PGN
        else CHESSCOM_JSON_CONTENT_TYPES
    )
    if media_type not in accepted:
        return "blocked", "unexpected_content_type"
    return "candidate", "official_chesscom_pubapi_candidate"


def chesscom_retry_delay_seconds(
    retry_after: str | None, *, now_utc: datetime
) -> float:
    require_utc(now_utc, "now_utc")
    if retry_after:
        try:
            value = float(retry_after)
        except ValueError:
            try:
                parsed = parsedate_to_datetime(retry_after)
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                value = (parsed.astimezone(timezone.utc) - now_utc).total_seconds()
            except (TypeError, ValueError, OverflowError):
                value = 5.0
    else:
        value = 5.0
    return min(MAX_RETRY_SECONDS, max(1.0, value))


def _json_object(body: bytes, label: str) -> dict[str, object]:
    try:
        decoded = body.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ChessComParseError(f"{label} must be UTF-8") from exc
    _require_bounded_json_nesting(decoded, label)
    try:
        payload = json.loads(decoded, object_pairs_hook=_unique_json_object)
    except ChessComParseError:
        raise
    except (RecursionError, ValueError) as exc:
        raise ChessComParseError(f"{label} must be valid JSON") from exc
    if not isinstance(payload, dict):
        raise ChessComParseError(f"{label} root must be an object")
    return payload


def _require_bounded_json_nesting(decoded: str, label: str) -> None:
    depth = 0
    in_string = False
    escaped = False
    for character in decoded:
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character in "[{":
            depth += 1
            if depth > MAX_JSON_NESTING:
                raise ChessComParseError(
                    f"{label} exceeded the JSON nesting limit"
                )
        elif character in "]}":
            depth -= 1
            if depth < 0:
                raise ChessComParseError(f"{label} must be valid JSON")


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Build one JSON object while rejecting duplicates at every depth."""

    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ChessComParseError(f"JSON object contains duplicate key: {key}")
        result[key] = value
    return result


def _canonical_month_url(value: object, username: str) -> ChessComArchiveMonth:
    if not isinstance(value, str):
        raise ChessComParseError("archive URL must be a string")
    split = urlsplit(value)
    prefix = f"/pub/player/{username.casefold()}/games/"
    if split.scheme != "https" or split.hostname != "api.chess.com":
        raise ChessComParseError("archive URL used an unexpected host")
    if split.query or split.fragment or not split.path.startswith(prefix):
        raise ChessComParseError("archive URL used an unexpected path or query")
    remainder = split.path[len(prefix) :]
    match = re.fullmatch(r"([0-9]{4})/([0-9]{2})", remainder)
    if match is None:
        raise ChessComParseError("archive URL did not identify one YYYY/MM month")
    year, month = int(match.group(1)), int(match.group(2))
    contract = ChessComRequest.month_json(username, year, month)
    if value != contract.canonical_url:
        raise ChessComParseError("archive URL was not canonical")
    return ChessComArchiveMonth(year, month, contract.canonical_url)


def parse_chesscom_archive_index(
    body: bytes, *, request_contract: ChessComRequest
) -> ChessComArchiveIndex:
    if request_contract.kind is not ChessComRequestKind.ARCHIVE_INDEX_JSON:
        raise ChessComParseError("archive-index parser received the wrong request kind")
    payload = _json_object(body, "Chess.com archive index")
    archives = payload.get("archives")
    if not isinstance(archives, list):
        raise ChessComParseError("archive index must contain an archives array")
    if len(archives) > MAX_ARCHIVE_MONTHS:
        raise ChessComParseError("archive index exceeded the hard month limit")
    months = tuple(
        _canonical_month_url(value, request_contract.username) for value in archives
    )
    if tuple(sorted(months)) != months:
        raise ChessComParseError("archive index was not in ascending chronological order")
    if len(set(months)) != len(months):
        raise ChessComParseError("archive index contained a duplicate month")
    return ChessComArchiveIndex(request_contract.username, months)


def _unescape_pgn_tag(value: str) -> str:
    output: list[str] = []
    index = 0
    while index < len(value):
        if value[index] != "\\":
            output.append(value[index])
            index += 1
            continue
        if index + 1 >= len(value) or value[index + 1] not in ('\\', '"'):
            raise ChessComParseError("PGN contains an unsupported tag escape")
        output.append(value[index + 1])
        index += 2
    return "".join(output)


def _pgn_mainline_tokens(moves_text: str) -> tuple[str, ...]:
    tokens: list[str] = []
    token: list[str] = []
    brace_depth = 0
    variation_depth = 0
    line_comment = False

    def flush() -> None:
        if token and variation_depth == 0:
            tokens.append("".join(token))
        token.clear()

    for character in moves_text:
        if line_comment:
            if character in "\r\n":
                line_comment = False
            continue
        if brace_depth:
            if character == "{":
                brace_depth += 1
            elif character == "}":
                brace_depth -= 1
            continue
        if character == "{":
            flush()
            brace_depth = 1
            continue
        if character == "}":
            raise ChessComParseError("PGN movetext has an unmatched brace close")
        if character == ";":
            flush()
            line_comment = True
            continue
        if character == "(":
            flush()
            variation_depth += 1
            continue
        if character == ")":
            flush()
            if variation_depth == 0:
                raise ChessComParseError("PGN movetext has an unmatched variation close")
            variation_depth -= 1
            continue
        if variation_depth:
            continue
        if character.isspace():
            flush()
        else:
            token.append(character)
    flush()
    if brace_depth:
        raise ChessComParseError("PGN movetext has an unterminated brace comment")
    if variation_depth:
        raise ChessComParseError("PGN movetext has an unterminated variation")
    return tuple(tokens)


def _resolved_mainline_result(moves_text: str) -> str:
    result: str | None = None
    result_seen = False
    for token in _pgn_mainline_tokens(moves_text):
        if result_seen:
            if not _PGN_NAG_RE.fullmatch(token):
                raise ChessComParseError(
                    "PGN movetext contains a token after its mainline result"
                )
            continue
        if token not in _PGN_RESULT_TOKENS:
            continue
        result_seen = True
        if token == "*":
            raise ChessComParseError("PGN Result must be resolved")
        result = token
    if result is None:
        raise ChessComParseError("PGN movetext has no resolved mainline result")
    return result


def _normalized_mainline_hash(moves_text: str) -> str:
    """Hash the complete comment/variation-free mainline token sequence."""

    payload = json.dumps(
        _pgn_mainline_tokens(moves_text),
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _pgn_variant_semantics(headers: Mapping[str, str]) -> str:
    """Classify the only PGN variant forms admitted by the standard pipeline."""

    declarations = [
        (name, value)
        for name, value in headers.items()
        if name.casefold() == "variant"
    ]
    if not declarations:
        return "standard_default"
    if len(declarations) == 1 and declarations[0][0] == "Variant" and (
        declarations[0][1].strip().casefold() == "standard"
    ):
        return "standard_declared"
    return "nonstandard"


def _parse_single_pgn(pgn_text: str) -> tuple[Mapping[str, str], str]:
    if not isinstance(pgn_text, str) or not pgn_text.strip():
        raise ChessComParseError("game PGN must be a non-empty string")
    if len(pgn_text.encode("utf-8")) > MAX_PGN_GAME_BYTES or "\x00" in pgn_text:
        raise ChessComParseError("game PGN exceeded its bound or contained NUL")
    headers: dict[str, str] = {}
    offset = 0
    moves_offset: int | None = None
    for raw_line in pgn_text.splitlines(keepends=True):
        stripped = raw_line.strip()
        match = _PGN_TAG_RE.fullmatch(stripped)
        if match:
            if moves_offset is not None:
                raise ChessComParseError("PGN contains headers after movetext")
            name = match.group(1)
            if name in headers:
                raise ChessComParseError(f"PGN contains duplicate {name} tag")
            headers[name] = _unescape_pgn_tag(match.group(2))
        elif stripped:
            if stripped.startswith("["):
                raise ChessComParseError("PGN contains a malformed tag")
            moves_offset = offset
            break
        offset += len(raw_line)
    if moves_offset is None:
        raise ChessComParseError("PGN contains no movetext")
    moves_text = pgn_text[moves_offset:].strip()
    required = ("Event", "Site", "Date", "Round", "White", "Black", "Result", "Link")
    missing = [name for name in required if not headers.get(name, "").strip()]
    if missing:
        raise ChessComParseError(f"PGN is missing required tags: {', '.join(missing)}")
    header_result = headers["Result"]
    if header_result not in {"1-0", "0-1", "1/2-1/2"}:
        raise ChessComParseError("PGN Result must be resolved")
    if _resolved_mainline_result(moves_text) != header_result:
        raise ChessComParseError("PGN header and movetext results differ")
    return MappingProxyType(dict(sorted(headers.items()))), moves_text


def _canonical_game_url(value: object) -> str:
    if not isinstance(value, str):
        raise ChessComParseError("game URL must be a string")
    try:
        split = urlsplit(value)
        hostname = split.hostname
        port = split.port
    except ValueError:
        raise ChessComParseError("game URL authority is malformed") from None
    accepted_hosts = {"www.chess.com", "chess.com"}
    if split.scheme != "https" or hostname not in accepted_hosts:
        raise ChessComParseError("game URL used an unexpected host")
    if (
        split.username is not None
        or split.password is not None
        or port is not None
        or split.netloc.casefold() not in accepted_hosts
    ):
        raise ChessComParseError("game URL used an unsupported authority")
    if split.query or split.fragment or not _GAME_PATH_RE.fullmatch(split.path):
        raise ChessComParseError("game URL used an unsupported path or query")
    return f"https://www.chess.com{split.path}"


def _required_text(value: object, field: str, game_number: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ChessComParseError(f"game {game_number}: {field} must be non-empty text")
    return value.strip()


def _player(value: object, color: str, game_number: int) -> ChessComPlayer:
    if not isinstance(value, dict):
        raise ChessComParseError(f"game {game_number}: {color} must be an object")
    username = _required_text(value.get("username"), f"{color}.username", game_number)
    if not _USERNAME_RE.fullmatch(username):
        raise ChessComParseError(f"game {game_number}: invalid {color} username")
    rating = value.get("rating")
    if isinstance(rating, bool) or not isinstance(rating, int) or not 1 <= rating <= 9_999:
        raise ChessComParseError(f"game {game_number}: invalid {color} rating")
    result = _required_text(value.get("result"), f"{color}.result", game_number)
    if result not in _RESULT_CODES:
        raise ChessComParseError(f"game {game_number}: unsupported {color} result")
    profile = _required_text(value.get("@id"), f"{color}.@id", game_number)
    expected = f"{CHESSCOM_API_ORIGIN}/pub/player/{username.casefold()}"
    if profile.casefold() != expected:
        raise ChessComParseError(f"game {game_number}: {color} profile identity mismatch")
    return ChessComPlayer(username, rating, result)


def _result_from_players(
    white: ChessComPlayer, black: ChessComPlayer, game_number: int
) -> str:
    if white.result == "win" and black.result in _LOSS_RESULT_CODES:
        return "1-0"
    if black.result == "win" and white.result in _LOSS_RESULT_CODES:
        return "0-1"
    if white.result in _DRAW_RESULT_CODES and black.result in _DRAW_RESULT_CODES:
        return "1/2-1/2"
    if {white.result, black.result} == {"timeout", "timevsinsufficient"}:
        return "1/2-1/2"
    raise ChessComParseError(
        f"game {game_number}: player result codes do not describe one outcome"
    )


def parse_chesscom_month_json(
    body: bytes, *, request_contract: ChessComRequest
) -> ChessComMonthlyJson:
    if request_contract.kind is not ChessComRequestKind.MONTH_JSON:
        raise ChessComParseError("monthly JSON parser received the wrong request kind")
    assert request_contract.year is not None and request_contract.month is not None
    payload = _json_object(body, "Chess.com monthly archive")
    raw_games = payload.get("games")
    if not isinstance(raw_games, list):
        raise ChessComParseError("monthly archive must contain a games array")
    if len(raw_games) > MAX_MONTH_GAMES:
        raise ChessComParseError("monthly archive exceeded the hard game limit")
    games: list[ChessComGame] = []
    seen_ids: set[str] = set()
    last_end_time: datetime | None = None
    for game_number, raw in enumerate(raw_games, start=1):
        if not isinstance(raw, dict):
            raise ChessComParseError(f"game {game_number}: game must be an object")
        canonical_url = _canonical_game_url(raw.get("url"))
        source_game_id = semantic_id(
            "chesscom-game-v1", {"canonical_game_url": canonical_url}
        )
        if source_game_id in seen_ids:
            raise ChessComParseError(f"game {game_number}: duplicate game identity")
        seen_ids.add(source_game_id)
        pgn_text = _required_text(raw.get("pgn"), "pgn", game_number)
        headers, moves_text = _parse_single_pgn(pgn_text)
        if _canonical_game_url(headers["Link"]) != canonical_url:
            raise ChessComParseError(f"game {game_number}: PGN Link identity mismatch")
        end_time = raw.get("end_time")
        if isinstance(end_time, bool) or not isinstance(end_time, int) or end_time < 0:
            raise ChessComParseError(f"game {game_number}: end_time must be an epoch integer")
        try:
            end_time_utc = datetime.fromtimestamp(end_time, tz=timezone.utc)
        except (OverflowError, OSError, ValueError) as exc:
            raise ChessComParseError(f"game {game_number}: end_time is outside UTC range") from exc
        if (end_time_utc.year, end_time_utc.month) != (
            request_contract.year,
            request_contract.month,
        ):
            raise ChessComParseError(f"game {game_number}: end_time is outside requested month")
        if last_end_time is not None and end_time_utc < last_end_time:
            raise ChessComParseError("monthly archive was not ordered by game-end time")
        last_end_time = end_time_utc
        rated = raw.get("rated")
        if not isinstance(rated, bool):
            raise ChessComParseError(f"game {game_number}: rated must be boolean")
        rules = _required_text(raw.get("rules"), "rules", game_number)
        if rules not in _RULES:
            raise ChessComParseError(f"game {game_number}: unsupported rules value")
        time_class = _required_text(raw.get("time_class"), "time_class", game_number)
        if time_class not in _TIME_CLASSES:
            raise ChessComParseError(f"game {game_number}: unsupported time_class")
        time_control = _required_text(raw.get("time_control"), "time_control", game_number)
        white = _player(raw.get("white"), "white", game_number)
        black = _player(raw.get("black"), "black", game_number)
        if _result_from_players(white, black, game_number) != headers["Result"]:
            raise ChessComParseError(
                f"game {game_number}: player and PGN results disagree"
            )
        if request_contract.canonical_username not in {
            white.username.casefold(),
            black.username.casefold(),
        }:
            raise ChessComParseError(f"game {game_number}: requested player is absent")
        if headers["White"].casefold() != white.username.casefold() or headers[
            "Black"
        ].casefold() != black.username.casefold():
            raise ChessComParseError(f"game {game_number}: PGN player identity mismatch")
        source_uuid = raw.get("uuid")
        if source_uuid is not None:
            if not isinstance(source_uuid, str) or not _UUID_RE.fullmatch(source_uuid):
                raise ChessComParseError(f"game {game_number}: uuid is malformed")
            source_uuid = source_uuid.lower()
        games.append(
            ChessComGame(
                source_game_id=source_game_id,
                canonical_game_url=canonical_url,
                source_uuid=source_uuid,
                end_time_utc=end_time_utc,
                rated=rated,
                rules=rules,
                time_class=time_class,
                time_control=time_control,
                white=white,
                black=black,
                pgn_text=pgn_text,
                moves_text=moves_text,
                pgn_headers=headers,
            )
        )
    return ChessComMonthlyJson(
        request_contract.username,
        request_contract.year,
        request_contract.month,
        tuple(games),
    )


def parse_chesscom_month_pgn(
    body: bytes, *, request_contract: ChessComRequest
) -> ChessComMonthlyPgn:
    if request_contract.kind is not ChessComRequestKind.MONTH_PGN:
        raise ChessComParseError("monthly PGN parser received the wrong request kind")
    assert request_contract.year is not None and request_contract.month is not None
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ChessComParseError("Chess.com monthly PGN must be UTF-8") from exc
    starts = [match.start() for match in _PGN_START_RE.finditer(text)]
    if not starts or text[: starts[0]].strip():
        raise ChessComParseError("monthly PGN did not begin with a standard Event tag")
    if len(starts) > MAX_MONTH_GAMES:
        raise ChessComParseError("monthly PGN exceeded the hard game limit")
    games: list[ChessComPgnGame] = []
    seen_ids: set[str] = set()
    for index, start in enumerate(starts):
        stop = starts[index + 1] if index + 1 < len(starts) else len(text)
        pgn_text = text[start:stop].strip()
        headers, moves_text = _parse_single_pgn(pgn_text)
        canonical_url = _canonical_game_url(headers["Link"])
        source_game_id = semantic_id(
            "chesscom-game-v1", {"canonical_game_url": canonical_url}
        )
        if source_game_id in seen_ids:
            raise ChessComParseError(f"PGN game {index + 1}: duplicate game identity")
        seen_ids.add(source_game_id)
        if request_contract.canonical_username not in {
            headers["White"].casefold(),
            headers["Black"].casefold(),
        }:
            raise ChessComParseError(f"PGN game {index + 1}: requested player is absent")
        games.append(
            ChessComPgnGame(
                source_game_id,
                canonical_url,
                pgn_text,
                moves_text,
                headers,
            )
        )
    return ChessComMonthlyPgn(
        request_contract.username,
        request_contract.year,
        request_contract.month,
        tuple(games),
    )


def parse_chesscom_response(response: ChessComHttpResponse) -> ChessComParsedResponse:
    if response.request.kind is ChessComRequestKind.ARCHIVE_INDEX_JSON:
        return parse_chesscom_archive_index(response.body, request_contract=response.request)
    if response.request.kind is ChessComRequestKind.MONTH_JSON:
        return parse_chesscom_month_json(response.body, request_contract=response.request)
    return parse_chesscom_month_pgn(response.body, request_contract=response.request)


class ChessComEvidenceStore:
    """Additive normalized views linked to exact source acquisitions."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self.acquisitions = AcquisitionStore(database_path)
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
                trust_v2_applied = connection.execute(
                    "SELECT 1 FROM schema_migrations WHERE migration_id = ?",
                    (_TRUST_V2_MIGRATION_ID,),
                ).fetchone()
                if trust_v2_applied is None:
                    connection.executescript(
                        "BEGIN IMMEDIATE;\n"
                        + _TRUST_V2_MIGRATION
                        + "\nINSERT INTO schema_migrations(migration_id) VALUES "
                        + f"('{_TRUST_V2_MIGRATION_ID}');\nCOMMIT;"
                    )
                bundle_scope_applied = connection.execute(
                    "SELECT 1 FROM schema_migrations WHERE migration_id = ?",
                    (_BUNDLE_SCOPE_MIGRATION_ID,),
                ).fetchone()
                if bundle_scope_applied is None:
                    connection.executescript(
                        "BEGIN IMMEDIATE;\n"
                        + _BUNDLE_SCOPE_MIGRATION
                        + "\nINSERT INTO schema_migrations(migration_id) VALUES "
                        + f"('{_BUNDLE_SCOPE_MIGRATION_ID}');\nCOMMIT;"
                    )
                strict_bundle_applied = connection.execute(
                    "SELECT 1 FROM schema_migrations WHERE migration_id = ?",
                    (_STRICT_BUNDLE_MIGRATION_ID,),
                ).fetchone()
                if strict_bundle_applied is None:
                    connection.executescript(
                        "BEGIN IMMEDIATE;\n"
                        + _STRICT_BUNDLE_MIGRATION
                        + "\nINSERT INTO schema_migrations(migration_id) VALUES "
                        + f"('{_STRICT_BUNDLE_MIGRATION_ID}');\nCOMMIT;"
                    )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        return connection

    def preserve(
        self, response: ChessComHttpResponse, *, retrieved_at_utc: datetime
    ) -> SourceAcquisition:
        return self.acquisitions.preserve_source_observation(
            response,
            source_kind=response.request.source_kind,
            retrieved_at_utc=retrieved_at_utc,
        )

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
        return self.acquisitions.assess(
            acquisition,
            disposition=disposition,
            reason_code=reason_code,
            classifier_version=classifier_version,
            detail=detail,
            assessed_at_utc=assessed_at_utc,
        )

    def record(
        self,
        acquisition: SourceAcquisition,
        parsed: ChessComParsedResponse,
        *,
        parsed_at_utc: datetime,
    ) -> int:
        require_utc(parsed_at_utc, "parsed_at_utc")
        self.acquisitions.require_validated(acquisition)
        if isinstance(parsed, ChessComArchiveIndex):
            parser_version = CHESSCOM_ARCHIVE_INDEX_PARSER_VERSION
            kind = ChessComRequestKind.ARCHIVE_INDEX_JSON
            year = month = None
            items: tuple[object, ...] = parsed.months
            expected_request = ChessComRequest.archives(parsed.username)
        elif isinstance(parsed, ChessComMonthlyJson):
            parser_version = CHESSCOM_MONTH_JSON_PARSER_VERSION
            kind = ChessComRequestKind.MONTH_JSON
            year, month = parsed.year, parsed.month
            items = parsed.games
            expected_request = ChessComRequest.month_json(
                parsed.username, parsed.year, parsed.month
            )
        else:
            parser_version = CHESSCOM_MONTH_PGN_PARSER_VERSION
            kind = ChessComRequestKind.MONTH_PGN
            year, month = parsed.year, parsed.month
            items = parsed.games
            expected_request = ChessComRequest.month_pgn(
                parsed.username, parsed.year, parsed.month
            )
        if (
            acquisition.request_id != expected_request.request_id
            or acquisition.source_kind != expected_request.source_kind
            or acquisition.canonical_url != expected_request.canonical_url
        ):
            raise LedgerConflictError(
                "Chess.com normalized response does not match its acquisition"
            )
        raw = self.acquisitions.load_raw(acquisition)
        if kind is ChessComRequestKind.ARCHIVE_INDEX_JSON:
            verified: ChessComParsedResponse = parse_chesscom_archive_index(
                raw, request_contract=expected_request
            )
        elif kind is ChessComRequestKind.MONTH_JSON:
            verified = parse_chesscom_month_json(
                raw, request_contract=expected_request
            )
        else:
            verified = parse_chesscom_month_pgn(
                raw, request_contract=expected_request
            )
        if verified != parsed:
            raise LedgerConflictError(
                "Chess.com normalization differs from preserved source bytes"
            )
        inserted = 0
        with closing(self._connect()) as connection:
            with connection:
                cursor = connection.execute(
                    """
                    INSERT OR IGNORE INTO chesscom_parsed_observations_v2(
                        acquisition_id, parser_version, response_kind, username,
                        year, month, item_count, parsed_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        acquisition.acquisition_id,
                        parser_version,
                        kind.value,
                        parsed.username,
                        year,
                        month,
                        len(items),
                        utc_text(parsed_at_utc),
                    ),
                )
                inserted += cursor.rowcount
                if isinstance(parsed, ChessComArchiveIndex):
                    for item in parsed.months:
                        cursor = connection.execute(
                            """
                            INSERT OR IGNORE INTO chesscom_archive_months_v2(
                                acquisition_id, parser_version, username, year,
                                month, canonical_month_url
                            ) VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            (
                                acquisition.acquisition_id,
                                parser_version,
                                parsed.username,
                                item.year,
                                item.month,
                                item.canonical_url,
                            ),
                        )
                        inserted += cursor.rowcount
                elif isinstance(parsed, ChessComMonthlyJson):
                    for game in parsed.games:
                        normalized_hash = semantic_id(
                            "chesscom-json-game-row-v1",
                            {
                                "source_game_id": game.source_game_id,
                                "pgn_text": game.pgn_text,
                                "end_time_utc": utc_text(game.end_time_utc),
                            },
                        )
                        cursor = connection.execute(
                            """
                            INSERT OR IGNORE INTO chesscom_month_json_games_v2(
                                acquisition_id, parser_version, source_game_id,
                                username, year, month, canonical_game_url,
                                source_uuid, end_time_utc, rated, rules, time_class,
                                time_control, white_username, white_rating,
                                white_result, black_username, black_rating,
                                black_result, pgn_result, pgn_text, moves_text,
                                normalized_hash
                            ) VALUES (
                                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                                ?, ?, ?, ?, ?, ?, ?
                            )
                            """,
                            (
                                acquisition.acquisition_id,
                                parser_version,
                                game.source_game_id,
                                parsed.username,
                                parsed.year,
                                parsed.month,
                                game.canonical_game_url,
                                game.source_uuid,
                                utc_text(game.end_time_utc),
                                int(game.rated),
                                game.rules,
                                game.time_class,
                                game.time_control,
                                game.white.username,
                                game.white.rating,
                                game.white.result,
                                game.black.username,
                                game.black.rating,
                                game.black.result,
                                game.pgn_headers["Result"],
                                game.pgn_text,
                                game.moves_text,
                                normalized_hash,
                            ),
                        )
                        inserted += cursor.rowcount
                else:
                    for game in parsed.games:
                        normalized_hash = semantic_id(
                            "chesscom-pgn-game-row-v1",
                            {
                                "source_game_id": game.source_game_id,
                                "pgn_text": game.pgn_text,
                            },
                        )
                        cursor = connection.execute(
                            """
                            INSERT OR IGNORE INTO chesscom_month_pgn_games_v2(
                                acquisition_id, parser_version, source_game_id,
                                username, year, month, canonical_game_url,
                                white_username, black_username, pgn_result,
                                pgn_text, moves_text, normalized_hash
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                acquisition.acquisition_id,
                                parser_version,
                                game.source_game_id,
                                parsed.username,
                                parsed.year,
                                parsed.month,
                                game.canonical_game_url,
                                game.pgn_headers["White"],
                                game.pgn_headers["Black"],
                                game.pgn_headers["Result"],
                                game.pgn_text,
                                game.moves_text,
                                normalized_hash,
                            ),
                        )
                        inserted += cursor.rowcount
        return inserted

    def record_month_bundle(
        self,
        json_result: ChessComCollectedResponse,
        pgn_result: ChessComCollectedResponse,
        *,
        assessed_at_utc: datetime,
    ) -> str:
        """Persist pair assessment before exposing either month downstream."""

        require_utc(assessed_at_utc, "assessed_at_utc")
        if not isinstance(json_result.parsed, ChessComMonthlyJson) or not isinstance(
            pgn_result.parsed, ChessComMonthlyPgn
        ):
            raise ChessComConsistencyError(
                "Chess.com month bundle requires JSON and PGN parsed members"
            )
        json_month = json_result.parsed
        pgn_month = pgn_result.parsed
        if (json_month.username, json_month.year, json_month.month) != (
            pgn_month.username,
            pgn_month.year,
            pgn_month.month,
        ):
            raise ChessComConsistencyError(
                "Chess.com JSON and PGN members identify different months"
            )
        self.acquisitions.require_validated(json_result.acquisition)
        self.acquisitions.require_validated(pgn_result.acquisition)
        identity = {
            "json_acquisition_id": json_result.acquisition.acquisition_id,
            "json_parser_version": CHESSCOM_MONTH_JSON_PARSER_VERSION,
            "month": json_month.month,
            "pgn_acquisition_id": pgn_result.acquisition.acquisition_id,
            "pgn_parser_version": CHESSCOM_MONTH_PGN_PARSER_VERSION,
            "username": json_month.username,
            "year": json_month.year,
        }
        legacy_bundle_id = semantic_id("chesscom-month-bundle-v1", identity)
        strict_identity = {
            **identity,
            "trust_contract_version": CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION,
        }
        bundle_id = semantic_id("chesscom-month-bundle-v2", strict_identity)
        json_contracts = {
            game.source_game_id: {
                "base": (
                    game.canonical_game_url,
                    game.pgn_headers["White"].casefold(),
                    game.pgn_headers["Black"].casefold(),
                    game.pgn_headers["Result"],
                ),
                "mainline_hash": _normalized_mainline_hash(game.moves_text),
                "rules": game.rules,
                "variant": _pgn_variant_semantics(game.pgn_headers),
            }
            for game in json_month.games
        }
        pgn_contracts = {
            game.source_game_id: {
                "base": (
                    game.canonical_game_url,
                    game.pgn_headers["White"].casefold(),
                    game.pgn_headers["Black"].casefold(),
                    game.pgn_headers["Result"],
                ),
                "mainline_hash": _normalized_mainline_hash(game.moves_text),
                "variant": _pgn_variant_semantics(game.pgn_headers),
            }
            for game in pgn_month.games
        }
        legacy_agreed = {
            source_game_id: contract["base"]
            for source_game_id, contract in json_contracts.items()
        } == {
            source_game_id: contract["base"]
            for source_game_id, contract in pgn_contracts.items()
        }
        common_game_ids = sorted(json_contracts.keys() & pgn_contracts.keys())
        strict_agreed = (
            json_contracts.keys() == pgn_contracts.keys()
            and all(
                json_contracts[source_game_id]["base"]
                == pgn_contracts[source_game_id]["base"]
                and json_contracts[source_game_id]["mainline_hash"]
                == pgn_contracts[source_game_id]["mainline_hash"]
                and json_contracts[source_game_id]["rules"] == "chess"
                and json_contracts[source_game_id]["variant"] != "nonstandard"
                and pgn_contracts[source_game_id]["variant"] != "nonstandard"
                for source_game_id in common_game_ids
            )
        )
        legacy_terminal_disposition = "validated" if legacy_agreed else "divergent"
        legacy_terminal_reason = (
            "json_pgn_game_contracts_agree"
            if legacy_agreed
            else "json_pgn_game_contracts_differ"
        )
        legacy_terminal_detail = (
            f"paired {len(json_contracts)} JSON and {len(pgn_contracts)} "
            "PGN game contracts"
        )
        strict_terminal_disposition = "validated" if strict_agreed else "divergent"
        strict_terminal_reason = (
            "standard_json_pgn_normalized_mainlines_agree"
            if strict_agreed
            else "standard_json_pgn_normalized_mainlines_differ"
        )
        strict_terminal_detail = (
            f"evaluated {len(json_contracts)} JSON and {len(pgn_contracts)} "
            "PGN games under the standard normalized-mainline contract"
        )
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    """
                    INSERT OR IGNORE INTO chesscom_month_bundles_v2(
                        bundle_id, username, year, month, json_acquisition_id,
                        pgn_acquisition_id, json_parser_version,
                        pgn_parser_version, created_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        legacy_bundle_id,
                        json_month.username,
                        json_month.year,
                        json_month.month,
                        json_result.acquisition.acquisition_id,
                        pgn_result.acquisition.acquisition_id,
                        CHESSCOM_MONTH_JSON_PARSER_VERSION,
                        CHESSCOM_MONTH_PGN_PARSER_VERSION,
                        utc_text(assessed_at_utc),
                    ),
                )
                connection.execute(
                    """
                    INSERT OR IGNORE INTO chesscom_month_bundle_assessments_v2(
                        bundle_id, disposition, reason_code, assessor_version,
                        detail, assessed_at_utc
                    ) VALUES (?, 'candidate', ?, ?, ?, ?)
                    """,
                    (
                        legacy_bundle_id,
                        "parsed_month_members_available",
                        CHESSCOM_BUNDLE_ASSESSOR_VERSION,
                        "paired JSON and PGN members await contract agreement",
                        utc_text(assessed_at_utc),
                    ),
                )
                connection.execute(
                    """
                    INSERT OR IGNORE INTO chesscom_month_bundle_assessments_v2(
                        bundle_id, disposition, reason_code, assessor_version,
                        detail, assessed_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        legacy_bundle_id,
                        legacy_terminal_disposition,
                        legacy_terminal_reason,
                        CHESSCOM_BUNDLE_ASSESSOR_VERSION,
                        legacy_terminal_detail,
                        utc_text(assessed_at_utc),
                    ),
                )
                connection.execute(
                    """
                    INSERT OR IGNORE INTO chesscom_month_bundles_v3(
                        bundle_id, username, year, month, json_acquisition_id,
                        pgn_acquisition_id, json_parser_version,
                        pgn_parser_version, trust_contract_version,
                        created_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        bundle_id,
                        json_month.username,
                        json_month.year,
                        json_month.month,
                        json_result.acquisition.acquisition_id,
                        pgn_result.acquisition.acquisition_id,
                        CHESSCOM_MONTH_JSON_PARSER_VERSION,
                        CHESSCOM_MONTH_PGN_PARSER_VERSION,
                        CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION,
                        utc_text(assessed_at_utc),
                    ),
                )
                for source_game_id in common_game_ids:
                    json_contract = json_contracts[source_game_id]
                    pgn_contract = pgn_contracts[source_game_id]
                    connection.execute(
                        """
                        INSERT OR IGNORE INTO chesscom_month_bundle_games_v3(
                            bundle_id, source_game_id, json_mainline_hash,
                            pgn_mainline_hash, json_rules,
                            json_variant_semantics, pgn_variant_semantics
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            bundle_id,
                            source_game_id,
                            json_contract["mainline_hash"],
                            pgn_contract["mainline_hash"],
                            json_contract["rules"],
                            json_contract["variant"],
                            pgn_contract["variant"],
                        ),
                    )
                connection.execute(
                    """
                    INSERT OR IGNORE INTO chesscom_month_bundle_assessments_v3(
                        bundle_id, disposition, reason_code, assessor_version,
                        detail, assessed_at_utc
                    ) VALUES (?, 'candidate', ?, ?, ?, ?)
                    """,
                    (
                        bundle_id,
                        "strict_pair_contract_available",
                        CHESSCOM_STRICT_BUNDLE_ASSESSOR_VERSION,
                        "paired members await standard normalized-mainline agreement",
                        utc_text(assessed_at_utc),
                    ),
                )
                connection.execute(
                    """
                    INSERT OR IGNORE INTO chesscom_month_bundle_assessments_v3(
                        bundle_id, disposition, reason_code, assessor_version,
                        detail, assessed_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        bundle_id,
                        strict_terminal_disposition,
                        strict_terminal_reason,
                        CHESSCOM_STRICT_BUNDLE_ASSESSOR_VERSION,
                        strict_terminal_detail,
                        utc_text(assessed_at_utc),
                    ),
                )
        if not strict_agreed:
            raise ChessComConsistencyError(
                "Chess.com monthly JSON and PGN standard mainline contracts differed"
            )
        return bundle_id

    def require_validated_month_bundle(
        self,
        pgn_acquisition_id: str,
        *,
        pgn_parser_version: str = CHESSCOM_MONTH_PGN_PARSER_VERSION,
    ) -> str:
        require_nonempty(pgn_acquisition_id, "pgn_acquisition_id")
        require_nonempty(pgn_parser_version, "pgn_parser_version")
        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT b.bundle_id
                FROM chesscom_month_bundles_v3 AS b
                WHERE b.pgn_acquisition_id = ?
                  AND b.pgn_parser_version = ?
                  AND b.trust_contract_version = ?
                  AND EXISTS (
                    SELECT 1 FROM chesscom_parsed_observations_v2 AS p
                    WHERE p.acquisition_id = b.pgn_acquisition_id
                      AND p.parser_version = b.pgn_parser_version
                      AND p.response_kind = 'month_pgn'
                  )
                  AND EXISTS (
                    SELECT 1 FROM chesscom_month_bundle_assessments_v3 AS a
                    WHERE a.bundle_id = b.bundle_id
                      AND a.disposition = 'validated'
                      AND a.assessor_version = ?
                  )
                  AND NOT EXISTS (
                    SELECT 1 FROM chesscom_month_bundle_assessments_v3 AS a
                    WHERE a.bundle_id = b.bundle_id
                      AND a.disposition = 'divergent'
                  )
                  AND EXISTS (
                    SELECT 1 FROM chesscom_month_bundle_games_v3 AS c
                    WHERE c.bundle_id = b.bundle_id
                  )
                  AND NOT EXISTS (
                    SELECT 1 FROM chesscom_month_bundle_games_v3 AS c
                    WHERE c.bundle_id = b.bundle_id
                      AND (
                        c.json_mainline_hash <> c.pgn_mainline_hash
                        OR c.json_rules <> 'chess'
                        OR c.json_variant_semantics = 'nonstandard'
                        OR c.pgn_variant_semantics = 'nonstandard'
                      )
                  )
                ORDER BY b.bundle_id
                LIMIT 1
                """,
                (
                    pgn_acquisition_id,
                    pgn_parser_version,
                    CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION,
                    CHESSCOM_STRICT_BUNDLE_ASSESSOR_VERSION,
                ),
            ).fetchone()
        if row is None:
            raise LedgerConflictError(
                "Chess.com PGN is not part of a strict validated JSON/PGN month bundle"
            )
        return str(row["bundle_id"])


class ChessComCollector:
    """Preserve, classify, retry once on 429, then normalize serially."""

    def __init__(
        self,
        client: ChessComHttpClient,
        store: ChessComEvidenceStore,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        sleeper: Callable[[float], None] = time.sleep,
        max_attempts: int = MAX_ATTEMPTS,
    ) -> None:
        if not 1 <= max_attempts <= MAX_ATTEMPTS:
            raise ValueError("max_attempts is outside the bounded retry contract")
        self.client = client
        self.store = store
        self.clock = clock
        self.sleeper = sleeper
        self.max_attempts = max_attempts

    def collect(self, request_contract: ChessComRequest) -> ChessComCollectedResponse:
        for attempt in range(1, self.max_attempts + 1):
            response = self.client.fetch_once(request_contract, attempt=attempt)
            retrieved_at = self.clock()
            require_utc(retrieved_at, "collector clock")
            acquisition = self.store.preserve(response, retrieved_at_utc=retrieved_at)
            disposition, reason = classify_chesscom_response(response)
            if disposition == "blocked":
                self.store.assess(
                    acquisition,
                    disposition="blocked",
                    reason_code=reason,
                    classifier_version=CHESSCOM_CLASSIFIER_VERSION,
                    detail="Chess.com response was preserved but is not eligible for parsing",
                    assessed_at_utc=retrieved_at,
                )
                if response.status_code == 429 and attempt < self.max_attempts:
                    self.sleeper(
                        chesscom_retry_delay_seconds(
                            response.retry_after, now_utc=retrieved_at
                        )
                    )
                    continue
                if response.status_code == 429:
                    raise ChessComResponseError(
                        "Chess.com returned HTTP 429 after the bounded retry"
                    )
                raise ChessComResponseError(
                    "Chess.com response was preserved but blocked"
                )
            self.store.assess(
                acquisition,
                disposition="candidate",
                reason_code=reason,
                classifier_version=CHESSCOM_CLASSIFIER_VERSION,
                detail="official Chess.com PubAPI response preserved before parsing",
                assessed_at_utc=retrieved_at,
            )
            try:
                parsed = parse_chesscom_response(response)
            except ChessComParseError:
                self.store.assess(
                    acquisition,
                    disposition="parser_error",
                    reason_code="strict_chesscom_parser_rejected",
                    classifier_version={
                        ChessComRequestKind.ARCHIVE_INDEX_JSON: (
                            CHESSCOM_ARCHIVE_INDEX_PARSER_VERSION
                        ),
                        ChessComRequestKind.MONTH_JSON: CHESSCOM_MONTH_JSON_PARSER_VERSION,
                        ChessComRequestKind.MONTH_PGN: CHESSCOM_MONTH_PGN_PARSER_VERSION,
                    }[request_contract.kind],
                    detail="preserved Chess.com response failed strict parsing",
                    assessed_at_utc=retrieved_at,
                )
                raise
            parser_version = {
                ChessComRequestKind.ARCHIVE_INDEX_JSON: (
                    CHESSCOM_ARCHIVE_INDEX_PARSER_VERSION
                ),
                ChessComRequestKind.MONTH_JSON: CHESSCOM_MONTH_JSON_PARSER_VERSION,
                ChessComRequestKind.MONTH_PGN: CHESSCOM_MONTH_PGN_PARSER_VERSION,
            }[request_contract.kind]
            item_count = (
                len(parsed.months)
                if isinstance(parsed, ChessComArchiveIndex)
                else len(parsed.games)
            )
            self.store.assess(
                acquisition,
                disposition="validated",
                reason_code="strict_chesscom_response_validated",
                classifier_version=parser_version,
                detail=f"validated {item_count} Chess.com archive items",
                assessed_at_utc=retrieved_at,
            )
            self.store.record(acquisition, parsed, parsed_at_utc=retrieved_at)
            return ChessComCollectedResponse(acquisition, parsed, attempt)
        raise AssertionError("bounded attempt loop did not return")

    def collect_latest_months(
        self, username: str, *, month_count: int
    ) -> ChessComPlayerIngest:
        if isinstance(month_count, bool) or not isinstance(month_count, int):
            raise DomainValidationError("month_count must be an integer")
        if not 1 <= month_count <= 24:
            raise DomainValidationError("month_count must be between 1 and 24")
        index = self.collect(ChessComRequest.archives(username))
        assert isinstance(index.parsed, ChessComArchiveIndex)
        if not index.parsed.months:
            raise ChessComResponseError("Chess.com archive index contained no months")
        selected = index.parsed.months[-month_count:]
        bundles: list[ChessComMonthBundle] = []
        request_count = index.attempts
        for archive_month in selected:
            json_result = self.collect(
                ChessComRequest.month_json(username, archive_month.year, archive_month.month)
            )
            pgn_result = self.collect(
                ChessComRequest.month_pgn(username, archive_month.year, archive_month.month)
            )
            request_count += json_result.attempts + pgn_result.attempts
            assert isinstance(json_result.parsed, ChessComMonthlyJson)
            assert isinstance(pgn_result.parsed, ChessComMonthlyPgn)
            bundle_id = self.store.record_month_bundle(
                json_result,
                pgn_result,
                assessed_at_utc=self.clock(),
            )
            bundles.append(
                ChessComMonthBundle(
                    bundle_id, archive_month, json_result, pgn_result
                )
            )
        return ChessComPlayerIngest(index, tuple(bundles), request_count)


def load_validated_chesscom_pgn(
    store: ChessComEvidenceStore, acquisition_id: str
) -> bytes:
    """Return exact validated monthly PGN bytes for offline tactical extraction."""

    acquisition = store.acquisitions.get(acquisition_id)
    if acquisition.source_kind != "chesscom_player_month_pgn":
        raise LedgerConflictError("acquisition is not a Chess.com monthly PGN")
    store.acquisitions.require_validated(acquisition)
    store.require_validated_month_bundle(acquisition_id)
    return store.acquisitions.load_raw(acquisition)


def load_validated_chesscom_pgn_read_only(
    database_path: Path,
    acquisition_id: str,
    *,
    pgn_parser_version: str = CHESSCOM_MONTH_PGN_PARSER_VERSION,
) -> bytes:
    """Load exact paired PGN evidence without migrations or filesystem writes."""

    require_nonempty(acquisition_id, "acquisition_id")
    require_nonempty(pgn_parser_version, "pgn_parser_version")
    if not database_path.is_file():
        raise ChessComResponseError(f"ledger does not exist: {database_path}")
    uri = database_path.resolve().as_uri() + "?mode=ro"
    try:
        connection = sqlite3.connect(uri, uri=True)
        with closing(connection):
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA query_only = ON")
            row = connection.execute(
                """
                SELECT o.content_hash, o.raw_content_path
                FROM source_observations_v2 AS o
                JOIN chesscom_month_bundles_v3 AS b
                  ON b.pgn_acquisition_id = o.acquisition_id
                 AND b.pgn_parser_version = ?
                 AND b.trust_contract_version = ?
                JOIN chesscom_parsed_observations_v2 AS p
                  ON p.acquisition_id = b.pgn_acquisition_id
                 AND p.parser_version = b.pgn_parser_version
                 AND p.response_kind = 'month_pgn'
                WHERE o.acquisition_id = ?
                  AND o.source_kind = 'chesscom_player_month_pgn'
                  AND o.status_code = 200
                  AND o.normalized_content_type IN (
                    'application/x-chess-pgn', 'application/vnd.chess-pgn'
                  )
                  AND EXISTS (
                    SELECT 1 FROM source_observation_assessments_v2 AS s
                    WHERE s.acquisition_id = o.acquisition_id
                      AND s.disposition = 'validated'
                  )
                  AND NOT EXISTS (
                    SELECT 1 FROM source_observation_assessments_v2 AS s
                    WHERE s.acquisition_id = o.acquisition_id
                      AND s.disposition = 'blocked'
                  )
                  AND EXISTS (
                    SELECT 1 FROM chesscom_month_bundle_assessments_v3 AS a
                    WHERE a.bundle_id = b.bundle_id
                      AND a.disposition = 'validated'
                      AND a.assessor_version = ?
                  )
                  AND NOT EXISTS (
                    SELECT 1 FROM chesscom_month_bundle_assessments_v3 AS a
                    WHERE a.bundle_id = b.bundle_id
                      AND a.disposition = 'divergent'
                  )
                  AND EXISTS (
                    SELECT 1 FROM chesscom_month_bundle_games_v3 AS c
                    WHERE c.bundle_id = b.bundle_id
                  )
                  AND NOT EXISTS (
                    SELECT 1 FROM chesscom_month_bundle_games_v3 AS c
                    WHERE c.bundle_id = b.bundle_id
                      AND (
                        c.json_mainline_hash <> c.pgn_mainline_hash
                        OR c.json_rules <> 'chess'
                        OR c.json_variant_semantics = 'nonstandard'
                        OR c.pgn_variant_semantics = 'nonstandard'
                      )
                  )
                ORDER BY b.bundle_id
                LIMIT 1
                """,
                (
                    pgn_parser_version,
                    CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION,
                    acquisition_id,
                    CHESSCOM_STRICT_BUNDLE_ASSESSOR_VERSION,
                ),
            ).fetchone()
    except sqlite3.Error:
        raise LedgerConflictError(
            "ledger has no read-only validated Chess.com month bundle"
        ) from None
    if row is None:
        raise LedgerConflictError(
            "Chess.com PGN is not part of an exact strict validated parser-version bundle"
        )
    content_hash = str(row["content_hash"])
    if not _CONTENT_HASH_RE.fullmatch(content_hash):
        raise LedgerConflictError("Chess.com PGN evidence hash is malformed")
    relative_path = Path("raw") / "sha256" / content_hash[:2] / f"{content_hash}.bin"
    if str(row["raw_content_path"]) != str(relative_path):
        raise LedgerConflictError("Chess.com PGN evidence path is not content-addressed")
    evidence_root = database_path.parent / f"{database_path.name}.evidence"
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY"):
        raise ChessComResponseError(
            "Chess.com PGN evidence requires direct no-follow filesystem reads"
        )
    common_flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | os.O_NOFOLLOW
    directory_flags = common_flags | os.O_DIRECTORY
    file_flags = common_flags | getattr(os, "O_NONBLOCK", 0)
    descriptors: list[int] = []
    try:
        current = os.open(evidence_root, directory_flags)
        descriptors.append(current)
        for component in relative_path.parts[:-1]:
            current = os.open(component, directory_flags, dir_fd=current)
            descriptors.append(current)
        raw_descriptor = os.open(
            relative_path.name,
            file_flags,
            dir_fd=current,
        )
        descriptors.append(raw_descriptor)
        initial = os.fstat(raw_descriptor)
        if (
            not stat.S_ISREG(initial.st_mode)
            or not 1 <= initial.st_size <= MAX_RESPONSE_BYTES
        ):
            raise ChessComResponseError(
                "Chess.com PGN evidence bytes are missing or excessive"
            )
        remaining = initial.st_size
        chunks: list[bytes] = []
        digest = hashlib.sha256()
        while remaining:
            chunk = os.read(raw_descriptor, min(64 * 1024, remaining))
            if not chunk:
                raise LedgerConflictError(
                    "Chess.com PGN evidence changed during verification"
                )
            chunks.append(chunk)
            digest.update(chunk)
            remaining -= len(chunk)
        final = os.fstat(raw_descriptor)
        if (
            os.read(raw_descriptor, 1)
            or not stat.S_ISREG(final.st_mode)
            or (
                initial.st_dev,
                initial.st_ino,
                initial.st_size,
                initial.st_mtime_ns,
                initial.st_ctime_ns,
            )
            != (
                final.st_dev,
                final.st_ino,
                final.st_size,
                final.st_mtime_ns,
                final.st_ctime_ns,
            )
        ):
            raise LedgerConflictError(
                "Chess.com PGN evidence changed during verification"
            )
        body = b"".join(chunks)
        if digest.hexdigest() != content_hash:
            raise LedgerConflictError("Chess.com PGN evidence failed hash verification")
    except (ChessComResponseError, LedgerConflictError):
        raise
    except OSError:
        raise ChessComResponseError("Chess.com PGN evidence bytes are unavailable") from None
    finally:
        for descriptor in reversed(descriptors):
            try:
                os.close(descriptor)
            except OSError:
                pass
    return body


def plan_validated_chesscom_pgn_export(
    database_path: Path,
    acquisition_id: str,
    output_path: Path,
) -> ChessComPgnExportPlan:
    body = load_validated_chesscom_pgn_read_only(database_path, acquisition_id)
    return ChessComPgnExportPlan(
        acquisition_id=acquisition_id,
        byte_count=len(body),
        content_hash=hashlib.sha256(body).hexdigest(),
        output_path=output_path,
        would_create_output=not output_path.exists(),
    )


def write_validated_chesscom_pgn(
    database_path: Path,
    acquisition_id: str,
    output_path: Path,
) -> tuple[int, str]:
    """Atomically create, but never overwrite, an exact validated PGN file."""

    body = load_validated_chesscom_pgn_read_only(database_path, acquisition_id)
    if not output_path.parent.is_dir():
        raise ChessComResponseError(
            f"PGN output directory does not exist: {output_path.parent}"
        )
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.", dir=output_path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(body)
            output.flush()
            os.fsync(output.fileno())
        os.chmod(temporary_path, 0o600)
        try:
            os.link(temporary_path, output_path)
        except FileExistsError:
            raise ChessComResponseError(
                f"PGN output already exists: {output_path}"
            ) from None
        directory = os.open(output_path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary_path.unlink(missing_ok=True)
    return len(body), hashlib.sha256(body).hexdigest()


def read_chesscom_game_rows(
    database_path: Path, *, acquisition_id: str | None = None
) -> tuple[dict[str, object], ...]:
    """Read only JSON game versions admitted by validated month bundles."""

    if not database_path.is_file():
        raise ChessComResponseError(f"ledger does not exist: {database_path}")
    acquisition_filter = "AND g.acquisition_id = ?" if acquisition_id else ""
    parameters = (
        CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION,
        CHESSCOM_STRICT_BUNDLE_ASSESSOR_VERSION,
        *((acquisition_id,) if acquisition_id else ()),
    )
    uri = database_path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        try:
            rows = connection.execute(
                f"""
                SELECT g.* FROM chesscom_month_json_games_v2 AS g
                WHERE EXISTS (
                    SELECT 1
                    FROM chesscom_month_bundles_v3 AS b
                    JOIN chesscom_month_bundle_games_v3 AS c
                      ON c.bundle_id = b.bundle_id
                     AND c.source_game_id = g.source_game_id
                    WHERE b.json_acquisition_id = g.acquisition_id
                      AND b.json_parser_version = g.parser_version
                      AND b.trust_contract_version = ?
                      AND c.json_mainline_hash = c.pgn_mainline_hash
                      AND c.json_rules = 'chess'
                      AND c.json_variant_semantics <> 'nonstandard'
                      AND c.pgn_variant_semantics <> 'nonstandard'
                      AND EXISTS (
                        SELECT 1 FROM chesscom_month_bundle_assessments_v3 AS a
                        WHERE a.bundle_id = b.bundle_id
                          AND a.disposition = 'validated'
                          AND a.assessor_version = ?
                      )
                      AND NOT EXISTS (
                        SELECT 1 FROM chesscom_month_bundle_assessments_v3 AS a
                        WHERE a.bundle_id = b.bundle_id
                          AND a.disposition = 'divergent'
                      )
                )
                {acquisition_filter}
                ORDER BY g.end_time_utc, g.source_game_id, g.acquisition_id
                """,
                parameters,
            ).fetchall()
        except sqlite3.OperationalError as exc:
            raise ChessComResponseError("ledger has no Chess.com archive migration") from exc
    return tuple(dict(row) for row in rows)


def read_chesscom_player_game_ids(
    database_path: Path,
    *,
    username: str,
    max_rows: int,
) -> tuple[str, ...]:
    """Read a bounded distinct strict-v3 game-ID set for one player."""

    player = require_nonempty(username, "username").casefold()
    if (
        isinstance(max_rows, bool)
        or not isinstance(max_rows, int)
        or not 1 <= max_rows <= 100_001
    ):
        raise DomainValidationError("max_rows must be between 1 and 100001")
    if not database_path.is_file():
        raise ChessComResponseError(f"ledger does not exist: {database_path}")
    uri = database_path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        try:
            rows = connection.execute(
                """
                SELECT DISTINCT g.source_game_id
                FROM chesscom_month_json_games_v2 AS g
                WHERE g.username = ? COLLATE NOCASE
                  AND EXISTS (
                    SELECT 1
                    FROM chesscom_month_bundles_v3 AS b
                    JOIN chesscom_month_bundle_games_v3 AS c
                      ON c.bundle_id = b.bundle_id
                     AND c.source_game_id = g.source_game_id
                    WHERE b.json_acquisition_id = g.acquisition_id
                      AND b.json_parser_version = g.parser_version
                      AND b.trust_contract_version = ?
                      AND c.json_mainline_hash = c.pgn_mainline_hash
                      AND c.json_rules = 'chess'
                      AND c.json_variant_semantics <> 'nonstandard'
                      AND c.pgn_variant_semantics <> 'nonstandard'
                      AND EXISTS (
                        SELECT 1 FROM chesscom_month_bundle_assessments_v3 AS a
                        WHERE a.bundle_id = b.bundle_id
                          AND a.disposition = 'validated'
                          AND a.assessor_version = ?
                      )
                      AND NOT EXISTS (
                        SELECT 1 FROM chesscom_month_bundle_assessments_v3 AS a
                        WHERE a.bundle_id = b.bundle_id
                          AND a.disposition = 'divergent'
                      )
                  )
                ORDER BY g.source_game_id
                LIMIT ?
                """,
                (
                    player,
                    CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION,
                    CHESSCOM_STRICT_BUNDLE_ASSESSOR_VERSION,
                    max_rows,
                ),
            ).fetchall()
        except sqlite3.OperationalError as exc:
            raise ChessComResponseError(
                "ledger has no Chess.com archive migration"
            ) from exc
    return tuple(str(row["source_game_id"]) for row in rows)
