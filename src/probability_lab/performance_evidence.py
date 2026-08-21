"""Append-only, resumable Stockfish performance evidence for strict Chess.com v3."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Callable, Sequence

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.chesscom import (
    CHESSCOM_MONTH_JSON_PARSER_VERSION,
    CHESSCOM_MONTH_PGN_PARSER_VERSION,
    CHESSCOM_STRICT_BUNDLE_ASSESSOR_VERSION,
    CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION,
)
from probability_lab.domain import parse_utc_text, require_nonempty, require_utc, utc_text
from probability_lab.ledger import LedgerConflictError, LedgerNotFoundError
from probability_lab.performance import (
    MAX_PERFORMANCE_BATCH_GAMES,
    MAX_PERFORMANCE_GAME_OFFSET,
    PERFORMANCE_ADAPTER_VERSION,
    PERFORMANCE_CONTRACT_VERSION,
    PerformanceBatchAnalysis,
    PerformanceEngineContract,
    PerformanceEvidenceError,
    PerformanceGameAnalysis,
    PerformancePositionEngine,
    PerformanceSourceSelector,
    ValidatedPerformanceSourceBundle,
    ValidatedPerformanceGame,
    analyse_performance_games,
    derive_performance_game,
    performance_game_fingerprint,
    read_validated_performance_games,
    read_validated_performance_source_bundle,
)
from probability_lab.performance_persistence_contracts import (
    DEFAULT_PERFORMANCE_PERSISTENCE_POLICY_V2,
    PERFORMANCE_PERSISTENCE_CONTRACT_VERSION,
    PerformancePersistencePolicyV2,
    PerformanceSourcePersistenceReceipt,
    build_performance_source_persistence_receipt,
    performance_source_run_id,
)


PERFORMANCE_MIGRATION_ID = "2026-08-15-player-performance-evidence-v1"
PERFORMANCE_SOURCE_PERSISTENCE_MIGRATION_ID = (
    "2026-08-20-player-performance-source-persistence-v2"
)
MAX_PERFORMANCE_DATASET_IDS = 256
MAX_PERFORMANCE_DATASET_ROWS = 10_000


_MIGRATION = r"""
CREATE TABLE performance_engine_configs_v1 (
    config_id TEXT PRIMARY KEY,
    contract_version TEXT NOT NULL,
    adapter_version TEXT NOT NULL,
    engine_name TEXT NOT NULL,
    engine_author TEXT NOT NULL,
    engine_binary_sha256 TEXT NOT NULL CHECK(
        length(engine_binary_sha256) = 64
        AND engine_binary_sha256 NOT GLOB '*[^0-9a-f]*'
    ),
    engine_resolved_path TEXT NOT NULL,
    node_limit INTEGER NOT NULL CHECK(node_limit BETWEEN 1000 AND 1000000),
    threads INTEGER NOT NULL CHECK(threads = 1),
    hash_mebibytes INTEGER NOT NULL CHECK(hash_mebibytes BETWEEN 1 AND 1024),
    wdl_loss_thresholds_json TEXT NOT NULL,
    winning_expectation_millionths INTEGER NOT NULL CHECK(
        winning_expectation_millionths BETWEEN 500000 AND 1000000
    ),
    content_hash TEXT NOT NULL
) STRICT;

CREATE TABLE performance_analysis_runs_v1 (
    run_id TEXT PRIMARY KEY,
    config_id TEXT NOT NULL REFERENCES performance_engine_configs_v1(config_id),
    bundle_id TEXT NOT NULL REFERENCES chesscom_month_bundles_v3(bundle_id),
    username TEXT NOT NULL,
    json_acquisition_id TEXT NOT NULL REFERENCES source_observations_v2(acquisition_id),
    pgn_acquisition_id TEXT NOT NULL REFERENCES source_observations_v2(acquisition_id),
    json_parser_version TEXT NOT NULL,
    pgn_parser_version TEXT NOT NULL,
    trust_contract_version TEXT NOT NULL,
    source_adapter_version TEXT NOT NULL,
    requested_game_offset INTEGER NOT NULL CHECK(requested_game_offset >= 0),
    requested_max_games INTEGER NOT NULL CHECK(requested_max_games BETWEEN 1 AND 100),
    game_count INTEGER NOT NULL CHECK(game_count BETWEEN 1 AND 100),
    position_count INTEGER NOT NULL CHECK(position_count >= game_count * 3),
    transition_count INTEGER NOT NULL CHECK(transition_count >= game_count * 2),
    recorded_at_utc TEXT NOT NULL,
    content_hash TEXT NOT NULL
) STRICT;

CREATE TABLE performance_games_v1 (
    run_id TEXT NOT NULL REFERENCES performance_analysis_runs_v1(run_id),
    source_game_id TEXT NOT NULL,
    source_game_fingerprint TEXT NOT NULL CHECK(
        length(source_game_fingerprint) = 64
        AND source_game_fingerprint NOT GLOB '*[^0-9a-f]*'
    ),
    canonical_game_url TEXT NOT NULL,
    start_time_utc TEXT NOT NULL,
    end_time_utc TEXT NOT NULL,
    ratings_available_at_utc TEXT NOT NULL CHECK(ratings_available_at_utc = end_time_utc),
    start_time_source TEXT NOT NULL,
    rated INTEGER NOT NULL CHECK(rated IN (0, 1)),
    rules TEXT NOT NULL CHECK(rules = 'chess'),
    time_class TEXT NOT NULL,
    time_control TEXT NOT NULL,
    white_username TEXT NOT NULL,
    white_rating_postgame_observed INTEGER NOT NULL CHECK(
        white_rating_postgame_observed BETWEEN 1 AND 9999
    ),
    black_username TEXT NOT NULL,
    black_rating_postgame_observed INTEGER NOT NULL CHECK(
        black_rating_postgame_observed BETWEEN 1 AND 9999
    ),
    result TEXT NOT NULL CHECK(result IN ('1-0', '0-1', '1/2-1/2')),
    requested_player_color TEXT NOT NULL CHECK(requested_player_color IN ('white', 'black')),
    moves_json TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    PRIMARY KEY(run_id, source_game_id)
) STRICT;

CREATE TABLE performance_positions_v1 (
    run_id TEXT NOT NULL,
    source_game_id TEXT NOT NULL,
    position_index INTEGER NOT NULL CHECK(position_index >= 0),
    fen TEXT NOT NULL,
    side_to_move TEXT NOT NULL CHECK(side_to_move IN ('white', 'black')),
    score_kind TEXT NOT NULL CHECK(
        score_kind IN ('cp', 'mate', 'terminal_mate', 'terminal_draw')
    ),
    centipawns_white INTEGER,
    mate_for_white INTEGER,
    wdl_white_win INTEGER NOT NULL CHECK(wdl_white_win BETWEEN 0 AND 1000),
    wdl_draw INTEGER NOT NULL CHECK(wdl_draw BETWEEN 0 AND 1000),
    wdl_white_loss INTEGER NOT NULL CHECK(wdl_white_loss BETWEEN 0 AND 1000),
    best_move_uci TEXT,
    depth INTEGER NOT NULL CHECK(depth >= 0),
    selective_depth INTEGER NOT NULL CHECK(selective_depth >= 0),
    nodes INTEGER NOT NULL CHECK(nodes >= 0),
    pv_uci TEXT NOT NULL,
    terminal INTEGER NOT NULL CHECK(terminal IN (0, 1)),
    content_hash TEXT NOT NULL,
    PRIMARY KEY(run_id, source_game_id, position_index),
    FOREIGN KEY(run_id, source_game_id)
        REFERENCES performance_games_v1(run_id, source_game_id),
    CHECK(wdl_white_win + wdl_draw + wdl_white_loss = 1000),
    CHECK(
        (terminal = 0 AND score_kind IN ('cp', 'mate') AND best_move_uci IS NOT NULL)
        OR
        (terminal = 1 AND score_kind IN ('terminal_mate', 'terminal_draw')
         AND best_move_uci IS NULL)
    )
) STRICT;

CREATE TABLE performance_move_transitions_v1 (
    run_id TEXT NOT NULL,
    source_game_id TEXT NOT NULL,
    ply INTEGER NOT NULL CHECK(ply >= 1),
    played_move_uci TEXT NOT NULL,
    mover TEXT NOT NULL CHECK(mover IN ('white', 'black')),
    expected_before_millionths INTEGER NOT NULL CHECK(
        expected_before_millionths BETWEEN 0 AND 1000000
    ),
    expected_after_millionths INTEGER NOT NULL CHECK(
        expected_after_millionths BETWEEN 0 AND 1000000
    ),
    wdl_loss_millionths INTEGER NOT NULL CHECK(
        wdl_loss_millionths BETWEEN 0 AND 1000000
    ),
    centipawn_loss INTEGER CHECK(centipawn_loss >= 0),
    missed_winning_advantage INTEGER NOT NULL CHECK(missed_winning_advantage IN (0, 1)),
    missed_forced_mate INTEGER NOT NULL CHECK(missed_forced_mate IN (0, 1)),
    content_hash TEXT NOT NULL,
    PRIMARY KEY(run_id, source_game_id, ply),
    FOREIGN KEY(run_id, source_game_id)
        REFERENCES performance_games_v1(run_id, source_game_id)
) STRICT;

CREATE TABLE performance_player_game_aggregates_v1 (
    run_id TEXT NOT NULL,
    source_game_id TEXT NOT NULL,
    player_color TEXT NOT NULL CHECK(player_color IN ('white', 'black')),
    player_username TEXT NOT NULL,
    opponent_username TEXT NOT NULL,
    move_count INTEGER NOT NULL CHECK(move_count >= 1),
    mean_wdl_loss_millionths REAL NOT NULL CHECK(mean_wdl_loss_millionths >= 0.0),
    max_wdl_loss_millionths INTEGER NOT NULL CHECK(
        max_wdl_loss_millionths BETWEEN 0 AND 1000000
    ),
    p90_wdl_loss_millionths INTEGER NOT NULL CHECK(
        p90_wdl_loss_millionths BETWEEN 0 AND 1000000
    ),
    mean_centipawn_loss REAL,
    max_centipawn_loss INTEGER,
    wdl_loss_threshold_counts_json TEXT NOT NULL,
    missed_winning_advantages INTEGER NOT NULL CHECK(missed_winning_advantages >= 0),
    missed_forced_mates INTEGER NOT NULL CHECK(missed_forced_mates >= 0),
    content_hash TEXT NOT NULL,
    PRIMARY KEY(run_id, source_game_id, player_color),
    FOREIGN KEY(run_id, source_game_id)
        REFERENCES performance_games_v1(run_id, source_game_id),
    CHECK(
        (mean_centipawn_loss IS NULL AND max_centipawn_loss IS NULL)
        OR
        (mean_centipawn_loss >= 0.0 AND max_centipawn_loss >= 0)
    )
) STRICT;

CREATE TABLE performance_completed_games_v1 (
    config_id TEXT NOT NULL REFERENCES performance_engine_configs_v1(config_id),
    bundle_id TEXT NOT NULL,
    source_game_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    PRIMARY KEY(config_id, bundle_id, source_game_id),
    FOREIGN KEY(bundle_id, source_game_id)
        REFERENCES chesscom_month_bundle_games_v3(bundle_id, source_game_id),
    FOREIGN KEY(run_id, source_game_id)
        REFERENCES performance_games_v1(run_id, source_game_id)
) STRICT;

CREATE INDEX performance_runs_source_order_v1
ON performance_analysis_runs_v1(
    json_acquisition_id, config_id, requested_game_offset, run_id
);
CREATE INDEX performance_games_chronology_v1
ON performance_games_v1(start_time_utc, end_time_utc, source_game_id, run_id);
CREATE INDEX performance_player_chronology_v1
ON performance_player_game_aggregates_v1(player_username, source_game_id, run_id);

CREATE TRIGGER performance_run_requires_exact_v3_source_v1
BEFORE INSERT ON performance_analysis_runs_v1
WHEN NOT EXISTS (
    SELECT 1
    FROM chesscom_month_bundles_v3 AS b
    WHERE b.bundle_id = NEW.bundle_id
      AND b.username = NEW.username COLLATE NOCASE
      AND b.json_acquisition_id = NEW.json_acquisition_id
      AND b.pgn_acquisition_id = NEW.pgn_acquisition_id
      AND b.json_parser_version = NEW.json_parser_version
      AND b.pgn_parser_version = NEW.pgn_parser_version
      AND b.trust_contract_version = NEW.trust_contract_version
      AND EXISTS (
        SELECT 1 FROM chesscom_month_bundle_assessments_v3 AS a
        WHERE a.bundle_id = b.bundle_id
          AND a.disposition = 'validated'
          AND a.assessor_version = 'chesscom-json-pgn-pair-v2'
      )
      AND NOT EXISTS (
        SELECT 1 FROM chesscom_month_bundle_assessments_v3 AS a
        WHERE a.bundle_id = b.bundle_id AND a.disposition = 'divergent'
      )
      AND EXISTS (
        SELECT 1 FROM source_observation_assessments_v2 AS a
        WHERE a.acquisition_id = b.json_acquisition_id AND a.disposition = 'validated'
      )
      AND NOT EXISTS (
        SELECT 1 FROM source_observation_assessments_v2 AS a
        WHERE a.acquisition_id = b.json_acquisition_id AND a.disposition = 'blocked'
      )
      AND EXISTS (
        SELECT 1 FROM source_observation_assessments_v2 AS a
        WHERE a.acquisition_id = b.pgn_acquisition_id AND a.disposition = 'validated'
      )
      AND NOT EXISTS (
        SELECT 1 FROM source_observation_assessments_v2 AS a
        WHERE a.acquisition_id = b.pgn_acquisition_id AND a.disposition = 'blocked'
      )
)
BEGIN SELECT RAISE(ABORT, 'performance run requires exact validated Chess.com v3 trust'); END;

CREATE TRIGGER performance_game_requires_bundle_member_v1
BEFORE INSERT ON performance_games_v1
WHEN NOT EXISTS (
    SELECT 1
    FROM performance_analysis_runs_v1 AS r
    JOIN chesscom_month_bundle_games_v3 AS c
      ON c.bundle_id = r.bundle_id AND c.source_game_id = NEW.source_game_id
    JOIN chesscom_month_json_games_v2 AS g
      ON g.acquisition_id = r.json_acquisition_id
     AND g.parser_version = r.json_parser_version
     AND g.source_game_id = NEW.source_game_id
    JOIN chesscom_month_pgn_games_v2 AS p
      ON p.acquisition_id = r.pgn_acquisition_id
     AND p.parser_version = r.pgn_parser_version
     AND p.source_game_id = NEW.source_game_id
    WHERE r.run_id = NEW.run_id
      AND c.json_mainline_hash = c.pgn_mainline_hash
      AND c.json_rules = 'chess'
      AND c.json_variant_semantics <> 'nonstandard'
      AND c.pgn_variant_semantics <> 'nonstandard'
      AND g.canonical_game_url = NEW.canonical_game_url
      AND p.canonical_game_url = NEW.canonical_game_url
)
BEGIN SELECT RAISE(ABORT, 'performance game requires an exact standard bundle member'); END;

CREATE TRIGGER performance_completion_config_matches_run_v1
BEFORE INSERT ON performance_completed_games_v1
WHEN NOT EXISTS (
    SELECT 1 FROM performance_analysis_runs_v1
    WHERE run_id = NEW.run_id
      AND config_id = NEW.config_id
      AND bundle_id = NEW.bundle_id
)
BEGIN SELECT RAISE(ABORT, 'performance completion does not match its run'); END;

CREATE TRIGGER performance_engine_configs_v1_append_only_update
BEFORE UPDATE ON performance_engine_configs_v1
BEGIN SELECT RAISE(ABORT, 'performance engine configs are append-only'); END;
CREATE TRIGGER performance_engine_configs_v1_append_only_delete
BEFORE DELETE ON performance_engine_configs_v1
BEGIN SELECT RAISE(ABORT, 'performance engine configs are append-only'); END;
CREATE TRIGGER performance_analysis_runs_v1_append_only_update
BEFORE UPDATE ON performance_analysis_runs_v1
BEGIN SELECT RAISE(ABORT, 'performance analysis runs are append-only'); END;
CREATE TRIGGER performance_analysis_runs_v1_append_only_delete
BEFORE DELETE ON performance_analysis_runs_v1
BEGIN SELECT RAISE(ABORT, 'performance analysis runs are append-only'); END;
CREATE TRIGGER performance_games_v1_append_only_update
BEFORE UPDATE ON performance_games_v1
BEGIN SELECT RAISE(ABORT, 'performance games are append-only'); END;
CREATE TRIGGER performance_games_v1_append_only_delete
BEFORE DELETE ON performance_games_v1
BEGIN SELECT RAISE(ABORT, 'performance games are append-only'); END;
CREATE TRIGGER performance_positions_v1_append_only_update
BEFORE UPDATE ON performance_positions_v1
BEGIN SELECT RAISE(ABORT, 'performance positions are append-only'); END;
CREATE TRIGGER performance_positions_v1_append_only_delete
BEFORE DELETE ON performance_positions_v1
BEGIN SELECT RAISE(ABORT, 'performance positions are append-only'); END;
CREATE TRIGGER performance_move_transitions_v1_append_only_update
BEFORE UPDATE ON performance_move_transitions_v1
BEGIN SELECT RAISE(ABORT, 'performance transitions are append-only'); END;
CREATE TRIGGER performance_move_transitions_v1_append_only_delete
BEFORE DELETE ON performance_move_transitions_v1
BEGIN SELECT RAISE(ABORT, 'performance transitions are append-only'); END;
CREATE TRIGGER performance_player_game_aggregates_v1_append_only_update
BEFORE UPDATE ON performance_player_game_aggregates_v1
BEGIN SELECT RAISE(ABORT, 'performance player aggregates are append-only'); END;
CREATE TRIGGER performance_player_game_aggregates_v1_append_only_delete
BEFORE DELETE ON performance_player_game_aggregates_v1
BEGIN SELECT RAISE(ABORT, 'performance player aggregates are append-only'); END;
CREATE TRIGGER performance_completed_games_v1_append_only_update
BEFORE UPDATE ON performance_completed_games_v1
BEGIN SELECT RAISE(ABORT, 'performance completions are append-only'); END;
CREATE TRIGGER performance_completed_games_v1_append_only_delete
BEFORE DELETE ON performance_completed_games_v1
BEGIN SELECT RAISE(ABORT, 'performance completions are append-only'); END;
"""


_SOURCE_PERSISTENCE_MIGRATION = f"""
CREATE TABLE performance_source_bundle_receipts_v2 (
    receipt_id TEXT PRIMARY KEY,
    bundle_id TEXT NOT NULL UNIQUE REFERENCES chesscom_month_bundles_v3(bundle_id),
    persistence_policy_id TEXT NOT NULL,
    registry_id TEXT NOT NULL,
    contract_id TEXT NOT NULL,
    json_parser_version TEXT NOT NULL,
    pgn_parser_version TEXT NOT NULL,
    trust_contract_version TEXT NOT NULL,
    assessor_version TEXT NOT NULL,
    source_replay_strategy TEXT NOT NULL,
    source_scope TEXT NOT NULL CHECK(source_scope IN ('full-month', 'standard-subset')),
    full_month_completeness_claimed INTEGER NOT NULL CHECK(
        full_month_completeness_claimed IN (0, 1)
    ),
    admitted_standard_game_count INTEGER NOT NULL CHECK(
        admitted_standard_game_count >= 1
    ),
    adapted_game_count INTEGER NOT NULL CHECK(adapted_game_count >= 1),
    excluded_game_count INTEGER NOT NULL CHECK(excluded_game_count >= 0),
    json_raw_game_count INTEGER NOT NULL CHECK(json_raw_game_count >= 1),
    pgn_raw_game_count INTEGER NOT NULL CHECK(pgn_raw_game_count >= 1),
    json_quarantined_game_count INTEGER NOT NULL CHECK(
        json_quarantined_game_count >= 0
    ),
    pgn_quarantined_game_count INTEGER NOT NULL CHECK(
        pgn_quarantined_game_count >= 0
    ),
    quarantined_source_game_count INTEGER NOT NULL CHECK(
        quarantined_source_game_count >= 0
    ),
    chronology_overlap_pair_count INTEGER NOT NULL CHECK(
        chronology_overlap_pair_count >= 0
    ),
    source_adapter_version TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    CHECK(adapted_game_count + excluded_game_count = admitted_standard_game_count),
    CHECK(json_raw_game_count = admitted_standard_game_count + json_quarantined_game_count),
    CHECK(pgn_raw_game_count = admitted_standard_game_count + pgn_quarantined_game_count)
) STRICT;

CREATE TABLE performance_source_exclusions_v2 (
    receipt_id TEXT NOT NULL REFERENCES performance_source_bundle_receipts_v2(receipt_id),
    source_game_id TEXT NOT NULL,
    canonical_game_url TEXT NOT NULL,
    start_time_utc TEXT NOT NULL,
    end_time_utc TEXT NOT NULL,
    reason_code TEXT NOT NULL CHECK(
        reason_code = 'unsupported_nonstandard_start_position'
    ),
    content_hash TEXT NOT NULL,
    PRIMARY KEY(receipt_id, source_game_id)
) STRICT;

CREATE TABLE performance_analysis_run_contracts_v2 (
    run_id TEXT PRIMARY KEY REFERENCES performance_analysis_runs_v1(run_id),
    source_bundle_receipt_id TEXT NOT NULL
        REFERENCES performance_source_bundle_receipts_v2(receipt_id),
    persistence_contract_version TEXT NOT NULL,
    persistence_policy_id TEXT NOT NULL,
    source_registry_id TEXT NOT NULL,
    source_contract_id TEXT NOT NULL,
    content_hash TEXT NOT NULL
) STRICT;

CREATE TRIGGER performance_source_receipt_requires_exact_bundle_v2
BEFORE INSERT ON performance_source_bundle_receipts_v2
WHEN NOT EXISTS (
    SELECT 1
      FROM chesscom_month_bundles_v3 AS b
     WHERE b.bundle_id = NEW.bundle_id
       AND b.json_parser_version = NEW.json_parser_version
       AND b.pgn_parser_version = NEW.pgn_parser_version
       AND b.trust_contract_version = NEW.trust_contract_version
       AND NEW.admitted_standard_game_count = (
           SELECT count(*) FROM chesscom_month_bundle_games_v3 AS g
            WHERE g.bundle_id = b.bundle_id
       )
       AND EXISTS (
           SELECT 1 FROM chesscom_month_bundle_assessments_v3 AS a
            WHERE a.bundle_id = b.bundle_id
              AND a.disposition = 'validated'
              AND a.assessor_version = NEW.assessor_version
       )
       AND NOT EXISTS (
           SELECT 1 FROM chesscom_month_bundle_assessments_v3 AS a
            WHERE a.bundle_id = b.bundle_id AND a.disposition = 'divergent'
       )
       AND EXISTS (
           SELECT 1 FROM source_observation_assessments_v2 AS a
            WHERE a.acquisition_id = b.json_acquisition_id
              AND a.disposition = 'validated'
       )
       AND NOT EXISTS (
           SELECT 1 FROM source_observation_assessments_v2 AS a
            WHERE a.acquisition_id = b.json_acquisition_id
              AND a.disposition = 'blocked'
       )
       AND EXISTS (
           SELECT 1 FROM source_observation_assessments_v2 AS a
            WHERE a.acquisition_id = b.pgn_acquisition_id
              AND a.disposition = 'validated'
       )
       AND NOT EXISTS (
           SELECT 1 FROM source_observation_assessments_v2 AS a
            WHERE a.acquisition_id = b.pgn_acquisition_id
              AND a.disposition = 'blocked'
       )
)
BEGIN SELECT RAISE(ABORT, 'performance source receipt requires exact validated source'); END;

DROP TRIGGER performance_run_requires_exact_v3_source_v1;
CREATE TRIGGER performance_run_requires_exact_v3_source_v1
BEFORE INSERT ON performance_analysis_runs_v1
WHEN NOT EXISTS (
    SELECT 1
    FROM chesscom_month_bundles_v3 AS b
    WHERE b.bundle_id = NEW.bundle_id
      AND b.username = NEW.username COLLATE NOCASE
      AND b.json_acquisition_id = NEW.json_acquisition_id
      AND b.pgn_acquisition_id = NEW.pgn_acquisition_id
      AND b.json_parser_version = NEW.json_parser_version
      AND b.pgn_parser_version = NEW.pgn_parser_version
      AND b.trust_contract_version = NEW.trust_contract_version
      AND (
        (
          b.json_parser_version = '{CHESSCOM_MONTH_JSON_PARSER_VERSION}'
          AND b.pgn_parser_version = '{CHESSCOM_MONTH_PGN_PARSER_VERSION}'
          AND b.trust_contract_version = '{CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION}'
          AND EXISTS (
              SELECT 1 FROM chesscom_month_bundle_assessments_v3 AS a
               WHERE a.bundle_id = b.bundle_id
                 AND a.disposition = 'validated'
                 AND a.assessor_version = '{CHESSCOM_STRICT_BUNDLE_ASSESSOR_VERSION}'
          )
        )
        OR EXISTS (
          SELECT 1 FROM performance_source_bundle_receipts_v2 AS r
           WHERE r.bundle_id = b.bundle_id
             AND r.json_parser_version = b.json_parser_version
             AND r.pgn_parser_version = b.pgn_parser_version
             AND r.trust_contract_version = b.trust_contract_version
        )
      )
      AND NOT EXISTS (
        SELECT 1 FROM chesscom_month_bundle_assessments_v3 AS a
        WHERE a.bundle_id = b.bundle_id AND a.disposition = 'divergent'
      )
      AND EXISTS (
        SELECT 1 FROM source_observation_assessments_v2 AS a
        WHERE a.acquisition_id = b.json_acquisition_id AND a.disposition = 'validated'
      )
      AND NOT EXISTS (
        SELECT 1 FROM source_observation_assessments_v2 AS a
        WHERE a.acquisition_id = b.json_acquisition_id AND a.disposition = 'blocked'
      )
      AND EXISTS (
        SELECT 1 FROM source_observation_assessments_v2 AS a
        WHERE a.acquisition_id = b.pgn_acquisition_id AND a.disposition = 'validated'
      )
      AND NOT EXISTS (
        SELECT 1 FROM source_observation_assessments_v2 AS a
        WHERE a.acquisition_id = b.pgn_acquisition_id AND a.disposition = 'blocked'
      )
)
BEGIN SELECT RAISE(ABORT, 'performance run requires exact validated Chess.com source'); END;

CREATE TRIGGER performance_run_contract_requires_exact_receipt_v2
BEFORE INSERT ON performance_analysis_run_contracts_v2
WHEN NOT EXISTS (
    SELECT 1
      FROM performance_analysis_runs_v1 AS r
      JOIN performance_source_bundle_receipts_v2 AS s
        ON s.receipt_id = NEW.source_bundle_receipt_id
       AND s.bundle_id = r.bundle_id
     WHERE r.run_id = NEW.run_id
       AND r.run_id LIKE 'performance-analysis-run-v2:%'
       AND s.persistence_policy_id = NEW.persistence_policy_id
       AND s.registry_id = NEW.source_registry_id
       AND s.contract_id = NEW.source_contract_id
)
BEGIN SELECT RAISE(ABORT, 'performance v2 run contract differs from source receipt'); END;

CREATE TRIGGER performance_source_bundle_receipts_v2_append_only_update
BEFORE UPDATE ON performance_source_bundle_receipts_v2
BEGIN SELECT RAISE(ABORT, 'performance source receipts are append-only'); END;
CREATE TRIGGER performance_source_bundle_receipts_v2_append_only_delete
BEFORE DELETE ON performance_source_bundle_receipts_v2
BEGIN SELECT RAISE(ABORT, 'performance source receipts are append-only'); END;
CREATE TRIGGER performance_source_exclusions_v2_append_only_update
BEFORE UPDATE ON performance_source_exclusions_v2
BEGIN SELECT RAISE(ABORT, 'performance source exclusions are append-only'); END;
CREATE TRIGGER performance_source_exclusions_v2_append_only_delete
BEFORE DELETE ON performance_source_exclusions_v2
BEGIN SELECT RAISE(ABORT, 'performance source exclusions are append-only'); END;
CREATE TRIGGER performance_analysis_run_contracts_v2_append_only_update
BEFORE UPDATE ON performance_analysis_run_contracts_v2
BEGIN SELECT RAISE(ABORT, 'performance run contracts are append-only'); END;
CREATE TRIGGER performance_analysis_run_contracts_v2_append_only_delete
BEFORE DELETE ON performance_analysis_run_contracts_v2
BEGIN SELECT RAISE(ABORT, 'performance run contracts are append-only'); END;
"""


@dataclass(frozen=True, slots=True)
class PerformanceBatchPlan:
    username: str
    acquisition_id: str
    bundle_id: str
    config_id: str
    game_offset: int
    max_games: int
    selected_games: tuple[ValidatedPerformanceGame, ...]
    pending_games: tuple[ValidatedPerformanceGame, ...]


@dataclass(frozen=True, slots=True)
class PerformanceSourceBatchPlan:
    """One bounded v2 batch selected from a complete typed source replay."""

    username: str
    bundle_id: str
    config_id: str
    game_offset: int
    max_games: int
    source_receipt: PerformanceSourcePersistenceReceipt
    selected_games: tuple[ValidatedPerformanceGame, ...]
    pending_games: tuple[ValidatedPerformanceGame, ...]

    def __post_init__(self) -> None:
        if not isinstance(
            self.source_receipt, PerformanceSourcePersistenceReceipt
        ):
            raise PerformanceEvidenceError(
                "source batch plan requires a typed persistence receipt"
            )
        self.source_receipt.__post_init__()
        source = self.source_receipt.source_bundle
        if (
            self.username != source.username
            or self.bundle_id != source.bundle_id
            or not isinstance(self.config_id, str)
            or not self.config_id
        ):
            raise PerformanceEvidenceError("source batch plan lineage is inconsistent")
        if (
            isinstance(self.game_offset, bool)
            or not isinstance(self.game_offset, int)
            or not 0 <= self.game_offset <= MAX_PERFORMANCE_GAME_OFFSET
            or isinstance(self.max_games, bool)
            or not isinstance(self.max_games, int)
            or not 1 <= self.max_games <= MAX_PERFORMANCE_BATCH_GAMES
        ):
            raise PerformanceEvidenceError("source batch plan window is invalid")
        expected = source.games[
            self.game_offset : self.game_offset + self.max_games
        ]
        if self.selected_games != expected:
            raise PerformanceEvidenceError(
                "source batch selection differs from its complete source replay"
            )
        if not isinstance(self.pending_games, tuple):
            raise PerformanceEvidenceError("pending source games must be a tuple")
        pending_ids = tuple(game.source_game_id for game in self.pending_games)
        if len(set(pending_ids)) != len(pending_ids) or self.pending_games != tuple(
            game for game in expected if game.source_game_id in set(pending_ids)
        ):
            raise PerformanceEvidenceError(
                "pending source games are not an ordered selection subset"
            )


@dataclass(frozen=True, slots=True)
class PerformanceDatasetSelection:
    """Bounded exact lineage filters; dimensions are ANDed, values are ORed."""

    bundle_ids: tuple[str, ...] = ()
    json_acquisition_ids: tuple[str, ...] = ()
    pgn_acquisition_ids: tuple[str, ...] = ()
    run_ids: tuple[str, ...] = ()
    max_rows: int = MAX_PERFORMANCE_DATASET_ROWS

    def __post_init__(self) -> None:
        groups = (
            (self.bundle_ids, "bundle_ids"),
            (self.json_acquisition_ids, "json_acquisition_ids"),
            (self.pgn_acquisition_ids, "pgn_acquisition_ids"),
            (self.run_ids, "run_ids"),
        )
        if not any(values for values, _ in groups):
            raise PerformanceEvidenceError("dataset selection requires an exact lineage ID")
        total = 0
        for values, name in groups:
            if not isinstance(values, tuple):
                raise PerformanceEvidenceError(f"{name} must be a unique tuple")
            for value in values:
                require_nonempty(value, name)
            if len(set(values)) != len(values):
                raise PerformanceEvidenceError(f"{name} must be a unique tuple")
            total += len(values)
        if total > MAX_PERFORMANCE_DATASET_IDS:
            raise PerformanceEvidenceError("dataset selection has too many lineage IDs")
        if (
            isinstance(self.max_rows, bool)
            or not isinstance(self.max_rows, int)
            or not 1 <= self.max_rows <= MAX_PERFORMANCE_DATASET_ROWS
        ):
            raise PerformanceEvidenceError("dataset max_rows is outside the bound")


def _require_reconstructed_engine_contract(
    *,
    config_id: str,
    contract_version: str,
    engine_name: str,
    engine_author: str,
    engine_binary_sha256: str,
    engine_resolved_path: str,
    node_limit: int,
    threads: int,
    hash_mebibytes: int,
    wdl_loss_thresholds: tuple[int, ...],
    winning_expectation_millionths: int,
    engine_adapter_version: str,
) -> None:
    if contract_version != PERFORMANCE_CONTRACT_VERSION:
        raise LedgerConflictError("performance engine contract version is inconsistent")
    try:
        reconstructed = PerformanceEngineContract(
            engine_name=engine_name,
            engine_author=engine_author,
            engine_binary_sha256=engine_binary_sha256,
            engine_resolved_path=engine_resolved_path,
            node_limit=node_limit,
            threads=threads,
            hash_mebibytes=hash_mebibytes,
            wdl_loss_thresholds=wdl_loss_thresholds,
            winning_expectation_millionths=winning_expectation_millionths,
            adapter_version=engine_adapter_version,
        )
    except PerformanceEvidenceError as exc:
        raise LedgerConflictError("performance engine contract is invalid") from exc
    if reconstructed.config_id != config_id:
        raise LedgerConflictError("performance engine config identity is inconsistent")


@dataclass(frozen=True, slots=True)
class PerformanceRecordResult:
    run_id: str | None
    config_id: str
    selected_game_count: int
    analysed_game_count: int
    already_completed_count: int
    inserted_run: bool
    inserted_positions: int
    inserted_transitions: int
    inserted_player_summaries: int


@dataclass(frozen=True, slots=True)
class PerformanceSourceRecordResult:
    """Immediate v2 writer outcome with source-policy coverage kept explicit."""

    run_id: str | None
    config_id: str
    source_bundle_receipt_id: str
    selected_game_count: int
    analysed_game_count: int
    already_completed_count: int
    excluded_game_count: int
    chronology_overlap_pair_count: int
    inserted_run: bool
    inserted_positions: int
    inserted_transitions: int
    inserted_player_summaries: int

    def __post_init__(self) -> None:
        for value, field_name in (
            (self.config_id, "config_id"),
            (self.source_bundle_receipt_id, "source_bundle_receipt_id"),
        ):
            require_nonempty(value, field_name)
        counts = (
            self.selected_game_count,
            self.analysed_game_count,
            self.already_completed_count,
            self.excluded_game_count,
            self.chronology_overlap_pair_count,
            self.inserted_positions,
            self.inserted_transitions,
            self.inserted_player_summaries,
        )
        if any(type(value) is not int or value < 0 for value in counts):
            raise PerformanceEvidenceError(
                "v2 performance writer outcome counts are invalid"
            )
        if (
            self.analysed_game_count + self.already_completed_count
            != self.selected_game_count
            or type(self.inserted_run) is not bool
        ):
            raise PerformanceEvidenceError(
                "v2 performance writer outcome is inconsistent"
            )
        if self.run_id is not None and not self.run_id.startswith(
            "performance-analysis-run-v2:"
        ):
            raise PerformanceEvidenceError("v2 writer returned a non-v2 run identity")


@dataclass(frozen=True, slots=True)
class PerformanceDatasetProvenance:
    config_id: str
    run_id: str
    bundle_id: str
    json_acquisition_id: str
    pgn_acquisition_id: str
    username: str
    source_adapter_version: str
    contract_version: str
    engine_name: str
    engine_author: str
    engine_adapter_version: str
    engine_binary_sha256: str
    engine_resolved_path: str
    node_limit: int
    threads: int
    hash_mebibytes: int
    wdl_loss_thresholds: tuple[int, ...]
    winning_expectation_millionths: int
    json_source_retrieved_at_utc: datetime
    pgn_source_retrieved_at_utc: datetime
    analysis_recorded_at_utc: datetime
    requested_game_offset: int
    requested_max_games: int
    analysed_game_count: int
    position_count: int
    transition_count: int
    strict_bundle_item_count: int

    def __post_init__(self) -> None:
        for value, name in (
            (self.config_id, "config_id"),
            (self.run_id, "run_id"),
            (self.bundle_id, "bundle_id"),
            (self.json_acquisition_id, "json_acquisition_id"),
            (self.pgn_acquisition_id, "pgn_acquisition_id"),
            (self.username, "username"),
            (self.source_adapter_version, "source_adapter_version"),
            (self.contract_version, "contract_version"),
            (self.engine_name, "engine_name"),
            (self.engine_author, "engine_author"),
            (self.engine_adapter_version, "engine_adapter_version"),
            (self.engine_binary_sha256, "engine_binary_sha256"),
            (self.engine_resolved_path, "engine_resolved_path"),
        ):
            require_nonempty(value, name)
        for value, name in (
            (self.json_source_retrieved_at_utc, "json_source_retrieved_at_utc"),
            (self.pgn_source_retrieved_at_utc, "pgn_source_retrieved_at_utc"),
            (self.analysis_recorded_at_utc, "analysis_recorded_at_utc"),
        ):
            require_utc(value, name)
        if self.analysis_recorded_at_utc < max(
            self.json_source_retrieved_at_utc,
            self.pgn_source_retrieved_at_utc,
        ):
            raise LedgerConflictError("performance run predates its exact source evidence")
        if (
            isinstance(self.winning_expectation_millionths, bool)
            or not isinstance(self.winning_expectation_millionths, int)
            or not 500_000 <= self.winning_expectation_millionths <= 1_000_000
        ):
            raise LedgerConflictError("performance winning threshold is inconsistent")
        _require_reconstructed_engine_contract(
            config_id=self.config_id,
            contract_version=self.contract_version,
            engine_name=self.engine_name,
            engine_author=self.engine_author,
            engine_binary_sha256=self.engine_binary_sha256,
            engine_resolved_path=self.engine_resolved_path,
            node_limit=self.node_limit,
            threads=self.threads,
            hash_mebibytes=self.hash_mebibytes,
            wdl_loss_thresholds=self.wdl_loss_thresholds,
            winning_expectation_millionths=self.winning_expectation_millionths,
            engine_adapter_version=self.engine_adapter_version,
        )
        counts = (
            self.requested_game_offset,
            self.requested_max_games,
            self.analysed_game_count,
            self.position_count,
            self.transition_count,
            self.strict_bundle_item_count,
        )
        if any(isinstance(value, bool) or not isinstance(value, int) for value in counts):
            raise LedgerConflictError("performance run provenance counts are inconsistent")
        if (
            self.requested_game_offset < 0
            or not 1 <= self.requested_max_games <= 100
            or not 1 <= self.analysed_game_count <= self.requested_max_games
            or self.position_count < self.analysed_game_count
            or self.transition_count < self.analysed_game_count
            or self.strict_bundle_item_count < self.analysed_game_count
        ):
            raise LedgerConflictError("performance run provenance counts are inconsistent")


@dataclass(frozen=True, slots=True)
class ChronologicalPlayerPerformanceRow:
    config_id: str
    run_id: str
    source_game_id: str
    bundle_id: str
    json_acquisition_id: str
    pgn_acquisition_id: str
    canonical_game_url: str
    start_time_utc: datetime
    end_time_utc: datetime
    retrospective_features_eligible_at_utc: datetime
    features_available_at_utc: datetime
    ratings_observed_for_game_at_utc: datetime
    json_source_retrieved_at_utc: datetime
    pgn_source_retrieved_at_utc: datetime
    analysis_recorded_at_utc: datetime
    strict_bundle_item_count: int
    username: str
    player_color: str
    opponent_username: str
    result: str
    player_outcome: str
    time_class: str
    time_control: str
    player_rating_postgame_observed: int
    opponent_rating_postgame_observed: int
    move_count: int
    mean_wdl_loss_millionths: float
    max_wdl_loss_millionths: int
    p90_wdl_loss_millionths: int
    mean_centipawn_loss: float | None
    max_centipawn_loss: int | None
    wdl_loss_threshold_counts: tuple[int, ...]
    missed_winning_advantages: int
    missed_forced_mates: int
    source_adapter_version: str
    contract_version: str
    engine_name: str
    engine_author: str
    engine_adapter_version: str
    engine_binary_sha256: str
    engine_resolved_path: str
    node_limit: int
    threads: int
    hash_mebibytes: int
    wdl_loss_thresholds: tuple[int, ...]
    winning_expectation_millionths: int

    def __post_init__(self) -> None:
        for value, name in (
            (self.config_id, "config_id"),
            (self.run_id, "run_id"),
            (self.source_game_id, "source_game_id"),
            (self.bundle_id, "bundle_id"),
            (self.json_acquisition_id, "json_acquisition_id"),
            (self.pgn_acquisition_id, "pgn_acquisition_id"),
            (self.canonical_game_url, "canonical_game_url"),
            (self.username, "username"),
            (self.opponent_username, "opponent_username"),
            (self.source_adapter_version, "source_adapter_version"),
            (self.contract_version, "contract_version"),
            (self.engine_name, "engine_name"),
            (self.engine_author, "engine_author"),
            (self.engine_adapter_version, "engine_adapter_version"),
            (self.engine_binary_sha256, "engine_binary_sha256"),
            (self.engine_resolved_path, "engine_resolved_path"),
        ):
            require_nonempty(value, name)
        for value, name in (
            (self.start_time_utc, "start_time_utc"),
            (self.end_time_utc, "end_time_utc"),
            (
                self.retrospective_features_eligible_at_utc,
                "retrospective_features_eligible_at_utc",
            ),
            (self.features_available_at_utc, "features_available_at_utc"),
            (
                self.ratings_observed_for_game_at_utc,
                "ratings_observed_for_game_at_utc",
            ),
            (self.json_source_retrieved_at_utc, "json_source_retrieved_at_utc"),
            (self.pgn_source_retrieved_at_utc, "pgn_source_retrieved_at_utc"),
            (self.analysis_recorded_at_utc, "analysis_recorded_at_utc"),
        ):
            require_utc(value, name)
        if self.start_time_utc >= self.end_time_utc:
            raise LedgerConflictError("chronological performance row has invalid times")
        if (
            self.retrospective_features_eligible_at_utc != self.end_time_utc
            or self.ratings_observed_for_game_at_utc != self.end_time_utc
        ):
            raise LedgerConflictError("postgame evidence availability is inconsistent")
        source_available = max(
            self.json_source_retrieved_at_utc, self.pgn_source_retrieved_at_utc
        )
        if (
            self.json_source_retrieved_at_utc < self.end_time_utc
            or self.pgn_source_retrieved_at_utc < self.end_time_utc
            or self.analysis_recorded_at_utc < source_available
            or self.features_available_at_utc != self.analysis_recorded_at_utc
        ):
            raise LedgerConflictError("operational feature availability is inconsistent")
        if self.player_color not in {"white", "black"}:
            raise LedgerConflictError("chronological performance color is invalid")
        if self.strict_bundle_item_count < 1:
            raise LedgerConflictError("strict bundle item count must be positive")
        if self.player_outcome not in {"win", "draw", "loss"}:
            raise LedgerConflictError("chronological player outcome is invalid")
        if len(self.wdl_loss_threshold_counts) != len(self.wdl_loss_thresholds):
            raise LedgerConflictError("chronological threshold vectors differ in length")
        if not 500_000 <= self.winning_expectation_millionths <= 1_000_000:
            raise LedgerConflictError("chronological winning threshold is invalid")
        _require_reconstructed_engine_contract(
            config_id=self.config_id,
            contract_version=self.contract_version,
            engine_name=self.engine_name,
            engine_author=self.engine_author,
            engine_binary_sha256=self.engine_binary_sha256,
            engine_resolved_path=self.engine_resolved_path,
            node_limit=self.node_limit,
            threads=self.threads,
            hash_mebibytes=self.hash_mebibytes,
            wdl_loss_thresholds=self.wdl_loss_thresholds,
            winning_expectation_millionths=self.winning_expectation_millionths,
            engine_adapter_version=self.engine_adapter_version,
        )


def _substantive_hash(values: dict[str, object], *, omit: tuple[str, ...] = ()) -> str:
    return semantic_id(
        "performance-row-v1",
        {key: value for key, value in values.items() if key not in omit},
    )


def _integer_tuple_json(value: str, field_name: str) -> tuple[int, ...]:
    try:
        parsed = json.loads(value)
    except (json.JSONDecodeError, RecursionError):
        raise LedgerConflictError(f"{field_name} is not valid JSON") from None
    if not isinstance(parsed, list) or any(
        isinstance(item, bool) or not isinstance(item, int) or item < 0
        for item in parsed
    ):
        raise LedgerConflictError(f"{field_name} is not a non-negative integer list")
    return tuple(parsed)


def _insert_idempotent(
    connection: sqlite3.Connection,
    *,
    table: str,
    key_columns: tuple[str, ...],
    values: dict[str, object],
    hash_omit: tuple[str, ...] = (),
) -> bool:
    where = " AND ".join(f"{column} = ?" for column in key_columns)
    existing = connection.execute(
        f"SELECT content_hash FROM {table} WHERE {where}",
        tuple(values[column] for column in key_columns),
    ).fetchone()
    content_hash = _substantive_hash(values, omit=hash_omit)
    if existing is not None:
        if str(existing["content_hash"]) != content_hash:
            raise LedgerConflictError(f"conflicting redefinition of {table}")
        return False
    columns = (*values.keys(), "content_hash")
    connection.execute(
        f"INSERT INTO {table} ({', '.join(columns)}) VALUES "
        f"({', '.join('?' for _ in columns)})",
        (*values.values(), content_hash),
    )
    return True


def _connect(path: Path, *, read_only: bool) -> sqlite3.Connection:
    if read_only:
        connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        connection.execute("PRAGMA query_only = ON")
    else:
        connection = sqlite3.connect(path)
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
    connection.row_factory = sqlite3.Row
    return connection


class PerformanceEvidenceStore:
    """Mutating boundary installing the additive v1 and source-policy v2 schema."""

    def __init__(self, database_path: Path) -> None:
        if not database_path.is_file():
            raise LedgerNotFoundError(
                "performance evidence requires an existing Chess.com v3 store"
            )
        self.database_path = database_path
        with closing(_connect(database_path, read_only=False)) as connection:
            required = {
                "schema_migrations",
                "source_observations_v2",
                "source_observation_assessments_v2",
                "chesscom_month_bundles_v3",
                "chesscom_month_bundle_games_v3",
                "chesscom_month_bundle_assessments_v3",
                "chesscom_month_json_games_v2",
                "chesscom_month_pgn_games_v2",
            }
            present = {
                str(row[0])
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
            if not required.issubset(present):
                raise LedgerConflictError(
                    "performance evidence requires the strict Chess.com v3 schema"
                )
            applied = connection.execute(
                "SELECT 1 FROM schema_migrations WHERE migration_id = ?",
                (PERFORMANCE_MIGRATION_ID,),
            ).fetchone()
            if applied is None:
                connection.executescript(
                    "BEGIN IMMEDIATE;\n"
                    + _MIGRATION
                    + "\nINSERT INTO schema_migrations(migration_id) VALUES "
                    + f"('{PERFORMANCE_MIGRATION_ID}');\nCOMMIT;"
                )

            source_applied = connection.execute(
                "SELECT 1 FROM schema_migrations WHERE migration_id = ?",
                (PERFORMANCE_SOURCE_PERSISTENCE_MIGRATION_ID,),
            ).fetchone()
            if source_applied is None:
                connection.executescript(
                    "BEGIN IMMEDIATE;\n"
                    + _SOURCE_PERSISTENCE_MIGRATION
                    + "\nINSERT INTO schema_migrations(migration_id) VALUES "
                    + f"('{PERFORMANCE_SOURCE_PERSISTENCE_MIGRATION_ID}');\nCOMMIT;"
                )

    def record(
        self, analysis: PerformanceBatchAnalysis, *, recorded_at_utc: datetime
    ) -> tuple[str, dict[str, int]]:
        """Persist one exact legacy full-month v1 analysis without ID changes."""

        return self._record(
            analysis,
            recorded_at_utc=recorded_at_utc,
            source_receipt=None,
        )

    def record_source_replayed(
        self,
        analysis: PerformanceBatchAnalysis,
        *,
        source_bundle: ValidatedPerformanceSourceBundle,
        recorded_at_utc: datetime,
        policy: PerformancePersistencePolicyV2 = (
            DEFAULT_PERFORMANCE_PERSISTENCE_POLICY_V2
        ),
    ) -> tuple[str, dict[str, int]]:
        """Persist one v2 run only after a complete typed source-bundle replay."""

        receipt = build_performance_source_persistence_receipt(
            source_bundle,
            policy=policy,
        )
        return self._record(
            analysis,
            recorded_at_utc=recorded_at_utc,
            source_receipt=receipt,
        )

    def _record(
        self,
        analysis: PerformanceBatchAnalysis,
        *,
        recorded_at_utc: datetime,
        source_receipt: PerformanceSourcePersistenceReceipt | None,
    ) -> tuple[str, dict[str, int]]:
        require_utc(recorded_at_utc, "recorded_at_utc")
        if not analysis.games:
            raise PerformanceEvidenceError("cannot record an empty performance batch")
        source_games = [item.game for item in analysis.games]
        first = source_games[0]
        source_contract = (
            first.bundle_id,
            first.json_acquisition_id,
            first.pgn_acquisition_id,
            first.json_parser_version,
            first.pgn_parser_version,
            first.username,
        )
        if any(
            (
                game.bundle_id,
                game.json_acquisition_id,
                game.pgn_acquisition_id,
                game.json_parser_version,
                game.pgn_parser_version,
                game.username,
            )
            != source_contract
            for game in source_games
        ):
            raise PerformanceEvidenceError("one run cannot cross a strict source bundle")
        if len({game.source_game_id for game in source_games}) != len(source_games):
            raise PerformanceEvidenceError("performance run game IDs must be unique")
        required_record_time = max(
            max(game.end_time_utc for game in source_games),
            max(game.json_source_retrieved_at_utc for game in source_games),
            max(game.pgn_source_retrieved_at_utc for game in source_games),
        )
        if recorded_at_utc < required_record_time:
            raise PerformanceEvidenceError(
                "performance evidence cannot predate game completion or source retrieval"
            )
        for item in analysis.games:
            derived = derive_performance_game(
                item.game,
                item.positions,
                thresholds=analysis.engine.wdl_loss_thresholds,
                winning_expectation_millionths=(
                    analysis.engine.winning_expectation_millionths
                ),
            )
            if (
                derived.transitions != item.transitions
                or derived.player_summaries != item.player_summaries
            ):
                raise PerformanceEvidenceError(
                    "performance transitions or summaries are not deterministic derivations"
                )
        if source_receipt is None:
            trusted_window = read_validated_performance_games(
                self.database_path,
                username=first.username,
                acquisition_id=first.json_acquisition_id,
                source_selector=PerformanceSourceSelector(
                    bundle_id=first.bundle_id,
                    pgn_acquisition_id=first.pgn_acquisition_id,
                ),
                game_offset=analysis.requested_game_offset,
                max_games=analysis.requested_max_games,
            )
            run_trust_contract_version = CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION
        else:
            source_receipt.__post_init__()
            try:
                replayed_source = read_validated_performance_source_bundle(
                    self.database_path,
                    username=source_receipt.source_bundle.username,
                    bundle_id=source_receipt.source_bundle.bundle_id,
                )
                replayed_receipt = build_performance_source_persistence_receipt(
                    replayed_source,
                    policy=source_receipt.policy,
                )
            except Exception as exc:
                raise PerformanceEvidenceError(
                    "v2 source bundle failed immediate pre-persistence replay"
                ) from exc
            if replayed_receipt != source_receipt:
                raise PerformanceEvidenceError(
                    "v2 source receipt changed before persistence"
                )
            source_receipt = replayed_receipt
            source = source_receipt.source_bundle
            expected_source = (
                source.bundle_id,
                source.json_acquisition_id,
                source.pgn_acquisition_id,
                source.contract.json_parser_version,
                source.contract.pgn_parser_version,
                source.username,
            )
            if source_contract != expected_source:
                raise PerformanceEvidenceError(
                    "v2 analysis and source receipt lineages differ"
                )
            trusted_window = source.games[
                analysis.requested_game_offset :
                analysis.requested_game_offset + analysis.requested_max_games
            ]
            selected_ids = {game.source_game_id for game in source_games}
            if tuple(source_games) != tuple(
                game for game in trusted_window if game.source_game_id in selected_ids
            ):
                raise PerformanceEvidenceError(
                    "v2 analysis games are not an ordered pending source-window subset"
                )
            run_trust_contract_version = source.contract.trust_contract_version
        trusted_by_id = {game.source_game_id: game for game in trusted_window}
        if any(trusted_by_id.get(game.source_game_id) != game for game in source_games):
            raise PerformanceEvidenceError(
                "performance run games do not exactly match the trusted source window"
            )
        if source_receipt is None:
            run_id = semantic_id(
                "performance-analysis-run-v1",
                {
                    "bundle_id": first.bundle_id,
                    "config_id": analysis.engine.config_id,
                    "games": [
                        {
                            "fingerprint": performance_game_fingerprint(game),
                            "source_game_id": game.source_game_id,
                        }
                        for game in source_games
                    ],
                    "requested_game_offset": analysis.requested_game_offset,
                    "requested_max_games": analysis.requested_max_games,
                },
            )
        else:
            run_id = performance_source_run_id(
                receipt=source_receipt,
                config_id=analysis.engine.config_id,
                games=source_games,
                requested_game_offset=analysis.requested_game_offset,
                requested_max_games=analysis.requested_max_games,
            )
        counts = {
            "run": 0,
            "games": 0,
            "positions": 0,
            "transitions": 0,
            "summaries": 0,
            "completions": 0,
            "source_receipt": 0,
            "source_exclusions": 0,
            "run_contract": 0,
        }
        with closing(_connect(self.database_path, read_only=False)) as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                engine = analysis.engine
                counts["config"] = int(
                    _insert_idempotent(
                        connection,
                        table="performance_engine_configs_v1",
                        key_columns=("config_id",),
                        values={
                            "config_id": engine.config_id,
                            "contract_version": PERFORMANCE_CONTRACT_VERSION,
                            "adapter_version": engine.adapter_version,
                            "engine_name": engine.engine_name,
                            "engine_author": engine.engine_author,
                            "engine_binary_sha256": engine.engine_binary_sha256,
                            "engine_resolved_path": engine.engine_resolved_path,
                            "node_limit": engine.node_limit,
                            "threads": engine.threads,
                            "hash_mebibytes": engine.hash_mebibytes,
                            "wdl_loss_thresholds_json": canonical_json(
                                list(engine.wdl_loss_thresholds)
                            ),
                            "winning_expectation_millionths": (
                                engine.winning_expectation_millionths
                            ),
                        },
                    )
                )
                if source_receipt is not None:
                    source = source_receipt.source_bundle
                    contract = source.contract
                    counts["source_receipt"] = int(
                        _insert_idempotent(
                            connection,
                            table="performance_source_bundle_receipts_v2",
                            key_columns=("bundle_id",),
                            values={
                                "receipt_id": source_receipt.receipt_id,
                                "bundle_id": source.bundle_id,
                                "persistence_policy_id": (
                                    source_receipt.policy.policy_id
                                ),
                                "registry_id": source_receipt.policy.registry_id,
                                "contract_id": contract.contract_id,
                                "json_parser_version": contract.json_parser_version,
                                "pgn_parser_version": contract.pgn_parser_version,
                                "trust_contract_version": (
                                    contract.trust_contract_version
                                ),
                                "assessor_version": contract.assessor_version,
                                "source_replay_strategy": (
                                    contract.source_replay_strategy
                                ),
                                "source_scope": contract.source_scope,
                                "full_month_completeness_claimed": int(
                                    contract.full_month_completeness_claimed
                                ),
                                "admitted_standard_game_count": (
                                    source.admitted_standard_game_count
                                ),
                                "adapted_game_count": len(source.games),
                                "excluded_game_count": len(source.exclusions),
                                "json_raw_game_count": source.json_raw_game_count,
                                "pgn_raw_game_count": source.pgn_raw_game_count,
                                "json_quarantined_game_count": (
                                    source.json_quarantined_game_count
                                ),
                                "pgn_quarantined_game_count": (
                                    source.pgn_quarantined_game_count
                                ),
                                "quarantined_source_game_count": (
                                    source.quarantined_source_game_count
                                ),
                                "chronology_overlap_pair_count": (
                                    source.chronology_overlap_pair_count
                                ),
                                "source_adapter_version": PERFORMANCE_ADAPTER_VERSION,
                            },
                        )
                    )
                    for exclusion in source.exclusions:
                        counts["source_exclusions"] += int(
                            _insert_idempotent(
                                connection,
                                table="performance_source_exclusions_v2",
                                key_columns=("receipt_id", "source_game_id"),
                                values={
                                    "receipt_id": source_receipt.receipt_id,
                                    "source_game_id": exclusion.source_game_id,
                                    "canonical_game_url": (
                                        exclusion.canonical_game_url
                                    ),
                                    "start_time_utc": utc_text(
                                        exclusion.start_time_utc
                                    ),
                                    "end_time_utc": utc_text(exclusion.end_time_utc),
                                    "reason_code": exclusion.reason_code,
                                },
                            )
                        )
                counts["run"] = int(
                    _insert_idempotent(
                        connection,
                        table="performance_analysis_runs_v1",
                        key_columns=("run_id",),
                        hash_omit=("recorded_at_utc",),
                        values={
                            "run_id": run_id,
                            "config_id": engine.config_id,
                            "bundle_id": first.bundle_id,
                            "username": first.username,
                            "json_acquisition_id": first.json_acquisition_id,
                            "pgn_acquisition_id": first.pgn_acquisition_id,
                            "json_parser_version": first.json_parser_version,
                            "pgn_parser_version": first.pgn_parser_version,
                            "trust_contract_version": run_trust_contract_version,
                            "source_adapter_version": PERFORMANCE_ADAPTER_VERSION,
                            "requested_game_offset": analysis.requested_game_offset,
                            "requested_max_games": analysis.requested_max_games,
                            "game_count": len(analysis.games),
                            "position_count": sum(
                                len(item.positions) for item in analysis.games
                            ),
                            "transition_count": sum(
                                len(item.transitions) for item in analysis.games
                            ),
                            "recorded_at_utc": utc_text(recorded_at_utc),
                        },
                    )
                )
                if source_receipt is not None:
                    counts["run_contract"] = int(
                        _insert_idempotent(
                            connection,
                            table="performance_analysis_run_contracts_v2",
                            key_columns=("run_id",),
                            values={
                                "run_id": run_id,
                                "source_bundle_receipt_id": (
                                    source_receipt.receipt_id
                                ),
                                "persistence_contract_version": (
                                    PERFORMANCE_PERSISTENCE_CONTRACT_VERSION
                                ),
                                "persistence_policy_id": (
                                    source_receipt.policy.policy_id
                                ),
                                "source_registry_id": (
                                    source_receipt.policy.registry_id
                                ),
                                "source_contract_id": (
                                    source_receipt.source_bundle.contract.contract_id
                                ),
                            },
                        )
                    )
                for item in analysis.games:
                    game = item.game
                    counts["games"] += int(
                        _insert_idempotent(
                            connection,
                            table="performance_games_v1",
                            key_columns=("run_id", "source_game_id"),
                            values={
                                "run_id": run_id,
                                "source_game_id": game.source_game_id,
                                "source_game_fingerprint": performance_game_fingerprint(game),
                                "canonical_game_url": game.canonical_game_url,
                                "start_time_utc": utc_text(game.start_time_utc),
                                "end_time_utc": utc_text(game.end_time_utc),
                                "ratings_available_at_utc": utc_text(game.end_time_utc),
                                "start_time_source": game.start_time_source,
                                "rated": int(game.rated),
                                "rules": game.rules,
                                "time_class": game.time_class,
                                "time_control": game.time_control,
                                "white_username": game.white_username,
                                "white_rating_postgame_observed": (
                                    game.white_rating_postgame_observed
                                ),
                                "black_username": game.black_username,
                                "black_rating_postgame_observed": (
                                    game.black_rating_postgame_observed
                                ),
                                "result": game.result,
                                "requested_player_color": game.player_color,
                                "moves_json": canonical_json(list(game.uci_game.moves)),
                            },
                        )
                    )
                    for position in item.positions:
                        counts["positions"] += int(
                            _insert_idempotent(
                                connection,
                                table="performance_positions_v1",
                                key_columns=("run_id", "source_game_id", "position_index"),
                                values={
                                    "run_id": run_id,
                                    "source_game_id": game.source_game_id,
                                    "position_index": position.position_index,
                                    "fen": position.fen,
                                    "side_to_move": position.side_to_move,
                                    "score_kind": position.score_kind,
                                    "centipawns_white": position.centipawns_white,
                                    "mate_for_white": position.mate_for_white,
                                    "wdl_white_win": position.wdl_white[0],
                                    "wdl_draw": position.wdl_white[1],
                                    "wdl_white_loss": position.wdl_white[2],
                                    "best_move_uci": position.best_move_uci,
                                    "depth": position.depth,
                                    "selective_depth": position.selective_depth,
                                    "nodes": position.nodes,
                                    "pv_uci": position.pv_uci,
                                    "terminal": int(position.terminal),
                                },
                            )
                        )
                    for transition in item.transitions:
                        counts["transitions"] += int(
                            _insert_idempotent(
                                connection,
                                table="performance_move_transitions_v1",
                                key_columns=("run_id", "source_game_id", "ply"),
                                values={
                                    "run_id": run_id,
                                    "source_game_id": game.source_game_id,
                                    "ply": transition.ply,
                                    "played_move_uci": transition.played_move_uci,
                                    "mover": transition.mover,
                                    "expected_before_millionths": (
                                        transition.expected_before_millionths
                                    ),
                                    "expected_after_millionths": (
                                        transition.expected_after_millionths
                                    ),
                                    "wdl_loss_millionths": transition.wdl_loss_millionths,
                                    "centipawn_loss": transition.centipawn_loss,
                                    "missed_winning_advantage": int(
                                        transition.missed_winning_advantage
                                    ),
                                    "missed_forced_mate": int(
                                        transition.missed_forced_mate
                                    ),
                                },
                            )
                        )
                    for summary in item.player_summaries:
                        counts["summaries"] += int(
                            _insert_idempotent(
                                connection,
                                table="performance_player_game_aggregates_v1",
                                key_columns=("run_id", "source_game_id", "player_color"),
                                values={
                                    "run_id": run_id,
                                    "source_game_id": game.source_game_id,
                                    "player_color": summary.player_color,
                                    "player_username": summary.player_username,
                                    "opponent_username": summary.opponent_username,
                                    "move_count": summary.move_count,
                                    "mean_wdl_loss_millionths": (
                                        summary.mean_wdl_loss_millionths
                                    ),
                                    "max_wdl_loss_millionths": (
                                        summary.max_wdl_loss_millionths
                                    ),
                                    "p90_wdl_loss_millionths": (
                                        summary.p90_wdl_loss_millionths
                                    ),
                                    "mean_centipawn_loss": summary.mean_centipawn_loss,
                                    "max_centipawn_loss": summary.max_centipawn_loss,
                                    "wdl_loss_threshold_counts_json": canonical_json(
                                        list(summary.wdl_loss_threshold_counts)
                                    ),
                                    "missed_winning_advantages": (
                                        summary.missed_winning_advantages
                                    ),
                                    "missed_forced_mates": summary.missed_forced_mates,
                                },
                            )
                        )
                    counts["completions"] += int(
                        _insert_idempotent(
                            connection,
                            table="performance_completed_games_v1",
                            key_columns=("config_id", "bundle_id", "source_game_id"),
                            values={
                                "config_id": engine.config_id,
                                "bundle_id": game.bundle_id,
                                "source_game_id": game.source_game_id,
                                "run_id": run_id,
                            },
                        )
                    )
        return run_id, counts


def _completed_ids(
    database_path: Path,
    *,
    config_id: str,
    bundle_id: str,
    source_game_ids: Sequence[str],
) -> frozenset[str]:
    if not database_path.is_file() or not source_game_ids:
        return frozenset()
    placeholders = ", ".join("?" for _ in source_game_ids)
    with closing(_connect(database_path, read_only=True)) as connection:
        present = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' "
            "AND name = 'performance_completed_games_v1'"
        ).fetchone()
        if present is None:
            return frozenset()
        try:
            rows = connection.execute(
                f"""
                SELECT source_game_id FROM performance_completed_games_v1
                WHERE config_id = ? AND bundle_id = ?
                  AND source_game_id IN ({placeholders})
                """,
                (config_id, bundle_id, *source_game_ids),
            ).fetchall()
        except sqlite3.OperationalError as exc:
            raise LedgerConflictError(
                "performance completion index is unreadable"
            ) from exc
    return frozenset(str(row["source_game_id"]) for row in rows)


def plan_performance_batch(
    database_path: Path,
    *,
    username: str,
    acquisition_id: str,
    engine_contract: PerformanceEngineContract,
    source_selector: PerformanceSourceSelector | None = None,
    game_offset: int = 0,
    max_games: int = 20,
) -> PerformanceBatchPlan:
    """Plan a bounded batch read-only; it never creates or migrates a store."""

    selected = read_validated_performance_games(
        database_path,
        username=username,
        acquisition_id=acquisition_id,
        source_selector=source_selector,
        game_offset=game_offset,
        max_games=max_games,
    )
    bundle_id = selected[0].bundle_id if selected else ""
    completed = _completed_ids(
        database_path,
        config_id=engine_contract.config_id,
        bundle_id=bundle_id,
        source_game_ids=[game.source_game_id for game in selected],
    )
    return PerformanceBatchPlan(
        username=username.casefold(),
        acquisition_id=acquisition_id,
        bundle_id=bundle_id,
        config_id=engine_contract.config_id,
        game_offset=game_offset,
        max_games=max_games,
        selected_games=selected,
        pending_games=tuple(
            game for game in selected if game.source_game_id not in completed
        ),
    )


def _plan_performance_batch_from_validated_source(
    database_path: Path,
    *,
    source: ValidatedPerformanceSourceBundle,
    engine_contract: PerformanceEngineContract,
    game_offset: int,
    max_games: int,
) -> PerformanceBatchPlan:
    """Plan one legacy window from a source replay owned by this call stack.

    This private seam is not a cache or a public trust witness.  Callers must
    have just completed the exact retained-source replay themselves.  The
    standalone public planner above continues to perform its own fresh replay.
    """

    if not isinstance(source, ValidatedPerformanceSourceBundle):
        raise PerformanceEvidenceError("legacy source plan requires a typed source")
    source.__post_init__()
    if (
        not source.contract.performance_persistence_supported
        or source.exclusions
        or source.chronology_overlap_pair_count
    ):
        raise PerformanceEvidenceError(
            "legacy source is not compatible with strict batch persistence"
        )
    if (
        isinstance(game_offset, bool)
        or not isinstance(game_offset, int)
        or not 0 <= game_offset <= MAX_PERFORMANCE_GAME_OFFSET
        or isinstance(max_games, bool)
        or not isinstance(max_games, int)
        or not 1 <= max_games <= MAX_PERFORMANCE_BATCH_GAMES
    ):
        raise PerformanceEvidenceError("legacy performance batch window is invalid")
    selected = source.games[game_offset : game_offset + max_games]
    completed = _completed_ids(
        database_path,
        config_id=engine_contract.config_id,
        bundle_id=source.bundle_id,
        source_game_ids=[game.source_game_id for game in selected],
    )
    return PerformanceBatchPlan(
        username=source.username,
        acquisition_id=source.json_acquisition_id,
        bundle_id=source.bundle_id,
        config_id=engine_contract.config_id,
        game_offset=game_offset,
        max_games=max_games,
        selected_games=selected,
        pending_games=tuple(
            game for game in selected if game.source_game_id not in completed
        ),
    )


def run_performance_batch(
    database_path: Path,
    *,
    username: str,
    acquisition_id: str,
    engine: PerformancePositionEngine,
    clock: Callable[[], datetime] | None = None,
    source_selector: PerformanceSourceSelector | None = None,
    game_offset: int = 0,
    max_games: int = 20,
) -> PerformanceRecordResult:
    """Analyse only pending exact game/config pairs, then append one atomic run."""

    plan = plan_performance_batch(
        database_path,
        username=username,
        acquisition_id=acquisition_id,
        engine_contract=engine.contract,
        source_selector=source_selector,
        game_offset=game_offset,
        max_games=max_games,
    )
    already = len(plan.selected_games) - len(plan.pending_games)
    if not plan.pending_games:
        return PerformanceRecordResult(
            run_id=None,
            config_id=plan.config_id,
            selected_game_count=len(plan.selected_games),
            analysed_game_count=0,
            already_completed_count=already,
            inserted_run=False,
            inserted_positions=0,
            inserted_transitions=0,
            inserted_player_summaries=0,
        )
    analysis = analyse_performance_games(
        plan.pending_games,
        engine,
        requested_game_offset=game_offset,
        requested_max_games=max_games,
    )
    final_recorded_at_utc = (clock or (lambda: datetime.now(timezone.utc)))()
    run_id, counts = PerformanceEvidenceStore(database_path).record(
        analysis, recorded_at_utc=final_recorded_at_utc
    )
    return PerformanceRecordResult(
        run_id=run_id,
        config_id=plan.config_id,
        selected_game_count=len(plan.selected_games),
        analysed_game_count=len(plan.pending_games),
        already_completed_count=already,
        inserted_run=bool(counts["run"]),
        inserted_positions=counts["positions"],
        inserted_transitions=counts["transitions"],
        inserted_player_summaries=counts["summaries"],
    )


def plan_performance_source_batch(
    database_path: Path,
    *,
    username: str,
    bundle_id: str,
    engine_contract: PerformanceEngineContract,
    game_offset: int = 0,
    max_games: int = 20,
    policy: PerformancePersistencePolicyV2 = (
        DEFAULT_PERFORMANCE_PERSISTENCE_POLICY_V2
    ),
) -> PerformanceSourceBatchPlan:
    """Plan a v2 batch from a complete source replay without engine or writes."""

    source = read_validated_performance_source_bundle(
        database_path,
        username=username,
        bundle_id=bundle_id,
    )
    receipt = build_performance_source_persistence_receipt(source, policy=policy)
    return _plan_performance_source_batch_from_validated_receipt(
        database_path,
        source_receipt=receipt,
        engine_contract=engine_contract,
        game_offset=game_offset,
        max_games=max_games,
    )


def _plan_performance_source_batch_from_validated_receipt(
    database_path: Path,
    *,
    source_receipt: PerformanceSourcePersistenceReceipt,
    engine_contract: PerformanceEngineContract,
    game_offset: int,
    max_games: int,
) -> PerformanceSourceBatchPlan:
    """Plan one v2 window from a receipt replayed in this private call stack."""

    if not isinstance(source_receipt, PerformanceSourcePersistenceReceipt):
        raise PerformanceEvidenceError(
            "v2 source plan requires a typed persistence receipt"
        )
    source_receipt.__post_init__()
    source = source_receipt.source_bundle
    if (
        isinstance(game_offset, bool)
        or not isinstance(game_offset, int)
        or not 0 <= game_offset <= MAX_PERFORMANCE_GAME_OFFSET
        or isinstance(max_games, bool)
        or not isinstance(max_games, int)
        or not 1 <= max_games <= MAX_PERFORMANCE_BATCH_GAMES
    ):
        raise PerformanceEvidenceError("v2 performance batch window is invalid")
    selected = source.games[game_offset : game_offset + max_games]
    completed = _completed_ids(
        database_path,
        config_id=engine_contract.config_id,
        bundle_id=source.bundle_id,
        source_game_ids=[game.source_game_id for game in selected],
    )
    return PerformanceSourceBatchPlan(
        username=source.username,
        bundle_id=source.bundle_id,
        config_id=engine_contract.config_id,
        game_offset=game_offset,
        max_games=max_games,
        source_receipt=source_receipt,
        selected_games=selected,
        pending_games=tuple(
            game for game in selected if game.source_game_id not in completed
        ),
    )


def run_performance_source_batch(
    database_path: Path,
    *,
    username: str,
    bundle_id: str,
    engine: PerformancePositionEngine,
    clock: Callable[[], datetime] | None = None,
    game_offset: int = 0,
    max_games: int = 20,
    policy: PerformancePersistencePolicyV2 = (
        DEFAULT_PERFORMANCE_PERSISTENCE_POLICY_V2
    ),
) -> PerformanceSourceRecordResult:
    """Analyse pending v2 games and atomically persist their source receipt."""

    plan = plan_performance_source_batch(
        database_path,
        username=username,
        bundle_id=bundle_id,
        engine_contract=engine.contract,
        game_offset=game_offset,
        max_games=max_games,
        policy=policy,
    )
    source = plan.source_receipt.source_bundle
    already = len(plan.selected_games) - len(plan.pending_games)
    if not plan.pending_games:
        return PerformanceSourceRecordResult(
            run_id=None,
            config_id=plan.config_id,
            source_bundle_receipt_id=plan.source_receipt.receipt_id,
            selected_game_count=len(plan.selected_games),
            analysed_game_count=0,
            already_completed_count=already,
            excluded_game_count=len(source.exclusions),
            chronology_overlap_pair_count=source.chronology_overlap_pair_count,
            inserted_run=False,
            inserted_positions=0,
            inserted_transitions=0,
            inserted_player_summaries=0,
        )
    store = PerformanceEvidenceStore(database_path)
    analysis = analyse_performance_games(
        plan.pending_games,
        engine,
        requested_game_offset=game_offset,
        requested_max_games=max_games,
    )
    final_recorded_at_utc = (clock or (lambda: datetime.now(timezone.utc)))()
    run_id, counts = store.record_source_replayed(
        analysis,
        source_bundle=source,
        recorded_at_utc=final_recorded_at_utc,
        policy=policy,
    )
    return PerformanceSourceRecordResult(
        run_id=run_id,
        config_id=plan.config_id,
        source_bundle_receipt_id=plan.source_receipt.receipt_id,
        selected_game_count=len(plan.selected_games),
        analysed_game_count=len(plan.pending_games),
        already_completed_count=already,
        excluded_game_count=len(source.exclusions),
        chronology_overlap_pair_count=source.chronology_overlap_pair_count,
        inserted_run=bool(counts["run"]),
        inserted_positions=counts["positions"],
        inserted_transitions=counts["transitions"],
        inserted_player_summaries=counts["summaries"],
    )


def _dataset_filter_sql(
    selection: PerformanceDatasetSelection | None, *, alias: str = "r"
) -> tuple[list[str], list[str]]:
    if selection is None:
        return [], []
    clauses: list[str] = []
    parameters: list[str] = []
    for column, values in (
        ("bundle_id", selection.bundle_ids),
        ("json_acquisition_id", selection.json_acquisition_ids),
        ("pgn_acquisition_id", selection.pgn_acquisition_ids),
        ("run_id", selection.run_ids),
    ):
        if values:
            clauses.append(
                f"{alias}.{column} IN ({', '.join('?' for _ in values)})"
            )
            parameters.extend(values)
    return clauses, parameters


def _require_exact_selection_rows(
    rows: Sequence[sqlite3.Row], selection: PerformanceDatasetSelection | None
) -> None:
    if selection is None:
        return
    for column, expected in (
        ("bundle_id", selection.bundle_ids),
        ("json_acquisition_id", selection.json_acquisition_ids),
        ("pgn_acquisition_id", selection.pgn_acquisition_ids),
        ("run_id", selection.run_ids),
    ):
        if expected and {str(row[column]) for row in rows} != set(expected):
            raise LedgerNotFoundError(
                f"dataset selection did not resolve every requested {column}"
            )


def read_performance_status(
    database_path: Path,
    *,
    config_id: str | None = None,
    acquisition_id: str | None = None,
    selection: PerformanceDatasetSelection | None = None,
) -> dict[str, object]:
    """Return credential-free counts without creating or migrating the ledger."""

    if not database_path.is_file():
        raise LedgerNotFoundError(f"ledger does not exist: {database_path}")
    clauses: list[str] = []
    parameters: list[str] = []
    if config_id is not None:
        clauses.append("r.config_id = ?")
        parameters.append(require_nonempty(config_id, "config_id"))
    if acquisition_id is not None:
        clauses.append("r.json_acquisition_id = ?")
        parameters.append(require_nonempty(acquisition_id, "acquisition_id"))
    selected_clauses, selected_parameters = _dataset_filter_sql(selection)
    clauses.extend(selected_clauses)
    parameters.extend(selected_parameters)
    where = "WHERE " + " AND ".join(clauses) if clauses else ""
    with closing(_connect(database_path, read_only=True)) as connection:
        present = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' "
            "AND name = 'performance_analysis_runs_v1'"
        ).fetchone()
        if present is None:
            if selection is not None:
                raise LedgerNotFoundError(
                    "dataset selection requires the performance evidence migration"
                )
            return {
                "migration_present": False,
                "runs": 0,
                "completion_versions": 0,
                "distinct_logical_games": 0,
                "positions": 0,
                "transitions": 0,
            }
        try:
            if selection is not None:
                connection.execute("BEGIN")
                selected_runs = connection.execute(
                    f"""
                    SELECT r.bundle_id, r.json_acquisition_id,
                           r.pgn_acquisition_id, r.run_id
                    FROM performance_analysis_runs_v1 AS r
                    {where}
                    ORDER BY r.run_id
                    LIMIT ?
                    """,
                    (*parameters, selection.max_rows + 1),
                ).fetchall()
                if len(selected_runs) > selection.max_rows:
                    raise LedgerConflictError(
                        "performance status selection exceeds its bounded row limit"
                    )
                _require_exact_selection_rows(selected_runs, selection)
            run = connection.execute(
                f"""
                WITH filtered_runs AS (
                    SELECT * FROM performance_analysis_runs_v1 AS r {where}
                )
                SELECT COUNT(*) AS runs,
                       (
                         SELECT COUNT(*)
                         FROM performance_completed_games_v1 AS c
                         JOIN filtered_runs AS f ON f.run_id = c.run_id
                       ) AS completion_versions,
                       (
                         SELECT COUNT(DISTINCT c.source_game_id)
                         FROM performance_completed_games_v1 AS c
                         JOIN filtered_runs AS f ON f.run_id = c.run_id
                       ) AS distinct_logical_games,
                       COALESCE(SUM(position_count), 0) AS positions,
                       COALESCE(SUM(transition_count), 0) AS transitions
                FROM filtered_runs
                """,
                tuple(parameters),
            ).fetchone()
        except sqlite3.OperationalError as exc:
            raise LedgerConflictError("performance status tables are unreadable") from exc
    assert run is not None
    return {
        "migration_present": True,
        "runs": int(run["runs"]),
        "completion_versions": int(run["completion_versions"]),
        "distinct_logical_games": int(run["distinct_logical_games"]),
        "positions": int(run["positions"]),
        "transitions": int(run["transitions"]),
    }


def read_performance_dataset_provenance(
    database_path: Path,
    *,
    config_id: str,
    selection: PerformanceDatasetSelection,
) -> tuple[PerformanceDatasetProvenance, ...]:
    """Read bounded exact run/source lineage without creating or migrating a store."""

    config_id = require_nonempty(config_id, "config_id")
    if not database_path.is_file():
        raise LedgerNotFoundError(f"ledger does not exist: {database_path}")
    selection_clauses, selection_parameters = _dataset_filter_sql(selection)
    where_selection = "".join(f" AND {clause}" for clause in selection_clauses)
    try:
        with closing(_connect(database_path, read_only=True)) as connection:
            rows = connection.execute(
                f"""
                SELECT r.config_id, r.run_id, r.bundle_id,
                       r.json_acquisition_id, r.pgn_acquisition_id,
                       r.username, r.source_adapter_version,
                       e.contract_version,
                       e.engine_name, e.engine_author,
                       e.adapter_version AS engine_adapter_version,
                       e.engine_binary_sha256, e.engine_resolved_path,
                       e.node_limit, e.threads, e.hash_mebibytes,
                       e.wdl_loss_thresholds_json,
                       e.winning_expectation_millionths,
                       r.requested_game_offset, r.requested_max_games,
                       r.game_count, r.position_count, r.transition_count,
                       r.recorded_at_utc AS analysis_recorded_at_utc,
                       p.item_count AS strict_bundle_item_count,
                       j.retrieved_at_utc AS json_source_retrieved_at_utc,
                       q.retrieved_at_utc AS pgn_source_retrieved_at_utc
                FROM performance_analysis_runs_v1 AS r
                JOIN chesscom_month_bundles_v3 AS b
                  ON b.bundle_id = r.bundle_id
                 AND b.json_acquisition_id = r.json_acquisition_id
                 AND b.pgn_acquisition_id = r.pgn_acquisition_id
                 AND b.json_parser_version = r.json_parser_version
                 AND b.pgn_parser_version = r.pgn_parser_version
                 AND b.trust_contract_version = r.trust_contract_version
                JOIN chesscom_parsed_observations_v2 AS p
                  ON p.acquisition_id = r.json_acquisition_id
                 AND p.parser_version = r.json_parser_version
                 AND p.response_kind = 'month_json'
                JOIN source_observations_v2 AS j
                  ON j.acquisition_id = r.json_acquisition_id
                JOIN source_observations_v2 AS q
                  ON q.acquisition_id = r.pgn_acquisition_id
                JOIN performance_engine_configs_v1 AS e
                  ON e.config_id = r.config_id
                WHERE r.config_id = ? {where_selection}
                ORDER BY r.recorded_at_utc, r.run_id
                LIMIT ?
                """,
                (config_id, *selection_parameters, selection.max_rows + 1),
            ).fetchall()
    except sqlite3.OperationalError as exc:
        raise LedgerNotFoundError("ledger has no performance evidence migration") from exc
    if len(rows) > selection.max_rows:
        raise LedgerConflictError("performance provenance exceeds the bounded row limit")
    _require_exact_selection_rows(rows, selection)
    output: list[PerformanceDatasetProvenance] = []
    seen: set[str] = set()
    for row in rows:
        run_id = str(row["run_id"])
        if run_id in seen:
            raise LedgerConflictError("performance provenance returned duplicate runs")
        seen.add(run_id)
        wdl_loss_thresholds = _integer_tuple_json(
            str(row["wdl_loss_thresholds_json"]),
            "wdl_loss_thresholds_json",
        )
        output.append(
            PerformanceDatasetProvenance(
                config_id=str(row["config_id"]),
                run_id=run_id,
                bundle_id=str(row["bundle_id"]),
                json_acquisition_id=str(row["json_acquisition_id"]),
                pgn_acquisition_id=str(row["pgn_acquisition_id"]),
                username=str(row["username"]),
                source_adapter_version=str(row["source_adapter_version"]),
                contract_version=str(row["contract_version"]),
                engine_name=str(row["engine_name"]),
                engine_author=str(row["engine_author"]),
                engine_adapter_version=str(row["engine_adapter_version"]),
                engine_binary_sha256=str(row["engine_binary_sha256"]),
                engine_resolved_path=str(row["engine_resolved_path"]),
                node_limit=int(row["node_limit"]),
                threads=int(row["threads"]),
                hash_mebibytes=int(row["hash_mebibytes"]),
                wdl_loss_thresholds=wdl_loss_thresholds,
                winning_expectation_millionths=int(
                    row["winning_expectation_millionths"]
                ),
                json_source_retrieved_at_utc=parse_utc_text(
                    str(row["json_source_retrieved_at_utc"]),
                    "json_source_retrieved_at_utc",
                ),
                pgn_source_retrieved_at_utc=parse_utc_text(
                    str(row["pgn_source_retrieved_at_utc"]),
                    "pgn_source_retrieved_at_utc",
                ),
                analysis_recorded_at_utc=parse_utc_text(
                    str(row["analysis_recorded_at_utc"]),
                    "analysis_recorded_at_utc",
                ),
                requested_game_offset=int(row["requested_game_offset"]),
                requested_max_games=int(row["requested_max_games"]),
                analysed_game_count=int(row["game_count"]),
                position_count=int(row["position_count"]),
                transition_count=int(row["transition_count"]),
                strict_bundle_item_count=int(row["strict_bundle_item_count"]),
            )
        )
    return tuple(output)


def read_chronological_player_performance(
    database_path: Path,
    *,
    config_id: str,
    username: str,
    selection: PerformanceDatasetSelection | None = None,
) -> tuple[ChronologicalPlayerPerformanceRow, ...]:
    """Read one config's postgame rows in start-time order for snapshot compilation."""

    config_id = require_nonempty(config_id, "config_id")
    username = require_nonempty(username, "username")
    if not database_path.is_file():
        raise LedgerNotFoundError(f"ledger does not exist: {database_path}")
    selection_clauses, selection_parameters = _dataset_filter_sql(selection)
    where_selection = "".join(f" AND {clause}" for clause in selection_clauses)
    row_limit = selection.max_rows if selection is not None else MAX_PERFORMANCE_DATASET_ROWS
    try:
        with closing(_connect(database_path, read_only=True)) as connection:
            rows = connection.execute(
                f"""
                SELECT c.config_id, c.run_id, r.bundle_id,
                       r.json_acquisition_id, r.pgn_acquisition_id,
                       r.source_adapter_version,
                       r.recorded_at_utc AS analysis_recorded_at_utc,
                       p.item_count AS strict_bundle_item_count,
                       g.ratings_available_at_utc AS ratings_observed_for_game_at_utc,
                       j.retrieved_at_utc AS json_source_retrieved_at_utc,
                       q.retrieved_at_utc AS pgn_source_retrieved_at_utc,
                       g.*, a.*,
                       e.contract_version, e.engine_name, e.engine_author,
                       e.adapter_version AS engine_adapter_version,
                       e.engine_binary_sha256, e.engine_resolved_path,
                       e.node_limit, e.threads, e.hash_mebibytes,
                       e.wdl_loss_thresholds_json,
                       e.winning_expectation_millionths
                FROM performance_completed_games_v1 AS c
                JOIN performance_games_v1 AS g
                  ON g.run_id = c.run_id AND g.source_game_id = c.source_game_id
                JOIN performance_player_game_aggregates_v1 AS a
                  ON a.run_id = c.run_id AND a.source_game_id = c.source_game_id
                JOIN performance_analysis_runs_v1 AS r ON r.run_id = c.run_id
                JOIN performance_engine_configs_v1 AS e
                  ON e.config_id = c.config_id
                JOIN chesscom_parsed_observations_v2 AS p
                  ON p.acquisition_id = r.json_acquisition_id
                 AND p.parser_version = r.json_parser_version
                 AND p.response_kind = 'month_json'
                JOIN source_observations_v2 AS j
                  ON j.acquisition_id = r.json_acquisition_id
                JOIN source_observations_v2 AS q
                  ON q.acquisition_id = r.pgn_acquisition_id
                WHERE c.config_id = ? AND a.player_username = ? COLLATE NOCASE
                  {where_selection}
                ORDER BY g.start_time_utc, g.end_time_utc, g.source_game_id
                LIMIT ?
                """,
                (config_id, username, *selection_parameters, row_limit + 1),
            ).fetchall()
    except sqlite3.OperationalError as exc:
        raise LedgerNotFoundError("ledger has no performance evidence migration") from exc
    if len(rows) > row_limit:
        raise LedgerConflictError("performance dataset exceeds the bounded row limit")
    _require_exact_selection_rows(rows, selection)
    output: list[ChronologicalPlayerPerformanceRow] = []
    seen: set[str] = set()
    for row in rows:
        source_game_id = str(row["source_game_id"])
        if source_game_id in seen:
            raise LedgerConflictError("performance reader found duplicate completed games")
        seen.add(source_game_id)
        color = str(row["player_color"])
        if color == "white":
            player_rating = int(row["white_rating_postgame_observed"])
            opponent_rating = int(row["black_rating_postgame_observed"])
            player_outcome = {
                "1-0": "win",
                "0-1": "loss",
                "1/2-1/2": "draw",
            }[str(row["result"])]
        else:
            player_rating = int(row["black_rating_postgame_observed"])
            opponent_rating = int(row["white_rating_postgame_observed"])
            player_outcome = {
                "1-0": "loss",
                "0-1": "win",
                "1/2-1/2": "draw",
            }[str(row["result"])]
        end = parse_utc_text(str(row["end_time_utc"]), "end_time_utc")
        threshold_counts = _integer_tuple_json(
            str(row["wdl_loss_threshold_counts_json"]),
            "wdl_loss_threshold_counts_json",
        )
        thresholds = _integer_tuple_json(
            str(row["wdl_loss_thresholds_json"]), "wdl_loss_thresholds_json"
        )
        if len(threshold_counts) != len(thresholds):
            raise LedgerConflictError(
                "performance threshold counts do not match engine thresholds"
            )
        output.append(
            ChronologicalPlayerPerformanceRow(
                config_id=str(row["config_id"]),
                run_id=str(row["run_id"]),
                source_game_id=source_game_id,
                bundle_id=str(row["bundle_id"]),
                json_acquisition_id=str(row["json_acquisition_id"]),
                pgn_acquisition_id=str(row["pgn_acquisition_id"]),
                canonical_game_url=str(row["canonical_game_url"]),
                start_time_utc=parse_utc_text(
                    str(row["start_time_utc"]), "start_time_utc"
                ),
                end_time_utc=end,
                retrospective_features_eligible_at_utc=end,
                features_available_at_utc=parse_utc_text(
                    str(row["analysis_recorded_at_utc"]),
                    "features_available_at_utc",
                ),
                ratings_observed_for_game_at_utc=parse_utc_text(
                    str(row["ratings_observed_for_game_at_utc"]),
                    "ratings_observed_for_game_at_utc",
                ),
                json_source_retrieved_at_utc=parse_utc_text(
                    str(row["json_source_retrieved_at_utc"]),
                    "json_source_retrieved_at_utc",
                ),
                pgn_source_retrieved_at_utc=parse_utc_text(
                    str(row["pgn_source_retrieved_at_utc"]),
                    "pgn_source_retrieved_at_utc",
                ),
                analysis_recorded_at_utc=parse_utc_text(
                    str(row["analysis_recorded_at_utc"]),
                    "analysis_recorded_at_utc",
                ),
                strict_bundle_item_count=int(row["strict_bundle_item_count"]),
                username=str(row["player_username"]),
                player_color=color,
                opponent_username=str(row["opponent_username"]),
                result=str(row["result"]),
                player_outcome=player_outcome,
                time_class=str(row["time_class"]),
                time_control=str(row["time_control"]),
                player_rating_postgame_observed=player_rating,
                opponent_rating_postgame_observed=opponent_rating,
                move_count=int(row["move_count"]),
                mean_wdl_loss_millionths=float(row["mean_wdl_loss_millionths"]),
                max_wdl_loss_millionths=int(row["max_wdl_loss_millionths"]),
                p90_wdl_loss_millionths=int(row["p90_wdl_loss_millionths"]),
                mean_centipawn_loss=(
                    float(row["mean_centipawn_loss"])
                    if row["mean_centipawn_loss"] is not None
                    else None
                ),
                max_centipawn_loss=(
                    int(row["max_centipawn_loss"])
                    if row["max_centipawn_loss"] is not None
                    else None
                ),
                wdl_loss_threshold_counts=threshold_counts,
                missed_winning_advantages=int(row["missed_winning_advantages"]),
                missed_forced_mates=int(row["missed_forced_mates"]),
                source_adapter_version=str(row["source_adapter_version"]),
                contract_version=str(row["contract_version"]),
                engine_name=str(row["engine_name"]),
                engine_author=str(row["engine_author"]),
                engine_adapter_version=str(row["engine_adapter_version"]),
                engine_binary_sha256=str(row["engine_binary_sha256"]),
                engine_resolved_path=str(row["engine_resolved_path"]),
                node_limit=int(row["node_limit"]),
                threads=int(row["threads"]),
                hash_mebibytes=int(row["hash_mebibytes"]),
                wdl_loss_thresholds=thresholds,
                winning_expectation_millionths=int(
                    row["winning_expectation_millionths"]
                ),
            )
        )
    return tuple(output)


__all__ = [
    "ChronologicalPlayerPerformanceRow",
    "PERFORMANCE_MIGRATION_ID",
    "PERFORMANCE_SOURCE_PERSISTENCE_MIGRATION_ID",
    "PerformanceBatchPlan",
    "PerformanceDatasetProvenance",
    "PerformanceDatasetSelection",
    "PerformanceEvidenceStore",
    "PerformanceRecordResult",
    "PerformanceSourceBatchPlan",
    "PerformanceSourceRecordResult",
    "plan_performance_batch",
    "plan_performance_source_batch",
    "read_chronological_player_performance",
    "read_performance_dataset_provenance",
    "read_performance_status",
    "run_performance_batch",
    "run_performance_source_batch",
]
