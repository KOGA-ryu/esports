"""Read-only bridge from deep tactical evidence to strict puzzle JSONL."""

from __future__ import annotations

from contextlib import ExitStack, closing
from dataclasses import dataclass
from datetime import datetime
import hashlib
import os
from pathlib import Path
import re
import sqlite3
import stat
import tempfile

from probability_lab.chesscom import (
    CHESSCOM_STRICT_BUNDLE_ASSESSOR_VERSION,
    CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION,
)
from probability_lab.domain import DomainValidationError, parse_utc_text
from probability_lab.ledger import LedgerNotFoundError
from probability_lab.puzzles import (
    EngineEvidence,
    EvidenceReference,
    PuzzleCandidate,
    PuzzleStatus,
    SourceGameProvenance,
    dump_puzzle_jsonl,
)
from probability_lab.tactical_pgn import MAX_TACTICAL_PGN_BYTES


_UCI_MOVE = re.compile(r"[a-h][1-8][a-h][1-8][qrbn]?")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_VALIDATED_REASONS = frozenset(
    {"deep_centipawn_loss_threshold_met", "deep_mate_loss_confirmed"}
)


@dataclass(frozen=True, slots=True)
class TacticalPuzzleExport:
    """One deterministic read of a tactical run and its eligible puzzles."""

    run_id: str
    source_record_id: str
    provenance_mode: str
    records: tuple[PuzzleCandidate, ...]


@dataclass(frozen=True, slots=True)
class _SourceAuthority:
    provider: str
    acquisition_id: str
    acquisition_sha256: str
    acquired_at_utc: datetime
    metadata: dict[str, str]
    provenance_mode: str
    chesscom_bundle_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _GameIdentity:
    game_id: str
    source_url: str


def _table_exists(connection: sqlite3.Connection, table: str) -> bool:
    return (
        connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
        ).fetchone()
        is not None
    )


def _verify_tactical_raw_evidence(
    database_path: Path, source: sqlite3.Row
) -> None:
    """Verify exact content-addressed PGN bytes without following symlinks."""

    error = "tactical source raw evidence failed integrity verification"
    source_hash = source["source_content_sha256"]
    byte_length = source["source_byte_length"]
    recorded_relative = source["raw_content_path"]
    if (
        not isinstance(source_hash, str)
        or _SHA256.fullmatch(source_hash) is None
        or isinstance(byte_length, bool)
        or not isinstance(byte_length, int)
        or not 1 <= byte_length <= MAX_TACTICAL_PGN_BYTES
        or not isinstance(recorded_relative, str)
    ):
        raise DomainValidationError(error)
    expected_relative = (
        Path("raw")
        / "sha256"
        / source_hash[:2]
        / f"{source_hash}.pgn"
    )
    if recorded_relative != expected_relative.as_posix():
        raise DomainValidationError(error)
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY"):
        raise DomainValidationError(error)

    common_flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | os.O_NOFOLLOW
    directory_flags = common_flags | os.O_DIRECTORY
    file_flags = common_flags | getattr(os, "O_NONBLOCK", 0)
    try:
        resolved_database = database_path.resolve(strict=True)
        evidence_root = resolved_database.parent / (
            f"{resolved_database.name}.tactical-evidence"
        )
        with ExitStack() as descriptors:
            current = os.open(evidence_root, directory_flags)
            descriptors.callback(os.close, current)
            for component in expected_relative.parts[:-1]:
                current = os.open(
                    component,
                    directory_flags,
                    dir_fd=current,
                )
                descriptors.callback(os.close, current)
            raw = os.open(
                expected_relative.name,
                file_flags,
                dir_fd=current,
            )
            descriptors.callback(os.close, raw)
            metadata = os.fstat(raw)
            if (
                not stat.S_ISREG(metadata.st_mode)
                or metadata.st_size != byte_length
                or not 1 <= metadata.st_size <= MAX_TACTICAL_PGN_BYTES
            ):
                raise DomainValidationError(error)
            digest = hashlib.sha256()
            remaining = metadata.st_size
            while remaining:
                chunk = os.read(raw, min(64 * 1024, remaining))
                if not chunk:
                    raise DomainValidationError(error)
                digest.update(chunk)
                remaining -= len(chunk)
            if os.read(raw, 1) or digest.hexdigest() != source_hash:
                raise DomainValidationError(error)
    except DomainValidationError:
        raise
    except (OSError, TypeError, ValueError):
        raise DomainValidationError(error) from None


def _is_validated_acquisition(
    connection: sqlite3.Connection,
    *,
    assessment_table: str,
    acquisition_id: str,
) -> bool:
    dispositions = {
        row["disposition"]
        for row in connection.execute(
            f"SELECT disposition FROM {assessment_table} WHERE acquisition_id = ?",
            (acquisition_id,),
        ).fetchall()
    }
    return "validated" in dispositions and "blocked" not in dispositions


def _validated_bundle_ids(
    connection: sqlite3.Connection, *, pgn_acquisition_id: str
) -> tuple[str, ...]:
    required = {
        "chesscom_month_bundles_v3",
        "chesscom_month_bundle_assessments_v3",
        "chesscom_parsed_observations_v2",
    }
    if not all(_table_exists(connection, table) for table in required):
        return ()
    rows = connection.execute(
        """
        SELECT bundle.bundle_id
        FROM chesscom_month_bundles_v3 AS bundle
        WHERE bundle.pgn_acquisition_id = ?
          AND bundle.trust_contract_version = ?
          AND EXISTS (
              SELECT 1 FROM chesscom_parsed_observations_v2 AS parsed
              WHERE parsed.acquisition_id = bundle.pgn_acquisition_id
                AND parsed.parser_version = bundle.pgn_parser_version
                AND parsed.response_kind = 'month_pgn'
          )
          AND EXISTS (
              SELECT 1 FROM chesscom_month_bundle_assessments_v3 AS assessment
              WHERE assessment.bundle_id = bundle.bundle_id
                AND assessment.disposition = 'validated'
                AND assessment.assessor_version = ?
          )
          AND NOT EXISTS (
              SELECT 1 FROM chesscom_month_bundle_assessments_v3 AS assessment
              WHERE assessment.bundle_id = bundle.bundle_id
                AND assessment.disposition = 'divergent'
          )
        ORDER BY bundle.bundle_id
        """,
        (
            pgn_acquisition_id,
            CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION,
            CHESSCOM_STRICT_BUNDLE_ASSESSOR_VERSION,
        ),
    ).fetchall()
    return tuple(row["bundle_id"] for row in rows)


def _source_authority(
    connection: sqlite3.Connection, source: sqlite3.Row
) -> _SourceAuthority:
    preserved_at_utc = source["tactical_preserved_at_utc"]
    if preserved_at_utc is None:
        raise DomainValidationError(
            "tactical source preservation provenance is missing; replay the exact "
            "PGN bytes before puzzle export"
        )
    common = {
        "tactical_parser_version": source["parser_version"],
        "tactical_raw_content_path": source["raw_content_path"],
        "tactical_source_id": source["source_id"],
        "tactical_source_record_id": source["source_record_id"],
    }
    source_id = source["source_id"]
    source_hash = source["source_content_sha256"]

    v2_required = {"source_observations_v2", "source_observation_assessments_v2"}
    if all(_table_exists(connection, table) for table in v2_required):
        observation = connection.execute(
            "SELECT * FROM source_observations_v2 WHERE acquisition_id = ?",
            (source_id,),
        ).fetchone()
        if observation is not None and observation["content_hash"] == source_hash:
            source_kind = observation["source_kind"]
            validated = _is_validated_acquisition(
                connection,
                assessment_table="source_observation_assessments_v2",
                acquisition_id=source_id,
            )
            if source_kind == "chesscom_player_month_pgn":
                if not validated:
                    raise DomainValidationError(
                        "Chess.com PGN source observation is not validated"
                    )
                bundle_ids = _validated_bundle_ids(
                    connection, pgn_acquisition_id=source_id
                )
                if not bundle_ids:
                    raise DomainValidationError(
                        "Chess.com PGN is not part of a validated JSON/PGN month bundle"
                    )
                bundle_metadata = {
                    "chesscom_bundle_assessor_version": (
                        CHESSCOM_STRICT_BUNDLE_ASSESSOR_VERSION
                    ),
                    "chesscom_bundle_ids": ",".join(bundle_ids),
                    "chesscom_bundle_trust_contract_version": (
                        CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION
                    ),
                }
                if len(bundle_ids) == 1:
                    bundle_metadata["chesscom_bundle_id"] = bundle_ids[0]
                return _SourceAuthority(
                    provider="chesscom",
                    acquisition_id=source_id,
                    acquisition_sha256=source_hash,
                    acquired_at_utc=parse_utc_text(
                        observation["retrieved_at_utc"], "retrieved_at_utc"
                    ),
                    metadata={
                        **common,
                        **bundle_metadata,
                        "provenance_mode": "validated_chesscom_month_bundle",
                        "source_kind": source_kind,
                    },
                    provenance_mode="validated_chesscom_month_bundle",
                    chesscom_bundle_ids=bundle_ids,
                )
            if validated:
                return _SourceAuthority(
                    provider=source_kind,
                    acquisition_id=source_id,
                    acquisition_sha256=source_hash,
                    acquired_at_utc=parse_utc_text(
                        observation["retrieved_at_utc"], "retrieved_at_utc"
                    ),
                    metadata={
                        **common,
                        "provenance_mode": "validated_source_acquisition",
                        "source_kind": source_kind,
                    },
                    provenance_mode="validated_source_acquisition",
                )

    legacy_required = {"source_acquisitions", "source_acquisition_assessments"}
    if all(_table_exists(connection, table) for table in legacy_required):
        acquisition = connection.execute(
            "SELECT * FROM source_acquisitions WHERE acquisition_id = ?",
            (source_id,),
        ).fetchone()
    else:
        acquisition = None
    if acquisition is not None and acquisition["content_hash"] == source_hash:
        source_kind = acquisition["source_kind"]
        if source_kind == "chesscom_player_month_pgn":
            raise DomainValidationError(
                "legacy Chess.com PGN acquisition has no validated month bundle"
            )
        if _is_validated_acquisition(
            connection,
            assessment_table="source_acquisition_assessments",
            acquisition_id=source_id,
        ):
            return _SourceAuthority(
                provider=source_kind,
                acquisition_id=source_id,
                acquisition_sha256=source_hash,
                acquired_at_utc=parse_utc_text(
                    acquisition["retrieved_at_utc"], "retrieved_at_utc"
                ),
                metadata={
                    **common,
                    "provenance_mode": "validated_source_acquisition",
                    "source_kind": source_kind,
                },
                provenance_mode="validated_source_acquisition",
            )

    return _SourceAuthority(
        provider="local_tactical_pgn",
        acquisition_id=source["source_record_id"],
        acquisition_sha256=source_hash,
        acquired_at_utc=parse_utc_text(
            preserved_at_utc, "preserved_at_utc"
        ),
        metadata={
            **common,
            "provenance_mode": "content_addressed_local_tactical_pgn",
        },
        provenance_mode="content_addressed_local_tactical_pgn",
    )


def _trusted_chesscom_game(
    connection: sqlite3.Connection,
    *,
    source_record_id: str,
    tactical_match_id: str,
    authority: _SourceAuthority,
) -> _GameIdentity | None:
    """Promote one Link claim only through the exact validated bundle."""

    if not authority.chesscom_bundle_ids:
        return None
    required = {
        "tactical_pgn_link_claims",
        "chesscom_month_bundles_v3",
        "chesscom_month_bundle_games_v3",
        "chesscom_parsed_observations_v2",
        "chesscom_month_pgn_games_v2",
        "chesscom_month_json_games_v2",
    }
    if not all(_table_exists(connection, table) for table in required):
        raise DomainValidationError("trusted Chess.com game mapping tables are missing")
    placeholders = ", ".join("?" for _ in authority.chesscom_bundle_ids)
    rows = connection.execute(
        f"""
        SELECT bundle.bundle_id, pgn.source_game_id, pgn.canonical_game_url
        FROM tactical_pgn_link_claims AS claim
        JOIN chesscom_month_bundles_v3 AS bundle
          ON bundle.bundle_id IN ({placeholders})
         AND bundle.pgn_acquisition_id = ?
         AND bundle.trust_contract_version = ?
        JOIN chesscom_parsed_observations_v2 AS pgn_parsed
          ON pgn_parsed.acquisition_id = bundle.pgn_acquisition_id
         AND pgn_parsed.parser_version = bundle.pgn_parser_version
         AND pgn_parsed.response_kind = 'month_pgn'
        JOIN chesscom_parsed_observations_v2 AS json_parsed
          ON json_parsed.acquisition_id = bundle.json_acquisition_id
         AND json_parsed.parser_version = bundle.json_parser_version
         AND json_parsed.response_kind = 'month_json'
        JOIN chesscom_month_bundle_games_v3 AS contract
          ON contract.bundle_id = bundle.bundle_id
        JOIN chesscom_month_pgn_games_v2 AS pgn
          ON pgn.acquisition_id = bundle.pgn_acquisition_id
         AND pgn.parser_version = bundle.pgn_parser_version
         AND pgn.source_game_id = contract.source_game_id
         AND pgn.canonical_game_url = claim.claimed_url
        JOIN chesscom_month_json_games_v2 AS json
          ON json.acquisition_id = bundle.json_acquisition_id
         AND json.parser_version = bundle.json_parser_version
         AND json.source_game_id = contract.source_game_id
         AND json.canonical_game_url = pgn.canonical_game_url
         AND json.rules = contract.json_rules
        WHERE claim.source_record_id = ?
          AND claim.tactical_match_id = ?
          AND claim.trust_state = 'untrusted_pgn_header'
          AND contract.json_mainline_hash = contract.pgn_mainline_hash
          AND contract.json_rules = 'chess'
          AND contract.json_variant_semantics <> 'nonstandard'
          AND contract.pgn_variant_semantics <> 'nonstandard'
        ORDER BY pgn.source_game_id
        """,
        (
            *authority.chesscom_bundle_ids,
            authority.acquisition_id,
            CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION,
            source_record_id,
            tactical_match_id,
        ),
    ).fetchall()
    identities_by_bundle: dict[str, set[tuple[str, str]]] = {
        bundle_id: set() for bundle_id in authority.chesscom_bundle_ids
    }
    for row in rows:
        identities_by_bundle[row["bundle_id"]].add(
            (row["source_game_id"], row["canonical_game_url"])
        )
    if any(len(identities) != 1 for identities in identities_by_bundle.values()):
        raise DomainValidationError(
            "tactical game does not map exactly once through every validated "
            "Chess.com bundle"
        )
    identities = {
        identity
        for bundle_identities in identities_by_bundle.values()
        for identity in bundle_identities
    }
    if len(identities) != 1:
        raise DomainValidationError(
            "validated Chess.com bundles disagree on the tactical game mapping"
        )
    game_id, source_url = next(iter(identities))
    return _GameIdentity(game_id=game_id, source_url=source_url)


def _number_text(value: object) -> str:
    if isinstance(value, float):
        return format(value, ".15g")
    return str(value)


def _solution(row: sqlite3.Row) -> tuple[str, ...]:
    best_move = row["deep_best_move_uci"]
    played_move = row["played_move_uci"]
    moves = tuple(row["deep_pv_uci"].split())
    if (
        not moves
        or any(_UCI_MOVE.fullmatch(move) is None for move in moves)
        or _UCI_MOVE.fullmatch(best_move) is None
        or _UCI_MOVE.fullmatch(played_move) is None
        or moves[0] != best_move
    ):
        raise DomainValidationError(
            f"tactical candidate {row['candidate_id']} has an inconsistent deep PV/best move"
        )
    if best_move == played_move:
        raise DomainValidationError(
            f"tactical candidate {row['candidate_id']} does not differ from the played move"
        )
    return moves


def _validate_reason(row: sqlite3.Row, run: sqlite3.Row) -> None:
    reason = row["reason_code"]
    if reason not in _VALIDATED_REASONS:
        raise DomainValidationError(
            f"tactical candidate {row['candidate_id']} has an unsupported validation reason"
        )
    if reason == "deep_centipawn_loss_threshold_met":
        loss = row["deep_centipawn_loss"]
        if loss is None or loss < run["validation_minimum_loss_cp"]:
            raise DomainValidationError(
                f"tactical candidate {row['candidate_id']} contradicts its validation reason"
            )
    elif not row["deep_mate_transition"] or row["deep_ordering_loss"] <= 0:
        raise DomainValidationError(
            f"tactical candidate {row['candidate_id']} contradicts its validation reason"
        )


def _difficulty_features(row: sqlite3.Row, solution_plies: int) -> dict[str, float]:
    features = {
        "deep_mate_transition": float(row["deep_mate_transition"]),
        "deep_ordering_loss": float(row["deep_ordering_loss"]),
        "deep_post_depth": float(row["deep_post_depth"]),
        "deep_post_nodes": float(row["deep_post_nodes"]),
        "deep_pre_depth": float(row["deep_pre_depth"]),
        "deep_pre_nodes": float(row["deep_pre_nodes"]),
        "solution_plies": float(solution_plies),
    }
    optional = {
        "deep_centipawn_loss": row["deep_centipawn_loss"],
        "deep_post_centipawns_for_mover": row[
            "deep_post_centipawns_for_mover"
        ],
        "deep_post_mate_for_mover": row["deep_post_mate_for_mover"],
        "deep_pre_centipawns_for_mover": row["deep_pre_centipawns_for_mover"],
        "deep_pre_mate_for_mover": row["deep_pre_mate_for_mover"],
    }
    features.update(
        {name: float(value) for name, value in optional.items() if value is not None}
    )
    return features


def _engine_evidence(run: sqlite3.Row, row: sqlite3.Row) -> EngineEvidence:
    if row["deep_run_id"] != run["deep_run_id"]:
        raise DomainValidationError("tactical candidate deep run does not match its run")
    parameters = {
        "clear_hash_each_position": (
            "true" if run["clear_hash_each_position"] else "false"
        ),
        "deep_best_move_uci": row["deep_best_move_uci"],
        "deep_post_depth": str(row["deep_post_depth"]),
        "deep_post_nodes": str(row["deep_post_nodes"]),
        "deep_post_score_kind": row["deep_post_score_kind"],
        "deep_pre_depth": str(row["deep_pre_depth"]),
        "deep_pre_nodes": str(row["deep_pre_nodes"]),
        "deep_pre_score_kind": row["deep_pre_score_kind"],
        "deep_pv_uci": row["deep_pv_uci"],
        "engine_author": run["engine_author"],
        "engine_resolved_path": run["engine_resolved_path"],
        "hash_mebibytes": str(run["hash_mebibytes"]),
        "max_engine_output_bytes": str(run["max_engine_output_bytes"]),
        "node_limit": str(run["validation_node_limit"]),
        "threads": str(run["threads"]),
        "timeout_seconds": _number_text(run["timeout_seconds"]),
        "uci_show_wdl": "true" if run["uci_show_wdl"] else "false",
        "validation_minimum_loss_cp": str(run["validation_minimum_loss_cp"]),
    }
    return EngineEvidence(
        run_id=row["deep_run_id"],
        engine_name=run["engine_name"],
        engine_binary_sha256=run["engine_binary_sha256"],
        adapter_version=run["engine_adapter_version"],
        source_position_index=row["ply"] - 1,
        analysis_parameters=parameters,
    )


def read_tactical_puzzle_export(
    database_path: Path, *, run_id: str
) -> TacticalPuzzleExport:
    """Build strict puzzle records from one run without opening SQLite writable."""

    if not database_path.is_file():
        raise LedgerNotFoundError(f"ledger does not exist: {database_path}")
    uri = database_path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        connection.execute("BEGIN")
        try:
            run = connection.execute(
                "SELECT * FROM tactical_extraction_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        except sqlite3.OperationalError as exc:
            raise LedgerNotFoundError("ledger has no tactical extraction migration") from exc
        if run is None:
            raise LedgerNotFoundError(f"tactical extraction run does not exist: {run_id}")
        try:
            source = connection.execute(
                "SELECT source.*, preservation.preserved_at_utc "
                "AS tactical_preserved_at_utc "
                "FROM tactical_pgn_sources AS source "
                "LEFT JOIN tactical_source_preservations AS preservation "
                "ON preservation.source_record_id = source.source_record_id "
                "WHERE source.source_record_id = ?",
                (run["source_record_id"],),
            ).fetchone()
            rows = connection.execute(
                "SELECT * FROM tactical_candidates "
                "WHERE run_id = ? AND status = 'validated' ORDER BY candidate_id",
                (run_id,),
            ).fetchall()
        except sqlite3.OperationalError as exc:
            raise LedgerNotFoundError(
                "tactical evidence schema predates puzzle export provenance"
            ) from exc
        if source is None:
            raise DomainValidationError("tactical run references a missing source")
        _verify_tactical_raw_evidence(database_path, source)
        if len(rows) != run["validated_candidate_count"]:
            raise DomainValidationError("tactical run validated-candidate count disagrees")
        authority = _source_authority(connection, source)
        records: list[PuzzleCandidate] = []
        for row in rows:
            solution = _solution(row)
            _validate_reason(row, run)
            trusted_game = _trusted_chesscom_game(
                connection,
                source_record_id=source["source_record_id"],
                tactical_match_id=row["match_id"],
                authority=authority,
            )
            metadata = dict(authority.metadata)
            metadata["tactical_candidate_id"] = row["candidate_id"]
            metadata["tactical_candidate_ply_one_based"] = str(row["ply"])
            if trusted_game is not None:
                metadata["trusted_chesscom_game_id"] = trusted_game.game_id
                metadata["trusted_link_basis"] = (
                    "exact_source_hash+all_strict_v3_bundles+parser_versions+"
                    "standard_normalized_mainline+normalized_url"
                )
            records.append(
                PuzzleCandidate(
                    status=PuzzleStatus.ENGINE_VALIDATED,
                    source_game=SourceGameProvenance(
                        provider=authority.provider,
                        game_id=(
                            trusted_game.game_id
                            if trusted_game is not None
                            else row["match_id"]
                        ),
                        source_ply=row["ply"] - 1,
                        acquisition_id=authority.acquisition_id,
                        acquisition_sha256=authority.acquisition_sha256,
                        acquired_at_utc=authority.acquired_at_utc,
                        source_url=(
                            trusted_game.source_url
                            if trusted_game is not None
                            else None
                        ),
                        metadata=metadata,
                    ),
                    fen=row["pre_move_fen"],
                    side_to_move=row["side_to_move"],
                    solution_uci=solution,
                    themes=(),
                    theme_evidence={},
                    engine_evidence=_engine_evidence(run, row),
                    validation_evidence=(
                        EvidenceReference(
                            evidence_type="tactical_deep_validation",
                            reference_id=row["candidate_id"],
                            details={
                                "deep_best_move_uci": row["deep_best_move_uci"],
                                "deep_run_id": row["deep_run_id"],
                                "played_move_uci": row["played_move_uci"],
                                "reason_code": row["reason_code"],
                                "tactical_extraction_run_id": run_id,
                            },
                        ),
                    ),
                    difficulty_features=_difficulty_features(row, len(solution)),
                )
            )
    return TacticalPuzzleExport(
        run_id=run_id,
        source_record_id=source["source_record_id"],
        provenance_mode=authority.provenance_mode,
        records=tuple(records),
    )


def write_tactical_puzzle_jsonl(
    output_path: Path, records: tuple[PuzzleCandidate, ...]
) -> int:
    """Atomically create deterministic JSONL, refusing every overwrite."""

    if not output_path.parent.is_dir():
        raise DomainValidationError(
            f"puzzle output directory does not exist: {output_path.parent}"
        )
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.", suffix=".tmp", dir=output_path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as output:
            count = dump_puzzle_jsonl(records, output)
            output.flush()
            os.fsync(output.fileno())
        os.chmod(temporary_path, 0o600)
        try:
            os.link(temporary_path, output_path)
        except FileExistsError:
            raise DomainValidationError(
                f"puzzle output already exists: {output_path}"
            ) from None
        directory = os.open(output_path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        return count
    finally:
        temporary_path.unlink(missing_ok=True)


__all__ = [
    "TacticalPuzzleExport",
    "read_tactical_puzzle_export",
    "write_tactical_puzzle_jsonl",
]
