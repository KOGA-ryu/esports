"""Dedicated append-only SQLite resumption for deep engine requests.

The store is created only as a direct, single-link mode-0600 file and never
installs tables into an arbitrary database.  Every completed request is stored
atomically with its complete ranked line set; replay rejects partial, foreign,
conflicting, or schema-modified state.
"""

from __future__ import annotations

from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
from typing import Final

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.engine_deep_execution import (
    EngineDeepBatchResult,
    EngineDeepEngineContract,
    EngineDeepEvidenceSet,
    EngineDeepExecutionError,
    EngineDeepLineObservation,
    _build_engine_deep_evidence_set_after_replay,
    _validate_engine_contract_for_plan,
    _validate_observation_binding,
    validate_engine_deep_batch_result,
)
from probability_lab.engine_episode_plan import (
    EngineDeepRequest,
    EngineEpisodePlan,
    validate_engine_episode_plan,
)


ENGINE_DEEP_STORE_VERSION: Final = "chess-engine-deep-store-v1"
ENGINE_DEEP_RUN_VERSION: Final = "chess-engine-deep-run-v1"
ENGINE_DEEP_STORED_REQUEST_RESULT_VERSION: Final = (
    "chess-engine-deep-stored-request-result-v1"
)
MAX_ENGINE_DEEP_STORE_BYTES: Final = 4 * 1024 * 1024 * 1024
MAX_ENGINE_DEEP_STORE_PV_JSON_BYTES: Final = 32 * 1024
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]*-v[0-9]+:[0-9a-f]{64}$")

_SCHEMA = """
CREATE TABLE engine_deep_store_meta_v1 (
    singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
    store_version TEXT NOT NULL,
    schema_sha256 TEXT NOT NULL
) STRICT;

CREATE TABLE engine_deep_episode_plans_v1 (
    plan_id TEXT PRIMARY KEY,
    evidence_set_id TEXT NOT NULL,
    episode_policy_id TEXT NOT NULL,
    request_count INTEGER NOT NULL CHECK(request_count >= 1),
    ordered_request_id_digest TEXT NOT NULL,
    content_hash TEXT NOT NULL
) STRICT;

CREATE TABLE engine_deep_engine_contracts_v1 (
    engine_contract_id TEXT PRIMARY KEY,
    adapter_version TEXT NOT NULL,
    episode_policy_id TEXT NOT NULL,
    engine_name TEXT NOT NULL,
    engine_author TEXT NOT NULL,
    engine_binary_sha256 TEXT NOT NULL,
    node_limit INTEGER NOT NULL CHECK(node_limit BETWEEN 1000 AND 1000000),
    alternative_line_count INTEGER NOT NULL CHECK(alternative_line_count BETWEEN 2 AND 10),
    threads INTEGER NOT NULL CHECK(threads = 1),
    hash_mebibytes INTEGER NOT NULL CHECK(hash_mebibytes BETWEEN 1 AND 1024),
    timeout_milliseconds INTEGER NOT NULL CHECK(timeout_milliseconds BETWEEN 2000 AND 120000),
    show_wdl INTEGER NOT NULL CHECK(show_wdl = 1),
    clear_hash_between_requests INTEGER NOT NULL CHECK(clear_hash_between_requests = 1),
    multipv_required INTEGER NOT NULL CHECK(multipv_required = 1),
    searchmoves_constrained INTEGER NOT NULL CHECK(searchmoves_constrained = 1),
    content_hash TEXT NOT NULL
) STRICT;

CREATE TABLE engine_deep_runs_v1 (
    run_id TEXT PRIMARY KEY,
    plan_id TEXT NOT NULL REFERENCES engine_deep_episode_plans_v1(plan_id),
    engine_contract_id TEXT NOT NULL REFERENCES engine_deep_engine_contracts_v1(engine_contract_id),
    content_hash TEXT NOT NULL,
    UNIQUE(plan_id, engine_contract_id)
) STRICT;

CREATE TABLE engine_deep_request_results_v1 (
    run_id TEXT NOT NULL REFERENCES engine_deep_runs_v1(run_id),
    request_id TEXT NOT NULL,
    request_kind TEXT NOT NULL CHECK(request_kind IN ('root_multipv_alternatives', 'root_played_move')),
    transition_id TEXT NOT NULL,
    expected_line_count INTEGER NOT NULL CHECK(expected_line_count BETWEEN 1 AND 10),
    stored_request_result_id TEXT NOT NULL,
    ordered_observation_id_digest TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    PRIMARY KEY(run_id, request_id),
    UNIQUE(run_id, stored_request_result_id)
) STRICT;

CREATE TABLE engine_deep_line_observations_v1 (
    run_id TEXT NOT NULL,
    request_id TEXT NOT NULL,
    line_rank INTEGER NOT NULL CHECK(line_rank BETWEEN 1 AND 10),
    observation_id TEXT NOT NULL,
    plan_id TEXT NOT NULL,
    request_kind TEXT NOT NULL CHECK(request_kind IN ('root_multipv_alternatives', 'root_played_move')),
    transition_id TEXT NOT NULL,
    root_node_id TEXT NOT NULL,
    engine_contract_id TEXT NOT NULL,
    fen TEXT NOT NULL,
    side_to_move TEXT NOT NULL CHECK(side_to_move IN ('white', 'black')),
    score_kind TEXT NOT NULL CHECK(score_kind IN ('cp', 'mate')),
    centipawns_white INTEGER,
    mate_for_white INTEGER,
    numeric_white INTEGER NOT NULL,
    wdl_white_win INTEGER NOT NULL CHECK(wdl_white_win BETWEEN 0 AND 1000),
    wdl_draw INTEGER NOT NULL CHECK(wdl_draw BETWEEN 0 AND 1000),
    wdl_white_loss INTEGER NOT NULL CHECK(wdl_white_loss BETWEEN 0 AND 1000),
    root_move_uci TEXT NOT NULL,
    depth INTEGER NOT NULL CHECK(depth >= 1),
    selective_depth INTEGER NOT NULL CHECK(selective_depth >= 0),
    nodes INTEGER NOT NULL CHECK(nodes >= 1),
    pv_uci_json TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    PRIMARY KEY(run_id, request_id, line_rank),
    UNIQUE(run_id, observation_id),
    FOREIGN KEY(run_id, request_id)
        REFERENCES engine_deep_request_results_v1(run_id, request_id),
    CHECK(wdl_white_win + wdl_draw + wdl_white_loss = 1000),
    CHECK(
        (score_kind = 'cp' AND centipawns_white IS NOT NULL AND mate_for_white IS NULL)
        OR
        (score_kind = 'mate' AND centipawns_white IS NULL AND mate_for_white IS NOT NULL)
    )
) STRICT;

CREATE INDEX engine_deep_line_request_order_v1
ON engine_deep_line_observations_v1(run_id, request_id, line_rank);

CREATE TRIGGER engine_deep_store_meta_v1_no_update
BEFORE UPDATE ON engine_deep_store_meta_v1
BEGIN SELECT RAISE(ABORT, 'engine deep metadata is append-only'); END;
CREATE TRIGGER engine_deep_store_meta_v1_no_delete
BEFORE DELETE ON engine_deep_store_meta_v1
BEGIN SELECT RAISE(ABORT, 'engine deep metadata is append-only'); END;
CREATE TRIGGER engine_deep_episode_plans_v1_no_update
BEFORE UPDATE ON engine_deep_episode_plans_v1
BEGIN SELECT RAISE(ABORT, 'engine deep plans are append-only'); END;
CREATE TRIGGER engine_deep_episode_plans_v1_no_delete
BEFORE DELETE ON engine_deep_episode_plans_v1
BEGIN SELECT RAISE(ABORT, 'engine deep plans are append-only'); END;
CREATE TRIGGER engine_deep_engine_contracts_v1_no_update
BEFORE UPDATE ON engine_deep_engine_contracts_v1
BEGIN SELECT RAISE(ABORT, 'engine deep contracts are append-only'); END;
CREATE TRIGGER engine_deep_engine_contracts_v1_no_delete
BEFORE DELETE ON engine_deep_engine_contracts_v1
BEGIN SELECT RAISE(ABORT, 'engine deep contracts are append-only'); END;
CREATE TRIGGER engine_deep_runs_v1_no_update
BEFORE UPDATE ON engine_deep_runs_v1
BEGIN SELECT RAISE(ABORT, 'engine deep runs are append-only'); END;
CREATE TRIGGER engine_deep_runs_v1_no_delete
BEFORE DELETE ON engine_deep_runs_v1
BEGIN SELECT RAISE(ABORT, 'engine deep runs are append-only'); END;
CREATE TRIGGER engine_deep_request_results_v1_no_update
BEFORE UPDATE ON engine_deep_request_results_v1
BEGIN SELECT RAISE(ABORT, 'engine deep request results are append-only'); END;
CREATE TRIGGER engine_deep_request_results_v1_no_delete
BEFORE DELETE ON engine_deep_request_results_v1
BEGIN SELECT RAISE(ABORT, 'engine deep request results are append-only'); END;
CREATE TRIGGER engine_deep_line_observations_v1_no_update
BEFORE UPDATE ON engine_deep_line_observations_v1
BEGIN SELECT RAISE(ABORT, 'engine deep lines are append-only'); END;
CREATE TRIGGER engine_deep_line_observations_v1_no_delete
BEFORE DELETE ON engine_deep_line_observations_v1
BEGIN SELECT RAISE(ABORT, 'engine deep lines are append-only'); END;
"""

_SCHEMA_SHA256: Final = hashlib.sha256(_SCHEMA.encode("utf-8")).hexdigest()
_EXPECTED_OBJECTS: Final = frozenset(
    {
        "engine_deep_store_meta_v1",
        "engine_deep_episode_plans_v1",
        "engine_deep_engine_contracts_v1",
        "engine_deep_runs_v1",
        "engine_deep_request_results_v1",
        "engine_deep_line_observations_v1",
        "engine_deep_line_request_order_v1",
        "engine_deep_store_meta_v1_no_update",
        "engine_deep_store_meta_v1_no_delete",
        "engine_deep_episode_plans_v1_no_update",
        "engine_deep_episode_plans_v1_no_delete",
        "engine_deep_engine_contracts_v1_no_update",
        "engine_deep_engine_contracts_v1_no_delete",
        "engine_deep_runs_v1_no_update",
        "engine_deep_runs_v1_no_delete",
        "engine_deep_request_results_v1_no_update",
        "engine_deep_request_results_v1_no_delete",
        "engine_deep_line_observations_v1_no_update",
        "engine_deep_line_observations_v1_no_delete",
    }
)


def _schema_object_fingerprint(connection: sqlite3.Connection) -> str:
    rows = connection.execute(
        "SELECT type, name, sql FROM sqlite_master "
        "WHERE name NOT LIKE 'sqlite_%' AND type IN ('table', 'index', 'trigger') "
        "ORDER BY type, name"
    ).fetchall()
    values = [
        {"name": str(row[1]), "sql": str(row[2]), "type": str(row[0])}
        for row in rows
    ]
    return hashlib.sha256(canonical_json(values).encode("utf-8")).hexdigest()


def _expected_schema_object_fingerprint() -> str:
    with closing(sqlite3.connect(":memory:")) as connection:
        connection.executescript(_SCHEMA)
        return _schema_object_fingerprint(connection)


_EXPECTED_SCHEMA_OBJECT_SHA256: Final = _expected_schema_object_fingerprint()


def _ordered_digest(values: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(value.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _run_id(
    episode_plan: EngineEpisodePlan,
    engine_contract: EngineDeepEngineContract,
) -> str:
    return semantic_id(
        ENGINE_DEEP_RUN_VERSION,
        {
            "engine_contract_id": engine_contract.contract_id,
            "plan_id": episode_plan._plan_id_unchecked(),
        },
    )


def _row_hash(values: dict[str, object]) -> str:
    return semantic_id("chess-engine-deep-store-row-v1", values)


def _canonical_direct_path(path: Path) -> Path:
    if not isinstance(path, Path) or not path.is_absolute():
        raise EngineDeepExecutionError("engine deep store path must be absolute")
    try:
        resolved = path.resolve(strict=False)
    except OSError:
        raise EngineDeepExecutionError(
            "engine deep store path cannot be resolved"
        ) from None
    if resolved != path:
        raise EngineDeepExecutionError(
            "engine deep store path must be canonical and contain no symlink"
        )
    try:
        parent = path.parent.lstat()
    except OSError:
        raise EngineDeepExecutionError(
            "engine deep store parent must exist"
        ) from None
    if not stat.S_ISDIR(parent.st_mode) or stat.S_ISLNK(parent.st_mode):
        raise EngineDeepExecutionError("engine deep store parent must be direct")
    return path


def _store_identity(path: Path, *, allow_empty: bool) -> tuple[int, int, int, int]:
    path = _canonical_direct_path(path)
    try:
        item = path.lstat()
    except OSError:
        raise EngineDeepExecutionError("engine deep store does not exist") from None
    if (
        not stat.S_ISREG(item.st_mode)
        or stat.S_IMODE(item.st_mode) != 0o600
        or item.st_nlink != 1
        or (not allow_empty and item.st_size == 0)
        or item.st_size > MAX_ENGINE_DEEP_STORE_BYTES
    ):
        raise EngineDeepExecutionError(
            "engine deep store must be direct, single-link, mode-0600 bounded SQLite"
        )
    return item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns


def _parent_identity(path: Path) -> tuple[int, int]:
    path = _canonical_direct_path(path)
    item = path.parent.lstat()
    return item.st_dev, item.st_ino


def _create_or_open_store(path: Path) -> tuple[bool, tuple[int, int, int, int]]:
    path = _canonical_direct_path(path)
    directory_flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    directory_flags |= getattr(os, "O_DIRECTORY", 0)
    directory_flags |= getattr(os, "O_NOFOLLOW", 0)
    directory_fd = os.open(path.parent, directory_flags)
    created = False
    try:
        flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(path.name, flags, 0o600, dir_fd=directory_fd)
            created = True
        except FileExistsError:
            descriptor = os.open(
                path.name,
                os.O_RDWR
                | getattr(os, "O_CLOEXEC", 0)
                | getattr(os, "O_NOFOLLOW", 0),
                dir_fd=directory_fd,
            )
        try:
            if created:
                os.fchmod(descriptor, 0o600)
            item = os.fstat(descriptor)
            if (
                not stat.S_ISREG(item.st_mode)
                or stat.S_IMODE(item.st_mode) != 0o600
                or item.st_nlink != 1
                or item.st_size > MAX_ENGINE_DEEP_STORE_BYTES
            ):
                raise EngineDeepExecutionError(
                    "engine deep store must be direct, single-link, "
                    "mode-0600 bounded SQLite"
                )
            identity = (item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns)
        finally:
            os.close(descriptor)
    except OSError as exc:
        raise EngineDeepExecutionError(
            "engine deep store cannot be opened safely"
        ) from exc
    finally:
        os.close(directory_fd)
    observed = _store_identity(path, allow_empty=created)
    if observed[:2] != identity[:2]:
        raise EngineDeepExecutionError("engine deep store pathname was rebound")
    return created, identity


def _connect(path: Path, *, read_only: bool) -> sqlite3.Connection:
    uri = path.as_uri() + ("?mode=ro" if read_only else "?mode=rw")
    try:
        connection = sqlite3.connect(uri, uri=True, timeout=5)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA trusted_schema = OFF")
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        if read_only:
            connection.execute("PRAGMA query_only = ON")
        else:
            mode = str(connection.execute("PRAGMA journal_mode = DELETE").fetchone()[0])
            if mode.lower() != "delete":
                raise EngineDeepExecutionError(
                    "engine deep store refused rollback-journal mode"
                )
            connection.execute("PRAGMA synchronous = FULL")
        return connection
    except (sqlite3.Error, OSError) as exc:
        raise EngineDeepExecutionError(
            "engine deep store cannot be connected"
        ) from exc


def _initialize_schema(connection: sqlite3.Connection) -> None:
    try:
        connection.executescript(
            "BEGIN IMMEDIATE;\n"
            + _SCHEMA
            + "\nINSERT INTO engine_deep_store_meta_v1 "
            + "(singleton, store_version, schema_sha256) VALUES "
            + f"(1, '{ENGINE_DEEP_STORE_VERSION}', '{_SCHEMA_SHA256}');\nCOMMIT;"
        )
    except sqlite3.Error as exc:
        raise EngineDeepExecutionError(
            "engine deep store initialization failed"
        ) from exc


def _verify_schema(connection: sqlite3.Connection) -> None:
    try:
        objects = {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master "
                "WHERE name NOT LIKE 'sqlite_%' "
                "AND type IN ('table', 'index', 'trigger')"
            )
        }
        if objects != _EXPECTED_OBJECTS:
            raise EngineDeepExecutionError(
                "existing database is not the dedicated engine deep store"
            )
        if _schema_object_fingerprint(connection) != _EXPECTED_SCHEMA_OBJECT_SHA256:
            raise EngineDeepExecutionError(
                "engine deep store schema definitions are not exact"
            )
        row = connection.execute(
            "SELECT singleton, store_version, schema_sha256 "
            "FROM engine_deep_store_meta_v1"
        ).fetchone()
        if (
            row is None
            or int(row["singleton"]) != 1
            or str(row["store_version"]) != ENGINE_DEEP_STORE_VERSION
            or str(row["schema_sha256"]) != _SCHEMA_SHA256
            or connection.execute(
                "SELECT COUNT(*) FROM engine_deep_store_meta_v1"
            ).fetchone()[0]
            != 1
        ):
            raise EngineDeepExecutionError("engine deep store metadata is invalid")
        if connection.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise EngineDeepExecutionError(
                "engine deep store foreign keys are invalid"
            )
    except EngineDeepExecutionError:
        raise
    except (sqlite3.Error, TypeError, ValueError) as exc:
        raise EngineDeepExecutionError(
            "engine deep store schema validation failed"
        ) from exc


def _insert_exact(
    connection: sqlite3.Connection,
    *,
    table: str,
    key_columns: tuple[str, ...],
    values: dict[str, object],
) -> bool:
    where = " AND ".join(f"{column} = ?" for column in key_columns)
    selected_columns = (*values.keys(), "content_hash")
    existing = connection.execute(
        f"SELECT {', '.join(selected_columns)} FROM {table} WHERE {where}",
        tuple(values[column] for column in key_columns),
    ).fetchone()
    content_hash = _row_hash(values)
    if existing is not None:
        if str(existing["content_hash"]) != content_hash or any(
            existing[column] != value for column, value in values.items()
        ):
            raise EngineDeepExecutionError(f"conflicting redefinition of {table}")
        return False
    columns = (*values.keys(), "content_hash")
    connection.execute(
        f"INSERT INTO {table} ({', '.join(columns)}) VALUES "
        f"({', '.join('?' for _ in columns)})",
        (*values.values(), content_hash),
    )
    return True


def _require_exact_row(
    connection: sqlite3.Connection,
    *,
    table: str,
    key_columns: tuple[str, ...],
    values: dict[str, object],
) -> bool:
    where = " AND ".join(f"{column} = ?" for column in key_columns)
    columns = (*values.keys(), "content_hash")
    row = connection.execute(
        f"SELECT {', '.join(columns)} FROM {table} WHERE {where}",
        tuple(values[column] for column in key_columns),
    ).fetchone()
    if row is None:
        return False
    if str(row["content_hash"]) != _row_hash(values) or any(
        row[column] != value for column, value in values.items()
    ):
        raise EngineDeepExecutionError(f"stored {table} failed exact replay")
    return True


def _plan_values(episode_plan: EngineEpisodePlan) -> dict[str, object]:
    request_ids = tuple(request.request_id for request in episode_plan.deep_requests)
    return {
        "plan_id": episode_plan._plan_id_unchecked(),
        "evidence_set_id": episode_plan.evidence_set_id,
        "episode_policy_id": episode_plan.policy.policy_id,
        "request_count": len(request_ids),
        "ordered_request_id_digest": _ordered_digest(request_ids),
    }


def _contract_values(contract: EngineDeepEngineContract) -> dict[str, object]:
    mapping = contract.to_mapping()
    return {
        "engine_contract_id": mapping["contract_id"],
        "adapter_version": mapping["adapter_version"],
        "episode_policy_id": mapping["episode_policy_id"],
        "engine_name": mapping["engine_name"],
        "engine_author": mapping["engine_author"],
        "engine_binary_sha256": mapping["engine_binary_sha256"],
        "node_limit": mapping["node_limit"],
        "alternative_line_count": mapping["alternative_line_count"],
        "threads": mapping["threads"],
        "hash_mebibytes": mapping["hash_mebibytes"],
        "timeout_milliseconds": mapping["timeout_milliseconds"],
        "show_wdl": 1,
        "clear_hash_between_requests": 1,
        "multipv_required": 1,
        "searchmoves_constrained": 1,
    }


def _run_values(
    episode_plan: EngineEpisodePlan,
    contract: EngineDeepEngineContract,
) -> dict[str, object]:
    return {
        "run_id": _run_id(episode_plan, contract),
        "plan_id": episode_plan._plan_id_unchecked(),
        "engine_contract_id": contract.contract_id,
    }


def _stored_request_result_values(
    run_id: str,
    request: EngineDeepRequest,
    observations: tuple[EngineDeepLineObservation, ...],
) -> dict[str, object]:
    observation_ids = tuple(item.observation_id for item in observations)
    content = {
        "engine_contract_id": observations[0].engine_contract_id,
        "expected_line_count": request.multi_pv,
        "ordered_observation_id_digest": _ordered_digest(observation_ids),
        "request_id": request.request_id,
        "request_kind": request.request_kind,
        "run_id": run_id,
        "transition_id": request.transition_id,
    }
    return {
        "run_id": run_id,
        "request_id": request.request_id,
        "request_kind": request.request_kind,
        "transition_id": request.transition_id,
        "expected_line_count": request.multi_pv,
        "stored_request_result_id": semantic_id(
            ENGINE_DEEP_STORED_REQUEST_RESULT_VERSION, content
        ),
        "ordered_observation_id_digest": _ordered_digest(observation_ids),
    }


def _observation_values(
    run_id: str,
    observation: EngineDeepLineObservation,
) -> dict[str, object]:
    return {
        "run_id": run_id,
        "request_id": observation.request_id,
        "line_rank": observation.line_rank,
        "observation_id": observation.observation_id,
        "plan_id": observation.plan_id,
        "request_kind": observation.request_kind,
        "transition_id": observation.transition_id,
        "root_node_id": observation.root_node_id,
        "engine_contract_id": observation.engine_contract_id,
        "fen": observation.fen,
        "side_to_move": observation.side_to_move,
        "score_kind": observation.score_kind,
        "centipawns_white": observation.centipawns_white,
        "mate_for_white": observation.mate_for_white,
        "numeric_white": observation.numeric_white,
        "wdl_white_win": observation.wdl_white[0],
        "wdl_draw": observation.wdl_white[1],
        "wdl_white_loss": observation.wdl_white[2],
        "root_move_uci": observation.root_move_uci,
        "depth": observation.depth,
        "selective_depth": observation.selective_depth,
        "nodes": observation.nodes,
        "pv_uci_json": canonical_json(list(observation.pv_uci)),
    }


def _assert_sidecars_absent(path: Path) -> None:
    for suffix in ("-wal", "-shm", "-journal"):
        try:
            Path(str(path) + suffix).lstat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise EngineDeepExecutionError(
                "engine deep store sidecar state cannot be inspected"
            ) from exc
        else:
            raise EngineDeepExecutionError(
                "engine deep store left an unexpected SQLite sidecar"
            )


def record_engine_deep_batch(
    store_path: Path,
    result: EngineDeepBatchResult,
) -> tuple[str, int, int, int, int]:
    """Atomically append or exactly reuse one completely validated batch."""

    validate_engine_deep_batch_result(result)
    return _record_engine_deep_batch_after_replay(store_path, result)


def _record_engine_deep_batch_after_replay(
    store_path: Path,
    result: EngineDeepBatchResult,
) -> tuple[str, int, int, int, int]:
    plan = result.batch.episode_plan
    contract = result.engine_contract
    _validate_engine_contract_for_plan(contract, plan)
    run_id = _run_id(plan, contract)
    _assert_sidecars_absent(store_path)
    initial_parent = _parent_identity(store_path)
    created, initial = _create_or_open_store(store_path)
    inserted_requests = 0
    reused_requests = 0
    inserted_lines = 0
    reused_lines = 0
    try:
        if not created:
            with closing(_connect(store_path, read_only=True)) as existing_connection:
                _verify_schema(existing_connection)
            observed = _store_identity(store_path, allow_empty=False)
            if (
                observed[:2] != initial[:2]
                or _parent_identity(store_path) != initial_parent
            ):
                raise EngineDeepExecutionError(
                    "engine deep store or parent was rebound before persistence"
                )
        with closing(_connect(store_path, read_only=False)) as connection:
            if created:
                _initialize_schema(connection)
            _verify_schema(connection)
            try:
                connection.execute("BEGIN IMMEDIATE")
                _insert_exact(
                    connection,
                    table="engine_deep_episode_plans_v1",
                    key_columns=("plan_id",),
                    values=_plan_values(plan),
                )
                _insert_exact(
                    connection,
                    table="engine_deep_engine_contracts_v1",
                    key_columns=("engine_contract_id",),
                    values=_contract_values(contract),
                )
                _insert_exact(
                    connection,
                    table="engine_deep_runs_v1",
                    key_columns=("run_id",),
                    values=_run_values(plan, contract),
                )
                offset = 0
                for request in result.batch.pending_requests:
                    lines = result.observations[offset : offset + request.multi_pv]
                    offset += request.multi_pv
                    request_values = _stored_request_result_values(
                        run_id, request, lines
                    )
                    was_inserted = _insert_exact(
                        connection,
                        table="engine_deep_request_results_v1",
                        key_columns=("run_id", "request_id"),
                        values=request_values,
                    )
                    inserted_requests += int(was_inserted)
                    reused_requests += int(not was_inserted)
                    if not was_inserted:
                        existing_count = int(
                            connection.execute(
                                "SELECT COUNT(*) FROM engine_deep_line_observations_v1 "
                                "WHERE run_id = ? AND request_id = ?",
                                (run_id, request.request_id),
                            ).fetchone()[0]
                        )
                        if existing_count != len(lines) or any(
                            not _require_exact_row(
                                connection,
                                table="engine_deep_line_observations_v1",
                                key_columns=("run_id", "request_id", "line_rank"),
                                values=_observation_values(run_id, line),
                            )
                            for line in lines
                        ):
                            raise EngineDeepExecutionError(
                                "stored deep request is partial or conflicting"
                            )
                        reused_lines += len(lines)
                        continue
                    for line in lines:
                        if not _insert_exact(
                            connection,
                            table="engine_deep_line_observations_v1",
                            key_columns=("run_id", "request_id", "line_rank"),
                            values=_observation_values(run_id, line),
                        ):
                            raise EngineDeepExecutionError(
                                "new deep request collided with an existing line"
                            )
                        inserted_lines += 1
                connection.commit()
            except BaseException:
                connection.rollback()
                raise
    except sqlite3.Error as exc:
        raise EngineDeepExecutionError(
            "engine deep batch persistence failed"
        ) from exc
    final = _store_identity(store_path, allow_empty=False)
    if final[:2] != initial[:2] or _parent_identity(store_path) != initial_parent:
        raise EngineDeepExecutionError(
            "engine deep store or parent was rebound during persistence"
        )
    _assert_sidecars_absent(store_path)
    return (
        run_id,
        inserted_requests,
        reused_requests,
        inserted_lines,
        reused_lines,
    )


def _observation_from_row(row: sqlite3.Row) -> EngineDeepLineObservation:
    raw_pv = str(row["pv_uci_json"])
    if len(raw_pv.encode("utf-8")) > MAX_ENGINE_DEEP_STORE_PV_JSON_BYTES:
        raise EngineDeepExecutionError("stored deep PV exceeds its byte bound")
    try:
        parsed = json.loads(raw_pv)
    except (json.JSONDecodeError, RecursionError, UnicodeDecodeError, ValueError):
        raise EngineDeepExecutionError("stored deep PV JSON is malformed") from None
    if not isinstance(parsed, list) or any(not isinstance(item, str) for item in parsed):
        raise EngineDeepExecutionError("stored deep PV JSON is invalid")
    return EngineDeepLineObservation(
        observation_id=str(row["observation_id"]),
        plan_id=str(row["plan_id"]),
        request_id=str(row["request_id"]),
        request_kind=str(row["request_kind"]),
        transition_id=str(row["transition_id"]),
        root_node_id=str(row["root_node_id"]),
        engine_contract_id=str(row["engine_contract_id"]),
        line_rank=int(row["line_rank"]),
        fen=str(row["fen"]),
        side_to_move=str(row["side_to_move"]),
        score_kind=str(row["score_kind"]),
        centipawns_white=(
            None if row["centipawns_white"] is None else int(row["centipawns_white"])
        ),
        mate_for_white=(
            None if row["mate_for_white"] is None else int(row["mate_for_white"])
        ),
        numeric_white=int(row["numeric_white"]),
        wdl_white=(
            int(row["wdl_white_win"]),
            int(row["wdl_draw"]),
            int(row["wdl_white_loss"]),
        ),
        root_move_uci=str(row["root_move_uci"]),
        depth=int(row["depth"]),
        selective_depth=int(row["selective_depth"]),
        nodes=int(row["nodes"]),
        pv_uci=tuple(parsed),
    )


def _contract_from_row(row: sqlite3.Row) -> EngineDeepEngineContract:
    return EngineDeepEngineContract(
        contract_id=str(row["engine_contract_id"]),
        episode_policy_id=str(row["episode_policy_id"]),
        engine_name=str(row["engine_name"]),
        engine_author=str(row["engine_author"]),
        engine_binary_sha256=str(row["engine_binary_sha256"]),
        node_limit=int(row["node_limit"]),
        alternative_line_count=int(row["alternative_line_count"]),
        hash_mebibytes=int(row["hash_mebibytes"]),
        timeout_milliseconds=int(row["timeout_milliseconds"]),
        threads=int(row["threads"]),
        adapter_version=str(row["adapter_version"]),
    )


def _read_run_observations(
    connection: sqlite3.Connection,
    *,
    run_id: str,
    episode_plan: EngineEpisodePlan,
    engine_contract: EngineDeepEngineContract,
) -> tuple[EngineDeepLineObservation, ...]:
    request_by_id = {
        request.request_id: request for request in episode_plan.deep_requests
    }
    order = {
        request.request_id: index
        for index, request in enumerate(episode_plan.deep_requests)
    }
    result_rows = connection.execute(
        "SELECT * FROM engine_deep_request_results_v1 WHERE run_id = ?",
        (run_id,),
    ).fetchall()
    if len(result_rows) > len(request_by_id):
        raise EngineDeepExecutionError("stored deep run exceeds its plan")
    observations: list[EngineDeepLineObservation] = []
    seen: set[str] = set()
    for result_row in result_rows:
        request_id = str(result_row["request_id"])
        request = request_by_id.get(request_id)
        if request is None or request_id in seen:
            raise EngineDeepExecutionError("stored deep run contains foreign work")
        seen.add(request_id)
        line_rows = connection.execute(
            "SELECT * FROM engine_deep_line_observations_v1 "
            "WHERE run_id = ? AND request_id = ? ORDER BY line_rank",
            (run_id, request_id),
        ).fetchall()
        if len(line_rows) != request.multi_pv:
            raise EngineDeepExecutionError("stored deep request is partial")
        lines = tuple(_observation_from_row(row) for row in line_rows)
        if tuple(line.line_rank for line in lines) != tuple(
            range(1, request.multi_pv + 1)
        ):
            raise EngineDeepExecutionError("stored deep line ranks are incomplete")
        if len({line.root_move_uci for line in lines}) != len(lines):
            raise EngineDeepExecutionError(
                "stored deep request repeats a root move"
            )
        for row, line in zip(line_rows, lines, strict=True):
            _validate_observation_binding(
                line,
                request=request,
                plan_id=episode_plan._plan_id_unchecked(),
                contract_id=engine_contract.contract_id,
            )
            values = _observation_values(run_id, line)
            if str(row["content_hash"]) != _row_hash(values):
                raise EngineDeepExecutionError(
                    "stored deep line disagrees with source replay"
                )
        result_values = _stored_request_result_values(run_id, request, lines)
        if str(result_row["content_hash"]) != _row_hash(result_values) or any(
            result_row[column] != value for column, value in result_values.items()
        ):
            raise EngineDeepExecutionError(
                "stored deep request result disagrees with source replay"
            )
        observations.extend(lines)
    total_lines = int(
        connection.execute(
            "SELECT COUNT(*) FROM engine_deep_line_observations_v1 WHERE run_id = ?",
            (run_id,),
        ).fetchone()[0]
    )
    if total_lines != len(observations):
        raise EngineDeepExecutionError("stored deep run has orphan line state")
    return tuple(
        sorted(observations, key=lambda line: (order[line.request_id], line.line_rank))
    )


def read_completed_engine_deep_request_ids(
    store_path: Path,
    episode_plan: EngineEpisodePlan,
    engine_contract: EngineDeepEngineContract,
) -> tuple[str, ...]:
    """Replay a dedicated store and return exact completed request IDs."""

    validate_engine_episode_plan(episode_plan)
    _validate_engine_contract_for_plan(engine_contract, episode_plan)
    return _read_completed_engine_deep_request_ids_after_replay(
        store_path, episode_plan, engine_contract
    )


def _read_completed_engine_deep_request_ids_after_replay(
    store_path: Path,
    episode_plan: EngineEpisodePlan,
    engine_contract: EngineDeepEngineContract,
) -> tuple[str, ...]:
    store_path = _canonical_direct_path(store_path)
    if not store_path.exists():
        return ()
    _assert_sidecars_absent(store_path)
    initial_parent = _parent_identity(store_path)
    initial = _store_identity(store_path, allow_empty=False)
    run_id = _run_id(episode_plan, engine_contract)
    completed: tuple[str, ...] = ()
    with closing(_connect(store_path, read_only=True)) as connection:
        _verify_schema(connection)
        has_plan = _require_exact_row(
            connection,
            table="engine_deep_episode_plans_v1",
            key_columns=("plan_id",),
            values=_plan_values(episode_plan),
        )
        has_contract = _require_exact_row(
            connection,
            table="engine_deep_engine_contracts_v1",
            key_columns=("engine_contract_id",),
            values=_contract_values(engine_contract),
        )
        has_run = False
        if has_plan and has_contract:
            has_run = _require_exact_row(
                connection,
                table="engine_deep_runs_v1",
                key_columns=("run_id",),
                values=_run_values(episode_plan, engine_contract),
            )
        if has_run:
            observations = _read_run_observations(
                connection,
                run_id=run_id,
                episode_plan=episode_plan,
                engine_contract=engine_contract,
            )
            observed = {line.request_id for line in observations}
            completed = tuple(
                request.request_id
                for request in episode_plan.deep_requests
                if request.request_id in observed
            )
    final = _store_identity(store_path, allow_empty=False)
    if final != initial or _parent_identity(store_path) != initial_parent:
        raise EngineDeepExecutionError(
            "engine deep store or parent changed during replay"
        )
    _assert_sidecars_absent(store_path)
    return completed


def read_engine_deep_evidence_set(
    store_path: Path,
    episode_plan: EngineEpisodePlan,
    *,
    engine_contract_id: str | None = None,
) -> EngineDeepEvidenceSet:
    """Replay one exact stored run into canonical deep evidence."""

    validate_engine_episode_plan(episode_plan)
    return _read_engine_deep_evidence_set_after_replay(
        store_path,
        episode_plan,
        engine_contract_id=engine_contract_id,
    )


def _read_engine_deep_evidence_set_after_replay(
    store_path: Path,
    episode_plan: EngineEpisodePlan,
    *,
    engine_contract_id: str | None,
) -> EngineDeepEvidenceSet:
    if engine_contract_id is not None and (
        not isinstance(engine_contract_id, str)
        or not _ID_RE.fullmatch(engine_contract_id)
    ):
        raise EngineDeepExecutionError(
            "deep engine contract selection ID is malformed"
        )
    store_path = _canonical_direct_path(store_path)
    if not store_path.exists():
        raise EngineDeepExecutionError("engine deep store does not exist")
    _assert_sidecars_absent(store_path)
    initial_parent = _parent_identity(store_path)
    initial = _store_identity(store_path, allow_empty=False)
    with closing(_connect(store_path, read_only=True)) as connection:
        _verify_schema(connection)
        if not _require_exact_row(
            connection,
            table="engine_deep_episode_plans_v1",
            key_columns=("plan_id",),
            values=_plan_values(episode_plan),
        ):
            raise EngineDeepExecutionError(
                "engine deep store has no exact run for the episode plan"
            )
        if engine_contract_id is None:
            rows = connection.execute(
                "SELECT engine_contract_id FROM engine_deep_runs_v1 "
                "WHERE plan_id = ? ORDER BY engine_contract_id LIMIT 2",
                (episode_plan._plan_id_unchecked(),),
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT engine_contract_id FROM engine_deep_runs_v1 "
                "WHERE plan_id = ? AND engine_contract_id = ? LIMIT 2",
                (episode_plan._plan_id_unchecked(), engine_contract_id),
            ).fetchall()
        if not rows:
            raise EngineDeepExecutionError(
                "engine deep store has no selected run for the episode plan"
            )
        if len(rows) != 1:
            raise EngineDeepExecutionError(
                "engine deep store has multiple runs; select one contract ID"
            )
        selected_contract_id = str(rows[0]["engine_contract_id"])
        contract_row = connection.execute(
            "SELECT * FROM engine_deep_engine_contracts_v1 "
            "WHERE engine_contract_id = ?",
            (selected_contract_id,),
        ).fetchone()
        if contract_row is None:
            raise EngineDeepExecutionError(
                "engine deep run omitted its engine contract"
            )
        contract = _contract_from_row(contract_row)
        _validate_engine_contract_for_plan(contract, episode_plan)
        if not _require_exact_row(
            connection,
            table="engine_deep_engine_contracts_v1",
            key_columns=("engine_contract_id",),
            values=_contract_values(contract),
        ):
            raise EngineDeepExecutionError("engine deep contract failed exact replay")
        run_id = _run_id(episode_plan, contract)
        if not _require_exact_row(
            connection,
            table="engine_deep_runs_v1",
            key_columns=("run_id",),
            values=_run_values(episode_plan, contract),
        ):
            raise EngineDeepExecutionError("engine deep run failed exact replay")
        observations = _read_run_observations(
            connection,
            run_id=run_id,
            episode_plan=episode_plan,
            engine_contract=contract,
        )
    final = _store_identity(store_path, allow_empty=False)
    if final != initial or _parent_identity(store_path) != initial_parent:
        raise EngineDeepExecutionError(
            "engine deep store or parent changed during evidence replay"
        )
    _assert_sidecars_absent(store_path)
    return _build_engine_deep_evidence_set_after_replay(
        episode_plan, contract, observations
    )


__all__ = [
    "ENGINE_DEEP_RUN_VERSION",
    "ENGINE_DEEP_STORE_VERSION",
    "MAX_ENGINE_DEEP_STORE_BYTES",
    "read_completed_engine_deep_request_ids",
    "read_engine_deep_evidence_set",
    "record_engine_deep_batch",
]
