"""Dedicated append-only SQLite resumption for shallow engine screening.

The store never installs into an arbitrary existing database.  A new direct
mode-0600 file may be initialized explicitly by recording a validated batch;
an existing file must already carry the exact dedicated schema.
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
from probability_lab.engine_screening import (
    EngineScreenBatchResult,
    EngineScreenEngineContract,
    EngineScreenEvidenceSet,
    EngineScreenObservation,
    EngineScreenWorkPlan,
    EngineScreeningError,
    _build_engine_screen_evidence_set_after_replay,
    _validate_engine_contract_for_work,
    validate_engine_screen_batch_result,
    validate_engine_screen_work_plan,
)


ENGINE_SCREEN_STORE_VERSION: Final = "chess-engine-screen-store-v1"
ENGINE_SCREEN_RUN_VERSION: Final = "chess-engine-screen-run-v1"
MAX_ENGINE_SCREEN_STORE_BYTES: Final = 4 * 1024 * 1024 * 1024
MAX_ENGINE_SCREEN_STORE_PV_JSON_BYTES: Final = 16 * 1024
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]*-v[0-9]+:[0-9a-f]{64}$")

_SCHEMA = """
CREATE TABLE engine_screen_store_meta_v1 (
    singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
    store_version TEXT NOT NULL,
    schema_sha256 TEXT NOT NULL
) STRICT;

CREATE TABLE engine_screen_work_plans_v1 (
    work_plan_id TEXT PRIMARY KEY,
    event_plan_id TEXT NOT NULL,
    screening_set_id TEXT NOT NULL,
    execution_policy_id TEXT NOT NULL,
    request_count INTEGER NOT NULL CHECK(request_count >= 1),
    ordered_request_id_digest TEXT NOT NULL,
    content_hash TEXT NOT NULL
) STRICT;

CREATE TABLE engine_screen_engine_contracts_v1 (
    engine_contract_id TEXT PRIMARY KEY,
    adapter_version TEXT NOT NULL,
    engine_name TEXT NOT NULL,
    engine_author TEXT NOT NULL,
    engine_binary_sha256 TEXT NOT NULL,
    node_limit INTEGER NOT NULL CHECK(node_limit BETWEEN 1000 AND 1000000),
    threads INTEGER NOT NULL CHECK(threads = 1),
    hash_mebibytes INTEGER NOT NULL CHECK(hash_mebibytes BETWEEN 1 AND 1024),
    timeout_milliseconds INTEGER NOT NULL CHECK(timeout_milliseconds BETWEEN 2000 AND 120000),
    show_wdl INTEGER NOT NULL CHECK(show_wdl = 1),
    content_hash TEXT NOT NULL
) STRICT;

CREATE TABLE engine_screen_runs_v1 (
    run_id TEXT PRIMARY KEY,
    work_plan_id TEXT NOT NULL REFERENCES engine_screen_work_plans_v1(work_plan_id),
    engine_contract_id TEXT NOT NULL REFERENCES engine_screen_engine_contracts_v1(engine_contract_id),
    content_hash TEXT NOT NULL,
    UNIQUE(work_plan_id, engine_contract_id)
) STRICT;

CREATE TABLE engine_screen_observations_v1 (
    run_id TEXT NOT NULL REFERENCES engine_screen_runs_v1(run_id),
    request_id TEXT NOT NULL,
    observation_id TEXT NOT NULL,
    node_id TEXT NOT NULL,
    engine_contract_id TEXT NOT NULL,
    position_id TEXT NOT NULL,
    fen TEXT NOT NULL,
    side_to_move TEXT NOT NULL CHECK(side_to_move IN ('white', 'black')),
    score_kind TEXT NOT NULL CHECK(score_kind IN ('cp', 'mate')),
    centipawns_white INTEGER,
    mate_for_white INTEGER,
    numeric_white INTEGER NOT NULL,
    wdl_white_win INTEGER NOT NULL CHECK(wdl_white_win BETWEEN 0 AND 1000),
    wdl_draw INTEGER NOT NULL CHECK(wdl_draw BETWEEN 0 AND 1000),
    wdl_white_loss INTEGER NOT NULL CHECK(wdl_white_loss BETWEEN 0 AND 1000),
    best_move_uci TEXT NOT NULL,
    depth INTEGER NOT NULL CHECK(depth >= 1),
    selective_depth INTEGER NOT NULL CHECK(selective_depth >= 0),
    nodes INTEGER NOT NULL CHECK(nodes >= 1),
    pv_uci_json TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    PRIMARY KEY(run_id, request_id),
    UNIQUE(run_id, node_id),
    UNIQUE(run_id, observation_id),
    CHECK(wdl_white_win + wdl_draw + wdl_white_loss = 1000),
    CHECK(
        (score_kind = 'cp' AND centipawns_white IS NOT NULL AND mate_for_white IS NULL)
        OR
        (score_kind = 'mate' AND centipawns_white IS NULL AND mate_for_white IS NOT NULL)
    )
) STRICT;

CREATE INDEX engine_screen_observation_node_order_v1
ON engine_screen_observations_v1(run_id, node_id, request_id);

CREATE TRIGGER engine_screen_store_meta_v1_no_update
BEFORE UPDATE ON engine_screen_store_meta_v1
BEGIN SELECT RAISE(ABORT, 'engine screen metadata is append-only'); END;
CREATE TRIGGER engine_screen_store_meta_v1_no_delete
BEFORE DELETE ON engine_screen_store_meta_v1
BEGIN SELECT RAISE(ABORT, 'engine screen metadata is append-only'); END;
CREATE TRIGGER engine_screen_work_plans_v1_no_update
BEFORE UPDATE ON engine_screen_work_plans_v1
BEGIN SELECT RAISE(ABORT, 'engine screen work plans are append-only'); END;
CREATE TRIGGER engine_screen_work_plans_v1_no_delete
BEFORE DELETE ON engine_screen_work_plans_v1
BEGIN SELECT RAISE(ABORT, 'engine screen work plans are append-only'); END;
CREATE TRIGGER engine_screen_engine_contracts_v1_no_update
BEFORE UPDATE ON engine_screen_engine_contracts_v1
BEGIN SELECT RAISE(ABORT, 'engine screen contracts are append-only'); END;
CREATE TRIGGER engine_screen_engine_contracts_v1_no_delete
BEFORE DELETE ON engine_screen_engine_contracts_v1
BEGIN SELECT RAISE(ABORT, 'engine screen contracts are append-only'); END;
CREATE TRIGGER engine_screen_runs_v1_no_update
BEFORE UPDATE ON engine_screen_runs_v1
BEGIN SELECT RAISE(ABORT, 'engine screen runs are append-only'); END;
CREATE TRIGGER engine_screen_runs_v1_no_delete
BEFORE DELETE ON engine_screen_runs_v1
BEGIN SELECT RAISE(ABORT, 'engine screen runs are append-only'); END;
CREATE TRIGGER engine_screen_observations_v1_no_update
BEFORE UPDATE ON engine_screen_observations_v1
BEGIN SELECT RAISE(ABORT, 'engine screen observations are append-only'); END;
CREATE TRIGGER engine_screen_observations_v1_no_delete
BEFORE DELETE ON engine_screen_observations_v1
BEGIN SELECT RAISE(ABORT, 'engine screen observations are append-only'); END;
"""

_SCHEMA_SHA256: Final = hashlib.sha256(_SCHEMA.encode("utf-8")).hexdigest()
_EXPECTED_OBJECTS: Final = frozenset(
    {
        "engine_screen_store_meta_v1",
        "engine_screen_work_plans_v1",
        "engine_screen_engine_contracts_v1",
        "engine_screen_runs_v1",
        "engine_screen_observations_v1",
        "engine_screen_observation_node_order_v1",
        "engine_screen_store_meta_v1_no_update",
        "engine_screen_store_meta_v1_no_delete",
        "engine_screen_work_plans_v1_no_update",
        "engine_screen_work_plans_v1_no_delete",
        "engine_screen_engine_contracts_v1_no_update",
        "engine_screen_engine_contracts_v1_no_delete",
        "engine_screen_runs_v1_no_update",
        "engine_screen_runs_v1_no_delete",
        "engine_screen_observations_v1_no_update",
        "engine_screen_observations_v1_no_delete",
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


def _run_id(
    work_plan: EngineScreenWorkPlan,
    engine_contract: EngineScreenEngineContract,
) -> str:
    return semantic_id(
        ENGINE_SCREEN_RUN_VERSION,
        {
            "engine_contract_id": engine_contract.contract_id,
            "work_plan_id": work_plan._work_plan_id_unchecked(),
        },
    )


def _row_hash(values: dict[str, object]) -> str:
    return semantic_id("chess-engine-screen-store-row-v1", values)


def _canonical_direct_path(path: Path) -> Path:
    if not isinstance(path, Path) or not path.is_absolute():
        raise EngineScreeningError("engine screen store path must be absolute")
    try:
        resolved = path.resolve(strict=False)
    except OSError:
        raise EngineScreeningError("engine screen store path cannot be resolved") from None
    if resolved != path:
        raise EngineScreeningError(
            "engine screen store path must be canonical and contain no symlink"
        )
    try:
        parent = path.parent.lstat()
    except OSError:
        raise EngineScreeningError("engine screen store parent must exist") from None
    if not stat.S_ISDIR(parent.st_mode) or stat.S_ISLNK(parent.st_mode):
        raise EngineScreeningError("engine screen store parent must be direct")
    return path


def _store_identity(path: Path, *, allow_empty: bool) -> tuple[int, int, int, int]:
    path = _canonical_direct_path(path)
    try:
        item = path.lstat()
    except OSError:
        raise EngineScreeningError("engine screen store does not exist") from None
    if (
        not stat.S_ISREG(item.st_mode)
        or stat.S_IMODE(item.st_mode) != 0o600
        or item.st_nlink != 1
        or (not allow_empty and item.st_size == 0)
        or item.st_size > MAX_ENGINE_SCREEN_STORE_BYTES
    ):
        raise EngineScreeningError(
            "engine screen store must be direct, single-link, mode-0600 bounded SQLite"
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
                or item.st_size > MAX_ENGINE_SCREEN_STORE_BYTES
            ):
                raise EngineScreeningError(
                    "engine screen store must be direct, single-link, "
                    "mode-0600 bounded SQLite"
                )
            identity = (item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns)
        finally:
            os.close(descriptor)
    except OSError as exc:
        raise EngineScreeningError("engine screen store cannot be opened safely") from exc
    finally:
        os.close(directory_fd)
    observed = _store_identity(path, allow_empty=created)
    if observed[:2] != identity[:2]:
        raise EngineScreeningError("engine screen store pathname was rebound")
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
                raise EngineScreeningError(
                    "engine screen store refused rollback-journal mode"
                )
            connection.execute("PRAGMA synchronous = FULL")
        return connection
    except (sqlite3.Error, OSError) as exc:
        raise EngineScreeningError("engine screen store cannot be connected") from exc


def _initialize_schema(connection: sqlite3.Connection) -> None:
    try:
        connection.executescript(
            "BEGIN IMMEDIATE;\n"
            + _SCHEMA
            + "\nINSERT INTO engine_screen_store_meta_v1 "
            + "(singleton, store_version, schema_sha256) VALUES "
            + f"(1, '{ENGINE_SCREEN_STORE_VERSION}', '{_SCHEMA_SHA256}');\nCOMMIT;"
        )
    except sqlite3.Error as exc:
        raise EngineScreeningError("engine screen store initialization failed") from exc


def _verify_schema(connection: sqlite3.Connection) -> None:
    try:
        objects = {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master "
                "WHERE name NOT LIKE 'sqlite_%' AND type IN ('table', 'index', 'trigger')"
            )
        }
        if objects != _EXPECTED_OBJECTS:
            raise EngineScreeningError(
                "existing database is not the dedicated engine screen store"
            )
        if _schema_object_fingerprint(connection) != _EXPECTED_SCHEMA_OBJECT_SHA256:
            raise EngineScreeningError(
                "engine screen store schema definitions are not exact"
            )
        row = connection.execute(
            "SELECT singleton, store_version, schema_sha256 "
            "FROM engine_screen_store_meta_v1"
        ).fetchone()
        if (
            row is None
            or int(row["singleton"]) != 1
            or str(row["store_version"]) != ENGINE_SCREEN_STORE_VERSION
            or str(row["schema_sha256"]) != _SCHEMA_SHA256
            or connection.execute(
                "SELECT COUNT(*) FROM engine_screen_store_meta_v1"
            ).fetchone()[0]
            != 1
        ):
            raise EngineScreeningError("engine screen store metadata is invalid")
        if connection.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise EngineScreeningError("engine screen store foreign keys are invalid")
    except EngineScreeningError:
        raise
    except (sqlite3.Error, TypeError, ValueError) as exc:
        raise EngineScreeningError("engine screen store schema validation failed") from exc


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
            raise EngineScreeningError(f"conflicting redefinition of {table}")
        return False
    columns = (*values.keys(), "content_hash")
    connection.execute(
        f"INSERT INTO {table} ({', '.join(columns)}) VALUES "
        f"({', '.join('?' for _ in columns)})",
        (*values.values(), content_hash),
    )
    return True


def _work_values(work_plan: EngineScreenWorkPlan) -> dict[str, object]:
    mapping = work_plan._mapping_unchecked()
    return {
        "work_plan_id": mapping["work_plan_id"],
        "event_plan_id": mapping["event_plan_id"],
        "screening_set_id": mapping["screening_set_id"],
        "execution_policy_id": mapping["execution_policy"]["policy_id"],
        "request_count": mapping["request_count"],
        "ordered_request_id_digest": mapping["ordered_request_id_digest"],
    }


def _contract_values(contract: EngineScreenEngineContract) -> dict[str, object]:
    mapping = contract.to_mapping()
    return {
        "engine_contract_id": mapping["contract_id"],
        "adapter_version": mapping["adapter_version"],
        "engine_name": mapping["engine_name"],
        "engine_author": mapping["engine_author"],
        "engine_binary_sha256": mapping["engine_binary_sha256"],
        "node_limit": mapping["node_limit"],
        "threads": mapping["threads"],
        "hash_mebibytes": mapping["hash_mebibytes"],
        "timeout_milliseconds": mapping["timeout_milliseconds"],
        "show_wdl": 1,
    }


def _observation_values(
    run_id: str, observation: EngineScreenObservation
) -> dict[str, object]:
    return {
        "run_id": run_id,
        "request_id": observation.request_id,
        "observation_id": observation.observation_id,
        "node_id": observation.node_id,
        "engine_contract_id": observation.engine_contract_id,
        "position_id": observation.position_id,
        "fen": observation.fen,
        "side_to_move": observation.side_to_move,
        "score_kind": observation.score_kind,
        "centipawns_white": observation.centipawns_white,
        "mate_for_white": observation.mate_for_white,
        "numeric_white": observation.numeric_white,
        "wdl_white_win": observation.wdl_white[0],
        "wdl_draw": observation.wdl_white[1],
        "wdl_white_loss": observation.wdl_white[2],
        "best_move_uci": observation.best_move_uci,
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
            raise EngineScreeningError(
                "engine screen store sidecar state cannot be inspected"
            ) from exc
        else:
            raise EngineScreeningError(
                "engine screen store left an unexpected SQLite sidecar"
            )


def record_engine_screen_batch(
    store_path: Path,
    result: EngineScreenBatchResult,
) -> tuple[str, int, int]:
    """Atomically append or exactly reuse one completely validated batch."""

    validate_engine_screen_batch_result(result)
    return _record_engine_screen_batch_after_replay(store_path, result)


def _record_engine_screen_batch_after_replay(
    store_path: Path,
    result: EngineScreenBatchResult,
) -> tuple[str, int, int]:
    """Persist a same-call result after its complete source replay."""

    work_plan = result.batch.work_plan
    contract = result.engine_contract
    _validate_engine_contract_for_work(contract, work_plan)
    run_id = _run_id(work_plan, contract)
    _assert_sidecars_absent(store_path)
    initial_parent = _parent_identity(store_path)
    created, initial = _create_or_open_store(store_path)
    try:
        with closing(_connect(store_path, read_only=False)) as connection:
            if created:
                _initialize_schema(connection)
            _verify_schema(connection)
            inserted = 0
            reused = 0
            try:
                connection.execute("BEGIN IMMEDIATE")
                work_values = _work_values(work_plan)
                _insert_exact(
                    connection,
                    table="engine_screen_work_plans_v1",
                    key_columns=("work_plan_id",),
                    values=work_values,
                )
                contract_values = _contract_values(contract)
                _insert_exact(
                    connection,
                    table="engine_screen_engine_contracts_v1",
                    key_columns=("engine_contract_id",),
                    values=contract_values,
                )
                _insert_exact(
                    connection,
                    table="engine_screen_runs_v1",
                    key_columns=("run_id",),
                    values={
                        "run_id": run_id,
                        "work_plan_id": work_plan._work_plan_id_unchecked(),
                        "engine_contract_id": contract.contract_id,
                    },
                )
                for observation in result.observations:
                    was_inserted = _insert_exact(
                        connection,
                        table="engine_screen_observations_v1",
                        key_columns=("run_id", "request_id"),
                        values=_observation_values(run_id, observation),
                    )
                    inserted += int(was_inserted)
                    reused += int(not was_inserted)
                connection.commit()
            except BaseException:
                connection.rollback()
                raise
    except sqlite3.Error as exc:
        raise EngineScreeningError("engine screen batch persistence failed") from exc
    final = _store_identity(store_path, allow_empty=False)
    if final[:2] != initial[:2] or _parent_identity(store_path) != initial_parent:
        raise EngineScreeningError(
            "engine screen store or parent was rebound during persistence"
        )
    _assert_sidecars_absent(store_path)
    return run_id, inserted, reused


def _require_exact_row(
    connection: sqlite3.Connection,
    *,
    table: str,
    key_columns: tuple[str, ...],
    values: dict[str, object],
) -> bool:
    where = " AND ".join(f"{column} = ?" for column in key_columns)
    selected_columns = (*values.keys(), "content_hash")
    row = connection.execute(
        f"SELECT {', '.join(selected_columns)} FROM {table} WHERE {where}",
        tuple(values[column] for column in key_columns),
    ).fetchone()
    if row is None:
        return False
    if str(row["content_hash"]) != _row_hash(values) or any(
        row[column] != value for column, value in values.items()
    ):
        raise EngineScreeningError(f"stored {table} failed exact replay")
    return True


def _observation_from_row(row: sqlite3.Row) -> EngineScreenObservation:
    raw_pv = str(row["pv_uci_json"])
    if len(raw_pv.encode("utf-8")) > MAX_ENGINE_SCREEN_STORE_PV_JSON_BYTES:
        raise EngineScreeningError("stored screen PV exceeds its bound")
    try:
        parsed = json.loads(raw_pv)
    except (json.JSONDecodeError, RecursionError, ValueError):
        raise EngineScreeningError("stored screen PV is malformed") from None
    if canonical_json(parsed) != raw_pv or not isinstance(parsed, list):
        raise EngineScreeningError("stored screen PV is not canonical")
    return EngineScreenObservation(
        observation_id=str(row["observation_id"]),
        request_id=str(row["request_id"]),
        node_id=str(row["node_id"]),
        engine_contract_id=str(row["engine_contract_id"]),
        position_id=str(row["position_id"]),
        fen=str(row["fen"]),
        side_to_move=str(row["side_to_move"]),
        score_kind=str(row["score_kind"]),
        centipawns_white=row["centipawns_white"],
        mate_for_white=row["mate_for_white"],
        numeric_white=row["numeric_white"],
        wdl_white=(
            row["wdl_white_win"],
            row["wdl_draw"],
            row["wdl_white_loss"],
        ),
        best_move_uci=str(row["best_move_uci"]),
        depth=row["depth"],
        selective_depth=row["selective_depth"],
        nodes=row["nodes"],
        pv_uci=tuple(parsed),
    )


def _contract_from_row(row: sqlite3.Row) -> EngineScreenEngineContract:
    try:
        show_wdl = row["show_wdl"]
        if type(show_wdl) is not int or show_wdl != 1:
            raise EngineScreeningError(
                "stored screen engine contract has invalid WDL policy"
            )
        return EngineScreenEngineContract(
            contract_id=str(row["engine_contract_id"]),
            engine_name=str(row["engine_name"]),
            engine_author=str(row["engine_author"]),
            engine_binary_sha256=str(row["engine_binary_sha256"]),
            node_limit=row["node_limit"],
            hash_mebibytes=row["hash_mebibytes"],
            timeout_milliseconds=row["timeout_milliseconds"],
            threads=row["threads"],
            adapter_version=str(row["adapter_version"]),
        )
    except EngineScreeningError:
        raise
    except (IndexError, KeyError, TypeError, ValueError):
        raise EngineScreeningError(
            "stored screen engine contract is malformed"
        ) from None


def _read_run_observations(
    connection: sqlite3.Connection,
    *,
    run_id: str,
    work_plan: EngineScreenWorkPlan,
    engine_contract: EngineScreenEngineContract,
) -> tuple[EngineScreenObservation, ...]:
    oversized = connection.execute(
        "SELECT 1 FROM engine_screen_observations_v1 "
        "WHERE run_id = ? AND length(pv_uci_json) > ? LIMIT 1",
        (run_id, MAX_ENGINE_SCREEN_STORE_PV_JSON_BYTES),
    ).fetchone()
    count = int(
        connection.execute(
            "SELECT COUNT(*) FROM engine_screen_observations_v1 "
            "WHERE run_id = ?",
            (run_id,),
        ).fetchone()[0]
    )
    if oversized is not None or count > len(work_plan.requests):
        raise EngineScreeningError(
            "stored screen observations exceed their replay bounds"
        )
    rows = connection.execute(
        "SELECT * FROM engine_screen_observations_v1 "
        "WHERE run_id = ? ORDER BY request_id",
        (run_id,),
    ).fetchall()
    request_by_id = {item.request_id: item for item in work_plan.requests}
    observations: list[EngineScreenObservation] = []
    for row in rows:
        observation = _observation_from_row(row)
        request = request_by_id.get(observation.request_id)
        if (
            request is None
            or observation.node_id != request.node_id
            or observation.position_id != request.position_id
            or observation.fen != request.fen
            or observation.side_to_move != request.side_to_move
            or observation.engine_contract_id != engine_contract.contract_id
            or str(row["content_hash"])
            != _row_hash(_observation_values(run_id, observation))
        ):
            raise EngineScreeningError(
                "stored screen observation disagrees with source replay"
            )
        observations.append(observation)
    return tuple(observations)


def read_completed_engine_screen_request_ids(
    store_path: Path,
    work_plan: EngineScreenWorkPlan,
    engine_contract: EngineScreenEngineContract,
) -> tuple[str, ...]:
    """Replay a dedicated store and return exact completed request identities."""

    validate_engine_screen_work_plan(work_plan)
    _validate_engine_contract_for_work(engine_contract, work_plan)
    return _read_completed_engine_screen_request_ids_after_replay(
        store_path, work_plan, engine_contract
    )


def _read_completed_engine_screen_request_ids_after_replay(
    store_path: Path,
    work_plan: EngineScreenWorkPlan,
    engine_contract: EngineScreenEngineContract,
) -> tuple[str, ...]:
    """Replay a store for a same-call, already source-replayed work plan."""

    store_path = _canonical_direct_path(store_path)
    if not store_path.exists():
        return ()
    _assert_sidecars_absent(store_path)
    initial_parent = _parent_identity(store_path)
    initial = _store_identity(store_path, allow_empty=False)
    run_id = _run_id(work_plan, engine_contract)
    completed: tuple[str, ...] = ()
    with closing(_connect(store_path, read_only=True)) as connection:
        _verify_schema(connection)
        work_values = _work_values(work_plan)
        contract_values = _contract_values(engine_contract)
        has_work = _require_exact_row(
            connection,
            table="engine_screen_work_plans_v1",
            key_columns=("work_plan_id",),
            values=work_values,
        )
        has_contract = _require_exact_row(
            connection,
            table="engine_screen_engine_contracts_v1",
            key_columns=("engine_contract_id",),
            values=contract_values,
        )
        run_values = {
            "run_id": run_id,
            "work_plan_id": work_plan._work_plan_id_unchecked(),
            "engine_contract_id": engine_contract.contract_id,
        }
        has_run = False
        if has_work and has_contract:
            has_run = _require_exact_row(
                connection,
                table="engine_screen_runs_v1",
                key_columns=("run_id",),
                values=run_values,
            )
        if has_run:
            completed = tuple(
                item.request_id
                for item in _read_run_observations(
                    connection,
                    run_id=run_id,
                    work_plan=work_plan,
                    engine_contract=engine_contract,
                )
            )
    final = _store_identity(store_path, allow_empty=False)
    if final != initial or _parent_identity(store_path) != initial_parent:
        raise EngineScreeningError(
            "engine screen store or parent changed during replay"
        )
    _assert_sidecars_absent(store_path)
    return tuple(sorted(completed))


def read_engine_screen_evidence_set(
    store_path: Path,
    work_plan: EngineScreenWorkPlan,
    *,
    engine_contract_id: str | None = None,
) -> EngineScreenEvidenceSet:
    """Replay one exact stored run into canonical interpretation evidence."""

    validate_engine_screen_work_plan(work_plan)
    return _read_engine_screen_evidence_set_after_replay(
        store_path,
        work_plan,
        engine_contract_id=engine_contract_id,
    )


def _read_engine_screen_evidence_set_after_replay(
    store_path: Path,
    work_plan: EngineScreenWorkPlan,
    *,
    engine_contract_id: str | None,
) -> EngineScreenEvidenceSet:
    """Read one run after the caller completed work-plan source replay."""

    if engine_contract_id is not None and (
        not isinstance(engine_contract_id, str)
        or not _ID_RE.fullmatch(engine_contract_id)
    ):
        raise EngineScreeningError("engine contract selection ID is malformed")
    store_path = _canonical_direct_path(store_path)
    if not store_path.exists():
        raise EngineScreeningError("engine screen store does not exist")
    _assert_sidecars_absent(store_path)
    initial_parent = _parent_identity(store_path)
    initial = _store_identity(store_path, allow_empty=False)
    with closing(_connect(store_path, read_only=True)) as connection:
        _verify_schema(connection)
        if not _require_exact_row(
            connection,
            table="engine_screen_work_plans_v1",
            key_columns=("work_plan_id",),
            values=_work_values(work_plan),
        ):
            raise EngineScreeningError(
                "engine screen store has no exact run for the work plan"
            )
        if engine_contract_id is None:
            rows = connection.execute(
                "SELECT engine_contract_id FROM engine_screen_runs_v1 "
                "WHERE work_plan_id = ? ORDER BY engine_contract_id LIMIT 2",
                (work_plan._work_plan_id_unchecked(),),
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT engine_contract_id FROM engine_screen_runs_v1 "
                "WHERE work_plan_id = ? AND engine_contract_id = ? LIMIT 2",
                (work_plan._work_plan_id_unchecked(), engine_contract_id),
            ).fetchall()
        if not rows:
            raise EngineScreeningError(
                "engine screen store has no selected run for the work plan"
            )
        if len(rows) != 1:
            raise EngineScreeningError(
                "engine screen store has multiple runs; select one contract ID"
            )
        selected_contract_id = str(rows[0]["engine_contract_id"])
        contract_row = connection.execute(
            "SELECT * FROM engine_screen_engine_contracts_v1 "
            "WHERE engine_contract_id = ?",
            (selected_contract_id,),
        ).fetchone()
        if contract_row is None:
            raise EngineScreeningError(
                "engine screen run omitted its engine contract"
            )
        contract = _contract_from_row(contract_row)
        _validate_engine_contract_for_work(contract, work_plan)
        if not _require_exact_row(
            connection,
            table="engine_screen_engine_contracts_v1",
            key_columns=("engine_contract_id",),
            values=_contract_values(contract),
        ):
            raise EngineScreeningError(
                "engine screen contract failed exact replay"
            )
        run_id = _run_id(work_plan, contract)
        if not _require_exact_row(
            connection,
            table="engine_screen_runs_v1",
            key_columns=("run_id",),
            values={
                "run_id": run_id,
                "work_plan_id": work_plan._work_plan_id_unchecked(),
                "engine_contract_id": contract.contract_id,
            },
        ):
            raise EngineScreeningError("engine screen run failed exact replay")
        observations = _read_run_observations(
            connection,
            run_id=run_id,
            work_plan=work_plan,
            engine_contract=contract,
        )
    final = _store_identity(store_path, allow_empty=False)
    if final != initial or _parent_identity(store_path) != initial_parent:
        raise EngineScreeningError(
            "engine screen store or parent changed during evidence replay"
        )
    _assert_sidecars_absent(store_path)
    return _build_engine_screen_evidence_set_after_replay(
        work_plan, contract, observations
    )


__all__ = [
    "ENGINE_SCREEN_RUN_VERSION",
    "ENGINE_SCREEN_STORE_VERSION",
    "MAX_ENGINE_SCREEN_STORE_BYTES",
    "read_engine_screen_evidence_set",
    "read_completed_engine_screen_request_ids",
    "record_engine_screen_batch",
]
