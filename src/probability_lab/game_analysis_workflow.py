"""Read-only exact-game resolution and postgame-report readiness planning.

The workflow boundary turns a canonical Chess.com game URL and one frozen
evidence store into a deterministic plan.  It discovers bounded persisted
performance lineages, replays their exact source bundles, reuses already
persisted move/opening evidence, binds the exact source PGN record, and proves
whether the existing postgame report can be constructed.  It never collects a
source, starts an engine, mutates a database, or publishes an artifact.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import re
import sqlite3
import stat

from probability_lab.acquisition import normalize_content_type
from probability_lab.annotated_replay import (
    AnnotatedReplayPolicy,
    DEFAULT_ANNOTATED_REPLAY_POLICY,
)
from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.chesscom import (
    CHESSCOM_PGN_CONTENT_TYPES,
    ChessComRequest,
    _canonical_game_url,
)
from probability_lab.classification_evidence import read_classification_evidence
from probability_lab.clock_evidence import (
    ClockEvidenceError,
    ClockEvidencePolicy,
    DEFAULT_CLOCK_EVIDENCE_POLICY,
    build_clock_evidence_batch,
)
from probability_lab.domain import DomainValidationError, utc_text
from probability_lab.game_analysis_report import (
    DEFAULT_GAME_ANALYSIS_REPORT_POLICY,
    GameAnalysisReport,
    GameAnalysisReportPolicy,
    build_game_analysis_report,
)
from probability_lab.ledger import LedgerError
from probability_lab.move_evidence import read_move_game_evidence
from probability_lab.move_vocabulary import DEFAULT_MOVE_VOCABULARY
from probability_lab.opening_classification import (
    BUNDLED_LICHESS_OPENING_CORPUS_ID,
    OpeningBook,
    load_bundled_lichess_openings,
)
from probability_lab.performance import (
    PerformanceGameAnalysis,
    performance_game_fingerprint,
)
from probability_lab.performance_replay import (
    MAX_REPLAY_GAMES,
    MAX_REPLAY_POSITIONS,
    MAX_REPLAY_TRANSITIONS,
    PerformanceReplayBounds,
    PersistedPerformanceRun,
    _load_verified_raw_observation,
    _require_regular_database_path,
    read_persisted_performance_runs,
)
from probability_lab.performance_run_contracts import is_supported_performance_run_id
from probability_lab.tactical_pgn import (
    TacticalPgnError,
    tactical_pgn_game_numbers_for_link,
)


GAME_ANALYSIS_WORKFLOW_CONTRACT_VERSION = "chess-game-analysis-workflow-plan-v1"
GAME_ANALYSIS_WORKFLOW_POLICY_VERSION = "chess-game-analysis-workflow-policy-v1"
GAME_ANALYSIS_WORKFLOW_SELECTION_RULE = "unique-report-ready-lineage-otherwise-explicit-v1"
MAX_WORKFLOW_CANDIDATE_RUNS = 16
MAX_WORKFLOW_OUTPUT_BYTES = 8 * 1024 * 1024
MAX_WORKFLOW_SQLITE_LENGTH = 4 * 1024 * 1024

_IDENTITY_RE = re.compile(r"^[a-z0-9-]+-v[0-9]+:[0-9a-f]{64}$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_REQUIRED_DISCOVERY_TABLES = frozenset(
    {
        "performance_analysis_runs_v1",
        "performance_games_v1",
        "source_observations_v2",
        "chesscom_month_bundles_v3",
    }
)


class GameAnalysisWorkflowError(DomainValidationError):
    """Workflow input, source replay, selection, or rendering is invalid."""


def _strict_int(value: int, name: str, minimum: int, maximum: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not minimum <= value <= maximum
    ):
        raise GameAnalysisWorkflowError(
            f"{name} must be an integer from {minimum} to {maximum}"
        )
    return value


def _identity(value: str, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value.encode("utf-8")) > 256
        or _IDENTITY_RE.fullmatch(value) is None
    ):
        raise GameAnalysisWorkflowError(f"{name} is malformed")
    return value


def _canonical_url(value: str) -> str:
    try:
        return _canonical_game_url(value)
    except DomainValidationError as exc:
        raise GameAnalysisWorkflowError("game URL is not a supported Chess.com URL") from exc


@dataclass(frozen=True, slots=True)
class GameAnalysisWorkflowPolicy:
    """Explicit resolution, reuse, report, and resource-bound policy."""

    opening_corpus_id: str = BUNDLED_LICHESS_OPENING_CORPUS_ID
    move_vocabulary_id: str = DEFAULT_MOVE_VOCABULARY.vocabulary_id
    report_policy: GameAnalysisReportPolicy = DEFAULT_GAME_ANALYSIS_REPORT_POLICY
    replay_policy: AnnotatedReplayPolicy = DEFAULT_ANNOTATED_REPLAY_POLICY
    clock_policy: ClockEvidencePolicy = DEFAULT_CLOCK_EVIDENCE_POLICY
    maximum_candidate_runs: int = 8
    maximum_replay_games: int = 800
    maximum_replay_positions: int = MAX_REPLAY_POSITIONS
    maximum_replay_transitions: int = MAX_REPLAY_TRANSITIONS
    selection_rule: str = GAME_ANALYSIS_WORKFLOW_SELECTION_RULE
    contract_version: str = GAME_ANALYSIS_WORKFLOW_CONTRACT_VERSION
    policy_version: str = GAME_ANALYSIS_WORKFLOW_POLICY_VERSION

    def __post_init__(self) -> None:
        if re.fullmatch(r"opening-corpus-v1:[0-9a-f]{64}", self.opening_corpus_id) is None:
            raise GameAnalysisWorkflowError("opening_corpus_id is malformed")
        if re.fullmatch(r"move-vocabulary-v1:[0-9a-f]{64}", self.move_vocabulary_id) is None:
            raise GameAnalysisWorkflowError("move_vocabulary_id is malformed")
        if type(self.report_policy) is not GameAnalysisReportPolicy:
            raise GameAnalysisWorkflowError("report policy is not typed")
        if type(self.replay_policy) is not AnnotatedReplayPolicy:
            raise GameAnalysisWorkflowError("replay policy is not typed")
        if type(self.clock_policy) is not ClockEvidencePolicy:
            raise GameAnalysisWorkflowError("clock policy is not typed")
        try:
            self.report_policy.__post_init__()
            self.replay_policy.__post_init__()
            self.clock_policy.__post_init__()
        except DomainValidationError as exc:
            raise GameAnalysisWorkflowError("nested workflow policy is invalid") from exc
        _strict_int(
            self.maximum_candidate_runs,
            "maximum_candidate_runs",
            1,
            MAX_WORKFLOW_CANDIDATE_RUNS,
        )
        _strict_int(
            self.maximum_replay_games,
            "maximum_replay_games",
            1,
            MAX_REPLAY_GAMES,
        )
        _strict_int(
            self.maximum_replay_positions,
            "maximum_replay_positions",
            1,
            MAX_REPLAY_POSITIONS,
        )
        _strict_int(
            self.maximum_replay_transitions,
            "maximum_replay_transitions",
            1,
            MAX_REPLAY_TRANSITIONS,
        )
        if self.selection_rule != GAME_ANALYSIS_WORKFLOW_SELECTION_RULE:
            raise GameAnalysisWorkflowError("workflow selection rule is unsupported")
        if self.contract_version != GAME_ANALYSIS_WORKFLOW_CONTRACT_VERSION:
            raise GameAnalysisWorkflowError("workflow contract is unsupported")
        if self.policy_version != GAME_ANALYSIS_WORKFLOW_POLICY_VERSION:
            raise GameAnalysisWorkflowError("workflow policy is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "clock_policy": self.clock_policy._mapping(),
            "contract_version": self.contract_version,
            "maximum_candidate_runs": self.maximum_candidate_runs,
            "maximum_replay_games": self.maximum_replay_games,
            "maximum_replay_positions": self.maximum_replay_positions,
            "maximum_replay_transitions": self.maximum_replay_transitions,
            "move_vocabulary_id": self.move_vocabulary_id,
            "opening_corpus_id": self.opening_corpus_id,
            "policy_version": self.policy_version,
            "replay_policy": self.replay_policy.identity_payload(),
            "report_policy": self.report_policy.to_mapping(),
            "selection_rule": self.selection_rule,
        }

    @property
    def policy_id(self) -> str:
        self.__post_init__()
        return semantic_id(
            GAME_ANALYSIS_WORKFLOW_POLICY_VERSION, self._content_mapping()
        )

    def to_mapping(self) -> dict[str, object]:
        self.__post_init__()
        content = self._content_mapping()
        return {
            "policy_id": semantic_id(GAME_ANALYSIS_WORKFLOW_POLICY_VERSION, content),
            **content,
        }


DEFAULT_GAME_ANALYSIS_WORKFLOW_POLICY = GameAnalysisWorkflowPolicy()


@lru_cache(maxsize=1)
def _bundled_opening_book() -> OpeningBook:
    return load_bundled_lichess_openings()


def _direct_store_path(database_path: Path) -> Path:
    if not isinstance(database_path, Path) or not database_path.is_absolute():
        raise GameAnalysisWorkflowError("workflow store path must be absolute")
    try:
        unresolved = database_path.resolve(strict=False)
    except OSError as exc:
        raise GameAnalysisWorkflowError("workflow store path is invalid") from exc
    if unresolved != database_path:
        raise GameAnalysisWorkflowError(
            "workflow store path must already be canonical"
        )
    try:
        metadata = os.lstat(database_path)
    except OSError as exc:
        raise GameAnalysisWorkflowError("workflow store does not exist") from exc
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
        raise GameAnalysisWorkflowError(
            "workflow store must be a direct regular file"
        )
    try:
        return _require_regular_database_path(database_path)
    except (DomainValidationError, LedgerError, OSError) as exc:
        raise GameAnalysisWorkflowError("workflow store cannot be bound directly") from exc


def _open_read_only(database_path: Path) -> sqlite3.Connection:
    uri = database_path.as_uri() + "?mode=ro"
    try:
        connection = sqlite3.connect(uri, uri=True)
        connection.row_factory = sqlite3.Row
        current_limit = connection.getlimit(sqlite3.SQLITE_LIMIT_LENGTH)
        connection.setlimit(
            sqlite3.SQLITE_LIMIT_LENGTH,
            min(current_limit, MAX_WORKFLOW_SQLITE_LENGTH),
        )
        connection.execute("PRAGMA trusted_schema = OFF")
        connection.execute("PRAGMA query_only = ON")
        if connection.execute("PRAGMA query_only").fetchone()[0] != 1:
            raise GameAnalysisWorkflowError("SQLite query-only mode was not applied")
        connection.execute("BEGIN")
        return connection
    except Exception:
        try:
            connection.close()
        except (NameError, sqlite3.Error):
            pass
        raise


def _discover_run_ids(
    database_path: Path,
    *,
    canonical_game_url: str,
    maximum_candidate_runs: int,
) -> tuple[str, ...]:
    try:
        with closing(_open_read_only(database_path)) as connection:
            tables = {
                str(row[0])
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall()
            }
            if not _REQUIRED_DISCOVERY_TABLES.issubset(tables):
                raise GameAnalysisWorkflowError(
                    "workflow store lacks the required performance/source schema"
                )
            rows = connection.execute(
                "SELECT g.run_id, r.recorded_at_utc "
                "FROM performance_games_v1 AS g "
                "JOIN performance_analysis_runs_v1 AS r ON r.run_id = g.run_id "
                "WHERE g.canonical_game_url = ? "
                "ORDER BY r.recorded_at_utc, g.run_id LIMIT ?",
                (canonical_game_url, maximum_candidate_runs + 1),
            ).fetchall()
    except GameAnalysisWorkflowError:
        raise
    except sqlite3.Error as exc:
        raise GameAnalysisWorkflowError("workflow run discovery failed") from exc
    if len(rows) > maximum_candidate_runs:
        raise GameAnalysisWorkflowError(
            "matching performance runs exceed the explicit workflow bound"
        )
    run_ids = tuple(str(row["run_id"]) for row in rows)
    if len(set(run_ids)) != len(run_ids) or any(
        not is_supported_performance_run_id(run_id) for run_id in run_ids
    ):
        raise GameAnalysisWorkflowError(
            "workflow discovery returned repeated or malformed run identities"
        )
    return run_ids


def _derived_evidence_ids(
    database_path: Path,
    *,
    run_id: str,
    source_game_id: str,
    policy: GameAnalysisWorkflowPolicy,
) -> tuple[str | None, str | None]:
    try:
        with closing(_open_read_only(database_path)) as connection:
            tables = {
                str(row[0])
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall()
            }
            move_rows = []
            if "move_game_evidence_sets_v1" in tables:
                move_rows = connection.execute(
                    "SELECT evidence_id FROM move_game_evidence_sets_v1 "
                    "WHERE source_run_id = ? AND source_game_id = ? "
                    "AND vocabulary_id = ? ORDER BY evidence_id LIMIT 2",
                    (run_id, source_game_id, policy.move_vocabulary_id),
                ).fetchall()
            classification_rows = []
            if "game_classification_evidence_sets_v1" in tables:
                classification_rows = connection.execute(
                    "SELECT evidence_id FROM game_classification_evidence_sets_v1 "
                    "WHERE source_run_id = ? AND source_game_id = ? "
                    "AND opening_corpus_id = ? ORDER BY evidence_id LIMIT 2",
                    (run_id, source_game_id, policy.opening_corpus_id),
                ).fetchall()
    except sqlite3.Error as exc:
        raise GameAnalysisWorkflowError(
            "workflow derived-evidence discovery failed"
        ) from exc
    if len(move_rows) > 1 or len(classification_rows) > 1:
        raise GameAnalysisWorkflowError(
            "workflow derived-evidence selection is ambiguous"
        )
    move_id = str(move_rows[0][0]) if move_rows else None
    classification_id = (
        str(classification_rows[0][0]) if classification_rows else None
    )
    if move_id is not None:
        _identity(move_id, "move evidence ID")
    if classification_id is not None:
        _identity(classification_id, "classification evidence ID")
    return move_id, classification_id


def _exact_pgn_source(
    database_path: Path,
    *,
    persisted: PersistedPerformanceRun,
) -> tuple[bytes, str]:
    """Load the exact already-replayed PGN member under its acquisition ID."""

    try:
        with closing(_open_read_only(database_path)) as connection:
            bundles = connection.execute(
                "SELECT * FROM chesscom_month_bundles_v3 WHERE bundle_id = ? LIMIT 2",
                (persisted.bundle_id,),
            ).fetchall()
            if len(bundles) != 1:
                raise GameAnalysisWorkflowError(
                    "performance lineage does not bind exactly one source bundle"
                )
            bundle = bundles[0]
            if (
                str(bundle["username"]) != persisted.username
                or str(bundle["pgn_acquisition_id"]) != persisted.pgn_acquisition_id
                or str(bundle["json_acquisition_id"]) != persisted.json_acquisition_id
                or str(bundle["pgn_parser_version"]) != persisted.pgn_parser_version
                or str(bundle["json_parser_version"]) != persisted.json_parser_version
            ):
                raise GameAnalysisWorkflowError(
                    "performance lineage differs from its source bundle row"
                )
            year = bundle["year"]
            month = bundle["month"]
            if type(year) is not int or type(month) is not int:
                raise GameAnalysisWorkflowError("source bundle month is invalid")
            request = ChessComRequest.month_pgn(persisted.username, year, month)
            observations = connection.execute(
                "SELECT * FROM source_observations_v2 WHERE acquisition_id = ? LIMIT 2",
                (persisted.pgn_acquisition_id,),
            ).fetchall()
            if len(observations) != 1:
                raise GameAnalysisWorkflowError(
                    "performance lineage does not bind exactly one PGN observation"
                )
            observation = observations[0]
            normalized = normalize_content_type(str(observation["content_type"]))
            identity = {
                "content_hash": str(observation["content_hash"]),
                "final_url": str(observation["final_url"]),
                "normalized_content_type": normalized,
                "request_id": request.request_id,
                "source_kind": request.source_kind,
                "status_code": observation["status_code"],
            }
            if (
                observation["request_id"] != request.request_id
                or observation["source_kind"] != request.source_kind
                or observation["canonical_url"] != request.canonical_url
                or observation["final_url"] != request.canonical_url
                or type(observation["status_code"]) is not int
                or observation["status_code"] != 200
                or observation["normalized_content_type"] != normalized
                or normalized not in CHESSCOM_PGN_CONTENT_TYPES
                or semantic_id("source-observation-v2", identity)
                != persisted.pgn_acquisition_id
            ):
                raise GameAnalysisWorkflowError(
                    "PGN observation identity differs from its performance lineage"
                )
            raw = _load_verified_raw_observation(database_path, observation)
            content_hash = str(observation["content_hash"])
    except GameAnalysisWorkflowError:
        raise
    except (DomainValidationError, LedgerError, sqlite3.Error, OSError) as exc:
        raise GameAnalysisWorkflowError(
            "exact PGN source replay failed"
        ) from exc
    if _SHA_RE.fullmatch(content_hash) is None or hashlib.sha256(raw).hexdigest() != content_hash:
        raise GameAnalysisWorkflowError("exact PGN source digest is inconsistent")
    return raw, content_hash


def _candidate_content(
    database_path: Path,
    *,
    persisted: PersistedPerformanceRun,
    canonical_game_url: str,
    policy: GameAnalysisWorkflowPolicy,
    opening_book: OpeningBook | None,
) -> dict[str, object]:
    selected = tuple(
        item
        for item in persisted.games
        if item.game.canonical_game_url == canonical_game_url
    )
    if len(selected) != 1:
        raise GameAnalysisWorkflowError(
            "replayed run does not contain exactly one requested game"
        )
    analysis = selected[0]
    game = analysis.game
    if game.bundle_id != persisted.bundle_id:
        raise GameAnalysisWorkflowError("replayed game crossed source bundles")

    move_id, classification_id = _derived_evidence_ids(
        database_path,
        run_id=persisted.run_id,
        source_game_id=game.source_game_id,
        policy=policy,
    )
    move = (
        read_move_game_evidence(database_path, move_id)
        if move_id is not None
        else None
    )
    effective_book = opening_book
    if classification_id is not None and effective_book is None:
        if policy.opening_corpus_id != BUNDLED_LICHESS_OPENING_CORPUS_ID:
            raise GameAnalysisWorkflowError(
                "a non-bundled classification requires its exact typed opening book"
            )
        effective_book = _bundled_opening_book()
    if effective_book is not None:
        try:
            effective_book.__post_init__()
        except (AttributeError, DomainValidationError, TypeError, ValueError) as exc:
            raise GameAnalysisWorkflowError("opening book is structurally invalid") from exc
        if effective_book.corpus_id != policy.opening_corpus_id:
            raise GameAnalysisWorkflowError(
                "opening book differs from the workflow policy"
            )
    classified = (
        read_classification_evidence(
            database_path,
            classification_id,
            book=effective_book,
        )
        if classification_id is not None and effective_book is not None
        else None
    )

    raw_pgn, pgn_content_hash = _exact_pgn_source(
        database_path, persisted=persisted
    )
    try:
        game_numbers = tactical_pgn_game_numbers_for_link(
            raw_pgn,
            canonical_game_url=canonical_game_url,
        )
    except TacticalPgnError as exc:
        raise GameAnalysisWorkflowError("source PGN Link scan failed") from exc
    if len(game_numbers) != 1:
        raise GameAnalysisWorkflowError(
            "source PGN must contain exactly one requested Link claim"
        )
    game_number = game_numbers[0]
    clock_error: str | None = None
    clock_batch = None
    try:
        clock_batch = build_clock_evidence_batch(
            raw_pgn,
            policy=policy.clock_policy,
            max_games=1,
            game_offset=game_number - 1,
        )
    except ClockEvidenceError:
        clock_error = "clock_source_not_supported_by_frozen_policy"

    report_id: str | None = None
    if move is not None and classified is not None and clock_batch is not None:
        report = build_game_analysis_report(
            game,
            move,
            classified,
            engine_contract=persisted.engine,
            clock_batch=clock_batch,
            policy=policy.report_policy,
            replay_policy=policy.replay_policy,
        )
        report_id = report.report_id

    missing: list[str] = []
    if move is None:
        missing.append("move_evidence_missing")
    if classified is None:
        missing.append("classification_evidence_missing")
    if clock_batch is None:
        missing.append(clock_error or "clock_evidence_missing")
    ready = report_id is not None
    fingerprint = performance_game_fingerprint(game)
    return {
        "engine": {
            "author": persisted.engine.engine_author,
            "binary_sha256": persisted.engine.engine_binary_sha256,
            "config_id": persisted.engine.config_id,
            "config_identity_is_resolved_path_bound": True,
            "hash_mebibytes": persisted.engine.hash_mebibytes,
            "name": persisted.engine.engine_name,
            "node_limit": persisted.engine.node_limit,
            "threads": persisted.engine.threads,
        },
        "game": {
            "black_username": game.black_username,
            "canonical_game_url": game.canonical_game_url,
            "end_time_utc": utc_text(game.end_time_utc),
            "source_game_fingerprint": fingerprint,
            "source_game_id": game.source_game_id,
            "start_time_utc": utc_text(game.start_time_utc),
            "white_username": game.white_username,
        },
        "lineage": {
            "bundle_id": persisted.bundle_id,
            "json_acquisition_id": persisted.json_acquisition_id,
            "pgn_acquisition_id": persisted.pgn_acquisition_id,
            "recorded_at_utc": utc_text(persisted.recorded_at_utc),
            "run_id": persisted.run_id,
            "tracked_username": persisted.username,
        },
        "missing_requirements": missing,
        "ready_for_existing_evidence_report": ready,
        "stages": {
            "classification_evidence": {
                "evidence_id": classification_id,
                "opening_corpus_id": policy.opening_corpus_id,
                "status": "replay_verified" if classified is not None else "missing",
            },
            "clock_evidence": {
                "batch_id": clock_batch.batch_id if clock_batch is not None else None,
                "reason": clock_error,
                "status": "replay_verified" if clock_batch is not None else "blocked",
            },
            "move_evidence": {
                "evidence_id": move_id,
                "move_vocabulary_id": policy.move_vocabulary_id,
                "status": "replay_verified" if move is not None else "missing",
            },
            "performance_analysis": {
                "run_id": persisted.run_id,
                "status": "source_replay_verified",
            },
            "report": {
                "report_id": report_id,
                "status": "ready" if ready else "blocked",
            },
            "source_pgn": {
                "byte_count": len(raw_pgn),
                "content_sha256": pgn_content_hash,
                "game_number": game_number,
                "game_offset": game_number - 1,
                "link_claim_trust_state": "untrusted_pgn_header_source_pair_agreed",
                "status": "source_replay_verified",
            },
        },
    }


def _selection(candidates: tuple[dict[str, object], ...]) -> dict[str, object]:
    ready = tuple(
        item
        for item in candidates
        if item["ready_for_existing_evidence_report"] is True
    )
    selected_run_id: str | None = None
    if len(ready) == 1:
        status = "selected_ready"
        reason = "unique_report_ready_lineage"
        selected_run_id = str(ready[0]["lineage"]["run_id"])  # type: ignore[index]
    elif len(ready) > 1:
        status = "ambiguous"
        reason = "multiple_report_ready_lineages_require_exact_pin"
    elif len(candidates) == 1:
        status = "selected_incomplete"
        reason = "unique_source_replayed_lineage_has_missing_stages"
        selected_run_id = str(candidates[0]["lineage"]["run_id"])  # type: ignore[index]
    elif len(candidates) > 1:
        status = "ambiguous"
        reason = "multiple_incomplete_lineages_require_exact_pin"
    else:
        status = "not_found"
        reason = "game_absent_from_frozen_performance_store"
    return {
        "reason": reason,
        "selected_run_id": selected_run_id,
        "status": status,
    }


def _required_actions(
    candidates: tuple[dict[str, object], ...],
    selection: dict[str, object],
) -> list[str]:
    status = selection["status"]
    if status == "selected_ready":
        return ["render_report_from_existing_replayed_evidence"]
    if status == "ambiguous":
        return ["pin_exact_performance_run_lineage"]
    if status == "not_found":
        return [
            "bind_or_acquire_exact_player_month_source",
            "run_permissioned_performance_analysis",
            "derive_and_persist_postgame_evidence",
        ]
    selected_id = selection["selected_run_id"]
    selected = next(
        item for item in candidates if item["lineage"]["run_id"] == selected_id  # type: ignore[index]
    )
    actions: list[str] = []
    missing = selected["missing_requirements"]
    if "move_evidence_missing" in missing:  # type: ignore[operator]
        actions.append("derive_and_persist_move_evidence")
    if "classification_evidence_missing" in missing:  # type: ignore[operator]
        actions.append("derive_and_persist_classification_evidence")
    if any(str(item).startswith("clock_") for item in missing):  # type: ignore[arg-type]
        actions.append("resolve_supported_clock_evidence")
    return actions


def _resolve_content(
    database_path: Path,
    *,
    canonical_game_url: str,
    policy: GameAnalysisWorkflowPolicy,
    opening_book: OpeningBook | None,
) -> dict[str, object]:
    policy.__post_init__()
    discovered_run_ids = _discover_run_ids(
        database_path,
        canonical_game_url=canonical_game_url,
        maximum_candidate_runs=policy.maximum_candidate_runs,
    )
    run_ids = tuple(sorted(discovered_run_ids))
    candidates: tuple[dict[str, object], ...]
    if run_ids:
        bounds = PerformanceReplayBounds(
            max_games=policy.maximum_replay_games,
            max_positions=policy.maximum_replay_positions,
            max_transitions=policy.maximum_replay_transitions,
        )
        replayed = read_persisted_performance_runs(
            database_path,
            run_ids=run_ids,
            bounds=bounds,
        )
        if tuple(item.run_id for item in replayed) != run_ids:
            raise GameAnalysisWorkflowError(
                "performance replay order differs from bounded discovery"
            )
        unresolved_candidates = tuple(
            _candidate_content(
                database_path,
                persisted=persisted,
                canonical_game_url=canonical_game_url,
                policy=policy,
                opening_book=opening_book,
            )
            for persisted in replayed
        )
        candidates = tuple(
            sorted(
                unresolved_candidates,
                key=lambda item: (
                    item["lineage"]["recorded_at_utc"],  # type: ignore[index]
                    item["lineage"]["run_id"],  # type: ignore[index]
                ),
            )
        )
    else:
        candidates = ()
    selection = _selection(candidates)
    overall_status = {
        "selected_ready": "report_ready",
        "selected_incomplete": "analysis_incomplete",
        "ambiguous": "ambiguous_existing_lineages",
        "not_found": "game_not_in_frozen_store",
    }[str(selection["status"])]
    return {
        "candidate_count": len(candidates),
        "candidates": list(candidates),
        "claim_boundary": {
            "canonical_plan_publication_authorized": False,
            "database_writes": 0,
            "engine_processes_started": 0,
            "fide_identity_inference_performed": False,
            "local_store_path_published": False,
            "network_requests": 0,
            "official_source_origin_authenticated": False,
            "plan_executes_required_actions": False,
            "readiness_means_existing_evidence_report_constructible_only": True,
            "matching_source_bundle_and_retained_raw_bytes_replayed": bool(candidates),
            "store_schema_read_only_preflighted": True,
        },
        "contract_version": GAME_ANALYSIS_WORKFLOW_CONTRACT_VERSION,
        "policy": policy.to_mapping(),
        "request": {
            "canonical_game_url": canonical_game_url,
            "source_adapter": "chesscom-canonical-game-url-v1",
        },
        "required_actions": _required_actions(candidates, selection),
        "selection": selection,
        "status": overall_status,
    }


@dataclass(frozen=True, slots=True)
class GameAnalysisWorkflowPlan:
    """Replay-bound plan; local store and opening book remain private inputs."""

    canonical_game_url: str
    policy: GameAnalysisWorkflowPolicy
    _database_path: Path = field(repr=False, compare=False)
    _opening_book: OpeningBook | None = field(default=None, repr=False, compare=False)
    _sealed_content_json: bytes = field(default=b"", repr=False, compare=False)

    def _validated_inputs(self) -> Path:
        if _canonical_url(self.canonical_game_url) != self.canonical_game_url:
            raise GameAnalysisWorkflowError("workflow game URL is not canonical")
        if type(self.policy) is not GameAnalysisWorkflowPolicy:
            raise GameAnalysisWorkflowError("workflow policy is not typed")
        self.policy.__post_init__()
        resolved = _direct_store_path(self._database_path)
        if resolved != self._database_path:
            raise GameAnalysisWorkflowError("workflow store binding changed")
        if self._opening_book is not None and type(self._opening_book) is not OpeningBook:
            raise GameAnalysisWorkflowError("workflow opening book is not typed")
        if not isinstance(self._sealed_content_json, bytes):
            raise GameAnalysisWorkflowError("workflow replay seal is invalid")
        return resolved

    def __post_init__(self) -> None:
        resolved = self._validated_inputs()
        try:
            content = _resolve_content(
                resolved,
                canonical_game_url=self.canonical_game_url,
                policy=self.policy,
                opening_book=self._opening_book,
            )
            encoded = canonical_json(content).encode("utf-8")
        except GameAnalysisWorkflowError:
            raise
        except (DomainValidationError, LedgerError, sqlite3.Error, OSError) as exc:
            raise GameAnalysisWorkflowError(
                "workflow retained-source replay failed"
            ) from exc
        if len(encoded) > MAX_WORKFLOW_OUTPUT_BYTES:
            raise GameAnalysisWorkflowError("workflow plan exceeds its output bound")
        if self._sealed_content_json not in (b"", encoded):
            raise GameAnalysisWorkflowError(
                "workflow plan differs from complete retained-source replay"
            )
        object.__setattr__(self, "_sealed_content_json", encoded)

    def _validated_content_mapping(self) -> dict[str, object]:
        try:
            resolved = self._validated_inputs()
            content = _resolve_content(
                resolved,
                canonical_game_url=self.canonical_game_url,
                policy=self.policy,
                opening_book=self._opening_book,
            )
            encoded = canonical_json(content).encode("utf-8")
            if encoded != self._sealed_content_json:
                raise GameAnalysisWorkflowError(
                    "workflow plan changed since its retained-source replay"
                )
            return content
        except GameAnalysisWorkflowError:
            raise
        except (DomainValidationError, LedgerError, sqlite3.Error, OSError) as exc:
            raise GameAnalysisWorkflowError(
                "workflow retained-source replay failed"
            ) from exc
        except (AttributeError, KeyError, TypeError, ValueError):
            raise GameAnalysisWorkflowError(
                "workflow plan object is structurally invalid"
            ) from None

    @property
    def plan_id(self) -> str:
        return semantic_id(
            GAME_ANALYSIS_WORKFLOW_CONTRACT_VERSION,
            self._validated_content_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        content = self._validated_content_mapping()
        return {
            "plan_id": semantic_id(GAME_ANALYSIS_WORKFLOW_CONTRACT_VERSION, content),
            **content,
        }


def _replay_workflow_lineage(
    plan: GameAnalysisWorkflowPlan,
    *,
    run_id: str | None = None,
) -> tuple[
    dict[str, object],
    dict[str, object],
    PersistedPerformanceRun,
    PerformanceGameAnalysis,
]:
    """Resolve and replay one retained workflow lineage for internal consumers."""

    if type(plan) is not GameAnalysisWorkflowPlan:
        raise GameAnalysisWorkflowError("workflow lineage replay requires a typed plan")
    content = plan._validated_content_mapping()
    candidates = content["candidates"]
    if not isinstance(candidates, list):
        raise GameAnalysisWorkflowError("workflow candidate collection is invalid")
    if run_id is None:
        selection = content["selection"]
        if not isinstance(selection, dict):
            raise GameAnalysisWorkflowError("workflow selection is invalid")
        selected = selection.get("selected_run_id")
        if not isinstance(selected, str):
            raise GameAnalysisWorkflowError(
                "workflow lineage requires an exact performance run pin"
            )
        selected_run_id = selected
    else:
        if not is_supported_performance_run_id(run_id):
            raise GameAnalysisWorkflowError("workflow performance run pin is malformed")
        selected_run_id = run_id
    matches = tuple(
        item
        for item in candidates
        if isinstance(item, dict)
        and isinstance(item.get("lineage"), dict)
        and item["lineage"].get("run_id") == selected_run_id
    )
    if len(matches) != 1:
        raise GameAnalysisWorkflowError(
            "workflow performance run pin does not resolve exactly once"
        )
    candidate = matches[0]
    bounds = PerformanceReplayBounds(
        max_games=plan.policy.maximum_replay_games,
        max_positions=plan.policy.maximum_replay_positions,
        max_transitions=plan.policy.maximum_replay_transitions,
    )
    try:
        replayed = read_persisted_performance_runs(
            plan._database_path,
            run_ids=(selected_run_id,),
            bounds=bounds,
        )
    except (DomainValidationError, LedgerError, sqlite3.Error, OSError) as exc:
        raise GameAnalysisWorkflowError(
            "workflow selected performance lineage replay failed"
        ) from exc
    if len(replayed) != 1 or replayed[0].run_id != selected_run_id:
        raise GameAnalysisWorkflowError(
            "workflow selected performance lineage changed during replay"
        )
    persisted = replayed[0]
    selected_games = tuple(
        item
        for item in persisted.games
        if item.game.canonical_game_url == plan.canonical_game_url
    )
    if len(selected_games) != 1:
        raise GameAnalysisWorkflowError(
            "workflow selected game changed during performance replay"
        )
    analysis = selected_games[0]
    game = candidate.get("game")
    lineage = candidate.get("lineage")
    if (
        not isinstance(game, dict)
        or not isinstance(lineage, dict)
        or game.get("source_game_id") != analysis.game.source_game_id
        or game.get("source_game_fingerprint")
        != performance_game_fingerprint(analysis.game)
        or lineage.get("bundle_id") != persisted.bundle_id
        or lineage.get("json_acquisition_id") != persisted.json_acquisition_id
        or lineage.get("pgn_acquisition_id") != persisted.pgn_acquisition_id
    ):
        raise GameAnalysisWorkflowError(
            "workflow candidate differs from its selected retained lineage"
        )
    return content, candidate, persisted, analysis


def rebuild_game_analysis_report_from_plan(
    plan: GameAnalysisWorkflowPlan,
    *,
    run_id: str | None = None,
) -> GameAnalysisReport:
    """Rebuild one exact ready report from a complete retained-source replay."""

    _, candidate, persisted, analysis = _replay_workflow_lineage(
        plan,
        run_id=run_id,
    )
    if candidate.get("ready_for_existing_evidence_report") is not True:
        raise GameAnalysisWorkflowError(
            "workflow selected lineage is not ready for a retained-evidence report"
        )
    stages = candidate.get("stages")
    if not isinstance(stages, dict):
        raise GameAnalysisWorkflowError("workflow selected stages are invalid")
    move_stage = stages.get("move_evidence")
    classification_stage = stages.get("classification_evidence")
    report_stage = stages.get("report")
    if (
        not isinstance(move_stage, dict)
        or not isinstance(classification_stage, dict)
        or not isinstance(report_stage, dict)
    ):
        raise GameAnalysisWorkflowError("workflow selected report stages are invalid")
    move_id = move_stage.get("evidence_id")
    classification_id = classification_stage.get("evidence_id")
    expected_report_id = report_stage.get("report_id")
    if (
        not isinstance(move_id, str)
        or not isinstance(classification_id, str)
        or not isinstance(expected_report_id, str)
    ):
        raise GameAnalysisWorkflowError(
            "workflow ready lineage lacks exact retained evidence identities"
        )
    effective_book = plan._opening_book
    if effective_book is None:
        if plan.policy.opening_corpus_id != BUNDLED_LICHESS_OPENING_CORPUS_ID:
            raise GameAnalysisWorkflowError(
                "workflow report rebuild requires its exact typed opening book"
            )
        effective_book = _bundled_opening_book()
    try:
        move = read_move_game_evidence(plan._database_path, move_id)
        classified = read_classification_evidence(
            plan._database_path,
            classification_id,
            book=effective_book,
        )
        raw_pgn, _ = _exact_pgn_source(
            plan._database_path,
            persisted=persisted,
        )
        game_numbers = tactical_pgn_game_numbers_for_link(
            raw_pgn,
            canonical_game_url=plan.canonical_game_url,
        )
        if len(game_numbers) != 1:
            raise GameAnalysisWorkflowError(
                "workflow report source PGN Link claim is not unique"
            )
        clock_batch = build_clock_evidence_batch(
            raw_pgn,
            policy=plan.policy.clock_policy,
            max_games=1,
            game_offset=game_numbers[0] - 1,
        )
        report = build_game_analysis_report(
            analysis.game,
            move,
            classified,
            engine_contract=persisted.engine,
            clock_batch=clock_batch,
            policy=plan.policy.report_policy,
            replay_policy=plan.policy.replay_policy,
        )
    except GameAnalysisWorkflowError:
        raise
    except (DomainValidationError, LedgerError, TacticalPgnError, sqlite3.Error, OSError) as exc:
        raise GameAnalysisWorkflowError(
            "workflow report retained-input replay failed"
        ) from exc
    if report.report_id != expected_report_id:
        raise GameAnalysisWorkflowError(
            "workflow rebuilt report differs from its replayed plan claim"
        )
    return report


def build_game_analysis_workflow_plan(
    database_path: Path,
    *,
    game_url: str,
    policy: GameAnalysisWorkflowPolicy = DEFAULT_GAME_ANALYSIS_WORKFLOW_POLICY,
    opening_book: OpeningBook | None = None,
) -> GameAnalysisWorkflowPlan:
    """Build one deterministic plan without collection, engine work, or writes."""

    canonical_game_url = _canonical_url(game_url)
    resolved = _direct_store_path(database_path)
    return GameAnalysisWorkflowPlan(
        canonical_game_url=canonical_game_url,
        policy=policy,
        _database_path=resolved,
        _opening_book=opening_book,
    )


def render_game_analysis_workflow_plan(
    plan: GameAnalysisWorkflowPlan,
    *,
    maximum_bytes: int = MAX_WORKFLOW_OUTPUT_BYTES,
) -> bytes:
    if type(plan) is not GameAnalysisWorkflowPlan:
        raise GameAnalysisWorkflowError("workflow plan must be typed")
    _strict_int(
        maximum_bytes,
        "workflow plan maximum bytes",
        1,
        MAX_WORKFLOW_OUTPUT_BYTES,
    )
    encoded = (canonical_json(plan.to_mapping()) + "\n").encode("utf-8")
    if len(encoded) > maximum_bytes:
        raise GameAnalysisWorkflowError("workflow plan exceeds its output bound")
    return encoded


def validate_game_analysis_workflow_plan_bytes(
    raw: bytes,
    *,
    replayed: GameAnalysisWorkflowPlan,
) -> GameAnalysisWorkflowPlan:
    """Accept only exact canonical bytes from a complete source-replayed plan."""

    if not isinstance(raw, bytes) or not 1 <= len(raw) <= MAX_WORKFLOW_OUTPUT_BYTES:
        raise GameAnalysisWorkflowError("workflow plan bytes are missing or excessive")
    if type(replayed) is not GameAnalysisWorkflowPlan:
        raise GameAnalysisWorkflowError("workflow byte validation requires a typed plan")
    if raw != render_game_analysis_workflow_plan(replayed):
        raise GameAnalysisWorkflowError(
            "workflow bytes differ from canonical retained-source replay"
        )
    return replayed


__all__ = [
    "DEFAULT_GAME_ANALYSIS_WORKFLOW_POLICY",
    "GAME_ANALYSIS_WORKFLOW_CONTRACT_VERSION",
    "GAME_ANALYSIS_WORKFLOW_POLICY_VERSION",
    "GameAnalysisWorkflowError",
    "GameAnalysisWorkflowPlan",
    "GameAnalysisWorkflowPolicy",
    "MAX_WORKFLOW_CANDIDATE_RUNS",
    "MAX_WORKFLOW_OUTPUT_BYTES",
    "build_game_analysis_workflow_plan",
    "rebuild_game_analysis_report_from_plan",
    "render_game_analysis_workflow_plan",
    "validate_game_analysis_workflow_plan_bytes",
]
