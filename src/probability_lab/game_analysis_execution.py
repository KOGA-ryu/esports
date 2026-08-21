"""Permissioned after-state executor for one exact postgame analysis workflow.

The executor is deliberately smaller than the underlying acquisition and
analysis systems.  It can reuse a frozen performance lineage, derive only the
selected game's deterministic move/opening evidence, and publish only the
canonical report.  Source acquisition and engine analysis permissions are
represented honestly but remain blocked until exact adapters are bound.

Public result objects are replayed after-state receipts.  They never claim who
created retained rows or which writer branch ran; they prove only the current
source-bound rows and, when requested, exact direct mode-0600 report bytes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import stat

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.classification_evidence import (
    ClassificationEvidenceStore,
    derive_game_classification_evidence,
)
from probability_lab.domain import DomainValidationError, require_utc
from probability_lab.game_analysis_report import (
    GameAnalysisReport,
    GameAnalysisReportError,
    render_game_analysis_report_json,
    validate_game_analysis_report_bytes,
    write_game_analysis_report,
)
from probability_lab.game_analysis_workflow import (
    DEFAULT_GAME_ANALYSIS_WORKFLOW_POLICY,
    GAME_ANALYSIS_WORKFLOW_CONTRACT_VERSION,
    GameAnalysisWorkflowError,
    GameAnalysisWorkflowPlan,
    GameAnalysisWorkflowPolicy,
    _bundled_opening_book,
    _canonical_url,
    _direct_store_path,
    _replay_workflow_lineage,
    build_game_analysis_workflow_plan,
    rebuild_game_analysis_report_from_plan,
)
from probability_lab.ledger import LedgerError
from probability_lab.move_evidence import MoveEvidenceStore
from probability_lab.move_vocabulary import (
    DEFAULT_MOVE_VOCABULARY,
    derive_move_game_evidence,
)
from probability_lab.opening_classification import (
    BUNDLED_LICHESS_OPENING_CORPUS_ID,
    OpeningBook,
)
from probability_lab.performance_run_contracts import (
    is_supported_performance_run_id,
)


GAME_ANALYSIS_EXECUTION_RESULT_VERSION = "chess-game-analysis-execution-result-v1"
GAME_ANALYSIS_EXECUTION_SPEC_VERSION = "chess-game-analysis-execution-spec-v1"
GAME_ANALYSIS_EXECUTION_PERMISSIONS_VERSION = (
    "chess-game-analysis-execution-permissions-v1"
)
MAX_GAME_ANALYSIS_EXECUTION_OUTPUT_BYTES = 8 * 1024 * 1024


class GameAnalysisExecutionError(DomainValidationError):
    """Execution inputs, permission boundaries, or replay receipts are invalid."""


def _strict_bool(value: bool, name: str) -> bool:
    if type(value) is not bool:
        raise GameAnalysisExecutionError(f"{name} must be boolean")
    return value


def _strict_maximum_bytes(value: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 1 <= value <= MAX_GAME_ANALYSIS_EXECUTION_OUTPUT_BYTES
    ):
        raise GameAnalysisExecutionError(
            "execution result maximum bytes is outside its bound"
        )
    return value


@dataclass(frozen=True, slots=True)
class GameAnalysisExecutionPermissions:
    """Explicit capabilities; booleans are requests, never side-effect receipts."""

    allow_source_acquisition: bool = False
    allow_engine_analysis: bool = False
    allow_derived_evidence_write: bool = False
    allow_report_publication: bool = False
    permissions_version: str = GAME_ANALYSIS_EXECUTION_PERMISSIONS_VERSION

    def __post_init__(self) -> None:
        _strict_bool(self.allow_source_acquisition, "allow_source_acquisition")
        _strict_bool(self.allow_engine_analysis, "allow_engine_analysis")
        _strict_bool(
            self.allow_derived_evidence_write,
            "allow_derived_evidence_write",
        )
        _strict_bool(self.allow_report_publication, "allow_report_publication")
        if self.permissions_version != GAME_ANALYSIS_EXECUTION_PERMISSIONS_VERSION:
            raise GameAnalysisExecutionError(
                "game analysis execution permissions version is unsupported"
            )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "allow_derived_evidence_write": self.allow_derived_evidence_write,
            "allow_engine_analysis": self.allow_engine_analysis,
            "allow_report_publication": self.allow_report_publication,
            "allow_source_acquisition": self.allow_source_acquisition,
            "permissions_version": self.permissions_version,
        }

    @property
    def permissions_id(self) -> str:
        self.__post_init__()
        return semantic_id(
            GAME_ANALYSIS_EXECUTION_PERMISSIONS_VERSION,
            self._content_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        self.__post_init__()
        content = self._content_mapping()
        return {
            "permissions_id": semantic_id(
                GAME_ANALYSIS_EXECUTION_PERMISSIONS_VERSION,
                content,
            ),
            **content,
        }


DEFAULT_GAME_ANALYSIS_EXECUTION_PERMISSIONS = GameAnalysisExecutionPermissions()


@dataclass(frozen=True, slots=True)
class GameAnalysisExecutionSpec:
    """Content-addressed exact-game request and retained-workflow policy."""

    canonical_game_url: str
    workflow_policy: GameAnalysisWorkflowPolicy = (
        DEFAULT_GAME_ANALYSIS_WORKFLOW_POLICY
    )
    pinned_performance_run_id: str | None = None
    spec_version: str = GAME_ANALYSIS_EXECUTION_SPEC_VERSION

    def __post_init__(self) -> None:
        try:
            canonical_game_url = _canonical_url(self.canonical_game_url)
        except GameAnalysisWorkflowError as exc:
            raise GameAnalysisExecutionError(
                "execution spec game URL is invalid"
            ) from exc
        if canonical_game_url != self.canonical_game_url:
            raise GameAnalysisExecutionError(
                "execution spec game URL is not canonical"
            )
        if type(self.workflow_policy) is not GameAnalysisWorkflowPolicy:
            raise GameAnalysisExecutionError(
                "execution spec workflow policy is not typed"
            )
        try:
            self.workflow_policy.__post_init__()
        except GameAnalysisWorkflowError as exc:
            raise GameAnalysisExecutionError(
                "execution spec workflow policy is invalid"
            ) from exc
        if self.pinned_performance_run_id is not None and not (
            isinstance(self.pinned_performance_run_id, str)
            and is_supported_performance_run_id(self.pinned_performance_run_id)
        ):
            raise GameAnalysisExecutionError(
                "execution spec performance run pin is malformed"
            )
        if self.spec_version != GAME_ANALYSIS_EXECUTION_SPEC_VERSION:
            raise GameAnalysisExecutionError(
                "game analysis execution spec version is unsupported"
            )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "canonical_game_url": self.canonical_game_url,
            "pinned_performance_run_id": self.pinned_performance_run_id,
            "spec_version": self.spec_version,
            "workflow_policy": self.workflow_policy.to_mapping(),
        }

    @property
    def spec_id(self) -> str:
        self.__post_init__()
        return semantic_id(
            GAME_ANALYSIS_EXECUTION_SPEC_VERSION,
            self._content_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        self.__post_init__()
        content = self._content_mapping()
        return {
            "spec_id": semantic_id(GAME_ANALYSIS_EXECUTION_SPEC_VERSION, content),
            **content,
        }


def build_game_analysis_execution_spec(
    *,
    game_url: str,
    workflow_policy: GameAnalysisWorkflowPolicy = (
        DEFAULT_GAME_ANALYSIS_WORKFLOW_POLICY
    ),
    pinned_performance_run_id: str | None = None,
) -> GameAnalysisExecutionSpec:
    """Normalize one exact game URL into a strict execution specification."""

    try:
        canonical_game_url = _canonical_url(game_url)
    except GameAnalysisWorkflowError as exc:
        raise GameAnalysisExecutionError("execution game URL is invalid") from exc
    return GameAnalysisExecutionSpec(
        canonical_game_url=canonical_game_url,
        workflow_policy=workflow_policy,
        pinned_performance_run_id=pinned_performance_run_id,
    )


def _validated_report_path(path: Path) -> Path:
    if not isinstance(path, Path) or not path.is_absolute():
        raise GameAnalysisExecutionError(
            "report output path must be absolute and canonical"
        )
    try:
        resolved = path.resolve(strict=False)
    except OSError as exc:
        raise GameAnalysisExecutionError("report output path is invalid") from exc
    if resolved != path:
        raise GameAnalysisExecutionError(
            "report output path must be direct and already canonical"
        )
    return resolved


def _open_direct_parent(output_path: Path) -> int:
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    descriptor: int | None = None
    try:
        descriptor = os.open(os.sep, flags)
        for component in output_path.parent.parts[1:]:
            next_descriptor = os.open(component, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = next_descriptor
        return descriptor
    except OSError as exc:
        if descriptor is not None:
            os.close(descriptor)
        raise GameAnalysisExecutionError(
            "report output parent is not a direct directory chain"
        ) from exc


def _preflight_report_output(output_path: Path) -> tuple[int, int]:
    output_path = _validated_report_path(output_path)
    parent_fd = _open_direct_parent(output_path)
    try:
        parent_metadata = os.fstat(parent_fd)
        try:
            os.stat(output_path.name, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise GameAnalysisExecutionError("report output already exists")
        return parent_metadata.st_dev, parent_metadata.st_ino
    except GameAnalysisExecutionError:
        raise
    except OSError as exc:
        raise GameAnalysisExecutionError("report output preflight failed") from exc
    finally:
        os.close(parent_fd)


def _require_same_output_parent(
    output_path: Path,
    expected_identity: tuple[int, int],
) -> None:
    parent_fd = _open_direct_parent(output_path)
    try:
        current = os.fstat(parent_fd)
        if (current.st_dev, current.st_ino) != expected_identity:
            raise GameAnalysisExecutionError(
                "report output parent binding changed during execution"
            )
    finally:
        os.close(parent_fd)


def _report_file_receipt(
    output_path: Path,
    report: GameAnalysisReport,
) -> dict[str, object]:
    """Bind exact canonical report bytes to one direct mode-0600 file."""

    output_path = _validated_report_path(output_path)
    if type(report) is not GameAnalysisReport:
        raise GameAnalysisExecutionError("report file receipt requires a typed report")
    expected = render_game_analysis_report_json(report)
    parent_fd = _open_direct_parent(output_path)
    read_fd: int | None = None
    try:
        named = os.stat(output_path.name, dir_fd=parent_fd, follow_symlinks=False)
        if (
            not stat.S_ISREG(named.st_mode)
            or stat.S_IMODE(named.st_mode) != 0o600
            or named.st_size != len(expected)
        ):
            raise GameAnalysisExecutionError(
                "report output is not an exact direct mode-0600 regular file"
            )
        read_fd = os.open(
            output_path.name,
            os.O_RDONLY
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0),
            dir_fd=parent_fd,
        )
        direct = os.fstat(read_fd)
        chunks = bytearray()
        while len(chunks) <= MAX_GAME_ANALYSIS_EXECUTION_OUTPUT_BYTES:
            piece = os.read(
                read_fd,
                min(
                    1024 * 1024,
                    MAX_GAME_ANALYSIS_EXECUTION_OUTPUT_BYTES + 1 - len(chunks),
                ),
            )
            if not piece:
                break
            chunks.extend(piece)
        path_metadata = os.lstat(output_path)
        identity = (direct.st_dev, direct.st_ino)
        if (
            (named.st_dev, named.st_ino) != identity
            or (path_metadata.st_dev, path_metadata.st_ino) != identity
            or stat.S_ISLNK(path_metadata.st_mode)
        ):
            raise GameAnalysisExecutionError(
                "report output lost its exact direct path binding"
            )
        raw = bytes(chunks)
        if raw != expected:
            raise GameAnalysisExecutionError(
                "report output bytes differ from the source-replayed report"
            )
        validate_game_analysis_report_bytes(raw, replayed=report)
        return {
            "byte_count": len(raw),
            "content_sha256": hashlib.sha256(raw).hexdigest(),
            "report_id": report.report_id,
            "status": "verified_present",
        }
    except FileNotFoundError:
        raise GameAnalysisExecutionError(
            "requested report output is not verified present"
        ) from None
    except GameAnalysisExecutionError:
        raise
    except (GameAnalysisReportError, OSError) as exc:
        raise GameAnalysisExecutionError(
            "report output direct verification failed"
        ) from exc
    finally:
        if read_fd is not None:
            os.close(read_fd)
        os.close(parent_fd)


def _selected_candidate(
    plan_mapping: dict[str, object],
    *,
    pinned_run_id: str | None,
) -> tuple[dict[str, object] | None, str]:
    candidates = plan_mapping.get("candidates")
    selection = plan_mapping.get("selection")
    if not isinstance(candidates, list) or not isinstance(selection, dict):
        raise GameAnalysisExecutionError("workflow plan selection is malformed")
    selected_run_id = pinned_run_id
    resolution = "exact_performance_run_pin"
    if selected_run_id is None:
        selected = selection.get("selected_run_id")
        if not isinstance(selected, str):
            return None, str(selection.get("reason", "workflow_selection_blocked"))
        selected_run_id = selected
        resolution = "workflow_unique_lineage_selection"
    matching = tuple(
        item
        for item in candidates
        if isinstance(item, dict)
        and isinstance(item.get("lineage"), dict)
        and item["lineage"].get("run_id") == selected_run_id
    )
    if len(matching) != 1:
        return None, "pinned_performance_run_not_in_replayed_candidates"
    return matching[0], resolution


def _fresh_plan_mapping(plan: GameAnalysisWorkflowPlan) -> dict[str, object]:
    """Use only the seal produced by the immediately completed plan replay."""

    if type(plan) is not GameAnalysisWorkflowPlan:
        raise GameAnalysisExecutionError("fresh workflow plan is not typed")
    raw = plan._sealed_content_json
    if not isinstance(raw, bytes) or not raw:
        raise GameAnalysisExecutionError("fresh workflow plan seal is missing")
    try:
        content = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise GameAnalysisExecutionError("fresh workflow plan seal is invalid") from exc
    if not isinstance(content, dict) or canonical_json(content).encode("utf-8") != raw:
        raise GameAnalysisExecutionError(
            "fresh workflow plan seal is not canonical content"
        )
    return {
        "plan_id": semantic_id(GAME_ANALYSIS_WORKFLOW_CONTRACT_VERSION, content),
        **content,
    }


def _stage(candidate: dict[str, object], name: str) -> dict[str, object]:
    stages = candidate.get("stages")
    if not isinstance(stages, dict) or not isinstance(stages.get(name), dict):
        raise GameAnalysisExecutionError(f"workflow {name} stage is malformed")
    return stages[name]


def _validate_supplied_opening_book(
    policy: GameAnalysisWorkflowPolicy,
    supplied: OpeningBook | None,
) -> None:
    if supplied is not None:
        if type(supplied) is not OpeningBook:
            raise GameAnalysisExecutionError("execution opening book is not typed")
        try:
            supplied.__post_init__()
        except (AttributeError, DomainValidationError, TypeError, ValueError) as exc:
            raise GameAnalysisExecutionError(
                "execution opening book is structurally invalid"
            ) from exc
        if supplied.corpus_id != policy.opening_corpus_id:
            raise GameAnalysisExecutionError(
                "execution opening book differs from the workflow policy"
            )


def _bound_opening_book(
    policy: GameAnalysisWorkflowPolicy,
    supplied: OpeningBook | None,
) -> OpeningBook | None:
    _validate_supplied_opening_book(policy, supplied)
    if supplied is not None:
        return supplied
    if policy.opening_corpus_id == BUNDLED_LICHESS_OPENING_CORPUS_ID:
        return _bundled_opening_book()
    return None


def _current_execution_content(
    *,
    database_path: Path,
    spec: GameAnalysisExecutionSpec,
    permissions: GameAnalysisExecutionPermissions,
    opening_book: OpeningBook | None,
    report_output_path: Path | None,
) -> dict[str, object]:
    plan = build_game_analysis_workflow_plan(
        database_path,
        game_url=spec.canonical_game_url,
        policy=spec.workflow_policy,
        opening_book=opening_book,
    )
    plan_mapping = _fresh_plan_mapping(plan)
    candidate, resolution = _selected_candidate(
        plan_mapping,
        pinned_run_id=spec.pinned_performance_run_id,
    )
    blockers: list[str] = []
    selected_mapping: dict[str, object]
    selected_stages: dict[str, object] | None = None
    report: GameAnalysisReport | None = None
    report_id: str | None = None
    if candidate is None:
        plan_selection = plan_mapping["selection"]
        if not isinstance(plan_selection, dict):
            raise GameAnalysisExecutionError(
                "workflow plan selection changed during result replay"
            )
        selection_status = str(plan_selection.get("status"))
        if spec.pinned_performance_run_id is not None:
            blockers.append("pinned_performance_run_not_in_replayed_candidates")
        elif selection_status == "ambiguous":
            blockers.append("exact_performance_run_pin_required")
        elif selection_status == "not_found":
            blockers.append("exact_source_player_month_not_bound")
            blockers.append(
                "source_acquisition_adapter_not_bound"
                if permissions.allow_source_acquisition
                else "source_acquisition_not_authorized"
            )
            blockers.append(
                "performance_engine_adapter_not_bound"
                if permissions.allow_engine_analysis
                else "performance_engine_analysis_not_authorized"
            )
        else:
            blockers.append("workflow_lineage_selection_blocked")
        selected_mapping = {
            "reason": resolution,
            "run_id": spec.pinned_performance_run_id,
            "source_game_id": None,
            "status": "blocked",
        }
    else:
        lineage = candidate.get("lineage")
        game = candidate.get("game")
        stages = candidate.get("stages")
        if (
            not isinstance(lineage, dict)
            or not isinstance(game, dict)
            or not isinstance(stages, dict)
        ):
            raise GameAnalysisExecutionError(
                "selected workflow candidate is structurally invalid"
            )
        selected_mapping = {
            "reason": resolution,
            "run_id": lineage.get("run_id"),
            "source_game_id": game.get("source_game_id"),
            "status": "selected",
        }
        selected_stages = stages
        move_stage = _stage(candidate, "move_evidence")
        classification_stage = _stage(candidate, "classification_evidence")
        clock_stage = _stage(candidate, "clock_evidence")
        if move_stage.get("status") != "replay_verified":
            if not permissions.allow_derived_evidence_write:
                blockers.append("derived_evidence_write_not_authorized")
            elif spec.workflow_policy.move_vocabulary_id != (
                DEFAULT_MOVE_VOCABULARY.vocabulary_id
            ):
                blockers.append("move_vocabulary_adapter_not_bound")
            else:
                blockers.append("move_evidence_not_verified_present")
        if classification_stage.get("status") != "replay_verified":
            if not permissions.allow_derived_evidence_write:
                blockers.append("derived_evidence_write_not_authorized")
            elif _bound_opening_book(spec.workflow_policy, opening_book) is None:
                blockers.append("opening_book_not_bound")
            else:
                blockers.append("classification_evidence_not_verified_present")
        if clock_stage.get("status") != "replay_verified":
            reason = clock_stage.get("reason")
            blockers.append(
                str(reason) if isinstance(reason, str) else "clock_evidence_blocked"
            )
        if candidate.get("ready_for_existing_evidence_report") is True:
            report_stage = _stage(candidate, "report")
            replayed_report_id = report_stage.get("report_id")
            if not isinstance(replayed_report_id, str):
                raise GameAnalysisExecutionError(
                    "selected ready report identity is malformed"
                )
            report_id = replayed_report_id
            if permissions.allow_report_publication:
                try:
                    report = rebuild_game_analysis_report_from_plan(
                        plan,
                        run_id=spec.pinned_performance_run_id,
                    )
                except GameAnalysisWorkflowError as exc:
                    raise GameAnalysisExecutionError(
                        "selected report failed complete retained-source replay"
                    ) from exc
                if report.report_id != report_id:
                    raise GameAnalysisExecutionError(
                        "selected report changed during publication replay"
                    )

    if permissions.allow_report_publication:
        if report is None or report_output_path is None:
            raise GameAnalysisExecutionError(
                "report publication was requested before report readiness"
            )
        publication = _report_file_receipt(report_output_path, report)
    else:
        if report_output_path is not None:
            raise GameAnalysisExecutionError(
                "report output path requires explicit publication permission"
            )
        publication = {
            "byte_count": None,
            "content_sha256": None,
            "report_id": report_id,
            "status": "not_requested",
        }

    if report_id is not None and permissions.allow_report_publication:
        status = "report_verified_present"
    elif report_id is not None:
        status = "report_ready"
    else:
        status = "blocked"
    return {
        "blockers": sorted(set(blockers)),
        "claim_boundary": {
            "current_report_bytes_bound_to_replayed_semantics": (
                publication["status"] == "verified_present"
            ),
            "current_store_and_selected_lineage_replayed": candidate is not None,
            "database_write_history_attested": False,
            "engine_execution_history_attested": False,
            "fide_identity_inference_performed": False,
            "local_database_or_output_paths_published": False,
            "model_fitting_or_scoring_performed": False,
            "network_execution_history_attested": False,
            "permissions_are_requests_not_side_effect_receipts": True,
            "report_creation_or_reuse_history_attested": False,
            "source_acquisition_adapter_bound": False,
            "performance_engine_adapter_bound": False,
        },
        "contract_version": GAME_ANALYSIS_EXECUTION_RESULT_VERSION,
        "permissions": permissions.to_mapping(),
        "publication": publication,
        "selected": selected_mapping,
        "selected_stages": selected_stages,
        "spec": spec.to_mapping(),
        "status": status,
        "workflow": {
            "candidate_count": plan_mapping["candidate_count"],
            "plan_id": plan_mapping["plan_id"],
            "selection": plan_mapping["selection"],
            "status": plan_mapping["status"],
        },
    }


@dataclass(frozen=True, slots=True)
class GameAnalysisExecutionResult:
    """Complete replay-bound current-state result; all paths remain private."""

    spec: GameAnalysisExecutionSpec
    permissions: GameAnalysisExecutionPermissions
    _database_path: Path = field(repr=False, compare=False)
    _opening_book: OpeningBook | None = field(default=None, repr=False, compare=False)
    _report_output_path: Path | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    _sealed_content_json: bytes = field(default=b"", repr=False, compare=False)

    def _validated_inputs(self) -> Path:
        if type(self.spec) is not GameAnalysisExecutionSpec:
            raise GameAnalysisExecutionError("execution result spec is not typed")
        if type(self.permissions) is not GameAnalysisExecutionPermissions:
            raise GameAnalysisExecutionError(
                "execution result permissions are not typed"
            )
        self.spec.__post_init__()
        self.permissions.__post_init__()
        try:
            resolved = _direct_store_path(self._database_path)
        except GameAnalysisWorkflowError as exc:
            raise GameAnalysisExecutionError(
                "execution result store binding is invalid"
            ) from exc
        _validate_supplied_opening_book(
            self.spec.workflow_policy,
            self._opening_book,
        )
        if self.permissions.allow_report_publication:
            if self._report_output_path is None:
                raise GameAnalysisExecutionError(
                    "report publication requires an exact output path"
                )
            _validated_report_path(self._report_output_path)
        elif self._report_output_path is not None:
            raise GameAnalysisExecutionError(
                "dry execution result cannot retain a report output path"
            )
        if not isinstance(self._sealed_content_json, bytes):
            raise GameAnalysisExecutionError("execution result replay seal is invalid")
        return resolved

    def __post_init__(self) -> None:
        resolved = self._validated_inputs()
        content = _current_execution_content(
            database_path=resolved,
            spec=self.spec,
            permissions=self.permissions,
            opening_book=self._opening_book,
            report_output_path=self._report_output_path,
        )
        encoded = canonical_json(content).encode("utf-8")
        if len(encoded) > MAX_GAME_ANALYSIS_EXECUTION_OUTPUT_BYTES:
            raise GameAnalysisExecutionError("execution result exceeds its output bound")
        if self._sealed_content_json not in (b"", encoded):
            raise GameAnalysisExecutionError(
                "execution result differs from complete current-state replay"
            )
        object.__setattr__(self, "_sealed_content_json", encoded)

    def _validated_content_mapping(self) -> dict[str, object]:
        try:
            resolved = self._validated_inputs()
            content = _current_execution_content(
                database_path=resolved,
                spec=self.spec,
                permissions=self.permissions,
                opening_book=self._opening_book,
                report_output_path=self._report_output_path,
            )
            encoded = canonical_json(content).encode("utf-8")
            if encoded != self._sealed_content_json:
                raise GameAnalysisExecutionError(
                    "execution result changed since complete current-state replay"
                )
            return content
        except GameAnalysisExecutionError:
            raise
        except (
            AttributeError,
            DomainValidationError,
            KeyError,
            LedgerError,
            OSError,
            sqlite3.Error,
            TypeError,
            ValueError,
        ) as exc:
            raise GameAnalysisExecutionError(
                "execution result complete replay failed"
            ) from exc

    @property
    def result_id(self) -> str:
        return semantic_id(
            GAME_ANALYSIS_EXECUTION_RESULT_VERSION,
            self._validated_content_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        content = self._validated_content_mapping()
        return {
            "result_id": semantic_id(
                GAME_ANALYSIS_EXECUTION_RESULT_VERSION,
                content,
            ),
            **content,
        }


def _store_inode(database_path: Path) -> tuple[int, int]:
    try:
        metadata = os.lstat(database_path)
    except OSError as exc:
        raise GameAnalysisExecutionError("execution store cannot be rebound") from exc
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
        raise GameAnalysisExecutionError("execution store must remain a direct file")
    return metadata.st_dev, metadata.st_ino


def _persist_selected_derived_evidence(
    plan: GameAnalysisWorkflowPlan,
    *,
    pinned_run_id: str | None,
    opening_book: OpeningBook | None,
    clock: Callable[[], datetime],
) -> None:
    _, candidate, persisted, analysis = _replay_workflow_lineage(
        plan,
        run_id=pinned_run_id,
    )
    move_missing = _stage(candidate, "move_evidence").get("status") != (
        "replay_verified"
    )
    classification_missing = _stage(
        candidate,
        "classification_evidence",
    ).get("status") != "replay_verified"
    if not move_missing and not classification_missing:
        return
    move_supported = move_missing and plan.policy.move_vocabulary_id == (
        DEFAULT_MOVE_VOCABULARY.vocabulary_id
    )
    book = (
        _bound_opening_book(plan.policy, opening_book)
        if classification_missing
        else None
    )
    classification_supported = classification_missing and book is not None
    if not move_supported and not classification_supported:
        return
    if not callable(clock):
        raise GameAnalysisExecutionError("derived-evidence clock is not callable")
    derived_at = clock()
    try:
        require_utc(derived_at, "derived evidence timestamp")
        move = (
            derive_move_game_evidence(
                analysis,
                source_run_id=persisted.run_id,
                engine_contract=persisted.engine,
                derived_at_utc=derived_at,
                vocabulary=DEFAULT_MOVE_VOCABULARY,
            )
            if move_supported
            else None
        )
        classified = (
            derive_game_classification_evidence(
                analysis,
                source_run_id=persisted.run_id,
                engine_contract=persisted.engine,
                book=book,
                derived_at_utc=derived_at,
            )
            if classification_supported and book is not None
            else None
        )
        if move is not None:
            MoveEvidenceStore(plan._database_path).record(move)
        if classified is not None and book is not None:
            ClassificationEvidenceStore(plan._database_path).record(
                classified,
                source_analysis=analysis,
                book=book,
            )
    except GameAnalysisExecutionError:
        raise
    except (DomainValidationError, LedgerError, OSError, sqlite3.Error) as exc:
        raise GameAnalysisExecutionError(
            "selected derived-evidence persistence failed"
        ) from exc


def execute_game_analysis_workflow(
    database_path: Path,
    *,
    spec: GameAnalysisExecutionSpec,
    permissions: GameAnalysisExecutionPermissions = (
        DEFAULT_GAME_ANALYSIS_EXECUTION_PERMISSIONS
    ),
    opening_book: OpeningBook | None = None,
    report_output_path: Path | None = None,
    clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> GameAnalysisExecutionResult:
    """Execute only explicitly permitted target-local actions, then replan."""

    if type(spec) is not GameAnalysisExecutionSpec:
        raise GameAnalysisExecutionError("execution requires a typed spec")
    if type(permissions) is not GameAnalysisExecutionPermissions:
        raise GameAnalysisExecutionError("execution requires typed permissions")
    spec.__post_init__()
    permissions.__post_init__()
    try:
        resolved = _direct_store_path(database_path)
    except GameAnalysisWorkflowError as exc:
        raise GameAnalysisExecutionError("execution store binding is invalid") from exc
    _validate_supplied_opening_book(spec.workflow_policy, opening_book)
    starting_inode = _store_inode(resolved)

    parent_identity: tuple[int, int] | None = None
    if permissions.allow_report_publication:
        if report_output_path is None:
            raise GameAnalysisExecutionError(
                "report publication requires an exact output path"
            )
        parent_identity = _preflight_report_output(report_output_path)
    elif report_output_path is not None:
        raise GameAnalysisExecutionError(
            "report output path requires explicit publication permission"
        )

    if (
        not permissions.allow_derived_evidence_write
        and not permissions.allow_report_publication
    ):
        return GameAnalysisExecutionResult(
            spec=spec,
            permissions=permissions,
            _database_path=resolved,
            _opening_book=opening_book,
        )

    plan = build_game_analysis_workflow_plan(
        resolved,
        game_url=spec.canonical_game_url,
        policy=spec.workflow_policy,
        opening_book=opening_book,
    )
    plan_mapping = _fresh_plan_mapping(plan)
    candidate, _ = _selected_candidate(
        plan_mapping,
        pinned_run_id=spec.pinned_performance_run_id,
    )
    if permissions.allow_derived_evidence_write and candidate is not None:
        _persist_selected_derived_evidence(
            plan,
            pinned_run_id=spec.pinned_performance_run_id,
            opening_book=opening_book,
            clock=clock,
        )
        if _store_inode(resolved) != starting_inode:
            raise GameAnalysisExecutionError(
                "execution store inode changed during derived-evidence write"
            )
        plan = build_game_analysis_workflow_plan(
            resolved,
            game_url=spec.canonical_game_url,
            policy=spec.workflow_policy,
            opening_book=opening_book,
        )

    if permissions.allow_report_publication:
        if report_output_path is None or parent_identity is None:
            raise GameAnalysisExecutionError(
                "report publication preflight state is incomplete"
            )
        try:
            report = rebuild_game_analysis_report_from_plan(
                plan,
                run_id=spec.pinned_performance_run_id,
            )
        except GameAnalysisWorkflowError as exc:
            raise GameAnalysisExecutionError(
                "report publication requested while the selected lineage is blocked"
            ) from exc
        _require_same_output_parent(report_output_path, parent_identity)
        _preflight_report_output(report_output_path)
        try:
            byte_count, digest = write_game_analysis_report(
                report_output_path,
                report,
            )
        except GameAnalysisReportError as exc:
            raise GameAnalysisExecutionError(
                "canonical report publication failed"
            ) from exc
        expected = render_game_analysis_report_json(report)
        if (
            byte_count != len(expected)
            or digest != hashlib.sha256(expected).hexdigest()
        ):
            raise GameAnalysisExecutionError(
                "canonical report writer receipt differs from rendered bytes"
            )

    if _store_inode(resolved) != starting_inode:
        raise GameAnalysisExecutionError("execution store inode binding changed")
    return GameAnalysisExecutionResult(
        spec=spec,
        permissions=permissions,
        _database_path=resolved,
        _opening_book=opening_book,
        _report_output_path=report_output_path,
    )


def render_game_analysis_execution_result(
    result: GameAnalysisExecutionResult,
    *,
    maximum_bytes: int = MAX_GAME_ANALYSIS_EXECUTION_OUTPUT_BYTES,
) -> bytes:
    if type(result) is not GameAnalysisExecutionResult:
        raise GameAnalysisExecutionError("execution result must be typed")
    _strict_maximum_bytes(maximum_bytes)
    encoded = (canonical_json(result.to_mapping()) + "\n").encode("utf-8")
    if len(encoded) > maximum_bytes:
        raise GameAnalysisExecutionError("execution result exceeds its output bound")
    return encoded


def validate_game_analysis_execution_result_bytes(
    raw: bytes,
    *,
    replayed: GameAnalysisExecutionResult,
) -> GameAnalysisExecutionResult:
    """Accept only exact canonical bytes from a complete current-state replay."""

    if not isinstance(raw, bytes) or not (
        1 <= len(raw) <= MAX_GAME_ANALYSIS_EXECUTION_OUTPUT_BYTES
    ):
        raise GameAnalysisExecutionError(
            "execution result bytes are missing or excessive"
        )
    if type(replayed) is not GameAnalysisExecutionResult:
        raise GameAnalysisExecutionError(
            "execution result byte validation requires a typed replay"
        )
    if raw != render_game_analysis_execution_result(replayed):
        raise GameAnalysisExecutionError(
            "execution result bytes differ from complete current-state replay"
        )
    return replayed


__all__ = [
    "DEFAULT_GAME_ANALYSIS_EXECUTION_PERMISSIONS",
    "GAME_ANALYSIS_EXECUTION_PERMISSIONS_VERSION",
    "GAME_ANALYSIS_EXECUTION_RESULT_VERSION",
    "GAME_ANALYSIS_EXECUTION_SPEC_VERSION",
    "GameAnalysisExecutionError",
    "GameAnalysisExecutionPermissions",
    "GameAnalysisExecutionResult",
    "GameAnalysisExecutionSpec",
    "MAX_GAME_ANALYSIS_EXECUTION_OUTPUT_BYTES",
    "build_game_analysis_execution_spec",
    "execute_game_analysis_workflow",
    "render_game_analysis_execution_result",
    "validate_game_analysis_execution_result_bytes",
]
