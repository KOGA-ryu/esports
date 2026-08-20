"""One-invocation orchestration for frozen-source cohort analysis."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import stat
from typing import Callable, Mapping

from probability_lab.canonical import semantic_id
from probability_lab.cohort import (
    CohortAnalysis,
    CohortEngine,
    CohortExecutionPermissions,
    CohortExecutionResult,
    CohortPlan,
    MAX_COHORT_PLAYERS,
    build_cohort_manifest_from_resolved_sources,
    build_cohort_plan,
    execute_cohort,
    load_cohort_manifest,
    parse_cohort_analysis,
    parse_cohort_engine,
    write_cohort_manifest,
)
from probability_lab.cohort_resolution import (
    CohortSourceIntent,
    CohortSourceResolutionResult,
    CollectorFactory,
    parse_cohort_source_intent,
    resolve_cohort_sources,
)
from probability_lab.domain import DomainValidationError
from probability_lab.move_vocabulary import DEFAULT_MOVE_VOCABULARY
from probability_lab.opening_classification import (
    BUNDLED_LICHESS_OPENING_CORPUS_ID,
    load_bundled_lichess_openings,
)


COHORT_AUTOMATION_SPEC_VERSION = "chess-cohort-automation-spec-v1"
MAX_COHORT_AUTOMATION_SPEC_BYTES = 1024 * 1024


class CohortAutomationError(DomainValidationError):
    """A cohort automation spec or phase transition is invalid."""


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    value: dict[str, object] = {}
    for key, member in pairs:
        if key in value:
            raise CohortAutomationError(f"duplicate JSON key is forbidden: {key}")
        value[key] = member
    return value


def _reject_constant(value: str) -> object:
    raise CohortAutomationError(f"non-finite JSON value is forbidden: {value}")


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise CohortAutomationError("non-finite JSON number is forbidden")
    return parsed


def _exact_mapping(
    value: object, keys: frozenset[str], field_name: str
) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or set(value) != keys:
        raise CohortAutomationError(
            f"{field_name} must contain exactly {sorted(keys)}"
        )
    return value


def _text(value: object, field_name: str, *, maximum: int = 4096) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise CohortAutomationError(f"{field_name} must be canonical text")
    if len(value.encode("utf-8")) > maximum:
        raise CohortAutomationError(f"{field_name} exceeds its byte bound")
    return value


def _path(value: object, field_name: str) -> Path:
    text = _text(value, field_name, maximum=16 * 1024)
    path = Path(text)
    if not path.is_absolute() or Path(os.path.normpath(text)) != path:
        raise CohortAutomationError(f"{field_name} must be a normalized absolute path")
    try:
        leaf_metadata = os.lstat(path)
    except FileNotFoundError:
        leaf_metadata = None
    except OSError as exc:
        raise CohortAutomationError(f"{field_name} cannot be inspected") from exc
    if leaf_metadata is not None and stat.S_ISLNK(leaf_metadata.st_mode):
        raise CohortAutomationError(f"{field_name} must be direct")
    current = path.parent
    while True:
        try:
            metadata = os.lstat(current)
        except FileNotFoundError:
            pass
        except OSError as exc:
            raise CohortAutomationError(
                f"{field_name} parent cannot be inspected"
            ) from exc
        else:
            if stat.S_ISLNK(metadata.st_mode):
                if current.parent != Path(current.anchor):
                    raise CohortAutomationError(
                        f"{field_name} has a symlink parent"
                    )
            elif not stat.S_ISDIR(metadata.st_mode):
                raise CohortAutomationError(
                    f"{field_name} has a non-directory parent"
                )
        if current.parent == current:
            break
        current = current.parent
    try:
        return path.resolve(strict=False)
    except OSError as exc:
        raise CohortAutomationError(f"{field_name} cannot be canonicalized") from exc


@dataclass(frozen=True, slots=True)
class CohortAutomationSpec:
    cohort_key: str
    source_intent: CohortSourceIntent
    resolved_sources_path: Path
    frozen_manifest_path: Path
    output_directory: Path
    engine: CohortEngine
    analysis: CohortAnalysis
    contract_version: str = COHORT_AUTOMATION_SPEC_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != COHORT_AUTOMATION_SPEC_VERSION:
            raise CohortAutomationError("automation spec version is unsupported")
        _text(self.cohort_key, "cohort_key", maximum=128)
        if re.fullmatch(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", self.cohort_key) is None:
            raise CohortAutomationError(
                "cohort_key must be a canonical lowercase token"
            )
        if not isinstance(self.source_intent, CohortSourceIntent):
            raise CohortAutomationError("source_intent is invalid")
        if len(self.source_intent.players) > MAX_COHORT_PLAYERS:
            raise CohortAutomationError("automation player count exceeds analysis bound")
        if len(
            {item.store_locator for item in self.source_intent.players}
        ) != len(self.source_intent.players):
            raise CohortAutomationError("automation player stores must be unique")
        for value, name in (
            (self.resolved_sources_path, "resolved_sources_path"),
            (self.frozen_manifest_path, "frozen_manifest_path"),
            (self.output_directory, "output_directory"),
        ):
            if not isinstance(value, Path) or not value.is_absolute():
                raise CohortAutomationError(f"{name} must be absolute")
            if value != value.resolve(strict=False):
                raise CohortAutomationError(f"{name} must be canonical")
        if self.resolved_sources_path == self.frozen_manifest_path:
            raise CohortAutomationError("resolved sources and analysis manifest paths differ")
        if not isinstance(self.engine, CohortEngine) or not isinstance(
            self.analysis, CohortAnalysis
        ):
            raise CohortAutomationError("engine or analysis configuration is invalid")

    @property
    def spec_id(self) -> str:
        return semantic_id(COHORT_AUTOMATION_SPEC_VERSION, self.identity_payload())

    def identity_payload(self) -> dict[str, object]:
        return {
            "analysis": self.analysis.identity_payload(),
            "cohort_key": self.cohort_key,
            "contract_version": self.contract_version,
            "engine": self.engine.identity_payload(),
            "frozen_manifest_path": str(self.frozen_manifest_path),
            "output_directory": str(self.output_directory),
            "resolved_sources_path": str(self.resolved_sources_path),
            "source_intent": self.source_intent.to_mapping(),
        }


def parse_cohort_automation_spec(value: object) -> CohortAutomationSpec:
    root = _exact_mapping(
        value,
        frozenset(
            {
                "analysis",
                "cohort_key",
                "contract_version",
                "engine",
                "frozen_manifest_path",
                "output_directory",
                "resolved_sources_path",
                "source_intent",
            }
        ),
        "cohort automation spec",
    )
    return CohortAutomationSpec(
        cohort_key=_text(root["cohort_key"], "cohort_key", maximum=128),
        source_intent=parse_cohort_source_intent(root["source_intent"]),
        resolved_sources_path=_path(
            root["resolved_sources_path"], "resolved_sources_path"
        ),
        frozen_manifest_path=_path(
            root["frozen_manifest_path"], "frozen_manifest_path"
        ),
        output_directory=_path(root["output_directory"], "output_directory"),
        engine=parse_cohort_engine(root["engine"]),
        analysis=parse_cohort_analysis(root["analysis"]),
        contract_version=_text(root["contract_version"], "contract_version"),
    )


def load_cohort_automation_spec(path: Path) -> CohortAutomationSpec:
    if not isinstance(path, Path) or not path.is_absolute():
        raise CohortAutomationError("automation spec path must be absolute")
    current = path.parent
    while True:
        try:
            parent_metadata = os.lstat(current)
        except OSError as exc:
            raise CohortAutomationError(
                "automation spec parent cannot be inspected directly"
            ) from exc
        if stat.S_ISLNK(parent_metadata.st_mode):
            if current.parent != Path(current.anchor):
                raise CohortAutomationError(
                    "automation spec path has a symlink parent"
                )
        elif not stat.S_ISDIR(parent_metadata.st_mode):
            raise CohortAutomationError(
                "automation spec path has a non-directory parent"
            )
        if current.parent == current:
            break
        current = current.parent
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise CohortAutomationError("automation spec cannot be opened directly") from exc
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise CohortAutomationError("automation spec must be a regular file")
        if not 1 <= metadata.st_size <= MAX_COHORT_AUTOMATION_SPEC_BYTES:
            raise CohortAutomationError("automation spec size is outside its bound")
        chunks: list[bytes] = []
        remaining = MAX_COHORT_AUTOMATION_SPEC_BYTES + 1
        while remaining:
            chunk = os.read(descriptor, min(64 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        body = b"".join(chunks)
        final_metadata = os.fstat(descriptor)
        if (
            len(body) != metadata.st_size
            or final_metadata.st_size != metadata.st_size
            or final_metadata.st_mtime_ns != metadata.st_mtime_ns
        ):
            raise CohortAutomationError("automation spec changed while being read")
    finally:
        os.close(descriptor)
    try:
        payload = json.loads(
            body.decode("utf-8", errors="strict"),
            object_pairs_hook=_strict_object,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        if isinstance(exc, CohortAutomationError):
            raise
        raise CohortAutomationError("automation spec is not strict UTF-8 JSON") from exc
    return parse_cohort_automation_spec(payload)


@dataclass(frozen=True, slots=True)
class CohortAutomationPermissions:
    allow_source_writes: bool = False
    allow_network: bool = False
    allow_engine_writes: bool = False
    allow_derived_writes: bool = False
    allow_output_writes: bool = False
    allow_profile_writes: bool = False

    def __post_init__(self) -> None:
        if any(
            type(value) is not bool
            for value in (
                self.allow_source_writes,
                self.allow_network,
                self.allow_engine_writes,
                self.allow_derived_writes,
                self.allow_output_writes,
                self.allow_profile_writes,
            )
        ):
            raise CohortAutomationError("automation permissions must be booleans")
        if self.allow_network and not self.allow_source_writes:
            raise CohortAutomationError("network permission requires source-write permission")

    def execution_permissions(self) -> CohortExecutionPermissions:
        return CohortExecutionPermissions(
            allow_engine_writes=self.allow_engine_writes,
            allow_derived_writes=self.allow_derived_writes,
            allow_output_writes=self.allow_output_writes,
            allow_profile_writes=self.allow_profile_writes,
        )


@dataclass(frozen=True, slots=True)
class CohortAutomationResult:
    spec_id: str
    phase: str
    source_resolution: CohortSourceResolutionResult
    manifest_id: str | None
    manifest_path: Path
    plan: CohortPlan | None
    execution: CohortExecutionResult | None
    reason_code: str | None

    def to_mapping(self) -> dict[str, object]:
        return {
            "execution": self.execution.to_mapping() if self.execution else None,
            "manifest_id": self.manifest_id,
            "manifest_path": str(self.manifest_path),
            "phase": self.phase,
            "plan": self.plan.to_mapping() if self.plan else None,
            "reason_code": self.reason_code,
            "source_resolution": self.source_resolution.to_mapping(),
            "spec_id": self.spec_id,
        }


def _preflight_local_contract(
    spec: CohortAutomationSpec,
    permissions: CohortAutomationPermissions,
) -> None:
    if not any(
        (
            permissions.allow_source_writes,
            permissions.allow_engine_writes,
            permissions.allow_derived_writes,
            permissions.allow_output_writes,
            permissions.allow_profile_writes,
        )
    ):
        return
    try:
        opening_corpus_id = _verified_bundled_opening_corpus_id()
    except Exception as exc:
        raise CohortAutomationError(
            "bundled opening corpus cannot be verified"
        ) from exc
    if spec.analysis.opening_corpus_id != opening_corpus_id:
        raise CohortAutomationError(
            "opening corpus differs from the automation runtime"
        )
    if spec.analysis.move_vocabulary_id != DEFAULT_MOVE_VOCABULARY.vocabulary_id:
        raise CohortAutomationError(
            "move vocabulary differs from the automation runtime"
        )
    if permissions.allow_source_writes:
        current = spec.frozen_manifest_path.parent
        while True:
            try:
                metadata = os.lstat(current)
            except OSError as exc:
                raise CohortAutomationError(
                    "analysis manifest parent is unavailable before source resolution"
                ) from exc
            if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
                raise CohortAutomationError(
                    "analysis manifest has a symlink or non-directory parent"
                )
            if current.parent == current:
                break
            current = current.parent
        try:
            manifest_metadata = os.lstat(spec.frozen_manifest_path)
        except FileNotFoundError:
            manifest_metadata = None
        except OSError as exc:
            raise CohortAutomationError(
                "analysis manifest path cannot be inspected"
            ) from exc
        if manifest_metadata is not None and (
            stat.S_ISLNK(manifest_metadata.st_mode)
            or not stat.S_ISREG(manifest_metadata.st_mode)
        ):
            raise CohortAutomationError(
                "analysis manifest must be a direct regular file"
            )
    if not (
        permissions.allow_output_writes or permissions.allow_profile_writes
    ):
        return
    current = spec.output_directory
    while True:
        try:
            metadata = os.lstat(current)
        except OSError as exc:
            raise CohortAutomationError(
                "output directory is unavailable before source resolution"
            ) from exc
        if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
            raise CohortAutomationError(
                "output directory has a symlink or non-directory component"
            )
        if current.parent == current:
            break
        current = current.parent


@lru_cache(maxsize=1)
def _verified_bundled_opening_corpus_id() -> str:
    corpus_id = load_bundled_lichess_openings().corpus_id
    if corpus_id != BUNDLED_LICHESS_OPENING_CORPUS_ID:
        raise CohortAutomationError("bundled opening corpus identity is inconsistent")
    return corpus_id


def automate_chess_cohort(
    spec: CohortAutomationSpec,
    *,
    permissions: CohortAutomationPermissions = CohortAutomationPermissions(),
    collector_factory: CollectorFactory | None = None,
    engine_factory: object | None = None,
    clock: Callable[..., object] | None = None,
) -> CohortAutomationResult:
    """Advance as far as explicit permissions allow, then return exact status."""

    _preflight_local_contract(spec, permissions)
    source_preflight = resolve_cohort_sources(
        spec.source_intent, spec.resolved_sources_path, live=False
    )
    if (
        permissions.allow_source_writes
        and not permissions.allow_network
        and source_preflight.plan.requires_network
    ):
        return CohortAutomationResult(
            spec_id=spec.spec_id,
            phase="blocked",
            source_resolution=source_preflight,
            manifest_id=None,
            manifest_path=spec.frozen_manifest_path,
            plan=None,
            execution=None,
            reason_code="network_permission_required",
        )
    source_result = resolve_cohort_sources(
        spec.source_intent,
        spec.resolved_sources_path,
        live=permissions.allow_source_writes,
        collector_factory=(collector_factory if permissions.allow_network else None),
    )
    if source_result.resolved_sources is None:
        return CohortAutomationResult(
            spec_id=spec.spec_id,
            phase="source_resolution_required",
            source_resolution=source_result,
            manifest_id=None,
            manifest_path=spec.frozen_manifest_path,
            plan=None,
            execution=None,
            reason_code="source_manifest_write_permission_required",
        )
    manifest = build_cohort_manifest_from_resolved_sources(
        source_result.resolved_sources,
        cohort_key=spec.cohort_key,
        output_directory=spec.output_directory,
        engine=spec.engine,
        analysis=spec.analysis,
    )
    plan = build_cohort_plan(manifest)
    if spec.frozen_manifest_path.exists():
        frozen = load_cohort_manifest(spec.frozen_manifest_path)
        if frozen != manifest:
            raise CohortAutomationError("existing frozen analysis manifest conflicts")
    elif permissions.allow_source_writes:
        write_cohort_manifest(spec.frozen_manifest_path, manifest)
    else:
        return CohortAutomationResult(
            spec_id=spec.spec_id,
            phase="manifest_freeze_required",
            source_resolution=source_result,
            manifest_id=manifest.manifest_id,
            manifest_path=spec.frozen_manifest_path,
            plan=plan,
            execution=None,
            reason_code="analysis_manifest_write_permission_required",
        )
    execute_kwargs: dict[str, object] = {
        "frozen_manifest_path": spec.frozen_manifest_path,
        "permissions": permissions.execution_permissions(),
    }
    if engine_factory is not None:
        execute_kwargs["engine_factory"] = engine_factory
    if clock is not None:
        execute_kwargs["clock"] = clock
    execution = execute_cohort(manifest, **execute_kwargs)  # type: ignore[arg-type]
    return CohortAutomationResult(
        spec_id=spec.spec_id,
        phase=(
            "complete"
            if execution.final_report_id is not None
            else "analysis_progress"
        ),
        source_resolution=source_result,
        manifest_id=manifest.manifest_id,
        manifest_path=spec.frozen_manifest_path,
        plan=plan,
        execution=execution,
        reason_code=(
            None
            if execution.final_report_id is not None
            else "additional_execution_permissions_or_evidence_required"
        ),
    )


__all__ = [
    "COHORT_AUTOMATION_SPEC_VERSION",
    "CohortAutomationError",
    "CohortAutomationPermissions",
    "CohortAutomationResult",
    "CohortAutomationSpec",
    "automate_chess_cohort",
    "load_cohort_automation_spec",
    "parse_cohort_automation_spec",
]
