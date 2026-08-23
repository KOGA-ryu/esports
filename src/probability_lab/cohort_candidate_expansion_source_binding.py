"""Frozen-manifest, read-only orchestration for expansion source binding.

This wrapper may explicitly publish only the canonical binding-plan artifact.
It has no source-evidence or automation publisher: the core plan may audit
already frozen local stores, but the workflow neither collects evidence nor
turns an unresolved historical month into a live ``latest`` request.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Iterator, Mapping

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.candidate_expansion import (
    CandidateExpansionBounds,
    CandidateExpansionError,
    CandidateExpansionPlan,
    CandidateExpansionPolicy,
    DEFAULT_CANDIDATE_EXPANSION_POLICY,
)
from probability_lab.candidate_expansion_source_binding import (
    CandidateExpansionSourceBindingError,
    CandidateExpansionSourceBindingPlan,
    CandidateExpansionSourceBindingPolicy,
    CandidateExpansionSourceBindingResult,
    _build_candidate_expansion_source_binding_plan_from_validated_source,
    validate_candidate_expansion_source_binding_result,
    validate_candidate_expansion_source_binding_plan_file_receipt,
    write_candidate_expansion_source_binding_plan,
)
from probability_lab.candidate_inventory import GameCandidateInventory
from probability_lab.cohort import CohortManifest, load_cohort_manifest
from probability_lab.cohort_candidate_expansion import (
    _rebuild_cohort_candidate_expansion,
)
from probability_lab.domain import DomainValidationError


COHORT_CANDIDATE_EXPANSION_SOURCE_BINDING_WORKFLOW_VERSION = (
    "frozen-cohort-candidate-expansion-source-binding-v1"
)


class CohortCandidateExpansionSourceBindingError(DomainValidationError):
    """A public binding result cannot prove its retained replay."""


@dataclass(frozen=True, slots=True)
class CandidateExpansionSourceBindingFileReceipt:
    """Bytes/path receipt only; it carries no source-binding plan semantics."""

    path: Path
    status: str
    sha256: str
    byte_count: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.path, Path)
            or not self.path.is_absolute()
            or self.path != self.path.resolve(strict=False)
        ):
            raise CohortCandidateExpansionSourceBindingError(
                "binding file receipt path must be absolute and canonical"
            )
        if self.status not in {"not-requested", "verified-present"}:
            raise CohortCandidateExpansionSourceBindingError(
                "binding file receipt status is unsupported"
            )
        if not isinstance(self.sha256, str) or re.fullmatch(
            r"[0-9a-f]{64}", self.sha256
        ) is None:
            raise CohortCandidateExpansionSourceBindingError(
                "binding file receipt sha256 is malformed"
            )
        if (
            isinstance(self.byte_count, bool)
            or not isinstance(self.byte_count, int)
            or not 1 <= self.byte_count <= 4 * 1024 * 1024
        ):
            raise CohortCandidateExpansionSourceBindingError(
                "binding file receipt byte_count is invalid"
            )
        if self.status == "verified-present":
            try:
                validate_candidate_expansion_source_binding_plan_file_receipt(
                    self.path,
                    expected_sha256=self.sha256,
                    expected_byte_count=self.byte_count,
                )
            except CandidateExpansionSourceBindingError as exc:
                raise CohortCandidateExpansionSourceBindingError(
                    "verified-present requires a direct matching file"
                ) from exc

    @property
    def _unchecked_receipt_id(self) -> str:
        return semantic_id(
            "candidate-expansion-source-binding-file-receipt-v1",
            self._unchecked_to_mapping(),
        )

    @property
    def receipt_id(self) -> str:
        try:
            self.__post_init__()
        except CohortCandidateExpansionSourceBindingError:
            raise
        except Exception as exc:
            raise CohortCandidateExpansionSourceBindingError(
                "binding file receipt is structurally forged"
            ) from exc
        return self._unchecked_receipt_id

    def _unchecked_to_mapping(self) -> dict[str, object]:
        return {
            "byte_count": self.byte_count,
            "path": str(self.path),
            "sha256": self.sha256,
            "status": self.status,
        }

    def to_mapping(self) -> dict[str, object]:
        _ = self.receipt_id
        return self._unchecked_to_mapping()


@dataclass(frozen=True, slots=True)
class CohortCandidateExpansionSourceBindingResult:
    """Compact result; operator source paths remain only in private handles."""

    manifest_id: str
    inventory: GameCandidateInventory
    expansion_policy: CandidateExpansionPolicy
    expansion_plan: CandidateExpansionPlan
    binding_policy: CandidateExpansionSourceBindingPolicy
    binding_result: CandidateExpansionSourceBindingResult
    file_receipt: CandidateExpansionSourceBindingFileReceipt
    write_output: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.manifest_id, str) or re.fullmatch(
            r"chess-cohort-manifest-v1:[0-9a-f]{64}", self.manifest_id
        ) is None:
            raise CohortCandidateExpansionSourceBindingError("manifest_id is malformed")
        if not isinstance(self.inventory, GameCandidateInventory):
            raise CohortCandidateExpansionSourceBindingError("inventory must be typed")
        if not isinstance(self.expansion_policy, CandidateExpansionPolicy):
            raise CohortCandidateExpansionSourceBindingError("expansion policy must be typed")
        if not isinstance(self.expansion_plan, CandidateExpansionPlan):
            raise CohortCandidateExpansionSourceBindingError("expansion plan must be typed")
        if not isinstance(self.binding_policy, CandidateExpansionSourceBindingPolicy):
            raise CohortCandidateExpansionSourceBindingError("binding policy must be typed")
        if not isinstance(self.binding_result, CandidateExpansionSourceBindingResult):
            raise CohortCandidateExpansionSourceBindingError("binding result must be typed")
        if not isinstance(self.file_receipt, CandidateExpansionSourceBindingFileReceipt):
            raise CohortCandidateExpansionSourceBindingError(
                "binding file receipt must be typed"
            )
        self.binding_policy.__post_init__()
        self.file_receipt.__post_init__()
        if type(self.write_output) is not bool:
            raise CohortCandidateExpansionSourceBindingError("write_output must be boolean")
        try:
            validate_candidate_expansion_source_binding_result(self.binding_result)
        except (CandidateExpansionError, CandidateExpansionSourceBindingError) as exc:
            raise CohortCandidateExpansionSourceBindingError(
                "retained expansion/binding source replay failed"
            ) from exc
        if (
            self.inventory.manifest_id != self.manifest_id
            or self.expansion_plan.source_inventory is not self.inventory
            or self.expansion_plan.policy != self.expansion_policy
            or self.binding_result.plan.source_plan is not self.expansion_plan
            or self.binding_result.plan.policy != self.binding_policy
        ):
            raise CohortCandidateExpansionSourceBindingError(
                "manifest, inventory, plan, and binding identities disagree"
            )
        expected_status = "verified-present" if self.write_output else "not-requested"
        if self.file_receipt.status != expected_status:
            raise CohortCandidateExpansionSourceBindingError(
                "binding file receipt status disagrees with write permission"
            )
        plan = self.binding_result.plan
        expected_name = (
            "candidate-expansion-source-binding-plan-"
            f"{plan._unchecked_artifact_id.rsplit(':', 1)[1]}.json"
        )
        if self.file_receipt.path.name != expected_name:
            raise CohortCandidateExpansionSourceBindingError(
                "binding file receipt name disagrees with plan artifact"
            )
        # Complete binding-result validation above already replayed the source
        # expansion plan and private local-store audit.  From here onward use
        # only that validated DTO's canonical unchecked mapping so one public
        # emission performs exactly one expensive replay.
        raw = (canonical_json(plan._unchecked_to_mapping()) + "\n").encode("utf-8")
        if (
            self.file_receipt.sha256 != hashlib.sha256(raw).hexdigest()
            or self.file_receipt.byte_count != len(raw)
        ):
            raise CohortCandidateExpansionSourceBindingError(
                "binding file receipt digest/size disagree with canonical plan"
            )
        if self.write_output:
            try:
                published = validate_candidate_expansion_source_binding_plan_file_receipt(
                    self.file_receipt.path,
                    expected_sha256=self.file_receipt.sha256,
                    expected_byte_count=self.file_receipt.byte_count,
                    maximum=plan.policy.bounds.max_artifact_bytes,
                )
                if published != raw:
                    raise CandidateExpansionSourceBindingError(
                        "binding publication bytes differ from canonical replay"
                    )
            except CandidateExpansionSourceBindingError as exc:
                raise CohortCandidateExpansionSourceBindingError(
                    "binding publication is not the replayed canonical plan"
                ) from exc

    def _validate_public(self) -> None:
        try:
            self.__post_init__()
        except CohortCandidateExpansionSourceBindingError:
            raise
        except Exception as exc:
            raise CohortCandidateExpansionSourceBindingError(
                "source-binding result is structurally forged"
            ) from exc

    @property
    def _unchecked_mode(self) -> str:
        return "canonical-plan-publication" if self.write_output else "dry-run-read-only"

    @property
    def mode(self) -> str:
        self._validate_public()
        return self._unchecked_mode

    def _unchecked_to_mapping(self) -> dict[str, object]:
        plan = self.binding_result.plan
        return {
            "binding": {
                "artifact_id": plan._unchecked_artifact_id,
                "plan_id": plan._unchecked_plan_id,
                "policy_id": self.binding_policy.policy_id,
                "selected_unit_count": len(plan.units),
                "status_counts": {
                    status: sum(1 for item in plan.units if item.local_resolution_status == status)
                    for status in sorted({item.local_resolution_status for item in plan.units})
                },
            },
            "claim_boundary": {
                "acquisition_executed": False,
                "automation_executed": False,
                "exact_cohort_source_intent_emitted": False,
                "network_requests": 0,
                "source_store_writes": 0,
            },
            "inventory": {
                "inventory_id": self.inventory._unchecked_inventory_id,
                "retained_inventory_replay_validated": True,
            },
            "manifest_id": self.manifest_id,
            "mode": self._unchecked_mode,
            "output": {
                "file_receipt_id": self.file_receipt._unchecked_receipt_id,
                "write_requested": self.write_output,
                **self.file_receipt._unchecked_to_mapping(),
            },
            "source_trust": {
                "external_manifest_store_origin_authenticated": False,
                "external_origin_authentication_reason": (
                    "public-result-retains-no-authenticated-manifest-store-receipt"
                ),
                "retained_expansion_and_binding_replay_validated": True,
            },
            "workflow_version": COHORT_CANDIDATE_EXPANSION_SOURCE_BINDING_WORKFLOW_VERSION,
        }

    @property
    def _unchecked_result_id(self) -> str:
        return semantic_id(
            "cohort-candidate-expansion-source-binding-result-v1",
            self._unchecked_to_mapping(),
        )

    @property
    def result_id(self) -> str:
        self._validate_public()
        return self._unchecked_result_id

    def to_mapping(self) -> dict[str, object]:
        self._validate_public()
        return {
            "result_id": self._unchecked_result_id,
            **self._unchecked_to_mapping(),
        }


@dataclass(frozen=True, slots=True)
class _FreshCohortSourceBindingWitness:
    """Private one-use proof of a normally constructed, replayed result."""

    result: CohortCandidateExpansionSourceBindingResult
    binding_plan: CandidateExpansionSourceBindingPlan

    def __post_init__(self) -> None:
        if type(self.result) is not CohortCandidateExpansionSourceBindingResult:
            raise CohortCandidateExpansionSourceBindingError(
                "fresh source-binding witness result is not exact"
            )
        if (
            not isinstance(self.binding_plan, CandidateExpansionSourceBindingPlan)
            or self.binding_plan is not self.result.binding_result.plan
        ):
            raise CohortCandidateExpansionSourceBindingError(
                "fresh source-binding witness plan identity disagrees"
            )
        if (
            self.result.expansion_plan is not self.binding_plan.source_plan
            or self.result.binding_policy != self.binding_plan.policy
            or self.result.inventory is not self.result.expansion_plan.source_inventory
        ):
            raise CohortCandidateExpansionSourceBindingError(
                "fresh source-binding witness source identities disagree"
        )


@dataclass(frozen=True, slots=True)
class _FreshCohortSourceBindingPlanWitness:
    """Private one-use proof of a freshly rebuilt binding-plan component."""

    manifest: CohortManifest
    binding_plan: CandidateExpansionSourceBindingPlan

    def __post_init__(self) -> None:
        if type(self.manifest) is not CohortManifest:
            raise CohortCandidateExpansionSourceBindingError(
                "fresh binding-plan witness manifest is not exact"
            )
        if not isinstance(
            self.binding_plan,
            CandidateExpansionSourceBindingPlan,
        ):
            raise CohortCandidateExpansionSourceBindingError(
                "fresh binding-plan witness plan is not typed"
            )
        self.binding_plan.__post_init__()
        expansion = self.binding_plan.source_plan
        inventory = expansion.source_inventory
        if (
            inventory.manifest_id != self.manifest.manifest_id
            or expansion.source_inventory is not inventory
        ):
            raise CohortCandidateExpansionSourceBindingError(
                "fresh binding-plan witness source identities disagree"
            )


_FRESH_COHORT_SOURCE_BINDING_PLAN_CAPTURE: ContextVar[
    list[_FreshCohortSourceBindingPlanWitness] | None
] = ContextVar("fresh_cohort_source_binding_plan_capture", default=None)


@contextmanager
def _capture_built_cohort_candidate_expansion_source_binding_plan_witnesses() -> Iterator[
    list[_FreshCohortSourceBindingPlanWitness]
]:
    """Capture only binding plans rebuilt in one private lexical stack."""

    captured: list[_FreshCohortSourceBindingPlanWitness] = []
    token = _FRESH_COHORT_SOURCE_BINDING_PLAN_CAPTURE.set(captured)
    try:
        yield captured
    finally:
        _FRESH_COHORT_SOURCE_BINDING_PLAN_CAPTURE.reset(token)


def _record_fresh_cohort_source_binding_plan(
    manifest: CohortManifest,
    binding_plan: CandidateExpansionSourceBindingPlan,
) -> None:
    captured = _FRESH_COHORT_SOURCE_BINDING_PLAN_CAPTURE.get()
    if captured is not None:
        captured.append(
            _FreshCohortSourceBindingPlanWitness(
                manifest=manifest,
                binding_plan=binding_plan,
            )
        )


def _consume_fresh_cohort_source_binding_plan(
    manifest: CohortManifest,
    binding_plan: CandidateExpansionSourceBindingPlan,
) -> CandidateExpansionSourceBindingPlan | None:
    """Consume one exact component witness or require public plan replay."""

    captured = _FRESH_COHORT_SOURCE_BINDING_PLAN_CAPTURE.get()
    if captured is None or not all(
        isinstance(item, _FreshCohortSourceBindingPlanWitness)
        for item in captured
    ):
        return None
    try:
        matching = tuple(
            (index, witness)
            for index, witness in enumerate(captured)
            if witness.manifest is manifest
            and witness.binding_plan is binding_plan
        )
    except AttributeError:
        return None
    if len(matching) > 1:
        raise CohortCandidateExpansionSourceBindingError(
            "fresh binding plan emitted multiple lexical witnesses"
        )
    if not matching:
        return None
    index, witness = matching[0]
    del captured[index]
    try:
        witness.__post_init__()
    except (
        AttributeError,
        CandidateExpansionSourceBindingError,
        CohortCandidateExpansionSourceBindingError,
        TypeError,
        ValueError,
    ):
        return None
    return witness.binding_plan


_FRESH_COHORT_SOURCE_BINDING_CAPTURE: ContextVar[
    list[_FreshCohortSourceBindingWitness] | None
] = ContextVar("fresh_cohort_source_binding_capture", default=None)


@contextmanager
def _capture_built_cohort_candidate_expansion_source_binding_witnesses() -> Iterator[
    list[_FreshCohortSourceBindingWitness]
]:
    """Capture only results built inside one private lexical call stack."""

    captured: list[_FreshCohortSourceBindingWitness] = []
    token = _FRESH_COHORT_SOURCE_BINDING_CAPTURE.set(captured)
    try:
        yield captured
    finally:
        _FRESH_COHORT_SOURCE_BINDING_CAPTURE.reset(token)


def _record_fresh_cohort_source_binding(
    result: CohortCandidateExpansionSourceBindingResult,
) -> None:
    captured = _FRESH_COHORT_SOURCE_BINDING_CAPTURE.get()
    if captured is None:
        return
    plan = result.binding_result.plan
    captured.append(
        _FreshCohortSourceBindingWitness(
            result=result,
            binding_plan=plan,
        )
    )


def _consume_fresh_cohort_source_binding(
    result: CohortCandidateExpansionSourceBindingResult,
) -> CandidateExpansionSourceBindingPlan | None:
    """Consume one exact witness or require the caller to use public replay."""

    captured = _FRESH_COHORT_SOURCE_BINDING_CAPTURE.get()
    if captured is None or not all(
        isinstance(item, _FreshCohortSourceBindingWitness) for item in captured
    ):
        return None
    try:
        matching = tuple(
            (index, witness)
            for index, witness in enumerate(captured)
            if witness.result is result
        )
    except AttributeError:
        return None
    if len(matching) > 1:
        raise CohortCandidateExpansionSourceBindingError(
            "fresh source-binding result emitted multiple lexical witnesses"
        )
    if not matching:
        return None
    index, witness = matching[0]
    del captured[index]
    try:
        witness.__post_init__()
    except (
        AttributeError,
        CohortCandidateExpansionSourceBindingError,
        CandidateExpansionSourceBindingError,
        TypeError,
        ValueError,
    ):
        return None
    return witness.binding_plan


def _planned_receipt(
    path: Path,
    raw: bytes,
) -> CandidateExpansionSourceBindingFileReceipt:
    return CandidateExpansionSourceBindingFileReceipt(
        path=path,
        status="not-requested",
        sha256=hashlib.sha256(raw).hexdigest(),
        byte_count=len(raw),
    )


def _completed_receipt(
    outcome: object,
) -> CandidateExpansionSourceBindingFileReceipt:
    """Downgrade an immediate writer branch to a verifiable file presence claim."""

    try:
        return CandidateExpansionSourceBindingFileReceipt(
            path=outcome.path,
            status="verified-present",
            sha256=outcome.sha256,
            byte_count=outcome.byte_count,
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise CohortCandidateExpansionSourceBindingError(
            "binding writer outcome is structurally invalid"
        ) from exc


def _build_cohort_candidate_expansion_source_binding_plan(
    manifest: CohortManifest,
    *,
    expansion_policy: CandidateExpansionPolicy = DEFAULT_CANDIDATE_EXPANSION_POLICY,
    expansion_bounds: CandidateExpansionBounds = CandidateExpansionBounds(),
    binding_policy: CandidateExpansionSourceBindingPolicy = CandidateExpansionSourceBindingPolicy(),
    operator_store_bindings: Mapping[str, Path] | None = None,
) -> CandidateExpansionSourceBindingPlan:
    """Rebuild one private binding component without a public result replay."""

    if not isinstance(manifest, CohortManifest):
        raise CohortCandidateExpansionSourceBindingError(
            "manifest must be CohortManifest"
        )
    try:
        _inventory, expansion_plan = _rebuild_cohort_candidate_expansion(
            manifest,
            policy=expansion_policy,
            bounds=expansion_bounds,
        )
        binding_plan = (
            _build_candidate_expansion_source_binding_plan_from_validated_source(
                expansion_plan,
                policy=binding_policy,
                operator_store_bindings=operator_store_bindings,
            )
        )
    except (
        CandidateExpansionError,
        CandidateExpansionSourceBindingError,
        DomainValidationError,
    ) as exc:
        raise CohortCandidateExpansionSourceBindingError(
            "manifest-replayed expansion source-binding failed"
        ) from exc
    _record_fresh_cohort_source_binding_plan(manifest, binding_plan)
    return binding_plan


def build_cohort_candidate_expansion_source_binding(
    manifest: CohortManifest,
    *,
    expansion_policy: CandidateExpansionPolicy = DEFAULT_CANDIDATE_EXPANSION_POLICY,
    expansion_bounds: CandidateExpansionBounds = CandidateExpansionBounds(),
    binding_policy: CandidateExpansionSourceBindingPolicy = CandidateExpansionSourceBindingPolicy(),
    operator_store_bindings: Mapping[str, Path] | None = None,
    write_output: bool = False,
) -> CohortCandidateExpansionSourceBindingResult:
    """Replay manifest evidence, then perform only local read-only binding audit."""

    if not isinstance(manifest, CohortManifest):
        raise CohortCandidateExpansionSourceBindingError("manifest must be CohortManifest")
    if type(write_output) is not bool:
        raise CohortCandidateExpansionSourceBindingError("write_output must be boolean")
    binding_plan = _build_cohort_candidate_expansion_source_binding_plan(
        manifest,
        expansion_policy=expansion_policy,
        expansion_bounds=expansion_bounds,
        binding_policy=binding_policy,
        operator_store_bindings=operator_store_bindings,
    )
    expansion_plan = binding_plan.source_plan
    inventory = expansion_plan.source_inventory
    binding = CandidateExpansionSourceBindingResult(binding_plan)
    binding_mapping = binding.plan._unchecked_to_mapping()
    raw = (canonical_json(binding_mapping) + "\n").encode("utf-8")
    artifact_id = binding_mapping["artifact_id"]
    if not isinstance(artifact_id, str):
        raise CohortCandidateExpansionSourceBindingError(
            "built binding-plan identity is malformed"
        )
    digest = artifact_id.rsplit(":", 1)[1]
    output_path = manifest.output_directory / (
        f"candidate-expansion-source-binding-plan-{digest}.json"
    )
    receipt = _planned_receipt(output_path, raw)
    if write_output:
        receipt = _completed_receipt(
            write_candidate_expansion_source_binding_plan(output_path, binding.plan)
        )
    result = CohortCandidateExpansionSourceBindingResult(
        manifest_id=manifest.manifest_id,
        inventory=inventory,
        expansion_policy=expansion_policy,
        expansion_plan=expansion_plan,
        binding_policy=binding_policy,
        binding_result=binding,
        file_receipt=receipt,
        write_output=write_output,
    )
    _record_fresh_cohort_source_binding(result)
    return result


def build_cohort_candidate_expansion_source_binding_from_file(
    manifest_path: Path,
    **kwargs: object,
) -> CohortCandidateExpansionSourceBindingResult:
    return build_cohort_candidate_expansion_source_binding(
        load_cohort_manifest(manifest_path), **kwargs
    )
