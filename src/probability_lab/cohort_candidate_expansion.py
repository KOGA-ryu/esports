"""Frozen-manifest orchestration for the outcome-blind expansion planner."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.candidate_expansion import (
    CandidateExpansionBounds,
    CandidateExpansionError,
    CandidateExpansionPlan,
    CandidateExpansionPolicy,
    DEFAULT_CANDIDATE_EXPANSION_POLICY,
    _ExpansionPlanWriteOutcome,
    _build_candidate_expansion_plan_from_validated_inventory,
    build_candidate_expansion_plan,
    load_candidate_expansion_policy,
    validate_candidate_expansion_plan,
    validate_candidate_expansion_plan_bytes,
    validate_expansion_plan_file_receipt,
    write_candidate_expansion_plan,
)
from probability_lab.candidate_inventory import (
    GameCandidateInventory,
    _capture_built_inventory_witnesses,
)
from probability_lab.cohort import CohortManifest, load_cohort_manifest
from probability_lab.cohort_candidate_inventory import (
    _rebuild_cohort_game_candidate_inventory,
)
from probability_lab.domain import DomainValidationError


COHORT_CANDIDATE_EXPANSION_WORKFLOW_VERSION = (
    "frozen-cohort-candidate-expansion-plan-v1"
)


class CohortCandidateExpansionError(DomainValidationError):
    """A frozen cohort cannot produce one exact expansion plan."""


@dataclass(frozen=True, slots=True)
class CandidateExpansionFileReceipt:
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
            raise CohortCandidateExpansionError(
                "expansion file receipt path must be absolute and canonical"
            )
        if self.status not in {"not-requested", "verified-present"}:
            raise CohortCandidateExpansionError(
                "expansion file receipt status is unsupported"
            )
        if not isinstance(self.sha256, str) or re.fullmatch(
            r"[0-9a-f]{64}", self.sha256
        ) is None:
            raise CohortCandidateExpansionError(
                "expansion file receipt sha256 is malformed"
            )
        if (
            isinstance(self.byte_count, bool)
            or not isinstance(self.byte_count, int)
            or not 1 <= self.byte_count <= 64 * 1024 * 1024
        ):
            raise CohortCandidateExpansionError(
                "expansion file receipt byte_count is invalid"
            )
        if self.status == "verified-present":
            try:
                validate_expansion_plan_file_receipt(
                    self.path,
                    expected_sha256=self.sha256,
                    expected_byte_count=self.byte_count,
                )
            except CandidateExpansionError as exc:
                raise CohortCandidateExpansionError(
                    "verified-present requires a direct matching file"
                ) from exc

    @property
    def _unchecked_receipt_id(self) -> str:
        return semantic_id(
            "candidate-expansion-file-receipt-v1",
            self._unchecked_to_mapping(),
        )

    @property
    def receipt_id(self) -> str:
        try:
            self.__post_init__()
        except CohortCandidateExpansionError:
            raise
        except Exception as exc:
            raise CohortCandidateExpansionError(
                "expansion file receipt is structurally forged"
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
class CohortCandidateExpansionResult:
    manifest_id: str
    inventory: GameCandidateInventory
    policy: CandidateExpansionPolicy
    plan: CandidateExpansionPlan
    file_receipt: CandidateExpansionFileReceipt
    write_output: bool

    def __post_init__(self) -> None:
        if not isinstance(self.manifest_id, str) or re.fullmatch(
            r"chess-cohort-manifest-v1:[0-9a-f]{64}", self.manifest_id
        ) is None:
            raise CohortCandidateExpansionError("result manifest_id is malformed")
        if not isinstance(self.inventory, GameCandidateInventory):
            raise CohortCandidateExpansionError("result inventory must be typed")
        if not isinstance(self.policy, CandidateExpansionPolicy):
            raise CohortCandidateExpansionError("result policy must be typed")
        if not isinstance(self.plan, CandidateExpansionPlan):
            raise CohortCandidateExpansionError("result plan must be typed")
        if not isinstance(self.file_receipt, CandidateExpansionFileReceipt):
            raise CohortCandidateExpansionError("result file receipt must be typed")
        self.policy.__post_init__()
        self.file_receipt.__post_init__()
        if type(self.write_output) is not bool:
            raise CohortCandidateExpansionError("result write_output must be boolean")
        try:
            validate_candidate_expansion_plan(self.plan)
        except CandidateExpansionError as exc:
            raise CohortCandidateExpansionError(
                "result plan failed complete inventory replay"
            ) from exc
        if (
            self.inventory.manifest_id != self.manifest_id
            or self.plan.source_inventory is not self.inventory
            or self.plan.policy != self.policy
        ):
            raise CohortCandidateExpansionError(
                "result manifest/inventory/policy/plan binding disagrees"
            )
        expected_status = "verified-present" if self.write_output else "not-requested"
        if self.file_receipt.status != expected_status:
            raise CohortCandidateExpansionError(
                "result file receipt status disagrees with write permission"
            )
        plan_mapping = self.plan._unchecked_to_mapping()
        artifact_id = plan_mapping["artifact_id"]
        if not isinstance(artifact_id, str):
            raise CohortCandidateExpansionError("result plan identity is malformed")
        expected_name = (
            f"candidate-expansion-plan-{artifact_id.rsplit(':', 1)[1]}.json"
        )
        if self.file_receipt.path.name != expected_name:
            raise CohortCandidateExpansionError(
                "result file receipt name disagrees with plan artifact"
            )
        raw = (canonical_json(plan_mapping) + "\n").encode("utf-8")
        if (
            self.file_receipt.sha256 != hashlib.sha256(raw).hexdigest()
            or self.file_receipt.byte_count != len(raw)
        ):
            raise CohortCandidateExpansionError(
                "result file receipt digest/size disagree with canonical plan"
            )
        if self.write_output:
            try:
                published = validate_expansion_plan_file_receipt(
                    self.file_receipt.path,
                    expected_sha256=self.file_receipt.sha256,
                    expected_byte_count=self.file_receipt.byte_count,
                    maximum=self.plan.bounds.max_artifact_bytes,
                )
                validate_candidate_expansion_plan_bytes(
                    published,
                    replayed=self.plan,
                )
            except CandidateExpansionError as exc:
                raise CohortCandidateExpansionError(
                    "result publication is not the replayed canonical plan"
                ) from exc

    def _validate_public(self) -> None:
        try:
            self.__post_init__()
        except CohortCandidateExpansionError:
            raise
        except Exception as exc:
            raise CohortCandidateExpansionError(
                "candidate expansion result is structurally forged"
            ) from exc

    @property
    def _unchecked_mode(self) -> str:
        return "canonical-plan-publication" if self.write_output else "dry-run-read-only"

    @property
    def mode(self) -> str:
        self._validate_public()
        return self._unchecked_mode

    def _unchecked_to_mapping(self) -> dict[str, object]:
        selected = tuple(
            item for item in self.plan.ranked_units if item.selection_status == "selected"
        )
        return {
            "inventory": {
                "declared_inventory_id": self.inventory._unchecked_inventory_id,
                "retained_inventory_replay_validated": True,
            },
            "manifest_id": self.manifest_id,
            "mode": self._unchecked_mode,
            "output": {
                "file_receipt_id": self.file_receipt._unchecked_receipt_id,
                "write_requested": self.write_output,
                **self.file_receipt._unchecked_to_mapping(),
            },
            "permissions": {
                "acquisition_executed": False,
                "database_writes": False,
                "engine_process_started": False,
                "fit_performed": False,
                "holdout_consumption_status": "unverifiable-partition-not-bound",
                "network_requests": 0,
                "output_write_permission": self.write_output,
                "scoring_performed": False,
                "training_rows_constructed": False,
            },
            "plan": {
                "artifact_id": self.plan._unchecked_artifact_id,
                "coverage_before": self.plan.coverage_before.to_mapping(),
                "coverage_known_after_selected": (
                    self.plan.coverage_known_after_selected.to_mapping()
                ),
                "known_overlap_counterfactual_after_selected": (
                    self.plan.known_overlap_counterfactual_after_selected.to_mapping()
                ),
                "plan_id": self.plan._unchecked_plan_id,
                "policy_id": self.policy.policy_id,
                "ranked_unit_count": len(self.plan.ranked_units),
                "selected_units": [
                    {
                        "known_reciprocal_overlap_opportunity_count": len(
                            item.known_reciprocal_overlap_opportunity_source_game_ids
                        ),
                        "month": item.month,
                        "player_id": item.player_id,
                        "rank": item.rank,
                        "unit_id": item.unit_id,
                    }
                    for item in selected
                ],
                "split_readiness": self.plan.split_readiness.to_mapping(),
            },
            "source_trust": {
                "declared_manifest_id": self.manifest_id,
                "external_manifest_store_origin_authenticated": False,
                "external_origin_authentication_reason": (
                    "public-result-retains-no-authenticated-manifest-store-receipt"
                ),
                "retained_inventory_and_plan_replay_validated": True,
            },
            "workflow_version": COHORT_CANDIDATE_EXPANSION_WORKFLOW_VERSION,
        }

    @property
    def result_id(self) -> str:
        self._validate_public()
        return semantic_id(
            "cohort-candidate-expansion-result-v1",
            self._unchecked_to_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        self._validate_public()
        return self._unchecked_to_mapping()


def _planned_receipt(path: Path, raw: bytes) -> CandidateExpansionFileReceipt:
    return CandidateExpansionFileReceipt(
        path=path,
        status="not-requested",
        sha256=hashlib.sha256(raw).hexdigest(),
        byte_count=len(raw),
    )


def _completed_receipt(
    outcome: _ExpansionPlanWriteOutcome,
) -> CandidateExpansionFileReceipt:
    return CandidateExpansionFileReceipt(
        path=outcome.path,
        status="verified-present",
        sha256=outcome.sha256,
        byte_count=outcome.byte_count,
    )


def _rebuild_cohort_candidate_expansion(
    manifest: CohortManifest,
    *,
    policy: CandidateExpansionPolicy,
    bounds: CandidateExpansionBounds,
) -> tuple[GameCandidateInventory, CandidateExpansionPlan]:
    """Build inventory and plan while consuming only same-call source work.

    The cohort inventory builder already completes the expensive manifest/store
    replay.  Its lexical witness authorizes exactly this private downstream
    derivation.  A test double or any other builder that emits no exact witness
    falls back to the public complete inventory replay.
    """

    with _capture_built_inventory_witnesses() as captured:
        inventory = _rebuild_cohort_game_candidate_inventory(manifest)
    matching = tuple(item for item in captured if item.inventory is inventory)
    if len(matching) > 1:
        raise CohortCandidateExpansionError(
            "cohort inventory rebuild emitted multiple lexical witnesses"
        )
    builder = (
        _build_candidate_expansion_plan_from_validated_inventory
        if matching
        else build_candidate_expansion_plan
    )
    return inventory, builder(
        inventory,
        policy=policy,
        bounds=bounds,
    )


def build_cohort_candidate_expansion(
    manifest: CohortManifest,
    *,
    policy: CandidateExpansionPolicy = DEFAULT_CANDIDATE_EXPANSION_POLICY,
    bounds: CandidateExpansionBounds = CandidateExpansionBounds(),
    write_output: bool = False,
) -> CohortCandidateExpansionResult:
    if not isinstance(manifest, CohortManifest):
        raise CohortCandidateExpansionError("manifest must be CohortManifest")
    if type(write_output) is not bool:
        raise CohortCandidateExpansionError("write_output must be boolean")
    inventory, plan = _rebuild_cohort_candidate_expansion(
        manifest,
        policy=policy,
        bounds=bounds,
    )
    plan_mapping = plan._unchecked_to_mapping()
    raw = (canonical_json(plan_mapping) + "\n").encode("utf-8")
    artifact_id = plan_mapping["artifact_id"]
    if not isinstance(artifact_id, str):
        raise CohortCandidateExpansionError("built plan identity is malformed")
    digest = artifact_id.rsplit(":", 1)[1]
    output_path = manifest.output_directory / f"candidate-expansion-plan-{digest}.json"
    receipt = _planned_receipt(output_path, raw)
    if write_output:
        receipt = _completed_receipt(write_candidate_expansion_plan(output_path, plan))
    return CohortCandidateExpansionResult(
        manifest_id=manifest.manifest_id,
        inventory=inventory,
        policy=policy,
        plan=plan,
        file_receipt=receipt,
        write_output=write_output,
    )


def build_cohort_candidate_expansion_from_file(
    manifest_path: Path,
    *,
    policy_path: Path | None = None,
    bounds: CandidateExpansionBounds = CandidateExpansionBounds(),
    write_output: bool = False,
) -> CohortCandidateExpansionResult:
    manifest = load_cohort_manifest(manifest_path)
    policy = (
        DEFAULT_CANDIDATE_EXPANSION_POLICY
        if policy_path is None
        else load_candidate_expansion_policy(policy_path)
    )
    return build_cohort_candidate_expansion(
        manifest,
        policy=policy,
        bounds=bounds,
        write_output=write_output,
    )
