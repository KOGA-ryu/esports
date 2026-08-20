"""Frozen-manifest orchestration for retrospective partition/dependence receipts.

It deliberately emits no row set, fit, score, or holdout consumption. An
explicit write may publish only the replayed canonical planning artifact.
The core receipts own the complete retained-inventory replay; this thin layer
only rebuilds that inventory from the supplied manifest before invoking them.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import os
import re
from pathlib import Path

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.candidate_inventory import GameCandidateInventory
from probability_lab.candidate_partition import (
    CandidateDependenceAuditReceipt,
    CandidatePartitionBounds,
    CandidatePartitionError,
    CandidatePartitionPlanningArtifact,
    CandidatePartitionPolicy,
    ChessDyadicDependencePolicy,
    RetrospectiveCandidatePartitionReceipt,
    _bounded_json_payload,
    _open_partition_direct_parent,
    _partition_binding_matches,
    _read_partition_direct_at,
    build_candidate_dependence_audit,
    build_candidate_partition_planning_artifact,
    build_retrospective_candidate_partition,
    render_candidate_partition_planning_artifact_bytes,
    validate_candidate_dependence_audit,
    validate_candidate_partition_planning_artifact,
    validate_candidate_partition_planning_artifact_bytes,
    validate_candidate_partition_planning_artifact_file_receipt,
    validate_retrospective_candidate_partition_receipt,
    write_candidate_partition_planning_artifact,
)
from probability_lab.cohort import CohortManifest, load_cohort_manifest
from probability_lab.cohort_candidate_inventory import build_cohort_game_candidate_inventory
from probability_lab.domain import (
    DomainValidationError,
    parse_utc_text,
    require_utc,
    utc_text,
)


COHORT_CANDIDATE_PARTITION_WORKFLOW_VERSION = "frozen-cohort-candidate-partition-v1"
COHORT_CANDIDATE_PARTITION_SPEC_VERSION = "cohort-candidate-partition-spec-v1"
MAX_COHORT_CANDIDATE_PARTITION_SPEC_BYTES = 64 * 1024


class CohortCandidatePartitionError(DomainValidationError):
    """A public cohort partition claim cannot prove its source replay."""


@dataclass(frozen=True, slots=True)
class CohortCandidatePartitionSpec:
    """Source-free, explicit policy inputs used to bind a rebuilt inventory."""

    development_start_utc: datetime
    development_end_utc: datetime
    holdout_start_utc: datetime
    holdout_end_utc: datetime
    embargo_seconds: int = 0
    allowed_rules: tuple[str, ...] = ("chess",)
    allowed_normalized_control_ids: tuple[str, ...] = ()
    bounds: CandidatePartitionBounds = CandidatePartitionBounds()
    membership_scope: str = "all-partition-members"
    minimum_distinct_players: int = 32
    minimum_distinct_pairs: int = 40
    minimum_event_days: int = 8
    max_player_game_share_ppm: int = 500_000
    max_pair_game_share_ppm: int = 100_000
    contract_version: str = COHORT_CANDIDATE_PARTITION_SPEC_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != COHORT_CANDIDATE_PARTITION_SPEC_VERSION:
            raise CohortCandidatePartitionError("partition spec contract version is unsupported")
        for name in (
            "development_start_utc", "development_end_utc", "holdout_start_utc", "holdout_end_utc"
        ):
            require_utc(getattr(self, name), name)
        if not isinstance(self.bounds, CandidatePartitionBounds):
            raise CohortCandidatePartitionError("partition bounds must be typed")
        try:
            self.bounds.__post_init__()
        except CandidatePartitionError as exc:
            raise CohortCandidatePartitionError("partition spec bounds are invalid") from exc
        if type(self.allowed_rules) is not tuple or type(self.allowed_normalized_control_ids) is not tuple:
            raise CohortCandidatePartitionError("partition scope collections must be tuples")
        if (
            self.allowed_rules != tuple(sorted(set(self.allowed_rules)))
            or len(self.allowed_rules) > 64
            or any(
                not isinstance(value, str)
                or not value
                or value != value.strip()
                or "\x00" in value
                or len(value.encode("utf-8")) > self.bounds.max_text_bytes
                for value in self.allowed_rules
            )
        ):
            raise CohortCandidatePartitionError("partition allowed_rules must be canonical")
        if (
            self.allowed_normalized_control_ids
            != tuple(sorted(set(self.allowed_normalized_control_ids)))
            or len(self.allowed_normalized_control_ids) > 256
            or any(
                not isinstance(value, str)
                or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*:[0-9a-f]{64}", value) is None
                for value in self.allowed_normalized_control_ids
            )
        ):
            raise CohortCandidatePartitionError(
                "partition allowed_normalized_control_ids must be canonical"
            )
        if not self.development_start_utc < self.development_end_utc:
            raise CohortCandidatePartitionError("development interval must be nonempty")
        if not self.holdout_start_utc < self.holdout_end_utc:
            raise CohortCandidatePartitionError("holdout interval must be nonempty")
        if self.membership_scope not in {"all-partition-members", "development-members", "holdout-members"}:
            raise CohortCandidatePartitionError("membership scope is unsupported")
        limits = (
            ("embargo_seconds", self.embargo_seconds, 0, 366 * 24 * 60 * 60),
            ("minimum_distinct_players", self.minimum_distinct_players, 1, self.bounds.max_games * 2),
            ("minimum_distinct_pairs", self.minimum_distinct_pairs, 1, self.bounds.max_games),
            ("minimum_event_days", self.minimum_event_days, 1, self.bounds.max_games),
            ("max_player_game_share_ppm", self.max_player_game_share_ppm, 1, 1_000_000),
            ("max_pair_game_share_ppm", self.max_pair_game_share_ppm, 1, 1_000_000),
        )
        for name, value, minimum, maximum in limits:
            if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
                raise CohortCandidatePartitionError(f"{name} is outside its bound")

    def bind(self, inventory: GameCandidateInventory) -> tuple[CandidatePartitionPolicy, ChessDyadicDependencePolicy]:
        try:
            self.__post_init__()
        except CohortCandidatePartitionError:
            raise
        except Exception as exc:
            raise CohortCandidatePartitionError("partition spec is structurally forged") from exc
        if not isinstance(inventory, GameCandidateInventory):
            raise CohortCandidatePartitionError("partition spec inventory must be typed")
        policy = CandidatePartitionPolicy(
            source_inventory=inventory,
            development_start_utc=self.development_start_utc,
            development_end_utc=self.development_end_utc,
            holdout_start_utc=self.holdout_start_utc,
            holdout_end_utc=self.holdout_end_utc,
            embargo_seconds=self.embargo_seconds,
            allowed_rules=self.allowed_rules,
            allowed_normalized_control_ids=self.allowed_normalized_control_ids,
            bounds=self.bounds,
        )
        receipt = build_retrospective_candidate_partition(policy)
        return policy, ChessDyadicDependencePolicy(
            partition=receipt,
            membership_scope=self.membership_scope,
            minimum_distinct_players=self.minimum_distinct_players,
            minimum_distinct_pairs=self.minimum_distinct_pairs,
            minimum_event_days=self.minimum_event_days,
            max_player_game_share_ppm=self.max_player_game_share_ppm,
            max_pair_game_share_ppm=self.max_pair_game_share_ppm,
        )

    def _unchecked_mapping(self) -> dict[str, object]:
        return {
            "allowed_normalized_control_ids": list(self.allowed_normalized_control_ids),
            "allowed_rules": list(self.allowed_rules),
            "bounds": self.bounds.to_mapping(),
            "development_end_utc": utc_text(self.development_end_utc),
            "development_start_utc": utc_text(self.development_start_utc),
            "embargo_seconds": self.embargo_seconds,
            "holdout_end_utc": utc_text(self.holdout_end_utc),
            "holdout_start_utc": utc_text(self.holdout_start_utc),
            "max_pair_game_share_ppm": self.max_pair_game_share_ppm,
            "max_player_game_share_ppm": self.max_player_game_share_ppm,
            "membership_scope": self.membership_scope,
            "minimum_distinct_pairs": self.minimum_distinct_pairs,
            "minimum_distinct_players": self.minimum_distinct_players,
            "minimum_event_days": self.minimum_event_days,
            "contract_version": self.contract_version,
        }

    @property
    def spec_id(self) -> str:
        try:
            self.__post_init__()
        except CohortCandidatePartitionError:
            raise
        except Exception as exc:
            raise CohortCandidatePartitionError("partition spec is structurally forged") from exc
        return semantic_id(COHORT_CANDIDATE_PARTITION_SPEC_VERSION, self._unchecked_mapping())

    def to_mapping(self) -> dict[str, object]:
        _ = self.spec_id
        return {"spec_id": self.spec_id, **self._unchecked_mapping()}


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise CohortCandidatePartitionError(f"duplicate JSON key is forbidden: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> object:
    raise CohortCandidatePartitionError(f"non-finite JSON value is forbidden: {value}")


def parse_cohort_candidate_partition_spec(value: object) -> CohortCandidatePartitionSpec:
    """Parse an exact source-free partition spec; it contains no source locator."""

    if type(value) is not dict:
        raise CohortCandidatePartitionError("partition spec must be an exact object")
    fields = set(CohortCandidatePartitionSpec.__dataclass_fields__)
    expected = fields | {"spec_id"}
    if set(value) != expected:
        raise CohortCandidatePartitionError(
            f"partition spec must contain exactly {sorted(expected)}"
        )
    if not isinstance(value["spec_id"], str) or re.fullmatch(
        r"cohort-candidate-partition-spec-v1:[0-9a-f]{64}", value["spec_id"]
    ) is None:
        raise CohortCandidatePartitionError("partition spec_id is malformed")
    raw_bounds = value["bounds"]
    if type(raw_bounds) is not dict or set(raw_bounds) != set(CandidatePartitionBounds.__dataclass_fields__):
        raise CohortCandidatePartitionError("partition spec bounds must be an exact object")
    raw_rules = value["allowed_rules"]
    raw_controls = value["allowed_normalized_control_ids"]
    if not isinstance(raw_rules, list) or not isinstance(raw_controls, list):
        raise CohortCandidatePartitionError("partition spec scope collections must be JSON lists")
    normalized = dict(value)
    normalized.pop("spec_id")
    try:
        normalized["bounds"] = CandidatePartitionBounds(**raw_bounds)
        normalized["allowed_rules"] = tuple(raw_rules)
        normalized["allowed_normalized_control_ids"] = tuple(raw_controls)
        for name in (
            "development_start_utc",
            "development_end_utc",
            "holdout_start_utc",
            "holdout_end_utc",
        ):
            normalized[name] = parse_utc_text(normalized[name], name)
        parsed = CohortCandidatePartitionSpec(**normalized)
    except (CandidatePartitionError, DomainValidationError, TypeError, ValueError) as exc:
        raise CohortCandidatePartitionError("partition spec has invalid field values") from exc
    if value != parsed.to_mapping():
        raise CohortCandidatePartitionError(
            "partition spec disagrees with canonical fields or derived identity"
        )
    return parsed


def load_cohort_candidate_partition_spec(path: Path) -> CohortCandidatePartitionSpec:
    """Load one direct mode-0600 canonical, source-free policy spec."""

    parent_fd: int | None = None
    try:
        parent_fd = _open_partition_direct_parent(path)
        raw, metadata = _read_partition_direct_at(
            parent_fd,
            path,
            maximum=MAX_COHORT_CANDIDATE_PARTITION_SPEC_BYTES,
        )
        if not raw.endswith(b"\n"):
            raise CohortCandidatePartitionError("partition spec requires one trailing LF")
        try:
            parsed_json = json.loads(
                raw,
                object_pairs_hook=_strict_object,
                parse_constant=_reject_constant,
            )
        except CohortCandidatePartitionError:
            raise
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
            raise CohortCandidatePartitionError("partition spec is not strict JSON") from exc
        try:
            _bounded_json_payload(
                parsed_json,
                max_games=64,
                max_text_bytes=4_096,
            )
        except CandidatePartitionError as exc:
            raise CohortCandidatePartitionError("partition spec violates JSON bounds") from exc
        spec = parse_cohort_candidate_partition_spec(parsed_json)
        expected = (canonical_json(spec.to_mapping()) + "\n").encode("utf-8")
        if raw != expected:
            raise CohortCandidatePartitionError("partition spec must use canonical JSON plus one LF")
        if not _partition_binding_matches(path, parent_fd, metadata):
            raise CohortCandidatePartitionError("partition spec lost its final pathname binding")
        return spec
    except CandidatePartitionError as exc:
        raise CohortCandidatePartitionError("partition spec direct load failed") from exc
    except OSError as exc:
        raise CohortCandidatePartitionError("partition spec cannot be opened directly") from exc
    finally:
        if parent_fd is not None:
            os.close(parent_fd)


@dataclass(frozen=True, slots=True)
class CandidatePartitionFileReceipt:
    """A file-presence receipt only; semantic binding belongs to the result."""

    path: Path
    status: str
    sha256: str
    byte_count: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.path, Path)
            or not self.path.is_absolute()
            or self.path != self.path.resolve(strict=False)
            or not self.path.name
        ):
            raise CohortCandidatePartitionError("partition file receipt path must be canonical")
        if self.status not in {"not-requested", "verified-present"}:
            raise CohortCandidatePartitionError("partition file receipt status is unsupported")
        if not isinstance(self.sha256, str) or re.fullmatch(r"[0-9a-f]{64}", self.sha256) is None:
            raise CohortCandidatePartitionError("partition file receipt sha256 is malformed")
        if isinstance(self.byte_count, bool) or not isinstance(self.byte_count, int) or not 1 <= self.byte_count <= 64 * 1024 * 1024:
            raise CohortCandidatePartitionError("partition file receipt byte_count is invalid")
        if self.status == "verified-present":
            try:
                validate_candidate_partition_planning_artifact_file_receipt(
                    self.path,
                    expected_sha256=self.sha256,
                    expected_byte_count=self.byte_count,
                )
            except CandidatePartitionError as exc:
                raise CohortCandidatePartitionError(
                    "verified-present requires a direct matching file"
                ) from exc

    def _unchecked_mapping(self) -> dict[str, object]:
        return {
            "byte_count": self.byte_count,
            "path": str(self.path),
            "sha256": self.sha256,
            "status": self.status,
        }

    @property
    def receipt_id(self) -> str:
        try:
            self.__post_init__()
        except CohortCandidatePartitionError:
            raise
        except Exception as exc:
            raise CohortCandidatePartitionError("partition file receipt is structurally forged") from exc
        return semantic_id("candidate-partition-file-receipt-v1", self._unchecked_mapping())

    def to_mapping(self) -> dict[str, object]:
        _ = self.receipt_id
        return self._unchecked_mapping()


@dataclass(frozen=True, slots=True)
class CohortCandidatePartitionResult:
    manifest_id: str
    inventory: GameCandidateInventory
    spec: CohortCandidatePartitionSpec
    partition: RetrospectiveCandidatePartitionReceipt
    dependence_audit: CandidateDependenceAuditReceipt
    artifact: CandidatePartitionPlanningArtifact
    file_receipt: CandidatePartitionFileReceipt
    write_output: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.manifest_id, str) or re.fullmatch(r"chess-cohort-manifest-v1:[0-9a-f]{64}", self.manifest_id) is None:
            raise CohortCandidatePartitionError("manifest_id is malformed")
        if not isinstance(self.inventory, GameCandidateInventory) or not isinstance(self.spec, CohortCandidatePartitionSpec):
            raise CohortCandidatePartitionError("inventory and spec must be typed")
        if not isinstance(self.partition, RetrospectiveCandidatePartitionReceipt) or not isinstance(self.dependence_audit, CandidateDependenceAuditReceipt):
            raise CohortCandidatePartitionError("partition and dependence audit must be typed")
        if not isinstance(self.artifact, CandidatePartitionPlanningArtifact):
            raise CohortCandidatePartitionError("partition planning artifact must be typed")
        if not isinstance(self.file_receipt, CandidatePartitionFileReceipt):
            raise CohortCandidatePartitionError("partition file receipt must be typed")
        if type(self.write_output) is not bool:
            raise CohortCandidatePartitionError("partition write_output must be boolean")
        self.spec.__post_init__()
        self.file_receipt.__post_init__()
        try:
            policy, dependence_policy = self.spec.bind(self.inventory)
            expected_partition = build_retrospective_candidate_partition(policy)
            expected_audit = build_candidate_dependence_audit(dependence_policy)
            expected_artifact = build_candidate_partition_planning_artifact(
                expected_partition, expected_audit
            )
            # The combined artifact validator replays both retained receipts;
            # avoid separately replaying them a second and third time here.
            validate_candidate_partition_planning_artifact(self.artifact)
        except (CandidatePartitionError, DomainValidationError) as exc:
            raise CohortCandidatePartitionError("retained partition source replay failed") from exc
        if (
            self.inventory.manifest_id != self.manifest_id
            or self.partition != expected_partition
            or self.dependence_audit != expected_audit
            or self.artifact != expected_artifact
        ):
            raise CohortCandidatePartitionError("manifest, partition, or dependence replay disagrees")
        expected_status = "verified-present" if self.write_output else "not-requested"
        if self.file_receipt.status != expected_status:
            raise CohortCandidatePartitionError("partition file receipt status disagrees with write permission")
        expected_name = (
            "candidate-partition-planning-"
            f"{self.artifact.artifact_id.rsplit(':', 1)[1]}.json"
        )
        if self.file_receipt.path.name != expected_name:
            raise CohortCandidatePartitionError("partition file receipt name disagrees with artifact")
        raw = render_candidate_partition_planning_artifact_bytes(self.artifact)
        if (
            self.file_receipt.sha256 != hashlib.sha256(raw).hexdigest()
            or self.file_receipt.byte_count != len(raw)
        ):
            raise CohortCandidatePartitionError(
                "partition file receipt digest/size disagree with canonical artifact"
            )
        if self.write_output:
            try:
                published = validate_candidate_partition_planning_artifact_file_receipt(
                    self.file_receipt.path,
                    expected_sha256=self.file_receipt.sha256,
                    expected_byte_count=self.file_receipt.byte_count,
                    maximum=self.artifact.bounds.max_artifact_bytes,
                )
                validate_candidate_partition_planning_artifact_bytes(
                    published, replayed=self.artifact
                )
            except CandidatePartitionError as exc:
                raise CohortCandidatePartitionError(
                    "partition publication is not the replayed canonical artifact"
                ) from exc

    def _validate_public(self) -> None:
        try:
            self.__post_init__()
        except CohortCandidatePartitionError:
            raise
        except Exception as exc:
            raise CohortCandidatePartitionError("partition result is structurally forged") from exc

    @property
    def mode(self) -> str:
        self._validate_public()
        return "canonical-planning-publication" if self.write_output else "dry-run-read-only"

    def _unchecked_to_mapping(self) -> dict[str, object]:
        return {
            "claim_boundary": {
                "fit_performed": False,
                "holdout_consumption_status": "retrospective_seen_outcomes_unverifiable",
                "network_requests": 0,
                "training_rows_constructed": False,
            },
            "dependence_audit": {
                "audit_id": self.dependence_audit.audit_id,
                "blockers": list(self.dependence_audit.blockers),
                "game_count": len(self.dependence_audit.source_game_ids),
            },
            "inventory": {"inventory_id": self.inventory._unchecked_inventory_id, "retained_inventory_replay_validated": True},
            "manifest_id": self.manifest_id,
            "mode": "canonical-planning-publication" if self.write_output else "dry-run-read-only",
            "output": {
                "file_receipt_id": self.file_receipt.receipt_id,
                "write_requested": self.write_output,
                **self.file_receipt._unchecked_mapping(),
            },
            "partition": {
                "decision_id": self.artifact.decision.decision_id,
                "policy_id": self.partition.policy.policy_id,
                "receipt_id": self.partition.receipt_id,
                "planning_artifact_id": self.artifact.artifact_id,
            },
            "source_trust": {
                "external_manifest_store_origin_authenticated": False,
                "external_origin_authentication_reason": (
                    "public-result-retains-no-authenticated-manifest-store-receipt"
                ),
                "retained_partition_replay_validated": True,
            },
            "workflow_version": COHORT_CANDIDATE_PARTITION_WORKFLOW_VERSION,
        }

    @property
    def result_id(self) -> str:
        self._validate_public()
        return semantic_id("cohort-candidate-partition-result-v1", self._unchecked_to_mapping())

    def to_mapping(self) -> dict[str, object]:
        self._validate_public()
        return {"result_id": self.result_id, **self._unchecked_to_mapping()}


def _planned_receipt(path: Path, raw: bytes) -> CandidatePartitionFileReceipt:
    return CandidatePartitionFileReceipt(
        path=path,
        status="not-requested",
        sha256=hashlib.sha256(raw).hexdigest(),
        byte_count=len(raw),
    )


def _completed_receipt(value: object) -> CandidatePartitionFileReceipt:
    try:
        return CandidatePartitionFileReceipt(
            path=value.path,
            status="verified-present",
            sha256=value.sha256,
            byte_count=value.byte_count,
        )
    except (AttributeError, CandidatePartitionError) as exc:
        raise CohortCandidatePartitionError("partition writer outcome is invalid") from exc


def build_cohort_candidate_partition(
    manifest: CohortManifest, *, spec: CohortCandidatePartitionSpec, write_output: bool = False
) -> CohortCandidatePartitionResult:
    if not isinstance(manifest, CohortManifest) or not isinstance(spec, CohortCandidatePartitionSpec):
        raise CohortCandidatePartitionError("manifest and spec must be typed")
    if type(write_output) is not bool:
        raise CohortCandidatePartitionError("partition write_output must be boolean")
    try:
        inventory = build_cohort_game_candidate_inventory(manifest, write_output=False).inventory
        policy, dependence_policy = spec.bind(inventory)
        partition = build_retrospective_candidate_partition(policy)
        audit = build_candidate_dependence_audit(dependence_policy)
        artifact = build_candidate_partition_planning_artifact(partition, audit)
    except (CandidatePartitionError, DomainValidationError) as exc:
        raise CohortCandidatePartitionError("manifest-replayed candidate partition failed") from exc
    raw = render_candidate_partition_planning_artifact_bytes(artifact)
    output_path = manifest.output_directory / (
        "candidate-partition-planning-"
        f"{artifact.artifact_id.rsplit(':', 1)[1]}.json"
    )
    receipt = _planned_receipt(output_path, raw)
    if write_output:
        receipt = _completed_receipt(
            write_candidate_partition_planning_artifact(output_path, artifact)
        )
    return CohortCandidatePartitionResult(
        manifest.manifest_id,
        inventory,
        spec,
        partition,
        audit,
        artifact,
        receipt,
        write_output,
    )


def build_cohort_candidate_partition_from_file(
    manifest_path: Path,
    *,
    spec: CohortCandidatePartitionSpec | None = None,
    spec_path: Path | None = None,
    write_output: bool = False,
) -> CohortCandidatePartitionResult:
    if (spec is None) == (spec_path is None):
        raise CohortCandidatePartitionError("provide exactly one partition spec or spec_path")
    resolved_spec = spec if spec is not None else load_cohort_candidate_partition_spec(spec_path)  # type: ignore[arg-type]
    return build_cohort_candidate_partition(
        load_cohort_manifest(manifest_path), spec=resolved_spec, write_output=write_output
    )
