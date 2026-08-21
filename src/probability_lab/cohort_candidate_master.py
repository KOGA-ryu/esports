"""One-call dry orchestration for the frozen chess candidate planning DAG.

The public boundary emits canonical bytes directly.  It never returns a
reusable validation witness or a claim-bearing DTO, and it has no writer.
Within one call stack a freshly rebuilt inventory is shared by the expansion /
source-binding and partition / dependence branches without replaying it.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import stat
from typing import Final, Mapping

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.candidate_expansion import (
    CANDIDATE_EXPANSION_ARTIFACT_VERSION,
    CANDIDATE_EXPANSION_PLAN_VERSION,
    CandidateExpansionBounds,
    CandidateExpansionError,
    CandidateExpansionPlan,
    CandidateExpansionPolicy,
    DEFAULT_CANDIDATE_EXPANSION_POLICY,
    _build_candidate_expansion_plan_from_validated_inventory,
    load_candidate_expansion_policy,
)
from probability_lab.candidate_expansion_acquisition import (
    CANDIDATE_EXPANSION_ACQUISITION_ARTIFACT_VERSION,
    CANDIDATE_EXPANSION_ACQUISITION_PLAN_VERSION,
    CandidateExpansionAcquisitionError,
    CandidateExpansionAcquisitionPolicy,
    DEFAULT_CANDIDATE_EXPANSION_ACQUISITION_POLICY,
    _build_candidate_expansion_acquisition_plan_from_validated_sources,
    _validate_checkpoint_directory,
    load_candidate_expansion_acquisition_policy,
)
from probability_lab.candidate_expansion_source_binding import (
    CANDIDATE_EXPANSION_SOURCE_BINDING_ARTIFACT_VERSION,
    CANDIDATE_EXPANSION_SOURCE_BINDING_PLAN_VERSION,
    CandidateExpansionSourceBindingError,
    CandidateExpansionSourceBindingPlan,
    CandidateExpansionSourceBindingPolicy,
    _build_candidate_expansion_source_binding_plan_from_validated_source,
    _player as _binding_player,
    load_candidate_expansion_operator_store_bindings,
    load_candidate_expansion_source_binding_policy,
)
from probability_lab.candidate_inventory import (
    GameCandidateInventory,
    _CapturedInventoryWitness,
    _capture_built_inventory_witnesses,
)
from probability_lab.candidate_partition import (
    CANDIDATE_DEPENDENCE_AUDIT_VERSION,
    CANDIDATE_PARTITION_DECISION_VERSION,
    CANDIDATE_PARTITION_PLANNING_ARTIFACT_VERSION,
    CANDIDATE_PARTITION_POLICY_VERSION,
    CANDIDATE_PARTITION_RECEIPT_VERSION,
    CHESS_DYADIC_DEPENDENCE_POLICY_VERSION,
    CandidatePartitionError,
    CandidatePartitionPlanningArtifact,
    CandidatePartitionPolicy,
    ChessDyadicDependencePolicy,
    _build_candidate_dependence_audit_from_validated_policy,
    _build_candidate_partition_decision_from_validated_partition,
    _build_retrospective_candidate_partition_from_validated_policy,
)
from probability_lab.cohort import CohortError, CohortManifest, load_cohort_manifest
from probability_lab.cohort_candidate_inventory import (
    _rebuild_cohort_game_candidate_inventory,
)
from probability_lab.cohort_candidate_partition import (
    CohortCandidatePartitionError,
    CohortCandidatePartitionSpec,
    load_cohort_candidate_partition_spec,
)
from probability_lab.domain import DomainValidationError


COHORT_CANDIDATE_MASTER_VERSION: Final = "chess-candidate-master-dry-run-v2"
COHORT_CANDIDATE_MASTER_DECISION_VERSION: Final = (
    "chess-candidate-master-decision-v1"
)
MAX_MASTER_RESULT_BYTES: Final = 256 * 1024
MAX_MASTER_JSON_DEPTH: Final = 16
MAX_MASTER_COLLECTION_ITEMS: Final = 4_096
MAX_MASTER_TEXT_BYTES: Final = 4_096
MAX_MASTER_STORE_BYTES: Final = 2 * 1024 * 1024 * 1024
_SIDECAR_SUFFIXES: Final = ("-wal", "-shm", "-journal")
_MASTER_RESULT_KEYS: Final = frozenset(
    {
        "claim_boundary",
        "contract_version",
        "decision_id",
        "dependence",
        "acquisition_readiness",
        "expansion",
        "inventory",
        "manifest_id",
        "partition",
        "result_id",
        "source_binding",
        "source_integrity",
    }
)


class CohortCandidateMasterError(DomainValidationError):
    """The frozen inputs cannot emit one trustworthy master dry result."""


@dataclass(frozen=True, slots=True)
class _StoreFingerprint:
    source_roles: tuple[str, ...]
    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int
    mode: int
    sha256: str

    def to_mapping(self) -> dict[str, object]:
        return {
            "ctime_ns": self.ctime_ns,
            "device": self.device,
            "inode": self.inode,
            "mode": self.mode,
            "mtime_ns": self.mtime_ns,
            "sha256": self.sha256,
            "size": self.size,
            "source_roles": list(self.source_roles),
        }


def _strict_json(value: object, *, depth: int = 0) -> None:
    if depth > MAX_MASTER_JSON_DEPTH:
        raise CohortCandidateMasterError("master result exceeds its JSON depth bound")
    if value is None or type(value) in {bool, int}:
        if type(value) is int and len(str(abs(value))) > 64:
            raise CohortCandidateMasterError("master result contains an oversized integer")
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise CohortCandidateMasterError("master result contains a non-finite number")
        return
    if type(value) is str:
        if len(value.encode("utf-8")) > MAX_MASTER_TEXT_BYTES or "\x00" in value:
            raise CohortCandidateMasterError("master result text exceeds its bound")
        return
    if type(value) in {list, tuple}:
        if len(value) > MAX_MASTER_COLLECTION_ITEMS:
            raise CohortCandidateMasterError("master result collection exceeds its bound")
        for item in value:
            _strict_json(item, depth=depth + 1)
        return
    if isinstance(value, Mapping):
        if len(value) > MAX_MASTER_COLLECTION_ITEMS:
            raise CohortCandidateMasterError("master result mapping exceeds its bound")
        for key, item in value.items():
            if type(key) is not str or not key or len(key.encode("utf-8")) > 256:
                raise CohortCandidateMasterError("master result key is invalid")
            _strict_json(item, depth=depth + 1)
        return
    raise CohortCandidateMasterError("master result contains an unsupported JSON value")


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise CohortCandidateMasterError(f"duplicate master JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> object:
    raise CohortCandidateMasterError(f"non-finite master JSON value: {value}")


def _bounded_int(value: str) -> int:
    if len(value.lstrip("-")) > 64:
        raise CohortCandidateMasterError("master JSON integer is oversized")
    return int(value)


def _require_semantic_identifier(value: object, prefix: str) -> None:
    if not isinstance(value, str) or not value.startswith(prefix + ":"):
        raise CohortCandidateMasterError("master semantic identifier is malformed")
    digest = value.removeprefix(prefix + ":")
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise CohortCandidateMasterError("master semantic identifier is malformed")


def _validate_manifest(value: CohortManifest) -> None:
    if not isinstance(value, CohortManifest):
        raise CohortCandidateMasterError("master manifest must be typed")
    try:
        value.__post_init__()
        value.engine.__post_init__()
        value.analysis.__post_init__()
        for player in value.players:
            player.__post_init__()
            for source in player.sources:
                source.__post_init__()
    except (AttributeError, CohortError, TypeError, ValueError) as exc:
        raise CohortCandidateMasterError("master manifest is structurally forged") from exc


def _open_direct_parent(path: Path) -> tuple[int, tuple[int, int]]:
    if (
        not isinstance(path, Path)
        or not path.is_absolute()
        or path != path.resolve(strict=False)
    ):
        raise CohortCandidateMasterError("source store path must be absolute and direct")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    descriptor = os.open(os.sep, flags)
    try:
        for component in path.parent.parts[1:]:
            next_descriptor = os.open(component, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = next_descriptor
        opened = os.fstat(descriptor)
        absolute = path.parent.lstat()
        if (
            not stat.S_ISDIR(opened.st_mode)
            or (opened.st_dev, opened.st_ino)
            != (absolute.st_dev, absolute.st_ino)
        ):
            raise CohortCandidateMasterError("source store parent was rebound")
        return descriptor, (opened.st_dev, opened.st_ino)
    except Exception:
        os.close(descriptor)
        raise


def _sidecars_absent(parent_fd: int, name: str) -> bool:
    for suffix in _SIDECAR_SUFFIXES:
        try:
            os.stat(name + suffix, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            continue
        return False
    return True


def _same_file_metadata(first: os.stat_result, second: os.stat_result) -> bool:
    return (
        first.st_dev,
        first.st_ino,
        first.st_mode,
        first.st_size,
        first.st_mtime_ns,
        first.st_ctime_ns,
    ) == (
        second.st_dev,
        second.st_ino,
        second.st_mode,
        second.st_size,
        second.st_mtime_ns,
        second.st_ctime_ns,
    )


def _fingerprint_store(
    path: Path,
    *,
    source_roles: tuple[str, ...],
) -> _StoreFingerprint:
    parent_fd, parent_identity = _open_direct_parent(path)
    descriptor = -1
    reopened_parent = -1
    try:
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(path.name, flags, dir_fd=parent_fd)
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or not 1 <= before.st_size <= MAX_MASTER_STORE_BYTES
            or stat.S_IMODE(before.st_mode) & 0o022
        ):
            raise CohortCandidateMasterError(
                "source store must be a bounded non-writable direct regular file"
            )
        if not _sidecars_absent(parent_fd, path.name):
            raise CohortCandidateMasterError("source SQLite sidecar is present")
        digest = hashlib.sha256()
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
        after = os.fstat(descriptor)
        named = os.stat(path.name, dir_fd=parent_fd, follow_symlinks=False)
        absolute = path.lstat()
        reopened_parent, reopened_identity = _open_direct_parent(path)
        if (
            not _same_file_metadata(before, after)
            or not _same_file_metadata(after, named)
            or not _same_file_metadata(after, absolute)
            or reopened_identity != parent_identity
            or not _sidecars_absent(parent_fd, path.name)
            or not _sidecars_absent(reopened_parent, path.name)
        ):
            raise CohortCandidateMasterError("source store changed while fingerprinting")
        return _StoreFingerprint(
            source_roles=source_roles,
            device=after.st_dev,
            inode=after.st_ino,
            size=after.st_size,
            mtime_ns=after.st_mtime_ns,
            ctime_ns=after.st_ctime_ns,
            mode=stat.S_IMODE(after.st_mode),
            sha256=digest.hexdigest(),
        )
    except CohortCandidateMasterError:
        raise
    except OSError as exc:
        raise CohortCandidateMasterError("source store fingerprint failed") from exc
    finally:
        if reopened_parent >= 0:
            os.close(reopened_parent)
        if descriptor >= 0:
            os.close(descriptor)
        os.close(parent_fd)


def _normalize_operator_store_bindings(
    value: Mapping[str, Path] | None,
    *,
    maximum: int,
) -> dict[str, Path] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping) or len(value) > maximum:
        raise CohortCandidateMasterError(
            "operator store bindings exceed the master preflight bound"
        )
    normalized: list[tuple[str, Path]] = []
    try:
        for player_id, path in value.items():
            player = _binding_player(player_id, "operator store binding player")
            if not isinstance(path, Path):
                raise CohortCandidateMasterError(
                    "operator store binding path must be typed"
                )
            normalized.append((player, path))
    except CandidateExpansionSourceBindingError as exc:
        raise CohortCandidateMasterError(
            "operator store binding player is invalid"
        ) from exc
    normalized.sort(key=lambda item: item[0])
    if len({player for player, _path in normalized}) != len(normalized):
        raise CohortCandidateMasterError("operator store bindings repeat a player")
    return dict(normalized)


def _fingerprint_sources(
    manifest: CohortManifest,
    operator_store_bindings: Mapping[str, Path] | None,
) -> tuple[_StoreFingerprint, ...]:
    roles_by_path: dict[Path, list[str]] = {}
    for index, player in enumerate(manifest.players):
        roles_by_path.setdefault(player.store_path, []).append(
            f"manifest-source-{index}"
        )
    if operator_store_bindings is not None:
        for index, (_player_id, path) in enumerate(
            sorted(operator_store_bindings.items())
        ):
            roles_by_path.setdefault(path, []).append(f"operator-binding-{index}")
    ordered = sorted(
        roles_by_path.items(),
        key=lambda item: tuple(item[1]),
    )
    return tuple(
        _fingerprint_store(path, source_roles=tuple(roles))
        for path, roles in ordered
    )


def _partition_policies(
    spec: CohortCandidatePartitionSpec,
    inventory: GameCandidateInventory,
) -> tuple[CandidatePartitionPolicy, ChessDyadicDependencePolicy]:
    policy = CandidatePartitionPolicy(
        source_inventory=inventory,
        development_start_utc=spec.development_start_utc,
        development_end_utc=spec.development_end_utc,
        holdout_start_utc=spec.holdout_start_utc,
        holdout_end_utc=spec.holdout_end_utc,
        embargo_seconds=spec.embargo_seconds,
        allowed_rules=spec.allowed_rules,
        allowed_normalized_control_ids=spec.allowed_normalized_control_ids,
        bounds=spec.bounds,
    )
    partition = _build_retrospective_candidate_partition_from_validated_policy(policy)
    dependence = ChessDyadicDependencePolicy(
        partition=partition,
        membership_scope=spec.membership_scope,
        minimum_distinct_players=spec.minimum_distinct_players,
        minimum_distinct_pairs=spec.minimum_distinct_pairs,
        minimum_event_days=spec.minimum_event_days,
        max_player_game_share_ppm=spec.max_player_game_share_ppm,
        max_pair_game_share_ppm=spec.max_pair_game_share_ppm,
    )
    return policy, dependence


def _build_master_content(
    manifest: CohortManifest,
    *,
    partition_spec: CohortCandidatePartitionSpec,
    expansion_policy: CandidateExpansionPolicy,
    expansion_bounds: CandidateExpansionBounds,
    binding_policy: CandidateExpansionSourceBindingPolicy,
    acquisition_policy: CandidateExpansionAcquisitionPolicy,
    operator_store_bindings: Mapping[str, Path] | None,
    checkpoint_directory: Path,
) -> dict[str, object]:
    _validate_manifest(manifest)
    try:
        partition_spec.__post_init__()
        expansion_policy.__post_init__()
        expansion_bounds.__post_init__()
        binding_policy.__post_init__()
        acquisition_policy.__post_init__()
    except (
        AttributeError,
        CandidateExpansionError,
        CandidateExpansionAcquisitionError,
        CandidateExpansionSourceBindingError,
        CohortCandidatePartitionError,
        TypeError,
        ValueError,
    ) as exc:
        raise CohortCandidateMasterError("master policy input is structurally forged") from exc

    normalized_bindings = _normalize_operator_store_bindings(
        operator_store_bindings,
        maximum=binding_policy.bounds.max_units,
    )
    _validate_checkpoint_directory(checkpoint_directory)
    before = _fingerprint_sources(manifest, normalized_bindings)
    with _capture_built_inventory_witnesses() as captured_inventory_witnesses:
        inventory = _rebuild_cohort_game_candidate_inventory(manifest)
    matching_inventory_witnesses = tuple(
        item for item in captured_inventory_witnesses if item.inventory is inventory
    )
    if len(matching_inventory_witnesses) == 1:
        witness = matching_inventory_witnesses[0]
    elif not matching_inventory_witnesses:
        # Test doubles and other private seams may return a DTO built before
        # this call.  They keep the old complete materialization behavior.
        inventory_content = inventory._unchecked_content_mapping()
        witness = _CapturedInventoryWitness(
            inventory=inventory,
            inventory_id=semantic_id(
                "chess-game-candidate-inventory-v1",
                inventory_content,
            ),
            content=inventory_content,
        )
    else:
        raise CohortCandidateMasterError(
            "inventory rebuild emitted multiple witnesses for one object"
        )

    expansion = _build_candidate_expansion_plan_from_validated_inventory(
        witness.inventory,
        policy=expansion_policy,
        bounds=expansion_bounds,
    )
    binding = _build_candidate_expansion_source_binding_plan_from_validated_source(
        expansion,
        policy=binding_policy,
        operator_store_bindings=normalized_bindings,
    )
    _partition_policy, dependence_policy = _partition_policies(
        partition_spec,
        witness.inventory,
    )
    partition = dependence_policy.partition
    dependence = _build_candidate_dependence_audit_from_validated_policy(
        dependence_policy
    )
    partition_artifact = CandidatePartitionPlanningArtifact(
        partition=partition,
        dependence_audit=dependence,
        decision=_build_candidate_partition_decision_from_validated_partition(
            partition
        ),
    )

    expansion_content = expansion._content_mapping(
        source_inventory_id=witness.inventory_id
    )
    expansion_decision = expansion._decision_mapping_from_content(expansion_content)
    expansion_plan_id = semantic_id(
        CANDIDATE_EXPANSION_PLAN_VERSION,
        expansion_decision,
    )
    expansion_artifact_id = semantic_id(
        CANDIDATE_EXPANSION_ARTIFACT_VERSION,
        expansion_content,
    )
    binding_content = binding._content_mapping(
        source_expansion_content=expansion_content
    )
    binding_decision = binding._decision_mapping_from_content(binding_content)
    binding_plan_id = semantic_id(
        CANDIDATE_EXPANSION_SOURCE_BINDING_PLAN_VERSION,
        binding_decision,
    )
    binding_artifact_id = semantic_id(
        CANDIDATE_EXPANSION_SOURCE_BINDING_ARTIFACT_VERSION,
        binding_content,
    )
    partition_content = partition_artifact._unchecked_content_mapping(
        source_inventory_id=witness.inventory_id
    )
    partition_artifact_id = semantic_id(
        CANDIDATE_PARTITION_PLANNING_ARTIFACT_VERSION,
        partition_content,
    )

    after = _fingerprint_sources(manifest, normalized_bindings)
    if before != after:
        raise CohortCandidateMasterError("frozen source stores changed during master replay")
    acquisition = (
        _build_candidate_expansion_acquisition_plan_from_validated_sources(
            expansion,
            binding,
            binding_policy=binding_policy,
            policy=acquisition_policy,
            operator_store_bindings=normalized_bindings,
            checkpoint_directory=checkpoint_directory,
            source_expansion_plan_id=expansion_plan_id,
        )
    )
    acquisition_decision = acquisition._decision_mapping_from_source_plan_id(
        expansion_plan_id
    )
    acquisition_content = (
        acquisition._content_mapping_from_validated_source_ids(
            binding_artifact_id=binding_artifact_id,
            source_expansion_plan_id=expansion_plan_id,
        )
    )
    acquisition_plan_id = semantic_id(
        CANDIDATE_EXPANSION_ACQUISITION_PLAN_VERSION,
        acquisition_decision,
    )
    acquisition_artifact_id = semantic_id(
        CANDIDATE_EXPANSION_ACQUISITION_ARTIFACT_VERSION,
        acquisition_content,
    )

    partition_receipt = partition_content["partition"]
    dependence_receipt = partition_content["dependence_audit"]
    if not isinstance(partition_receipt, Mapping) or not isinstance(
        dependence_receipt, Mapping
    ):
        raise CohortCandidateMasterError("partition content projection is invalid")
    selected = tuple(
        item for item in expansion.ranked_units if item.selection_status == "selected"
    )
    binding_statuses = {
        status: sum(1 for item in binding.units if item.local_resolution_status == status)
        for status in sorted({item.local_resolution_status for item in binding.units})
    }
    acquisition_action_counts = {
        action: sum(1 for item in acquisition.actions if item.action == action)
        for action in sorted({item.action for item in acquisition.actions})
    }
    blocked_acquisition_units = sum(
        count
        for action, count in acquisition_action_counts.items()
        if action.startswith("blocked_")
    )
    master_decision = {
        "expansion_plan_id": expansion_plan_id,
        "partition_decision_id": partition_content["decision_id"],
        "partition_spec_id": partition_spec.spec_id,
    }
    return {
        "acquisition_readiness": {
            "action_counts": acquisition_action_counts,
            "actionable_unit_count": (
                len(acquisition.actions) - blocked_acquisition_units
            ),
            "artifact_id": acquisition_artifact_id,
            "blocked_unit_count": blocked_acquisition_units,
            "checkpoint_verified_count": acquisition_action_counts.get(
                "checkpoint_verified", 0
            ),
            "counterfactual_network_request_count_if_separately_authorized": (
                acquisition_action_counts.get("collect_fixed_month", 0)
                * len(acquisition.policy.request_formats)
            ),
            "plan_id": acquisition_plan_id,
            "policy_id": acquisition.policy.policy_id,
            "selected_unit_count": len(acquisition.actions),
            "source_and_checkpoint_presence_replayed": True,
        },
        "claim_boundary": {
            "acquisition_readiness_replayed": True,
            "acquisition_executed": False,
            "automation_executed": False,
            "candidate_inventory_builds": 1,
            "coefficient_fitting_performed": False,
            "database_writes": 0,
            "engine_processes": 0,
            "holdout_consumption_status": "retrospective_seen_outcomes_unverifiable",
            "network_requests": 0,
            "output_artifacts_written": 0,
            "scoring_performed": False,
            "training_rows_constructed": False,
        },
        "contract_version": COHORT_CANDIDATE_MASTER_VERSION,
        "decision_id": semantic_id(
            COHORT_CANDIDATE_MASTER_DECISION_VERSION,
            master_decision,
        ),
        "dependence": {
            "audit_id": partition_content["dependence_audit_id"],
            "blockers": list(dependence.blockers),
            "effective_sample_size_status": "not_estimated",
            "game_count": len(dependence.source_game_ids),
            "policy_id": dependence_receipt["policy_id"],
        },
        "expansion": {
            "artifact_id": expansion_artifact_id,
            "plan_id": expansion_plan_id,
            "policy_id": expansion_content["policy"]["policy_id"],
            "selected_unit_count": len(selected),
            "split_readiness_blockers": list(expansion.split_readiness.blockers),
        },
        "inventory": {
            "game_count": len(witness.inventory.entries),
            "inventory_id": witness.inventory_id,
            "tier_counts": dict(witness.inventory.coverage.tier_counts),
        },
        "manifest_id": manifest.manifest_id,
        "partition": {
            "artifact_id": partition_artifact_id,
            "decision_id": partition_content["decision_id"],
            "development_game_count": len(partition.development_members),
            "embargo_game_count": len(partition.embargo_members),
            "excluded_game_count": len(partition.exclusions),
            "holdout_game_count": len(partition.holdout_members),
            "policy_id": partition_receipt["policy_id"],
            "receipt_id": partition_content["partition_receipt_id"],
            "spec_id": partition_spec.spec_id,
        },
        "source_binding": {
            "artifact_id": binding_artifact_id,
            "plan_id": binding_plan_id,
            "policy_id": binding_content["policy_id"],
            "status_counts": binding_statuses,
        },
        "source_integrity": {
            "external_manifest_store_origin_authenticated": False,
            "external_origin_authentication_reason": (
                "local-direct-store-fingerprints-are-run-receipts-not-external-authority"
            ),
            "fingerprints": [item.to_mapping() for item in before],
            "manifest_store_count": len(manifest.players),
            "operator_store_binding_count": len(normalized_bindings or ()),
            "post_replay_exact_match": True,
            "sqlite_sidecars_absent_before_and_after": True,
            "unique_store_count": len(before),
        },
    }


def render_cohort_candidate_master_dry_run_bytes(
    manifest: CohortManifest,
    *,
    partition_spec: CohortCandidatePartitionSpec,
    checkpoint_directory: Path,
    expansion_policy: CandidateExpansionPolicy = DEFAULT_CANDIDATE_EXPANSION_POLICY,
    expansion_bounds: CandidateExpansionBounds = CandidateExpansionBounds(),
    binding_policy: CandidateExpansionSourceBindingPolicy = CandidateExpansionSourceBindingPolicy(),
    acquisition_policy: CandidateExpansionAcquisitionPolicy = (
        DEFAULT_CANDIDATE_EXPANSION_ACQUISITION_POLICY
    ),
    operator_store_bindings: Mapping[str, Path] | None = None,
) -> bytes:
    """Replay once and emit one canonical compact dry-run result."""

    try:
        content = _build_master_content(
            manifest,
            partition_spec=partition_spec,
            expansion_policy=expansion_policy,
            expansion_bounds=expansion_bounds,
            binding_policy=binding_policy,
            acquisition_policy=acquisition_policy,
            operator_store_bindings=operator_store_bindings,
            checkpoint_directory=checkpoint_directory,
        )
        _strict_json(content)
        mapping = {
            "result_id": semantic_id(COHORT_CANDIDATE_MASTER_VERSION, content),
            **content,
        }
        raw = (canonical_json(mapping) + "\n").encode("utf-8")
    except CohortCandidateMasterError:
        raise
    except (
        AttributeError,
        CandidateExpansionError,
        CandidateExpansionAcquisitionError,
        CandidateExpansionSourceBindingError,
        CandidatePartitionError,
        CohortCandidatePartitionError,
        DomainValidationError,
        TypeError,
        ValueError,
        OverflowError,
        RecursionError,
    ) as exc:
        raise CohortCandidateMasterError("master dry replay failed closed") from exc
    if len(raw) > MAX_MASTER_RESULT_BYTES:
        raise CohortCandidateMasterError("master result exceeds its byte bound")
    return raw


def render_cohort_candidate_master_dry_run_from_files(
    manifest_path: Path,
    *,
    partition_spec_path: Path,
    checkpoint_directory: Path,
    expansion_policy_path: Path | None = None,
    binding_policy_path: Path | None = None,
    acquisition_policy_path: Path | None = None,
    operator_store_bindings_path: Path | None = None,
) -> bytes:
    """Strict file-input entrypoint; all output remains in memory/stdout."""

    _validate_checkpoint_directory(checkpoint_directory)
    manifest = load_cohort_manifest(manifest_path)
    partition_spec = load_cohort_candidate_partition_spec(partition_spec_path)
    expansion_policy = (
        DEFAULT_CANDIDATE_EXPANSION_POLICY
        if expansion_policy_path is None
        else load_candidate_expansion_policy(expansion_policy_path)
    )
    binding_policy = (
        CandidateExpansionSourceBindingPolicy()
        if binding_policy_path is None
        else load_candidate_expansion_source_binding_policy(binding_policy_path)
    )
    acquisition_policy = (
        DEFAULT_CANDIDATE_EXPANSION_ACQUISITION_POLICY
        if acquisition_policy_path is None
        else load_candidate_expansion_acquisition_policy(acquisition_policy_path)
    )
    bindings = (
        None
        if operator_store_bindings_path is None
        else load_candidate_expansion_operator_store_bindings(
            operator_store_bindings_path
        )
    )
    return render_cohort_candidate_master_dry_run_bytes(
        manifest,
        partition_spec=partition_spec,
        checkpoint_directory=checkpoint_directory,
        expansion_policy=expansion_policy,
        binding_policy=binding_policy,
        acquisition_policy=acquisition_policy,
        operator_store_bindings=bindings,
    )


def validate_cohort_candidate_master_dry_run_bytes(
    raw: bytes,
    manifest: CohortManifest,
    *,
    partition_spec: CohortCandidatePartitionSpec,
    checkpoint_directory: Path,
    expansion_policy: CandidateExpansionPolicy = DEFAULT_CANDIDATE_EXPANSION_POLICY,
    expansion_bounds: CandidateExpansionBounds = CandidateExpansionBounds(),
    binding_policy: CandidateExpansionSourceBindingPolicy = CandidateExpansionSourceBindingPolicy(),
    acquisition_policy: CandidateExpansionAcquisitionPolicy = (
        DEFAULT_CANDIDATE_EXPANSION_ACQUISITION_POLICY
    ),
    operator_store_bindings: Mapping[str, Path] | None = None,
) -> bytes:
    """Independently replay and compare bytes; callers should not double-call it."""

    if not isinstance(raw, bytes) or not 1 <= len(raw) <= MAX_MASTER_RESULT_BYTES:
        raise CohortCandidateMasterError("master result bytes exceed their bound")
    if not raw.endswith(b"\n") or raw.count(b"\n") != 1:
        raise CohortCandidateMasterError("master result must be one canonical JSON line")
    try:
        parsed = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_strict_object,
            parse_constant=_reject_constant,
            parse_int=_bounded_int,
        )
        _strict_json(parsed)
        if not isinstance(parsed, dict) or set(parsed) != _MASTER_RESULT_KEYS:
            raise CohortCandidateMasterError("master result shape is invalid")
        if parsed.get("contract_version") != COHORT_CANDIDATE_MASTER_VERSION:
            raise CohortCandidateMasterError("master result version is invalid")
        _require_semantic_identifier(
            parsed.get("result_id"),
            COHORT_CANDIDATE_MASTER_VERSION,
        )
        _require_semantic_identifier(
            parsed.get("decision_id"),
            COHORT_CANDIDATE_MASTER_DECISION_VERSION,
        )
        if (canonical_json(parsed) + "\n").encode("utf-8") != raw:
            raise CohortCandidateMasterError("master result bytes are not canonical")
    except CohortCandidateMasterError:
        raise
    except (UnicodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise CohortCandidateMasterError("master result is invalid JSON") from exc
    replayed = render_cohort_candidate_master_dry_run_bytes(
        manifest,
        partition_spec=partition_spec,
        checkpoint_directory=checkpoint_directory,
        expansion_policy=expansion_policy,
        expansion_bounds=expansion_bounds,
        binding_policy=binding_policy,
        acquisition_policy=acquisition_policy,
        operator_store_bindings=operator_store_bindings,
    )
    if raw != replayed:
        raise CohortCandidateMasterError("master result differs from complete replay")
    return replayed
