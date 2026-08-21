"""Frozen-cohort orchestration for the public candidate inventory.

This module is intentionally thin.  It rebuilds typed evidence from the exact
manifest and source stores, then delegates game deduplication, chronology, and
coverage arithmetic to :mod:`probability_lab.candidate_inventory`.  Previously
exported profile or training JSON is never an origin authority.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.candidate_inventory import (
    CANDIDATE_INVENTORY_CONTRACT_VERSION,
    CandidateAcquisition,
    CandidateInventoryBounds,
    CandidateInventoryError,
    _CandidateWriteOutcome,
    _rebuild_game_candidate_inventory_from_validated_acquisitions,
    GameCandidateInventory,
    render_game_candidate_inventory_bytes,
    validate_candidate_publication_receipt,
    validate_game_candidate_inventory,
    validate_game_candidate_inventory_bytes,
    write_game_candidate_inventory,
)
from probability_lab.cohort import (
    CohortManifest,
    build_cohort_player_profile_evidence,
    load_cohort_manifest,
)
from probability_lab.domain import DomainValidationError
from probability_lab.opening_classification import (
    OpeningBook,
    load_bundled_lichess_openings,
)
from probability_lab.profile_evidence import (
    _capture_player_profile_evidence_replay_witnesses,
)


COHORT_CANDIDATE_INVENTORY_WORKFLOW_VERSION = (
    "frozen-cohort-game-candidate-inventory-v1"
)


class CohortCandidateInventoryError(DomainValidationError):
    """The manifest cannot produce one exact public candidate inventory."""


@dataclass(frozen=True, slots=True)
class CohortCandidateFileReceipt:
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
            raise CohortCandidateInventoryError(
                "publication path must be absolute and canonical"
            )
        if self.status not in {"not-requested", "verified-present"}:
            raise CohortCandidateInventoryError("publication status is unsupported")
        if not isinstance(self.sha256, str) or re.fullmatch(
            r"[0-9a-f]{64}", self.sha256
        ) is None:
            raise CohortCandidateInventoryError("publication sha256 is malformed")
        if (
            isinstance(self.byte_count, bool)
            or not isinstance(self.byte_count, int)
            or not 1 <= self.byte_count <= 128 * 1024 * 1024
        ):
            raise CohortCandidateInventoryError("publication byte_count is invalid")
        if self.status == "verified-present":
            try:
                validate_candidate_publication_receipt(
                    self.path,
                    expected_sha256=self.sha256,
                    expected_byte_count=self.byte_count,
                )
            except CandidateInventoryError as exc:
                raise CohortCandidateInventoryError(
                    "publication status requires a verified direct file receipt"
                ) from exc

    @property
    def receipt_id(self) -> str:
        self.__post_init__()
        return self._unchecked_receipt_id

    @property
    def _unchecked_receipt_id(self) -> str:
        return semantic_id(
            "cohort-candidate-file-receipt-v1",
            self._unchecked_to_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        self.__post_init__()
        return self._unchecked_to_mapping()

    def _unchecked_to_mapping(self) -> dict[str, object]:
        return {
            "byte_count": self.byte_count,
            "path": str(self.path),
            "sha256": self.sha256,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class CohortCandidateInventoryResult:
    manifest_id: str
    inventory: GameCandidateInventory
    file_receipt: CohortCandidateFileReceipt
    write_output: bool

    def __post_init__(self) -> None:
        if not isinstance(self.manifest_id, str) or re.fullmatch(
            r"chess-cohort-manifest-v1:[0-9a-f]{64}", self.manifest_id
        ) is None:
            raise CohortCandidateInventoryError("result manifest_id is malformed")
        if not isinstance(self.inventory, GameCandidateInventory):
            raise CohortCandidateInventoryError("result inventory must be typed")
        if not isinstance(self.file_receipt, CohortCandidateFileReceipt):
            raise CohortCandidateInventoryError("result file receipt must be typed")
        self.file_receipt.__post_init__()
        if type(self.write_output) is not bool:
            raise CohortCandidateInventoryError("result write_output must be boolean")
        if self.inventory.manifest_id != self.manifest_id:
            raise CohortCandidateInventoryError(
                "result manifest/inventory identities disagree"
            )
        expected_statuses = {"verified-present"} if self.write_output else {"not-requested"}
        if self.file_receipt.status not in expected_statuses:
            raise CohortCandidateInventoryError(
                "result publication status disagrees with write permission"
            )
        try:
            validate_game_candidate_inventory(self.inventory)
        except CandidateInventoryError as exc:
            raise CohortCandidateInventoryError(
                "result inventory failed complete retained-source replay"
            ) from exc
        inventory_mapping = self.inventory._unchecked_to_mapping()
        inventory_id = inventory_mapping["inventory_id"]
        if not isinstance(inventory_id, str):
            raise CohortCandidateInventoryError(
                "result inventory identity is malformed"
            )
        expected_name = f"candidate-inventory-{inventory_id.rsplit(':', 1)[1]}.json"
        if self.file_receipt.path.name != expected_name:
            raise CohortCandidateInventoryError(
                "result publication path disagrees with inventory identity"
            )
        raw = (canonical_json(inventory_mapping) + "\n").encode("utf-8")
        if (
            self.file_receipt.sha256 != hashlib.sha256(raw).hexdigest()
            or self.file_receipt.byte_count != len(raw)
        ):
            raise CohortCandidateInventoryError(
                "result publication digest/size disagree with canonical inventory"
            )
        if self.write_output:
            try:
                published = validate_candidate_publication_receipt(
                    self.file_receipt.path,
                    expected_sha256=self.file_receipt.sha256,
                    expected_byte_count=self.file_receipt.byte_count,
                )
                validate_game_candidate_inventory_bytes(
                    published,
                    replayed=self.inventory,
                )
            except CandidateInventoryError as exc:
                raise CohortCandidateInventoryError(
                    "result publication is not a verified canonical direct file"
                ) from exc

    @property
    def result_id(self) -> str:
        self.__post_init__()
        return semantic_id(
            "cohort-candidate-inventory-result-v1",
            self._unchecked_to_mapping(),
        )

    @property
    def mode(self) -> str:
        self.__post_init__()
        return self._unchecked_mode

    @property
    def _unchecked_mode(self) -> str:
        return "canonical-inventory-publication" if self.write_output else "dry-run-read-only"

    def to_mapping(self) -> dict[str, object]:
        self.__post_init__()
        return self._unchecked_to_mapping()

    def _unchecked_to_mapping(self) -> dict[str, object]:
        coverage = self.inventory.coverage
        return {
            "inventory": {
                "contract_version": CANDIDATE_INVENTORY_CONTRACT_VERSION,
                "coverage": coverage.to_mapping(),
                "inventory_id": self.inventory._unchecked_inventory_id,
            },
            "manifest_id": self.manifest_id,
            "mode": self._unchecked_mode,
            "output": {
                "file_receipt_id": self.file_receipt._unchecked_receipt_id,
                "write_requested": self.write_output,
                **self.file_receipt._unchecked_to_mapping(),
            },
            "permissions": {
                "calibration_rows_constructed": False,
                "database_writes": False,
                "derived_writes": False,
                "engine_process_started": False,
                "fit_performed": False,
                "holdout_consumed": False,
                "network_requests": 0,
                "output_write_permission": self.write_output,
                "scoring_performed": False,
            },
            "source_trust": {
                "declared_manifest_id": self.manifest_id,
                "external_manifest_store_origin_authenticated": False,
                "external_origin_authentication_reason": (
                    "public-result-dto-retains-no-authenticated-manifest-store-receipt"
                ),
                "retained_typed_evidence_replay_validated": True,
            },
            "workflow_version": COHORT_CANDIDATE_INVENTORY_WORKFLOW_VERSION,
        }


def _planned_file_receipt(
    path: Path,
    raw: bytes,
) -> CohortCandidateFileReceipt:
    return CohortCandidateFileReceipt(
        path=path,
        status="not-requested",
        sha256=hashlib.sha256(raw).hexdigest(),
        byte_count=len(raw),
    )


def _completed_file_receipt(value: _CandidateWriteOutcome) -> CohortCandidateFileReceipt:
    return CohortCandidateFileReceipt(
        path=value.path,
        status="verified-present",
        sha256=value.sha256,
        byte_count=value.byte_count,
    )


def _rebuild_cohort_game_candidate_inventory(
    manifest: CohortManifest,
    *,
    opening_book: OpeningBook | None = None,
    bounds: CandidateInventoryBounds = CandidateInventoryBounds(),
) -> GameCandidateInventory:
    """Return one freshly rebuilt inventory for this private call stack.

    Cohort wrappers use this seam to avoid constructing and then validating an
    intermediate publication result that is never emitted.  The returned DTO
    carries no reusable trust witness: every public mapping, ID, renderer, and
    result boundary still performs its own complete retained-source replay.
    """

    if not isinstance(manifest, CohortManifest):
        raise CohortCandidateInventoryError("manifest must be CohortManifest")
    if not isinstance(bounds, CandidateInventoryBounds):
        raise CohortCandidateInventoryError("bounds must be CandidateInventoryBounds")
    bounds.__post_init__()
    book = opening_book or load_bundled_lichess_openings()
    if book.corpus_id != manifest.analysis.opening_corpus_id:
        raise CohortCandidateInventoryError("opening corpus differs from frozen manifest")

    acquisitions: list[CandidateAcquisition] = []
    for player in manifest.players:
        with _capture_player_profile_evidence_replay_witnesses() as captured_replays:
            artifact = build_cohort_player_profile_evidence(
                manifest,
                player.username,
                opening_book=book,
            )
            matching_replays = tuple(
                item
                for item in captured_replays
                if item.artifact is artifact
            )
            if len(matching_replays) != 1:
                raise CohortCandidateInventoryError(
                    "profile build did not retain one exact lexical source replay"
                )
            replay = matching_replays[0]
        lineage_by_game = {
            item.source_game_id: item
            for item in artifact.profile_batch.verified_lineage
        }
        partition_by_game = {
            item.source_game_id: item
            for item in artifact.profile_batch.rated_partition.entries
        }
        derived_by_key = replay.derived_by_key()
        profile_receipt_ids: tuple[str, str, str, str] | None = None
        consumed_keys: set[tuple[str, str]] = set()
        for run in replay.runs:
            for analysis in run.games:
                if profile_receipt_ids is None:
                    # These content IDs bind the same immutable player-profile
                    # artifact for every game in this source.  Recomputing the
                    # full profile mapping per game was pure duplicate work.
                    profile_receipt_ids = (
                        artifact.artifact_id,
                        artifact.profile_batch.batch_id,
                        artifact.profile_batch.selection.selection_id,
                        artifact.profile_batch.rated_partition.partition_id,
                    )
                (
                    source_profile_artifact_id,
                    source_profile_batch_id,
                    source_profile_selection_id,
                    source_rated_partition_id,
                ) = profile_receipt_ids
                game_id = analysis.game.source_game_id
                key = (run.run_id, game_id)
                try:
                    lineage = lineage_by_game[game_id]
                    partition_entry = partition_by_game[game_id]
                    move, classification = derived_by_key[key]
                except KeyError as exc:
                    raise CohortCandidateInventoryError(
                        "profile replay is absent from complete verified lineage"
                    ) from exc
                consumed_keys.add(key)
                acquisitions.append(
                    CandidateAcquisition(
                        manifest_id=manifest.manifest_id,
                        cohort_username=player.username,
                        store_path=player.store_path,
                        source_profile_artifact_id=source_profile_artifact_id,
                        source_profile_batch_id=source_profile_batch_id,
                        source_profile_selection_id=source_profile_selection_id,
                        source_rated_partition_id=source_rated_partition_id,
                        run=run,
                        analysis=analysis,
                        profile_lineage=lineage,
                        rated_partition_entry=partition_entry,
                        move=move,
                        classification=classification,
                    )
                )
                if len(acquisitions) > bounds.max_acquisitions:
                    raise CohortCandidateInventoryError(
                        "manifest acquisitions exceed the selected bound"
                    )
        if consumed_keys != set(derived_by_key):
            raise CohortCandidateInventoryError(
                "profile lexical replay contains unconsumed derived evidence"
            )
    # Every item was constructed as a frozen CandidateAcquisition in this
    # lexical call and therefore completed its full post-init source replay.
    # The private inventory derivation preserves one physical rebuild without
    # repeating that same expensive validation immediately afterward.
    return _rebuild_game_candidate_inventory_from_validated_acquisitions(
        tuple(acquisitions),
        manifest_id=manifest.manifest_id,
        bounds=bounds,
    )


def build_cohort_game_candidate_inventory(
    manifest: CohortManifest,
    *,
    write_output: bool = False,
    opening_book: OpeningBook | None = None,
    bounds: CandidateInventoryBounds = CandidateInventoryBounds(),
) -> CohortCandidateInventoryResult:
    """Rebuild every selected source and audit the canonical game universe."""

    if type(write_output) is not bool:
        raise CohortCandidateInventoryError("write_output must be boolean")
    inventory = _rebuild_cohort_game_candidate_inventory(
        manifest,
        opening_book=opening_book,
        bounds=bounds,
    )
    inventory_mapping = inventory._unchecked_to_mapping()
    raw = (canonical_json(inventory_mapping) + "\n").encode("utf-8")
    inventory_id = inventory_mapping["inventory_id"]
    if not isinstance(inventory_id, str):
        raise CohortCandidateInventoryError("built inventory identity is malformed")
    digest = inventory_id.rsplit(":", 1)[1]
    output_path = manifest.output_directory / f"candidate-inventory-{digest}.json"
    file_receipt = _planned_file_receipt(output_path, raw)
    if write_output:
        file_receipt = _completed_file_receipt(
            write_game_candidate_inventory(output_path, inventory)
        )
    return CohortCandidateInventoryResult(
        manifest_id=manifest.manifest_id,
        inventory=inventory,
        file_receipt=file_receipt,
        write_output=write_output,
    )


def build_cohort_game_candidate_inventory_from_file(
    manifest_path: Path,
    *,
    write_output: bool = False,
    bounds: CandidateInventoryBounds = CandidateInventoryBounds(),
) -> CohortCandidateInventoryResult:
    """Load one strict manifest and rebuild the inventory from its stores."""

    manifest = load_cohort_manifest(manifest_path)
    return build_cohort_game_candidate_inventory(
        manifest,
        write_output=write_output,
        bounds=bounds,
    )
