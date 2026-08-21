from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
import hashlib
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from probability_lab import cohort_candidate_inventory as cohort_inventory
from probability_lab.canonical import semantic_id
from probability_lab.candidate_inventory import (
    CandidateInventoryError,
    build_game_candidate_inventory,
    render_game_candidate_inventory_bytes,
    write_game_candidate_inventory,
)
from test_candidate_inventory import MANIFEST_ID, _acquisitions


class CohortCandidateInventoryTests(unittest.TestCase):
    def test_rebuild_requires_identity_bound_profile_replay(self) -> None:
        profile_batch = SimpleNamespace()
        profile = SimpleNamespace(profile_batch=profile_batch)
        unrelated = SimpleNamespace(artifact=SimpleNamespace())
        manifest = SimpleNamespace(
            analysis=SimpleNamespace(opening_corpus_id="corpus:a"),
            players=(SimpleNamespace(username="alpha"),),
        )
        book = SimpleNamespace(corpus_id="corpus:a")
        with (
            patch.object(cohort_inventory, "CohortManifest", object),
            patch.object(cohort_inventory, "OpeningBook", object),
            patch.object(
                cohort_inventory,
                "build_cohort_player_profile_evidence",
                return_value=profile,
            ),
            patch.object(
                cohort_inventory,
                "_capture_player_profile_evidence_replay_witnesses",
                return_value=nullcontext([unrelated]),
            ),
        ):
            with self.assertRaisesRegex(
                cohort_inventory.CohortCandidateInventoryError,
                "one exact lexical source replay",
            ):
                cohort_inventory._rebuild_cohort_game_candidate_inventory(
                    manifest,
                    opening_book=book,
                )

    def test_profile_content_ids_are_materialized_once_per_player(self) -> None:
        counters = {
            "artifact_id": 0,
            "batch_id": 0,
            "partition_id": 0,
            "selection_id": 0,
        }
        lineages = tuple(
            SimpleNamespace(
                source_game_id=game_id,
                move_evidence_id=f"move:{index:064x}",
                classification_evidence_id=f"classification:{index:064x}",
            )
            for index, game_id in enumerate(("game:a", "game:b"), start=1)
        )
        partitions = tuple(
            SimpleNamespace(source_game_id=item.source_game_id)
            for item in lineages
        )

        class Selection:
            source_run_ids = ("run:a",)

            @property
            def selection_id(self):
                counters["selection_id"] += 1
                return "selection:" + "1" * 64

        class RatedPartition:
            entries = partitions

            @property
            def partition_id(self):
                counters["partition_id"] += 1
                return "partition:" + "2" * 64

        class Batch:
            verified_lineage = lineages
            rated_partition = RatedPartition()
            selection = Selection()
            bounds = SimpleNamespace(replay_bounds=lambda: Mock())

            @property
            def batch_id(self):
                counters["batch_id"] += 1
                return "batch:" + "3" * 64

        class Artifact:
            profile_batch = Batch()

            @property
            def artifact_id(self):
                counters["artifact_id"] += 1
                return "artifact:" + "4" * 64

        analyses = tuple(
            SimpleNamespace(game=SimpleNamespace(source_game_id=item.source_game_id))
            for item in lineages
        )
        artifact = Artifact()
        move_by_game = {item.source_game_id: object() for item in lineages}
        classification_by_game = {
            item.source_game_id: object() for item in lineages
        }
        replay = SimpleNamespace(
            artifact=artifact,
            runs=(SimpleNamespace(run_id="run:a", games=analyses),),
            derived_by_key=lambda: {
                ("run:a", item.source_game_id): (
                    move_by_game[item.source_game_id],
                    classification_by_game[item.source_game_id],
                )
                for item in lineages
            },
        )
        manifest = SimpleNamespace(
            manifest_id=MANIFEST_ID,
            analysis=SimpleNamespace(opening_corpus_id="corpus:a"),
            players=(
                SimpleNamespace(username="alpha", store_path=Path("/tmp/alpha.sqlite3")),
            ),
        )
        book = SimpleNamespace(corpus_id="corpus:a")
        expected = object()
        with (
            patch.object(cohort_inventory, "CohortManifest", object),
            patch.object(cohort_inventory, "OpeningBook", object),
            patch.object(
                cohort_inventory,
                "build_cohort_player_profile_evidence",
                return_value=artifact,
            ),
            patch.object(
                cohort_inventory,
                "_capture_player_profile_evidence_replay_witnesses",
                return_value=nullcontext([replay]),
            ),
            patch.object(
                cohort_inventory,
                "CandidateAcquisition",
                side_effect=lambda **kwargs: SimpleNamespace(**kwargs),
            ) as acquisition,
            patch.object(
                cohort_inventory,
                "_rebuild_game_candidate_inventory_from_validated_acquisitions",
                return_value=expected,
            ),
        ):
            observed = cohort_inventory._rebuild_cohort_game_candidate_inventory(
                manifest,
                opening_book=book,
            )

        self.assertIs(expected, observed)
        self.assertEqual(
            {
                "artifact_id": 1,
                "batch_id": 1,
                "partition_id": 1,
                "selection_id": 1,
            },
            counters,
        )
        self.assertEqual(2, acquisition.call_count)
        self.assertEqual(
            acquisition.call_args_list[0].kwargs["source_profile_artifact_id"],
            acquisition.call_args_list[1].kwargs["source_profile_artifact_id"],
        )

    def test_dry_run_rebuilds_profiles_and_performs_zero_publication_writes(self) -> None:
        manifest_id = semantic_id("chess-cohort-manifest-v1", {"fixture": True})
        corpus_id = semantic_id("opening-corpus-v1", {"fixture": True})
        players = (
            SimpleNamespace(username="alpha", store_path=Path("/tmp/alpha.sqlite3")),
            SimpleNamespace(username="beta", store_path=Path("/tmp/beta.sqlite3")),
        )
        manifest = SimpleNamespace(
            manifest_id=manifest_id,
            analysis=SimpleNamespace(opening_corpus_id=corpus_id),
            players=players,
            output_directory=Path("/tmp").resolve(),
        )
        book = SimpleNamespace(corpus_id=corpus_id)
        profile = SimpleNamespace(
            profile_batch=SimpleNamespace(
                verified_lineage=(),
                rated_partition=SimpleNamespace(entries=()),
                selection=SimpleNamespace(source_run_ids=()),
                bounds=SimpleNamespace(replay_bounds=lambda: Mock()),
            )
        )
        replay = SimpleNamespace(
            artifact=profile,
            runs=(),
            derived_by_key=lambda: {},
        )
        inventory = SimpleNamespace(
            inventory_id=semantic_id("chess-game-candidate-inventory-v1", {"fixture": True}),
            manifest_id=manifest_id,
            coverage=SimpleNamespace(to_mapping=lambda: {}),
        )
        inventory._unchecked_to_mapping = lambda: {
            "inventory_id": inventory.inventory_id,
            "fixture": True,
        }
        with (
            patch.object(cohort_inventory, "CohortManifest", object),
            patch.object(cohort_inventory, "OpeningBook", object),
            patch.object(cohort_inventory, "GameCandidateInventory", object),
            patch.object(
                cohort_inventory,
                "build_cohort_player_profile_evidence",
                return_value=profile,
            ) as build_profile,
            patch.object(
                cohort_inventory,
                "_capture_player_profile_evidence_replay_witnesses",
                side_effect=lambda: nullcontext([replay]),
            ),
            patch.object(
                cohort_inventory,
                "_rebuild_game_candidate_inventory_from_validated_acquisitions",
                return_value=inventory,
            ) as build_inventory,
            patch.object(
                cohort_inventory,
                "render_game_candidate_inventory_bytes",
                side_effect=AssertionError("trusted builder must not replay render"),
            ) as render_inventory,
            patch.object(cohort_inventory, "validate_game_candidate_inventory"),
            patch.object(
                cohort_inventory,
                "validate_game_candidate_inventory_bytes",
                side_effect=AssertionError("dry run must not replay serialized bytes"),
            ) as validate_bytes,
            patch.object(cohort_inventory, "write_game_candidate_inventory") as write,
        ):
            result = cohort_inventory.build_cohort_game_candidate_inventory(
                manifest,
                opening_book=book,
            )

            self.assertEqual("dry-run-read-only", result.mode)
            self.assertEqual("not-requested", result.file_receipt.status)
            self.assertFalse(result.write_output)

        self.assertEqual(2, build_profile.call_count)
        build_inventory.assert_called_once()
        self.assertEqual((), build_inventory.call_args.args[0])
        render_inventory.assert_not_called()
        validate_bytes.assert_not_called()
        write.assert_not_called()

    def test_file_entrypoint_loads_strict_manifest_and_forwards_explicit_write(self) -> None:
        path = Path("/tmp/manifest.json")
        manifest = Mock()
        result = Mock()
        with (
            patch.object(
                cohort_inventory,
                "load_cohort_manifest",
                return_value=manifest,
            ) as load,
            patch.object(
                cohort_inventory,
                "build_cohort_game_candidate_inventory",
                return_value=result,
            ) as build,
        ):
            observed = cohort_inventory.build_cohort_game_candidate_inventory_from_file(
                path,
                write_output=True,
            )
        self.assertIs(result, observed)
        load.assert_called_once_with(path)
        self.assertIs(manifest, build.call_args.args[0])
        self.assertTrue(build.call_args.kwargs["write_output"])

    def test_file_receipt_and_result_dtos_reject_forged_claims(self) -> None:
        with self.assertRaises(cohort_inventory.CohortCandidateInventoryError):
            cohort_inventory.CohortCandidateFileReceipt(
                path=Path("relative.json"),
                status="not-requested",
                sha256="0" * 64,
                byte_count=1,
            )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            inventory = build_game_candidate_inventory(
                _acquisitions(root / "lab.sqlite3"),
                manifest_id=MANIFEST_ID,
            )
            raw = render_game_candidate_inventory_bytes(inventory)
            path = root / (
                "candidate-inventory-"
                f"{inventory.inventory_id.rsplit(':', 1)[1]}.json"
            )
            forged = cohort_inventory.CohortCandidateFileReceipt(
                path=path,
                status="not-requested",
                sha256="0" * 64,
                byte_count=1,
            )
            with self.assertRaisesRegex(
                cohort_inventory.CohortCandidateInventoryError,
                "digest/size",
            ):
                cohort_inventory.CohortCandidateInventoryResult(
                    manifest_id=MANIFEST_ID,
                    inventory=inventory,
                    file_receipt=forged,
                    write_output=False,
                )
        with self.assertRaises(cohort_inventory.CohortCandidateInventoryError):
            cohort_inventory.CohortCandidateFileReceipt(
                path=Path("/tmp/candidate-inventory-invalid.json"),
                status="published",
                sha256="0" * 64,
                byte_count=1,
            )

    def test_public_result_does_not_authenticate_fake_manifest_or_missing_store(self) -> None:
        fake_manifest_id = semantic_id(
            "chess-cohort-manifest-v1",
            {"format_valid_but_not_loaded": True},
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            nonexistent = root / "missing" / "invented.sqlite3"
            acquisitions = tuple(
                replace(
                    item,
                    manifest_id=fake_manifest_id,
                    store_path=nonexistent,
                )
                for item in _acquisitions(root / "real-fixture.sqlite3")
            )
            inventory = build_game_candidate_inventory(
                acquisitions,
                manifest_id=fake_manifest_id,
            )
            raw = render_game_candidate_inventory_bytes(inventory)
            file_receipt = cohort_inventory.CohortCandidateFileReceipt(
                path=root
                / (
                    "candidate-inventory-"
                    f"{inventory.inventory_id.rsplit(':', 1)[1]}.json"
                ),
                status="not-requested",
                sha256=hashlib.sha256(raw).hexdigest(),
                byte_count=len(raw),
            )
            result = cohort_inventory.CohortCandidateInventoryResult(
                manifest_id=fake_manifest_id,
                inventory=inventory,
                file_receipt=file_receipt,
                write_output=False,
            )

        trust = result.to_mapping()["source_trust"]
        self.assertEqual(fake_manifest_id, trust["declared_manifest_id"])
        self.assertFalse(trust["external_manifest_store_origin_authenticated"])
        self.assertTrue(trust["retained_typed_evidence_replay_validated"])
        self.assertEqual(
            "public-result-dto-retains-no-authenticated-manifest-store-receipt",
            trust["external_origin_authentication_reason"],
        )
        self.assertNotIn("canonical_source_replay_validated", trust)
        self.assertNotIn("profiles_rebuilt_from_frozen_manifest", trust)

    def test_publication_claim_requires_verified_file_and_canonical_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            inventory = build_game_candidate_inventory(
                _acquisitions(root / "lab.sqlite3"),
                manifest_id=MANIFEST_ID,
            )
            raw = render_game_candidate_inventory_bytes(inventory)
            output = root / (
                "candidate-inventory-"
                f"{inventory.inventory_id.rsplit(':', 1)[1]}.json"
            )
            receipt = {
                "path": output,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "byte_count": len(raw),
            }
            with self.assertRaisesRegex(
                cohort_inventory.CohortCandidateInventoryError,
                "verified direct file",
            ):
                cohort_inventory.CohortCandidateFileReceipt(
                    status="verified-present",
                    **receipt,
                )

            arbitrary = b"arbitrary mode-0600 bytes, not an inventory\n"
            output.write_bytes(arbitrary)
            output.chmod(0o600)
            arbitrary_receipt = cohort_inventory.CohortCandidateFileReceipt(
                path=output,
                status="verified-present",
                sha256=hashlib.sha256(arbitrary).hexdigest(),
                byte_count=len(arbitrary),
            )
            receipt_mapping = arbitrary_receipt.to_mapping()
            self.assertNotIn("inventory_id", receipt_mapping)
            self.assertFalse(
                hasattr(cohort_inventory, "CohortCandidatePublication")
            )
            self.assertFalse(hasattr(arbitrary_receipt, "publication_id"))
            self.assertRegex(
                arbitrary_receipt.receipt_id,
                r"^cohort-candidate-file-receipt-v1:[0-9a-f]{64}$",
            )
            with self.assertRaisesRegex(
                cohort_inventory.CohortCandidateInventoryError,
                "digest/size",
            ):
                cohort_inventory.CohortCandidateInventoryResult(
                    manifest_id=MANIFEST_ID,
                    inventory=inventory,
                    file_receipt=arbitrary_receipt,
                    write_output=True,
                )

            output.write_bytes(b"x" * len(raw))
            output.chmod(0o600)
            with self.assertRaisesRegex(
                cohort_inventory.CohortCandidateInventoryError,
                "verified direct file",
            ):
                cohort_inventory.CohortCandidateFileReceipt(
                    status="verified-present",
                    **receipt,
                )

            output.write_bytes(raw)
            output.chmod(0o600)
            for unsupported_status in ("created", "reused"):
                with self.subTest(status=unsupported_status):
                    with self.assertRaisesRegex(
                        cohort_inventory.CohortCandidateInventoryError,
                        "unsupported",
                    ):
                        cohort_inventory.CohortCandidateFileReceipt(
                            status=unsupported_status,
                            **receipt,
                        )

            output.unlink()
            writer_result = write_game_candidate_inventory(output, inventory)
            file_receipt = cohort_inventory._completed_file_receipt(
                writer_result
            )
            result = cohort_inventory.CohortCandidateInventoryResult(
                manifest_id=MANIFEST_ID,
                inventory=inventory,
                file_receipt=file_receipt,
                write_output=True,
            )
            self.assertEqual("canonical-inventory-publication", result.mode)
            self.assertEqual("verified-present", result.file_receipt.status)
            output_mapping = result.to_mapping()["output"]
            self.assertTrue(output_mapping["write_requested"])
            self.assertIn("file_receipt_id", output_mapping)
            self.assertNotIn("publication_id", output_mapping)

    def test_object_new_cannot_bypass_public_publication_claim_validation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            inventory = build_game_candidate_inventory(
                _acquisitions(root / "lab.sqlite3"),
                manifest_id=MANIFEST_ID,
            )
            raw = render_game_candidate_inventory_bytes(inventory)
            nonexistent = root / (
                "candidate-inventory-"
                f"{inventory.inventory_id.rsplit(':', 1)[1]}.json"
            )
            file_receipt = object.__new__(
                cohort_inventory.CohortCandidateFileReceipt
            )
            for name, value in {
                "path": nonexistent,
                "status": "verified-present",
                "sha256": hashlib.sha256(raw).hexdigest(),
                "byte_count": len(raw),
            }.items():
                object.__setattr__(file_receipt, name, value)

            with self.assertRaisesRegex(
                cohort_inventory.CohortCandidateInventoryError,
                "verified direct file",
            ):
                file_receipt.to_mapping()
            with self.assertRaisesRegex(
                cohort_inventory.CohortCandidateInventoryError,
                "verified direct file",
            ):
                _ = file_receipt.receipt_id

            result = object.__new__(cohort_inventory.CohortCandidateInventoryResult)
            for name, value in {
                "manifest_id": MANIFEST_ID,
                "inventory": inventory,
                "file_receipt": file_receipt,
                "write_output": True,
            }.items():
                object.__setattr__(result, name, value)

            for public_claim in (
                lambda: result.to_mapping(),
                lambda: result.result_id,
                lambda: result.mode,
            ):
                with self.assertRaisesRegex(
                    cohort_inventory.CohortCandidateInventoryError,
                    "verified direct file",
                ):
                    public_claim()
            self.assertFalse(nonexistent.exists())
