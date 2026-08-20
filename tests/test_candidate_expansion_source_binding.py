from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from probability_lab import candidate_expansion_source_binding as binding_module
from probability_lab.canonical import semantic_id
from probability_lab.candidate_expansion import build_candidate_expansion_plan
from probability_lab.candidate_inventory import build_game_candidate_inventory
from probability_lab.chesscom import (
    CHESSCOM_CLASSIFIER_VERSION,
    CHESSCOM_MONTH_JSON_PARSER_VERSION,
    CHESSCOM_MONTH_PGN_PARSER_VERSION,
    CHESSCOM_STRICT_BUNDLE_ASSESSOR_VERSION,
    CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION,
)
from probability_lab.chesscom_inventory import (
    TrustedChessComBundleInventory,
    TrustedChessComMonthBundle,
)
from probability_lab.candidate_expansion_source_binding import (
    CandidateExpansionSourceBindingBounds,
    CandidateExpansionSourceBindingError,
    CandidateExpansionSourceBindingPolicy,
    ExactBundleSelection,
    build_candidate_expansion_source_binding,
    build_candidate_expansion_source_binding_plan,
    build_exact_cohort_source_intent,
    load_candidate_expansion_operator_store_bindings,
    load_candidate_expansion_source_binding_policy,
    parse_candidate_expansion_source_binding_policy,
    render_candidate_expansion_source_binding_plan_bytes,
    validate_candidate_expansion_source_binding_plan_bytes,
    validate_candidate_expansion_source_binding_plan_file_receipt,
    write_candidate_expansion_source_binding_plan,
)
from test_candidate_inventory import MANIFEST_ID, _acquisitions
from test_candidate_expansion import _variant_acquisitions


def _source_plan(root: Path):
    return build_candidate_expansion_plan(
        build_game_candidate_inventory(_acquisitions(root / "inventory.sqlite3"), manifest_id=MANIFEST_ID)
    )


def _bundle(player_id: str, month: str, marker: str) -> TrustedChessComMonthBundle:
    year, number = int(month[:4]), int(month[-2:])
    json_id = "source-observation-v2:" + (marker * 64)[:64]
    pgn_marker = "b" if marker != "b" else "c"
    pgn_id = "source-observation-v2:" + (pgn_marker * 64)[:64]
    bundle_id = semantic_id(
        "chesscom-month-bundle-v2",
        {
            "json_acquisition_id": json_id,
            "json_parser_version": CHESSCOM_MONTH_JSON_PARSER_VERSION,
            "month": number,
            "pgn_acquisition_id": pgn_id,
            "pgn_parser_version": CHESSCOM_MONTH_PGN_PARSER_VERSION,
            "trust_contract_version": CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION,
            "username": player_id,
            "year": year,
        },
    )
    timestamp = datetime(2025, 2, 1, tzinfo=timezone.utc)
    return TrustedChessComMonthBundle(
        bundle_id=bundle_id,
        username=player_id,
        year=year,
        month=number,
        json_acquisition_id=json_id,
        pgn_acquisition_id=pgn_id,
        json_content_hash="c" * 64,
        pgn_content_hash="d" * 64,
        json_parser_version=CHESSCOM_MONTH_JSON_PARSER_VERSION,
        pgn_parser_version=CHESSCOM_MONTH_PGN_PARSER_VERSION,
        trust_contract_version=CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION,
        source_classifier_version=CHESSCOM_CLASSIFIER_VERSION,
        assessor_version=CHESSCOM_STRICT_BUNDLE_ASSESSOR_VERSION,
        created_at_utc=timestamp,
        json_retrieved_at_utc=timestamp,
        pgn_retrieved_at_utc=timestamp,
        game_count=1,
        bundle_dispositions=("candidate", "validated"),
        json_dispositions=("candidate", "validated"),
        pgn_dispositions=("candidate", "validated"),
    )


def _inventory(player_id: str, month: str, *bundles: TrustedChessComMonthBundle):
    year, number = int(month[:4]), int(month[-2:])
    return TrustedChessComBundleInventory(
        username=player_id,
        year=year,
        month=number,
        max_bundles=64,
        truncated=False,
        bundles=tuple(
            sorted(
                bundles,
                key=lambda item: (item.year, item.month, item.created_at_utc, item.bundle_id),
                reverse=True,
            )
        ),
    )


class CandidateExpansionSourceBindingTests(unittest.TestCase):
    def test_outcome_permutation_does_not_change_unbound_binding_plan_identity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            baseline = build_candidate_expansion_plan(
                build_game_candidate_inventory(
                    _variant_acquisitions(root / "baseline.sqlite3", flipped=False),
                    manifest_id=MANIFEST_ID,
                )
            )
            flipped = build_candidate_expansion_plan(
                build_game_candidate_inventory(
                    _variant_acquisitions(root / "flipped.sqlite3", flipped=True),
                    manifest_id=MANIFEST_ID,
                )
            )
            first = build_candidate_expansion_source_binding_plan(baseline)
            second = build_candidate_expansion_source_binding_plan(flipped)

        self.assertNotEqual(baseline.artifact_id, flipped.artifact_id)
        self.assertEqual(baseline.plan_id, flipped.plan_id)
        self.assertEqual(first.plan_id, second.plan_id)
        self.assertNotEqual(first.artifact_id, second.artifact_id)
        self.assertNotEqual(first.to_mapping(), second.to_mapping())
        first_mapping = first.to_mapping()
        self.assertEqual(
            first.policy.policy_id,
            first_mapping["policy_id"],
        )
        self.assertEqual(
            baseline.artifact_id,
            first_mapping["source_expansion_artifact_receipt"]["artifact_id"],
        )
        self.assertEqual(
            baseline.source_inventory.inventory_id,
            first_mapping["source_expansion_artifact_receipt"]["source_inventory_id"],
        )
        self.assertNotIn(
            "artifact_id",
            first._decision_mapping()["source_expansion_plan_receipt"],
        )

    def test_unbound_audit_is_canonical_and_excludes_frozen_months(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = _source_plan(root)
            plan = build_candidate_expansion_source_binding_plan(source)
            rendered = render_candidate_expansion_source_binding_plan_bytes(plan).decode()

        self.assertEqual(
            tuple(sorted((item.player_id, item.month) for item in plan.units)),
            tuple((item.player_id, item.month) for item in plan.units),
        )
        self.assertTrue(all(item.local_resolution_status == "store_unbound" for item in plan.units))
        self.assertNotIn(
            (source.frozen_player_months[0].player_id, source.frozen_player_months[0].month),
            {(item.player_id, item.month) for item in plan.units},
        )
        self.assertNotIn(str(root), rendered)
        self.assertIn("operator_store_binding_required", rendered)

    def test_local_single_and_multiple_bundles_require_explicit_selection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = _source_plan(root)
            selected = tuple(item for item in source.ranked_units if item.selection_status == "selected")
            first, second = selected
            one = _bundle(first.player_id, first.month, "a")
            two_a = _bundle(second.player_id, second.month, "b")
            two_b = _bundle(second.player_id, second.month, "e")
            paths = {
                first.player_id: root / "first.sqlite3",
                second.player_id: root / "second.sqlite3",
            }
            for path in paths.values():
                path.touch()

            def reader(_path, *, username, year, month, max_bundles):
                self.assertEqual(64, max_bundles)
                if username == first.player_id:
                    return _inventory(username, first.month, one)
                return _inventory(username, second.month, two_a, two_b)

            with patch.object(binding_module, "read_trusted_chesscom_bundle_inventory", side_effect=reader):
                plan = build_candidate_expansion_source_binding_plan(
                    source, operator_store_bindings=paths
                )

        statuses = {item.player_id: item.local_resolution_status for item in plan.units}
        self.assertEqual("exact_bundle_available_unselected", statuses[first.player_id])
        self.assertEqual("multiple_exact_bundles_ambiguous", statuses[second.player_id])
        self.assertTrue(
            any(
                "correction_or_revision" in blocker
                for item in plan.units
                for blocker in item.blockers
            )
        )

    def test_exact_selection_replays_and_converts_to_exact_intent_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = _source_plan(root)
            selected = tuple(item for item in source.ranked_units if item.selection_status == "selected")
            bundles = {
                item.player_id: _bundle(item.player_id, item.month, chr(ord("a") + index))
                for index, item in enumerate(selected)
            }
            policy = CandidateExpansionSourceBindingPolicy(
                exact_bundle_selections=tuple(
                    sorted(
                        (
                            ExactBundleSelection(item.player_id, item.month, bundles[item.player_id].bundle_id)
                            for item in selected
                        ),
                        key=lambda item: (item.player_id, item.month),
                    )
                )
            )
            paths = {item.player_id: root / f"{item.player_id}.sqlite3" for item in selected}
            for path in paths.values():
                path.touch()

            def reader(_path, *, username, year, month, max_bundles):
                unit = next(item for item in selected if item.player_id == username)
                return _inventory(username, unit.month, bundles[username])

            with patch.object(binding_module, "read_trusted_chesscom_bundle_inventory", side_effect=reader):
                plan = build_candidate_expansion_source_binding_plan(
                    source, policy=policy, operator_store_bindings=paths
                )
                result = build_candidate_expansion_source_binding(
                    source, policy=policy, operator_store_bindings=paths
                )
                intent = build_exact_cohort_source_intent(plan, operator_store_bindings=paths)
                mapping = result.to_mapping()
                rendered = render_candidate_expansion_source_binding_plan_bytes(plan).decode()

        self.assertTrue(all(item.local_resolution_status == "exact_bundle_selected" for item in plan.units))
        self.assertTrue(all(item.live_latest_months is None for item in intent.players))
        self.assertTrue(all(item.bundle_ids for item in intent.players))
        self.assertNotIn(str(root), rendered)
        self.assertNotIn(str(root), str(mapping))
        self.assertFalse(mapping["claim_boundary"]["exact_cohort_source_intent_emitted"])

    def test_input_order_and_store_relocation_do_not_change_portable_plan(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = _source_plan(root)
            one = _bundle("opponent-one", "2025-01", "a")
            two = _bundle("opponent-two", "2025-01", "b")
            policy = CandidateExpansionSourceBindingPolicy(
                exact_bundle_selections=(
                    ExactBundleSelection("opponent-one", "2025-01", one.bundle_id),
                    ExactBundleSelection("opponent-two", "2025-01", two.bundle_id),
                )
            )
            first_root, second_root = root / "first", root / "second"
            first_root.mkdir()
            second_root.mkdir()
            first_paths = {"opponent-two": first_root / "two.sqlite3", "opponent-one": first_root / "one.sqlite3"}
            second_paths = {"opponent-one": second_root / "one.sqlite3", "opponent-two": second_root / "two.sqlite3"}
            for path in (*first_paths.values(), *second_paths.values()):
                path.touch()

            def reader(_path, *, username, year, month, max_bundles):
                return _inventory(username, "2025-01", one if username == "opponent-one" else two)

            with patch.object(binding_module, "read_trusted_chesscom_bundle_inventory", side_effect=reader):
                first = build_candidate_expansion_source_binding_plan(source, policy=policy, operator_store_bindings=first_paths)
                second = build_candidate_expansion_source_binding_plan(source, policy=policy, operator_store_bindings=second_paths)
                first_id = first.plan_id
                second_id = second.plan_id
                first_mapping = first.to_mapping()
                second_mapping = second.to_mapping()
                rendered = render_candidate_expansion_source_binding_plan_bytes(first).decode()

        self.assertEqual(first_id, second_id)
        self.assertEqual(first_mapping, second_mapping)
        self.assertNotIn(str(first_root), rendered)

    def test_forged_plan_or_fake_path_cannot_emit_claims(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = _source_plan(root)
            plan = build_candidate_expansion_source_binding_plan(source)
            with self.assertRaises(CandidateExpansionSourceBindingError):
                plan.units[0].to_mapping()
            with self.assertRaises(CandidateExpansionSourceBindingError):
                _ = plan.units[0].unit_id
            forged_unit = replace(
                plan.units[0],
                known_overlap_target_game_ids=("chesscom-game-v1:" + "f" * 64,),
            )
            forged = replace(plan, units=(forged_unit, *plan.units[1:]))
            with self.assertRaises(CandidateExpansionSourceBindingError):
                forged.to_mapping()
            with self.assertRaises(CandidateExpansionSourceBindingError):
                build_candidate_expansion_source_binding_plan(
                    source,
                    operator_store_bindings={plan.units[0].player_id: root / "missing.sqlite3"},
                )

            bypassed = object.__new__(binding_module.CandidateExpansionSourceBindingPlan)
            for name, value in {
                "source_plan": source,
                "policy": plan.policy,
                "units": (forged_unit, *plan.units[1:]),
                "_operator_store_bindings": (),
                "contract_version": binding_module.CANDIDATE_EXPANSION_SOURCE_BINDING_PLAN_VERSION,
            }.items():
                object.__setattr__(bypassed, name, value)
            with self.assertRaises(CandidateExpansionSourceBindingError):
                bypassed.to_mapping()

            bypassed_result = object.__new__(
                binding_module.CandidateExpansionSourceBindingResult
            )
            object.__setattr__(bypassed_result, "plan", forged)
            with self.assertRaises(CandidateExpansionSourceBindingError):
                bypassed_result.to_mapping()
            with self.assertRaises(CandidateExpansionSourceBindingError):
                _ = bypassed_result.result_id

    def test_strict_json_byte_validation_rejects_adversarial_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            plan = build_candidate_expansion_source_binding_plan(_source_plan(Path(directory)))
            for raw in (
                b'{"x":1,"x":2}\n',
                b'{"x":NaN}\n',
                (b"[" * 40) + b"0" + (b"]" * 40) + b"\n",
                b'{"x":' + (b"9" * 5000) + b"}\n",
            ):
                with self.assertRaises(CandidateExpansionSourceBindingError):
                    validate_candidate_expansion_source_binding_plan_bytes(raw, replayed=plan)

    def test_low_policy_bounds_reject_raw_before_source_replay_or_render(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = _source_plan(Path(directory))
            policy = CandidateExpansionSourceBindingPolicy(
                bounds=CandidateExpansionSourceBindingBounds(
                    max_units=2,
                    max_candidate_bundles_per_unit=1,
                    max_artifact_bytes=1024,
                    max_json_depth=8,
                    max_collection_items=32,
                    max_text_bytes=128,
                )
            )
            plan = build_candidate_expansion_source_binding_plan(source, policy=policy)
            malformed = (
                b'{"x":"' + (b"a" * 1024) + b'"}\n',
                b'{"x":"' + (b"a" * 129) + b'"}\n',
                (b"[" * 10) + b"0" + (b"]" * 10) + b"\n",
                b'{"x":[' + b",".join(b"0" for _ in range(33)) + b"]}\n",
                b'{"units":[{},{},{}]}\n',
                b'{"units":[{"candidate_bundles":[{},{}]}]}\n',
                b'{"policy":{"exact_bundle_selections":[{},{},{}]}}\n',
                b'{"x":1,"x":2}\n',
                b'{"x":NaN}\n',
                b'{"x":' + (b"9" * 5000) + b"}\n",
            )
            with (
                patch.object(
                    binding_module,
                    "validate_candidate_expansion_source_binding_plan",
                    side_effect=AssertionError("full source replay must not run"),
                ) as replay,
                patch.object(
                    binding_module,
                    "render_candidate_expansion_source_binding_plan_bytes",
                    side_effect=AssertionError("render must not run"),
                ) as renderer,
            ):
                for raw in malformed:
                    with self.subTest(raw_prefix=raw[:32]):
                        with self.assertRaises(CandidateExpansionSourceBindingError):
                            validate_candidate_expansion_source_binding_plan_bytes(
                                raw,
                                replayed=plan,
                            )
            replay.assert_not_called()
            renderer.assert_not_called()

    def test_strict_policy_and_private_operator_binding_loaders(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            policy = CandidateExpansionSourceBindingPolicy()
            policy_payload = {
                "bounds": policy.bounds.to_mapping(),
                "contract_version": policy.contract_version,
                "exact_bundle_selections": [],
            }
            policy_path = root / "binding-policy.json"
            canonical_policy = (
                binding_module.canonical_json(policy_payload) + "\n"
            ).encode()
            policy_path.write_bytes(canonical_policy)
            policy_path.chmod(0o600)
            self.assertEqual(policy, load_candidate_expansion_source_binding_policy(policy_path))
            self.assertEqual(policy, parse_candidate_expansion_source_binding_policy(policy_payload))

            original_binding = binding_module._binding_matches
            binding_calls = 0

            def mutate_after_read(path: Path, parent_fd: int, name: str, metadata):
                nonlocal binding_calls
                binding_calls += 1
                if binding_calls == 2:
                    policy_path.write_bytes(b'{"rebound":true}')
                    policy_path.chmod(0o600)
                return original_binding(path, parent_fd, name, metadata)

            with patch.object(
                binding_module,
                "_binding_matches",
                side_effect=mutate_after_read,
            ):
                with self.assertRaisesRegex(CandidateExpansionSourceBindingError, "binding"):
                    load_candidate_expansion_source_binding_policy(policy_path)
            policy_path.write_bytes(canonical_policy)
            policy_path.chmod(0o600)

            store = root / "store.sqlite3"
            store.touch()
            bindings_path = root / "operator-stores.json"
            canonical_bindings = (
                binding_module.canonical_json({"opponent-one": str(store)})
                + "\n"
            ).encode()
            bindings_path.write_bytes(canonical_bindings)
            bindings_path.chmod(0o600)
            loaded = load_candidate_expansion_operator_store_bindings(bindings_path)
            self.assertEqual({"opponent-one": store}, loaded)
            self.assertNotIn(str(store), policy.to_mapping().__repr__())
            bindings_path.write_bytes(canonical_bindings[:-1])
            bindings_path.chmod(0o600)
            with self.assertRaisesRegex(
                CandidateExpansionSourceBindingError,
                "canonical",
            ):
                load_candidate_expansion_operator_store_bindings(bindings_path)
            bindings_path.write_bytes(canonical_bindings)
            bindings_path.chmod(0o600)

            for index, raw in enumerate((
                b'{"x":1,"x":2}',
                b'{"x":NaN}',
                b'[' * 40 + b'0' + b']' * 40,
                b'{"bounds":{},"contract_version":"x","exact_bundle_selections":[]}',
                canonical_policy[:-1],
                b" " + canonical_policy,
                (
                    '{"contract_version":"'
                    + policy.contract_version
                    + '","bounds":'
                    + binding_module.canonical_json(policy.bounds.to_mapping())
                    + ',"exact_bundle_selections":[]}\n'
                ).encode(),
            )):
                path = root / f"invalid-{index}.json"
                path.write_bytes(raw)
                path.chmod(0o600)
                with self.assertRaises(CandidateExpansionSourceBindingError):
                    load_candidate_expansion_source_binding_policy(path)
            policy_path.chmod(0o644)
            with self.assertRaisesRegex(CandidateExpansionSourceBindingError, "0600"):
                load_candidate_expansion_source_binding_policy(policy_path)

            bindings_path.write_bytes(
                (
                    binding_module.canonical_json(
                        {"opponent-one": "relative.sqlite3"}
                    )
                    + "\n"
                ).encode()
            )
            bindings_path.chmod(0o600)
            with self.assertRaises(CandidateExpansionSourceBindingError):
                load_candidate_expansion_operator_store_bindings(bindings_path)

    def test_writer_receipt_is_direct_private_and_exact_reuse_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            plan = build_candidate_expansion_source_binding_plan(_source_plan(root))
            output = root / "binding-plan.json"
            created = write_candidate_expansion_source_binding_plan(output, plan)
            self.assertEqual("created", created.status.value)
            self.assertFalse(hasattr(created, "to_mapping"))
            self.assertEqual(0o600, output.stat().st_mode & 0o777)
            raw = render_candidate_expansion_source_binding_plan_bytes(plan)
            self.assertEqual(
                raw,
                validate_candidate_expansion_source_binding_plan_file_receipt(
                    output,
                    expected_sha256=hashlib.sha256(raw).hexdigest(),
                    expected_byte_count=len(raw),
                ),
            )
            reused = write_candidate_expansion_source_binding_plan(output, plan)
            self.assertEqual("reused", reused.status.value)
            output.write_bytes(b"conflict\n")
            output.chmod(0o600)
            with self.assertRaisesRegex(CandidateExpansionSourceBindingError, "conflicting"):
                write_candidate_expansion_source_binding_plan(output, plan)
            output.unlink()
            output.write_bytes(raw)
            output.chmod(0o644)
            with self.assertRaisesRegex(CandidateExpansionSourceBindingError, "0600"):
                write_candidate_expansion_source_binding_plan(output, plan)
            output.unlink()
            target = root / "target.json"
            target.write_text("target")
            output.symlink_to(target)
            with self.assertRaises(CandidateExpansionSourceBindingError):
                write_candidate_expansion_source_binding_plan(output, plan)
            output.unlink()

            poison = root / f".{output.name}.fixed.tmp"
            poison.symlink_to(target)
            with patch.object(binding_module.secrets, "token_hex", return_value="fixed"):
                with self.assertRaisesRegex(CandidateExpansionSourceBindingError, "staging"):
                    write_candidate_expansion_source_binding_plan(output, plan)
            self.assertTrue(poison.is_symlink())

            parent = root / "bound"
            parent.mkdir()
            rebound = parent / "binding-plan.json"
            original_open = binding_module._open_direct_parent

            def rebind(path: Path) -> int:
                descriptor = original_open(path)
                parent.rename(root / "old-bound")
                parent.mkdir()
                return descriptor

            with patch.object(binding_module, "_open_direct_parent", side_effect=rebind):
                with self.assertRaises(CandidateExpansionSourceBindingError):
                    write_candidate_expansion_source_binding_plan(rebound, plan)
            self.assertFalse(rebound.exists())

    def test_writer_refreshes_benign_metadata_after_semantic_replay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            plan = build_candidate_expansion_source_binding_plan(_source_plan(root))
            output = root / "binding-plan.json"

            def touch_metadata(raw: bytes, *, replayed):
                metadata = output.stat()
                os.utime(
                    output,
                    ns=(metadata.st_atime_ns, metadata.st_mtime_ns + 1_000_000),
                )
                return replayed

            with patch.object(
                binding_module,
                "validate_candidate_expansion_source_binding_plan_bytes",
                side_effect=touch_metadata,
            ):
                created = write_candidate_expansion_source_binding_plan(output, plan)
            self.assertEqual("created", created.status.value)
            self.assertEqual(
                render_candidate_expansion_source_binding_plan_bytes(plan),
                output.read_bytes(),
            )

            with patch.object(
                binding_module,
                "validate_candidate_expansion_source_binding_plan_bytes",
                side_effect=touch_metadata,
            ):
                reused = write_candidate_expansion_source_binding_plan(output, plan)
            self.assertEqual("reused", reused.status.value)

            def mutate_content(raw: bytes, *, replayed):
                output.write_bytes(b"same-inode conflicting bytes\n")
                output.chmod(0o600)
                return replayed

            with patch.object(
                binding_module,
                "validate_candidate_expansion_source_binding_plan_bytes",
                side_effect=mutate_content,
            ):
                with self.assertRaisesRegex(
                    CandidateExpansionSourceBindingError,
                    "conflicting bytes",
                ):
                    write_candidate_expansion_source_binding_plan(output, plan)
            self.assertEqual(b"same-inode conflicting bytes\n", output.read_bytes())

    def test_same_inode_parent_rebind_fails_loader_writer_and_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            policy = CandidateExpansionSourceBindingPolicy()
            policy_raw = binding_module.render_candidate_expansion_source_binding_policy_bytes(
                policy
            )
            loader_parent = root / "loader-bound"
            loader_parent.mkdir()
            policy_path = loader_parent / "policy.json"
            policy_path.write_bytes(policy_raw)
            policy_path.chmod(0o600)
            old_loader_parent = root / "loader-old"
            original_binding = binding_module._binding_matches
            loader_calls = 0

            def rebind_loader(path: Path, parent_fd: int, name: str, metadata):
                nonlocal loader_calls
                loader_calls += 1
                if loader_calls == 2:
                    loader_parent.rename(old_loader_parent)
                    loader_parent.mkdir()
                    os.link(old_loader_parent / name, loader_parent / name)
                return original_binding(path, parent_fd, name, metadata)

            with patch.object(
                binding_module,
                "_binding_matches",
                side_effect=rebind_loader,
            ):
                with self.assertRaisesRegex(
                    CandidateExpansionSourceBindingError,
                    "binding",
                ):
                    load_candidate_expansion_source_binding_policy(policy_path)
            self.assertEqual(
                os.stat(old_loader_parent / policy_path.name).st_ino,
                os.stat(policy_path).st_ino,
            )

            plan = build_candidate_expansion_source_binding_plan(_source_plan(root))
            writer_parent = root / "writer-bound"
            writer_parent.mkdir()
            output = writer_parent / "binding-plan.json"
            old_writer_parent = root / "writer-old"
            writer_calls = 0

            def rebind_writer(path: Path, parent_fd: int, name: str, metadata):
                nonlocal writer_calls
                writer_calls += 1
                if writer_calls == 1:
                    writer_parent.rename(old_writer_parent)
                    writer_parent.mkdir()
                    os.link(old_writer_parent / name, writer_parent / name)
                return original_binding(path, parent_fd, name, metadata)

            with patch.object(
                binding_module,
                "_binding_matches",
                side_effect=rebind_writer,
            ):
                with self.assertRaisesRegex(
                    CandidateExpansionSourceBindingError,
                    "binding",
                ):
                    write_candidate_expansion_source_binding_plan(output, plan)
            self.assertFalse((old_writer_parent / output.name).exists())
            self.assertTrue(output.exists())
            self.assertEqual([], list(old_writer_parent.glob(f".{output.name}.*.tmp")))

            receipt_parent = root / "receipt-bound"
            receipt_parent.mkdir()
            receipt_path = receipt_parent / "binding-plan.json"
            write_candidate_expansion_source_binding_plan(receipt_path, plan)
            receipt_raw = receipt_path.read_bytes()
            old_receipt_parent = root / "receipt-old"
            receipt_calls = 0

            def rebind_receipt(path: Path, parent_fd: int, name: str, metadata):
                nonlocal receipt_calls
                receipt_calls += 1
                if receipt_calls == 1:
                    receipt_parent.rename(old_receipt_parent)
                    receipt_parent.mkdir()
                    os.link(old_receipt_parent / name, receipt_parent / name)
                return original_binding(path, parent_fd, name, metadata)

            with patch.object(
                binding_module,
                "_binding_matches",
                side_effect=rebind_receipt,
            ):
                with self.assertRaisesRegex(
                    CandidateExpansionSourceBindingError,
                    "binding",
                ):
                    validate_candidate_expansion_source_binding_plan_file_receipt(
                        receipt_path,
                        expected_sha256=hashlib.sha256(receipt_raw).hexdigest(),
                        expected_byte_count=len(receipt_raw),
                    )
            self.assertEqual(
                os.stat(old_receipt_parent / receipt_path.name).st_ino,
                os.stat(receipt_path).st_ino,
            )

    def test_writer_cleanup_and_receipt_reject_arbitrary_or_rebound_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            plan = build_candidate_expansion_source_binding_plan(_source_plan(root))
            output = root / "binding-plan.json"
            with patch.object(binding_module.os, "write", side_effect=OSError("injected")):
                with self.assertRaises(CandidateExpansionSourceBindingError):
                    write_candidate_expansion_source_binding_plan(output, plan)
            self.assertFalse(output.exists())
            self.assertEqual([], list(root.glob(f".{output.name}.*.tmp")))

            arbitrary = b"arbitrary direct mode-0600 bytes\n"
            output.write_bytes(arbitrary)
            output.chmod(0o600)
            self.assertEqual(
                arbitrary,
                validate_candidate_expansion_source_binding_plan_file_receipt(
                    output,
                    expected_sha256=hashlib.sha256(arbitrary).hexdigest(),
                    expected_byte_count=len(arbitrary),
                ),
            )
            with self.assertRaises(CandidateExpansionSourceBindingError):
                validate_candidate_expansion_source_binding_plan_bytes(arbitrary, replayed=plan)


if __name__ == "__main__":
    unittest.main()
