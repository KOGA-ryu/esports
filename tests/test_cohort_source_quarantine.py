from __future__ import annotations

from dataclasses import fields, replace
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.chesscom import ChessComRequest
from probability_lab.chesscom_variant_quarantine import (
    ChessComStandardSubsetCollector,
    ChessComStandardSubsetEvidenceStore,
)
from probability_lab.cohort import load_cohort_manifest, write_cohort_manifest
import probability_lab.cohort_source_quarantine as quarantine_module
from probability_lab.cohort_source_quarantine import (
    CohortQuarantineBundleLineageV1,
    CohortSourceQuarantineError,
    CohortSourceQuarantinePolicyV1,
    CohortSourceQuarantineReceiptV1,
    DEFAULT_COHORT_SOURCE_QUARANTINE_POLICY_V1,
    build_cohort_source_quarantine_receipt_from_file,
    render_cohort_source_quarantine_receipt_bytes,
    validate_cohort_source_quarantine_receipt_bytes,
)
from test_chesscom_variant_quarantine import (
    MONTH_JSON,
    RETRIEVED,
    USERNAME,
    _SequenceClient,
    _declared_bughouse_pgn,
    _first_pgn_only,
    _response,
)
from test_cohort import _manifest, _tree_snapshot
from test_performance_evidence import _create_source_store


def _json_body(*, state: str, quarantine: bool = True) -> bytes:
    payload = json.loads(MONTH_JSON.read_text(encoding="utf-8"))
    if not quarantine:
        payload["games"] = payload["games"][:1]
    else:
        game = payload["games"][1]
        game["rules"] = "bughouse"
        if state == "absent":
            del game["pgn"]
        elif state == "explicit_null":
            game["pgn"] = None
        elif state != "present":
            raise AssertionError(state)
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()


def _create_subset_manifest(
    root: Path,
    *,
    json_state: str,
    pgn_quarantine: bool = False,
    json_quarantine: bool = True,
) -> Path:
    root.mkdir(parents=True)
    store_path = (root / "source.sqlite3").resolve()
    json_request = ChessComRequest.month_json(USERNAME, 2025, 1)
    pgn_request = ChessComRequest.month_pgn(USERNAME, 2025, 1)
    pgn_body = (
        _declared_bughouse_pgn(malformed=True)
        if pgn_quarantine
        else _first_pgn_only()
    )
    store = ChessComStandardSubsetEvidenceStore(store_path)
    collector = ChessComStandardSubsetCollector(
        _SequenceClient(
            [
                _response(
                    json_request,
                    _json_body(state=json_state, quarantine=json_quarantine),
                ),
                _response(pgn_request, pgn_body),
            ]
        ),
        store,
        clock=lambda: RETRIEVED,
    )
    json_result = collector.collect(json_request)
    pgn_result = collector.collect(pgn_request)
    store.record_month_bundle(
        json_result,
        pgn_result,
        assessed_at_utc=RETRIEVED,
    )
    manifest_path = (root / "cohort.json").resolve()
    write_cohort_manifest(manifest_path, _manifest(root, store_path))
    return manifest_path


def _create_legacy_manifest(root: Path) -> Path:
    root.mkdir(parents=True)
    store = (root / "source.sqlite3").resolve()
    _create_source_store(store)
    manifest_path = (root / "cohort.json").resolve()
    write_cohort_manifest(manifest_path, _manifest(root, store))
    return manifest_path


class _SpoofStr(str):
    def __eq__(self, other: object) -> bool:
        return True

    def __ne__(self, other: object) -> bool:
        return False

    __hash__ = str.__hash__


class _EvilBytes(bytes):
    def __new__(cls, text: str) -> _EvilBytes:
        value = super().__new__(cls, b"garbage")
        value._text = text
        return value

    def decode(self, *args: object, **kwargs: object) -> str:
        return self._text


class _OnePassTuple(tuple[object, ...]):
    def __new__(cls, values: tuple[object, ...]) -> _OnePassTuple:
        output = tuple.__new__(cls, values)
        output.iteration_count = 0
        return output

    def __iter__(self):  # type: ignore[no-untyped-def]
        self.iteration_count += 1
        if self.iteration_count > 1:
            raise AssertionError("quarantine members were rescanned")
        return super().__iter__()


def _unchecked_copy(value: object, **changes: object) -> object:
    output = object.__new__(type(value))
    for item in fields(type(value)):
        object.__setattr__(
            output,
            item.name,
            changes.get(item.name, getattr(value, item.name)),
        )
    return output


class CohortSourceQuarantineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls._temporary.name).resolve()
        cls.absent_manifest = _create_subset_manifest(
            (cls.root / "absent").resolve(),
            json_state="absent",
        )
        cls.null_manifest = _create_subset_manifest(
            (cls.root / "null").resolve(),
            json_state="explicit_null",
        )
        cls.dual_manifest = _create_subset_manifest(
            (cls.root / "dual").resolve(),
            json_state="absent",
            pgn_quarantine=True,
        )
        cls.pgn_only_manifest = _create_subset_manifest(
            (cls.root / "pgn-only").resolve(),
            json_state="absent",
            pgn_quarantine=True,
            json_quarantine=False,
        )
        cls.legacy_manifest = _create_legacy_manifest(
            (cls.root / "legacy").resolve()
        )
        cls.absent = build_cohort_source_quarantine_receipt_from_file(
            cls.absent_manifest
        )
        cls.absent_raw = render_cohort_source_quarantine_receipt_bytes(cls.absent)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temporary.cleanup()

    def test_positive_absent_key_bughouse_is_one_resolved_exclusion(self) -> None:
        value = self.absent
        coverage = value.coverage
        self.assertEqual(1, coverage.bundle_lineage_count)
        self.assertEqual(1, coverage.admitted_standard_lineage_count)
        self.assertEqual(2, coverage.json_raw_record_count)
        self.assertEqual(1, coverage.pgn_raw_record_count)
        self.assertEqual(1, coverage.quarantine_member_receipt_count)
        self.assertEqual(1, coverage.resolved_exclusion_count)
        self.assertEqual(0, coverage.fatal_unresolved_record_count)
        self.assertEqual("ready", coverage.source_universe_v2_input_status)
        member = value.member_receipts[0]
        self.assertEqual("month_json", member.response_kind)
        self.assertEqual("absent", member.embedded_pgn_state)
        self.assertEqual("bughouse", member.normalized_variant)
        exclusion = value.resolved_exclusions[0]
        self.assertEqual("unavailable", exclusion.event_start_status)
        self.assertEqual(1, len(exclusion.supporting_bundle_lineage_ids))
        self.assertIsNone(value.resolution_published_at_utc)
        self.assertIsNone(value.operational_available_at_utc)
        self.assertFalse(hasattr(member, "to_mapping"))

    def test_explicit_null_is_typed_unresolved_not_resolved(self) -> None:
        value = build_cohort_source_quarantine_receipt_from_file(self.null_manifest)
        self.assertEqual(0, len(value.resolved_exclusions))
        self.assertEqual(1, len(value.unresolved_records))
        self.assertEqual(
            "embedded-json-pgn-not-absent",
            value.unresolved_records[0].unresolved_reason_code,
        )
        self.assertEqual("explicit_null", value.member_receipts[0].embedded_pgn_state)
        self.assertEqual("blocked", value.coverage.source_universe_v2_input_status)

    def test_pgn_only_and_dual_source_are_typed_unresolved(self) -> None:
        pgn_only = build_cohort_source_quarantine_receipt_from_file(
            self.pgn_only_manifest
        )
        dual = build_cohort_source_quarantine_receipt_from_file(self.dual_manifest)
        self.assertEqual("pgn_only", pgn_only.unresolved_records[0].source_presence)
        self.assertEqual("json_and_pgn", dual.unresolved_records[0].source_presence)
        self.assertEqual(
            "unsupported-source-presence",
            pgn_only.unresolved_records[0].unresolved_reason_code,
        )
        self.assertEqual(
            "unsupported-source-presence",
            dual.unresolved_records[0].unresolved_reason_code,
        )
        self.assertEqual(0, pgn_only.coverage.resolved_exclusion_count)
        self.assertEqual(0, dual.coverage.resolved_exclusion_count)

    def test_legacy_zero_quarantine_lineage_is_retained_and_conserved(self) -> None:
        value = build_cohort_source_quarantine_receipt_from_file(self.legacy_manifest)
        self.assertEqual(1, len(value.bundle_lineages))
        self.assertEqual(0, len(value.member_receipts))
        self.assertEqual(0, len(value.resolved_exclusions))
        self.assertEqual(0, len(value.unresolved_records))
        self.assertEqual(2, value.coverage.admitted_standard_lineage_count)
        self.assertEqual(4, value.coverage.raw_member_row_count)
        self.assertEqual("ready", value.coverage.source_universe_v2_input_status)

    def test_duplicate_lineage_algebra_dedupes_exclusion_and_preserves_support(self) -> None:
        base = self.absent
        member = base.member_receipts[0]
        lineage = base.bundle_lineages[0]
        second_member = replace(
            member,
            cohort_player_id="opponent-two",
            source_bundle_id="chesscom-month-bundle-v2:" + "b" * 64,
            acquisition_id="source-observation-v2:" + "c" * 64,
        )
        second_lineage = replace(
            lineage,
            cohort_player_id="opponent-two",
            source_bundle_id=second_member.source_bundle_id,
            json_acquisition_id=second_member.acquisition_id,
            pgn_acquisition_id="source-observation-v2:" + "d" * 64,
            json_quarantine_member_receipt_ids=(second_member._member_receipt_id,),
        )
        members = tuple(sorted((member, second_member), key=lambda item: item.cohort_player_id))
        lineages = tuple(sorted((lineage, second_lineage), key=lambda item: item.cohort_player_id))
        exclusion = replace(
            base.resolved_exclusions[0],
            supporting_member_receipt_ids=tuple(
                sorted(item._member_receipt_id for item in members)
            ),
            supporting_bundle_lineage_ids=tuple(
                sorted(item._bundle_lineage_id for item in lineages)
            ),
        )
        coverage = quarantine_module._coverage(lineages, members, (exclusion,), ())
        combined = replace(
            base,
            tracked_player_ids=("hikaru-fixture", "opponent-two"),
            bundle_lineages=lineages,
            member_receipts=members,
            resolved_exclusions=(exclusion,),
            coverage=coverage,
        )
        self.assertEqual(1, combined.coverage.quarantine_stable_group_count)
        self.assertEqual(2, combined.coverage.quarantine_lineage_occurrence_count)
        self.assertEqual(1, combined.coverage.duplicate_quarantine_lineage_count)
        self.assertEqual(2, len(combined.resolved_exclusions[0].supporting_bundle_lineage_ids))

    def test_duplicate_lineage_swapped_player_colors_is_hard_error(self) -> None:
        member = self.absent.member_receipts[0]
        lineage = self.absent.bundle_lineages[0]
        opposite_player = next(
            player_id
            for _, player_id in member.player_ids_by_color
            if player_id != member.cohort_player_id
        )
        swapped_players = (
            ("black", member.player_ids_by_color[1][1]),
            ("white", member.player_ids_by_color[0][1]),
        )
        conflicting_member = replace(
            member,
            cohort_player_id=opposite_player,
            source_bundle_id="chesscom-month-bundle-v2:" + "b" * 64,
            acquisition_id="source-observation-v2:" + "c" * 64,
            player_ids_by_color=swapped_players,
        )
        conflicting_lineage = replace(
            lineage,
            cohort_player_id=opposite_player,
            source_bundle_id=conflicting_member.source_bundle_id,
            json_acquisition_id=conflicting_member.acquisition_id,
            pgn_acquisition_id="source-observation-v2:" + "d" * 64,
            json_quarantine_member_receipt_ids=(
                conflicting_member._member_receipt_id,
            ),
        )
        with self.assertRaisesRegex(
            CohortSourceQuarantineError,
            "source-neutral facts disagree",
        ):
            quarantine_module._partition_quarantine_groups(
                (member, conflicting_member),
                (lineage, conflicting_lineage),
                policy=DEFAULT_COHORT_SOURCE_QUARANTINE_POLICY_V1,
            )

    def test_partition_indexes_members_in_one_linear_pass(self) -> None:
        members = _OnePassTuple(self.absent.member_receipts)
        resolved, unresolved = quarantine_module._partition_quarantine_groups(
            members,  # type: ignore[arg-type]
            self.absent.bundle_lineages,
            policy=DEFAULT_COHORT_SOURCE_QUARANTINE_POLICY_V1,
        )
        self.assertEqual(1, members.iteration_count)
        self.assertEqual(self.absent.resolved_exclusions, resolved)
        self.assertEqual((), unresolved)

    def test_partition_hashes_each_lineage_only_once(self) -> None:
        lineage_id_property = CohortQuarantineBundleLineageV1.__dict__[
            "_bundle_lineage_id"
        ]
        lineage_id_calls: list[str] = []

        def counted_lineage_id(
            value: CohortQuarantineBundleLineageV1,
        ) -> str:
            lineage_id_calls.append(value.source_bundle_id)
            return lineage_id_property.__get__(value, type(value))

        with mock.patch.object(
            CohortQuarantineBundleLineageV1,
            "_bundle_lineage_id",
            new=property(counted_lineage_id),
        ):
            resolved, unresolved = quarantine_module._partition_quarantine_groups(
                self.absent.member_receipts,
                self.absent.bundle_lineages,
                policy=DEFAULT_COHORT_SOURCE_QUARANTINE_POLICY_V1,
            )
        self.assertEqual(len(self.absent.bundle_lineages), len(lineage_id_calls))
        self.assertEqual(self.absent.resolved_exclusions, resolved)
        self.assertEqual((), unresolved)

    def test_admitted_quarantine_collision_is_hard_error(self) -> None:
        base = self.absent
        source_game_id = base.member_receipts[0].source_game_id
        collided = replace(
            base.bundle_lineages[0],
            json_admitted_members=((1, source_game_id),),
            pgn_admitted_members=((1, source_game_id),),
        )
        with self.assertRaisesRegex(CohortSourceQuarantineError, "collide"):
            replace(
                base,
                bundle_lineages=(collided,),
                coverage=quarantine_module._coverage(
                    (collided,),
                    base.member_receipts,
                    base.resolved_exclusions,
                    (),
                ),
            )

    def test_relocation_is_canonical_and_paths_are_private(self) -> None:
        original_manifest = load_cohort_manifest(self.absent_manifest)
        relocated_root = (self.root / "relocated").resolve()
        relocated_root.mkdir()
        old_store = original_manifest.players[0].store_path
        new_store = (relocated_root / old_store.name).resolve()
        shutil.copy2(old_store, new_store)
        shutil.copytree(
            old_store.parent / f"{old_store.name}.evidence",
            new_store.parent / f"{new_store.name}.evidence",
        )
        relocated_manifest_value = replace(
            original_manifest,
            resolved_source_id="chess-cohort-resolved-sources-v1:" + "e" * 64,
            output_directory=relocated_root,
            players=(replace(original_manifest.players[0], store_path=new_store),),
        )
        relocated_manifest = (relocated_root / "cohort.json").resolve()
        write_cohort_manifest(relocated_manifest, relocated_manifest_value)
        relocated = build_cohort_source_quarantine_receipt_from_file(
            relocated_manifest
        )
        self.assertEqual(
            self.absent._unchecked_content_mapping(),
            relocated._unchecked_content_mapping(),
        )
        self.assertEqual(
            self.absent_raw,
            render_cohort_source_quarantine_receipt_bytes(relocated),
        )
        public_text = canonical_json(self.absent.to_mapping())
        self.assertNotIn(str(self.root), public_text)
        self.assertNotIn("store_path", public_text)
        self.assertNotIn("manifest_id", public_text)
        self.assertNotIn("sqlite3", public_text)

    def test_public_root_claims_replay_and_object_new_fails_closed(self) -> None:
        missing = replace(
            self.absent,
            manifest_path=(self.root / "missing.json").resolve(),
        )
        for action in (
            lambda: missing.receipt_id,
            missing.to_mapping,
            lambda: render_cohort_source_quarantine_receipt_bytes(missing),
        ):
            with self.assertRaises(CohortSourceQuarantineError):
                action()
        bypass = object.__new__(CohortSourceQuarantineReceiptV1)
        for item in fields(CohortSourceQuarantineReceiptV1):
            object.__setattr__(bypass, item.name, getattr(self.absent, item.name))
        object.__setattr__(
            bypass,
            "manifest_path",
            (self.root / "object-new-missing.json").resolve(),
        )
        with self.assertRaises(CohortSourceQuarantineError):
            _ = bypass.receipt_id
        with self.assertRaises(CohortSourceQuarantineError):
            bypass.to_mapping()
        with self.assertRaises(CohortSourceQuarantineError):
            render_cohort_source_quarantine_receipt_bytes(bypass)

    def test_spoofed_policy_rejects_before_manifest_or_source_access(self) -> None:
        spoofed = _unchecked_copy(
            DEFAULT_COHORT_SOURCE_QUARANTINE_POLICY_V1,
            resolution_scope=_SpoofStr("future"),
        )
        with (
            mock.patch.object(quarantine_module, "load_cohort_manifest") as load,
            self.assertRaises(CohortSourceQuarantineError),
        ):
            build_cohort_source_quarantine_receipt_from_file(
                self.absent_manifest,
                policy=spoofed,  # type: ignore[arg-type]
            )
        load.assert_not_called()

        bypass = object.__new__(CohortSourceQuarantinePolicyV1)
        for action in (
            lambda: bypass.policy_id,
            bypass.to_mapping,
        ):
            with self.assertRaises(CohortSourceQuarantineError):
                action()

    def test_strict_canonical_bytes_preflight_before_source_replay(self) -> None:
        parsed = json.loads(self.absent_raw)
        parsed["contract_version"] = "future"
        uncanonical_players = json.loads(self.absent_raw)
        uncanonical_players["tracked_player_ids"] = ["z-player", "a-player"]
        content = {
            key: value
            for key, value in uncanonical_players.items()
            if key != "receipt_id"
        }
        uncanonical_players["receipt_id"] = semantic_id(
            quarantine_module.QUARANTINE_RECEIPT_VERSION,
            content,
        )
        surrogate_cohort_key = self.absent_raw.replace(
            (
                '"cohort_key":'
                + json.dumps(self.absent.cohort_key, separators=(",", ":"))
            ).encode(),
            b'"cohort_key":"\\ud800"',
        )
        self.assertNotEqual(self.absent_raw, surrogate_cohort_key)
        invalid = (
            _EvilBytes(self.absent_raw.decode()),
            b'{"x":1,"x":2}\n',
            b'{"x":1.5}\n',
            b'{"x":NaN}\n',
            ('{"x":' + "9" * 100 + '}\n').encode(),
            ("[" * 40 + "0" + "]" * 40 + "\n").encode(),
            b"\xff\n",
            (canonical_json(parsed) + "\n").encode(),
            (canonical_json(uncanonical_players) + "\n").encode(),
            surrogate_cohort_key,
        )
        with mock.patch.object(
            quarantine_module,
            "_build_cohort_source_quarantine_receipt_from_file",
            side_effect=AssertionError("invalid bytes started source replay"),
        ) as replay:
            for raw in invalid:
                with self.subTest(raw=raw[:20]), self.assertRaises(
                    CohortSourceQuarantineError
                ):
                    validate_cohort_source_quarantine_receipt_bytes(
                        raw, manifest_path=self.absent_manifest
                    )
        replay.assert_not_called()
        replayed = validate_cohort_source_quarantine_receipt_bytes(
            self.absent_raw,
            manifest_path=self.absent_manifest,
        )
        self.assertEqual(
            self.absent._unchecked_content_mapping(),
            replayed._unchecked_content_mapping(),
        )

    def test_source_generation_change_blocks_complete_receipt(self) -> None:
        with mock.patch.object(
            quarantine_module,
            "_source_generation",
            side_effect=("initial", "changed"),
        ):
            with self.assertRaisesRegex(
                CohortSourceQuarantineError, "generation changed"
            ):
                build_cohort_source_quarantine_receipt_from_file(
                    self.absent_manifest
                )

    def test_valid_manifest_with_missing_store_fails_typed_before_routing(self) -> None:
        original = load_cohort_manifest(self.legacy_manifest)
        missing_root = (self.root / "missing-store").resolve()
        missing_root.mkdir()
        missing_store = (missing_root / "missing.sqlite3").resolve()
        manifest = replace(
            original,
            resolved_source_id="chess-cohort-resolved-sources-v1:" + "f" * 64,
            output_directory=missing_root,
            players=(
                replace(original.players[0], store_path=missing_store),
            ),
        )
        manifest_path = (missing_root / "cohort.json").resolve()
        write_cohort_manifest(manifest_path, manifest)
        with (
            mock.patch.object(
                quarantine_module,
                "_read_routing_replay",
                side_effect=AssertionError("missing store reached routing replay"),
            ) as routing,
            self.assertRaisesRegex(
                CohortSourceQuarantineError,
                "source generation binding failed",
            ),
        ):
            build_cohort_source_quarantine_receipt_from_file(manifest_path)
        routing.assert_not_called()

    def test_build_render_validate_are_read_only_and_emit_no_sidecars(self) -> None:
        root = self.absent_manifest.parent
        before = _tree_snapshot(root)
        value = build_cohort_source_quarantine_receipt_from_file(
            self.absent_manifest
        )
        raw = render_cohort_source_quarantine_receipt_bytes(value)
        validate_cohort_source_quarantine_receipt_bytes(
            raw,
            manifest_path=self.absent_manifest,
        )
        after = _tree_snapshot(root)
        self.assertEqual(before, after)
        self.assertFalse(tuple(root.rglob("*-wal")))
        self.assertFalse(tuple(root.rglob("*-shm")))
        self.assertFalse(tuple(root.rglob("*-journal")))


if __name__ == "__main__":
    unittest.main()
