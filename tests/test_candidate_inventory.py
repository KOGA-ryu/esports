from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.analysis_pipeline import run_analysis_pipeline
from probability_lab import candidate_inventory as inventory_module
from probability_lab.candidate_inventory import (
    CANDIDATE_OPERATIONAL_CLOCK,
    CANDIDATE_RETROSPECTIVE_CLOCK,
    CandidateAcquisition,
    CandidateInventoryBounds,
    CandidateInventoryError,
    CandidateWriteStatus,
    GameCandidateInventory,
    _PriorSide,
    _history,
    _rating_evidence_acquisition_lineage_id,
    _select_complete_evidence_representative,
    _select_rating_source_representative,
    build_game_candidate_inventory,
    render_game_candidate_inventory_bytes,
    validate_game_candidate_inventory_bytes,
    write_game_candidate_inventory,
)
from probability_lab.pregame_ratings import (
    PregameRatingBounds,
    RatingAvailabilityPolicy,
    resolve_walk_forward_pregame_ratings,
)
from probability_lab.classification_evidence import read_classification_evidence
from probability_lab.move_evidence import read_move_game_evidence
from probability_lab.move_vocabulary import MoveVocabularyParameters
from probability_lab.performance_evidence import run_performance_batch
from probability_lab.performance_replay import read_persisted_performance_runs
from probability_lab.profile_evidence import build_player_profile_evidence
from probability_lab.profile_adapter import ProfileAdapterSelection
from analysis_integration_support import opening_book_for_moves
from test_descriptive_analysis import _VariedLegalEngine
from test_performance_evidence import (
    MONTH_JSON,
    MONTH_PGN,
    RETRIEVED,
    USERNAME,
    _create_source_store,
)
from test_profile_adapter import _bounds, _fixture, _mixed_rated_fixture
from test_pregame_ratings import T0, _analysis as _rating_analysis, _game as _rating_game


MANIFEST_ID = semantic_id("chess-cohort-manifest-v1", {"fixture": True})


def _same_context_fixture(path: Path, *, second_rated: bool):
    payload = json.loads(MONTH_JSON.read_text())
    first = payload["games"][0]
    second = payload["games"][1]
    second["rated"] = second_rated
    second["time_class"] = first["time_class"]
    second["time_control"] = first["time_control"]
    second["white"] = {
        **first["white"],
        "rating": 3210,
        "result": "win",
    }
    second["black"] = {
        **first["black"],
        "rating": 3090,
        "result": "checkmated",
    }
    pgn = MONTH_PGN.read_text()
    pgn = pgn.replace('[White "opponent-two"]', '[White "hikaru-fixture"]')
    pgn = pgn.replace('[Black "hikaru-fixture"]', '[Black "opponent-one"]')
    second["pgn"] = second["pgn"].replace(
        '[White "opponent-two"]',
        '[White "hikaru-fixture"]',
    ).replace(
        '[Black "hikaru-fixture"]',
        '[Black "opponent-one"]',
    )
    json_id, _, _ = _create_source_store(
        path,
        json_body=json.dumps(payload, separators=(",", ":")).encode(),
        pgn_body=pgn.encode(),
    )
    result = run_performance_batch(
        path,
        username=USERNAME,
        acquisition_id=json_id,
        engine=_VariedLegalEngine(),
        clock=lambda: RETRIEVED,
        max_games=2,
    )
    assert result.run_id is not None
    run = read_persisted_performance_runs(path, run_ids=(result.run_id,))[0]
    book = opening_book_for_moves(run.games[0].game.uci_game.moves)
    vocabulary = MoveVocabularyParameters()
    pipeline = run_analysis_pipeline(
        path,
        run_ids=(run.run_id,),
        opening_book=book,
        move_vocabulary=vocabulary,
        clock=lambda: datetime(2025, 2, 2, tzinfo=timezone.utc),
    )
    assert pipeline.error_games == 0
    selection = ProfileAdapterSelection(
        source_run_ids=(run.run_id,),
        tracked_username=run.username.casefold(),
        expected_engine_config_id=run.engine.config_id,
        move_vocabulary_id=vocabulary.vocabulary_id,
        opening_corpus_id=book.corpus_id,
        expected_rated=True,
    )
    return run, book, selection


def _acquisitions(
    path: Path,
    *,
    mixed: bool = False,
    same_context_second_rated: bool | None = None,
):
    if same_context_second_rated is not None:
        run, book, selection = _same_context_fixture(
            path,
            second_rated=same_context_second_rated,
        )
    else:
        run, book, selection = (
            _mixed_rated_fixture(path) if mixed else _fixture(path)
        )
    artifact = build_player_profile_evidence(
        path,
        selection=selection,
        opening_book=book,
        profile_bounds=_bounds(),
    )
    lineage = {
        item.source_game_id: item for item in artifact.profile_batch.verified_lineage
    }
    partition = {
        item.source_game_id: item
        for item in artifact.profile_batch.rated_partition.entries
    }
    values = tuple(
        CandidateAcquisition(
            manifest_id=MANIFEST_ID,
            cohort_username=run.username.casefold(),
            store_path=path.resolve(),
            source_profile_artifact_id=artifact.artifact_id,
            source_profile_batch_id=artifact.profile_batch.batch_id,
            source_profile_selection_id=artifact.profile_batch.selection.selection_id,
            source_rated_partition_id=(
                artifact.profile_batch.rated_partition.partition_id
            ),
            run=run,
            analysis=analysis,
            profile_lineage=lineage[analysis.game.source_game_id],
            rated_partition_entry=partition[analysis.game.source_game_id],
            move=read_move_game_evidence(
                path,
                lineage[analysis.game.source_game_id].move_evidence_id,
            ),
            classification=read_classification_evidence(
                path,
                lineage[analysis.game.source_game_id].classification_evidence_id,
                book=book,
            ),
        )
        for analysis in run.games
    )
    return values


def _clone_acquisition(
    value: CandidateAcquisition,
    *,
    profile_artifact_suffix: str,
    analysis=None,
) -> CandidateAcquisition:
    forged = object.__new__(CandidateAcquisition)
    for field_name in value.__dataclass_fields__:
        object.__setattr__(forged, field_name, getattr(value, field_name))
    object.__setattr__(
        forged,
        "source_profile_artifact_id",
        semantic_id("player-profile-evidence-artifact-v1", {"clone": profile_artifact_suffix}),
    )
    if analysis is not None:
        object.__setattr__(forged, "analysis", analysis)
    return forged


def _clone_dto(value, **changes):
    forged = object.__new__(type(value))
    for field_name in value.__dataclass_fields__:
        object.__setattr__(
            forged,
            field_name,
            changes.get(field_name, getattr(value, field_name)),
        )
    return forged


class CandidateInventoryTests(unittest.TestCase):
    def test_input_order_is_irrelevant_and_every_game_has_two_perspectives(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            values = _acquisitions(Path(directory) / "lab.sqlite3")
            first = build_game_candidate_inventory(values, manifest_id=MANIFEST_ID)
            second = build_game_candidate_inventory(
                tuple(reversed(values)),
                manifest_id=MANIFEST_ID,
            )

        self.assertEqual(first, second)
        self.assertEqual(first.inventory_id, second.inventory_id)
        self.assertEqual(2, len(first.entries))
        self.assertEqual(
            tuple(
                sorted(
                    first.entries,
                    key=lambda item: (item.event_start_utc, item.source_game_id),
                )
            ),
            first.entries,
        )
        for entry in first.entries:
            self.assertEqual(("white", "black"), tuple(
                item.side_evidence.color for item in entry.perspectives
            ))
            self.assertEqual(
                {entry.white_player_id, entry.black_player_id},
                {item.side_evidence.player_id for item in entry.perspectives},
            )
            self.assertEqual(3, len(entry.perspectives[0].side_evidence.player_fact_mappings))
            self.assertEqual(3, len(entry.perspectives[1].side_evidence.player_fact_mappings))
            self.assertEqual(1, len(entry.acquisition_lineages))
            self.assertIn(
                entry.canonical_analysis_lineage_id,
                {item.lineage_id for item in entry.acquisition_lineages},
            )

    def test_store_relocation_is_private_and_identity_neutral(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            original_path = root / "private-origin" / "lab.sqlite3"
            values = _acquisitions(original_path)
            relocated_path = root / "different-machine" / "source.sqlite3"
            relocated = tuple(
                replace(value, store_path=relocated_path)
                for value in values
            )
            original = build_game_candidate_inventory(
                values,
                manifest_id=MANIFEST_ID,
            )
            moved = build_game_candidate_inventory(
                relocated,
                manifest_id=MANIFEST_ID,
            )
            original_raw = render_game_candidate_inventory_bytes(original)
            moved_raw = render_game_candidate_inventory_bytes(moved)

        self.assertEqual(original.inventory_id, moved.inventory_id)
        self.assertEqual(original_raw, moved_raw)
        self.assertEqual(
            tuple(item.lineage_id for item in values),
            tuple(item.lineage_id for item in relocated),
        )
        self.assertTrue(all("store_path" not in item.to_mapping() for item in values))
        self.assertNotIn(str(original_path).encode(), original_raw)
        self.assertNotIn(str(relocated_path).encode(), moved_raw)

    def test_duplicate_lineages_are_retained_and_fact_conflict_is_fatal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            original = _acquisitions(Path(directory) / "lab.sqlite3")[0]
            duplicate = _clone_acquisition(
                original,
                profile_artifact_suffix="equivalent",
            )
            with patch.object(inventory_module, "_validate_acquisition"):
                inventory = build_game_candidate_inventory(
                    (duplicate, original),
                    manifest_id=MANIFEST_ID,
                )
            self.assertEqual(1, len(inventory.entries))
            self.assertEqual(2, len(inventory.entries[0].acquisition_lineages))
            self.assertEqual(
                tuple(sorted(item.lineage_id for item in (duplicate, original))),
                tuple(item.lineage_id for item in inventory.entries[0].acquisition_lineages),
            )

            conflicting_game = replace(
                original.analysis.game,
                result=("0-1" if original.analysis.game.result != "0-1" else "1-0"),
            )
            conflicting_analysis = replace(original.analysis, game=conflicting_game)
            conflict = _clone_acquisition(
                original,
                profile_artifact_suffix="conflict",
                analysis=conflicting_analysis,
            )
            with patch.object(inventory_module, "_validate_acquisition"):
                with self.assertRaisesRegex(
                    CandidateInventoryError,
                    "contradict source-neutral",
                ):
                    build_game_candidate_inventory(
                        (original, conflict),
                        manifest_id=MANIFEST_ID,
                    )

    def test_strict_history_clock_excludes_equal_and_future_and_exact_color_control(self) -> None:
        target = datetime(2026, 1, 2, tzinfo=timezone.utc)
        control = semantic_id("normalized-control-v1", {"control": "180"})
        values = (
            _PriorSide(
                source_game_id=semantic_id("chesscom-game-v1", {"game": "prior"}),
                player_id="alpha",
                color="white",
                normalized_control_id=control,
                retrospective_available_at_utc=target - timedelta(seconds=1),
                operational_available_at_utc=target - timedelta(seconds=1),
                side_evidence_id=semantic_id("candidate-side-evidence-v1", {"game": "prior"}),
            ),
            _PriorSide(
                source_game_id=semantic_id("chesscom-game-v1", {"game": "equal"}),
                player_id="alpha",
                color="white",
                normalized_control_id=control,
                retrospective_available_at_utc=target,
                operational_available_at_utc=target,
                side_evidence_id=semantic_id("candidate-side-evidence-v1", {"game": "equal"}),
            ),
            _PriorSide(
                source_game_id=semantic_id("chesscom-game-v1", {"game": "wrong-color"}),
                player_id="alpha",
                color="black",
                normalized_control_id=control,
                retrospective_available_at_utc=target - timedelta(seconds=2),
                operational_available_at_utc=target - timedelta(seconds=2),
                side_evidence_id=semantic_id("candidate-side-evidence-v1", {"game": "wrong-color"}),
            ),
        )
        history = _history(
            values,
            player_id="alpha",
            color="white",
            normalized_control_id=control,
            target_start_utc=target,
            operational=False,
            maximum=10,
        )
        self.assertEqual(CANDIDATE_RETROSPECTIVE_CLOCK, history.clock)
        self.assertEqual(1, history.count)
        self.assertEqual(values[0].source_game_id, history.source_game_ids[0])
        operational = replace(history, clock=CANDIDATE_OPERATIONAL_CLOCK)
        self.assertNotEqual(history.history_id, operational.history_id)

    def test_rated_partition_and_typed_missing_rating_history_remain_visible(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            inventory = build_game_candidate_inventory(
                _acquisitions(Path(directory) / "lab.sqlite3", mixed=True),
                manifest_id=MANIFEST_ID,
            )
        self.assertEqual(2, inventory.coverage.tier_counts["unique_verified_games"])
        self.assertEqual(1, inventory.coverage.tier_counts["rated_admitted"])
        unrated = next(item for item in inventory.entries if not item.rated)
        self.assertIn("excluded-unrated", unrated.tiers.rejection_reasons)
        for perspective in unrated.perspectives:
            self.assertIsNone(perspective.retrospective_rating)
            self.assertIsNone(perspective.operational_rating)
        rated = next(item for item in inventory.entries if item.rated)
        self.assertTrue(all(
            item.retrospective_rating is not None for item in rated.perspectives
        ))
        self.assertTrue(any(
            item.retrospective_rating.missing_reason is not None
            for item in rated.perspectives
        ))

    def test_unrated_game_with_prior_history_keeps_atomic_truth_and_na_ratings(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            inventory = build_game_candidate_inventory(
                _acquisitions(
                    Path(directory) / "lab.sqlite3",
                    same_context_second_rated=False,
                ),
                manifest_id=MANIFEST_ID,
            )
        unrated = next(item for item in inventory.entries if not item.rated)
        mapping = unrated.tiers.to_mapping()

        self.assertEqual([1, 1], [
            item.retrospective_history.count for item in unrated.perspectives
        ])
        self.assertTrue(unrated.tiers.both_seen_strictly_prior)
        self.assertTrue(unrated.tiers.both_same_control_same_color_histories)
        self.assertFalse(unrated.tiers.retrospective_eligible)
        self.assertFalse(unrated.tiers.operational_eligible)
        self.assertIn("excluded-unrated", unrated.tiers.rejection_reasons)
        self.assertNotIn(
            "participant-not-seen-strictly-prior",
            unrated.tiers.rejection_reasons,
        )
        self.assertNotIn(
            "missing-same-control-same-color-history",
            unrated.tiers.rejection_reasons,
        )
        self.assertEqual(
            {
                "reason": "unrated-excluded-from-rating-corpus",
                "status": "not_applicable",
            },
            mapping["retrospective_rating_check"],
        )
        self.assertEqual(
            mapping["retrospective_rating_check"],
            mapping["operational_rating_check"],
        )
        self.assertNotIn(
            "missing-exact-control-pregame-rating",
            unrated.tiers.rejection_reasons,
        )

    def test_public_inventory_mapping_replays_broad_global_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            values = _acquisitions(
                Path(directory) / "lab.sqlite3",
                same_context_second_rated=True,
            )
            prior = values[0]
            early_source_game = replace(
                prior.analysis.game,
                json_source_retrieved_at_utc=(
                    prior.analysis.game.end_time_utc + timedelta(minutes=5)
                ),
                pgn_source_retrieved_at_utc=(
                    prior.analysis.game.end_time_utc + timedelta(minutes=5)
                ),
            )
            early_source_analysis = replace(
                prior.analysis,
                game=early_source_game,
            )
            duplicate = _clone_acquisition(
                prior,
                profile_artifact_suffix="global-invariant-duplicate",
                analysis=early_source_analysis,
            )
            with patch.object(inventory_module, "_validate_acquisition"):
                inventory = build_game_candidate_inventory(
                    (*values, duplicate),
                    manifest_id=MANIFEST_ID,
                )
                inventory.to_mapping()
                prior_entry = inventory.entries[0]
                target_entry = inventory.entries[1]
                alternate_lineage_id = next(
                    item.lineage_id
                    for item in prior_entry.acquisition_lineages
                    if item.lineage_id != prior_entry.canonical_analysis_lineage_id
                )

                wrong_canonical_entry = replace(
                    prior_entry,
                    canonical_analysis_lineage_id=alternate_lineage_id,
                )
                wrong_canonical = replace(
                    inventory,
                    entries=(wrong_canonical_entry, target_entry),
                )
                with self.assertRaisesRegex(
                    CandidateInventoryError,
                    "retained-source replay",
                ):
                    wrong_canonical.to_mapping()

                wrong_url_entry = replace(
                    target_entry,
                    canonical_game_url=(
                        "https://www.chess.com/game/live/999999999999"
                    ),
                )
                wrong_url = replace(
                    inventory,
                    entries=(prior_entry, wrong_url_entry),
                )
                with self.assertRaises(CandidateInventoryError):
                    wrong_url.to_mapping()
                with self.assertRaises(CandidateInventoryError):
                    _ = wrong_url.inventory_id
                with self.assertRaises(CandidateInventoryError):
                    render_game_candidate_inventory_bytes(wrong_url)

                target_white = target_entry.perspectives[0]
                prior_black_side_id = prior_entry.perspectives[1].side_evidence.side_evidence_id
                wrong_history = replace(
                    target_white.retrospective_history,
                    side_evidence_ids=(prior_black_side_id,),
                )
                wrong_history_perspective = replace(
                    target_white,
                    retrospective_history=wrong_history,
                )
                wrong_history_entry = replace(
                    target_entry,
                    perspectives=(
                        wrong_history_perspective,
                        target_entry.perspectives[1],
                    ),
                )
                wrong_history_inventory = replace(
                    inventory,
                    entries=(prior_entry, wrong_history_entry),
                )
                with self.assertRaises(CandidateInventoryError):
                    wrong_history_inventory.to_mapping()

                correct_rating_lineage = (
                    target_white.operational_rating_evidence_acquisition_lineage_id
                )
                self.assertIsNotNone(correct_rating_lineage)
                wrong_rating_lineage = next(
                    item.lineage_id
                    for item in prior_entry.acquisition_lineages
                    if item.lineage_id != correct_rating_lineage
                )
                wrong_rating_perspective = replace(
                    target_white,
                    operational_rating_evidence_acquisition_lineage_id=(
                        wrong_rating_lineage
                    ),
                )
                wrong_rating_entry = replace(
                    target_entry,
                    perspectives=(
                        wrong_rating_perspective,
                        target_entry.perspectives[1],
                    ),
                )
                wrong_rating_inventory = replace(
                    inventory,
                    entries=(prior_entry, wrong_rating_entry),
                )
                with self.assertRaises(CandidateInventoryError):
                    wrong_rating_inventory.to_mapping()
                with self.assertRaises(CandidateInventoryError):
                    render_game_candidate_inventory_bytes(wrong_rating_inventory)

    def test_crossed_duplicate_clocks_cannot_erase_operational_rating(self) -> None:
        prior_a_game = _rating_game(
            0,
            start_minutes=0,
            retrieved_minutes=20,
            white="alpha",
            black="beta",
            white_rating=1600,
            source_game_id="crossed-prior",
        )
        prior_b_game = replace(
            prior_a_game,
            json_source_retrieved_at_utc=T0 + timedelta(minutes=70),
            pgn_source_retrieved_at_utc=T0 + timedelta(minutes=70),
        )
        target_game = _rating_game(
            1,
            start_minutes=60,
            white="alpha",
            black="beta",
            source_game_id="crossed-target",
        )
        lineage_a = semantic_id("candidate-acquisition-lineage-v1", {"lineage": "a"})
        lineage_b = semantic_id("candidate-acquisition-lineage-v1", {"lineage": "b"})
        lineage_a_value = SimpleNamespace(
            analysis=_rating_analysis(prior_a_game),
            lineage_id=lineage_a,
            operational_available_at_utc=T0 + timedelta(minutes=120),
        )
        lineage_b_value = SimpleNamespace(
            analysis=_rating_analysis(prior_b_game),
            lineage_id=lineage_b,
            operational_available_at_utc=T0 + timedelta(minutes=80),
        )
        target_analysis = _rating_analysis(target_game)
        rating_bounds = PregameRatingBounds(
            max_games=4,
            max_observations=8,
            max_targets=8,
            max_candidate_checks=100,
        )

        def resolve(selected):
            batch = resolve_walk_forward_pregame_ratings(
                (selected.analysis, target_analysis),
                availability_policy=RatingAvailabilityPolicy.OPERATIONAL_SOURCE,
                bounds=rating_bounds,
            )
            return next(
                item
                for item in batch.resolutions
                if item.target.source_game_id == target_game.source_game_id
                and item.target.subject_player_id == "alpha"
            )

        alone = resolve(
            _select_rating_source_representative((lineage_a_value,))
        )
        selected = _select_rating_source_representative(
            (lineage_a_value, lineage_b_value)
        )
        reversed_selected = _select_rating_source_representative(
            (lineage_b_value, lineage_a_value)
        )
        combined = resolve(selected)
        naive_complete = resolve(
            _select_complete_evidence_representative(
                (lineage_a_value, lineage_b_value)
            )
        )

        self.assertIs(lineage_a_value, selected)
        self.assertIs(lineage_a_value, reversed_selected)
        self.assertIsNotNone(alone.evidence)
        self.assertEqual(alone.evidence, combined.evidence)
        self.assertIsNone(naive_complete.evidence)
        self.assertEqual(
            lineage_a,
            _rating_evidence_acquisition_lineage_id(
                combined,
                {prior_a_game.source_game_id: lineage_a},
            ),
        )

    def test_bounds_duplicates_nonfinite_and_forged_dto_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            values = _acquisitions(Path(directory) / "lab.sqlite3")
        with self.assertRaisesRegex(CandidateInventoryError, "repeats an acquisition"):
            build_game_candidate_inventory(values + (values[0],), manifest_id=MANIFEST_ID)
        with self.assertRaisesRegex(CandidateInventoryError, "exceed"):
            build_game_candidate_inventory(
                values,
                manifest_id=MANIFEST_ID,
                bounds=CandidateInventoryBounds(max_acquisitions=1),
            )
        with self.assertRaisesRegex(CandidateInventoryError, "finite"):
            replace(
                inventory_module.CandidatePerformanceSummary.from_upstream(
                    values[0].analysis.player_summaries[0]
                ),
                mean_wdl_loss_millionths=float("nan"),
            )
        forged = object.__new__(CandidateInventoryBounds)
        object.__setattr__(forged, "max_acquisitions", -1)
        object.__setattr__(forged, "max_games", 2)
        object.__setattr__(forged, "max_history_ids", 10)
        object.__setattr__(forged, "max_artifact_bytes", 1000)
        with self.assertRaises(CandidateInventoryError):
            build_game_candidate_inventory(values, manifest_id=MANIFEST_ID, bounds=forged)

    def test_canonical_bytes_reject_duplicate_nonfinite_deep_oversize_and_replay_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            inventory = build_game_candidate_inventory(
                _acquisitions(Path(directory) / "lab.sqlite3"),
                manifest_id=MANIFEST_ID,
            )
        raw = render_game_candidate_inventory_bytes(inventory)
        self.assertIs(
            inventory,
            validate_game_candidate_inventory_bytes(raw, replayed=inventory),
        )
        with self.assertRaisesRegex(CandidateInventoryError, "duplicate JSON key"):
            validate_game_candidate_inventory_bytes(
                b'{"a":1,"a":2}\n',
                replayed=inventory,
            )
        with self.assertRaisesRegex(CandidateInventoryError, "non-finite"):
            validate_game_candidate_inventory_bytes(b'{"a":NaN}\n', replayed=inventory)
        huge_integer = b'{"a":' + (b"9" * 5000) + b'}\n'
        with self.assertRaisesRegex(CandidateInventoryError, "strict JSON"):
            validate_game_candidate_inventory_bytes(
                huge_integer,
                replayed=inventory,
            )
        deep: object = 0
        for _ in range(40):
            deep = [deep]
        with self.assertRaisesRegex(CandidateInventoryError, "depth"):
            validate_game_candidate_inventory_bytes(
                (canonical_json(deep) + "\n").encode(),
                replayed=inventory,
            )
        mapping = json.loads(raw)
        mapping["claim_boundary"]["fit_performed"] = True
        mismatch = (canonical_json(mapping) + "\n").encode()
        with self.assertRaisesRegex(CandidateInventoryError, "source replay"):
            validate_game_candidate_inventory_bytes(mismatch, replayed=inventory)
        forged = object.__new__(GameCandidateInventory)
        for name in inventory.__dataclass_fields__:
            object.__setattr__(forged, name, getattr(inventory, name))
        tiny = object.__new__(CandidateInventoryBounds)
        object.__setattr__(tiny, "max_acquisitions", 1)
        object.__setattr__(tiny, "max_games", 1)
        object.__setattr__(tiny, "max_history_ids", 1)
        object.__setattr__(tiny, "max_artifact_bytes", 10)
        object.__setattr__(forged, "bounds", tiny)
        with self.assertRaisesRegex(CandidateInventoryError, "bytes exceed"):
            validate_game_candidate_inventory_bytes(b"01234567890", replayed=forged)

    def test_recursive_source_replay_rejects_nested_nan_url_control_and_tier_forgery(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            inventory = build_game_candidate_inventory(
                _acquisitions(Path(directory) / "lab.sqlite3"),
                manifest_id=MANIFEST_ID,
            )
        entry = inventory.entries[0]
        perspective = entry.perspectives[0]

        bad_summary = _clone_dto(
            perspective.side_evidence.performance,
            mean_wdl_loss_millionths=float("nan"),
        )
        bad_side = _clone_dto(perspective.side_evidence, performance=bad_summary)
        bad_perspective = _clone_dto(perspective, side_evidence=bad_side)
        bad_entry = _clone_dto(
            entry,
            perspectives=(bad_perspective, entry.perspectives[1]),
        )
        bad_entries = (bad_entry, *inventory.entries[1:])
        forged_nan = _clone_dto(inventory, entries=bad_entries)
        with self.assertRaisesRegex(CandidateInventoryError, "forged|finite"):
            render_game_candidate_inventory_bytes(forged_nan)

        wrong_url = _clone_dto(
            entry,
            canonical_game_url="https://www.chess.com/game/live/999999999999",
        )
        with self.assertRaisesRegex(CandidateInventoryError, "retained-source replay"):
            inventory_module.validate_game_candidate_inventory(
                _clone_dto(inventory, entries=(wrong_url, *inventory.entries[1:]))
            )

        wrong_history = _clone_dto(
            perspective.retrospective_history,
            normalized_control_id=semantic_id(
                "normalized-control-v1", {"wrong": True}
            ),
        )
        wrong_perspective = _clone_dto(
            perspective,
            retrospective_history=wrong_history,
        )
        wrong_history_entry = _clone_dto(
            entry,
            perspectives=(wrong_perspective, entry.perspectives[1]),
        )
        with self.assertRaisesRegex(CandidateInventoryError, "retained-source replay"):
            inventory_module.validate_game_candidate_inventory(
                _clone_dto(
                    inventory,
                    entries=(wrong_history_entry, *inventory.entries[1:]),
                )
            )

        wrong_tiers = _clone_dto(
            entry.tiers,
            feature_coverage=not entry.tiers.feature_coverage,
        )
        wrong_tier_entry = _clone_dto(entry, tiers=wrong_tiers)
        with self.assertRaises(CandidateInventoryError):
            inventory_module.validate_game_candidate_inventory(
                _clone_dto(
                    inventory,
                    entries=(wrong_tier_entry, *inventory.entries[1:]),
                )
            )

    def test_writer_create_reuse_conflict_mode_symlink_rebind_and_staging_poison(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            inventory = build_game_candidate_inventory(
                _acquisitions(root / "lab.sqlite3"),
                manifest_id=MANIFEST_ID,
            )
            output = root / "candidate.json"
            created = write_game_candidate_inventory(output, inventory)
            self.assertIs(CandidateWriteStatus.CREATED, created.status)
            self.assertFalse(hasattr(inventory_module, "CandidateWriteResult"))
            self.assertFalse(hasattr(created, "to_mapping"))
            self.assertFalse(hasattr(created, "write_result_id"))
            self.assertEqual(0o600, output.stat().st_mode & 0o777)
            reused = write_game_candidate_inventory(output, inventory)
            self.assertIs(CandidateWriteStatus.REUSED, reused.status)
            output.write_bytes(b"conflict\n")
            os.chmod(output, 0o600)
            with self.assertRaisesRegex(CandidateInventoryError, "conflicting"):
                write_game_candidate_inventory(output, inventory)
            output.unlink()
            output.write_bytes(render_game_candidate_inventory_bytes(inventory))
            os.chmod(output, 0o644)
            with self.assertRaisesRegex(CandidateInventoryError, "0600"):
                write_game_candidate_inventory(output, inventory)
            output.unlink()
            target = root / "target.json"
            target.write_text("x")
            output.symlink_to(target)
            with self.assertRaises(CandidateInventoryError):
                write_game_candidate_inventory(output, inventory)
            output.unlink()

            poison = root / f".{output.name}.fixed.tmp"
            poison.symlink_to(target)
            with patch.object(inventory_module.secrets, "token_hex", return_value="fixed"):
                with self.assertRaisesRegex(CandidateInventoryError, "staging"):
                    write_game_candidate_inventory(output, inventory)
            self.assertTrue(poison.is_symlink())

            parent = root / "bound"
            parent.mkdir()
            rebound_output = parent / "candidate.json"
            original_open = inventory_module._open_direct_parent

            def rebind(path: Path) -> int:
                descriptor = original_open(path)
                old = root / "old-bound"
                parent.rename(old)
                parent.mkdir()
                return descriptor

            with patch.object(inventory_module, "_open_direct_parent", side_effect=rebind):
                with self.assertRaises(CandidateInventoryError):
                    write_game_candidate_inventory(rebound_output, inventory)
            self.assertFalse(rebound_output.exists())

    def test_writer_preserves_concurrent_replacement_and_cleans_early_stage_failures(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            inventory = build_game_candidate_inventory(
                _acquisitions(root / "lab.sqlite3"),
                manifest_id=MANIFEST_ID,
            )
            output = root / "candidate.json"
            original_read = inventory_module._read_direct_at
            calls = 0

            def replace_before_verify(parent_fd, path, maximum):
                nonlocal calls
                calls += 1
                if calls == 2:
                    output.unlink()
                    output.write_bytes(b"concurrent replacement\n")
                    os.chmod(output, 0o600)
                return original_read(parent_fd, path, maximum)

            with patch.object(
                inventory_module,
                "_read_direct_at",
                side_effect=replace_before_verify,
            ):
                with self.assertRaisesRegex(CandidateInventoryError, "conflicting"):
                    write_game_candidate_inventory(output, inventory)
            self.assertEqual(b"concurrent replacement\n", output.read_bytes())
            output.unlink()

            for failure in ("write", "fsync", "final-fstat"):
                with self.subTest(failure=failure):
                    if failure == "write":
                        context = patch.object(
                            inventory_module.os,
                            "write",
                            side_effect=OSError("injected write failure"),
                        )
                    elif failure == "fsync":
                        context = patch.object(
                            inventory_module.os,
                            "fsync",
                            side_effect=OSError("injected fsync failure"),
                        )
                    else:
                        original_fstat = inventory_module.os.fstat
                        fstat_calls = 0

                        def fail_final_fstat(descriptor):
                            nonlocal fstat_calls
                            fstat_calls += 1
                            if fstat_calls == 2:
                                raise OSError("injected final fstat failure")
                            return original_fstat(descriptor)

                        context = patch.object(
                            inventory_module.os,
                            "fstat",
                            side_effect=fail_final_fstat,
                        )
                    with context:
                        with self.assertRaises(CandidateInventoryError):
                            write_game_candidate_inventory(output, inventory)
                    self.assertFalse(output.exists())
                    self.assertEqual([], list(root.glob(f".{output.name}.*.tmp")))

    def test_writer_rejects_same_inode_mutation_at_final_create_and_reuse_binding(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            inventory = build_game_candidate_inventory(
                _acquisitions(root / "lab.sqlite3"),
                manifest_id=MANIFEST_ID,
            )
            output = root / "candidate.json"
            original_binding = inventory_module._binding_matches

            def exercise(*, reuse: bool) -> None:
                calls = 0

                def mutate_before_final_check(path, parent_fd, name, metadata):
                    nonlocal calls
                    calls += 1
                    if calls == 2:
                        output.write_bytes(b"same-inode mutation after validation\n")
                    return original_binding(path, parent_fd, name, metadata)

                with patch.object(
                    inventory_module,
                    "_binding_matches",
                    side_effect=mutate_before_final_check,
                ):
                    with self.assertRaisesRegex(
                        CandidateInventoryError,
                        "final pathname binding",
                    ):
                        write_game_candidate_inventory(output, inventory)
                if reuse:
                    self.assertEqual(
                        b"same-inode mutation after validation\n",
                        output.read_bytes(),
                    )
                else:
                    self.assertFalse(output.exists())

            exercise(reuse=False)
            output.write_bytes(render_game_candidate_inventory_bytes(inventory))
            os.chmod(output, 0o600)
            exercise(reuse=True)
