from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest

from analysis_integration_support import (
    LegalPositionEngine,
    later_clock,
    opening_book_for_moves,
    unknown_opening_book,
)
from probability_lab.canonical import semantic_id
from probability_lab.candidate_inventory import (
    CandidateAcquisition,
    build_game_candidate_inventory,
)
from probability_lab.classification_evidence import (
    ClassificationEvidenceStore,
    derive_game_classification_evidence,
    read_classification_evidence,
)
from probability_lab.descriptive_analysis import (
    DescriptiveAnalysisBounds,
    DescriptiveAnalysisError,
    build_descriptive_report,
)
from probability_lab.ledger import LedgerConflictError
from probability_lab.move_evidence import MoveEvidenceStore, read_move_game_evidence
from probability_lab.move_vocabulary import derive_move_game_evidence
from probability_lab.performance_evidence import (
    run_performance_batch,
    run_performance_source_batch,
)
from probability_lab.performance_replay import (
    PerformanceReplayError,
    read_persisted_performance_runs,
)
from probability_lab.performance_run_contracts import (
    PerformanceRunContractError,
    is_supported_performance_run_id,
    performance_run_version,
)
from probability_lab.profile_adapter import (
    ProfileAdapterBounds,
    ProfileAdapterSelection,
    read_player_profile_observations,
)
from probability_lab.profile_evidence import build_player_profile_evidence
from test_performance_evidence import RETRIEVED, USERNAME
from test_performance_source_contracts import _create_legacy, _create_subset


def _v2_run(path: Path):
    bundle_id = _create_subset(path)
    result = run_performance_source_batch(
        path,
        username=USERNAME,
        bundle_id=bundle_id,
        engine=LegalPositionEngine(),
        clock=lambda: RETRIEVED,
        max_games=10,
    )
    assert result.run_id is not None
    persisted = read_persisted_performance_runs(path, run_ids=(result.run_id,))[0]
    assert persisted.source_receipt is not None
    return persisted


class PerformanceV2DownstreamTests(unittest.TestCase):
    def test_shared_run_identity_contract_classifies_only_v1_and_v2(self) -> None:
        v1 = "performance-analysis-run-v1:" + "a" * 64
        v2 = "performance-analysis-run-v2:" + "b" * 64
        self.assertTrue(is_supported_performance_run_id(v1))
        self.assertTrue(is_supported_performance_run_id(v2))
        self.assertEqual(1, performance_run_version(v1))
        self.assertEqual(2, performance_run_version(v2))
        for malformed in (
            "performance-analysis-run-v3:" + "c" * 64,
            "performance-analysis-run-v2:" + "C" * 64,
            "performance-analysis-run-v2:" + "d" * 63,
            None,
        ):
            with self.subTest(malformed=malformed):
                self.assertFalse(is_supported_performance_run_id(malformed))
                with self.assertRaises(PerformanceRunContractError):
                    performance_run_version(malformed)

    def test_v2_move_evidence_round_trip_requires_complete_source_replay(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "subset.sqlite3"
            persisted = _v2_run(path)
            analysis = persisted.games[0]
            evidence = derive_move_game_evidence(
                analysis,
                source_run_id=persisted.run_id,
                engine_contract=persisted.engine,
                derived_at_utc=later_clock(),
            )
            store = MoveEvidenceStore(path)
            first = store.record(evidence)
            loaded = read_move_game_evidence(path, evidence.evidence_id)
            second = store.record(evidence)

        self.assertEqual(evidence, loaded)
        self.assertEqual(1, first["evidence_set"])
        self.assertEqual({key: 0 for key in first}, second)

    def test_v2_classification_round_trip_requires_complete_source_replay(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "subset.sqlite3"
            persisted = _v2_run(path)
            analysis = persisted.games[0]
            book = opening_book_for_moves(analysis.game.uci_game.moves)
            evidence = derive_game_classification_evidence(
                analysis,
                source_run_id=persisted.run_id,
                engine_contract=persisted.engine,
                book=book,
                derived_at_utc=later_clock(),
            )
            store = ClassificationEvidenceStore(path)
            first = store.record(evidence, source_analysis=analysis, book=book)
            loaded = read_classification_evidence(
                path,
                evidence.evidence_id,
                book=book,
            )
            second = store.record(evidence, source_analysis=analysis, book=book)

        self.assertEqual(evidence, loaded)
        self.assertEqual(1, first["evidence_set"])
        self.assertEqual({key: 0 for key in first}, second)

    def test_v2_descriptive_report_binds_replayed_derived_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "subset.sqlite3"
            persisted = _v2_run(path)
            analysis = persisted.games[0]
            move = derive_move_game_evidence(
                analysis,
                source_run_id=persisted.run_id,
                engine_contract=persisted.engine,
                derived_at_utc=later_clock(),
            )
            MoveEvidenceStore(path).record(move)
            book = opening_book_for_moves(analysis.game.uci_game.moves)
            classification = derive_game_classification_evidence(
                analysis,
                source_run_id=persisted.run_id,
                engine_contract=persisted.engine,
                book=book,
                derived_at_utc=later_clock(),
            )
            ClassificationEvidenceStore(path).record(
                classification,
                source_analysis=analysis,
                book=book,
            )
            report = build_descriptive_report(
                path,
                source_run_ids=(persisted.run_id,),
                tracked_username=USERNAME,
                vocabulary_id=move.parameters.vocabulary_id,
                opening_corpus_id=book.corpus_id,
                bounds=DescriptiveAnalysisBounds(
                    max_runs=1,
                    max_games=2,
                    max_moves=20,
                    max_positions=30,
                    max_opening_rows=30,
                    max_groups=100,
                ),
            )

        self.assertEqual((persisted.run_id,), report.source_run_ids)
        self.assertEqual(1, report.selected_counts.games)
        self.assertEqual(persisted.run_id, report.lineage[0].source_run_id)

    def test_v2_profile_adapters_bind_the_complete_replayed_lineage(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "subset.sqlite3"
            persisted = _v2_run(path)
            analysis = persisted.games[0]
            move = derive_move_game_evidence(
                analysis,
                source_run_id=persisted.run_id,
                engine_contract=persisted.engine,
                derived_at_utc=later_clock(),
            )
            MoveEvidenceStore(path).record(move)
            book = opening_book_for_moves(analysis.game.uci_game.moves)
            classification = derive_game_classification_evidence(
                analysis,
                source_run_id=persisted.run_id,
                engine_contract=persisted.engine,
                book=book,
                derived_at_utc=later_clock(),
            )
            ClassificationEvidenceStore(path).record(
                classification,
                source_analysis=analysis,
                book=book,
            )
            selection = ProfileAdapterSelection(
                source_run_ids=(persisted.run_id,),
                tracked_username=persisted.username,
                expected_engine_config_id=persisted.engine.config_id,
                move_vocabulary_id=move.parameters.vocabulary_id,
                opening_corpus_id=book.corpus_id,
                expected_rated=analysis.game.rated,
            )
            bounds = ProfileAdapterBounds(
                max_runs=1,
                max_games=2,
                max_moves=20,
                max_positions=30,
                max_opening_rows=30,
                max_groups=100,
            )
            batch = read_player_profile_observations(
                path,
                selection=selection,
                opening_book=book,
                bounds=bounds,
            )
            artifact = build_player_profile_evidence(
                path,
                selection=selection,
                opening_book=book,
                profile_bounds=bounds,
            )
            manifest_id = semantic_id(
                "chess-cohort-manifest-v1",
                {"fixture": "performance-v2-downstream"},
            )
            acquisition = CandidateAcquisition(
                manifest_id=manifest_id,
                cohort_username=persisted.username,
                store_path=path.resolve(),
                source_profile_artifact_id=artifact.artifact_id,
                source_profile_batch_id=artifact.profile_batch.batch_id,
                source_profile_selection_id=(
                    artifact.profile_batch.selection.selection_id
                ),
                source_rated_partition_id=(
                    artifact.profile_batch.rated_partition.partition_id
                ),
                run=persisted,
                analysis=analysis,
                profile_lineage=artifact.profile_batch.verified_lineage[0],
                rated_partition_entry=(
                    artifact.profile_batch.rated_partition.entries[0]
                ),
                move=move,
                classification=classification,
            )
            inventory = build_game_candidate_inventory(
                (acquisition,),
                manifest_id=manifest_id,
            )

        self.assertEqual((persisted.run_id,), batch.selection.source_run_ids)
        self.assertEqual(1, len(batch.observations))
        self.assertEqual(1, artifact.verified_game_count)
        self.assertEqual(persisted.run_id, artifact.performance_replay[0].source_run_id)
        self.assertEqual(1, len(inventory.entries))
        self.assertEqual(
            persisted.run_id,
            inventory.entries[0].acquisition_lineages[0].run.run_id,
        )

    def test_mixed_v1_v2_profile_selection_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "mixed.sqlite3"
            legacy_json_id, _ = _create_legacy(path)
            subset_bundle_id = _create_subset(path)
            engine = LegalPositionEngine()
            legacy_result = run_performance_batch(
                path,
                username=USERNAME,
                acquisition_id=legacy_json_id,
                engine=engine,
                clock=lambda: RETRIEVED,
                game_offset=1,
                max_games=1,
            )
            v2_result = run_performance_source_batch(
                path,
                username=USERNAME,
                bundle_id=subset_bundle_id,
                engine=engine,
                clock=lambda: RETRIEVED,
                max_games=10,
            )
            assert legacy_result.run_id is not None and v2_result.run_id is not None
            run_ids = tuple(sorted((legacy_result.run_id, v2_result.run_id)))
            runs = read_persisted_performance_runs(path, run_ids=run_ids)
            book = unknown_opening_book()
            vocabulary_id = None
            move_store = MoveEvidenceStore(path)
            classification_store = ClassificationEvidenceStore(path)
            for run in runs:
                analysis = run.games[0]
                move = derive_move_game_evidence(
                    analysis,
                    source_run_id=run.run_id,
                    engine_contract=run.engine,
                    derived_at_utc=later_clock(),
                )
                move_store.record(move)
                vocabulary_id = move.parameters.vocabulary_id
                classification = derive_game_classification_evidence(
                    analysis,
                    source_run_id=run.run_id,
                    engine_contract=run.engine,
                    book=book,
                    derived_at_utc=later_clock(),
                )
                classification_store.record(
                    classification,
                    source_analysis=analysis,
                    book=book,
                )
            assert vocabulary_id is not None
            selection = ProfileAdapterSelection(
                source_run_ids=run_ids,
                tracked_username=USERNAME,
                expected_engine_config_id=engine.contract.config_id,
                move_vocabulary_id=vocabulary_id,
                opening_corpus_id=book.corpus_id,
                expected_rated=True,
            )
            bounds = ProfileAdapterBounds(
                max_runs=2,
                max_games=4,
                max_moves=100,
                max_positions=120,
                max_opening_rows=100,
                max_groups=100,
            )
            first = read_player_profile_observations(
                path,
                selection=selection,
                opening_book=book,
                bounds=bounds,
            )
            second = read_player_profile_observations(
                path,
                selection=selection,
                opening_book=book,
                bounds=bounds,
            )

        self.assertEqual(first, second)
        self.assertEqual(run_ids, first.selection.source_run_ids)
        self.assertEqual(2, len(first.observations))

    def test_v2_companion_removal_invalidates_derived_readers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "subset.sqlite3"
            persisted = _v2_run(path)
            analysis = persisted.games[0]
            move = derive_move_game_evidence(
                analysis,
                source_run_id=persisted.run_id,
                engine_contract=persisted.engine,
                derived_at_utc=later_clock(),
            )
            MoveEvidenceStore(path).record(move)
            book = opening_book_for_moves(analysis.game.uci_game.moves)
            classification = derive_game_classification_evidence(
                analysis,
                source_run_id=persisted.run_id,
                engine_contract=persisted.engine,
                book=book,
                derived_at_utc=later_clock(),
            )
            ClassificationEvidenceStore(path).record(
                classification,
                source_analysis=analysis,
                book=book,
            )
            with closing(sqlite3.connect(path)) as connection:
                connection.execute(
                    "DROP TRIGGER performance_analysis_run_contracts_v2_append_only_delete"
                )
                connection.execute(
                    "DELETE FROM performance_analysis_run_contracts_v2 WHERE run_id = ?",
                    (persisted.run_id,),
                )
                connection.commit()

            with self.assertRaisesRegex(
                LedgerConflictError,
                "v2 move evidence source replay failed",
            ):
                read_move_game_evidence(path, move.evidence_id)
            with self.assertRaises(PerformanceReplayError):
                read_classification_evidence(
                    path,
                    classification.evidence_id,
                    book=book,
                )
            with self.assertRaisesRegex(
                DescriptiveAnalysisError,
                "complete retained-source replay",
            ):
                build_descriptive_report(
                    path,
                    source_run_ids=(persisted.run_id,),
                    tracked_username=USERNAME,
                    vocabulary_id=move.parameters.vocabulary_id,
                    opening_corpus_id=book.corpus_id,
                    bounds=DescriptiveAnalysisBounds(
                        max_runs=1,
                        max_games=2,
                        max_moves=20,
                        max_positions=30,
                        max_opening_rows=30,
                        max_groups=100,
                    ),
                )


if __name__ == "__main__":
    unittest.main()
