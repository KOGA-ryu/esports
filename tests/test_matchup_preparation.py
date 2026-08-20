from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from analysis_integration_support import opening_book_for_moves
from probability_lab import matchup_preparation as matchup_preparation_module
from probability_lab.analysis_pipeline import run_analysis_pipeline
from probability_lab.chesscom import (
    ChessComCollector,
    ChessComEvidenceStore,
    ChessComRequest,
)
from probability_lab.matchup_preparation import (
    CALIBRATION_REQUIRED_BLOCKER,
    CHESSCOM_TARGET_EVENT_CONTRACT_VERSION,
    PREPARED_MATCHUP_CONTRACT_VERSION,
    TARGET_OPENING_NOT_OBSERVED_REASON,
    ChessComTargetEventArtifact,
    DeclaredScenarioProvenance,
    MatchupPreparationError,
    PreparedMatchupWriteStatus,
    SourceObservedScheduleProvenance,
    load_chesscom_target_event,
    parse_chesscom_target_event,
    prepare_player_matchup,
    render_chesscom_target_event,
    render_prepared_matchup,
    validate_prepared_matchup_bytes,
    write_prepared_matchup,
)
from probability_lab.move_vocabulary import MoveVocabularyParameters
from probability_lab.performance_evidence import run_performance_batch
from probability_lab.performance_replay import read_persisted_performance_runs
from probability_lab.player_profiles import OpeningEvidence, OpeningStatus, ProfileColor
from probability_lab.pregame_ratings import RatingAvailabilityPolicy
from probability_lab.profile_adapter import ProfileAdapterSelection
from probability_lab.profile_evidence import build_player_profile_evidence
from test_descriptive_analysis import _VariedLegalEngine
from test_performance_evidence import (
    MONTH_JSON,
    MONTH_PGN,
    RETRIEVED,
    _SequenceClient,
)
from test_profile_adapter import _bounds


WHITE = "alpha-fixture"
BLACK = "bravo-fixture"
DERIVED_AT = datetime(2025, 2, 2, tzinfo=timezone.utc)


def _two_player_bodies() -> tuple[bytes, bytes]:
    replacements = (
        ("hikaru-fixture", WHITE),
        ("opponent-one", BLACK),
        ("opponent-two", BLACK),
    )
    payload_text = MONTH_JSON.read_text()
    pgn_text = MONTH_PGN.read_text()
    for old, new in replacements:
        payload_text = payload_text.replace(old, new)
        pgn_text = pgn_text.replace(old, new)
    return payload_text.encode(), pgn_text.encode()


def _profile_artifact(path: Path, username: str):
    json_body, pgn_body = _two_player_bodies()
    store = ChessComEvidenceStore(path)
    collector = ChessComCollector(
        _SequenceClient([json_body, pgn_body]),  # type: ignore[arg-type]
        store,
        clock=lambda: RETRIEVED,
    )
    json_result = collector.collect(ChessComRequest.month_json(username, 2025, 1))
    pgn_result = collector.collect(ChessComRequest.month_pgn(username, 2025, 1))
    store.record_month_bundle(
        json_result,
        pgn_result,
        assessed_at_utc=RETRIEVED,
    )
    result = run_performance_batch(
        path,
        username=username,
        acquisition_id=json_result.acquisition.acquisition_id,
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
        clock=lambda: DERIVED_AT,
    )
    assert pipeline.error_games == 0
    selection = ProfileAdapterSelection(
        source_run_ids=(run.run_id,),
        tracked_username=username,
        expected_engine_config_id=run.engine.config_id,
        move_vocabulary_id=vocabulary.vocabulary_id,
        opening_corpus_id=book.corpus_id,
        expected_rated=True,
    )
    return build_player_profile_evidence(
        path,
        selection=selection,
        opening_book=book,
        profile_bounds=_bounds(),
    )


def _opening(artifact, *, status: OpeningStatus = OpeningStatus.MISSING):
    vocabulary = artifact.profile_batch.vocabulary
    return OpeningEvidence(
        status=status,
        opening_vocabulary_id=vocabulary.opening_vocabulary_id,
        opening_corpus_id=vocabulary.opening_corpus_id,
        opening_classifier_id=vocabulary.opening_classifier_id,
        terminal_path=("declared-opening",) if status is OpeningStatus.CLASSIFIED else (),
        reason=(TARGET_OPENING_NOT_OBSERVED_REASON if status is not OpeningStatus.CLASSIFIED else None),
    )


def _declared_target(artifact, *, event_start: datetime) -> ChessComTargetEventArtifact:
    return ChessComTargetEventArtifact(
        contract_version=CHESSCOM_TARGET_EVENT_CONTRACT_VERSION,
        provenance=DeclaredScenarioProvenance(
            declaration_id="acceptance-scenario:alpha-vs-bravo-v1",
            declared_at_utc=event_start - timedelta(hours=1),
        ),
        event_start_utc=event_start,
        white_player_id=WHITE,
        black_player_id=BLACK,
        rated=True,
        time_class="blitz",
        time_control="180+2",
        opening=_opening(artifact),
    )


class TargetEventArtifactTests(unittest.TestCase):
    def test_declared_target_strict_round_trip_and_claim_boundary(self) -> None:
        # Opening identities need only be exact identifiers for this parser test.
        opening = OpeningEvidence(
            status=OpeningStatus.MISSING,
            opening_vocabulary_id="opening-vocabulary:test-v1",
            opening_corpus_id="opening-corpus:test-v1",
            opening_classifier_id="opening-classifier:test-v1",
            reason=TARGET_OPENING_NOT_OBSERVED_REASON,
        )
        start = datetime(2026, 1, 2, tzinfo=timezone.utc)
        target = ChessComTargetEventArtifact(
            contract_version=CHESSCOM_TARGET_EVENT_CONTRACT_VERSION,
            provenance=DeclaredScenarioProvenance(
                declaration_id="scenario:test-v1",
                declared_at_utc=start - timedelta(minutes=1),
            ),
            event_start_utc=start,
            white_player_id=WHITE,
            black_player_id=BLACK,
            rated=True,
            time_class="blitz",
            time_control="180+2",
            opening=opening,
        )
        raw = render_chesscom_target_event(target)
        self.assertEqual(target, parse_chesscom_target_event(json.loads(raw)))
        mapping = target.to_mapping()
        self.assertFalse(mapping["claim_boundary"]["source_observed_scheduled_event"])
        self.assertFalse(mapping["claim_boundary"]["declared_scenario_is_schedule_evidence"])
        self.assertEqual("white", ProfileColor.WHITE.value)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "target.json"
            path.write_bytes(raw)
            path.chmod(0o600)
            self.assertEqual(target, load_chesscom_target_event(path.resolve()))
            with patch.object(
                matchup_preparation_module,
                "_binding_matches",
                return_value=False,
            ):
                with self.assertRaisesRegex(MatchupPreparationError, "rebound"):
                    load_chesscom_target_event(path.resolve())
            path.write_bytes(raw.rstrip(b"\n"))
            with self.assertRaisesRegex(MatchupPreparationError, "canonical JSON"):
                load_chesscom_target_event(path.resolve())

    def test_forged_context_and_schedule_claim_fail_closed(self) -> None:
        opening = OpeningEvidence(
            status=OpeningStatus.MISSING,
            opening_vocabulary_id="opening-vocabulary:test-v1",
            opening_corpus_id="opening-corpus:test-v1",
            opening_classifier_id="opening-classifier:test-v1",
            reason=TARGET_OPENING_NOT_OBSERVED_REASON,
        )
        start = datetime(2026, 1, 2, tzinfo=timezone.utc)
        target = ChessComTargetEventArtifact(
            contract_version=CHESSCOM_TARGET_EVENT_CONTRACT_VERSION,
            provenance=DeclaredScenarioProvenance(
                declaration_id="scenario:test-v1",
                declared_at_utc=start - timedelta(minutes=1),
            ),
            event_start_utc=start,
            white_player_id=WHITE,
            black_player_id=BLACK,
            rated=True,
            time_class="blitz",
            time_control="180+2",
            opening=opening,
        )
        forged = target.to_mapping()
        forged["claim_boundary"]["source_observed_scheduled_event"] = True
        with self.assertRaisesRegex(MatchupPreparationError, "derived identities"):
            parse_chesscom_target_event(forged)

        with self.assertRaisesRegex(
            MatchupPreparationError, "verified schedule-source adapter",
        ):
            ChessComTargetEventArtifact(
                contract_version=CHESSCOM_TARGET_EVENT_CONTRACT_VERSION,
                provenance=SourceObservedScheduleProvenance(
                    source_authority_id="schedule-source:test-v1",
                    source_record_id="schedule-record:test-v1",
                    source_payload_sha256="a" * 64,
                    source_retrieved_at_utc=start - timedelta(minutes=1),
                ),
                event_start_utc=start,
                white_player_id=WHITE,
                black_player_id=BLACK,
                rated=True,
                time_class="blitz",
                time_control="180+2",
                opening=opening,
            )

    def test_target_load_rejects_parent_rebind_before_direct_open(self) -> None:
        opening = OpeningEvidence(
            status=OpeningStatus.MISSING,
            opening_vocabulary_id="opening-vocabulary:test-v1",
            opening_corpus_id="opening-corpus:test-v1",
            opening_classifier_id="opening-classifier:test-v1",
            reason=TARGET_OPENING_NOT_OBSERVED_REASON,
        )
        start = datetime(2026, 1, 2, tzinfo=timezone.utc)
        target = ChessComTargetEventArtifact(
            contract_version=CHESSCOM_TARGET_EVENT_CONTRACT_VERSION,
            provenance=DeclaredScenarioProvenance(
                declaration_id="scenario:test-v1",
                declared_at_utc=start - timedelta(minutes=1),
            ),
            event_start_utc=start,
            white_player_id=WHITE,
            black_player_id=BLACK,
            rated=True,
            time_class="blitz",
            time_control="180+2",
            opening=opening,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            requested_parent = root / "requested"
            saved_parent = root / "saved"
            replacement_parent = root / "replacement"
            requested_parent.mkdir()
            replacement_parent.mkdir()
            requested = requested_parent / "target.json"
            requested.write_bytes(render_chesscom_target_event(target))
            requested.chmod(0o600)
            replacement = replacement_parent / requested.name
            replacement.write_bytes(render_chesscom_target_event(target))
            replacement.chmod(0o600)
            real_open = os.open
            swapped = False

            def swap_before_open(file, *args, **kwargs):
                nonlocal swapped
                if not swapped:
                    requested_parent.rename(saved_parent)
                    replacement_parent.rename(requested_parent)
                    swapped = True
                return real_open(file, *args, **kwargs)

            try:
                with patch.object(
                    matchup_preparation_module.os,
                    "open",
                    side_effect=swap_before_open,
                ):
                    with self.assertRaisesRegex(
                        MatchupPreparationError,
                        "parent was rebound",
                    ):
                        load_chesscom_target_event(requested)
            finally:
                if swapped:
                    requested_parent.rename(replacement_parent)
                    saved_parent.rename(requested_parent)


class PreparedMatchupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temporary = tempfile.TemporaryDirectory()
        root = Path(cls._temporary.name)
        cls.white = _profile_artifact(root / "white.sqlite3", WHITE)
        cls.black = _profile_artifact(root / "black.sqlite3", BLACK)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temporary.cleanup()

    def test_exact_profiles_prepare_reciprocal_descriptive_receipt(self) -> None:
        target = _declared_target(
            self.white,
            event_start=datetime(2025, 3, 1, tzinfo=timezone.utc),
        )
        prepared = prepare_player_matchup(
            self.white,
            self.black,
            target_event=target,
            availability_policy=RatingAvailabilityPolicy.OPERATIONAL_SOURCE,
        )

        self.assertEqual(PREPARED_MATCHUP_CONTRACT_VERSION, prepared.contract_version)
        self.assertEqual("complete", prepared.readiness.rating_status)
        self.assertEqual("blocked", prepared.readiness.calibrated_scoring_status)
        self.assertIn(
            CALIBRATION_REQUIRED_BLOCKER,
            prepared.readiness.calibrated_scoring_blockers,
        )
        self.assertEqual(WHITE, prepared.white_profile_snapshot.player_id)
        self.assertEqual(BLACK, prepared.black_profile_snapshot.player_id)
        self.assertIs(ProfileColor.WHITE, prepared.white_profile_snapshot.target.color)
        self.assertIs(ProfileColor.BLACK, prepared.black_profile_snapshot.target.color)
        self.assertEqual(
            prepared.white_profile_snapshot.target.player_rating_evidence,
            prepared.black_profile_snapshot.target.opponent_rating_evidence,
        )
        self.assertEqual(
            prepared.black_profile_snapshot.target.player_rating_evidence,
            prepared.white_profile_snapshot.target.opponent_rating_evidence,
        )
        self.assertTrue(
            all(
                item.player_rating_evidence is None
                and item.opponent_rating_evidence is None
                for item in (
                    *prepared.white_profile_snapshot.eligible_observations,
                    *prepared.black_profile_snapshot.eligible_observations,
                )
            )
        )
        raw = render_prepared_matchup(prepared)
        self.assertEqual(
            prepared,
            validate_prepared_matchup_bytes(
                raw,
                white_evidence=self.white,
                black_evidence=self.black,
                target_event=target,
                availability_policy=RatingAvailabilityPolicy.OPERATIONAL_SOURCE,
            ),
        )
        mapping = json.loads(raw)
        self.assertFalse(mapping["claim_boundary"]["matchup_scoring_invoked"])
        self.assertFalse(
            mapping["claim_boundary"]["calibrated_matchup_probability_available"]
        )
        self.assertEqual(prepared.artifact_id, mapping["artifact_id"])
        self.assertNotIn("baseline_probabilities", raw.decode())
        self.assertNotIn("adjusted_probabilities", raw.decode())

        forged_readiness = replace(
            prepared.readiness,
            calibrated_scoring_blockers=(
                CALIBRATION_REQUIRED_BLOCKER,
                "spurious-blocker-v1",
            ),
        )
        with self.assertRaisesRegex(MatchupPreparationError, "reconstruction"):
            replace(prepared, readiness=forged_readiness)

        forged = raw.replace(b'"rating_status":"complete"', b'"rating_status":"partial"')
        with self.assertRaisesRegex(MatchupPreparationError, "differ"):
            validate_prepared_matchup_bytes(
                forged,
                white_evidence=self.white,
                black_evidence=self.black,
                target_event=target,
                availability_policy=RatingAvailabilityPolicy.OPERATIONAL_SOURCE,
            )

    def test_policy_specific_rating_missingness_is_explicit(self) -> None:
        target = _declared_target(
            self.white,
            event_start=datetime(2025, 1, 3, tzinfo=timezone.utc),
        )
        retrospective = prepare_player_matchup(
            self.white,
            self.black,
            target_event=target,
            availability_policy=RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED,
        )
        operational = prepare_player_matchup(
            self.white,
            self.black,
            target_event=target,
            availability_policy=RatingAvailabilityPolicy.OPERATIONAL_SOURCE,
        )

        self.assertEqual("complete", retrospective.readiness.rating_status)
        self.assertEqual("missing", operational.readiness.rating_status)
        self.assertIsNotNone(retrospective.white_rating_resolution.evidence)
        self.assertIsNone(operational.white_rating_resolution.evidence)
        self.assertNotEqual(retrospective.artifact_id, operational.artifact_id)
        self.assertTrue(
            any("not-operationally-available" in item for item in operational.readiness.missing_reasons)
        )

    def test_color_substitution_and_rated_context_mismatch_fail_closed(self) -> None:
        target = _declared_target(
            self.white,
            event_start=datetime(2025, 3, 1, tzinfo=timezone.utc),
        )
        with self.assertRaisesRegex(MatchupPreparationError, "target colors"):
            prepare_player_matchup(
                self.black,
                self.white,
                target_event=target,
                availability_policy=RatingAvailabilityPolicy.OPERATIONAL_SOURCE,
            )
        with self.assertRaisesRegex(MatchupPreparationError, "rated partitions"):
            prepare_player_matchup(
                self.white,
                self.black,
                target_event=replace(target, rated=False),
                availability_policy=RatingAvailabilityPolicy.OPERATIONAL_SOURCE,
            )

    def test_shared_game_requires_reciprocal_outcome_and_opening_facts(self) -> None:
        target = _declared_target(
            self.white,
            event_start=datetime(2025, 3, 1, tzinfo=timezone.utc),
        )
        white_by_event = {
            item.event_id: item for item in self.white.profile_batch.observations
        }
        black_by_event = {
            item.event_id: item for item in self.black.profile_batch.observations
        }
        shared_event_id = sorted(set(white_by_event) & set(black_by_event))[0]
        forged_observations = tuple(
            replace(item, outcome=white_by_event[shared_event_id].outcome)
            if item.event_id == shared_event_id
            else item
            for item in self.black.profile_batch.observations
        )
        forged_batch = replace(
            self.black.profile_batch,
            observations=forged_observations,
        )
        forged_black = replace(self.black, profile_batch=forged_batch)

        with self.assertRaisesRegex(MatchupPreparationError, "not reciprocal"):
            prepare_player_matchup(
                self.white,
                forged_black,
                target_event=target,
                availability_policy=RatingAvailabilityPolicy.OPERATIONAL_SOURCE,
            )

    def test_safe_publication_is_mode_0600_idempotent_and_no_overwrite(self) -> None:
        target = _declared_target(
            self.white,
            event_start=datetime(2025, 3, 1, tzinfo=timezone.utc),
        )
        prepared = prepare_player_matchup(
            self.white,
            self.black,
            target_event=target,
            availability_policy=RatingAvailabilityPolicy.OPERATIONAL_SOURCE,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = (Path(directory) / "prepared.json").resolve()
            first = write_prepared_matchup(path, prepared)
            before = path.stat()
            second = write_prepared_matchup(path, prepared)
            after = path.stat()
            self.assertIs(PreparedMatchupWriteStatus.CREATED, first.status)
            self.assertIs(PreparedMatchupWriteStatus.REUSED, second.status)
            self.assertEqual(0o600, stat_mode(path))
            self.assertEqual((before.st_ino, before.st_mtime_ns), (after.st_ino, after.st_mtime_ns))
            self.assertEqual(render_prepared_matchup(prepared), path.read_bytes())

            different = prepare_player_matchup(
                self.white,
                self.black,
                target_event=target,
                availability_policy=RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED,
            )
            with self.assertRaisesRegex(MatchupPreparationError, "conflicts"):
                write_prepared_matchup(path, different)
            self.assertEqual(render_prepared_matchup(prepared), path.read_bytes())

    def test_publication_rejects_and_cleans_parent_rebind(self) -> None:
        target = _declared_target(
            self.white,
            event_start=datetime(2025, 3, 1, tzinfo=timezone.utc),
        )
        prepared = prepare_player_matchup(
            self.white,
            self.black,
            target_event=target,
            availability_policy=RatingAvailabilityPolicy.OPERATIONAL_SOURCE,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            requested_parent = root / "requested"
            saved_parent = root / "saved"
            replacement_parent = root / "replacement"
            requested_parent.mkdir()
            replacement_parent.mkdir()
            requested = requested_parent / "prepared.json"
            real_token_hex = matchup_preparation_module.secrets.token_hex
            swapped = False

            def swap_before_staging(length: int) -> str:
                nonlocal swapped
                if not swapped:
                    requested_parent.rename(saved_parent)
                    replacement_parent.rename(requested_parent)
                    swapped = True
                return real_token_hex(length)

            try:
                with patch.object(
                    matchup_preparation_module.secrets,
                    "token_hex",
                    side_effect=swap_before_staging,
                ):
                    with self.assertRaisesRegex(
                        MatchupPreparationError,
                        "parent or pathname was rebound",
                    ):
                        write_prepared_matchup(requested, prepared)
                self.assertFalse(requested.exists())
                self.assertFalse((saved_parent / requested.name).exists())
            finally:
                if swapped:
                    requested_parent.rename(replacement_parent)
                    saved_parent.rename(requested_parent)

    def test_publication_cleans_destination_when_staging_inode_is_poisoned(self) -> None:
        target = _declared_target(
            self.white,
            event_start=datetime(2025, 3, 1, tzinfo=timezone.utc),
        )
        prepared = prepare_player_matchup(
            self.white,
            self.black,
            target_event=target,
            availability_policy=RatingAvailabilityPolicy.OPERATIONAL_SOURCE,
        )
        raw = render_prepared_matchup(prepared)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = root / "prepared.json"
            real_link = os.link

            def poison_then_link(source, destination, *args, **kwargs):
                descriptor = os.open(
                    source,
                    os.O_WRONLY | os.O_TRUNC,
                    dir_fd=kwargs["src_dir_fd"],
                )
                try:
                    view = memoryview(b"X" * len(raw))
                    while view:
                        written = os.write(descriptor, view)
                        view = view[written:]
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
                return real_link(source, destination, *args, **kwargs)

            with patch.object(
                matchup_preparation_module.os,
                "link",
                side_effect=poison_then_link,
            ):
                with self.assertRaises(MatchupPreparationError):
                    write_prepared_matchup(path, prepared)
            self.assertFalse(path.exists())
            self.assertFalse(tuple(root.glob(".prepared.json.*.tmp")))


def stat_mode(path: Path) -> int:
    return os.stat(path).st_mode & 0o777


if __name__ == "__main__":
    unittest.main()
