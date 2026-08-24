from __future__ import annotations

"""Scientific and adversarial tests for the pure 39-cell projection kernel."""

from dataclasses import fields, replace
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import subprocess
import unittest
from unittest import mock
import urllib.request

from probability_lab import board_structure_descriptive_observations as observations
from probability_lab.board_structure_descriptive_observations import (
    BoardStructureDescriptiveMeasurementV1,
    BoardStructureDescriptiveObservationsError,
    BoardStructureDescriptivePlayerGameVectorV1,
    DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1,
    project_board_structure_player_game_descriptive_v1,
)
from probability_lab.board_structure_exposure import (
    ACTORS,
    BINARY_MATRIX_CELLS,
    BINARY_METRIC_CODES,
    MATERIAL_MATRIX_CELLS,
    MATERIAL_STATES,
    PHASE_CELLS,
    BinaryDecisionExposure,
    BinaryStructureTransition,
    BinaryTransitionActor,
    CastlingCompletionEvent,
    ConditionalTransitionRate,
    MaterialDecisionExposure,
    MaterialRelationTransition,
    MaterialTransitionActor,
    PlayerGameBoardStructureEvidence,
    SourceLineage,
)
from probability_lab.canonical import semantic_id
from probability_lab.chess_classification import (
    CHESS_POSITION_CLASSIFIER_VERSION,
    CHESS_POSITION_ID_VERSION,
    CHESS_REPLAY_STATE_ID_VERSION,
)
from probability_lab.pregame_ratings import chesscom_normalized_control_id


PPM = 1_000_000


def _content_id(prefix: str, label: str) -> str:
    return semantic_id(prefix, {"fixture": label})


def _rate(
    kind: str,
    *,
    denominator: int,
    numerator: int,
) -> ConditionalTransitionRate:
    if denominator:
        return ConditionalTransitionRate(
            kind=kind,
            status="observed",
            reason_code=None,
            opportunity_count=denominator,
            event_count=numerator,
            event_ppm=(numerator * PPM + denominator // 2) // denominator,
        )
    return ConditionalTransitionRate(
        kind=kind,
        status="not_applicable",
        reason_code=(
            "no_unexposed_origin_transitions"
            if kind == "entry"
            else "no_exposed_origin_transitions"
        ),
        opportunity_count=0,
        event_count=None,
        event_ppm=None,
    )


def _binary_actor(actor: str, transition_count: int) -> BinaryTransitionActor:
    return BinaryTransitionActor(
        actor=actor,
        transition_count=transition_count,
        matrix_counts=tuple(
            (cell, transition_count if cell == "false_false" else 0)
            for cell in BINARY_MATRIX_CELLS
        ),
        entry=_rate("entry", denominator=transition_count, numerator=0),
        exit=_rate("exit", denominator=0, numerator=0),
    )


def _binary_exposure(metric: str, phase: str) -> BinaryDecisionExposure:
    opportunities = {"all": 128, "opening": 64, "middlegame": 64, "endgame": 0}[phase]
    exposed = {"all": 1, "opening": 0, "middlegame": 1, "endgame": None}[phase]
    if not opportunities:
        return BinaryDecisionExposure(
            metric_code=metric,
            phase=phase,
            status="not_applicable",
            reason_code="no_player_decisions_in_phase",
            opportunity_count=0,
            exposed_count=None,
            exposure_ppm=None,
        )
    assert exposed is not None
    return BinaryDecisionExposure(
        metric_code=metric,
        phase=phase,
        status="observed",
        reason_code=None,
        opportunity_count=opportunities,
        exposed_count=exposed,
        exposure_ppm=(exposed * PPM + opportunities // 2) // opportunities,
    )


def _material_exposure(phase: str) -> MaterialDecisionExposure:
    values = {
        # The all-phase signed mean is exactly -1/128. Its fixed-point value
        # must therefore round half away from zero to -7,813.
        "all": (128, 1, 126, 1, -1, -2, 1),
        "opening": (64, 0, 63, 1, -2, -2, 0),
        "middlegame": (64, 1, 63, 0, 1, 0, 1),
        "endgame": (0, None, None, None, None, None, None),
    }[phase]
    decisions, ahead, equal, behind, signed_sum, minimum, maximum = values
    if not decisions:
        return MaterialDecisionExposure(
            phase=phase,
            status="not_applicable",
            reason_code="no_player_decisions_in_phase",
            decision_count=0,
            ahead_count=None,
            equal_count=None,
            behind_count=None,
            signed_delta_sum=None,
            minimum_delta=None,
            maximum_delta=None,
        )
    return MaterialDecisionExposure(
        phase=phase,
        status="observed",
        reason_code=None,
        decision_count=decisions,
        ahead_count=ahead,
        equal_count=equal,
        behind_count=behind,
        signed_delta_sum=signed_sum,
        minimum_delta=minimum,
        maximum_delta=maximum,
    )


def _material_actor(actor: str, transition_count: int) -> MaterialTransitionActor:
    return MaterialTransitionActor(
        actor=actor,
        transition_count=transition_count,
        matrix_counts=tuple(
            (cell, transition_count if cell == "equal_equal" else 0)
            for cell in MATERIAL_MATRIX_CELLS
        ),
    )


def _player_game() -> PlayerGameBoardStructureEvidence:
    event_start = datetime(2025, 1, 4, 0, 0, tzinfo=timezone.utc)
    game_end = datetime(2025, 1, 4, 0, 10, tzinfo=timezone.utc)
    json_retrieved = datetime(2025, 1, 4, 0, 11, tzinfo=timezone.utc)
    pgn_retrieved = datetime(2025, 1, 4, 0, 12, tzinfo=timezone.utc)
    source_game_id = "descriptive-fixture-game"
    neutral_id = _content_id(
        "chess-board-source-neutral-facts-v1",
        "neutral",
    )
    lineage = SourceLineage(
        cohort_player_id="alpha",
        bundle_projection_id=_content_id(
            "chess-board-structure-source-bundle-v1",
            "bundle",
        ),
        source_game_id=source_game_id,
        source_neutral_facts_id=neutral_id,
        json_acquisition_id=_content_id("source-observation-v2", "json"),
        pgn_acquisition_id=_content_id("source-observation-v2", "pgn"),
        json_retrieved_at_utc=json_retrieved,
        pgn_retrieved_at_utc=pgn_retrieved,
        game_end_utc=game_end,
        source_available_at_utc=pgn_retrieved,
    )
    return PlayerGameBoardStructureEvidence(
        source_game_id=source_game_id,
        source_neutral_facts_id=neutral_id,
        source_lineages=(lineage,),
        operational_source_lineage_id=lineage.lineage_id,
        unordered_pair_id=semantic_id(
            "chess-unordered-player-pair-v1",
            {"players": ["alpha", "beta"]},
        ),
        utc_day="2025-01-04",
        player_manifest_tracked=True,
        opponent_manifest_tracked=False,
        player_id="alpha",
        opponent_id="beta",
        player_color="white",
        event_start_utc=event_start,
        game_end_utc=game_end,
        retrospective_available_after_utc=game_end,
        source_available_at_utc=pgn_retrieved,
        rules="chess",
        rated=True,
        time_class="blitz",
        time_control="180",
        normalized_control_id=chesscom_normalized_control_id(
            time_class="blitz",
            time_control="180",
        ),
        classifier_version=CHESS_POSITION_CLASSIFIER_VERSION,
        position_id_version=CHESS_POSITION_ID_VERSION,
        replay_state_id_version=CHESS_REPLAY_STATE_ID_VERSION,
        phase_rule_ids=("fixture-phase-rule-v1",),
        ply_count=256,
        source_position_count=257,
        player_move_count=128,
        opponent_move_count=128,
        uci_mainline_sha256="0" * 64,
        position_sequence_sha256="1" * 64,
        binary_exposures=tuple(
            _binary_exposure(metric, phase)
            for metric in BINARY_METRIC_CODES
            for phase in PHASE_CELLS
        ),
        binary_transitions=tuple(
            BinaryStructureTransition(
                metric_code=metric,
                actors=tuple(_binary_actor(actor, 128) for actor in ACTORS),
            )
            for metric in BINARY_METRIC_CODES
        ),
        material_exposures=tuple(
            _material_exposure(phase) for phase in PHASE_CELLS
        ),
        material_transition=MaterialRelationTransition(
            actors=tuple(_material_actor(actor, 128) for actor in ACTORS),
        ),
        castling_event=CastlingCompletionEvent(
            focal_player_event="kingside",
            opponent_event="queenside",
            joint_category="opposite_wing",
        ),
    )


def _by_code(
    vector: BoardStructureDescriptivePlayerGameVectorV1,
) -> dict[str, BoardStructureDescriptiveMeasurementV1]:
    return {item.metric_code: item for item in vector.measurements}


def _all_keys(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {
            key for nested in value.values() for key in _all_keys(nested)
        }
    if isinstance(value, list):
        return {key for nested in value for key in _all_keys(nested)}
    return set()


def _unchecked_dataclass_copy(value: object, **changes: object) -> object:
    output = object.__new__(type(value))
    for item in fields(type(value)):
        object.__setattr__(
            output,
            item.name,
            changes.get(item.name, getattr(value, item.name)),
        )
    return output


class _SpoofStr(str):
    """A value-equal string subclass that must never satisfy exact DTO types."""


class BoardStructureDescriptiveObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.player_game = _player_game()
        cls.vector = project_board_structure_player_game_descriptive_v1(
            cls.player_game
        )

    def test_public_surface_registry_and_order_are_exact(self) -> None:
        self.assertEqual(
            {
                "BoardStructureDescriptiveMetricDefinitionV1",
                "BoardStructureDescriptiveMetricRegistryV1",
                "BoardStructureDescriptiveMeasurementV1",
                "BoardStructureDescriptiveObservationsError",
                "BoardStructureDescriptivePlayerGameVectorV1",
                "DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1",
                "project_board_structure_player_game_descriptive_v1",
            },
            set(observations.__all__),
        )
        expected = (
            *(
                f"binary.{metric}.{phase}.share"
                for metric in BINARY_METRIC_CODES
                for phase in PHASE_CELLS
            ),
            *(
                f"material_relation.{state}.{phase}.share"
                for state in MATERIAL_STATES
                for phase in PHASE_CELLS
            ),
            *(f"material_delta_mean.{phase}" for phase in PHASE_CELLS),
            "focal_castling.any",
            "focal_castling.kingside",
            "focal_castling.queenside",
        )
        registry = DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1
        self.assertEqual(39, len(registry.definitions))
        self.assertEqual(
            expected,
            tuple(item.metric_code for item in registry.definitions),
        )
        self.assertEqual(
            expected,
            tuple(item.metric_code for item in self.vector.measurements),
        )
        self.assertTrue(
            all(
                item.maturity_status == "raw_descriptive"
                for item in registry.definitions
            )
        )
        self.assertTrue(
            all(item.quality_orientation == "none" for item in registry.definitions)
        )
        self.assertTrue(
            all(
                item.predictive_feature_eligible is False
                for item in registry.definitions
            )
        )
        self.assertTrue(
            all(item.uses_game_outcome is False for item in registry.definitions)
        )

    def test_projection_copies_identity_dependence_and_both_clocks_exactly(self) -> None:
        row = self.player_game
        vector = self.vector
        self.assertEqual(
            (
                DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1.registry_id,
                row._structural_id,
                row.source_game_id,
                row.player_id,
                row.opponent_id,
                row.player_color,
                row.player_manifest_tracked,
                row.opponent_manifest_tracked,
                row.unordered_pair_id,
                row.utc_day,
                row.normalized_control_id,
                row.event_start_utc,
                row.retrospective_available_after_utc,
                row.source_available_at_utc,
            ),
            (
                vector.metric_registry_id,
                vector.structural_player_game_id,
                vector.source_game_id,
                vector.player_id,
                vector.opponent_id,
                vector.player_color,
                vector.player_manifest_tracked,
                vector.opponent_manifest_tracked,
                vector.unordered_pair_id,
                vector.utc_day,
                vector.normalized_control_id,
                vector.event_start_utc,
                vector.retrospective_available_after_utc,
                vector.source_available_at_utc,
            ),
        )
        self.assertEqual("not_evaluated", vector.history_eligibility_status)
        self.assertEqual(
            "target_game_and_forecast_clock_not_supplied",
            vector.history_eligibility_reason_code,
        )
        self.assertIs(vector.player_manifest_tracked, True)
        self.assertIs(vector.opponent_manifest_tracked, False)
        self.assertIs(
            vector.to_mapping()["player_manifest_tracked"],
            True,
        )
        self.assertIs(
            vector.to_mapping()["opponent_manifest_tracked"],
            False,
        )
        self.assertLess(vector.event_start_utc, vector.retrospective_available_after_utc)
        self.assertLess(
            vector.retrospective_available_after_utc,
            vector.source_available_at_utc,
        )

    def test_binary_material_signed_and_castling_formulas_are_exact(self) -> None:
        cells = _by_code(self.vector)
        for receipt in self.player_game.binary_exposures:
            cell = cells[f"binary.{receipt.metric_code}.{receipt.phase}.share"]
            self.assertEqual(receipt.receipt_id, cell.upstream_receipt_id)
            self.assertEqual(receipt.status, cell.status)
            self.assertEqual(receipt.reason_code, cell.reason_code)
            self.assertEqual(receipt.exposed_count, cell.numerator)
            self.assertEqual(receipt.opportunity_count, cell.denominator)
            self.assertEqual(receipt.exposure_ppm, cell.value_ppm)

        for receipt in self.player_game.material_exposures:
            for state in MATERIAL_STATES:
                cell = cells[f"material_relation.{state}.{receipt.phase}.share"]
                self.assertEqual(receipt.receipt_id, cell.upstream_receipt_id)
                self.assertEqual(getattr(receipt, f"{state}_count"), cell.numerator)
                self.assertEqual(receipt.decision_count, cell.denominator)
            mean = cells[f"material_delta_mean.{receipt.phase}"]
            self.assertEqual(receipt.receipt_id, mean.upstream_receipt_id)
            self.assertEqual(receipt.signed_delta_sum, mean.numerator)
            self.assertEqual(receipt.decision_count, mean.denominator)

        castling = self.player_game.castling_event
        for suffix, expected in (("any", 1), ("kingside", 1), ("queenside", 0)):
            cell = cells[f"focal_castling.{suffix}"]
            self.assertEqual(castling.receipt_id, cell.upstream_receipt_id)
            self.assertEqual(("observed", None, expected, 1, expected * PPM), (
                cell.status,
                cell.reason_code,
                cell.numerator,
                cell.denominator,
                cell.value_ppm,
            ))

    def test_positive_denominator_zero_is_observed_but_zero_opportunity_is_na(self) -> None:
        cells = _by_code(self.vector)
        binary_zero = cells[
            f"binary.{BINARY_METRIC_CODES[0]}.opening.share"
        ]
        self.assertEqual(("observed", None, 0, 64, 0), (
            binary_zero.status,
            binary_zero.reason_code,
            binary_zero.numerator,
            binary_zero.denominator,
            binary_zero.value_ppm,
        ))
        material_zero = cells["material_relation.ahead.opening.share"]
        self.assertEqual(("observed", None, 0, 64, 0), (
            material_zero.status,
            material_zero.reason_code,
            material_zero.numerator,
            material_zero.denominator,
            material_zero.value_ppm,
        ))
        for code in (
            f"binary.{BINARY_METRIC_CODES[0]}.endgame.share",
            "material_relation.ahead.endgame.share",
            "material_delta_mean.endgame",
        ):
            cell = cells[code]
            self.assertEqual(
                (
                    "not_applicable",
                    "no_player_decisions_in_phase",
                    None,
                    0,
                    None,
                ),
                (
                    cell.status,
                    cell.reason_code,
                    cell.numerator,
                    cell.denominator,
                    cell.value_ppm,
                ),
            )

    def test_signed_mean_rounds_half_away_from_zero(self) -> None:
        cell = _by_code(self.vector)["material_delta_mean.all"]
        self.assertEqual((-1, 128, -7_813), (
            cell.numerator,
            cell.denominator,
            cell.value_ppm,
        ))

    def test_projection_is_pure_and_performs_no_external_io(self) -> None:
        with (
            mock.patch("builtins.open", side_effect=AssertionError("filesystem access")),
            mock.patch.object(Path, "open", side_effect=AssertionError("path access")),
            mock.patch.object(sqlite3, "connect", side_effect=AssertionError("DB access")),
            mock.patch.object(
                urllib.request,
                "urlopen",
                side_effect=AssertionError("network access"),
            ),
            mock.patch.object(
                subprocess,
                "run",
                side_effect=AssertionError("engine/process access"),
            ),
        ):
            projected = project_board_structure_player_game_descriptive_v1(
                self.player_game
            )
        self.assertEqual(self.vector.to_mapping(), projected.to_mapping())

    def test_no_outcome_opening_rating_or_quality_claim_enters_the_vector(self) -> None:
        mapping = self.vector.to_mapping()
        keys = _all_keys(mapping)
        self.assertFalse({"result", "outcome", "rating", "opening"} & keys)
        self.assertFalse(
            any(
                token in key.casefold()
                for key in keys
                for token in ("result", "outcome", "rating", "opening")
            )
        )
        self.assertTrue(
            all(
                definition.quality_orientation == "none"
                for definition in DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1.definitions
            )
        )

    def test_exact_types_replacement_forgery_and_registry_mutation_fail_closed(self) -> None:
        with self.assertRaises(BoardStructureDescriptiveObservationsError):
            project_board_structure_player_game_descriptive_v1(
                mock.Mock(spec=PlayerGameBoardStructureEvidence)
            )
        with self.assertRaises(BoardStructureDescriptiveObservationsError):
            replace(
                self.vector.measurements[0],
                numerator=1,
                value_ppm=0,
            )
        with self.assertRaises(BoardStructureDescriptiveObservationsError):
            replace(
                DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1,
                definitions=tuple(
                    reversed(
                        DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1.definitions
                    )
                ),
            )
        forged = _unchecked_dataclass_copy(
            self.vector,
            measurements=self.vector.measurements[:-1],
        )
        with self.assertRaises(BoardStructureDescriptiveObservationsError):
            _ = forged.vector_id
        with self.assertRaises(BoardStructureDescriptiveObservationsError):
            forged.to_mapping()

    def test_string_subclasses_cannot_cross_exact_dto_boundaries(self) -> None:
        observed = self.vector.measurements[0]
        not_applicable = _by_code(self.vector)[
            f"binary.{BINARY_METRIC_CODES[0]}.endgame.share"
        ]
        for label, build in (
            (
                "definition maturity",
                lambda: replace(
                    DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1.definitions[0],
                    maturity_status=_SpoofStr("raw_descriptive"),
                ),
            ),
            (
                "definition quality orientation",
                lambda: replace(
                    DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1.definitions[0],
                    quality_orientation=_SpoofStr("none"),
                ),
            ),
            (
                "measurement status",
                lambda: replace(observed, status=_SpoofStr("observed")),
            ),
            (
                "not-applicable reason",
                lambda: replace(
                    not_applicable,
                    reason_code=_SpoofStr("no_player_decisions_in_phase"),
                ),
            ),
            (
                "player color",
                lambda: replace(self.vector, player_color=_SpoofStr("white")),
            ),
            (
                "UTC day",
                lambda: replace(self.vector, utc_day=_SpoofStr("2025-01-04")),
            ),
            (
                "history status",
                lambda: replace(
                    self.vector,
                    history_eligibility_status=_SpoofStr("not_evaluated"),
                ),
            ),
            (
                "history reason",
                lambda: replace(
                    self.vector,
                    history_eligibility_reason_code=_SpoofStr(
                        "target_game_and_forecast_clock_not_supplied"
                    ),
                ),
            ),
        ):
            with self.subTest(label=label):
                with self.assertRaises(BoardStructureDescriptiveObservationsError):
                    build()

    def test_manifest_tracking_flags_are_exact_and_cannot_claim_no_tracked_side(self) -> None:
        for label, changes in (
            ("integer player flag", {"player_manifest_tracked": 1}),
            ("integer opponent flag", {"opponent_manifest_tracked": 0}),
            (
                "neither participant tracked",
                {
                    "player_manifest_tracked": False,
                    "opponent_manifest_tracked": False,
                },
            ),
        ):
            with self.subTest(label=label):
                with self.assertRaises(BoardStructureDescriptiveObservationsError):
                    replace(self.vector, **changes)

    def test_utc_day_requires_one_exact_canonical_iso_spelling(self) -> None:
        with self.assertRaises(BoardStructureDescriptiveObservationsError):
            replace(self.vector, utc_day="2025-1-4")

    def test_individually_valid_cells_cannot_break_vector_conservation(self) -> None:
        measurements = list(self.vector.measurements)
        by_code = {item.metric_code: index for index, item in enumerate(measurements)}

        binary_index = by_code[f"binary.{BINARY_METRIC_CODES[0]}.all.share"]
        binary = measurements[binary_index]
        measurements[binary_index] = replace(
            binary,
            numerator=2,
            value_ppm=(2 * PPM + binary.denominator // 2) // binary.denominator,
        )
        with self.assertRaises(BoardStructureDescriptiveObservationsError):
            replace(self.vector, measurements=tuple(measurements))

        measurements = tuple(
            item
            if item.metric_code.startswith("focal_castling.")
            else replace(
                item,
                status="not_applicable",
                reason_code="no_player_decisions_in_phase",
                numerator=None,
                denominator=0,
                value_ppm=None,
            )
            for item in self.vector.measurements
        )
        with self.assertRaises(BoardStructureDescriptiveObservationsError):
            replace(self.vector, measurements=measurements)
        forged = _unchecked_dataclass_copy(self.vector, measurements=measurements)
        with self.assertRaises(BoardStructureDescriptiveObservationsError):
            _ = forged.vector_id
        with self.assertRaises(BoardStructureDescriptiveObservationsError):
            forged.to_mapping()

        measurements = list(self.vector.measurements)
        binary_all_index = by_code[
            f"binary.{BINARY_METRIC_CODES[0]}.all.share"
        ]
        binary_opening_index = by_code[
            f"binary.{BINARY_METRIC_CODES[0]}.opening.share"
        ]
        measurements[binary_opening_index] = replace(
            measurements[binary_opening_index],
            upstream_receipt_id=measurements[
                binary_all_index
            ].upstream_receipt_id,
        )
        forged = _unchecked_dataclass_copy(
            self.vector,
            measurements=tuple(measurements),
        )
        with self.assertRaises(BoardStructureDescriptiveObservationsError):
            _ = forged.vector_id
        with self.assertRaises(BoardStructureDescriptiveObservationsError):
            forged.to_mapping()

        measurements = list(self.vector.measurements)
        foreign_material_receipt = measurements[
            by_code["material_delta_mean.middlegame"]
        ].upstream_receipt_id
        for code in (
            "material_relation.ahead.opening.share",
            "material_relation.equal.opening.share",
            "material_relation.behind.opening.share",
            "material_delta_mean.opening",
        ):
            index = by_code[code]
            measurements[index] = replace(
                measurements[index],
                upstream_receipt_id=foreign_material_receipt,
            )
        forged = _unchecked_dataclass_copy(
            self.vector,
            measurements=tuple(measurements),
        )
        with self.assertRaises(BoardStructureDescriptiveObservationsError):
            _ = forged.vector_id
        with self.assertRaises(BoardStructureDescriptiveObservationsError):
            forged.to_mapping()

        measurements = list(self.vector.measurements)
        opening_index = by_code[
            f"binary.{BINARY_METRIC_CODES[0]}.opening.share"
        ]
        middlegame_index = by_code[
            f"binary.{BINARY_METRIC_CODES[0]}.middlegame.share"
        ]
        opening = measurements[opening_index]
        middlegame = measurements[middlegame_index]
        measurements[opening_index] = replace(opening, denominator=63)
        measurements[middlegame_index] = replace(
            middlegame,
            denominator=65,
            value_ppm=(
                middlegame.numerator * PPM + 65 // 2
            )
            // 65,
        )
        with self.assertRaises(BoardStructureDescriptiveObservationsError):
            replace(self.vector, measurements=tuple(measurements))

        measurements = list(self.vector.measurements)
        for phase in ("all", "opening", "middlegame"):
            mean_index = by_code[f"material_delta_mean.{phase}"]
            measurements[mean_index] = replace(
                measurements[mean_index],
                numerator=0,
                value_ppm=0,
            )
        with self.assertRaises(BoardStructureDescriptiveObservationsError):
            replace(self.vector, measurements=tuple(measurements))

        measurements = list(self.vector.measurements)
        material_index = by_code["material_relation.ahead.opening.share"]
        foreign_receipt = _by_code(self.vector)[
            "material_relation.ahead.middlegame.share"
        ].upstream_receipt_id
        measurements[material_index] = replace(
            measurements[material_index],
            upstream_receipt_id=foreign_receipt,
        )
        with self.assertRaises(BoardStructureDescriptiveObservationsError):
            replace(self.vector, measurements=tuple(measurements))

        measurements = list(self.vector.measurements)
        queenside_index = by_code["focal_castling.queenside"]
        measurements[queenside_index] = replace(
            measurements[queenside_index],
            numerator=1,
            value_ppm=PPM,
        )
        with self.assertRaises(BoardStructureDescriptiveObservationsError):
            replace(self.vector, measurements=tuple(measurements))

    def test_projection_and_all_content_ids_are_deterministic(self) -> None:
        repeated = project_board_structure_player_game_descriptive_v1(
            self.player_game
        )
        self.assertEqual(self.vector.vector_id, repeated.vector_id)
        self.assertEqual(self.vector.to_mapping(), repeated.to_mapping())
        registry = DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1
        self.assertEqual(
            "chess-board-structure-descriptive-metric-registry-v1:"
            "f7d33c22e381a574ea1f0a29ebbf5eae5c7da332b9b8fa2d500b2f3e2585676e",
            registry.registry_id,
        )
        self.assertEqual(
            "chess-board-structure-descriptive-player-game-vector-v1:"
            "b096eb4e831256987a3b958cea4548fe8c77f021e976195e968fc0828cb1694f",
            self.vector.vector_id,
        )
        self.assertEqual(
            tuple(item.measurement_id for item in self.vector.measurements),
            tuple(item.measurement_id for item in repeated.measurements),
        )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
