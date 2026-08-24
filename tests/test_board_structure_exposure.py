from __future__ import annotations

from dataclasses import fields, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock

from probability_lab.canonical import canonical_json
from probability_lab.chess_classification import replay_uci_positions
from probability_lab.chess_notation import replay_uci_notation
from probability_lab.chesscom import ChessComCollector
from probability_lab.cohort import load_cohort_manifest, write_cohort_manifest
import probability_lab.board_structure_exposure as board_module
from probability_lab.board_structure_exposure import (
    ACTORS,
    BINARY_METRIC_CODES,
    PHASE_CELLS,
    BoardStructureExposureError,
    BoardStructureExposureEvidence,
    BinaryDecisionExposure,
    ConditionalTransitionRate,
    DEFAULT_BOARD_STRUCTURE_EXPOSURE_POLICY,
    DEFAULT_BOARD_STRUCTURE_METRIC_REGISTRY,
    MaterialDecisionExposure,
    _binary_exposure_receipt,
    _binary_state,
    _binary_transition_actor,
    _castling_state,
    _load_source_replay,
    _material_delta,
    _material_exposure_receipt,
    _material_state,
    _material_transition_actor,
    build_board_structure_exposure_from_file,
    render_board_structure_exposure_bytes,
    validate_board_structure_exposure_bytes,
)
from test_cohort import _manifest, _tree_snapshot
from test_performance_evidence import USERNAME, _create_source_store


_STYLE_UCI = tuple(
    "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5c6 d7c6 e1g1 f7f6 "
    "d2d4 e5d4 d1d4 d8d4 f3d4 f8c5 c1e3 c5d4 e3d4 c8e6 "
    "b1c3 e8c8 f1d1 b7b6 d4e3 d8d1 a1d1 h7h6".split()
)
_ODD_PLY_UCI = tuple(
    "d2d4 h7h6 f2f3 b8a6 a2a4 g8f6 e2e3 f6e4 g1e2 g7g5 "
    "e2g1 b7b5 e1e2 h6h5 e2d3 e7e5 h2h3 a6b8 h3h4 e4c3 "
    "a4a5 b5b4 a1a3 c3b5 d4e5 c8a6 a3b3 d8e7 h4g5 e7e5 "
    "f3f4 b5c3 d3d2".split()
)


def _uci_movetext(
    moves: tuple[str, ...],
    *,
    result: str,
    match_id: str,
) -> str:
    notation = replay_uci_notation(moves, match_id=match_id)
    clocks = {"white": 180, "black": 180}
    tokens: list[str] = []
    for item in notation:
        if item.mover == "white":
            tokens.append(f"{item.move_number}.")
        clocks[item.mover] -= 1
        tokens.extend(
            (
                item.san,
                f"{{[%clk 0:{clocks[item.mover] // 60:02d}:"
                f"{clocks[item.mover] % 60:02d}]}}",
            )
        )
    tokens.append(result)
    return " ".join(tokens)


def _style_source_bodies(*, result: str) -> tuple[bytes, bytes]:
    if result == "1/2-1/2":
        white_result, black_result = "agreed", "agreed"
    elif result == "1-0":
        white_result, black_result = "win", "resigned"
    else:  # pragma: no cover - fixture guard
        raise AssertionError("unsupported board-structure fixture result")

    url = "https://www.chess.com/game/live/300000001"
    date = "2025.01.04"
    movetext = _uci_movetext(
        _STYLE_UCI,
        result=result,
        match_id="board-structure-fixture",
    )
    pgn = (
        '[Event "Board Structure Fixture"]\n'
        '[Site "Chess.com"]\n'
        f'[Date "{date}"]\n'
        '[Round "1"]\n'
        f'[White "{USERNAME}"]\n'
        '[Black "trajectory-opponent"]\n'
        f'[Result "{result}"]\n'
        f'[Link "{url}"]\n'
        f'[UTCDate "{date}"]\n'
        '[UTCTime "00:00:00"]\n'
        '[TimeControl "180"]\n\n'
        f"{movetext}"
    )

    odd_url = "https://www.chess.com/game/live/300000002"
    odd_date = "2025.01.05"
    odd_movetext = _uci_movetext(
        _ODD_PLY_UCI,
        result="1/2-1/2",
        match_id="board-structure-odd-ply-fixture",
    )
    odd_pgn = (
        '[Event "Board Structure Odd Ply Fixture"]\n'
        '[Site "Chess.com"]\n'
        f'[Date "{odd_date}"]\n'
        '[Round "2"]\n'
        f'[White "{USERNAME}"]\n'
        '[Black "forced-opponent"]\n'
        '[Result "1/2-1/2"]\n'
        f'[Link "{odd_url}"]\n'
        f'[UTCDate "{odd_date}"]\n'
        '[UTCTime "00:00:00"]\n'
        '[TimeControl "180"]\n\n'
        f"{odd_movetext}"
    )
    games = [
        {
            "url": url,
            "pgn": pgn,
            "time_control": "180",
            "end_time": int(
                datetime(2025, 1, 4, 0, 10, tzinfo=timezone.utc).timestamp()
            ),
            "rated": True,
            "uuid": "00000000-0000-4000-8000-000000000301",
            "time_class": "blitz",
            "rules": "chess",
            "white": {
                "rating": 3200,
                "result": white_result,
                "@id": f"https://api.chess.com/pub/player/{USERNAME}",
                "username": USERNAME,
            },
            "black": {
                "rating": 3100,
                "result": black_result,
                "@id": "https://api.chess.com/pub/player/trajectory-opponent",
                "username": "trajectory-opponent",
            },
        },
        {
            "url": odd_url,
            "pgn": odd_pgn,
            "time_control": "180",
            "end_time": int(
                datetime(2025, 1, 5, 0, 10, tzinfo=timezone.utc).timestamp()
            ),
            "rated": True,
            "uuid": "00000000-0000-4000-8000-000000000302",
            "time_class": "blitz",
            "rules": "chess",
            "white": {
                "rating": 3200,
                "result": "agreed",
                "@id": f"https://api.chess.com/pub/player/{USERNAME}",
                "username": USERNAME,
            },
            "black": {
                "rating": 3050,
                "result": "agreed",
                "@id": "https://api.chess.com/pub/player/forced-opponent",
                "username": "forced-opponent",
            },
        },
    ]
    return (
        json.dumps(
            {"games": games},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8"),
        (pgn + "\n\n" + odd_pgn + "\n").encode("utf-8"),
    )


_PROMOTION_REENTRY_UCI = tuple(
    "d2d4 e7e5 c1g5 d8g5 a2a4 h7h5 a4a5 h5h4 "
    "a5a6 h4h3 a6b7 h3g2 b7a8b".split()
)
_RIGHTS_LOSS_UCI = tuple(
    "g1f3 g8f6 h1g1 h8g8 g1h1 g8h8 f3g1 f6g8".split()
)
_DOUBLED_PAWN_UCI = tuple(
    "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5c6 d7c6".split()
)
_PROMOTION_PRE_UCI = tuple(
    "a2a4 h7h5 a4a5 h5h4 a5a6 h4h3 a6b7 h3g2".split()
)


def _prepare_source_only_cohort(
    root: Path,
    *,
    result: str,
    rating_offset: int = 0,
) -> Path:
    store = (root / "source.sqlite3").resolve()
    json_body, pgn_body = _style_source_bodies(result=result)
    payload = json.loads(json_body)
    for index, game in enumerate(payload["games"]):
        game["white"]["rating"] = 3200 + rating_offset + index
        game["black"]["rating"] = 3000 + rating_offset + index
    json_body = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    _create_source_store(store, json_body=json_body, pgn_body=pgn_body)
    manifest = _manifest(root, store)
    manifest_path = (root / "cohort.json").resolve()
    write_cohort_manifest(manifest_path, manifest)
    return manifest_path


def _player_game(
    value: BoardStructureExposureEvidence,
    *,
    player_id: str,
    opponent_id: str,
):
    return next(
        item
        for item in value.player_games
        if item.player_id == player_id and item.opponent_id == opponent_id
    )


def _binary_receipt(player_game, metric_code: str, phase: str):
    return next(
        item
        for item in player_game.binary_exposures
        if item.metric_code == metric_code and item.phase == phase
    )


def _binary_transition(player_game, metric_code: str, actor: str):
    receipt = next(
        item
        for item in player_game.binary_transitions
        if item.metric_code == metric_code
    )
    return next(item for item in receipt.actors if item.actor == actor)


def _material_receipt(player_game, phase: str):
    return next(item for item in player_game.material_exposures if item.phase == phase)


def _scientific_projection(player_game) -> dict[str, object]:
    """Complete non-opaque player-game values used by the scientific invariant."""

    mapping = player_game._content_mapping()
    mapping.pop("source_lineages")
    mapping.pop("operational_source_lineage_id")
    return mapping


def _root_scientific_projection(
    value: BoardStructureExposureEvidence,
) -> tuple[object, ...]:
    """All public scientific content, excluding raw-source receipt commitments."""

    return (
        value.policy._content_mapping(),
        value.metric_registry._content_mapping(),
        tuple(_scientific_projection(item) for item in value.player_games),
        value.coverage._content_mapping(),
    )


def _all_keys(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {
            key for nested in value.values() for key in _all_keys(nested)
        }
    if isinstance(value, list):
        return {key for nested in value for key in _all_keys(nested)}
    return set()


class _SpoofStr(str):
    def __eq__(self, other: object) -> bool:
        return True

    def __ne__(self, other: object) -> bool:
        return False

    __hash__ = str.__hash__


class _EvilBytes(bytes):
    def __new__(cls, decoded_text: str) -> _EvilBytes:
        value = super().__new__(cls, b"underlying-garbage")
        value._decoded_text = decoded_text
        return value

    def decode(self, *args: object, **kwargs: object) -> str:
        return self._decoded_text

    def __ne__(self, other: object) -> bool:
        return False


def _unchecked_dataclass_copy(value: object, **changes: object) -> object:
    output = object.__new__(type(value))
    for item in fields(type(value)):
        object.__setattr__(
            output,
            item.name,
            changes.get(item.name, getattr(value, item.name)),
        )
    return output


class BoardStructureContractTests(unittest.TestCase):
    def test_registry_policy_and_bounds_are_the_exact_frozen_v1_contract(self) -> None:
        registry = DEFAULT_BOARD_STRUCTURE_METRIC_REGISTRY
        self.assertEqual(
            (
                "both_queens_absent",
                "own_passed_pawn_present",
                "own_isolated_pawn_present",
                "own_doubled_pawn_excess_present",
                "own_two_or_more_bishops_present",
                "mechanical_material_relation",
                "castling_completion",
            ),
            tuple(item.metric_code for item in registry.definitions),
        )
        self.assertEqual(("all", "opening", "middlegame", "endgame"), PHASE_CELLS)
        self.assertEqual(("focal_player", "opponent"), ACTORS)
        policy = DEFAULT_BOARD_STRUCTURE_EXPOSURE_POLICY
        self.assertEqual((400, 800, 400, 800), (
            policy.maximum_source_bundles,
            policy.maximum_game_lineages,
            policy.maximum_unique_games,
            policy.maximum_player_games,
        ))

        with self.assertRaises(BoardStructureExposureError):
            replace(policy, maximum_unique_games=399)
        with self.assertRaises(BoardStructureExposureError):
            replace(
                registry,
                definitions=tuple(reversed(registry.definitions)),
            )
        with self.assertRaises(BoardStructureExposureError):
            replace(
                registry.definitions[0],
                predicate_rule="queen-trade-intent-v1",
            )

    def test_observed_zero_and_not_applicable_are_distinct_typed_states(self) -> None:
        observed_zero = BinaryDecisionExposure(
            metric_code="own_passed_pawn_present",
            phase="all",
            status="observed",
            reason_code=None,
            opportunity_count=3,
            exposed_count=0,
            exposure_ppm=0,
        )
        not_applicable = BinaryDecisionExposure(
            metric_code="own_passed_pawn_present",
            phase="endgame",
            status="not_applicable",
            reason_code="no_player_decisions_in_phase",
            opportunity_count=0,
            exposed_count=None,
            exposure_ppm=None,
        )
        self.assertEqual(("observed", 0, 0), (
            observed_zero.status,
            observed_zero.exposed_count,
            observed_zero.exposure_ppm,
        ))
        self.assertEqual(("not_applicable", None, None), (
            not_applicable.status,
            not_applicable.exposed_count,
            not_applicable.exposure_ppm,
        ))
        with self.assertRaises(BoardStructureExposureError):
            replace(not_applicable, exposed_count=0, exposure_ppm=0)
        with self.assertRaises(BoardStructureExposureError):
            replace(observed_zero, opportunity_count=351)

        material_missing = MaterialDecisionExposure(
            phase="endgame",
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
        with self.assertRaises(BoardStructureExposureError):
            replace(material_missing, equal_count=0)

    def test_binary_and_material_transition_matrices_conserve_actor_moves(self) -> None:
        positions = replay_uci_positions(_STYLE_UCI, match_id="matrix-conservation")
        transitions = tuple(
            (positions[index], positions[index + 1], positions[index].side_to_move)
            for index in range(len(positions) - 1)
        )
        for color in ("white", "black"):
            for metric_code in BINARY_METRIC_CODES:
                for actor in ACTORS:
                    receipt = _binary_transition_actor(
                        metric_code,
                        actor,
                        transitions,
                        color=color,
                    )
                    counts = dict(receipt.matrix_counts)
                    self.assertEqual(receipt.transition_count, sum(counts.values()))
                    self.assertEqual(
                        counts["false_false"] + counts["false_true"],
                        receipt.entry.opportunity_count,
                    )
                    self.assertEqual(
                        counts["true_false"] + counts["true_true"],
                        receipt.exit.opportunity_count,
                    )
                    if receipt.entry.status == "observed":
                        self.assertEqual(counts["false_true"], receipt.entry.event_count)
                    if receipt.exit.status == "observed":
                        self.assertEqual(counts["true_false"], receipt.exit.event_count)
            for actor in ACTORS:
                material = _material_transition_actor(
                    actor,
                    transitions,
                    color=color,
                )
                self.assertEqual(9, len(material.matrix_counts))
                self.assertEqual(
                    material.transition_count,
                    sum(count for _, count in material.matrix_counts),
                )

        empty_binary = _binary_transition_actor(
            "own_passed_pawn_present",
            "focal_player",
            (),
            color="white",
        )
        self.assertEqual((0, "not_applicable", "no_actor_move_transitions"), (
            empty_binary.transition_count,
            empty_binary.entry.status,
            empty_binary.entry.reason_code,
        ))
        self.assertEqual(
            ("not_applicable", "no_actor_move_transitions"),
            (empty_binary.exit.status, empty_binary.exit.reason_code),
        )
        empty_material = _material_transition_actor(
            "focal_player",
            (),
            color="white",
        )
        self.assertEqual(0, empty_material.transition_count)
        self.assertEqual(
            tuple((cell, 0) for cell in board_module.MATERIAL_MATRIX_CELLS),
            empty_material.matrix_counts,
        )

        # An observed zero entry event has a real denominator.  Its exit rate
        # is N/A because this game never starts a move in the exposed state.
        passed = _binary_transition_actor(
            "own_passed_pawn_present",
            "focal_player",
            transitions,
            color="white",
        )
        self.assertEqual(("observed", 14, 0, 0), (
            passed.entry.status,
            passed.entry.opportunity_count,
            passed.entry.event_count,
            passed.entry.event_ppm,
        ))
        self.assertEqual(("not_applicable", "no_exposed_origin_transitions"), (
            passed.exit.status,
            passed.exit.reason_code,
        ))

    def test_authoritative_replay_fixes_pawn_geometry_and_orientation(self) -> None:
        start = replay_uci_positions((), match_id="pawn-start")[-1]
        self.assertEqual((0, 0, 0, 1, 3), (
            start.white.doubled_pawn_excess,
            start.white.isolated_pawns,
            start.white.passed_pawns,
            start.white.pawn_islands,
            start.white.king_pawn_shield,
        ))
        self.assertEqual(
            (start.white.doubled_pawn_excess, start.white.isolated_pawns,
             start.white.passed_pawns, start.white.pawn_islands,
             start.white.king_pawn_shield),
            (start.black.doubled_pawn_excess, start.black.isolated_pawns,
             start.black.passed_pawns, start.black.pawn_islands,
             start.black.king_pawn_shield),
        )

        doubled = replay_uci_positions(
            _DOUBLED_PAWN_UCI,
            match_id="pawn-doubled",
        )[-1]
        self.assertEqual((1, 0, 0, 2, 1), (
            doubled.black.doubled_pawn_excess,
            doubled.black.isolated_pawns,
            doubled.black.passed_pawns,
            doubled.black.pawn_islands,
            doubled.black.king_pawn_shield,
        ))
        self.assertTrue(_binary_state(
            doubled,
            color="black",
            metric_code="own_doubled_pawn_excess_present",
        ))
        self.assertFalse(_binary_state(
            doubled,
            color="white",
            metric_code="own_doubled_pawn_excess_present",
        ))

        promotion_pre = replay_uci_positions(
            _PROMOTION_PRE_UCI,
            match_id="pawn-promotion-pre",
        )[-1]
        for side in (promotion_pre.white, promotion_pre.black):
            self.assertEqual((1, 1, 1, 2, 3), (
                side.doubled_pawn_excess,
                side.isolated_pawns,
                side.passed_pawns,
                side.pawn_islands,
                side.king_pawn_shield,
            ))
        self.assertTrue(_binary_state(
            promotion_pre,
            color="white",
            metric_code="own_passed_pawn_present",
        ))
        self.assertTrue(_binary_state(
            promotion_pre,
            color="black",
            metric_code="own_passed_pawn_present",
        ))

    def test_promotion_is_a_nonmonotonic_transition_but_not_a_final_state_exposure(self) -> None:
        positions = replay_uci_positions(
            _PROMOTION_REENTRY_UCI,
            match_id="promotion-reentry",
        )
        transitions = tuple(
            (positions[index], positions[index + 1], positions[index].side_to_move)
            for index in range(len(positions) - 1)
        )
        white_decisions = tuple(
            position
            for position in positions[:-1]
            if position.side_to_move == "white"
        )
        self.assertEqual((1, 2), (
            positions[-2].white.bishops,
            positions[-1].white.bishops,
        ))
        self.assertFalse(_binary_state(
            positions[-2],
            color="white",
            metric_code="own_two_or_more_bishops_present",
        ))
        self.assertTrue(_binary_state(
            positions[-1],
            color="white",
            metric_code="own_two_or_more_bishops_present",
        ))

        exposure = _binary_exposure_receipt(
            "own_two_or_more_bishops_present",
            "all",
            white_decisions,
            color="white",
        )
        self.assertEqual((7, 2, 285_714), (
            exposure.opportunity_count,
            exposure.exposed_count,
            exposure.exposure_ppm,
        ))
        focal = _binary_transition_actor(
            "own_two_or_more_bishops_present",
            "focal_player",
            transitions,
            color="white",
        )
        opponent = _binary_transition_actor(
            "own_two_or_more_bishops_present",
            "opponent",
            transitions,
            color="white",
        )
        self.assertEqual(1, dict(focal.matrix_counts)["false_true"])
        self.assertEqual(1, dict(opponent.matrix_counts)["true_false"])
        material = _material_transition_actor(
            "focal_player",
            transitions,
            color="white",
        )
        self.assertEqual(1, dict(material.matrix_counts)["behind_ahead"])

    def test_material_relation_is_exactly_oriented_and_castling_requires_completion(self) -> None:
        positions = replay_uci_positions(_STYLE_UCI, match_id="oriented-material")
        for position in positions:
            self.assertEqual(
                _material_delta(position, color="white"),
                -_material_delta(position, color="black"),
            )
            inverse = {"ahead": "behind", "equal": "equal", "behind": "ahead"}
            self.assertEqual(
                inverse[_material_state(position, color="white")],
                _material_state(position, color="black"),
            )

        rights = replay_uci_positions(_RIGHTS_LOSS_UCI, match_id="rights-loss")
        transitions = tuple(
            (rights[index], rights[index + 1], rights[index].side_to_move)
            for index in range(len(rights) - 1)
        )
        self.assertEqual("Qq", rights[-1].castling_rights)
        self.assertEqual("not_castled", _castling_state("white", transitions))
        self.assertEqual("not_castled", _castling_state("black", transitions))
        self.assertNotEqual("castled_kingside", rights[-1].white.castling_status)


class BoardStructureIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls._temporary.name).resolve()
        cls.draw_root = (cls.root / "draw").resolve()
        cls.permuted_root = (cls.root / "permuted").resolve()
        cls.draw_root.mkdir()
        cls.permuted_root.mkdir()
        cls.draw_manifest = _prepare_source_only_cohort(
            cls.draw_root,
            result="1/2-1/2",
        )
        cls.permuted_manifest = _prepare_source_only_cohort(
            cls.permuted_root,
            result="1-0",
            rating_offset=333,
        )
        cls.before = _tree_snapshot(cls.draw_root)
        with (
            mock.patch.object(
                ChessComCollector,
                "collect",
                side_effect=AssertionError("board structure attempted acquisition"),
            ) as acquisition,
            mock.patch(
                "probability_lab.performance_evidence.run_performance_batch",
                side_effect=AssertionError("board structure attempted engine evidence"),
            ) as performance,
            mock.patch(
                "probability_lab.cohort.execute_cohort",
                side_effect=AssertionError("board structure attempted derived writes"),
            ) as cohort,
            mock.patch(
                "subprocess.Popen",
                side_effect=AssertionError("board structure attempted a process"),
            ) as process,
        ):
            cls.value = build_board_structure_exposure_from_file(cls.draw_manifest)
            cls.after_build = _tree_snapshot(cls.draw_root)
            cls.mapping = cls.value.to_mapping()
            cls.after_mapping = _tree_snapshot(cls.draw_root)
            cls.raw = render_board_structure_exposure_bytes(cls.value)
            cls.after_render = _tree_snapshot(cls.draw_root)
            cls.replayed = validate_board_structure_exposure_bytes(
                cls.raw,
                manifest_path=cls.draw_manifest,
            )
            cls.after_validate = _tree_snapshot(cls.draw_root)
            cls.permuted = build_board_structure_exposure_from_file(
                cls.permuted_manifest
            )
            acquisition.assert_not_called()
            performance.assert_not_called()
            cohort.assert_not_called()
            process.assert_not_called()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temporary.cleanup()

    def test_public_source_only_build_render_and_replay_are_read_only(self) -> None:
        for snapshot in (
            self.after_build,
            self.after_mapping,
            self.after_render,
            self.after_validate,
        ):
            self.assertEqual(self.before, snapshot)
        self.assertFalse(tuple(self.draw_root.rglob("*-wal")))
        self.assertFalse(tuple(self.draw_root.rglob("*-shm")))
        self.assertFalse(tuple(self.draw_root.rglob("*-journal")))
        self.assertNotIn(str(self.root), self.raw.decode("utf-8"))
        self.assertEqual(
            self.value._unchecked_content_mapping(),
            self.replayed._unchecked_content_mapping(),
        )

        claim = self.mapping["claim_boundary"]
        self.assertEqual((0, 0, 0, 0), (
            claim["engine_processes_started"],
            claim["engine_evaluations_read"],
            claim["network_requests"],
            claim["database_writes"],
        ))
        self.assertFalse(claim["game_outcomes_projected"])
        self.assertFalse(claim["postgame_ratings_projected"])
        self.assertFalse(claim["opening_labels_or_frequencies_projected"])
        self.assertFalse(claim["style_classification_emitted"])
        self.assertTrue(
            claim[
                "nested_content_ids_are_structural_not_replay_validated_public_claims"
            ]
        )
        for player_game in self.mapping["player_games"]:
            self.assertIn("structural_player_game_id", player_game)
            self.assertNotIn("player_game_evidence_id", player_game)
        forbidden = {
            "eco",
            "opening_name",
            "centipawn_loss",
            "wdl_loss_millionths",
            "best_move_uci",
            "preference",
            "intent",
        }
        self.assertTrue(forbidden.isdisjoint(_all_keys(self.mapping)))
        scientific_keys = _all_keys(
            {
                key: value
                for key, value in self.mapping.items()
                if key != "claim_boundary"
            }
        )
        for key in scientific_keys:
            self.assertFalse(
                any(token in key.casefold() for token in ("result", "outcome", "rating")),
                key,
            )

    def test_exact_decision_denominators_phase_conservation_and_terminal_exclusion(self) -> None:
        white = _player_game(
            self.value,
            player_id=USERNAME,
            opponent_id="trajectory-opponent",
        )
        black = _player_game(
            self.value,
            player_id="trajectory-opponent",
            opponent_id=USERNAME,
        )
        self.assertEqual((14, 14, 28, 29), (
            white.player_move_count,
            black.player_move_count,
            white.ply_count,
            white.source_position_count,
        ))
        self.assertEqual((8, 6, 0), tuple(
            _binary_receipt(white, BINARY_METRIC_CODES[0], phase).opportunity_count
            for phase in PHASE_CELLS[1:]
        ))
        self.assertEqual((7, 6, 1), tuple(
            _binary_receipt(black, BINARY_METRIC_CODES[0], phase).opportunity_count
            for phase in PHASE_CELLS[1:]
        ))

        for player_game in (white, black):
            for metric_code in BINARY_METRIC_CODES:
                overall = _binary_receipt(player_game, metric_code, "all")
                phases = tuple(
                    _binary_receipt(player_game, metric_code, phase)
                    for phase in PHASE_CELLS[1:]
                )
                self.assertEqual(
                    player_game.player_move_count,
                    overall.opportunity_count,
                )
                self.assertEqual(
                    overall.opportunity_count,
                    sum(item.opportunity_count for item in phases),
                )
                self.assertEqual(
                    overall.exposed_count,
                    sum(0 if item.exposed_count is None else item.exposed_count for item in phases),
                )
            material = {item.phase: item for item in player_game.material_exposures}
            self.assertEqual(
                material["all"].decision_count,
                sum(material[phase].decision_count for phase in PHASE_CELLS[1:]),
            )
            for name in ("ahead_count", "equal_count", "behind_count", "signed_delta_sum"):
                self.assertEqual(
                    getattr(material["all"], name),
                    sum(
                        0 if getattr(material[phase], name) is None else getattr(material[phase], name)
                        for phase in PHASE_CELLS[1:]
                    ),
                )

        # Position 27 is the first endgame decision start.  It belongs only to
        # Black.  The position after Black's final move is never a new White
        # decision exposure.
        for metric_code in BINARY_METRIC_CODES:
            receipt = _binary_receipt(white, metric_code, "endgame")
            self.assertEqual(("not_applicable", 0, None), (
                receipt.status,
                receipt.opportunity_count,
                receipt.exposed_count,
            ))
        self.assertEqual(
            ("not_applicable", 0, None),
            (
                _material_receipt(white, "endgame").status,
                _material_receipt(white, "endgame").decision_count,
                _material_receipt(white, "endgame").equal_count,
            ),
        )

    def test_five_binary_metrics_material_and_castling_golden_values(self) -> None:
        white = _player_game(
            self.value,
            player_id=USERNAME,
            opponent_id="trajectory-opponent",
        )
        black = _player_game(
            self.value,
            player_id="trajectory-opponent",
            opponent_id=USERNAME,
        )
        self.assertEqual(
            {
                "both_queens_absent": (6, 428_571),
                "own_passed_pawn_present": (0, 0),
                "own_isolated_pawn_present": (0, 0),
                "own_doubled_pawn_excess_present": (0, 0),
                "own_two_or_more_bishops_present": (4, 285_714),
            },
            {
                metric: (
                    _binary_receipt(white, metric, "all").exposed_count,
                    _binary_receipt(white, metric, "all").exposure_ppm,
                )
                for metric in BINARY_METRIC_CODES
            },
        )
        self.assertEqual((10, 714_286), (
            _binary_receipt(
                black,
                "own_doubled_pawn_excess_present",
                "all",
            ).exposed_count,
            _binary_receipt(
                black,
                "own_doubled_pawn_excess_present",
                "all",
            ).exposure_ppm,
        ))
        self.assertEqual((14, 0, 10, 4, -18, -9, 0), (
            _material_receipt(white, "all").decision_count,
            _material_receipt(white, "all").ahead_count,
            _material_receipt(white, "all").equal_count,
            _material_receipt(white, "all").behind_count,
            _material_receipt(white, "all").signed_delta_sum,
            _material_receipt(white, "all").minimum_delta,
            _material_receipt(white, "all").maximum_delta,
        ))
        self.assertEqual(("kingside", "queenside", "opposite_wing"), (
            white.castling_event.focal_player_event,
            white.castling_event.opponent_event,
            white.castling_event.joint_category,
        ))
        self.assertEqual(("queenside", "kingside", "opposite_wing"), (
            black.castling_event.focal_player_event,
            black.castling_event.opponent_event,
            black.castling_event.joint_category,
        ))

    def test_outcome_and_rating_permutation_preserve_scientific_projection(self) -> None:
        self.assertEqual(
            _root_scientific_projection(self.value),
            _root_scientific_projection(self.permuted),
        )
        for player_id, opponent_id in (
            (USERNAME, "trajectory-opponent"),
            ("trajectory-opponent", USERNAME),
        ):
            baseline = _player_game(
                self.value,
                player_id=player_id,
                opponent_id=opponent_id,
            )
            permuted = _player_game(
                self.permuted,
                player_id=player_id,
                opponent_id=opponent_id,
            )
            self.assertEqual(
                _scientific_projection(baseline),
                _scientific_projection(permuted),
            )
            self.assertNotEqual(
                baseline.source_lineages[0].json_acquisition_id,
                permuted.source_lineages[0].json_acquisition_id,
            )

    def test_trusted_inventory_bindings_fail_before_board_replay(self) -> None:
        manifest = load_cohort_manifest(self.draw_manifest)
        source = manifest.players[0].sources[0]
        trusted = board_module.read_trusted_chesscom_bundle_inventory(
            manifest.players[0].store_path,
            username=USERNAME,
            year=source.year,
            month=source.month,
        ).bundles[0]
        trusted_values = {
            item.name: getattr(trusted, item.name) for item in fields(trusted)
        }
        cases = (
            ("json_acquisition_id", trusted.pgn_acquisition_id),
            ("pgn_acquisition_id", trusted.json_acquisition_id),
            ("json_content_hash", "0" * 64),
            ("pgn_content_hash", "f" * 64),
            ("json_retrieved_at_utc", datetime(2000, 1, 1, tzinfo=timezone.utc)),
            ("pgn_retrieved_at_utc", datetime(2000, 1, 2, tzinfo=timezone.utc)),
            ("game_count", trusted.game_count + 1),
            ("json_parser_version", "tampered-json-parser-v1"),
            ("pgn_parser_version", "tampered-pgn-parser-v1"),
            ("trust_contract_version", "tampered-trust-contract-v1"),
            ("assessor_version", "tampered-assessor-v1"),
            ("quarantined_source_game_count", 1),
            ("json_quarantined_game_count", 1),
            ("pgn_quarantined_game_count", 1),
            ("json_raw_game_count", trusted.game_count + 1),
            ("pgn_raw_game_count", trusted.game_count + 1),
        )
        for field_name, changed_value in cases:
            altered_values = {**trusted_values, field_name: changed_value}
            inventory = SimpleNamespace(
                truncated=False,
                bundles=(SimpleNamespace(**altered_values),),
            )
            with (
                self.subTest(field_name=field_name),
                mock.patch.object(
                    board_module,
                    "read_trusted_chesscom_bundle_inventory",
                    return_value=inventory,
                ),
                mock.patch.object(
                    board_module,
                    "replay_uci_positions",
                ) as board_replay,
                self.assertRaisesRegex(
                    BoardStructureExposureError,
                    "manifest or validated replay differs from trusted source inventory",
                ),
            ):
                build_board_structure_exposure_from_file(self.draw_manifest)
            board_replay.assert_not_called()

    def test_trusted_inventory_selection_ambiguity_fails_before_bundle_replay(self) -> None:
        manifest = load_cohort_manifest(self.draw_manifest)
        source = manifest.players[0].sources[0]
        trusted = board_module.read_trusted_chesscom_bundle_inventory(
            manifest.players[0].store_path,
            username=USERNAME,
            year=source.year,
            month=source.month,
        ).bundles[0]
        cases = (
            (
                "truncated",
                SimpleNamespace(truncated=True, bundles=(trusted,)),
                "trusted source inventory is truncated; exact bundle selection refused",
            ),
            (
                "missing",
                SimpleNamespace(truncated=False, bundles=()),
                "manifest bundle does not resolve once in trusted source inventory",
            ),
            (
                "duplicate",
                SimpleNamespace(truncated=False, bundles=(trusted, trusted)),
                "manifest bundle does not resolve once in trusted source inventory",
            ),
        )
        for label, inventory, reason in cases:
            with (
                self.subTest(label=label),
                mock.patch.object(
                    board_module,
                    "read_trusted_chesscom_bundle_inventory",
                    return_value=inventory,
                ),
                mock.patch.object(
                    board_module,
                    "read_validated_performance_source_bundle",
                ) as bundle_replay,
                self.assertRaisesRegex(BoardStructureExposureError, reason),
            ):
                _load_source_replay(
                    manifest,
                    policy=DEFAULT_BOARD_STRUCTURE_EXPOSURE_POLICY,
                )
            bundle_replay.assert_not_called()

    def test_odd_ply_actor_orientation_is_reciprocal_and_conservative(self) -> None:
        white = next(
            item
            for item in self.value.player_games
            if item.player_color == "white" and item.ply_count % 2 == 1
        )
        black = next(
            item
            for item in self.value.player_games
            if item.source_game_id == white.source_game_id and item.player_color == "black"
        )
        self.assertEqual((17, 16, 33), (
            white.player_move_count,
            white.opponent_move_count,
            white.ply_count,
        ))
        self.assertEqual((16, 17, 33), (
            black.player_move_count,
            black.opponent_move_count,
            black.ply_count,
        ))
        for player_game, expected in ((white, (17, 16)), (black, (16, 17))):
            for receipt in player_game.binary_transitions:
                self.assertEqual(
                    expected,
                    tuple(actor.transition_count for actor in receipt.actors),
                )
                self.assertEqual(
                    player_game.ply_count,
                    sum(actor.transition_count for actor in receipt.actors),
                )
            self.assertEqual(
                expected,
                tuple(
                    actor.transition_count
                    for actor in player_game.material_transition.actors
                ),
            )
            self.assertEqual(
                player_game.ply_count,
                sum(
                    actor.transition_count
                    for actor in player_game.material_transition.actors
                ),
            )

    def test_source_neutral_duplicate_agreement_is_idempotent_and_conflict_is_fatal(self) -> None:
        manifest = load_cohort_manifest(self.draw_manifest)
        source = replace(manifest.players[0].sources[0], game_count=1)
        base_bundle = board_module.read_validated_performance_source_bundle(
            manifest.players[0].store_path,
            username=USERNAME,
            bundle_id=source.bundle_id,
        )
        style = next(
            item
            for item in base_bundle.games
            if item.black_username == "trajectory-opponent"
        )
        one_bundle = replace(
            base_bundle,
            admitted_standard_game_count=1,
            json_raw_game_count=1,
            pgn_raw_game_count=1,
            chronology_overlap_pair_count=0,
            games=(style,),
        )
        reciprocal_game = replace(
            style,
            username="trajectory-opponent",
            player_color="black",
        )
        reciprocal_bundle = replace(
            one_bundle,
            username="trajectory-opponent",
            games=(reciprocal_game,),
        )
        trusted = board_module.read_trusted_chesscom_bundle_inventory(
            manifest.players[0].store_path,
            username=USERNAME,
            year=source.year,
            month=source.month,
        ).bundles[0]
        base_projection = self.value.source_projection.bundles[0]
        fake_manifest = SimpleNamespace(
            cohort_key=manifest.cohort_key,
            resolved_source_id=manifest.resolved_source_id,
            players=(
                SimpleNamespace(
                    username=USERNAME,
                    store_path=manifest.players[0].store_path,
                    sources=(source,),
                ),
                SimpleNamespace(
                    username="trajectory-opponent",
                    store_path=manifest.players[0].store_path,
                    sources=(source,),
                ),
            ),
        )

        def exact_reader(_path, *, username, bundle_id):
            self.assertEqual(source.bundle_id, bundle_id)
            return one_bundle if username == USERNAME else reciprocal_bundle

        def trusted_reader(_path, *, username, year, month, max_bundles):
            self.assertEqual((source.year, source.month), (year, month))
            return SimpleNamespace(
                truncated=False,
                bundles=(trusted,),
            )

        def projection_builder(_source, _bundle, _trusted, *, player_id):
            return replace(base_projection, cohort_player_id=player_id)

        with (
            mock.patch.object(
                board_module,
                "read_trusted_chesscom_bundle_inventory",
                side_effect=trusted_reader,
            ),
            mock.patch.object(
                board_module,
                "read_validated_performance_source_bundle",
                side_effect=exact_reader,
            ),
            mock.patch.object(
                board_module,
                "_bundle_projection",
                side_effect=projection_builder,
            ),
        ):
            projection, groups, exclusions, lineages = _load_source_replay(
                fake_manifest,
                policy=DEFAULT_BOARD_STRUCTURE_EXPOSURE_POLICY,
            )
        self.assertEqual((1, 0, 2), (len(groups), exclusions, lineages))
        self.assertEqual(2, len(groups[0].lineages))
        self.assertEqual(
            tuple(sorted(item.lineage_id for item in groups[0].lineages)),
            tuple(item.lineage_id for item in groups[0].lineages),
        )
        self.assertEqual(
            (USERNAME, "trajectory-opponent"),
            projection.tracked_player_ids,
        )

        for changed_game in (
            replace(reciprocal_game, time_control="300"),
            replace(
                reciprocal_game,
                black_rating_postgame_observed=(
                    reciprocal_game.black_rating_postgame_observed + 1
                ),
            ),
        ):
            conflicting = replace(
                reciprocal_bundle,
                games=(changed_game,),
            )

            def conflicting_reader(_path, *, username, bundle_id):
                return one_bundle if username == USERNAME else conflicting

            with (
                self.subTest(changed=changed_game),
                mock.patch.object(
                    board_module,
                    "read_trusted_chesscom_bundle_inventory",
                    side_effect=trusted_reader,
                ),
                mock.patch.object(
                    board_module,
                    "read_validated_performance_source_bundle",
                    side_effect=conflicting_reader,
                ),
                mock.patch.object(
                    board_module,
                    "_bundle_projection",
                    side_effect=projection_builder,
                ),
                self.assertRaisesRegex(
                    BoardStructureExposureError,
                    "duplicate source game disagrees",
                ),
            ):
                _load_source_replay(
                    fake_manifest,
                    policy=DEFAULT_BOARD_STRUCTURE_EXPOSURE_POLICY,
                )

    def test_relocation_canonical_replay_forgery_and_policy_mutation_fail_closed(self) -> None:
        manifest = load_cohort_manifest(self.draw_manifest)
        relocated_root = (self.draw_root / "relocated-source").resolve()
        relocated_root.mkdir()
        original_store = manifest.players[0].store_path
        relocated_store = (relocated_root / original_store.name).resolve()
        shutil.copy2(original_store, relocated_store)
        shutil.copytree(
            original_store.parent / f"{original_store.name}.evidence",
            relocated_store.parent / f"{relocated_store.name}.evidence",
        )
        relocated_manifest = replace(
            manifest,
            resolved_source_id=(
                "chess-cohort-resolved-sources-v1:" + "d" * 64
            ),
            output_directory=relocated_root,
            players=(
                replace(manifest.players[0], store_path=relocated_store),
            ),
        )
        relocated = (relocated_root / "cohort.json").resolve()
        write_cohort_manifest(relocated, relocated_manifest)
        relocated_value = build_board_structure_exposure_from_file(relocated)
        self.assertEqual(
            self.value._unchecked_content_mapping(),
            relocated_value._unchecked_content_mapping(),
        )
        self.assertEqual(
            self.raw,
            render_board_structure_exposure_bytes(relocated_value),
        )

        first = self.value.player_games[0]
        forged_game = replace(first, position_sequence_sha256="f" * 64)
        forged = replace(
            self.value,
            player_games=(forged_game, *self.value.player_games[1:]),
        )
        with self.assertRaisesRegex(
            BoardStructureExposureError,
            "complete source replay",
        ):
            forged.to_mapping()
        with self.assertRaisesRegex(
            BoardStructureExposureError,
            "complete source replay",
        ):
            render_board_structure_exposure_bytes(forged)

        bypass = object.__new__(BoardStructureExposureEvidence)
        for item in fields(BoardStructureExposureEvidence):
            object.__setattr__(bypass, item.name, getattr(self.value, item.name))
        object.__setattr__(
            bypass,
            "manifest_path",
            (self.draw_root / "missing-cohort.json").resolve(),
        )
        bypass_actions = (
            ("evidence_id", lambda: bypass.evidence_id),
            ("to_mapping", bypass.to_mapping),
            ("render", lambda: render_board_structure_exposure_bytes(bypass)),
        )
        for label, action in bypass_actions:
            with self.subTest(object_new_action=label), self.assertRaises(
                BoardStructureExposureError
            ):
                action()

        with self.assertRaises(BoardStructureExposureError):
            replace(
                DEFAULT_BOARD_STRUCTURE_EXPOSURE_POLICY,
                time_control="300",
            )

    def test_spoofed_root_version_cannot_emit_any_legacy_public_claim(self) -> None:
        spoofed = _unchecked_dataclass_copy(
            self.value,
            contract_version=_SpoofStr("future"),
        )
        actions = (
            ("evidence_id", lambda: spoofed.evidence_id),
            ("to_mapping", spoofed.to_mapping),
            ("render", lambda: render_board_structure_exposure_bytes(spoofed)),
        )
        for label, action in actions:
            with self.subTest(label=label), self.assertRaises(
                BoardStructureExposureError
            ):
                action()

    def test_spoofed_fixed_policy_text_cannot_build_or_render_legacy_v1(self) -> None:
        spoofed_policy = _unchecked_dataclass_copy(
            DEFAULT_BOARD_STRUCTURE_EXPOSURE_POLICY,
            rules=_SpoofStr("future"),
        )
        with (
            mock.patch.object(board_module, "load_cohort_manifest") as load,
            self.assertRaises(BoardStructureExposureError),
        ):
            build_board_structure_exposure_from_file(
                self.draw_manifest,
                policy=spoofed_policy,
            )
        load.assert_not_called()

        spoofed_evidence = _unchecked_dataclass_copy(
            self.value,
            policy=spoofed_policy,
        )
        with self.assertRaises(BoardStructureExposureError):
            render_board_structure_exposure_bytes(spoofed_evidence)

    def test_hostile_bytes_and_oversize_refuse_before_legacy_source_replay(self) -> None:
        evil = _EvilBytes(self.raw.decode("utf-8"))
        with mock.patch.object(
            board_module,
            "_build_board_structure_exposure_from_file",
            side_effect=AssertionError("hostile bytes started legacy source replay"),
        ) as rebuild:
            with self.assertRaises(BoardStructureExposureError):
                validate_board_structure_exposure_bytes(
                    evil,
                    manifest_path=self.draw_manifest,
                )
            oversized = b"x" * (board_module.MAX_ARTIFACT_BYTES + 1)
            with self.assertRaises(BoardStructureExposureError):
                validate_board_structure_exposure_bytes(
                    oversized,
                    manifest_path=self.draw_manifest,
                )
        rebuild.assert_not_called()

    def test_strict_json_preflight_rejects_before_source_replay(self) -> None:
        parsed = json.loads(self.raw)
        parsed["contract_version"] = "future"
        invalid_version = (canonical_json(parsed) + "\n").encode("utf-8")
        invalid_values = (
            invalid_version,
            b'{"x":1,"x":2}\n',
            b'{"x":1.5}\n',
            b'{"x":NaN}\n',
            ('{"x":' + "9" * 100 + '}\n').encode(),
            ("[" * 40 + "0" + "]" * 40).encode(),
        )
        with mock.patch.object(
            board_module,
            "_build_board_structure_exposure_from_file",
            side_effect=AssertionError("invalid bytes started source replay"),
        ) as rebuild:
            for raw in invalid_values:
                with self.subTest(raw=raw[:20]), self.assertRaises(
                    BoardStructureExposureError
                ):
                    validate_board_structure_exposure_bytes(
                        raw,
                        manifest_path=self.draw_manifest,
                    )
        rebuild.assert_not_called()

    def test_unique_game_401_refuses_the_whole_input_without_truncation(self) -> None:
        timestamp = datetime(2025, 2, 1, tzinfo=timezone.utc)
        games = tuple(
            SimpleNamespace(
                source_game_id=f"game-{index:03d}",
                canonical_game_url=f"https://www.chess.com/game/live/{900000000 + index}",
                start_time_utc=datetime(2025, 1, 1, tzinfo=timezone.utc),
                end_time_utc=datetime(2025, 1, 1, 0, 1, tzinfo=timezone.utc),
                json_source_retrieved_at_utc=timestamp,
                pgn_source_retrieved_at_utc=timestamp,
                start_time_source="UTCDate+UTCTime",
                rated=True,
                rules="chess",
                time_class="blitz",
                time_control="180",
                white_username=USERNAME,
                black_username=f"opponent-{index:03d}",
                black_rating_postgame_observed=3000,
                white_rating_postgame_observed=3100,
                result="1/2-1/2",
                json_acquisition_id="source-observation-v2:" + "a" * 64,
                pgn_acquisition_id="source-observation-v2:" + "b" * 64,
                uci_game=SimpleNamespace(moves=("e2e4", "e7e5")),
            )
            for index in range(401)
        )
        bundle = SimpleNamespace(exclusions=(), games=games)
        source = SimpleNamespace(
            game_count=401,
            year=2025,
            month=1,
            bundle_id="fixture-bundle",
        )
        manifest = SimpleNamespace(
            cohort_key="cap-fixture",
            resolved_source_id="resolved-source:" + "c" * 64,
            players=(
                SimpleNamespace(
                    username=USERNAME,
                    store_path=Path("/unused"),
                    sources=(source,),
                ),
            ),
        )
        projection = SimpleNamespace(
            bundle_projection_id=(
                "chess-board-structure-source-bundle-v1:" + "d" * 64
            )
        )
        with (
            mock.patch.object(
                board_module,
                "read_validated_performance_source_bundle",
                return_value=bundle,
            ),
            mock.patch.object(
                board_module,
                "read_trusted_chesscom_bundle_inventory",
                return_value=SimpleNamespace(
                    truncated=False,
                    bundles=(SimpleNamespace(bundle_id=source.bundle_id),),
                ),
            ),
            mock.patch.object(
                board_module,
                "_bundle_projection",
                return_value=projection,
            ),
            self.assertRaisesRegex(
                BoardStructureExposureError,
                "unique source games exceed policy; input was not truncated",
            ),
        ):
            _load_source_replay(
                manifest,
                policy=DEFAULT_BOARD_STRUCTURE_EXPOSURE_POLICY,
            )


if __name__ == "__main__":
    unittest.main()
