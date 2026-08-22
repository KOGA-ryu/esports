"""Replay-bound presentation context for selective deep-engine findings.

This adapter joins an outcome-blind :class:`EngineDeepInterpretation` to one
exact already-retained game.  It legally replays the source UCI mainline,
opening positions, and raw PGN clock evidence before attaching human-facing
SAN, player, timing, opening, result, and termination facts.  Those facts are
presentation-only: they cannot change which engine episodes were selected or
their order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import unicodedata

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.chess_notation import ChessNotationError, notation_for_uci_game
from probability_lab.classification_evidence import (
    ClassificationEvidenceError,
    GameClassificationEvidence,
)
from probability_lab.clock_evidence import (
    ClockEvidenceBatch,
    ClockEvidenceError,
    GameClockEvidence,
)
from probability_lab.domain import DomainValidationError, utc_text
from probability_lab.engine_deep_interpretation import (
    EngineDeepDecisionAssessment,
    EngineDeepEpisodeOccurrence,
    EngineDeepInterpretation,
    EngineDeepInterpretationError,
    validate_engine_deep_interpretation,
)
from probability_lab.engine_event_plan import (
    EngineEventPlan,
    EngineGameContract,
    validate_engine_event_source_label,
)
from probability_lab.performance import (
    PerformanceEvidenceError,
    ValidatedPerformanceGame,
    performance_game_fingerprint,
)
from probability_lab.tactical_pgn import (
    TacticalPgnBatch,
    TacticalPgnError,
    parse_tactical_pgn,
)
from probability_lab.stockfish import UciGame


SELECTIVE_GAME_PRESENTATION_VERSION = "chess-selective-game-presentation-v1"
SELECTIVE_GAME_SELECTION_RECEIPT_VERSION = (
    "chess-selective-game-selection-receipt-v1"
)
MAX_SELECTIVE_GAME_PRESENTATION_BYTES = 16 * 1024 * 1024


class SelectiveGamePresentationError(DomainValidationError):
    """A selective presentation source or exact join violated its contract."""


@dataclass(frozen=True, slots=True)
class _SelectivePresentationSharedReplay:
    """Private same-call receipt for shared clock and engine source replay."""

    clock_batch: ClockEvidenceBatch = field(repr=False, compare=False)
    interpretation: EngineDeepInterpretation = field(repr=False, compare=False)
    engine_source_batch: TacticalPgnBatch | None = field(
        repr=False, compare=False
    )
    clock_batch_id: str
    clock_games_by_url: tuple[tuple[str, GameClockEvidence, str, object, object], ...]
    tactical_games_by_url: tuple[tuple[str, UciGame, str], ...]
    event_plan: EngineEventPlan = field(repr=False, compare=False)
    interpretation_id: str


def _revalidate(value: object, label: str) -> None:
    try:
        value.__post_init__()  # type: ignore[attr-defined]
    except DomainValidationError:
        raise
    except (AttributeError, KeyError, TypeError, ValueError):
        raise SelectiveGamePresentationError(
            f"{label} is structurally invalid"
        ) from None


def _clock_source_game(
    source_game: ValidatedPerformanceGame,
    batch: ClockEvidenceBatch,
) -> tuple[GameClockEvidence, str, object, object, dict[str, object]]:
    """Resolve one raw-replayed clock game through its exact untrusted Link."""

    clock_mapping = batch.to_mapping()
    matching_claims = tuple(
        claim
        for claim in batch._source_link_claims
        if claim.claimed_url == source_game.canonical_game_url
    )
    if len(matching_claims) != 1:
        raise SelectiveGamePresentationError(
            "clock PGN must contain exactly one matching canonical Link claim"
        )
    claim = matching_claims[0]
    selected = tuple(
        game
        for game in batch.games
        if game.source_game_id == claim.tactical_match_id
        and game.game_number == claim.game_number
    )
    if len(selected) != 1:
        raise SelectiveGamePresentationError(
            "clock Link claim does not identify exactly one retained game"
        )
    headers = tuple(
        item
        for item in batch._source_game_header_claims
        if item.source_game_id == claim.tactical_match_id
        and item.game_number == claim.game_number
    )
    if len(headers) != 1:
        raise SelectiveGamePresentationError(
            "clock source headers do not identify exactly one retained game"
        )
    return selected[0], claim.trust_state, headers[0], claim, clock_mapping


def _replayed_tactical_batch(batch: TacticalPgnBatch) -> TacticalPgnBatch:
    """Rebuild one complete engine-PGN slice from exact retained raw bytes."""

    if type(batch) is not TacticalPgnBatch:
        raise SelectiveGamePresentationError(
            "engine source batch is not TacticalPgnBatch"
        )
    batch.__post_init__()
    validate_engine_event_source_label(batch.source_id)
    replayed = parse_tactical_pgn(
        batch.raw_content,
        source_id=batch.source_id,
        resolved_path="/private/replayed-selective-presentation-source.pgn",
        max_games=batch.selected_game_count,
        game_offset=batch.game_offset,
    )
    if not (
        replayed.source_content_sha256 == batch.source_content_sha256
        and replayed.source_byte_length == batch.source_byte_length
        and replayed.response_game_count == batch.response_game_count
        and replayed.game_offset == batch.game_offset
        and replayed.selected_game_count == batch.selected_game_count
        and replayed.games == batch.games
        and replayed.link_claims == batch.link_claims
    ):
        raise SelectiveGamePresentationError(
            "tactical PGN replay differs from the retained engine source"
        )
    return replayed


def _replayed_tactical_game(
    source_game: ValidatedPerformanceGame,
    batch: TacticalPgnBatch,
) -> tuple[UciGame, str]:
    """Rebuild the engine-PGN game identity from the exact retained raw bytes."""

    replayed = _replayed_tactical_batch(batch)
    matching_claims = tuple(
        claim
        for claim in replayed.link_claims
        if claim.claimed_url == source_game.canonical_game_url
    )
    if len(matching_claims) != 1:
        raise SelectiveGamePresentationError(
            "engine PGN must reproduce exactly one selected tactical Link identity"
        )
    games = tuple(
        game
        for game in replayed.games
        if game.match_id == matching_claims[0].tactical_match_id
    )
    normalized_white = " ".join(
        unicodedata.normalize("NFKC", source_game.white_username).casefold().split()
    )
    normalized_black = " ".join(
        unicodedata.normalize("NFKC", source_game.black_username).casefold().split()
    )
    expected_white_id = semantic_id(
        "chess-competitor-v1", {"normalized_name": normalized_white}
    )
    expected_black_id = semantic_id(
        "chess-competitor-v1", {"normalized_name": normalized_black}
    )
    if (
        len(games) != 1
        or games[0].white_competitor_id != expected_white_id
        or games[0].black_competitor_id != expected_black_id
        or games[0].moves != source_game.uci_game.moves
    ):
        raise SelectiveGamePresentationError(
            "engine PGN participants or mainline differ from the stable source game"
        )
    return games[0], matching_claims[0].trust_state


def _prepare_selective_game_presentation_shared_replay(
    *,
    clock_batch: ClockEvidenceBatch,
    interpretation: EngineDeepInterpretation,
    engine_source_batch: TacticalPgnBatch | None,
) -> _SelectivePresentationSharedReplay:
    """Validate immutable batch-wide sources once for immediate report building.

    This receipt is private, process-local, and deliberately has no mapping or
    identity. Public presentation/report consumers never trust it.
    """

    if type(clock_batch) is not ClockEvidenceBatch:
        raise SelectiveGamePresentationError(
            "shared presentation clock source is not ClockEvidenceBatch"
        )
    if type(interpretation) is not EngineDeepInterpretation:
        raise SelectiveGamePresentationError(
            "shared presentation interpretation is not EngineDeepInterpretation"
        )
    if engine_source_batch is not None and type(engine_source_batch) is not TacticalPgnBatch:
        raise SelectiveGamePresentationError(
            "shared presentation engine source is not TacticalPgnBatch"
        )
    validate_engine_deep_interpretation(interpretation)
    validate_engine_event_source_label(clock_batch.source_id)
    clock_mapping = clock_batch.to_mapping()
    clock_batch_id = clock_mapping.get("batch_id")
    if not isinstance(clock_batch_id, str):
        raise SelectiveGamePresentationError(
            "shared clock replay omitted its batch identity"
        )

    clock_games_by_key: dict[tuple[str, int], GameClockEvidence] = {}
    for game in clock_batch.games:
        key = (game.source_game_id, game.game_number)
        if key in clock_games_by_key:
            raise SelectiveGamePresentationError(
                "shared clock replay repeats a retained game identity"
            )
        clock_games_by_key[key] = game
    clock_headers_by_key: dict[tuple[str, int], object] = {}
    for header in clock_batch._source_game_header_claims:
        key = (header.source_game_id, header.game_number)
        if key in clock_headers_by_key:
            raise SelectiveGamePresentationError(
                "shared clock replay repeats a source header identity"
            )
        clock_headers_by_key[key] = header
    clock_entries: list[tuple[str, GameClockEvidence, str, object, object]] = []
    clock_urls: set[str] = set()
    for claim in clock_batch._source_link_claims:
        if claim.claimed_url in clock_urls:
            raise SelectiveGamePresentationError(
                "shared clock replay repeats a canonical Link"
            )
        clock_urls.add(claim.claimed_url)
        key = (claim.tactical_match_id, claim.game_number)
        game = clock_games_by_key.get(key)
        header = clock_headers_by_key.get(key)
        if game is None or header is None:
            raise SelectiveGamePresentationError(
                "shared clock Link does not bind one retained game and header"
            )
        clock_entries.append(
            (claim.claimed_url, game, claim.trust_state, header, claim)
        )

    event_plan = (
        interpretation._evidence_set.episode_plan._evidence_set.work_plan._event_plan
    )
    if type(event_plan) is not EngineEventPlan:
        raise SelectiveGamePresentationError(
            "shared interpretation omitted its typed event plan"
        )
    tactical_entries: list[tuple[str, UciGame, str]] = []
    if engine_source_batch is not None:
        replayed = _replayed_tactical_batch(engine_source_batch)
        if tuple(sorted(replayed.games, key=lambda item: item.match_id)) != event_plan._games:
            raise SelectiveGamePresentationError(
                "engine PGN batch differs from the complete retained event-plan source"
            )
        game_by_id = {game.match_id: game for game in replayed.games}
        if len(game_by_id) != len(replayed.games):
            raise SelectiveGamePresentationError(
                "shared engine replay repeats a tactical game identity"
            )
        tactical_urls: set[str] = set()
        for claim in replayed.link_claims:
            if claim.claimed_url in tactical_urls:
                raise SelectiveGamePresentationError(
                    "shared engine replay repeats a canonical Link"
                )
            tactical_urls.add(claim.claimed_url)
            game = game_by_id.get(claim.tactical_match_id)
            if game is None:
                raise SelectiveGamePresentationError(
                    "shared engine Link does not bind one retained game"
                )
            tactical_entries.append(
                (claim.claimed_url, game, claim.trust_state)
            )

    return _SelectivePresentationSharedReplay(
        clock_batch=clock_batch,
        interpretation=interpretation,
        engine_source_batch=engine_source_batch,
        clock_batch_id=clock_batch_id,
        clock_games_by_url=tuple(clock_entries),
        tactical_games_by_url=tuple(tactical_entries),
        event_plan=event_plan,
        interpretation_id=interpretation._interpretation_id_unchecked(),
    )


def _opening_mapping(value: GameClassificationEvidence) -> dict[str, object]:
    opening = value.opening
    selected = opening.selected_game_position_index
    return {
        "classification_id": opening.classification_id,
        "corpus_id": value.corpus.corpus_id,
        "deepest_exact_match_position_index": selected,
        "eco": opening.eco,
        "first_ply_after_deepest_exact_match": (
            selected + 1
            if selected is not None and selected < len(value.moves)
            else None
        ),
        "name": opening.name,
        "path": [
            {
                "game_position_index": item.game_position_index,
                "labels": [list(label) for label in item.labels],
                "position_id": item.position_id,
                "record_ids": list(item.record_ids),
            }
            for item in opening.path_matches
        ],
        "status": opening.status,
    }


def _clock_mapping(value: object) -> dict[str, object]:
    return {
        "clock_consistency": value.clock_consistency,
        "clock_remaining_ms": value.clock_remaining_ms,
        "clock_resolution_ms": value.clock_resolution_ms,
        "decision_start_clock_ms": value.previous_clock_remaining_ms,
        "elapsed_move_ms": value.elapsed_move_ms,
        "elapsed_status": value.elapsed_status,
        "increment_ms": value.increment_ms,
        "pressure_thresholds_met_ms": list(value.pressure_thresholds_met_ms),
        "stage_addition_ms": value.stage_addition_ms,
        "time_control_stage": value.time_control_stage,
    }


def _mechanical_mapping(value: object) -> dict[str, object]:
    return {
        "capture": value.capture,
        "captured_piece": value.captured_piece,
        "castling": value.castling,
        "check": value.check,
        "checkmate": value.checkmate,
        "en_passant": value.en_passant,
        "motifs": [
            {"kind": motif.kind, "motif_id": motif.motif_id}
            for motif in value.motifs
        ],
        "piece": value.piece,
        "promotion_piece": value.promotion_piece,
    }


def _assessment_and_occurrences(
    interpretation: EngineDeepInterpretation,
    source_game_id: str,
) -> tuple[
    tuple[tuple[EngineDeepEpisodeOccurrence, EngineDeepDecisionAssessment], ...],
    dict[str, EngineDeepDecisionAssessment],
]:
    by_assessment = {item.assessment_id: item for item in interpretation.assessments}
    pairs: list[tuple[EngineDeepEpisodeOccurrence, EngineDeepDecisionAssessment]] = []
    for occurrence in interpretation.occurrences:
        if occurrence.game_id != source_game_id:
            continue
        assessment = by_assessment.get(occurrence.assessment_id)
        if assessment is None:
            raise SelectiveGamePresentationError(
                "selected occurrence references an absent assessment"
            )
        pairs.append((occurrence, assessment))
    if not pairs:
        raise SelectiveGamePresentationError(
            "source game has no selected deep-engine occurrence"
        )
    ordered = tuple(
        sorted(
            pairs,
            key=lambda item: (
                item[1].priority_rank,
                item[0].ply,
                item[0].episode_id,
                item[0].occurrence_id,
            ),
        )
    )
    return ordered, by_assessment


def _selection_receipt(
    interpretation_id: str,
    plan_id: str,
    game_contract: EngineGameContract,
    selected: tuple[
        tuple[EngineDeepEpisodeOccurrence, EngineDeepDecisionAssessment], ...
    ],
) -> dict[str, object]:
    content: dict[str, object] = {
        "engine_game_contract": game_contract._mapping(),
        "interpretation_id": interpretation_id,
        "ordering": [
            "interpretation_priority_rank_asc",
            "ply_asc",
            "episode_id_asc",
            "occurrence_id_asc",
        ],
        "outcome_fields_available_to_selection": False,
        "plan_id": plan_id,
        "selected_occurrences": [
            {
                "assessment_id": assessment.assessment_id,
                "episode_id": occurrence.episode_id,
                "occurrence_id": occurrence.occurrence_id,
                "phase": occurrence.phase,
                "played_move_uci": occurrence.played_move_uci,
                "ply": occurrence.ply,
                "priority_rank": assessment.priority_rank,
                "transition_id": occurrence.transition_id,
            }
            for occurrence, assessment in selected
        ],
    }
    return {
        "selection_receipt_id": semantic_id(
            SELECTIVE_GAME_SELECTION_RECEIPT_VERSION, content
        ),
        **content,
    }


def _source_replay(
    value: "SelectiveGamePresentationContext",
    *,
    shared_replay: _SelectivePresentationSharedReplay | None = None,
) -> tuple[
    tuple[object, ...],
    GameClockEvidence,
    object,
    str,
    dict[str, object],
    tuple[tuple[EngineDeepEpisodeOccurrence, EngineDeepDecisionAssessment], ...],
    EngineGameContract,
    str,
    str | None,
]:
    if type(value.source_game) is not ValidatedPerformanceGame:
        raise SelectiveGamePresentationError(
            "presentation source game is not ValidatedPerformanceGame"
        )
    if type(value.classification_evidence) is not GameClassificationEvidence:
        raise SelectiveGamePresentationError(
            "presentation classification is not GameClassificationEvidence"
        )
    if type(value.clock_batch) is not ClockEvidenceBatch:
        raise SelectiveGamePresentationError(
            "presentation clock source is not ClockEvidenceBatch"
        )
    if type(value.interpretation) is not EngineDeepInterpretation:
        raise SelectiveGamePresentationError(
            "presentation interpretation is not EngineDeepInterpretation"
        )

    if shared_replay is not None:
        if (
            type(shared_replay) is not _SelectivePresentationSharedReplay
            or value.clock_batch is not shared_replay.clock_batch
            or value.interpretation is not shared_replay.interpretation
            or value.engine_source_batch is not shared_replay.engine_source_batch
        ):
            raise SelectiveGamePresentationError(
                "presentation differs from its private shared replay"
            )
    _revalidate(value.source_game, "presentation source game")
    _revalidate(value.classification_evidence, "presentation classification")
    if shared_replay is None:
        validate_engine_deep_interpretation(value.interpretation)

    source = value.source_game
    classified = value.classification_evidence
    validate_engine_event_source_label(value.clock_batch.source_id)
    fingerprint = performance_game_fingerprint(source)
    if not (
        source.source_game_id == classified.source_game_id
        and fingerprint == classified.source_game_fingerprint
        and source.bundle_id == classified.source_bundle_id
        and source.json_acquisition_id == classified.json_acquisition_id
        and source.pgn_acquisition_id == classified.pgn_acquisition_id
        and source.json_parser_version == classified.json_parser_version
        and source.pgn_parser_version == classified.pgn_parser_version
        and source.end_time_utc == classified.game_end_utc
        and source.json_source_retrieved_at_utc
        == classified.json_source_retrieved_at_utc
        and source.pgn_source_retrieved_at_utc
        == classified.pgn_source_retrieved_at_utc
        and source.white_username.casefold()
        == classified.white_username.casefold()
        and source.black_username.casefold()
        == classified.black_username.casefold()
        and source.result == classified.result
        and source.uci_game.moves == classified.moves
    ):
        raise SelectiveGamePresentationError(
            "source game and opening classification cross acquisition lineages"
        )

    notation = notation_for_uci_game(
        source.uci_game,
        expected_fens=tuple(item.fen for item in classified.positions),
    )
    if shared_replay is None:
        (
            clock_game,
            link_trust,
            header_claim,
            link_claim,
            clock_mapping,
        ) = _clock_source_game(source, value.clock_batch)
    else:
        matching_clock = tuple(
            item
            for item in shared_replay.clock_games_by_url
            if item[0] == source.canonical_game_url
        )
        if len(matching_clock) != 1:
            raise SelectiveGamePresentationError(
                "shared clock replay must contain exactly one canonical Link"
            )
        (
            _clock_url,
            clock_game,
            link_trust,
            header_claim,
            link_claim,
        ) = matching_clock[0]
        clock_mapping = {"batch_id": shared_replay.clock_batch_id}
    if not (
        clock_game.white_name.casefold() == source.white_username.casefold()
        and clock_game.black_name.casefold() == source.black_username.casefold()
        and header_claim.result == source.result
        and clock_game.time_control.raw == source.time_control
        and len(clock_game.moves) == len(notation)
    ):
        raise SelectiveGamePresentationError(
            "clock game participants, result, control, or length differ from source"
        )
    for move, clock, position in zip(
        notation, clock_game.moves, classified.positions[:-1], strict=True
    ):
        if not (
            move.ply == clock.ply
            and move.move_number == clock.move_number
            and move.mover == clock.mover
            and move.uci == clock.uci
            and move.san == clock.san
            and move.before_fen == position.fen
            and clock.phase == position.phase
        ):
            raise SelectiveGamePresentationError(
                "clock, notation, and classification differ at an exact source ply"
            )

    # Existing engine lanes may use either the stable performance game ID or
    # the strict tactical-PGN identity.  Rebuild both source-neutral contracts
    # and require exactly one exact retained match; silently choosing between
    # duplicate aliases would make occurrence lineage ambiguous.
    stable_contract = EngineGameContract.from_game(source.uci_game)
    expected_contracts = {
        stable_contract.match_id: (
            "stable_source_game_id",
            stable_contract,
        ),
    }
    engine_source_trust: str | None = None
    if value.engine_source_batch is not None:
        if shared_replay is None:
            tactical_game, engine_source_trust = _replayed_tactical_game(
                source, value.engine_source_batch
            )
        else:
            matching_tactical = tuple(
                item
                for item in shared_replay.tactical_games_by_url
                if item[0] == source.canonical_game_url
            )
            if len(matching_tactical) != 1:
                raise SelectiveGamePresentationError(
                    "shared engine replay must contain exactly one canonical Link"
                )
            _engine_url, tactical_game, engine_source_trust = matching_tactical[0]
            normalized_white = " ".join(
                unicodedata.normalize("NFKC", source.white_username)
                .casefold()
                .split()
            )
            normalized_black = " ".join(
                unicodedata.normalize("NFKC", source.black_username)
                .casefold()
                .split()
            )
            if not (
                tactical_game.white_competitor_id
                == semantic_id(
                    "chess-competitor-v1",
                    {"normalized_name": normalized_white},
                )
                and tactical_game.black_competitor_id
                == semantic_id(
                    "chess-competitor-v1",
                    {"normalized_name": normalized_black},
                )
                and tactical_game.moves == source.uci_game.moves
            ):
                raise SelectiveGamePresentationError(
                    "engine PGN participants or mainline differ from the stable source game"
                )
        tactical_contract = EngineGameContract.from_game(tactical_game)
        expected_contracts[tactical_contract.match_id] = (
            "strict_raw_pgn_tactical_identity",
            tactical_contract,
        )
    plan = value.interpretation._evidence_set.episode_plan
    event_plan = (
        plan._evidence_set.work_plan._event_plan
        if shared_replay is None
        else shared_replay.event_plan
    )
    if (
        shared_replay is None
        and value.engine_source_batch is not None
        and tuple(
            sorted(value.engine_source_batch.games, key=lambda item: item.match_id)
        )
        != event_plan._games
    ):
        raise SelectiveGamePresentationError(
            "engine PGN batch differs from the complete retained event-plan source"
        )
    if classified.corpus.corpus_id != event_plan.opening_corpus_id:
        raise SelectiveGamePresentationError(
            "presentation opening corpus differs from the engine event plan"
        )
    retained_by_id = {item.match_id: item for item in event_plan.game_contracts}
    exact_matches: list[tuple[str, EngineGameContract]] = []
    for match_id, (binding_rule, expected) in expected_contracts.items():
        retained = retained_by_id.get(match_id)
        if retained is None:
            continue
        if retained != expected:
            raise SelectiveGamePresentationError(
                "engine-plan game ID is retained with contradictory source facts"
            )
        exact_matches.append((binding_rule, retained))
    if len(exact_matches) != 1:
        raise SelectiveGamePresentationError(
            "source game must bind exactly one stable or tactical engine-plan identity"
        )
    engine_game_binding, game_contract = exact_matches[0]
    selected, _by_assessment = _assessment_and_occurrences(
        value.interpretation, game_contract.match_id
    )
    for occurrence, assessment in selected:
        if not 1 <= occurrence.ply <= len(notation):
            raise SelectiveGamePresentationError(
                "selected occurrence ply exceeds the source mainline"
            )
        move = notation[occurrence.ply - 1]
        position = classified.positions[occurrence.ply - 1]
        if not (
            occurrence.ply == assessment.ply == move.ply
            and occurrence.played_move_uci
            == assessment.played_move_uci
            == move.uci
            and occurrence.mover == assessment.mover == move.mover
            and occurrence.phase == assessment.phase == position.phase
            and assessment.root_fen == move.before_fen == position.fen
        ):
            raise SelectiveGamePresentationError(
                "selected occurrence disagrees with exact source ply/FEN/UCI replay"
            )
    return (
        notation,
        clock_game,
        header_claim,
        link_trust,
        clock_mapping,
        selected,
        game_contract,
        engine_game_binding,
        engine_source_trust,
    )


def _content_mapping(
    value: "SelectiveGamePresentationContext",
    *,
    shared_replay: _SelectivePresentationSharedReplay | None = None,
) -> dict[str, object]:
    (
        notation,
        clock_game,
        header_claim,
        link_trust,
        clock_batch_mapping,
        selected,
        game_contract,
        engine_game_binding,
        engine_source_trust,
    ) = _source_replay(value, shared_replay=shared_replay)
    source = value.source_game
    classified = value.classification_evidence
    # _source_replay just completed the full public interpretation validator;
    # use its private identity seam here to avoid replaying the same 15 MiB
    # evidence graph twice more while materializing one context mapping.
    interpretation_id = (
        value.interpretation._interpretation_id_unchecked()
        if shared_replay is None
        else shared_replay.interpretation_id
    )
    selected_by_ply: dict[
        int, list[tuple[EngineDeepEpisodeOccurrence, EngineDeepDecisionAssessment]]
    ] = {}
    for pair in selected:
        selected_by_ply.setdefault(pair[0].ply, []).append(pair)

    moves: list[dict[str, object]] = []
    for notation_move, clock in zip(notation, clock_game.moves, strict=True):
        attached = selected_by_ply.get(notation_move.ply, [])
        moves.append(
            {
                "after_fen": notation_move.after_fen,
                "before_fen": notation_move.before_fen,
                "clock": _clock_mapping(clock),
                "deep_selection_status": (
                    "selected_for_deep_assessment"
                    if attached
                    else "not_selected_for_deep_assessment"
                ),
                "mechanical": _mechanical_mapping(notation_move),
                "move_number": notation_move.move_number,
                "mover": notation_move.mover,
                "phase": classified.positions[notation_move.ply - 1].phase,
                "player_username": (
                    source.white_username
                    if notation_move.mover == "white"
                    else source.black_username
                ),
                "ply": notation_move.ply,
                "san": notation_move.san,
                "selected_assessment_ids": [
                    assessment.assessment_id for _occurrence, assessment in attached
                ],
                "selected_occurrence_ids": [
                    occurrence.occurrence_id for occurrence, _assessment in attached
                ],
                "uci": notation_move.uci,
            }
        )

    if notation[-1].checkmate:
        termination: dict[str, object] = {
            "authority": "mechanical_board",
            "claim_text": None,
            "status": "observed_checkmate",
        }
    elif header_claim.termination is not None:
        termination = {
            "authority": header_claim.trust_state,
            "claim_text": header_claim.termination,
            "status": "source_header_claim",
        }
    else:
        termination = {
            "authority": "unknown",
            "claim_text": None,
            "status": "mechanism_unavailable",
        }

    return {
        "claim_boundary": {
            "causal_explanation_available": False,
            "clock_link_claim_trust_state": link_trust,
            "clock_semantics": "server_accounted_not_cognitive_time",
            "complete_game_deep_analysis_claimed": False,
            "engine_processes_started": 0,
            "engine_game_contract_replayed": True,
            "network_requests": 0,
            "outcomes_available_to_engine_selection": False,
            "presentation_facts_attached_after_selection": True,
            "raw_engine_pgn_replayed": value.engine_source_batch is not None,
            "source_origin_authenticated": False,
            "stable_typed_uci_source_replayed": (
                engine_game_binding == "stable_source_game_id"
            ),
            "source_store_presence_claimed": False,
            "typed_retained_sources_replayed": True,
            "writes_performed": 0,
        },
        "contract_version": SELECTIVE_GAME_PRESENTATION_VERSION,
        "game": {
            "black": {
                "postgame_rating_observed": source.black_rating_postgame_observed,
                "username": source.black_username,
            },
            "canonical_game_url": source.canonical_game_url,
            "end_time_utc": utc_text(source.end_time_utc),
            "rated": source.rated,
            "result": source.result,
            "rules": source.rules,
            "source_game_id": source.source_game_id,
            "start_time_utc": utc_text(source.start_time_utc),
            "time_class": source.time_class,
            "time_control": source.time_control,
            "white": {
                "postgame_rating_observed": source.white_rating_postgame_observed,
                "username": source.white_username,
            },
        },
        "moves": moves,
        "opening": _opening_mapping(classified),
        "outcome_audit": {
            "causal_explanation_available": False,
            "result": source.result,
            "selection_preceded_outcome_attachment": True,
            "termination_observation": termination,
        },
        "selection": _selection_receipt(
            interpretation_id,
            value.interpretation.plan_id,
            game_contract,
            selected,
        ),
        "sources": {
            "classification_evidence_id": classified.evidence_id,
            "clock": {
                "batch_id": clock_batch_mapping["batch_id"],
                "clock_evidence_id": clock_game._clock_evidence_id,
                "source_byte_count": value.clock_batch.source_byte_count,
                "source_content_sha256": value.clock_batch.source_content_sha256,
                "source_id": value.clock_batch.source_id,
            },
            "engine_evidence_set_id": value.interpretation.evidence_set_id,
            "engine_game_id": game_contract.match_id,
            "engine_game_identity_binding": engine_game_binding,
            "engine_source_pgn": (
                {
                    "game_offset": value.engine_source_batch.game_offset,
                    "link_claim_trust_state": engine_source_trust,
                    "selected_game_count": value.engine_source_batch.selected_game_count,
                    "source_byte_count": value.engine_source_batch.source_byte_length,
                    "source_content_sha256": (
                        value.engine_source_batch.source_content_sha256
                    ),
                    "source_id": value.engine_source_batch.source_id,
                }
                if value.engine_source_batch is not None
                else None
            ),
            "engine_interpretation_id": interpretation_id,
            "engine_plan_id": value.interpretation.plan_id,
            "json_acquisition_id": source.json_acquisition_id,
            "pgn_acquisition_id": source.pgn_acquisition_id,
            "source_bundle_id": source.bundle_id,
            "source_game_fingerprint": performance_game_fingerprint(source),
        },
    }


@dataclass(frozen=True, slots=True)
class SelectiveGamePresentationContext:
    """One source-replayed game joined to already-selected deep occurrences."""

    source_game: ValidatedPerformanceGame = field(repr=False, compare=False)
    classification_evidence: GameClassificationEvidence = field(
        repr=False, compare=False
    )
    clock_batch: ClockEvidenceBatch = field(repr=False, compare=False)
    interpretation: EngineDeepInterpretation = field(repr=False, compare=False)
    engine_source_batch: TacticalPgnBatch | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        self._validated_content_mapping()

    def _validated_content_mapping(self) -> dict[str, object]:
        try:
            content = _content_mapping(self)
            encoded = (canonical_json(content) + "\n").encode("utf-8")
            if len(encoded) > MAX_SELECTIVE_GAME_PRESENTATION_BYTES:
                raise SelectiveGamePresentationError(
                    "selective presentation exceeds its canonical byte bound"
                )
            return content
        except SelectiveGamePresentationError:
            raise
        except (
            ChessNotationError,
            ClassificationEvidenceError,
            ClockEvidenceError,
            DomainValidationError,
            EngineDeepInterpretationError,
            PerformanceEvidenceError,
            TacticalPgnError,
        ) as exc:
            raise SelectiveGamePresentationError(
                f"selective presentation source replay failed: {exc}"
            ) from exc
        except (AttributeError, KeyError, StopIteration, TypeError, ValueError):
            raise SelectiveGamePresentationError(
                "selective presentation object is structurally invalid"
            ) from None

    @property
    def context_id(self) -> str:
        return semantic_id(
            SELECTIVE_GAME_PRESENTATION_VERSION,
            self._validated_content_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        content = self._validated_content_mapping()
        return {
            "context_id": semantic_id(SELECTIVE_GAME_PRESENTATION_VERSION, content),
            **content,
        }


def build_selective_game_presentation_context(
    source_game: ValidatedPerformanceGame,
    classification_evidence: GameClassificationEvidence,
    *,
    clock_batch: ClockEvidenceBatch,
    interpretation: EngineDeepInterpretation,
    engine_source_batch: TacticalPgnBatch | None = None,
) -> SelectiveGamePresentationContext:
    """Build one presentation join without engine, network, store, or outcome rank."""

    return SelectiveGamePresentationContext(
        source_game=source_game,
        classification_evidence=classification_evidence,
        clock_batch=clock_batch,
        interpretation=interpretation,
        engine_source_batch=engine_source_batch,
    )


def _build_selective_game_presentation_context_after_replay(
    source_game: ValidatedPerformanceGame,
    classification_evidence: GameClassificationEvidence,
    *,
    clock_batch: ClockEvidenceBatch,
    interpretation: EngineDeepInterpretation,
    engine_source_batch: TacticalPgnBatch | None = None,
) -> SelectiveGamePresentationContext:
    """Retain same-call values for one immediate complete report validation.

    This private seam emits no mapping or ID.  The report builder immediately
    calls ``_validated_content_mapping`` before it returns either a report or
    canonical bytes; all public context/report consumers repeat that replay.
    """

    context = object.__new__(SelectiveGamePresentationContext)
    object.__setattr__(context, "source_game", source_game)
    object.__setattr__(context, "classification_evidence", classification_evidence)
    object.__setattr__(context, "clock_batch", clock_batch)
    object.__setattr__(context, "interpretation", interpretation)
    object.__setattr__(context, "engine_source_batch", engine_source_batch)
    return context


def _build_selective_game_presentation_mapping_after_shared_replay(
    value: SelectiveGamePresentationContext,
    shared_replay: _SelectivePresentationSharedReplay,
) -> dict[str, object]:
    """Build one immediate mapping after a private batch-wide source replay."""

    if type(value) is not SelectiveGamePresentationContext:
        raise SelectiveGamePresentationError(
            "shared presentation value is not SelectiveGamePresentationContext"
        )
    try:
        content = _content_mapping(value, shared_replay=shared_replay)
        encoded = (canonical_json(content) + "\n").encode("utf-8")
        if len(encoded) > MAX_SELECTIVE_GAME_PRESENTATION_BYTES:
            raise SelectiveGamePresentationError(
                "selective presentation exceeds its canonical byte bound"
            )
        return {
            "context_id": semantic_id(SELECTIVE_GAME_PRESENTATION_VERSION, content),
            **content,
        }
    except SelectiveGamePresentationError:
        raise
    except (
        ChessNotationError,
        ClassificationEvidenceError,
        ClockEvidenceError,
        DomainValidationError,
        EngineDeepInterpretationError,
        PerformanceEvidenceError,
        TacticalPgnError,
    ) as exc:
        raise SelectiveGamePresentationError(
            f"selective presentation shared replay failed: {exc}"
        ) from exc
    except (AttributeError, KeyError, StopIteration, TypeError, ValueError):
        raise SelectiveGamePresentationError(
            "selective presentation shared replay is structurally invalid"
        ) from None


def render_selective_game_presentation_bytes(
    value: SelectiveGamePresentationContext,
) -> bytes:
    if type(value) is not SelectiveGamePresentationContext:
        raise SelectiveGamePresentationError(
            "presentation must be SelectiveGamePresentationContext"
        )
    raw = (canonical_json(value.to_mapping()) + "\n").encode("utf-8")
    if len(raw) > MAX_SELECTIVE_GAME_PRESENTATION_BYTES:
        raise SelectiveGamePresentationError(
            "selective presentation exceeds its canonical byte bound"
        )
    return raw


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    output: dict[str, object] = {}
    for key, value in pairs:
        if key in output:
            raise ValueError("duplicate JSON key")
        output[key] = value
    return output


def _reject_constant(value: str) -> object:
    raise ValueError(f"non-finite JSON value: {value}")


def validate_selective_game_presentation_bytes(
    raw: bytes,
    *,
    source_game: ValidatedPerformanceGame,
    classification_evidence: GameClassificationEvidence,
    clock_batch: ClockEvidenceBatch,
    interpretation: EngineDeepInterpretation,
    engine_source_batch: TacticalPgnBatch | None = None,
) -> SelectiveGamePresentationContext:
    """Require exact canonical bytes from complete retained-source replay."""

    if (
        type(raw) is not bytes
        or not raw
        or len(raw) > MAX_SELECTIVE_GAME_PRESENTATION_BYTES
    ):
        raise SelectiveGamePresentationError(
            "selective presentation bytes are empty or oversized"
        )
    try:
        parsed = json.loads(
            raw,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (
        json.JSONDecodeError,
        RecursionError,
        UnicodeDecodeError,
        ValueError,
    ):
        raise SelectiveGamePresentationError(
            "selective presentation JSON is malformed"
        ) from None
    expected = build_selective_game_presentation_context(
        source_game,
        classification_evidence,
        clock_batch=clock_batch,
        interpretation=interpretation,
        engine_source_batch=engine_source_batch,
    )
    canonical = render_selective_game_presentation_bytes(expected)
    if not isinstance(parsed, dict) or raw != canonical:
        raise SelectiveGamePresentationError(
            "selective presentation bytes disagree with complete source replay"
        )
    return expected


__all__ = [
    "MAX_SELECTIVE_GAME_PRESENTATION_BYTES",
    "SELECTIVE_GAME_PRESENTATION_VERSION",
    "SELECTIVE_GAME_SELECTION_RECEIPT_VERSION",
    "SelectiveGamePresentationContext",
    "SelectiveGamePresentationError",
    "build_selective_game_presentation_context",
    "render_selective_game_presentation_bytes",
    "validate_selective_game_presentation_bytes",
]
