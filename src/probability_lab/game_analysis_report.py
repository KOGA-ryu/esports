"""Canonical postgame report joining chess, engine, opening, and clock evidence.

The report is deliberately descriptive.  It replays every retained typed input
at each public emission boundary, selects critical moments without consulting
the result or clock values, and labels engine and clock observations with their
limited authorities.  It does not start an engine, access a network, or write a
source database.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import secrets
import stat

from probability_lab.annotated_replay import (
    AnnotatedGameReplay,
    AnnotatedReplayPolicy,
    DEFAULT_ANNOTATED_REPLAY_POLICY,
    build_annotated_game_replay,
)
from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.classification_evidence import GameClassificationEvidence
from probability_lab.clock_evidence import (
    ClockEvidenceBatch,
    GameClockEvidence,
    _ClockGameHeaderClaim,
)
from probability_lab.domain import DomainValidationError, utc_text
from probability_lab.move_vocabulary import (
    MoveFactKind,
    MoveGameEvidence,
    MoveSeverity,
)
from probability_lab.performance import (
    PerformanceEngineContract,
    ValidatedPerformanceGame,
    performance_game_fingerprint,
)


GAME_ANALYSIS_REPORT_CONTRACT_VERSION = "chess-game-analysis-report-v1"
GAME_ANALYSIS_REPORT_POLICY_VERSION = "chess-game-analysis-report-policy-v1"
MAX_REPORT_CRITICAL_MOMENTS = 64
MAX_REPORT_OUTPUT_BYTES = 16 * 1024 * 1024

_SEVERITY_RANK = {
    MoveSeverity.NONE: 0,
    MoveSeverity.INACCURACY: 1,
    MoveSeverity.MISTAKE: 2,
    MoveSeverity.SEVERE: 3,
}
_SEVERITY_ORDER = (
    MoveSeverity.NONE,
    MoveSeverity.INACCURACY,
    MoveSeverity.MISTAKE,
    MoveSeverity.SEVERE,
)


class GameAnalysisReportError(DomainValidationError):
    """A report input, join, rendering, or publication violated the contract."""


def _strict_int(value: int, name: str, minimum: int, maximum: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not minimum <= value <= maximum
    ):
        raise GameAnalysisReportError(
            f"{name} must be an integer from {minimum} to {maximum}"
        )
    return value


def _revalidate(value: object, label: str) -> None:
    try:
        value.__post_init__()  # type: ignore[attr-defined]
    except DomainValidationError:
        raise
    except (AttributeError, KeyError, TypeError, ValueError):
        raise GameAnalysisReportError(f"{label} is structurally invalid") from None


@dataclass(frozen=True, slots=True)
class GameAnalysisReportPolicy:
    """Explicit display policy; it is not a model or causal policy."""

    minimum_critical_severity: MoveSeverity = MoveSeverity.MISTAKE
    maximum_critical_moments: int = 12
    contract_version: str = GAME_ANALYSIS_REPORT_CONTRACT_VERSION
    policy_version: str = GAME_ANALYSIS_REPORT_POLICY_VERSION

    def __post_init__(self) -> None:
        if self.minimum_critical_severity not in {
            MoveSeverity.INACCURACY,
            MoveSeverity.MISTAKE,
            MoveSeverity.SEVERE,
        }:
            raise GameAnalysisReportError(
                "minimum critical severity must be inaccuracy, mistake, or severe"
            )
        _strict_int(
            self.maximum_critical_moments,
            "maximum critical moments",
            1,
            MAX_REPORT_CRITICAL_MOMENTS,
        )
        if self.contract_version != GAME_ANALYSIS_REPORT_CONTRACT_VERSION:
            raise GameAnalysisReportError("game analysis report contract is unsupported")
        if self.policy_version != GAME_ANALYSIS_REPORT_POLICY_VERSION:
            raise GameAnalysisReportError("game analysis report policy is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "contract_version": self.contract_version,
            "maximum_critical_moments": self.maximum_critical_moments,
            "minimum_critical_severity": self.minimum_critical_severity.value,
            "policy_version": self.policy_version,
        }

    @property
    def policy_id(self) -> str:
        _revalidate(self, "game analysis report policy")
        return semantic_id(GAME_ANALYSIS_REPORT_POLICY_VERSION, self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {"policy_id": self.policy_id, **self._content_mapping()}


DEFAULT_GAME_ANALYSIS_REPORT_POLICY = GameAnalysisReportPolicy()


def _winner_color(result: str) -> str | None:
    if result == "1-0":
        return "white"
    if result == "0-1":
        return "black"
    return None


def _player_name(replay: AnnotatedGameReplay, color: str) -> str:
    return replay.white_username if color == "white" else replay.black_username


def _white_expectation(value: int, mover: str) -> int:
    return value if mover == "white" else 1_000_000 - value


def _fact_mapping(value: object) -> dict[str, object]:
    return {
        "fact_id": value.fact_id,
        "fact_kind": value.fact_kind.value,
        "missing_reason": (
            value.missing_reason.value if value.missing_reason is not None else None
        ),
        "opponent_username": value.opponent_username,
        "player_color": value.player_color,
        "player_username": value.player_username,
        "resolution_position_index": value.resolution_position_index,
        "status": value.status.value,
        "trigger_expectation_millionths": value.trigger_expectation_millionths,
        "trigger_position_index": value.trigger_position_index,
    }


def _clock_source_game(
    source_game: ValidatedPerformanceGame,
    batch: ClockEvidenceBatch,
) -> tuple[GameClockEvidence, str, _ClockGameHeaderClaim]:
    matching_claims = tuple(
        claim
        for claim in batch._source_link_claims
        if claim.claimed_url == source_game.canonical_game_url
    )
    if len(matching_claims) != 1:
        raise GameAnalysisReportError(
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
        raise GameAnalysisReportError(
            "clock Link claim does not identify exactly one retained clock game"
        )
    header_claims = tuple(
        item
        for item in batch._source_game_header_claims
        if item.source_game_id == claim.tactical_match_id
        and item.game_number == claim.game_number
    )
    if len(header_claims) != 1:
        raise GameAnalysisReportError(
            "clock source headers do not identify exactly one retained game"
        )
    return selected[0], claim.trust_state, header_claims[0]


def _validate_and_rebuild(
    report: "GameAnalysisReport",
) -> tuple[
    AnnotatedGameReplay,
    GameClockEvidence,
    dict[str, object],
    str,
    _ClockGameHeaderClaim,
]:
    if type(report.source_game) is not ValidatedPerformanceGame:
        raise GameAnalysisReportError("source game is not ValidatedPerformanceGame")
    if type(report.move_evidence) is not MoveGameEvidence:
        raise GameAnalysisReportError("move evidence is not MoveGameEvidence")
    if type(report.classification_evidence) is not GameClassificationEvidence:
        raise GameAnalysisReportError(
            "classification evidence is not GameClassificationEvidence"
        )
    if type(report.engine_contract) is not PerformanceEngineContract:
        raise GameAnalysisReportError("engine contract is not PerformanceEngineContract")
    if type(report.clock_batch) is not ClockEvidenceBatch:
        raise GameAnalysisReportError("clock evidence is not ClockEvidenceBatch")
    if type(report.policy) is not GameAnalysisReportPolicy:
        raise GameAnalysisReportError("report policy is not GameAnalysisReportPolicy")
    if type(report.replay_policy) is not AnnotatedReplayPolicy:
        raise GameAnalysisReportError("replay policy is not AnnotatedReplayPolicy")

    for value, label in (
        (report.source_game, "source game"),
        (report.move_evidence, "move evidence"),
        (report.classification_evidence, "classification evidence"),
        (report.engine_contract, "engine contract"),
        (report.policy, "report policy"),
        (report.replay_policy, "annotated replay policy"),
    ):
        _revalidate(value, label)

    source = report.source_game
    move = report.move_evidence
    classified = report.classification_evidence
    fingerprint = performance_game_fingerprint(source)
    if not (
        source.source_game_id
        == move.source_game_id
        == classified.source_game_id
        and fingerprint
        == move.source_game_fingerprint
        == classified.source_game_fingerprint
        and source.bundle_id == move.source_bundle_id == classified.source_bundle_id
        and source.json_acquisition_id
        == move.json_acquisition_id
        == classified.json_acquisition_id
        and source.pgn_acquisition_id
        == move.pgn_acquisition_id
        == classified.pgn_acquisition_id
        and source.json_parser_version
        == move.json_parser_version
        == classified.json_parser_version
        and source.pgn_parser_version
        == move.pgn_parser_version
        == classified.pgn_parser_version
        and source.end_time_utc == move.game_end_utc == classified.game_end_utc
        and source.json_source_retrieved_at_utc
        == move.json_source_retrieved_at_utc
        == classified.json_source_retrieved_at_utc
        and source.pgn_source_retrieved_at_utc
        == move.pgn_source_retrieved_at_utc
        == classified.pgn_source_retrieved_at_utc
        and source.white_username.casefold()
        == move.white_username.casefold()
        == classified.white_username.casefold()
        and source.black_username.casefold()
        == move.black_username.casefold()
        == classified.black_username.casefold()
        and source.result == move.result == classified.result
        and source.uci_game.moves == tuple(item.played_move_uci for item in move.moves)
        == classified.moves
    ):
        raise GameAnalysisReportError(
            "source game, move evidence, and classification evidence cross lineages"
        )

    replay = build_annotated_game_replay(
        move,
        classified,
        engine_contract=report.engine_contract,
        policy=report.replay_policy,
    )
    clock_mapping = report.clock_batch.to_mapping()
    clock_game, link_trust_state, header_claim = _clock_source_game(
        source, report.clock_batch
    )
    if (
        clock_game.white_name.casefold() != source.white_username.casefold()
        or clock_game.black_name.casefold() != source.black_username.casefold()
        or header_claim.result != source.result
        or len(clock_game.moves) != len(replay.moves)
    ):
        raise GameAnalysisReportError(
            "clock game participants or move count differ from the source game"
        )
    for annotated, clock in zip(replay.moves, clock_game.moves, strict=True):
        if (
            annotated.ply != clock.ply
            or annotated.notation.uci != clock.uci
            or annotated.notation.san != clock.san
            or annotated.notation.mover != clock.mover
            or annotated.notation.move_number != clock.move_number
        ):
            raise GameAnalysisReportError(
                "clock and annotated replay mainlines differ at an exact ply"
            )
    return replay, clock_game, clock_mapping, link_trust_state, header_claim


def _joined_moves(
    replay: AnnotatedGameReplay,
    clock_game: GameClockEvidence,
    move_evidence: MoveGameEvidence,
) -> tuple[dict[str, object], ...]:
    labels = {item.ply: item for item in move_evidence.labels}
    output: list[dict[str, object]] = []
    for annotated, clock in zip(replay.moves, clock_game.moves, strict=True):
        label = labels[annotated.ply]
        alternative = annotated.engine_preferred_alternative
        content: dict[str, object] = {
            "clock": {
                "clock_consistency": clock.clock_consistency,
                "clock_remaining_ms": clock.clock_remaining_ms,
                "clock_resolution_ms": clock.clock_resolution_ms,
                "decision_start_clock_ms": clock.previous_clock_remaining_ms,
                "elapsed_move_ms": clock.elapsed_move_ms,
                "elapsed_status": clock.elapsed_status,
                "phase": clock.phase,
                "phase_rule": clock.phase_rule,
                "pressure_thresholds_met_ms": list(
                    clock.pressure_thresholds_met_ms
                ),
                "time_control_stage": clock.time_control_stage,
            },
            "engine": {
                "alternative": {
                    "displayed_line_san": (
                        [step.san for step in alternative.displayed_steps]
                        if alternative is not None
                        else []
                    ),
                    "presentation_label": (
                        alternative.presentation_label
                        if alternative is not None
                        else None
                    ),
                    "reported_best_move_uci": (
                        alternative.reported_best_move_uci
                        if alternative is not None
                        else None
                    ),
                    "status": annotated.alternative_status,
                    "unavailable_reason": annotated.alternative_unavailable_reason,
                    "variation_id": (
                        alternative.variation_id if alternative is not None else None
                    ),
                },
                "centipawn_loss": annotated.centipawn_loss,
                "expected_after_millionths": annotated.expected_after_millionths,
                "expected_before_millionths": annotated.expected_before_millionths,
                "first_error_eligible": label.first_error_eligible,
                "missed_forced_mate": annotated.missed_forced_mate,
                "missed_winning_advantage": annotated.missed_winning_advantage,
                "played_engine_best_move": label.played_engine_best_move,
                "severity": annotated.severity.value,
                "wdl_loss_millionths": annotated.wdl_loss_millionths,
                "white_expectation_after_millionths": _white_expectation(
                    annotated.expected_after_millionths, annotated.notation.mover
                ),
                "white_expectation_before_millionths": _white_expectation(
                    annotated.expected_before_millionths, annotated.notation.mover
                ),
            },
            "mechanical": {
                "capture": annotated.notation.capture,
                "captured_piece": annotated.notation.captured_piece,
                "castling": annotated.notation.castling,
                "check": annotated.notation.check,
                "checkmate": annotated.notation.checkmate,
                "en_passant": annotated.notation.en_passant,
                "motifs": [
                    {
                        "kind": motif.kind,
                        "motif_id": motif.motif_id,
                    }
                    for motif in annotated.notation.motifs
                ],
                "piece": annotated.notation.piece,
                "promotion_piece": annotated.notation.promotion_piece,
            },
            "move_number": annotated.notation.move_number,
            "mover": annotated.notation.mover,
            "player_username": _player_name(replay, annotated.notation.mover),
            "ply": annotated.ply,
            "san": annotated.notation.san,
            "uci": annotated.notation.uci,
        }
        output.append(
            {
                "move_analysis_id": semantic_id(
                    "chess-game-move-analysis-v1", content
                ),
                **content,
            }
        )
    return tuple(output)


def _critical_moments(
    moves: tuple[dict[str, object], ...],
    policy: GameAnalysisReportPolicy,
) -> tuple[tuple[dict[str, object], ...], int]:
    minimum_rank = _SEVERITY_RANK[policy.minimum_critical_severity]

    def facts(item: dict[str, object]) -> tuple[bool, bool, MoveSeverity, int, int]:
        engine = item["engine"]
        if not isinstance(engine, dict):
            raise GameAnalysisReportError(
                "critical-moment engine payload is structurally invalid"
            )
        severity = MoveSeverity(str(engine["severity"]))
        return (
            bool(engine["missed_forced_mate"]),
            bool(engine["missed_winning_advantage"]),
            severity,
            int(engine["wdl_loss_millionths"]),
            int(item["ply"]),
        )

    eligible = [
        item
        for item in moves
        if (
            facts(item)[0]
            or facts(item)[1]
            or _SEVERITY_RANK[facts(item)[2]] >= minimum_rank
        )
    ]
    ranked = sorted(
        eligible,
        key=lambda item: (
            -int(facts(item)[0]),
            -int(facts(item)[1]),
            -_SEVERITY_RANK[facts(item)[2]],
            -facts(item)[3],
            facts(item)[4],
        ),
    )
    selected: list[dict[str, object]] = []
    for rank, item in enumerate(ranked[: policy.maximum_critical_moments], start=1):
        missed_mate, missed_win, severity, loss, ply = facts(item)
        selected.append(
            {
                "critical_moment_id": semantic_id(
                    "chess-critical-moment-v1",
                    {
                        "move_analysis_id": item["move_analysis_id"],
                        "policy_id": policy.policy_id,
                        "selection_rank": rank,
                    },
                ),
                "clock": item["clock"],
                "engine": item["engine"],
                "move_analysis_id": item["move_analysis_id"],
                "move_number": item["move_number"],
                "mover": item["mover"],
                "player_username": item["player_username"],
                "ply": ply,
                "rank_key": {
                    "missed_forced_mate": missed_mate,
                    "missed_winning_advantage": missed_win,
                    "severity_rank": _SEVERITY_RANK[severity],
                    "wdl_loss_millionths": loss,
                },
                "san": item["san"],
                "selection_rank": rank,
                "uci": item["uci"],
            }
        )
    return tuple(selected), len(eligible)


def _phase_audit(
    moves: tuple[dict[str, object], ...]
) -> tuple[dict[str, object], ...]:
    output: list[dict[str, object]] = []
    for phase in ("opening", "middlegame", "endgame"):
        selected = [
            item
            for item in moves
            if isinstance(item["clock"], dict) and item["clock"]["phase"] == phase
        ]
        by_player: list[dict[str, object]] = []
        for color in ("white", "black"):
            player_moves = [item for item in selected if item["mover"] == color]
            elapsed = [
                item["clock"]["elapsed_move_ms"]
                for item in player_moves
                if item["clock"]["elapsed_move_ms"] is not None
            ]
            by_player.append(
                {
                    "elapsed_observed_move_count": len(elapsed),
                    "elapsed_observed_sum_ms": sum(elapsed),
                    "move_count": len(player_moves),
                    "player_color": color,
                    "severity_counts": {
                        severity.value: sum(
                            item["engine"]["severity"] == severity.value
                            for item in player_moves
                        )
                        for severity in _SEVERITY_ORDER
                    },
                }
            )
        output.append(
            {
                "move_count": len(selected),
                "phase": phase,
                "players": by_player,
            }
        )
    return tuple(output)


def _player_audit(
    replay: AnnotatedGameReplay,
    clock_game: GameClockEvidence,
    move_evidence: MoveGameEvidence,
    joined: tuple[dict[str, object], ...],
) -> tuple[dict[str, object], ...]:
    clock_by_color = {item.player_color: item for item in clock_game.player_summaries}
    output: list[dict[str, object]] = []
    for color in ("white", "black"):
        selected = [item for item in joined if item["mover"] == color]
        losses = [int(item["engine"]["wdl_loss_millionths"]) for item in selected]
        largest = min(
            selected,
            key=lambda item: (
                -int(item["engine"]["wdl_loss_millionths"]), int(item["ply"])
            ),
        )
        clock_summary = clock_by_color[color]
        longest = [
            next(item for item in selected if item["ply"] == ply)
            for ply, _ in clock_summary.longest_observed_moves
        ]
        facts = tuple(
            item for item in move_evidence.player_facts if item.player_color == color
        )
        if tuple(item.fact_kind for item in facts) != tuple(MoveFactKind):
            raise GameAnalysisReportError(
                "player opportunity facts do not cover the closed vocabulary"
            )
        output.append(
            {
                "clock_summary": clock_summary._mapping(),
                "first_error_ply": next(
                    (
                        int(item["ply"])
                        for item in selected
                        if item["engine"]["first_error_eligible"]
                    ),
                    None,
                ),
                "largest_observed_loss": {
                    "move_analysis_id": largest["move_analysis_id"],
                    "ply": largest["ply"],
                    "san": largest["san"],
                    "wdl_loss_millionths": largest["engine"][
                        "wdl_loss_millionths"
                    ],
                },
                "longest_observed_moves": [
                    {
                        "elapsed_move_ms": item["clock"]["elapsed_move_ms"],
                        "move_analysis_id": item["move_analysis_id"],
                        "phase": item["clock"]["phase"],
                        "ply": item["ply"],
                        "san": item["san"],
                    }
                    for item in longest
                ],
                "missed_forced_mate_count": sum(
                    bool(item["engine"]["missed_forced_mate"])
                    for item in selected
                ),
                "missed_winning_advantage_count": sum(
                    bool(item["engine"]["missed_winning_advantage"])
                    for item in selected
                ),
                "move_count": len(selected),
                "observed_wdl_loss": {
                    "denominator_move_count": len(losses),
                    "maximum_millionths": max(losses),
                    "sum_millionths": sum(losses),
                },
                "opportunity_facts": [_fact_mapping(item) for item in facts],
                "player_color": color,
                "player_username": _player_name(replay, color),
                "severity_counts": {
                    severity.value: sum(
                        item["engine"]["severity"] == severity.value
                        for item in selected
                    )
                    for severity in _SEVERITY_ORDER
                },
            }
        )
    return tuple(output)


def _outcome_path(
    source: ValidatedPerformanceGame,
    replay: AnnotatedGameReplay,
    move_evidence: MoveGameEvidence,
    players: tuple[dict[str, object], ...],
    header_claim: _ClockGameHeaderClaim,
) -> dict[str, object]:
    winner = _winner_color(source.result)
    winning_threshold = move_evidence.parameters.winning_expectation_millionths
    crossings: list[dict[str, object]] = []
    for color in ("white", "black"):
        matching = next(
            (
                position.position_index
                for position in move_evidence.positions
                if not position.terminal
                and position.expectation_for(color) >= winning_threshold
            ),
            None,
        )
        crossings.append(
            {
                "first_position_index_at_or_above_threshold": matching,
                "player_color": color,
                "threshold_millionths": winning_threshold,
            }
        )
    final_move = replay.moves[-1]
    if final_move.notation.checkmate:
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
    player_by_color = {str(item["player_color"]): item for item in players}
    return {
        "causal_explanation_available": False,
        "claim": "observed_postgame_path_not_causal_explanation",
        "result": source.result,
        "termination_observation": termination,
        "threshold_crossings": crossings,
        "winner_color": winner,
        "winner_opportunity_facts": (
            player_by_color[winner]["opportunity_facts"] if winner else []
        ),
    }


def _opening_mapping(
    classified: GameClassificationEvidence,
    move_count: int,
) -> dict[str, object]:
    opening = classified.opening
    selected = opening.selected_game_position_index
    return {
        "classification_id": opening.classification_id,
        "corpus_id": classified.corpus.corpus_id,
        "deepest_exact_match_position_index": selected,
        "eco": opening.eco,
        "first_ply_after_deepest_exact_match": (
            selected + 1 if selected is not None and selected < move_count else None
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


def _content_mapping(report: "GameAnalysisReport") -> dict[str, object]:
    (
        replay,
        clock_game,
        clock_batch_mapping,
        link_trust,
        header_claim,
    ) = _validate_and_rebuild(report)
    joined = _joined_moves(replay, clock_game, report.move_evidence)
    critical, critical_eligible_count = _critical_moments(joined, report.policy)
    players = _player_audit(
        replay, clock_game, report.move_evidence, joined
    )
    source = report.source_game
    return {
        "blockers": [
            "clock_values_are_server_accounted_not_cognitive_time",
            "engine_findings_are_fixed_budget_observations_not_objective_verdicts",
            "upstream_engine_configuration_identity_is_resolved_path_bound",
            "pgn_link_claim_origin_is_not_authenticated_by_this_adapter",
            "causal_explanation_and_player_intent_are_not_inferred",
        ],
        "claim_boundary": {
            "causal_explanation": False,
            "clock_link_claim_trust_state": link_trust,
            "clock_raw_source_replayed": True,
            "clock_semantics": "server_accounted_not_cognitive_time",
            "database_writes": 0,
            "engine_processes_started": 0,
            "network_requests": 0,
            "outcome_used_for_critical_ranking": False,
            "player_intent_inferred": False,
            "source_store_origin_authenticated": False,
            "typed_retained_inputs_revalidated": True,
            "upstream_engine_configuration_identity_is_resolved_path_bound": True,
        },
        "contract_version": GAME_ANALYSIS_REPORT_CONTRACT_VERSION,
        "critical_moment_selection": {
            "eligible_count": critical_eligible_count,
            "rank_key": [
                "missed_forced_mate_desc",
                "missed_winning_advantage_desc",
                "severity_desc",
                "wdl_loss_millionths_desc",
                "ply_asc",
            ],
            "selected_count": len(critical),
            "selected_moments": list(critical),
            "timing_and_result_excluded_from_rank": True,
            "truncated": critical_eligible_count > len(critical),
        },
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
        "moves": list(joined),
        "opening": _opening_mapping(report.classification_evidence, len(joined)),
        "outcome_path_audit": _outcome_path(
            source, replay, report.move_evidence, players, header_claim
        ),
        "phase_audit": list(_phase_audit(joined)),
        "players": list(players),
        "policy": report.policy.to_mapping(),
        "sources": {
            "annotated_replay_id": replay.replay_id,
            "classification_evidence_id": report.classification_evidence.evidence_id,
            "clock": {
                "batch_id": clock_batch_mapping["batch_id"],
                "clock_evidence_id": clock_game._clock_evidence_id,
                "source_byte_count": report.clock_batch.source_byte_count,
                "source_content_sha256": report.clock_batch.source_content_sha256,
                "source_id": report.clock_batch.source_id,
            },
            "engine": {
                "author": report.engine_contract.engine_author,
                "binary_sha256": report.engine_contract.engine_binary_sha256,
                "config_id": report.engine_contract.config_id,
                "name": report.engine_contract.engine_name,
                "node_limit": report.engine_contract.node_limit,
            },
            "json_acquisition_id": source.json_acquisition_id,
            "move_evidence_id": report.move_evidence.evidence_id,
            "pgn_acquisition_id": source.pgn_acquisition_id,
            "replay_policy_id": report.replay_policy.policy_id,
            "source_bundle_id": source.bundle_id,
            "source_game_fingerprint": performance_game_fingerprint(source),
            "source_run_id": report.move_evidence.source_run_id,
        },
    }


@dataclass(frozen=True, slots=True)
class GameAnalysisReport:
    """Replay-bound report; retained inputs are private orchestration evidence."""

    source_game: ValidatedPerformanceGame = field(repr=False, compare=False)
    move_evidence: MoveGameEvidence = field(repr=False, compare=False)
    classification_evidence: GameClassificationEvidence = field(
        repr=False, compare=False
    )
    engine_contract: PerformanceEngineContract = field(repr=False, compare=False)
    clock_batch: ClockEvidenceBatch = field(repr=False, compare=False)
    policy: GameAnalysisReportPolicy = DEFAULT_GAME_ANALYSIS_REPORT_POLICY
    replay_policy: AnnotatedReplayPolicy = DEFAULT_ANNOTATED_REPLAY_POLICY

    def __post_init__(self) -> None:
        self._validated_content_mapping()

    def _validated_content_mapping(self) -> dict[str, object]:
        try:
            return _content_mapping(self)
        except GameAnalysisReportError:
            raise
        except DomainValidationError as exc:
            raise GameAnalysisReportError(
                f"upstream evidence replay failed: {exc}"
            ) from exc
        except (AttributeError, KeyError, StopIteration, TypeError, ValueError):
            raise GameAnalysisReportError(
                "game analysis report object is structurally invalid"
            ) from None

    @property
    def report_id(self) -> str:
        return semantic_id(
            GAME_ANALYSIS_REPORT_CONTRACT_VERSION,
            self._validated_content_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        content = self._validated_content_mapping()
        return {
            "report_id": semantic_id(
                GAME_ANALYSIS_REPORT_CONTRACT_VERSION, content
            ),
            **content,
        }


def build_game_analysis_report(
    source_game: ValidatedPerformanceGame,
    move_evidence: MoveGameEvidence,
    classification_evidence: GameClassificationEvidence,
    *,
    engine_contract: PerformanceEngineContract,
    clock_batch: ClockEvidenceBatch,
    policy: GameAnalysisReportPolicy = DEFAULT_GAME_ANALYSIS_REPORT_POLICY,
    replay_policy: AnnotatedReplayPolicy = DEFAULT_ANNOTATED_REPLAY_POLICY,
) -> GameAnalysisReport:
    """Join one exact already-analysed game without engine, network, or DB work."""

    return GameAnalysisReport(
        source_game=source_game,
        move_evidence=move_evidence,
        classification_evidence=classification_evidence,
        engine_contract=engine_contract,
        clock_batch=clock_batch,
        policy=policy,
        replay_policy=replay_policy,
    )


def render_game_analysis_report_json(
    report: GameAnalysisReport,
    *,
    maximum_bytes: int = MAX_REPORT_OUTPUT_BYTES,
) -> bytes:
    if type(report) is not GameAnalysisReport:
        raise GameAnalysisReportError("report must be GameAnalysisReport")
    _strict_int(
        maximum_bytes,
        "game analysis report maximum bytes",
        1,
        MAX_REPORT_OUTPUT_BYTES,
    )
    encoded = (canonical_json(report.to_mapping()) + "\n").encode("utf-8")
    if len(encoded) > maximum_bytes:
        raise GameAnalysisReportError("game analysis report exceeds its output cap")
    return encoded


def validate_game_analysis_report_bytes(
    raw: bytes,
    *,
    replayed: GameAnalysisReport,
) -> GameAnalysisReport:
    """Require exact canonical bytes from a complete retained-input replay."""

    if not isinstance(raw, bytes) or not 1 <= len(raw) <= MAX_REPORT_OUTPUT_BYTES:
        raise GameAnalysisReportError("game analysis report bytes are missing or excessive")
    if type(replayed) is not GameAnalysisReport:
        raise GameAnalysisReportError(
            "game analysis report byte validation requires GameAnalysisReport"
        )
    expected = render_game_analysis_report_json(replayed)
    if raw != expected:
        raise GameAnalysisReportError(
            "game analysis report bytes differ from canonical retained-input replay"
        )
    return replayed


def write_game_analysis_report(
    output_path: Path,
    report: GameAnalysisReport,
) -> tuple[int, str]:
    """Atomically create one direct mode-0600 report without overwriting."""

    if (
        not isinstance(output_path, Path)
        or not output_path.is_absolute()
        or output_path != output_path.resolve(strict=False)
    ):
        raise GameAnalysisReportError(
            "game analysis report output must be absolute, canonical, and direct"
        )
    encoded = render_game_analysis_report_json(report)
    parent_fd: int | None = None
    stage_name: str | None = None
    stage_metadata: os.stat_result | None = None
    published_metadata: os.stat_result | None = None
    publication_complete = False
    try:
        flags = (
            os.O_RDONLY
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        parent_fd = os.open(os.sep, flags)
        for component in output_path.parent.parts[1:]:
            next_fd = os.open(component, flags, dir_fd=parent_fd)
            os.close(parent_fd)
            parent_fd = next_fd
        try:
            os.stat(output_path.name, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise GameAnalysisReportError("game analysis report output already exists")

        descriptor: int | None = None
        for _ in range(32):
            candidate = f".{output_path.name}.{secrets.token_hex(16)}.tmp"
            try:
                descriptor = os.open(
                    candidate,
                    os.O_WRONLY
                    | os.O_CREAT
                    | os.O_EXCL
                    | getattr(os, "O_CLOEXEC", 0)
                    | getattr(os, "O_NOFOLLOW", 0),
                    0o600,
                    dir_fd=parent_fd,
                )
            except FileExistsError:
                continue
            stage_name = candidate
            break
        if descriptor is None or stage_name is None:
            raise GameAnalysisReportError(
                "unable to allocate bounded game analysis staging name"
            )
        try:
            try:
                stage_metadata = os.fstat(descriptor)
            except OSError:
                stage_metadata = os.stat(
                    stage_name, dir_fd=parent_fd, follow_symlinks=False
                )
                raise
            if (
                not stat.S_ISREG(stage_metadata.st_mode)
                or stat.S_IMODE(stage_metadata.st_mode) != 0o600
                or stage_metadata.st_size != 0
            ):
                raise GameAnalysisReportError(
                    "game analysis report staging inode is invalid"
                )
            view = memoryview(encoded)
            offset = 0
            while offset < len(view):
                written = os.write(descriptor, view[offset:])
                if written <= 0:
                    raise GameAnalysisReportError(
                        "game analysis report staging write made no progress"
                    )
                offset += written
            os.fsync(descriptor)
            completed = os.fstat(descriptor)
            if (
                not stat.S_ISREG(completed.st_mode)
                or stat.S_IMODE(completed.st_mode) != 0o600
                or completed.st_size != len(encoded)
                or (completed.st_dev, completed.st_ino)
                != (stage_metadata.st_dev, stage_metadata.st_ino)
            ):
                raise GameAnalysisReportError(
                    "game analysis report staging inode changed"
                )
        finally:
            os.close(descriptor)
        try:
            os.link(
                stage_name,
                output_path.name,
                src_dir_fd=parent_fd,
                dst_dir_fd=parent_fd,
                follow_symlinks=False,
            )
            published_metadata = stage_metadata
        except FileExistsError:
            raise GameAnalysisReportError(
                "game analysis report output already exists"
            ) from None
        current_stage = os.stat(stage_name, dir_fd=parent_fd, follow_symlinks=False)
        if (current_stage.st_dev, current_stage.st_ino) != (
            stage_metadata.st_dev,
            stage_metadata.st_ino,
        ):
            raise GameAnalysisReportError(
                "game analysis report staging pathname was rebound"
            )
        os.unlink(stage_name, dir_fd=parent_fd)
        stage_name = None
        os.fsync(parent_fd)

        read_fd = os.open(
            output_path.name,
            os.O_RDONLY
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0),
            dir_fd=parent_fd,
        )
        try:
            direct_metadata = os.fstat(read_fd)
            chunks = bytearray()
            while len(chunks) <= MAX_REPORT_OUTPUT_BYTES:
                piece = os.read(
                    read_fd,
                    min(1024 * 1024, MAX_REPORT_OUTPUT_BYTES + 1 - len(chunks)),
                )
                if not piece:
                    break
                chunks.extend(piece)
        finally:
            os.close(read_fd)
        named_metadata = os.stat(
            output_path.name, dir_fd=parent_fd, follow_symlinks=False
        )
        path_metadata = os.lstat(output_path)
        identity = (direct_metadata.st_dev, direct_metadata.st_ino)
        if (
            bytes(chunks) != encoded
            or not stat.S_ISREG(direct_metadata.st_mode)
            or stat.S_IMODE(direct_metadata.st_mode) != 0o600
            or (named_metadata.st_dev, named_metadata.st_ino) != identity
            or (path_metadata.st_dev, path_metadata.st_ino) != identity
            or stat.S_ISLNK(path_metadata.st_mode)
        ):
            raise GameAnalysisReportError(
                "game analysis report publication lost its exact direct binding"
            )
        publication_complete = True
    except GameAnalysisReportError:
        raise
    except OSError as exc:
        raise GameAnalysisReportError(
            "game analysis report direct publication failed"
        ) from exc
    finally:
        if parent_fd is not None:
            if stage_name is not None and stage_metadata is not None:
                try:
                    current = os.stat(
                        stage_name, dir_fd=parent_fd, follow_symlinks=False
                    )
                    if (current.st_dev, current.st_ino) == (
                        stage_metadata.st_dev,
                        stage_metadata.st_ino,
                    ):
                        os.unlink(stage_name, dir_fd=parent_fd)
                except OSError:
                    pass
            if published_metadata is not None and not publication_complete:
                try:
                    current = os.stat(
                        output_path.name, dir_fd=parent_fd, follow_symlinks=False
                    )
                    if (current.st_dev, current.st_ino) == (
                        published_metadata.st_dev,
                        published_metadata.st_ino,
                    ):
                        os.unlink(output_path.name, dir_fd=parent_fd)
                except OSError:
                    pass
            os.close(parent_fd)
    return len(encoded), hashlib.sha256(encoded).hexdigest()


__all__ = [
    "DEFAULT_GAME_ANALYSIS_REPORT_POLICY",
    "GAME_ANALYSIS_REPORT_CONTRACT_VERSION",
    "GAME_ANALYSIS_REPORT_POLICY_VERSION",
    "GameAnalysisReport",
    "GameAnalysisReportError",
    "GameAnalysisReportPolicy",
    "build_game_analysis_report",
    "render_game_analysis_report_json",
    "validate_game_analysis_report_bytes",
    "write_game_analysis_report",
]
