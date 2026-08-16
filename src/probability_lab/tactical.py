"""Two-stage, source-neutral Stockfish tactical-candidate extraction."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable, Sequence

from probability_lab.canonical import semantic_id
from probability_lab.domain import DomainValidationError, require_nonempty
from probability_lab.stockfish import (
    MAX_ANALYSIS_POSITIONS,
    MAX_ENGINE_OUTPUT_BYTES,
    STOCKFISH_ADAPTER_VERSION,
    EngineIdentity,
    PositionEvaluation,
    StockfishAnalysis,
    StockfishConfig,
    StockfishProtocolError,
    StockfishRunner,
    UciGame,
    derive_game_features,
)


TACTICAL_EXTRACTOR_VERSION = "stockfish-tactical-extractor-v1"
TACTICAL_SCAN_RUN_VERSION = "stockfish-tactical-scan-run-v1"
TACTICAL_VALIDATION_RUN_VERSION = "stockfish-tactical-validation-run-v1"
TACTICAL_CANDIDATE_VERSION = "stockfish-tactical-candidate-v1"


def _require_integer_range(value: object, name: str, lower: int, upper: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not lower <= value <= upper
    ):
        raise DomainValidationError(f"{name} must be an integer from {lower} to {upper}")
    return value


@dataclass(frozen=True, slots=True)
class TacticalExtractionConfig:
    """Fixed limits and explicit research thresholds for both engine stages."""

    scan_node_limit: int = 2_000
    validation_node_limit: int = 50_000
    scan_minimum_loss_cp: int = 150
    validation_minimum_loss_cp: int = 200
    max_candidates: int = 100
    hash_mebibytes: int = 16
    timeout_seconds: float = 30.0

    def __post_init__(self) -> None:
        for value, name in (
            (self.scan_node_limit, "scan_node_limit"),
            (self.validation_node_limit, "validation_node_limit"),
        ):
            _require_integer_range(value, name, 1_000, 1_000_000)
        if self.validation_node_limit <= self.scan_node_limit:
            raise DomainValidationError(
                "validation_node_limit must be greater than scan_node_limit"
            )
        for value, name in (
            (self.scan_minimum_loss_cp, "scan_minimum_loss_cp"),
            (self.validation_minimum_loss_cp, "validation_minimum_loss_cp"),
        ):
            _require_integer_range(value, name, 1, 10_000)
        _require_integer_range(self.max_candidates, "max_candidates", 1, 1_000)
        _require_integer_range(self.hash_mebibytes, "hash_mebibytes", 1, 1_024)
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(self.timeout_seconds)
            or not 2.0 <= self.timeout_seconds <= 120.0
        ):
            raise DomainValidationError("timeout_seconds must be between 2 and 120")


@dataclass(frozen=True, slots=True)
class TacticalStageEvidence:
    """One stage's comparison of the best line with the recorded move."""

    run_id: str
    pre_score_kind: str
    pre_centipawns_for_mover: int | None
    pre_mate_for_mover: int | None
    post_score_kind: str
    post_centipawns_for_mover: int | None
    post_mate_for_mover: int | None
    centipawn_loss: int | None
    mate_transition: bool
    ordering_loss: int
    best_move_uci: str
    pv_uci: str
    pre_depth: int
    post_depth: int
    pre_nodes: int
    post_nodes: int

    def __post_init__(self) -> None:
        if not isinstance(self.mate_transition, bool):
            raise DomainValidationError("mate_transition must be boolean")
        for value, name in (
            (self.ordering_loss, "ordering_loss"),
            (self.pre_depth, "pre_depth"),
            (self.post_depth, "post_depth"),
            (self.pre_nodes, "pre_nodes"),
            (self.post_nodes, "post_nodes"),
        ):
            _require_integer_range(
                value,
                name,
                0 if name == "ordering_loss" else 1,
                10**18,
            )
        for value, name in (
            (self.pre_centipawns_for_mover, "pre_centipawns_for_mover"),
            (self.pre_mate_for_mover, "pre_mate_for_mover"),
            (self.post_centipawns_for_mover, "post_centipawns_for_mover"),
            (self.post_mate_for_mover, "post_mate_for_mover"),
            (self.centipawn_loss, "centipawn_loss"),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int)
            ):
                raise DomainValidationError(f"{name} must be an integer or null")
        if self.centipawn_loss is not None and self.centipawn_loss < 0:
            raise DomainValidationError("centipawn_loss cannot be negative")


@dataclass(frozen=True, slots=True)
class TacticalCandidate:
    """A shallow candidate and the deeper engine assessment of that position."""

    candidate_id: str
    match_id: str
    ply: int
    side_to_move: str
    pre_move_fen: str
    played_move_uci: str
    cheap: TacticalStageEvidence
    deep: TacticalStageEvidence
    status: str
    reason_code: str

    def __post_init__(self) -> None:
        _require_integer_range(self.ply, "ply", 1, 700)
        if self.side_to_move not in {"white", "black"}:
            raise DomainValidationError("tactical candidate side_to_move is invalid")
        if self.status not in {"validated", "rejected"}:
            raise DomainValidationError("tactical candidate status is invalid")


@dataclass(frozen=True, slots=True)
class TacticalExtraction:
    """Complete bounded output of the shallow scan and selective deep pass."""

    config: TacticalExtractionConfig
    games: tuple[UciGame, ...]
    cheap_engine: EngineIdentity
    deep_engine: EngineIdentity | None
    cheap_run_id: str
    deep_run_id: str | None
    shallow_shortlist_count: int
    candidates: tuple[TacticalCandidate, ...]

    def __post_init__(self) -> None:
        _require_integer_range(
            self.shallow_shortlist_count,
            "shallow_shortlist_count",
            0,
            1_000,
        )
        if not self.games or len({game.match_id for game in self.games}) != len(self.games):
            raise DomainValidationError("tactical extraction games must be non-empty and unique")
        if self.shallow_shortlist_count != len(self.candidates):
            raise DomainValidationError("tactical shortlist count does not match candidates")
        if self.candidates:
            if self.deep_engine is None or self.deep_run_id is None:
                raise DomainValidationError("tactical candidates require a deep engine run")
            if self.deep_engine != self.cheap_engine:
                raise DomainValidationError(
                    "scan and validation must use the same engine identity"
                )
        elif self.deep_engine is not None or self.deep_run_id is not None:
            raise DomainValidationError("empty tactical shortlist cannot claim a deep run")
        game_ids = {game.match_id for game in self.games}
        if any(candidate.match_id not in game_ids for candidate in self.candidates):
            raise DomainValidationError("tactical candidate references an unknown game")
        if any(
            candidate.cheap.run_id != self.cheap_run_id
            or candidate.deep.run_id != self.deep_run_id
            for candidate in self.candidates
        ):
            raise DomainValidationError("tactical candidate run identities are inconsistent")

    @property
    def validated_candidates(self) -> tuple[TacticalCandidate, ...]:
        return tuple(item for item in self.candidates if item.status == "validated")

    def run_id_for(self, *, source_id: str, source_content_sha256: str) -> str:
        source_id = require_nonempty(source_id, "source_id")
        if len(source_content_sha256) != 64 or any(
            character not in "0123456789abcdef" for character in source_content_sha256
        ):
            raise DomainValidationError("source_content_sha256 must be lowercase SHA-256")
        return semantic_id(
            "tactical-extraction-run-v1",
            {
                "cheap_run_id": self.cheap_run_id,
                "deep_run_id": self.deep_run_id,
                "extractor_version": TACTICAL_EXTRACTOR_VERSION,
                "policy": {
                    "hash_mebibytes": self.config.hash_mebibytes,
                    "max_candidates": self.config.max_candidates,
                    "scan_minimum_loss_cp": self.config.scan_minimum_loss_cp,
                    "scan_node_limit": self.config.scan_node_limit,
                    "timeout_seconds": self.config.timeout_seconds,
                    "validation_minimum_loss_cp": (
                        self.config.validation_minimum_loss_cp
                    ),
                    "validation_node_limit": self.config.validation_node_limit,
                },
                "source_content_sha256": source_content_sha256,
                "source_id": source_id,
            },
        )


@dataclass(frozen=True, slots=True)
class _ShortlistedCandidate:
    candidate_id: str
    game: UciGame
    ply: int
    before: PositionEvaluation
    after: PositionEvaluation
    played_move_uci: str
    cheap: TacticalStageEvidence


def _engine_contract(engine: EngineIdentity) -> dict[str, str]:
    return {
        "author": engine.author,
        "binary_sha256": engine.binary_sha256,
        "name": engine.name,
        "resolved_path": engine.resolved_path,
    }


def _games_contract(games: Sequence[UciGame]) -> list[dict[str, object]]:
    return [
        {
            "black_competitor_id": game.black_competitor_id,
            "match_id": game.match_id,
            "moves": list(game.moves),
            "white_competitor_id": game.white_competitor_id,
        }
        for game in games
    ]


def _stage_run_id(
    *,
    stage: str,
    engine: EngineIdentity,
    node_limit: int,
    hash_mebibytes: int,
    timeout_seconds: float,
    games: Sequence[UciGame],
    candidate_ids: Sequence[str] = (),
) -> str:
    if stage == "scan":
        prefix = TACTICAL_SCAN_RUN_VERSION
    elif stage == "validation":
        prefix = TACTICAL_VALIDATION_RUN_VERSION
    else:
        raise DomainValidationError("tactical engine stage is invalid")
    return semantic_id(
        prefix,
        {
            "candidate_ids": list(candidate_ids),
            "engine": _engine_contract(engine),
            "extractor_version": TACTICAL_EXTRACTOR_VERSION,
            "stockfish_adapter_version": STOCKFISH_ADAPTER_VERSION,
            "clear_hash_each_position": True,
            "games": _games_contract(games),
            "hash_mebibytes": hash_mebibytes,
            "max_engine_output_bytes": MAX_ENGINE_OUTPUT_BYTES,
            "node_limit": node_limit,
            "threads": 1,
            "timeout_seconds": timeout_seconds,
            "uci_show_wdl": True,
        },
    )


def _mover_values(
    position: PositionEvaluation, mover: str
) -> tuple[int | None, int | None, int]:
    multiplier = 1 if mover == "white" else -1
    centipawns = (
        position.centipawns_white * multiplier
        if position.centipawns_white is not None
        else None
    )
    mate = position.mate_for_white * multiplier if position.mate_for_white is not None else None
    return centipawns, mate, position.numeric_white * multiplier


def _stage_evidence(
    *,
    run_id: str,
    mover: str,
    before: PositionEvaluation,
    after: PositionEvaluation,
) -> TacticalStageEvidence:
    before_cp, before_mate, before_numeric = _mover_values(before, mover)
    after_cp, after_mate, after_numeric = _mover_values(after, mover)
    mate_transition = before.score_kind == "mate" or after.score_kind == "mate"
    centipawn_loss = (
        None
        if mate_transition
        else max(0, (before_cp or 0) - (after_cp or 0))
    )
    return TacticalStageEvidence(
        run_id=run_id,
        pre_score_kind=before.score_kind,
        pre_centipawns_for_mover=before_cp,
        pre_mate_for_mover=before_mate,
        post_score_kind=after.score_kind,
        post_centipawns_for_mover=after_cp,
        post_mate_for_mover=after_mate,
        centipawn_loss=centipawn_loss,
        mate_transition=mate_transition,
        # Mate scores are mapped only to a deterministic ordering value.  This
        # is deliberately not labelled or persisted as centipawns.
        ordering_loss=max(0, before_numeric - after_numeric),
        best_move_uci=before.best_move_uci,
        pv_uci=before.pv_uci,
        pre_depth=before.depth,
        post_depth=after.depth,
        pre_nodes=before.nodes,
        post_nodes=after.nodes,
    )


def _positions_by_game(
    games: Sequence[UciGame], positions: Iterable[PositionEvaluation]
) -> dict[tuple[str, int], PositionEvaluation]:
    game_lengths = {game.match_id: len(game.moves) for game in games}
    indexed: dict[tuple[str, int], PositionEvaluation] = {}
    for position in positions:
        try:
            game_length = game_lengths[position.match_id]
        except KeyError as exc:
            raise DomainValidationError("engine position references an unknown game") from exc
        if not 0 <= position.position_index < game_length:
            raise DomainValidationError("engine position index is outside its game")
        key = (position.match_id, position.position_index)
        if key in indexed:
            raise DomainValidationError("engine position evidence is duplicated")
        indexed[key] = position
    return indexed


def shortlist_tactical_candidates(
    games: Sequence[UciGame],
    cheap_positions: Iterable[PositionEvaluation],
    *,
    cheap_run_id: str,
    minimum_loss_cp: int,
    max_candidates: int,
) -> tuple[_ShortlistedCandidate, ...]:
    """Pure deterministic stage-one selection over normalized games."""

    _require_integer_range(minimum_loss_cp, "minimum_loss_cp", 1, 10_000)
    _require_integer_range(max_candidates, "max_candidates", 1, 1_000)

    positions = _positions_by_game(games, cheap_positions)
    candidates: list[_ShortlistedCandidate] = []
    for game in games:
        expected = tuple(
            positions.get((game.match_id, index)) for index in range(len(game.moves))
        )
        if any(position is None for position in expected):
            raise DomainValidationError(
                "shallow scan requires one evaluation before every recorded move"
            )
        aligned = tuple(position for position in expected if position is not None)
        features, _ = derive_game_features(game, aligned)
        for feature in features:
            before = aligned[feature.ply - 1]
            after = aligned[feature.ply]
            if feature.played_move_uci == before.best_move_uci:
                continue
            stage = _stage_evidence(
                run_id=cheap_run_id,
                mover=feature.mover,
                before=before,
                after=after,
            )
            qualifies = (
                stage.centipawn_loss is not None
                and stage.centipawn_loss >= minimum_loss_cp
            ) or (stage.mate_transition and stage.ordering_loss > 0)
            if not qualifies:
                continue
            candidate_id = semantic_id(
                TACTICAL_CANDIDATE_VERSION,
                {
                    "match_id": game.match_id,
                    "played_move_uci": feature.played_move_uci,
                    "ply": feature.ply,
                    "pre_move_fen": before.fen,
                },
            )
            candidates.append(
                _ShortlistedCandidate(
                    candidate_id=candidate_id,
                    game=game,
                    ply=feature.ply,
                    before=before,
                    after=after,
                    played_move_uci=feature.played_move_uci,
                    cheap=stage,
                )
            )
    candidates.sort(
        key=lambda item: (
            -int(item.cheap.mate_transition),
            -item.cheap.ordering_loss,
            item.candidate_id,
        )
    )
    return tuple(candidates[:max_candidates])


def validate_tactical_candidates(
    shortlisted: Sequence[_ShortlistedCandidate],
    deep_positions: Iterable[PositionEvaluation],
    *,
    deep_run_id: str,
    minimum_loss_cp: int,
) -> tuple[TacticalCandidate, ...]:
    """Pure deterministic stage-two validation over shortlisted positions."""

    _require_integer_range(minimum_loss_cp, "minimum_loss_cp", 1, 10_000)

    games_by_id = {item.game.match_id: item.game for item in shortlisted}
    positions = _positions_by_game(tuple(games_by_id.values()), deep_positions)
    candidates: list[TacticalCandidate] = []
    for item in shortlisted:
        before_key = (item.game.match_id, item.ply - 1)
        after_key = (item.game.match_id, item.ply)
        try:
            before = positions[before_key]
            after = positions[after_key]
        except KeyError as exc:
            raise DomainValidationError(
                "deep validation omitted a shortlisted position"
            ) from exc
        if before.fen != item.before.fen or after.fen != item.after.fen:
            raise StockfishProtocolError(
                "deep validation returned a different position for the same move prefix"
            )
        mover = "white" if item.ply % 2 == 1 else "black"
        deep = _stage_evidence(
            run_id=deep_run_id,
            mover=mover,
            before=before,
            after=after,
        )
        if item.played_move_uci == deep.best_move_uci:
            status = "rejected"
            reason = "deep_best_move_matches_played"
        elif deep.mate_transition and deep.ordering_loss > 0:
            status = "validated"
            reason = "deep_mate_loss_confirmed"
        elif (
            deep.centipawn_loss is not None
            and deep.centipawn_loss >= minimum_loss_cp
        ):
            status = "validated"
            reason = "deep_centipawn_loss_threshold_met"
        else:
            status = "rejected"
            reason = "deep_loss_below_threshold"
        candidates.append(
            TacticalCandidate(
                candidate_id=item.candidate_id,
                match_id=item.game.match_id,
                ply=item.ply,
                side_to_move=mover,
                pre_move_fen=before.fen,
                played_move_uci=item.played_move_uci,
                cheap=item.cheap,
                deep=deep,
                status=status,
                reason_code=reason,
            )
        )
    return tuple(candidates)


def extract_tactical_candidates(
    games: Iterable[UciGame],
    *,
    engine_path: Path,
    config: TacticalExtractionConfig | None = None,
) -> TacticalExtraction:
    """Run a cheap all-position scan followed by selective deep validation."""

    fixed_config = config or TacticalExtractionConfig()
    ordered = tuple(games)
    if not ordered:
        raise DomainValidationError("tactical extraction requires at least one game")
    if len({game.match_id for game in ordered}) != len(ordered):
        raise DomainValidationError("tactical extraction game IDs must be unique")
    if sum(len(game.moves) for game in ordered) > MAX_ANALYSIS_POSITIONS:
        raise DomainValidationError(
            f"tactical scan exceeds the {MAX_ANALYSIS_POSITIONS}-position limit"
        )

    scan_config = StockfishConfig(
        engine_path=engine_path,
        node_limit=fixed_config.scan_node_limit,
        hash_mebibytes=fixed_config.hash_mebibytes,
        timeout_seconds=fixed_config.timeout_seconds,
    )
    with StockfishRunner(scan_config) as runner:
        cheap_analysis: StockfishAnalysis = runner.analyse(ordered)
    cheap_run_id = _stage_run_id(
        stage="scan",
        engine=cheap_analysis.engine,
        node_limit=fixed_config.scan_node_limit,
        hash_mebibytes=fixed_config.hash_mebibytes,
        timeout_seconds=fixed_config.timeout_seconds,
        games=ordered,
    )
    shortlisted = shortlist_tactical_candidates(
        ordered,
        cheap_analysis.positions,
        cheap_run_id=cheap_run_id,
        minimum_loss_cp=fixed_config.scan_minimum_loss_cp,
        max_candidates=fixed_config.max_candidates,
    )
    if not shortlisted:
        return TacticalExtraction(
            config=fixed_config,
            games=ordered,
            cheap_engine=cheap_analysis.engine,
            deep_engine=None,
            cheap_run_id=cheap_run_id,
            deep_run_id=None,
            shallow_shortlist_count=0,
            candidates=(),
        )

    candidate_ids = tuple(item.candidate_id for item in shortlisted)
    validation_config = StockfishConfig(
        engine_path=engine_path,
        node_limit=fixed_config.validation_node_limit,
        hash_mebibytes=fixed_config.hash_mebibytes,
        timeout_seconds=fixed_config.timeout_seconds,
    )
    selections: dict[str, set[int]] = {}
    selected_games: dict[str, UciGame] = {}
    for item in shortlisted:
        selected_games[item.game.match_id] = item.game
        selections.setdefault(item.game.match_id, set()).update(
            (item.ply - 1, item.ply)
        )
    ordered_selected_games = tuple(
        game for game in ordered if game.match_id in selected_games
    )
    with StockfishRunner(validation_config) as runner:
        deep_positions = runner.analyse_positions(ordered_selected_games, selections)
        deep_engine = runner.identity
    if deep_engine != cheap_analysis.engine:
        raise StockfishProtocolError("engine identity changed between scan and validation")
    deep_run_id = _stage_run_id(
        stage="validation",
        engine=deep_engine,
        node_limit=fixed_config.validation_node_limit,
        hash_mebibytes=fixed_config.hash_mebibytes,
        timeout_seconds=fixed_config.timeout_seconds,
        games=ordered_selected_games,
        candidate_ids=candidate_ids,
    )
    candidates = validate_tactical_candidates(
        shortlisted,
        deep_positions,
        deep_run_id=deep_run_id,
        minimum_loss_cp=fixed_config.validation_minimum_loss_cp,
    )
    return TacticalExtraction(
        config=fixed_config,
        games=ordered,
        cheap_engine=cheap_analysis.engine,
        deep_engine=deep_engine,
        cheap_run_id=cheap_run_id,
        deep_run_id=deep_run_id,
        shallow_shortlist_count=len(shortlisted),
        candidates=candidates,
    )
