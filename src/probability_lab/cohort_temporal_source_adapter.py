"""Authenticated, outcome-free temporal evidence for a frozen chess cohort.

The lower temporal boundary deliberately knows only retained PGN bytes.  This
adapter replays a strict cohort manifest and its source stores, authenticates
those PGN observations against the canonical game inventory, and binds the
mechanical/clock observations to stable games, players, chronology, and exact
move-evidence identities.  It does not project game outcomes or engine values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
from typing import Final, Iterator, Mapping

from probability_lab.canonical import (
    _identified_canonical_json_bytes,
    canonical_json,
    semantic_id,
)
from probability_lab.candidate_inventory import (
    MAX_CANDIDATE_ACQUISITIONS,
    MAX_CANDIDATE_GAMES,
    CandidateAcquisition,
    CandidateGameEntry,
    CandidateInventoryBounds,
    GameCandidateInventory,
)
from probability_lab.chesscom import load_validated_chesscom_pgn_read_only
from probability_lab.chesscom_inventory import (
    TrustedChessComMonthBundle,
    read_trusted_chesscom_bundle_inventory,
)
from probability_lab.clock_evidence import MAX_CLOCK_SOURCE_BYTES
from probability_lab.cohort import (
    CohortManifest,
    CohortSource,
    load_cohort_manifest,
)
from probability_lab.cohort_candidate_inventory import (
    CohortCandidateInventoryError,
    _rebuild_cohort_game_candidate_inventory,
)
from probability_lab.domain import DomainValidationError, require_utc, utc_text
from probability_lab.pregame_ratings import MAX_PREGAME_RATING_GAMES
from probability_lab.temporal_decision_evidence import (
    DEFAULT_TEMPORAL_FEATURE_REGISTRY,
    TemporalDecisionEvidenceError,
    TemporalDecisionEvidenceSet,
    TemporalDecisionObservation,
    TemporalGameEvidence,
    build_temporal_decision_evidence_from_pgn,
)


TEMPORAL_SOURCE_ADAPTER_POLICY_VERSION: Final = (
    "chess-temporal-source-adapter-policy-v1"
)
TEMPORAL_LINEAGE_BINDING_VERSION: Final = (
    "chess-temporal-acquisition-lineage-binding-v1"
)
TEMPORAL_BOUND_DECISION_VERSION: Final = "chess-temporal-bound-decision-v1"
TEMPORAL_CANONICAL_GAME_VERSION: Final = "chess-temporal-canonical-game-v1"
TEMPORAL_SOURCE_COVERAGE_VERSION: Final = "chess-temporal-source-coverage-v1"
COHORT_TEMPORAL_SOURCE_ADAPTER_VERSION: Final = (
    "chess-cohort-temporal-source-adapter-v1"
)

MAX_TEMPORAL_ADAPTER_DECISIONS: Final = 1_000_000
MAX_TEMPORAL_ADAPTER_SOURCE_BATCHES: Final = 2_000
MAX_TEMPORAL_ADAPTER_ARTIFACT_BYTES: Final = 32 * 1024 * 1024
MAX_TEMPORAL_ADAPTER_JSON_DEPTH: Final = 32
MAX_TEMPORAL_ADAPTER_INTEGER_DIGITS: Final = 19
MAX_TEXT_BYTES: Final = 1_024
PPM: Final = 1_000_000

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*:[0-9a-f]{64}$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_GAME_ID_RE = re.compile(r"^chesscom-game-v1:[0-9a-f]{64}$")
_URL_RE = re.compile(r"^https://www\.chess\.com/game/(?:live|daily)/[A-Za-z0-9_-]+$")


class CohortTemporalSourceAdapterError(DomainValidationError):
    """The source-bound temporal projection cannot be trusted."""


def _integer(value: object, label: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise CohortTemporalSourceAdapterError(
            f"{label} must be an integer from {minimum} to {maximum}"
        )
    return value


def _optional_integer(
    value: object,
    label: str,
    *,
    minimum: int = 0,
    maximum: int = 7 * 24 * 60 * 60 * 1_000,
) -> int | None:
    if value is None:
        return None
    return _integer(value, label, minimum=minimum, maximum=maximum)


def _text(value: object, label: str, *, maximum: int = MAX_TEXT_BYTES) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or "\x00" in value
        or any(character in "\r\n" for character in value)
        or len(value.encode("utf-8")) > maximum
    ):
        raise CohortTemporalSourceAdapterError(f"{label} is not bounded canonical text")
    return value


def _identifier(value: object, label: str, *, prefix: str | None = None) -> str:
    text = _text(value, label)
    if _ID_RE.fullmatch(text) is None or (
        prefix is not None and not text.startswith(prefix + ":")
    ):
        raise CohortTemporalSourceAdapterError(f"{label} is malformed")
    return text


def _sha(value: object, label: str) -> str:
    text = _text(value, label, maximum=64)
    if _SHA_RE.fullmatch(text) is None:
        raise CohortTemporalSourceAdapterError(f"{label} is malformed")
    return text


def _player(value: object, label: str) -> str:
    text = _text(value, label, maximum=256)
    if text != text.casefold() or any(character.isspace() for character in text):
        raise CohortTemporalSourceAdapterError(f"{label} must be a casefolded player ID")
    return text


def _utc(value: object, label: str) -> datetime:
    if not isinstance(value, datetime):
        raise CohortTemporalSourceAdapterError(f"{label} must be a UTC datetime")
    try:
        require_utc(value, label)
    except DomainValidationError as exc:
        raise CohortTemporalSourceAdapterError(f"{label} must be a UTC datetime") from exc
    return value


def _typed_tuple(
    value: object,
    label: str,
    expected_type: type,
    *,
    minimum: int,
    maximum: int,
) -> tuple:
    if type(value) is not tuple or not minimum <= len(value) <= maximum:
        raise CohortTemporalSourceAdapterError(f"{label} is outside its tuple bound")
    for item in value:
        if type(item) is not expected_type:
            raise CohortTemporalSourceAdapterError(f"{label} contains an untyped item")
        try:
            item.__post_init__()
        except CohortTemporalSourceAdapterError:
            raise
        except (AttributeError, KeyError, TypeError, ValueError):
            raise CohortTemporalSourceAdapterError(
                f"{label} contains a structurally invalid item"
            ) from None
    return value


def _canonical_ids(
    value: object,
    label: str,
    *,
    minimum: int = 1,
    maximum: int = MAX_CANDIDATE_ACQUISITIONS,
) -> tuple[str, ...]:
    if type(value) is not tuple or not minimum <= len(value) <= maximum:
        raise CohortTemporalSourceAdapterError(f"{label} is outside its tuple bound")
    output = tuple(_identifier(item, label) for item in value)
    if output != tuple(sorted(set(output))):
        raise CohortTemporalSourceAdapterError(f"{label} must be canonical and unique")
    return output


def _count_pairs(
    value: object,
    label: str,
    *,
    total: int,
) -> tuple[tuple[str, int], ...]:
    if type(value) is not tuple or not value:
        raise CohortTemporalSourceAdapterError(f"{label} must be a non-empty tuple")
    output: list[tuple[str, int]] = []
    for item in value:
        if type(item) is not tuple or len(item) != 2:
            raise CohortTemporalSourceAdapterError(f"{label} contains a malformed pair")
        output.append(
            (
                _text(item[0], f"{label} key"),
                _integer(item[1], f"{label} count", minimum=0, maximum=total),
            )
        )
    result = tuple(output)
    if result != tuple(sorted(result)) or len({item[0] for item in result}) != len(result):
        raise CohortTemporalSourceAdapterError(f"{label} must be canonical and unique")
    if sum(item[1] for item in result) != total:
        raise CohortTemporalSourceAdapterError(f"{label} does not partition its total")
    return result


@dataclass(frozen=True, slots=True)
class TemporalSourceAdapterPolicy:
    feature_registry_id: str = DEFAULT_TEMPORAL_FEATURE_REGISTRY.registry_id
    maximum_source_batches: int = MAX_TEMPORAL_ADAPTER_SOURCE_BATCHES
    maximum_acquisition_lineages: int = 400
    maximum_games: int = 400
    maximum_decisions: int = MAX_TEMPORAL_ADAPTER_DECISIONS
    maximum_source_bytes_per_batch: int = MAX_CLOCK_SOURCE_BYTES
    maximum_artifact_bytes: int = MAX_TEMPORAL_ADAPTER_ARTIFACT_BYTES
    stable_game_rule: str = "authenticated-canonical-chesscom-url-v1"
    lineage_rule: str = "retain-every-manifest-acquisition-lineage-v1"
    duplicate_rule: str = "exact-outcome-free-temporal-projection-or-error-v1"
    decision_join_rule: str = "source-game-ply-color-played-uci-v1"
    availability_rule: str = "distinct-event-retrieval-bundle-and-derived-clocks-v1"
    label_rule: str = "outcome-and-engine-values-forbidden-v1"
    identity_rule: str = "exact-chesscom-handle-no-real-person-inference-v1"
    publication_rule: str = "compact-manifest-commits-to-paged-decisions-v1"
    contract_version: str = TEMPORAL_SOURCE_ADAPTER_POLICY_VERSION

    def __post_init__(self) -> None:
        _identifier(
            self.feature_registry_id,
            "temporal adapter feature registry ID",
            prefix="chess-temporal-feature-registry-v1",
        )
        if self.feature_registry_id != DEFAULT_TEMPORAL_FEATURE_REGISTRY.registry_id:
            raise CohortTemporalSourceAdapterError(
                "temporal adapter requires the exact v1 feature registry"
            )
        for name, maximum in (
            ("maximum_source_batches", MAX_TEMPORAL_ADAPTER_SOURCE_BATCHES),
            ("maximum_acquisition_lineages", MAX_CANDIDATE_ACQUISITIONS),
            ("maximum_games", MAX_PREGAME_RATING_GAMES),
            ("maximum_decisions", MAX_TEMPORAL_ADAPTER_DECISIONS),
            ("maximum_source_bytes_per_batch", MAX_CLOCK_SOURCE_BYTES),
            ("maximum_artifact_bytes", MAX_TEMPORAL_ADAPTER_ARTIFACT_BYTES),
        ):
            _integer(getattr(self, name), name, minimum=1, maximum=maximum)
        fixed = {
            "stable_game_rule": "authenticated-canonical-chesscom-url-v1",
            "lineage_rule": "retain-every-manifest-acquisition-lineage-v1",
            "duplicate_rule": "exact-outcome-free-temporal-projection-or-error-v1",
            "decision_join_rule": "source-game-ply-color-played-uci-v1",
            "availability_rule": "distinct-event-retrieval-bundle-and-derived-clocks-v1",
            "label_rule": "outcome-and-engine-values-forbidden-v1",
            "identity_rule": "exact-chesscom-handle-no-real-person-inference-v1",
            "publication_rule": "compact-manifest-commits-to-paged-decisions-v1",
        }
        for name, expected in fixed.items():
            if getattr(self, name) != expected:
                raise CohortTemporalSourceAdapterError(f"{name} is unsupported")
        if self.contract_version != TEMPORAL_SOURCE_ADAPTER_POLICY_VERSION:
            raise CohortTemporalSourceAdapterError("temporal adapter policy is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    def _validated_content_mapping(self) -> dict[str, object]:
        try:
            self.__post_init__()
            return self._content_mapping()
        except CohortTemporalSourceAdapterError:
            raise
        except (AttributeError, KeyError, TypeError, ValueError):
            raise CohortTemporalSourceAdapterError(
                "temporal adapter policy object is structurally invalid"
            ) from None

    @property
    def policy_id(self) -> str:
        return semantic_id(
            TEMPORAL_SOURCE_ADAPTER_POLICY_VERSION,
            self._validated_content_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        content = self._validated_content_mapping()
        return {
            "policy_id": semantic_id(TEMPORAL_SOURCE_ADAPTER_POLICY_VERSION, content),
            **content,
        }


DEFAULT_TEMPORAL_SOURCE_ADAPTER_POLICY = TemporalSourceAdapterPolicy()


@dataclass(frozen=True, slots=True)
class TemporalAcquisitionLineageBinding:
    manifest_id: str
    candidate_acquisition_lineage_id: str
    cohort_player_id: str
    source_year: int
    source_month: int
    source_game_id: str
    source_bundle_id: str
    json_acquisition_id: str
    pgn_acquisition_id: str
    json_content_sha256: str
    pgn_content_sha256: str
    json_parser_version: str
    pgn_parser_version: str
    source_game_fingerprint: str
    temporal_source_game_id: str
    temporal_game_evidence_id: str
    move_evidence_id: str
    event_start_utc: datetime
    game_end_utc: datetime
    json_retrieved_at_utc: datetime
    pgn_retrieved_at_utc: datetime
    bundle_recorded_at_utc: datetime
    source_temporal_available_at_utc: datetime
    authenticated_temporal_available_at_utc: datetime
    move_evidence_available_at_utc: datetime
    contract_version: str = TEMPORAL_LINEAGE_BINDING_VERSION

    def __post_init__(self) -> None:
        _identifier(self.manifest_id, "lineage manifest ID", prefix="chess-cohort-manifest-v1")
        _identifier(
            self.candidate_acquisition_lineage_id,
            "candidate acquisition lineage ID",
            prefix="candidate-acquisition-lineage-v1",
        )
        _player(self.cohort_player_id, "cohort player ID")
        _integer(self.source_year, "lineage source year", minimum=2007, maximum=9999)
        _integer(self.source_month, "lineage source month", minimum=1, maximum=12)
        if _GAME_ID_RE.fullmatch(_text(self.source_game_id, "stable source game ID")) is None:
            raise CohortTemporalSourceAdapterError("stable source game ID is malformed")
        for value, label, prefix in (
            (self.source_bundle_id, "source bundle ID", "chesscom-month-bundle-v2"),
            (self.json_acquisition_id, "JSON acquisition ID", "source-observation-v2"),
            (self.pgn_acquisition_id, "PGN acquisition ID", "source-observation-v2"),
            (
                self.temporal_game_evidence_id,
                "temporal game evidence ID",
                "chess-temporal-game-evidence-v1",
            ),
            (self.move_evidence_id, "move evidence ID", "move-game-evidence-v1"),
        ):
            _identifier(value, label, prefix=prefix)
        if self.json_acquisition_id == self.pgn_acquisition_id:
            raise CohortTemporalSourceAdapterError("source acquisition identities must differ")
        _sha(self.json_content_sha256, "JSON content SHA-256")
        _sha(self.pgn_content_sha256, "PGN content SHA-256")
        _sha(self.source_game_fingerprint, "source game fingerprint")
        _text(self.json_parser_version, "JSON parser version")
        _text(self.pgn_parser_version, "PGN parser version")
        _text(self.temporal_source_game_id, "temporal source game ID")
        for name in (
            "event_start_utc",
            "game_end_utc",
            "json_retrieved_at_utc",
            "pgn_retrieved_at_utc",
            "bundle_recorded_at_utc",
            "source_temporal_available_at_utc",
            "authenticated_temporal_available_at_utc",
            "move_evidence_available_at_utc",
        ):
            _utc(getattr(self, name), name)
        source_available = max(
            self.game_end_utc,
            self.json_retrieved_at_utc,
            self.pgn_retrieved_at_utc,
        )
        authenticated_available = max(source_available, self.bundle_recorded_at_utc)
        if not self.event_start_utc < self.game_end_utc:
            raise CohortTemporalSourceAdapterError("lineage event chronology is invalid")
        if self.source_temporal_available_at_utc != source_available:
            raise CohortTemporalSourceAdapterError("lineage source availability is not exact")
        if self.authenticated_temporal_available_at_utc != authenticated_available:
            raise CohortTemporalSourceAdapterError(
                "lineage authenticated availability is not exact"
            )
        if self.move_evidence_available_at_utc < source_available:
            raise CohortTemporalSourceAdapterError(
                "lineage move evidence predates complete source availability"
            )
        if self.contract_version != TEMPORAL_LINEAGE_BINDING_VERSION:
            raise CohortTemporalSourceAdapterError("temporal lineage binding is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "authenticated_temporal_available_at_utc": utc_text(
                self.authenticated_temporal_available_at_utc
            ),
            "bundle_recorded_at_utc": utc_text(self.bundle_recorded_at_utc),
            "candidate_acquisition_lineage_id": self.candidate_acquisition_lineage_id,
            "cohort_player_id": self.cohort_player_id,
            "contract_version": self.contract_version,
            "event_start_utc": utc_text(self.event_start_utc),
            "game_end_utc": utc_text(self.game_end_utc),
            "json_acquisition_id": self.json_acquisition_id,
            "json_content_sha256": self.json_content_sha256,
            "json_parser_version": self.json_parser_version,
            "json_retrieved_at_utc": utc_text(self.json_retrieved_at_utc),
            "manifest_id": self.manifest_id,
            "move_evidence_available_at_utc": utc_text(
                self.move_evidence_available_at_utc
            ),
            "move_evidence_id": self.move_evidence_id,
            "pgn_acquisition_id": self.pgn_acquisition_id,
            "pgn_content_sha256": self.pgn_content_sha256,
            "pgn_parser_version": self.pgn_parser_version,
            "pgn_retrieved_at_utc": utc_text(self.pgn_retrieved_at_utc),
            "source_bundle_id": self.source_bundle_id,
            "source_game_fingerprint": self.source_game_fingerprint,
            "source_game_id": self.source_game_id,
            "source_month": self.source_month,
            "source_temporal_available_at_utc": utc_text(
                self.source_temporal_available_at_utc
            ),
            "source_year": self.source_year,
            "temporal_game_evidence_id": self.temporal_game_evidence_id,
            "temporal_source_game_id": self.temporal_source_game_id,
        }

    @property
    def _binding_id(self) -> str:
        self.__post_init__()
        return semantic_id(TEMPORAL_LINEAGE_BINDING_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"binding_id": self._binding_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class TemporalBoundDecision:
    source_game_id: str
    ply: int
    move_number: int
    player_color: str
    player_id: str
    opponent_id: str
    played_move_uci: str
    played_move_san: str
    decision_replay_state_id: str
    position_phase: str
    position_phase_rule: str
    legal_move_count: int
    forcedness_status: str
    decision_start_clock_ms: int | None
    clock_remaining_after_move_ms: int | None
    clock_resolution_ms: int | None
    elapsed_move_ms: int | None
    elapsed_status: str
    explicit_elapsed_resolution_ms: int | None
    previous_clock_source: str
    increment_ms: int
    stage_addition_ms: int
    clock_consistency: str
    lineage_move_evidence_bindings: tuple[tuple[str, str], ...]
    availability_status: str = "bound-by-authenticated-lineages"
    move_evidence_status: str = "identity-bound-values-not-projected"
    clock_semantics: str = "server-accounted-not-cognitive-time"
    contract_version: str = TEMPORAL_BOUND_DECISION_VERSION

    def __post_init__(self) -> None:
        if _GAME_ID_RE.fullmatch(_text(self.source_game_id, "decision source game ID")) is None:
            raise CohortTemporalSourceAdapterError("decision source game ID is malformed")
        _integer(self.ply, "decision ply", minimum=1, maximum=700)
        _integer(self.move_number, "decision move number", minimum=1, maximum=350)
        if self.move_number != (self.ply + 1) // 2:
            raise CohortTemporalSourceAdapterError("decision move number disagrees with ply")
        expected_color = "white" if self.ply % 2 else "black"
        if self.player_color != expected_color:
            raise CohortTemporalSourceAdapterError("decision color disagrees with ply")
        _player(self.player_id, "decision player ID")
        _player(self.opponent_id, "decision opponent ID")
        if self.player_id == self.opponent_id:
            raise CohortTemporalSourceAdapterError("decision participants must differ")
        _text(self.played_move_uci, "decision played UCI")
        _text(self.played_move_san, "decision played SAN")
        _identifier(
            self.decision_replay_state_id,
            "decision replay state ID",
            prefix="standard-replay-state-v1",
        )
        if self.position_phase not in {"opening", "middlegame", "endgame"}:
            raise CohortTemporalSourceAdapterError("decision phase is unsupported")
        _text(self.position_phase_rule, "decision phase rule")
        _integer(self.legal_move_count, "decision legal move count", minimum=1, maximum=218)
        expected_forcedness = (
            "forced-single-legal-move" if self.legal_move_count == 1 else "nonforced"
        )
        if self.forcedness_status != expected_forcedness:
            raise CohortTemporalSourceAdapterError("decision forcedness is not mechanical")
        for name in (
            "decision_start_clock_ms",
            "clock_remaining_after_move_ms",
            "clock_resolution_ms",
            "elapsed_move_ms",
            "explicit_elapsed_resolution_ms",
        ):
            _optional_integer(getattr(self, name), name)
        _text(self.elapsed_status, "decision elapsed status")
        _text(self.previous_clock_source, "decision previous clock source")
        _integer(self.increment_ms, "decision increment", minimum=0, maximum=604_800_000)
        _integer(self.stage_addition_ms, "decision stage addition", minimum=0, maximum=604_800_000)
        _text(self.clock_consistency, "decision clock consistency")
        if type(self.lineage_move_evidence_bindings) is not tuple or not (
            1 <= len(self.lineage_move_evidence_bindings) <= MAX_CANDIDATE_ACQUISITIONS
        ):
            raise CohortTemporalSourceAdapterError(
                "decision lineage/move bindings are outside their tuple bound"
            )
        checked_bindings: list[tuple[str, str]] = []
        for item in self.lineage_move_evidence_bindings:
            if type(item) is not tuple or len(item) != 2:
                raise CohortTemporalSourceAdapterError(
                    "decision lineage/move binding is malformed"
                )
            checked_bindings.append(
                (
                    _identifier(
                        item[0],
                        "decision lineage binding ID",
                        prefix=TEMPORAL_LINEAGE_BINDING_VERSION,
                    ),
                    _identifier(
                        item[1],
                        "decision move evidence ID",
                        prefix="move-game-evidence-v1",
                    ),
                )
            )
        bindings = tuple(checked_bindings)
        if bindings != tuple(sorted(bindings)) or len(
            {item[0] for item in bindings}
        ) != len(bindings):
            raise CohortTemporalSourceAdapterError(
                "decision lineage/move bindings are not canonical and unique"
            )
        if self.availability_status != "bound-by-authenticated-lineages":
            raise CohortTemporalSourceAdapterError("decision availability status is unsupported")
        if self.move_evidence_status != "identity-bound-values-not-projected":
            raise CohortTemporalSourceAdapterError("decision move evidence status is unsupported")
        if self.clock_semantics != "server-accounted-not-cognitive-time":
            raise CohortTemporalSourceAdapterError("decision clock semantics are unsupported")
        if self.contract_version != TEMPORAL_BOUND_DECISION_VERSION:
            raise CohortTemporalSourceAdapterError("bound decision version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "availability_status": self.availability_status,
            "clock_consistency": self.clock_consistency,
            "clock_remaining_after_move_ms": self.clock_remaining_after_move_ms,
            "clock_resolution_ms": self.clock_resolution_ms,
            "clock_semantics": self.clock_semantics,
            "contract_version": self.contract_version,
            "decision_replay_state_id": self.decision_replay_state_id,
            "decision_start_clock_ms": self.decision_start_clock_ms,
            "elapsed_move_ms": self.elapsed_move_ms,
            "elapsed_status": self.elapsed_status,
            "explicit_elapsed_resolution_ms": self.explicit_elapsed_resolution_ms,
            "forcedness_status": self.forcedness_status,
            "increment_ms": self.increment_ms,
            "legal_move_count": self.legal_move_count,
            "lineage_move_evidence_bindings": [
                {
                    "lineage_binding_id": lineage_id,
                    "move_evidence_id": move_evidence_id,
                }
                for lineage_id, move_evidence_id in self.lineage_move_evidence_bindings
            ],
            "move_evidence_status": self.move_evidence_status,
            "move_number": self.move_number,
            "opponent_id": self.opponent_id,
            "played_move_san": self.played_move_san,
            "played_move_uci": self.played_move_uci,
            "player_color": self.player_color,
            "player_id": self.player_id,
            "ply": self.ply,
            "position_phase": self.position_phase,
            "position_phase_rule": self.position_phase_rule,
            "previous_clock_source": self.previous_clock_source,
            "source_game_id": self.source_game_id,
            "stage_addition_ms": self.stage_addition_ms,
        }

    @property
    def _decision_id(self) -> str:
        self.__post_init__()
        return semantic_id(TEMPORAL_BOUND_DECISION_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"decision_id": self._decision_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class TemporalCanonicalGameBinding:
    source_game_id: str
    canonical_game_url: str
    event_start_utc: datetime
    game_end_utc: datetime
    start_time_source: str
    white_player_id: str
    black_player_id: str
    rules: str
    time_class: str
    time_control: str
    normalized_control_id: str
    lineages: tuple[TemporalAcquisitionLineageBinding, ...]
    decisions: tuple[TemporalBoundDecision, ...] = field(repr=False)
    contract_version: str = TEMPORAL_CANONICAL_GAME_VERSION

    def __post_init__(self) -> None:
        if _GAME_ID_RE.fullmatch(_text(self.source_game_id, "game source ID")) is None:
            raise CohortTemporalSourceAdapterError("game source ID is malformed")
        if semantic_id(
            "chesscom-game-v1",
            {"canonical_game_url": self.canonical_game_url},
        ) != self.source_game_id:
            raise CohortTemporalSourceAdapterError("game URL and stable identity disagree")
        if _URL_RE.fullmatch(_text(self.canonical_game_url, "canonical game URL")) is None:
            raise CohortTemporalSourceAdapterError("canonical game URL is unsupported")
        _utc(self.event_start_utc, "game start")
        _utc(self.game_end_utc, "game end")
        if not self.event_start_utc < self.game_end_utc:
            raise CohortTemporalSourceAdapterError("game chronology is invalid")
        _text(self.start_time_source, "game start-time source")
        _player(self.white_player_id, "White player ID")
        _player(self.black_player_id, "Black player ID")
        if self.white_player_id == self.black_player_id:
            raise CohortTemporalSourceAdapterError("game participants must differ")
        for name in ("rules", "time_class", "time_control"):
            _text(getattr(self, name), f"game {name}")
        if self.rules != "chess":
            raise CohortTemporalSourceAdapterError("adapter requires standard chess")
        _identifier(self.normalized_control_id, "normalized control ID")
        lineages = _typed_tuple(
            self.lineages,
            "game lineages",
            TemporalAcquisitionLineageBinding,
            minimum=1,
            maximum=MAX_CANDIDATE_ACQUISITIONS,
        )
        if lineages != tuple(sorted(lineages, key=lambda item: item._binding_id)):
            raise CohortTemporalSourceAdapterError("game lineages are not canonical")
        if len({item._binding_id for item in lineages}) != len(lineages):
            raise CohortTemporalSourceAdapterError("game repeats a lineage binding")
        if any(
            item.source_game_id != self.source_game_id
            or item.event_start_utc != self.event_start_utc
            or item.game_end_utc != self.game_end_utc
            for item in lineages
        ):
            raise CohortTemporalSourceAdapterError("game lineage binds another game")
        decisions = _typed_tuple(
            self.decisions,
            "game decisions",
            TemporalBoundDecision,
            minimum=2,
            maximum=700,
        )
        if tuple(item.ply for item in decisions) != tuple(range(1, len(decisions) + 1)):
            raise CohortTemporalSourceAdapterError("game decisions are not complete and ordered")
        lineage_move_bindings = tuple(
            sorted((item._binding_id, item.move_evidence_id) for item in lineages)
        )
        if any(
            item.source_game_id != self.source_game_id
            or item.lineage_move_evidence_bindings != lineage_move_bindings
            or item.player_id
            != (self.white_player_id if item.player_color == "white" else self.black_player_id)
            or item.opponent_id
            != (self.black_player_id if item.player_color == "white" else self.white_player_id)
            for item in decisions
        ):
            raise CohortTemporalSourceAdapterError("game decisions are not bound to its lineages")
        if self.contract_version != TEMPORAL_CANONICAL_GAME_VERSION:
            raise CohortTemporalSourceAdapterError("canonical temporal game is unsupported")

    @property
    def _decision_projection_sha256(self) -> str:
        self.__post_init__()
        body = canonical_json([item._mapping() for item in self.decisions]).encode("utf-8")
        return hashlib.sha256(body).hexdigest()

    def _content_mapping(self) -> dict[str, object]:
        return {
            "black_player_id": self.black_player_id,
            "canonical_game_url": self.canonical_game_url,
            "contract_version": self.contract_version,
            "decision_count": len(self.decisions),
            "decision_projection_sha256": self._decision_projection_sha256,
            "earliest_authenticated_temporal_available_at_utc": utc_text(
                min(item.authenticated_temporal_available_at_utc for item in self.lineages)
            ),
            "earliest_move_evidence_available_at_utc": utc_text(
                min(item.move_evidence_available_at_utc for item in self.lineages)
            ),
            "earliest_source_temporal_available_at_utc": utc_text(
                min(item.source_temporal_available_at_utc for item in self.lineages)
            ),
            "event_start_utc": utc_text(self.event_start_utc),
            "game_end_utc": utc_text(self.game_end_utc),
            "last_ply": self.decisions[-1].ply,
            "lineage_binding_ids": [item._binding_id for item in self.lineages],
            "normalized_control_id": self.normalized_control_id,
            "rules": self.rules,
            "source_game_id": self.source_game_id,
            "start_time_source": self.start_time_source,
            "time_class": self.time_class,
            "time_control": self.time_control,
            "white_player_id": self.white_player_id,
        }

    @property
    def _game_binding_id(self) -> str:
        self.__post_init__()
        return semantic_id(TEMPORAL_CANONICAL_GAME_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"game_binding_id": self._game_binding_id, **self._content_mapping()}


_COVERAGE_BLOCKERS: Final = tuple(
    sorted(
        {
            "data_sufficiency_not_assessed",
            "dependence_policy_not_frozen",
            "effective_sample_size_not_estimated",
            "player_relative_time_model_not_fitted",
            "sealed_holdout_partition_not_bound",
        }
    )
)


@dataclass(frozen=True, slots=True)
class TemporalSourceAdapterCoverage:
    source_batch_count: int
    acquisition_lineage_count: int
    canonical_game_count: int
    duplicate_lineage_count: int
    player_count: int
    decision_count: int
    complete_clock_triplet_count: int
    elapsed_observed_count: int
    elapsed_missing_count: int
    source_availability_bound_count: int
    move_evidence_identity_bound_count: int
    move_quality_value_projected_count: int
    largest_player_decision_count: int
    largest_player_decision_share_ppm: int
    player_decision_hhi_ppm: int
    forcedness_counts: tuple[tuple[str, int], ...]
    phase_counts: tuple[tuple[str, int], ...]
    color_counts: tuple[tuple[str, int], ...]
    control_game_counts: tuple[tuple[str, int], ...]
    blockers: tuple[str, ...]
    contract_version: str = TEMPORAL_SOURCE_COVERAGE_VERSION

    def __post_init__(self) -> None:
        _integer(
            self.source_batch_count,
            "coverage source batch count",
            minimum=1,
            maximum=MAX_TEMPORAL_ADAPTER_SOURCE_BATCHES,
        )
        _integer(
            self.acquisition_lineage_count,
            "coverage lineage count",
            minimum=1,
            maximum=MAX_CANDIDATE_ACQUISITIONS,
        )
        _integer(
            self.canonical_game_count,
            "coverage game count",
            minimum=1,
            maximum=MAX_CANDIDATE_GAMES,
        )
        if self.canonical_game_count > self.acquisition_lineage_count:
            raise CohortTemporalSourceAdapterError("coverage games exceed lineages")
        expected_duplicates = self.acquisition_lineage_count - self.canonical_game_count
        if self.duplicate_lineage_count != expected_duplicates:
            raise CohortTemporalSourceAdapterError("coverage duplicate count is not exact")
        _integer(
            self.player_count,
            "coverage player count",
            minimum=2,
            maximum=MAX_CANDIDATE_GAMES * 2,
        )
        _integer(
            self.decision_count,
            "coverage decision count",
            minimum=2,
            maximum=MAX_TEMPORAL_ADAPTER_DECISIONS,
        )
        for name in (
            "complete_clock_triplet_count",
            "elapsed_observed_count",
            "elapsed_missing_count",
            "source_availability_bound_count",
            "move_evidence_identity_bound_count",
            "move_quality_value_projected_count",
            "largest_player_decision_count",
        ):
            _integer(getattr(self, name), name, minimum=0, maximum=self.decision_count)
        if self.elapsed_observed_count + self.elapsed_missing_count != self.decision_count:
            raise CohortTemporalSourceAdapterError("coverage elapsed counts do not partition")
        if (
            self.source_availability_bound_count != self.decision_count
            or self.move_evidence_identity_bound_count != self.decision_count
            or self.move_quality_value_projected_count != 0
        ):
            raise CohortTemporalSourceAdapterError("coverage join claims are inconsistent")
        for name in ("largest_player_decision_share_ppm", "player_decision_hhi_ppm"):
            _integer(getattr(self, name), name, minimum=0, maximum=PPM)
        forced = _count_pairs(self.forcedness_counts, "coverage forcedness", total=self.decision_count)
        if tuple(item[0] for item in forced) != ("forced-single-legal-move", "nonforced"):
            raise CohortTemporalSourceAdapterError("coverage forcedness is incomplete")
        phases = _count_pairs(self.phase_counts, "coverage phases", total=self.decision_count)
        if tuple(item[0] for item in phases) != ("endgame", "middlegame", "opening"):
            raise CohortTemporalSourceAdapterError("coverage phases are incomplete")
        colors = _count_pairs(self.color_counts, "coverage colors", total=self.decision_count)
        if tuple(item[0] for item in colors) != ("black", "white"):
            raise CohortTemporalSourceAdapterError("coverage colors are incomplete")
        _count_pairs(
            self.control_game_counts,
            "coverage controls",
            total=self.canonical_game_count,
        )
        if self.blockers != _COVERAGE_BLOCKERS:
            raise CohortTemporalSourceAdapterError("coverage blockers are not canonical")
        if self.contract_version != TEMPORAL_SOURCE_COVERAGE_VERSION:
            raise CohortTemporalSourceAdapterError("temporal source coverage is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            **{
                name: getattr(self, name)
                for name in self.__dataclass_fields__
                if name
                not in {
                    "forcedness_counts",
                    "phase_counts",
                    "color_counts",
                    "control_game_counts",
                }
            },
            "color_counts": [list(item) for item in self.color_counts],
            "control_game_counts": [list(item) for item in self.control_game_counts],
            "forcedness_counts": [list(item) for item in self.forcedness_counts],
            "phase_counts": [list(item) for item in self.phase_counts],
            "raw_decision_count_is_effective_sample_size": False,
            "readiness_status": "authenticated-descriptive-evidence-only",
        }

    @property
    def _coverage_id(self) -> str:
        self.__post_init__()
        return semantic_id(TEMPORAL_SOURCE_COVERAGE_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"coverage_id": self._coverage_id, **self._content_mapping()}


def _coverage(
    games: tuple[TemporalCanonicalGameBinding, ...],
    *,
    source_batch_count: int,
) -> TemporalSourceAdapterCoverage:
    decisions = tuple(item for game in games for item in game.decisions)
    lineages = tuple(item for game in games for item in game.lineages)
    players: dict[str, int] = {}
    forced = {"forced-single-legal-move": 0, "nonforced": 0}
    phases = {"endgame": 0, "middlegame": 0, "opening": 0}
    colors = {"black": 0, "white": 0}
    controls: dict[str, int] = {}
    for game in games:
        key = f"{game.time_class} {game.time_control}"
        controls[key] = controls.get(key, 0) + 1
        for item in game.decisions:
            players[item.player_id] = players.get(item.player_id, 0) + 1
            forced[item.forcedness_status] += 1
            phases[item.position_phase] += 1
            colors[item.player_color] += 1
    total = len(decisions)
    largest = max(players.values(), default=0)
    return TemporalSourceAdapterCoverage(
        source_batch_count=source_batch_count,
        acquisition_lineage_count=len(lineages),
        canonical_game_count=len(games),
        duplicate_lineage_count=len(lineages) - len(games),
        player_count=len(players),
        decision_count=total,
        complete_clock_triplet_count=sum(
            item.decision_start_clock_ms is not None
            and item.clock_remaining_after_move_ms is not None
            and item.elapsed_move_ms is not None
            for item in decisions
        ),
        elapsed_observed_count=sum(item.elapsed_move_ms is not None for item in decisions),
        elapsed_missing_count=sum(item.elapsed_move_ms is None for item in decisions),
        source_availability_bound_count=total,
        move_evidence_identity_bound_count=total,
        move_quality_value_projected_count=0,
        largest_player_decision_count=largest,
        largest_player_decision_share_ppm=largest * PPM // total,
        player_decision_hhi_ppm=(
            sum(count * count for count in players.values()) * PPM // (total * total)
        ),
        forcedness_counts=tuple(sorted(forced.items())),
        phase_counts=tuple(sorted(phases.items())),
        color_counts=tuple(sorted(colors.items())),
        control_game_counts=tuple(sorted(controls.items())),
        blockers=_COVERAGE_BLOCKERS,
    )


@dataclass(frozen=True, slots=True)
class CohortTemporalSourceAdapter:
    manifest_id: str
    source_inventory_id: str
    policy: TemporalSourceAdapterPolicy
    lineages: tuple[TemporalAcquisitionLineageBinding, ...]
    games: tuple[TemporalCanonicalGameBinding, ...]
    coverage: TemporalSourceAdapterCoverage
    manifest_path: Path = field(repr=False, compare=False)
    contract_version: str = COHORT_TEMPORAL_SOURCE_ADAPTER_VERSION

    def __post_init__(self) -> None:
        _identifier(self.manifest_id, "adapter manifest ID", prefix="chess-cohort-manifest-v1")
        _identifier(
            self.source_inventory_id,
            "adapter source inventory ID",
            prefix="chess-game-candidate-inventory-v1",
        )
        if type(self.policy) is not TemporalSourceAdapterPolicy:
            raise CohortTemporalSourceAdapterError("adapter policy must be exact typed")
        self.policy.__post_init__()
        if (
            not isinstance(self.manifest_path, Path)
            or not self.manifest_path.is_absolute()
            or self.manifest_path != self.manifest_path.resolve(strict=False)
        ):
            raise CohortTemporalSourceAdapterError("adapter manifest path must be canonical absolute")
        lineages = _typed_tuple(
            self.lineages,
            "adapter lineages",
            TemporalAcquisitionLineageBinding,
            minimum=1,
            maximum=self.policy.maximum_acquisition_lineages,
        )
        if lineages != tuple(sorted(lineages, key=lambda item: item._binding_id)):
            raise CohortTemporalSourceAdapterError("adapter lineages are not canonical")
        if len({item._binding_id for item in lineages}) != len(lineages):
            raise CohortTemporalSourceAdapterError("adapter repeats a lineage binding")
        if any(item.manifest_id != self.manifest_id for item in lineages):
            raise CohortTemporalSourceAdapterError("adapter lineage belongs to another manifest")
        games = _typed_tuple(
            self.games,
            "adapter games",
            TemporalCanonicalGameBinding,
            minimum=1,
            maximum=self.policy.maximum_games,
        )
        if games != tuple(sorted(games, key=lambda item: (item.event_start_utc, item.source_game_id))):
            raise CohortTemporalSourceAdapterError("adapter games are not canonical")
        if len({item.source_game_id for item in games}) != len(games):
            raise CohortTemporalSourceAdapterError("adapter repeats a stable game")
        game_lineages = tuple(
            sorted(
                (item for game in games for item in game.lineages),
                key=lambda item: item._binding_id,
            )
        )
        if game_lineages != lineages:
            raise CohortTemporalSourceAdapterError("adapter game/lineage coverage disagrees")
        if sum(len(item.decisions) for item in games) > self.policy.maximum_decisions:
            raise CohortTemporalSourceAdapterError("adapter decisions exceed the policy bound")
        if type(self.coverage) is not TemporalSourceAdapterCoverage:
            raise CohortTemporalSourceAdapterError("adapter coverage must be exact typed")
        self.coverage.__post_init__()
        if self.coverage != _coverage(
            games,
            source_batch_count=self.coverage.source_batch_count,
        ):
            raise CohortTemporalSourceAdapterError("adapter coverage is not exact")
        if self.coverage.source_batch_count > self.policy.maximum_source_batches:
            raise CohortTemporalSourceAdapterError("adapter source batches exceed policy")
        if self.contract_version != COHORT_TEMPORAL_SOURCE_ADAPTER_VERSION:
            raise CohortTemporalSourceAdapterError("temporal source adapter is unsupported")
        content = self._unchecked_content_mapping()
        _, raw = _identified_canonical_json_bytes(
            COHORT_TEMPORAL_SOURCE_ADAPTER_VERSION,
            "adapter_id",
            content,
        )
        if len(raw) > self.policy.maximum_artifact_bytes:
            raise CohortTemporalSourceAdapterError("adapter manifest exceeds its byte bound")

    def _unchecked_content_mapping(self) -> dict[str, object]:
        return {
            "claim_boundary": {
                "artifact_kind": "authenticated-descriptive-temporal-evidence",
                "calibration_rows_constructed": False,
                "candidate_inventory_replayed_from_manifest_stores": True,
                "coefficients_fitted": False,
                "database_writes": 0,
                "effective_sample_size_estimated": False,
                "engine_processes_started": 0,
                "game_labels_projected": False,
                "holdout_consumed": False,
                "move_evidence_identities_bound": True,
                "move_quality_values_projected": False,
                "network_requests": 0,
                "official_source_origin_replayed": True,
                "player_real_person_identity_inferred": False,
                "probabilities_emitted": False,
                "psychological_labels_emitted": False,
                "raw_source_hashes_are_opaque_integrity_commitments": True,
                "source_availability_clocks_bound": True,
            },
            "contract_version": self.contract_version,
            "coverage": self.coverage._mapping(),
            "games": [item._mapping() for item in self.games],
            "lineages": [item._mapping() for item in self.lineages],
            "manifest_id": self.manifest_id,
            "policy": self.policy.to_mapping(),
            "source_inventory_id": self.source_inventory_id,
        }

    def _validated_content_mapping(self) -> dict[str, object]:
        try:
            self.__post_init__()
            rebuilt = _build_cohort_temporal_source_adapter(
                self.manifest_path,
                policy=self.policy,
            )
            current = self._unchecked_content_mapping()
            expected = rebuilt._unchecked_content_mapping()
            if current != expected:
                raise CohortTemporalSourceAdapterError(
                    "temporal source adapter differs from complete manifest/store replay"
                )
            return current
        except CohortTemporalSourceAdapterError:
            raise
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise CohortTemporalSourceAdapterError(
                "temporal source adapter object is structurally invalid"
            ) from exc

    @property
    def adapter_id(self) -> str:
        return semantic_id(
            COHORT_TEMPORAL_SOURCE_ADAPTER_VERSION,
            self._validated_content_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        content = self._validated_content_mapping()
        return {
            "adapter_id": semantic_id(COHORT_TEMPORAL_SOURCE_ADAPTER_VERSION, content),
            **content,
        }

    def iter_validated_decisions(self) -> Iterator[TemporalBoundDecision]:
        self._validated_content_mapping()
        return iter(tuple(item for game in self.games for item in game.decisions))


@dataclass(frozen=True, slots=True)
class _SourceTemporalContext:
    player_id: str
    store_path: Path = field(repr=False)
    source: CohortSource
    bundle: TrustedChessComMonthBundle
    evidence: TemporalDecisionEvidenceSet
    games_by_url: Mapping[str, tuple[TemporalGameEvidence, object]]


def _exact_source_bundle(
    manifest: CohortManifest,
    player_id: str,
    source: CohortSource,
) -> tuple[Path, TrustedChessComMonthBundle]:
    player = next((item for item in manifest.players if item.username == player_id), None)
    if player is None:
        raise CohortTemporalSourceAdapterError("source player is absent from manifest")
    try:
        inventory = read_trusted_chesscom_bundle_inventory(
            player.store_path,
            username=player.username,
            year=source.year,
            month=source.month,
            max_bundles=64,
        )
    except Exception as exc:
        raise CohortTemporalSourceAdapterError("trusted source inventory replay failed") from exc
    exact = tuple(
        item
        for item in inventory.bundles
        if (
            item.bundle_id,
            item.json_acquisition_id,
            item.pgn_acquisition_id,
        )
        == (
            source.bundle_id,
            source.json_acquisition_id,
            source.pgn_acquisition_id,
        )
    )
    if inventory.truncated or len(exact) != 1:
        raise CohortTemporalSourceAdapterError("manifest source did not resolve exactly")
    bundle = exact[0]
    expected = (
        source.json_content_hash,
        source.pgn_content_hash,
        source.json_retrieved_at_utc,
        source.pgn_retrieved_at_utc,
        source.game_count,
    )
    observed = (
        bundle.json_content_hash,
        bundle.pgn_content_hash,
        utc_text(bundle.json_retrieved_at_utc),
        utc_text(bundle.pgn_retrieved_at_utc),
        bundle.game_count,
    )
    if observed != expected:
        raise CohortTemporalSourceAdapterError("manifest source metadata differs from store")
    return player.store_path, bundle


def _source_contexts(
    manifest: CohortManifest,
    policy: TemporalSourceAdapterPolicy,
) -> dict[tuple[str, str], _SourceTemporalContext]:
    contexts: dict[tuple[str, str], _SourceTemporalContext] = {}
    source_count = sum(len(item.sources) for item in manifest.players)
    if source_count > policy.maximum_source_batches:
        raise CohortTemporalSourceAdapterError("manifest source batches exceed policy")
    for player in manifest.players:
        for source in player.sources:
            store_path, bundle = _exact_source_bundle(manifest, player.username, source)
            try:
                raw = load_validated_chesscom_pgn_read_only(
                    store_path,
                    source.pgn_acquisition_id,
                )
            except Exception as exc:
                raise CohortTemporalSourceAdapterError("validated PGN replay failed") from exc
            if not 1 <= len(raw) <= policy.maximum_source_bytes_per_batch:
                raise CohortTemporalSourceAdapterError("validated PGN exceeds policy byte bound")
            if hashlib.sha256(raw).hexdigest() != source.pgn_content_hash:
                raise CohortTemporalSourceAdapterError("validated PGN hash differs from manifest")
            try:
                evidence = build_temporal_decision_evidence_from_pgn(
                    raw,
                    source_id=source.pgn_acquisition_id,
                    max_games=source.game_count,
                )
            except TemporalDecisionEvidenceError as exc:
                raise CohortTemporalSourceAdapterError("temporal source replay failed") from exc
            if len(evidence.games) != source.game_count:
                raise CohortTemporalSourceAdapterError("temporal replay does not cover source games")
            games_by_url: dict[str, tuple[TemporalGameEvidence, object]] = {}
            for game, clock_game in zip(
                evidence.games,
                evidence.source_clock_batch.games,
                strict=True,
            ):
                if game.claimed_game_url is None or (
                    game.claimed_game_url_trust_state != "untrusted-pgn-header"
                ):
                    raise CohortTemporalSourceAdapterError(
                        "temporal source lacks a canonical URL locator"
                    )
                if game.claimed_game_url in games_by_url:
                    raise CohortTemporalSourceAdapterError(
                        "temporal source repeats a canonical URL locator"
                    )
                games_by_url[game.claimed_game_url] = (game, clock_game)
            key = (player.username, source.pgn_acquisition_id)
            if key in contexts:
                raise CohortTemporalSourceAdapterError("manifest repeats a PGN source")
            contexts[key] = _SourceTemporalContext(
                player_id=player.username,
                store_path=store_path,
                source=source,
                bundle=bundle,
                evidence=evidence,
                games_by_url=games_by_url,
            )
    return contexts


def _lineage_binding(
    manifest_id: str,
    entry: CandidateGameEntry,
    acquisition: CandidateAcquisition,
    context: _SourceTemporalContext,
    temporal_game: TemporalGameEvidence,
) -> TemporalAcquisitionLineageBinding:
    game = acquisition.analysis.game
    if (
        acquisition.manifest_id != manifest_id
        or acquisition.cohort_username != context.player_id
        or game.bundle_id != context.source.bundle_id
        or game.json_acquisition_id != context.source.json_acquisition_id
        or game.pgn_acquisition_id != context.source.pgn_acquisition_id
        or game.json_parser_version != context.bundle.json_parser_version
        or game.pgn_parser_version != context.bundle.pgn_parser_version
        or game.json_source_retrieved_at_utc != context.bundle.json_retrieved_at_utc
        or game.pgn_source_retrieved_at_utc != context.bundle.pgn_retrieved_at_utc
    ):
        raise CohortTemporalSourceAdapterError(
            "candidate lineage differs from its exact manifest source context"
        )
    source_available = max(
        game.end_time_utc,
        game.json_source_retrieved_at_utc,
        game.pgn_source_retrieved_at_utc,
    )
    return TemporalAcquisitionLineageBinding(
        manifest_id=manifest_id,
        candidate_acquisition_lineage_id=acquisition.lineage_id,
        cohort_player_id=acquisition.cohort_username,
        source_year=context.source.year,
        source_month=context.source.month,
        source_game_id=entry.source_game_id,
        source_bundle_id=game.bundle_id,
        json_acquisition_id=game.json_acquisition_id,
        pgn_acquisition_id=game.pgn_acquisition_id,
        json_content_sha256=context.source.json_content_hash,
        pgn_content_sha256=context.source.pgn_content_hash,
        json_parser_version=game.json_parser_version,
        pgn_parser_version=game.pgn_parser_version,
        source_game_fingerprint=acquisition.move.source_game_fingerprint,
        temporal_source_game_id=temporal_game.source_game_id,
        temporal_game_evidence_id=temporal_game.game_evidence_id,
        move_evidence_id=acquisition.move.evidence_id,
        event_start_utc=entry.event_start_utc,
        game_end_utc=entry.game_end_utc,
        json_retrieved_at_utc=game.json_source_retrieved_at_utc,
        pgn_retrieved_at_utc=game.pgn_source_retrieved_at_utc,
        bundle_recorded_at_utc=context.bundle.created_at_utc,
        source_temporal_available_at_utc=source_available,
        authenticated_temporal_available_at_utc=max(
            source_available,
            context.bundle.created_at_utc,
        ),
        move_evidence_available_at_utc=acquisition.move.derived_at_utc,
    )


def _neutral_decision_mapping(
    observation: TemporalDecisionObservation,
    *,
    source_game_id: str,
    player_id: str,
    opponent_id: str,
) -> dict[str, object]:
    return {
        "clock_consistency": observation.clock_consistency,
        "clock_remaining_after_move_ms": observation.clock_remaining_after_move_ms,
        "clock_resolution_ms": observation.clock_resolution_ms,
        "decision_replay_state_id": observation.decision_replay_state_id,
        "decision_start_clock_ms": observation.decision_start_clock_ms,
        "elapsed_move_ms": observation.elapsed_move_ms,
        "elapsed_status": observation.elapsed_status,
        "explicit_elapsed_resolution_ms": observation.explicit_elapsed_resolution_ms,
        "forcedness_status": observation.forcedness_status,
        "increment_ms": observation.increment_ms,
        "legal_move_count": observation.legal_move_count,
        "move_number": observation.move_number,
        "opponent_id": opponent_id,
        "played_move_san": observation.played_move_san,
        "played_move_uci": observation.played_move_uci,
        "player_color": observation.player_color,
        "player_id": player_id,
        "ply": observation.ply,
        "position_phase": observation.position_phase,
        "position_phase_rule": observation.position_phase_rule,
        "previous_clock_source": observation.previous_clock_source,
        "source_game_id": source_game_id,
        "stage_addition_ms": observation.stage_addition_ms,
    }


def _validate_temporal_move_join(
    entry: CandidateGameEntry,
    acquisition: CandidateAcquisition,
    temporal_game: TemporalGameEvidence,
    clock_game: object,
) -> tuple[dict[str, object], ...]:
    game = acquisition.analysis.game
    checks = (
        (acquisition.manifest_id != "", "manifest identity"),
        (game.source_game_id == entry.source_game_id, "stable game identity"),
        (game.canonical_game_url == entry.canonical_game_url, "canonical URL"),
        (game.start_time_utc == entry.event_start_utc, "event start"),
        (game.end_time_utc == entry.game_end_utc, "game end"),
        (game.white_username.casefold() == entry.white_player_id, "White identity"),
        (game.black_username.casefold() == entry.black_player_id, "Black identity"),
        (temporal_game.claimed_game_url == entry.canonical_game_url, "PGN Link locator"),
        (
            temporal_game.white_source_name.casefold() == entry.white_player_id,
            "temporal White identity",
        ),
        (
            temporal_game.black_source_name.casefold() == entry.black_player_id,
            "temporal Black identity",
        ),
        (
            getattr(clock_game, "time_control").raw in {None, "?", entry.time_control},
            "time control",
        ),
        (
            len(temporal_game.observations) == len(acquisition.move.moves),
            "move evidence cardinality",
        ),
        (
            len(temporal_game.observations) == len(game.uci_game.moves),
            "mainline cardinality",
        ),
    )
    for agrees, label in checks:
        if not agrees:
            raise CohortTemporalSourceAdapterError(
                f"temporal, candidate, and move game facts disagree: {label}"
            )
    output: list[dict[str, object]] = []
    for observation, move, uci in zip(
        temporal_game.observations,
        acquisition.move.moves,
        game.uci_game.moves,
        strict=True,
    ):
        player_id = (
            entry.white_player_id if observation.player_color == "white" else entry.black_player_id
        )
        opponent_id = (
            entry.black_player_id if observation.player_color == "white" else entry.white_player_id
        )
        if (
            observation.ply != move.ply
            or observation.player_color != move.mover
            or observation.played_move_uci != move.played_move_uci
            or observation.played_move_uci != uci
            or observation.player_source_name.casefold() != player_id
            or observation.opponent_source_name.casefold() != opponent_id
            or move.player_username.casefold() != player_id
            or move.opponent_username.casefold() != opponent_id
        ):
            raise CohortTemporalSourceAdapterError(
                "temporal decision differs from exact move evidence"
            )
        output.append(
            _neutral_decision_mapping(
                observation,
                source_game_id=entry.source_game_id,
                player_id=player_id,
                opponent_id=opponent_id,
            )
        )
    return tuple(output)


def _bound_decision(
    mapping: Mapping[str, object],
    *,
    lineage_move_evidence_bindings: tuple[tuple[str, str], ...],
) -> TemporalBoundDecision:
    return TemporalBoundDecision(
        source_game_id=mapping["source_game_id"],
        ply=mapping["ply"],
        move_number=mapping["move_number"],
        player_color=mapping["player_color"],
        player_id=mapping["player_id"],
        opponent_id=mapping["opponent_id"],
        played_move_uci=mapping["played_move_uci"],
        played_move_san=mapping["played_move_san"],
        decision_replay_state_id=mapping["decision_replay_state_id"],
        position_phase=mapping["position_phase"],
        position_phase_rule=mapping["position_phase_rule"],
        legal_move_count=mapping["legal_move_count"],
        forcedness_status=mapping["forcedness_status"],
        decision_start_clock_ms=mapping["decision_start_clock_ms"],
        clock_remaining_after_move_ms=mapping["clock_remaining_after_move_ms"],
        clock_resolution_ms=mapping["clock_resolution_ms"],
        elapsed_move_ms=mapping["elapsed_move_ms"],
        elapsed_status=mapping["elapsed_status"],
        explicit_elapsed_resolution_ms=mapping["explicit_elapsed_resolution_ms"],
        previous_clock_source=mapping["previous_clock_source"],
        increment_ms=mapping["increment_ms"],
        stage_addition_ms=mapping["stage_addition_ms"],
        clock_consistency=mapping["clock_consistency"],
        lineage_move_evidence_bindings=lineage_move_evidence_bindings,
    )


def _require_outcome_free_projection_agreement(
    projections: tuple[tuple[dict[str, object], ...], ...],
) -> None:
    if not projections or any(item != projections[0] for item in projections[1:]):
        raise CohortTemporalSourceAdapterError(
            "duplicate acquisitions contradict outcome-free temporal facts"
        )


def _derive_from_inventory(
    manifest: CohortManifest,
    manifest_path: Path,
    inventory: GameCandidateInventory,
    contexts: Mapping[tuple[str, str], _SourceTemporalContext],
    policy: TemporalSourceAdapterPolicy,
) -> CohortTemporalSourceAdapter:
    games: list[TemporalCanonicalGameBinding] = []
    consumed_temporal_games: set[tuple[str, str, str]] = set()
    for entry in inventory.entries:
        binding_projection_pairs: list[
            tuple[TemporalAcquisitionLineageBinding, tuple[dict[str, object], ...]]
        ] = []
        for acquisition in entry.acquisition_lineages:
            key = (acquisition.cohort_username, acquisition.analysis.game.pgn_acquisition_id)
            try:
                context = contexts[key]
                temporal_game, clock_game = context.games_by_url[entry.canonical_game_url]
            except KeyError as exc:
                raise CohortTemporalSourceAdapterError(
                    "candidate lineage has no exact temporal source game"
                ) from exc
            if acquisition.store_path != context.store_path or (
                acquisition.analysis.game.bundle_id != context.source.bundle_id
            ):
                raise CohortTemporalSourceAdapterError(
                    "candidate lineage resolves through another manifest source"
                )
            projection = _validate_temporal_move_join(
                entry,
                acquisition,
                temporal_game,
                clock_game,
            )
            binding = _lineage_binding(
                manifest.manifest_id,
                entry,
                acquisition,
                context,
                temporal_game,
            )
            binding_projection_pairs.append((binding, projection))
            consumed_temporal_games.add(
                (context.player_id, context.source.pgn_acquisition_id, temporal_game.source_game_id)
            )
        binding_projection_pairs.sort(key=lambda item: item[0]._binding_id)
        projections = tuple(item[1] for item in binding_projection_pairs)
        _require_outcome_free_projection_agreement(projections)
        lineages = tuple(item[0] for item in binding_projection_pairs)
        lineage_move_evidence_bindings = tuple(
            sorted((item._binding_id, item.move_evidence_id) for item in lineages)
        )
        decisions = tuple(
            _bound_decision(
                item,
                lineage_move_evidence_bindings=lineage_move_evidence_bindings,
            )
            for item in projections[0]
        )
        games.append(
            TemporalCanonicalGameBinding(
                source_game_id=entry.source_game_id,
                canonical_game_url=entry.canonical_game_url,
                event_start_utc=entry.event_start_utc,
                game_end_utc=entry.game_end_utc,
                start_time_source=entry.start_time_source,
                white_player_id=entry.white_player_id,
                black_player_id=entry.black_player_id,
                rules=entry.rules,
                time_class=entry.time_class,
                time_control=entry.time_control,
                normalized_control_id=entry.normalized_control_id,
                lineages=lineages,
                decisions=decisions,
            )
        )
    expected_temporal_games = {
        (context.player_id, context.source.pgn_acquisition_id, game.source_game_id)
        for context in contexts.values()
        for game in context.evidence.games
    }
    if consumed_temporal_games != expected_temporal_games:
        raise CohortTemporalSourceAdapterError(
            "manifest temporal sources contain unconsumed or missing games"
        )
    game_tuple = tuple(sorted(games, key=lambda item: (item.event_start_utc, item.source_game_id)))
    lineages = tuple(
        sorted(
            (item for game in game_tuple for item in game.lineages),
            key=lambda item: item._binding_id,
        )
    )
    if len(lineages) > policy.maximum_acquisition_lineages:
        raise CohortTemporalSourceAdapterError("adapter lineages exceed policy")
    if len(game_tuple) > policy.maximum_games:
        raise CohortTemporalSourceAdapterError("adapter games exceed policy")
    coverage = _coverage(game_tuple, source_batch_count=len(contexts))
    if coverage.decision_count > policy.maximum_decisions:
        raise CohortTemporalSourceAdapterError("adapter decisions exceed policy")
    return CohortTemporalSourceAdapter(
        manifest_id=manifest.manifest_id,
        source_inventory_id=inventory._unchecked_inventory_id,
        policy=policy,
        lineages=lineages,
        games=game_tuple,
        coverage=coverage,
        manifest_path=manifest_path,
    )


def _build_cohort_temporal_source_adapter(
    manifest_path: Path,
    *,
    policy: TemporalSourceAdapterPolicy,
) -> CohortTemporalSourceAdapter:
    if type(policy) is not TemporalSourceAdapterPolicy:
        raise CohortTemporalSourceAdapterError("adapter policy must be exact typed")
    policy.__post_init__()
    if (
        not isinstance(manifest_path, Path)
        or not manifest_path.is_absolute()
        or manifest_path != manifest_path.resolve(strict=False)
    ):
        raise CohortTemporalSourceAdapterError("manifest path must be canonical absolute")
    try:
        manifest = load_cohort_manifest(manifest_path)
        source_batch_count = sum(len(item.sources) for item in manifest.players)
        declared_lineage_count = sum(
            source.game_count
            for player in manifest.players
            for source in player.sources
        )
        if source_batch_count > policy.maximum_source_batches:
            raise CohortTemporalSourceAdapterError(
                "manifest source batches exceed policy before candidate replay"
            )
        if declared_lineage_count > policy.maximum_acquisition_lineages:
            raise CohortTemporalSourceAdapterError(
                "manifest declared lineages exceed policy before candidate replay"
            )
        minimum_canonical_game_count = max(
            (
                source.game_count
                for player in manifest.players
                for source in player.sources
            ),
            default=0,
        )
        if 2 * minimum_canonical_game_count > policy.maximum_decisions:
            raise CohortTemporalSourceAdapterError(
                "manifest minimum decisions exceed policy before candidate replay"
            )
        inventory = _rebuild_cohort_game_candidate_inventory(
            manifest,
            bounds=CandidateInventoryBounds(
                max_acquisitions=policy.maximum_acquisition_lineages,
                max_games=policy.maximum_games,
                max_history_ids=2_000_000,
                max_artifact_bytes=128 * 1024 * 1024,
            ),
        )
    except CohortTemporalSourceAdapterError:
        raise
    except (CohortCandidateInventoryError, DomainValidationError) as exc:
        raise CohortTemporalSourceAdapterError(
            "candidate inventory manifest/store replay failed"
        ) from exc
    contexts = _source_contexts(manifest, policy)
    return _derive_from_inventory(
        manifest,
        manifest_path,
        inventory,
        contexts,
        policy,
    )


def build_cohort_temporal_source_adapter_from_file(
    manifest_path: Path,
    *,
    policy: TemporalSourceAdapterPolicy = DEFAULT_TEMPORAL_SOURCE_ADAPTER_POLICY,
) -> CohortTemporalSourceAdapter:
    """Build from one strict manifest and its direct read-only source stores."""

    return _build_cohort_temporal_source_adapter(manifest_path, policy=policy)


def _build_cohort_temporal_source_audit_projection_from_file(
    manifest_path: Path,
    *,
    policy: TemporalSourceAdapterPolicy = DEFAULT_TEMPORAL_SOURCE_ADAPTER_POLICY,
) -> dict[str, object]:
    """Build once and return only the CLI's authenticated compact projection."""

    adapter = _build_cohort_temporal_source_adapter(manifest_path, policy=policy)
    content = adapter._unchecked_content_mapping()
    return {
        "adapter_id": semantic_id(COHORT_TEMPORAL_SOURCE_ADAPTER_VERSION, content),
        "claim_boundary": content["claim_boundary"],
        "coverage": content["coverage"],
        "manifest_id": content["manifest_id"],
        "policy_id": adapter.policy.policy_id,
        "source_inventory_id": content["source_inventory_id"],
    }


def validate_cohort_temporal_source_adapter(
    value: CohortTemporalSourceAdapter,
) -> None:
    if type(value) is not CohortTemporalSourceAdapter:
        raise CohortTemporalSourceAdapterError("adapter validation requires exact typed value")
    value._validated_content_mapping()


def render_cohort_temporal_source_adapter_manifest_bytes(
    value: CohortTemporalSourceAdapter,
) -> bytes:
    if type(value) is not CohortTemporalSourceAdapter:
        raise CohortTemporalSourceAdapterError("adapter render requires exact typed value")
    content = value._validated_content_mapping()
    try:
        _, raw = _identified_canonical_json_bytes(
            COHORT_TEMPORAL_SOURCE_ADAPTER_VERSION,
            "adapter_id",
            content,
        )
    except (TypeError, ValueError) as exc:
        raise CohortTemporalSourceAdapterError("adapter cannot be canonically rendered") from exc
    if len(raw) > value.policy.maximum_artifact_bytes:
        raise CohortTemporalSourceAdapterError("adapter manifest exceeds its byte bound")
    return raw


def _json_depth_preflight(text: str) -> None:
    depth = 0
    in_string = False
    escaped = False
    for character in text:
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character in "[{":
            depth += 1
            if depth > MAX_TEMPORAL_ADAPTER_JSON_DEPTH:
                raise CohortTemporalSourceAdapterError("adapter JSON exceeds its depth bound")
        elif character in "]}":
            depth -= 1
            if depth < 0:
                raise CohortTemporalSourceAdapterError("adapter bytes are not valid JSON")
    if depth != 0 or in_string:
        raise CohortTemporalSourceAdapterError("adapter bytes are not valid JSON")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    output: dict[str, object] = {}
    for key, value in pairs:
        if key in output:
            raise CohortTemporalSourceAdapterError(f"adapter JSON duplicates key: {key}")
        output[key] = value
    return output


def _parse_integer(value: str) -> int:
    digits = value[1:] if value.startswith("-") else value
    if len(digits) > MAX_TEMPORAL_ADAPTER_INTEGER_DIGITS:
        raise CohortTemporalSourceAdapterError("adapter JSON integer exceeds its digit bound")
    return int(value)


def _reject_float(value: str) -> float:
    raise CohortTemporalSourceAdapterError("adapter JSON floats are unsupported")


def _reject_constant(value: str) -> object:
    raise CohortTemporalSourceAdapterError(f"adapter JSON constant is unsupported: {value}")


def validate_cohort_temporal_source_adapter_manifest_bytes(
    raw: bytes,
    *,
    manifest_path: Path,
    policy: TemporalSourceAdapterPolicy = DEFAULT_TEMPORAL_SOURCE_ADAPTER_POLICY,
) -> CohortTemporalSourceAdapter:
    """Validate compact canonical bytes through complete manifest/store replay."""

    if type(policy) is not TemporalSourceAdapterPolicy:
        raise CohortTemporalSourceAdapterError("adapter byte policy must be exact typed")
    policy.__post_init__()
    if not isinstance(raw, bytes) or not 1 <= len(raw) <= policy.maximum_artifact_bytes:
        raise CohortTemporalSourceAdapterError("adapter bytes are missing or excessive")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CohortTemporalSourceAdapterError("adapter bytes must be UTF-8") from exc
    _json_depth_preflight(text)
    try:
        payload = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_int=_parse_integer,
            parse_float=_reject_float,
            parse_constant=_reject_constant,
        )
    except CohortTemporalSourceAdapterError:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError):
        raise CohortTemporalSourceAdapterError("adapter bytes are not valid bounded JSON") from None
    if type(payload) is not dict or set(payload) != {
        "adapter_id",
        "claim_boundary",
        "contract_version",
        "coverage",
        "games",
        "lineages",
        "manifest_id",
        "policy",
        "source_inventory_id",
    }:
        raise CohortTemporalSourceAdapterError("adapter root has an unsupported schema")
    _identifier(
        payload["adapter_id"],
        "published adapter ID",
        prefix=COHORT_TEMPORAL_SOURCE_ADAPTER_VERSION,
    )
    _identifier(
        payload["manifest_id"],
        "published manifest ID",
        prefix="chess-cohort-manifest-v1",
    )
    if not isinstance(payload["lineages"], list) or not isinstance(payload["games"], list):
        raise CohortTemporalSourceAdapterError("adapter collections are malformed before replay")
    if len(payload["lineages"]) > policy.maximum_acquisition_lineages or (
        len(payload["games"]) > policy.maximum_games
    ):
        raise CohortTemporalSourceAdapterError("adapter collections exceed policy before replay")
    rebuilt = _build_cohort_temporal_source_adapter(manifest_path, policy=policy)
    content = rebuilt._unchecked_content_mapping()
    _, expected = _identified_canonical_json_bytes(
        COHORT_TEMPORAL_SOURCE_ADAPTER_VERSION,
        "adapter_id",
        content,
    )
    if raw != expected:
        raise CohortTemporalSourceAdapterError(
            "adapter bytes differ from canonical manifest/store replay"
        )
    return rebuilt


__all__ = [
    "COHORT_TEMPORAL_SOURCE_ADAPTER_VERSION",
    "DEFAULT_TEMPORAL_SOURCE_ADAPTER_POLICY",
    "CohortTemporalSourceAdapter",
    "CohortTemporalSourceAdapterError",
    "TemporalAcquisitionLineageBinding",
    "TemporalBoundDecision",
    "TemporalCanonicalGameBinding",
    "TemporalSourceAdapterCoverage",
    "TemporalSourceAdapterPolicy",
    "build_cohort_temporal_source_adapter_from_file",
    "render_cohort_temporal_source_adapter_manifest_bytes",
    "validate_cohort_temporal_source_adapter",
    "validate_cohort_temporal_source_adapter_manifest_bytes",
]
