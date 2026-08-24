"""Authenticated resolution of bounded Chess.com source quarantines.

The resolver replays every exact bundle selected by one cohort manifest and
classifies only a deliberately narrow source-asymmetric case: a Bughouse
record present in the monthly JSON source, absent from the monthly PGN source,
and with the JSON ``pgn`` key itself absent.  Resolved records are exclusions,
not games, and carry no event clock or chess evidence.

This module is read-only.  It performs no acquisition, engine work, database
mutation, feature derivation, model fitting, scoring, or holdout inspection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Final, Mapping

from probability_lab.canonical import (
    _identified_canonical_json_bytes,
    semantic_id,
)
from probability_lab.chesscom import MAX_MONTH_GAMES
from probability_lab.cohort import (
    MAX_COHORT_MONTHS_PER_PLAYER,
    MAX_COHORT_PLAYERS,
    MAX_COHORT_TOTAL_GAMES,
    CohortManifest,
    load_cohort_manifest,
    render_cohort_manifest,
)
from probability_lab.domain import DomainValidationError, utc_text
from probability_lab.performance import (
    PerformanceTrustError,
    _performance_source_generation,
)


QUARANTINE_POLICY_VERSION: Final = "chess-cohort-source-quarantine-policy-v1"
QUARANTINE_MEMBER_VERSION: Final = "chesscom-quarantine-member-receipt-v1"
QUARANTINE_BUNDLE_LINEAGE_VERSION: Final = (
    "chess-cohort-quarantine-bundle-lineage-v1"
)
PORTABLE_QUARANTINE_EXCLUSION_VERSION: Final = (
    "chess-cohort-portable-quarantine-exclusion-v1"
)
UNRESOLVED_QUARANTINE_RECORD_VERSION: Final = (
    "chess-cohort-unresolved-quarantine-record-v1"
)
QUARANTINE_COVERAGE_VERSION: Final = "chess-cohort-source-quarantine-coverage-v1"
QUARANTINE_RECEIPT_VERSION: Final = "chess-cohort-source-quarantine-receipt-v1"

MAX_QUARANTINE_BUNDLES: Final = MAX_COHORT_PLAYERS * MAX_COHORT_MONTHS_PER_PLAYER
MAX_ADMITTED_STANDARD_LINEAGES: Final = MAX_COHORT_TOTAL_GAMES
MAX_QUARANTINE_MEMBERS: Final = MAX_COHORT_TOTAL_GAMES
MAX_QUARANTINE_GROUPS: Final = MAX_COHORT_TOTAL_GAMES
MAX_RAW_MEMBER_ROWS: Final = 3 * MAX_COHORT_TOTAL_GAMES
MAX_RECEIPT_BYTES: Final = 64 * 1024 * 1024
MAX_JSON_DEPTH: Final = 32
MAX_JSON_INTEGER_DIGITS: Final = 19
MAX_TEXT_BYTES: Final = 1_024

_SHA_RE: Final = re.compile(r"^[0-9a-f]{64}$")
_IDENTIFIER_RE: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:@/-]{0,255}$")
_RESPONSE_KINDS: Final = ("month_json", "month_pgn")
_EMBEDDED_PGN_STATES: Final = ("absent", "explicit_null", "present", "not_applicable")
_SOURCE_PRESENCE: Final = ("json_only", "pgn_only", "json_and_pgn")
_UNRESOLVED_REASONS: Final = (
    "unsupported-source-presence",
    "unsupported-reason-code",
    "unsupported-normalized-variant",
    "embedded-json-pgn-not-absent",
    "opposite-pgn-absence-not-proven",
)


class CohortSourceQuarantineError(DomainValidationError):
    """Source evidence cannot support a quarantine-resolution claim."""


def _integer(value: object, label: str, *, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise CohortSourceQuarantineError(
            f"{label} must be an integer from {minimum} to {maximum}"
        )
    return value


def _text(value: object, label: str, *, maximum: int = MAX_TEXT_BYTES) -> str:
    if type(value) is not str:
        raise CohortSourceQuarantineError(f"{label} is not bounded canonical text")
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise CohortSourceQuarantineError(
            f"{label} is not bounded canonical text"
        ) from exc
    if (
        not value
        or value != value.strip()
        or "\x00" in value
        or any(character in "\r\n" for character in value)
        or len(encoded) > maximum
    ):
        raise CohortSourceQuarantineError(f"{label} is not bounded canonical text")
    return value


def _optional_text(value: object, label: str) -> str | None:
    if value is None:
        return None
    return _text(value, label)


def _identifier(value: object, label: str, *, prefix: str | None = None) -> str:
    text = _text(value, label, maximum=256)
    if _IDENTIFIER_RE.fullmatch(text) is None:
        raise CohortSourceQuarantineError(f"{label} is malformed")
    if prefix is not None and (
        not text.startswith(prefix + ":")
        or len(text) != len(prefix) + 65
        or _SHA_RE.fullmatch(text.rsplit(":", 1)[1]) is None
    ):
        raise CohortSourceQuarantineError(f"{label} is malformed")
    return text


def _sha(value: object, label: str) -> str:
    if type(value) is not str or _SHA_RE.fullmatch(value) is None:
        raise CohortSourceQuarantineError(f"{label} must be lowercase SHA-256")
    return value


def _aware(value: object, label: str) -> datetime:
    if (
        type(value) is not datetime
        or value.tzinfo is None
        or value.utcoffset() != timezone.utc.utcoffset(value)
    ):
        raise CohortSourceQuarantineError(f"{label} must use UTC")
    return value


def _validated_instance(value: object, expected: type, label: str) -> object:
    if type(value) is not expected:
        raise CohortSourceQuarantineError(f"{label} must be exact {expected.__name__}")
    try:
        value.__post_init__()  # type: ignore[attr-defined]
    except CohortSourceQuarantineError:
        raise
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise CohortSourceQuarantineError(f"{label} is structurally invalid") from exc
    return value


def _canonical_ids(
    value: object,
    label: str,
    *,
    maximum: int,
    prefix: str | None = None,
    nonempty: bool = False,
) -> tuple[str, ...]:
    if type(value) is not tuple or len(value) > maximum or (nonempty and not value):
        raise CohortSourceQuarantineError(f"{label} exceeds its bound")
    output = tuple(_identifier(item, f"{label} item", prefix=prefix) for item in value)
    if output != tuple(sorted(set(output))):
        raise CohortSourceQuarantineError(f"{label} must be canonical and unique")
    return output


def _canonical_texts(
    value: object,
    label: str,
    *,
    maximum: int,
) -> tuple[str, ...]:
    if type(value) is not tuple or len(value) > maximum:
        raise CohortSourceQuarantineError(f"{label} exceeds its bound")
    output = tuple(_text(item, f"{label} item") for item in value)
    if output != tuple(sorted(set(output))):
        raise CohortSourceQuarantineError(f"{label} must be canonical and unique")
    return output


def _canonical_admitted_members(
    value: object,
    label: str,
) -> tuple[tuple[int, str], ...]:
    if type(value) is not tuple or len(value) > MAX_ADMITTED_STANDARD_LINEAGES:
        raise CohortSourceQuarantineError(f"{label} exceeds its bound")
    output: list[tuple[int, str]] = []
    for item in value:
        if type(item) is not tuple or len(item) != 2:
            raise CohortSourceQuarantineError(f"{label} item is malformed")
        number = _integer(item[0], f"{label} record number", minimum=1, maximum=MAX_MONTH_GAMES)
        source_game_id = _identifier(
            item[1], f"{label} source game", prefix="chesscom-game-v1"
        )
        output.append((number, source_game_id))
    result = tuple(output)
    if result != tuple(sorted(result)) or len({item[0] for item in result}) != len(result):
        raise CohortSourceQuarantineError(f"{label} is not canonical by record number")
    if len({item[1] for item in result}) != len(result):
        raise CohortSourceQuarantineError(f"{label} repeats a stable game")
    return result


@dataclass(frozen=True, slots=True)
class CohortSourceQuarantinePolicyV1:
    resolution_scope: str = "json-only-nonstandard-json-rules-exact-bughouse-v1"
    approved_response_kind: str = "month_json"
    approved_reason_code: str = "nonstandard_json_rules"
    approved_normalized_variant: str = "bughouse"
    required_source_presence: str = "json_only"
    required_embedded_pgn_state: str = "absent"
    variant_normalization_rule: str = "exact-json-rules-token-v1"
    opposite_source_absence_rule: str = (
        "complete-exact-pgn-month-source-game-id-absence-v1"
    )
    source_identity_rule: str = "canonical-game-url-derived-chesscom-game-v1"
    requested_player_rule: str = (
        "canonical-requested-player-present-with-json-player-facts-validated-v1"
    )
    bundle_selection_rule: str = (
        "exact-manifest-bound-bundle-no-latest-or-correction-fallback-v1"
    )
    duplicate_lineage_rule: str = (
        "preserve-all-refuse-source-neutral-conflict-v1"
    )
    collision_rule: str = "admitted-quarantine-collision-fatal-v1"
    source_replay_rule: str = (
        "single-fresh-raw-json-and-pgn-replay-per-exact-bundle-v1"
    )
    resolution_clock_rule: str = (
        "operational-unavailable-until-authenticated-publication-clock-v1"
    )
    maximum_bundles: int = MAX_QUARANTINE_BUNDLES
    maximum_admitted_standard_lineages: int = MAX_ADMITTED_STANDARD_LINEAGES
    maximum_quarantine_members: int = MAX_QUARANTINE_MEMBERS
    maximum_quarantine_groups: int = MAX_QUARANTINE_GROUPS
    maximum_raw_member_rows: int = MAX_RAW_MEMBER_ROWS
    maximum_receipt_bytes: int = MAX_RECEIPT_BYTES
    contract_version: str = QUARANTINE_POLICY_VERSION

    def __post_init__(self) -> None:
        fixed = {
            name: field.default
            for name, field in self.__dataclass_fields__.items()
        }
        for name, expected in fixed.items():
            value = getattr(self, name)
            if type(expected) is str:
                if type(value) is not str or value != expected:
                    raise CohortSourceQuarantineError(f"{name} is unsupported")
            elif type(value) is not int or value != expected:
                raise CohortSourceQuarantineError(f"{name} is frozen for v1")

    def _content_mapping(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    def _validated_content_mapping(self) -> dict[str, object]:
        try:
            self.__post_init__()
            return self._content_mapping()
        except CohortSourceQuarantineError:
            raise
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise CohortSourceQuarantineError(
                "quarantine policy is structurally invalid"
            ) from exc

    @property
    def policy_id(self) -> str:
        return semantic_id(
            QUARANTINE_POLICY_VERSION,
            self._validated_content_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        content = self._validated_content_mapping()
        return {
            "policy_id": semantic_id(QUARANTINE_POLICY_VERSION, content),
            **content,
        }


DEFAULT_COHORT_SOURCE_QUARANTINE_POLICY_V1: Final = (
    CohortSourceQuarantinePolicyV1()
)


@dataclass(frozen=True, slots=True)
class ChessComQuarantineMemberReceiptV1:
    cohort_player_id: str
    year: int
    month: int
    source_bundle_id: str
    response_kind: str
    acquisition_id: str
    content_sha256: str
    parser_version: str
    retrieved_at_utc: datetime
    parsed_at_utc: datetime
    record_number: int
    source_game_id: str
    canonical_game_url: str
    reason_code: str
    normalized_variant: str | None
    player_ids_by_color: tuple[tuple[str, str], ...]
    record_commitment_sha256: str
    record_commitment_rule: str
    embedded_pgn_state: str
    embedded_pgn_sha256: str | None
    contract_version: str = QUARANTINE_MEMBER_VERSION

    def __post_init__(self) -> None:
        _identifier(self.cohort_player_id, "quarantine member cohort player")
        _integer(self.year, "quarantine member year", minimum=2007, maximum=9999)
        _integer(self.month, "quarantine member month", minimum=1, maximum=12)
        _identifier(
            self.source_bundle_id,
            "quarantine member source bundle",
            prefix="chesscom-month-bundle-v2",
        )
        if type(self.response_kind) is not str or self.response_kind not in _RESPONSE_KINDS:
            raise CohortSourceQuarantineError("quarantine response kind is unsupported")
        _identifier(
            self.acquisition_id,
            "quarantine member acquisition",
            prefix="source-observation-v2",
        )
        _sha(self.content_sha256, "quarantine member content SHA-256")
        _text(self.parser_version, "quarantine member parser version")
        _aware(self.retrieved_at_utc, "quarantine member retrieval")
        _aware(self.parsed_at_utc, "quarantine member parse")
        if self.parsed_at_utc < self.retrieved_at_utc:
            raise CohortSourceQuarantineError("quarantine parse predates retrieval")
        _integer(
            self.record_number,
            "quarantine member record number",
            minimum=1,
            maximum=MAX_MONTH_GAMES,
        )
        _identifier(
            self.source_game_id,
            "quarantine member source game",
            prefix="chesscom-game-v1",
        )
        _text(self.canonical_game_url, "quarantine member canonical URL")
        expected_source_id = semantic_id(
            "chesscom-game-v1", {"canonical_game_url": self.canonical_game_url}
        )
        if self.source_game_id != expected_source_id:
            raise CohortSourceQuarantineError("quarantine URL and stable identity disagree")
        _text(self.reason_code, "quarantine member reason code")
        _optional_text(self.normalized_variant, "quarantine member normalized variant")
        if type(self.player_ids_by_color) is not tuple or len(self.player_ids_by_color) != 2:
            raise CohortSourceQuarantineError("quarantine member player facts are incomplete")
        players: list[tuple[str, str]] = []
        for item in self.player_ids_by_color:
            if type(item) is not tuple or len(item) != 2:
                raise CohortSourceQuarantineError("quarantine member player fact is malformed")
            color = _text(item[0], "quarantine member player color")
            player_id = _identifier(item[1], "quarantine member player ID")
            players.append((color, player_id))
        if tuple(players) != (("black", players[0][1]), ("white", players[1][1])):
            raise CohortSourceQuarantineError("quarantine member players are not canonical")
        if players[0][1] == players[1][1]:
            raise CohortSourceQuarantineError("quarantine member players must differ")
        if sum(player_id == self.cohort_player_id for _, player_id in players) != 1:
            raise CohortSourceQuarantineError("requested player is not exactly present")
        _sha(self.record_commitment_sha256, "quarantine record commitment")
        if self.response_kind == "month_json":
            if self.record_commitment_rule != "canonical-json-record-sha256-v1":
                raise CohortSourceQuarantineError("JSON record commitment rule is unsupported")
            if self.embedded_pgn_state not in _EMBEDDED_PGN_STATES[:-1]:
                raise CohortSourceQuarantineError("JSON embedded PGN state is unsupported")
            if self.embedded_pgn_state == "present":
                _sha(self.embedded_pgn_sha256, "embedded PGN SHA-256")
            elif self.embedded_pgn_sha256 is not None:
                raise CohortSourceQuarantineError("absent JSON PGN cannot have a digest")
        else:
            if self.record_commitment_rule != "trimmed-utf8-pgn-block-sha256-v1":
                raise CohortSourceQuarantineError("PGN record commitment rule is unsupported")
            if self.embedded_pgn_state != "not_applicable" or self.embedded_pgn_sha256 is not None:
                raise CohortSourceQuarantineError("PGN member embedded state is inconsistent")
        if type(self.contract_version) is not str or self.contract_version != QUARANTINE_MEMBER_VERSION:
            raise CohortSourceQuarantineError("quarantine member version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "acquisition_id": self.acquisition_id,
            "canonical_game_url": self.canonical_game_url,
            "cohort_player_id": self.cohort_player_id,
            "content_sha256": self.content_sha256,
            "contract_version": self.contract_version,
            "embedded_pgn_sha256": self.embedded_pgn_sha256,
            "embedded_pgn_state": self.embedded_pgn_state,
            "month": self.month,
            "normalized_variant": self.normalized_variant,
            "parsed_at_utc": utc_text(self.parsed_at_utc),
            "parser_version": self.parser_version,
            "player_ids_by_color": [
                {"color": color, "player_id": player_id}
                for color, player_id in self.player_ids_by_color
            ],
            "reason_code": self.reason_code,
            "record_commitment_rule": self.record_commitment_rule,
            "record_commitment_sha256": self.record_commitment_sha256,
            "record_number": self.record_number,
            "response_kind": self.response_kind,
            "retrieved_at_utc": utc_text(self.retrieved_at_utc),
            "source_bundle_id": self.source_bundle_id,
            "source_game_id": self.source_game_id,
            "year": self.year,
        }

    @property
    def _member_receipt_id(self) -> str:
        self.__post_init__()
        return semantic_id(QUARANTINE_MEMBER_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"member_receipt_id": self._member_receipt_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class CohortQuarantineBundleLineageV1:
    cohort_player_id: str
    year: int
    month: int
    source_bundle_id: str
    json_acquisition_id: str
    pgn_acquisition_id: str
    json_content_sha256: str
    pgn_content_sha256: str
    json_parser_version: str
    pgn_parser_version: str
    trust_contract_version: str
    source_classifier_version: str
    assessor_version: str
    json_retrieved_at_utc: datetime
    pgn_retrieved_at_utc: datetime
    json_parsed_at_utc: datetime
    pgn_parsed_at_utc: datetime
    bundle_created_at_utc: datetime
    manifest_declared_admitted_standard_count: int
    admitted_standard_count: int
    json_raw_record_count: int
    pgn_raw_record_count: int
    json_quarantine_record_count: int
    pgn_quarantine_record_count: int
    quarantine_stable_game_count: int
    json_admitted_members: tuple[tuple[int, str], ...]
    pgn_admitted_members: tuple[tuple[int, str], ...]
    json_quarantine_member_receipt_ids: tuple[str, ...]
    pgn_quarantine_member_receipt_ids: tuple[str, ...]
    quarantine_source_game_ids: tuple[str, ...]
    contract_version: str = QUARANTINE_BUNDLE_LINEAGE_VERSION

    def __post_init__(self) -> None:
        _identifier(self.cohort_player_id, "quarantine lineage cohort player")
        _integer(self.year, "quarantine lineage year", minimum=2007, maximum=9999)
        _integer(self.month, "quarantine lineage month", minimum=1, maximum=12)
        _identifier(
            self.source_bundle_id,
            "quarantine lineage source bundle",
            prefix="chesscom-month-bundle-v2",
        )
        for value, label in (
            (self.json_acquisition_id, "lineage JSON acquisition"),
            (self.pgn_acquisition_id, "lineage PGN acquisition"),
        ):
            _identifier(value, label, prefix="source-observation-v2")
        if self.json_acquisition_id == self.pgn_acquisition_id:
            raise CohortSourceQuarantineError("lineage source acquisitions must differ")
        _sha(self.json_content_sha256, "lineage JSON content SHA-256")
        _sha(self.pgn_content_sha256, "lineage PGN content SHA-256")
        for value, label in (
            (self.json_parser_version, "lineage JSON parser"),
            (self.pgn_parser_version, "lineage PGN parser"),
            (self.trust_contract_version, "lineage trust contract"),
            (self.source_classifier_version, "lineage source classifier"),
            (self.assessor_version, "lineage assessor"),
        ):
            _text(value, label)
        for value, label in (
            (self.json_retrieved_at_utc, "lineage JSON retrieval"),
            (self.pgn_retrieved_at_utc, "lineage PGN retrieval"),
            (self.json_parsed_at_utc, "lineage JSON parse"),
            (self.pgn_parsed_at_utc, "lineage PGN parse"),
            (self.bundle_created_at_utc, "lineage bundle creation"),
        ):
            _aware(value, label)
        if (
            self.json_parsed_at_utc < self.json_retrieved_at_utc
            or self.pgn_parsed_at_utc < self.pgn_retrieved_at_utc
            or self.bundle_created_at_utc
            < max(self.json_parsed_at_utc, self.pgn_parsed_at_utc)
        ):
            raise CohortSourceQuarantineError("lineage source clocks are inconsistent")
        for name, minimum, maximum in (
            ("manifest_declared_admitted_standard_count", 1, MAX_MONTH_GAMES),
            ("admitted_standard_count", 1, MAX_MONTH_GAMES),
            ("json_raw_record_count", 1, MAX_MONTH_GAMES),
            ("pgn_raw_record_count", 1, MAX_MONTH_GAMES),
            ("json_quarantine_record_count", 0, MAX_MONTH_GAMES),
            ("pgn_quarantine_record_count", 0, MAX_MONTH_GAMES),
            ("quarantine_stable_game_count", 0, MAX_MONTH_GAMES),
        ):
            _integer(getattr(self, name), f"lineage {name}", minimum=minimum, maximum=maximum)
        if self.manifest_declared_admitted_standard_count != self.admitted_standard_count:
            raise CohortSourceQuarantineError("manifest and replayed admitted counts differ")
        json_admitted = _canonical_admitted_members(
            self.json_admitted_members, "lineage JSON admitted members"
        )
        pgn_admitted = _canonical_admitted_members(
            self.pgn_admitted_members, "lineage PGN admitted members"
        )
        if (
            len(json_admitted) != self.admitted_standard_count
            or len(pgn_admitted) != self.admitted_standard_count
            or {item[1] for item in json_admitted} != {item[1] for item in pgn_admitted}
        ):
            raise CohortSourceQuarantineError("paired admitted standard membership differs")
        json_quarantine = _canonical_ids(
            self.json_quarantine_member_receipt_ids,
            "lineage JSON quarantine receipts",
            maximum=MAX_QUARANTINE_MEMBERS,
            prefix=QUARANTINE_MEMBER_VERSION,
        )
        pgn_quarantine = _canonical_ids(
            self.pgn_quarantine_member_receipt_ids,
            "lineage PGN quarantine receipts",
            maximum=MAX_QUARANTINE_MEMBERS,
            prefix=QUARANTINE_MEMBER_VERSION,
        )
        quarantine_ids = _canonical_ids(
            self.quarantine_source_game_ids,
            "lineage quarantine source games",
            maximum=MAX_QUARANTINE_GROUPS,
            prefix="chesscom-game-v1",
        )
        if (
            len(json_quarantine) != self.json_quarantine_record_count
            or len(pgn_quarantine) != self.pgn_quarantine_record_count
            or len(quarantine_ids) != self.quarantine_stable_game_count
            or self.json_raw_record_count
            != self.admitted_standard_count + self.json_quarantine_record_count
            or self.pgn_raw_record_count
            != self.admitted_standard_count + self.pgn_quarantine_record_count
        ):
            raise CohortSourceQuarantineError("lineage raw membership is not conserved")
        if type(self.contract_version) is not str or self.contract_version != QUARANTINE_BUNDLE_LINEAGE_VERSION:
            raise CohortSourceQuarantineError("quarantine lineage version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "admitted_standard_count": self.admitted_standard_count,
            "assessor_version": self.assessor_version,
            "bundle_created_at_utc": utc_text(self.bundle_created_at_utc),
            "cohort_player_id": self.cohort_player_id,
            "contract_version": self.contract_version,
            "json_acquisition_id": self.json_acquisition_id,
            "json_admitted_members": [
                {"record_number": number, "source_game_id": source_game_id}
                for number, source_game_id in self.json_admitted_members
            ],
            "json_content_sha256": self.json_content_sha256,
            "json_parsed_at_utc": utc_text(self.json_parsed_at_utc),
            "json_parser_version": self.json_parser_version,
            "json_quarantine_member_receipt_ids": list(
                self.json_quarantine_member_receipt_ids
            ),
            "json_quarantine_record_count": self.json_quarantine_record_count,
            "json_raw_record_count": self.json_raw_record_count,
            "json_retrieved_at_utc": utc_text(self.json_retrieved_at_utc),
            "manifest_declared_admitted_standard_count": (
                self.manifest_declared_admitted_standard_count
            ),
            "month": self.month,
            "pgn_acquisition_id": self.pgn_acquisition_id,
            "pgn_admitted_members": [
                {"record_number": number, "source_game_id": source_game_id}
                for number, source_game_id in self.pgn_admitted_members
            ],
            "pgn_content_sha256": self.pgn_content_sha256,
            "pgn_parsed_at_utc": utc_text(self.pgn_parsed_at_utc),
            "pgn_parser_version": self.pgn_parser_version,
            "pgn_quarantine_member_receipt_ids": list(
                self.pgn_quarantine_member_receipt_ids
            ),
            "pgn_quarantine_record_count": self.pgn_quarantine_record_count,
            "pgn_raw_record_count": self.pgn_raw_record_count,
            "pgn_retrieved_at_utc": utc_text(self.pgn_retrieved_at_utc),
            "quarantine_source_game_ids": list(self.quarantine_source_game_ids),
            "quarantine_stable_game_count": self.quarantine_stable_game_count,
            "source_bundle_id": self.source_bundle_id,
            "source_classifier_version": self.source_classifier_version,
            "trust_contract_version": self.trust_contract_version,
            "year": self.year,
        }

    @property
    def _bundle_lineage_id(self) -> str:
        self.__post_init__()
        return semantic_id(
            QUARANTINE_BUNDLE_LINEAGE_VERSION, self._content_mapping()
        )

    def _mapping(self) -> dict[str, object]:
        return {"bundle_lineage_id": self._bundle_lineage_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class CohortPortableQuarantineExclusionV1:
    source_game_id: str
    canonical_game_url: str
    source_presence: str
    source_reason_code: str
    normalized_variant: str
    embedded_pgn_state: str
    opposite_source_absence_rule: str
    resolution_code: str
    event_start_status: str
    downstream_disposition: str
    supporting_member_receipt_ids: tuple[str, ...]
    supporting_bundle_lineage_ids: tuple[str, ...]
    contract_version: str = PORTABLE_QUARANTINE_EXCLUSION_VERSION

    def __post_init__(self) -> None:
        _identifier(
            self.source_game_id,
            "portable exclusion source game",
            prefix="chesscom-game-v1",
        )
        _text(self.canonical_game_url, "portable exclusion canonical URL")
        if self.source_game_id != semantic_id(
            "chesscom-game-v1", {"canonical_game_url": self.canonical_game_url}
        ):
            raise CohortSourceQuarantineError("portable exclusion identity is inconsistent")
        expected = {
            "source_presence": "json_only",
            "source_reason_code": "nonstandard_json_rules",
            "normalized_variant": "bughouse",
            "embedded_pgn_state": "absent",
            "opposite_source_absence_rule": (
                "complete-exact-pgn-month-source-game-id-absence-v1"
            ),
            "resolution_code": "resolved-json-only-bughouse-source-exclusion-v1",
            "event_start_status": "unavailable",
            "downstream_disposition": (
                "source-quarantine-exclusion-only-zero-board-rows-v1"
            ),
            "contract_version": PORTABLE_QUARANTINE_EXCLUSION_VERSION,
        }
        for name, value in expected.items():
            actual = getattr(self, name)
            if type(actual) is not str or actual != value:
                raise CohortSourceQuarantineError(f"portable exclusion {name} is unsupported")
        _canonical_ids(
            self.supporting_member_receipt_ids,
            "portable exclusion member receipts",
            maximum=MAX_QUARANTINE_MEMBERS,
            prefix=QUARANTINE_MEMBER_VERSION,
            nonempty=True,
        )
        _canonical_ids(
            self.supporting_bundle_lineage_ids,
            "portable exclusion bundle lineages",
            maximum=MAX_QUARANTINE_BUNDLES,
            prefix=QUARANTINE_BUNDLE_LINEAGE_VERSION,
            nonempty=True,
        )

    def _portable_content_mapping(self) -> dict[str, object]:
        return {
            "canonical_game_url": self.canonical_game_url,
            "contract_version": self.contract_version,
            "downstream_disposition": self.downstream_disposition,
            "embedded_pgn_state": self.embedded_pgn_state,
            "event_start_status": self.event_start_status,
            "normalized_variant": self.normalized_variant,
            "opposite_source_absence_rule": self.opposite_source_absence_rule,
            "resolution_code": self.resolution_code,
            "source_game_id": self.source_game_id,
            "source_presence": self.source_presence,
            "source_reason_code": self.source_reason_code,
        }

    @property
    def _portable_exclusion_id(self) -> str:
        self.__post_init__()
        return semantic_id(
            PORTABLE_QUARANTINE_EXCLUSION_VERSION,
            self._portable_content_mapping(),
        )

    def _mapping(self) -> dict[str, object]:
        return {
            "portable_exclusion_id": self._portable_exclusion_id,
            **self._portable_content_mapping(),
            "supporting_bundle_lineage_ids": list(self.supporting_bundle_lineage_ids),
            "supporting_member_receipt_ids": list(self.supporting_member_receipt_ids),
        }


@dataclass(frozen=True, slots=True)
class CohortUnresolvedQuarantineRecordV1:
    source_game_id: str
    canonical_game_url: str
    source_presence: str
    observed_reason_codes: tuple[str, ...]
    observed_normalized_variants: tuple[str, ...]
    unresolved_reason_code: str
    supporting_member_receipt_ids: tuple[str, ...]
    supporting_bundle_lineage_ids: tuple[str, ...]
    contract_version: str = UNRESOLVED_QUARANTINE_RECORD_VERSION

    def __post_init__(self) -> None:
        _identifier(
            self.source_game_id,
            "unresolved quarantine source game",
            prefix="chesscom-game-v1",
        )
        _text(self.canonical_game_url, "unresolved quarantine canonical URL")
        if self.source_game_id != semantic_id(
            "chesscom-game-v1", {"canonical_game_url": self.canonical_game_url}
        ):
            raise CohortSourceQuarantineError("unresolved quarantine identity is inconsistent")
        if type(self.source_presence) is not str or self.source_presence not in _SOURCE_PRESENCE:
            raise CohortSourceQuarantineError("unresolved source presence is unsupported")
        _canonical_texts(
            self.observed_reason_codes,
            "unresolved observed reasons",
            maximum=8,
        )
        _canonical_texts(
            self.observed_normalized_variants,
            "unresolved observed variants",
            maximum=8,
        )
        if (
            type(self.unresolved_reason_code) is not str
            or self.unresolved_reason_code not in _UNRESOLVED_REASONS
        ):
            raise CohortSourceQuarantineError("unresolved reason code is unsupported")
        _canonical_ids(
            self.supporting_member_receipt_ids,
            "unresolved member receipts",
            maximum=MAX_QUARANTINE_MEMBERS,
            prefix=QUARANTINE_MEMBER_VERSION,
            nonempty=True,
        )
        _canonical_ids(
            self.supporting_bundle_lineage_ids,
            "unresolved bundle lineages",
            maximum=MAX_QUARANTINE_BUNDLES,
            prefix=QUARANTINE_BUNDLE_LINEAGE_VERSION,
            nonempty=True,
        )
        if type(self.contract_version) is not str or self.contract_version != UNRESOLVED_QUARANTINE_RECORD_VERSION:
            raise CohortSourceQuarantineError("unresolved quarantine version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "canonical_game_url": self.canonical_game_url,
            "contract_version": self.contract_version,
            "observed_normalized_variants": list(self.observed_normalized_variants),
            "observed_reason_codes": list(self.observed_reason_codes),
            "source_game_id": self.source_game_id,
            "source_presence": self.source_presence,
            "supporting_bundle_lineage_ids": list(self.supporting_bundle_lineage_ids),
            "supporting_member_receipt_ids": list(self.supporting_member_receipt_ids),
            "unresolved_reason_code": self.unresolved_reason_code,
        }

    @property
    def _unresolved_record_id(self) -> str:
        self.__post_init__()
        return semantic_id(
            UNRESOLVED_QUARANTINE_RECORD_VERSION, self._content_mapping()
        )

    def _mapping(self) -> dict[str, object]:
        return {"unresolved_record_id": self._unresolved_record_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class CohortSourceQuarantineCoverageV1:
    bundle_lineage_count: int
    admitted_standard_lineage_count: int
    unique_admitted_standard_game_count: int
    json_raw_record_count: int
    pgn_raw_record_count: int
    raw_member_row_count: int
    paired_admitted_raw_member_row_count: int
    json_quarantine_member_count: int
    pgn_quarantine_member_count: int
    quarantine_member_receipt_count: int
    quarantine_stable_group_count: int
    quarantine_lineage_occurrence_count: int
    duplicate_quarantine_lineage_count: int
    resolved_exclusion_count: int
    resolved_lineage_occurrence_count: int
    fatal_unresolved_record_count: int
    unresolved_lineage_occurrence_count: int
    source_universe_v2_input_status: str
    contract_version: str = QUARANTINE_COVERAGE_VERSION

    def __post_init__(self) -> None:
        for name, maximum in (
            ("bundle_lineage_count", MAX_QUARANTINE_BUNDLES),
            ("admitted_standard_lineage_count", MAX_ADMITTED_STANDARD_LINEAGES),
            ("unique_admitted_standard_game_count", MAX_ADMITTED_STANDARD_LINEAGES),
            ("json_raw_record_count", MAX_RAW_MEMBER_ROWS),
            ("pgn_raw_record_count", MAX_RAW_MEMBER_ROWS),
            ("raw_member_row_count", MAX_RAW_MEMBER_ROWS),
            ("paired_admitted_raw_member_row_count", MAX_RAW_MEMBER_ROWS),
            ("json_quarantine_member_count", MAX_QUARANTINE_MEMBERS),
            ("pgn_quarantine_member_count", MAX_QUARANTINE_MEMBERS),
            ("quarantine_member_receipt_count", MAX_QUARANTINE_MEMBERS),
            ("quarantine_stable_group_count", MAX_QUARANTINE_GROUPS),
            ("quarantine_lineage_occurrence_count", MAX_QUARANTINE_MEMBERS),
            ("duplicate_quarantine_lineage_count", MAX_QUARANTINE_MEMBERS),
            ("resolved_exclusion_count", MAX_QUARANTINE_GROUPS),
            ("resolved_lineage_occurrence_count", MAX_QUARANTINE_MEMBERS),
            ("fatal_unresolved_record_count", MAX_QUARANTINE_GROUPS),
            ("unresolved_lineage_occurrence_count", MAX_QUARANTINE_MEMBERS),
        ):
            minimum = 1 if name == "bundle_lineage_count" else 0
            _integer(getattr(self, name), name, minimum=minimum, maximum=maximum)
        if (
            self.raw_member_row_count
            != self.json_raw_record_count + self.pgn_raw_record_count
            or self.paired_admitted_raw_member_row_count
            != 2 * self.admitted_standard_lineage_count
            or self.quarantine_member_receipt_count
            != self.json_quarantine_member_count + self.pgn_quarantine_member_count
            or self.raw_member_row_count
            != self.paired_admitted_raw_member_row_count
            + self.quarantine_member_receipt_count
            or self.duplicate_quarantine_lineage_count
            != self.quarantine_lineage_occurrence_count
            - self.quarantine_stable_group_count
            or self.resolved_exclusion_count + self.fatal_unresolved_record_count
            != self.quarantine_stable_group_count
            or self.resolved_lineage_occurrence_count
            + self.unresolved_lineage_occurrence_count
            != self.quarantine_lineage_occurrence_count
        ):
            raise CohortSourceQuarantineError("quarantine coverage is not conserved")
        expected_status = (
            "ready" if self.fatal_unresolved_record_count == 0 else "blocked"
        )
        if (
            type(self.source_universe_v2_input_status) is not str
            or self.source_universe_v2_input_status != expected_status
        ):
            raise CohortSourceQuarantineError("source-universe v2 input status is inexact")
        if type(self.contract_version) is not str or self.contract_version != QUARANTINE_COVERAGE_VERSION:
            raise CohortSourceQuarantineError("quarantine coverage version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    @property
    def _coverage_id(self) -> str:
        self.__post_init__()
        return semantic_id(QUARANTINE_COVERAGE_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"coverage_id": self._coverage_id, **self._content_mapping()}


def _claim_boundary() -> dict[str, object]:
    return {
        "artifact_kind": "authenticated-fresh-raw-source-quarantine-resolution-audit",
        "adapter_exclusion_reclassification_performed": False,
        "board_structure_rows_emitted": 0,
        "calibration_rows_constructed": False,
        "coefficients_fitted": False,
        "database_writes": 0,
        "engine_evaluations_read": 0,
        "engine_processes_started": 0,
        "event_start_clocks_projected": False,
        "feature_or_history_evidence_emitted": False,
        "full_manifest_source_set_replayed": True,
        "game_outcomes_or_ratings_projected": False,
        "holdout_consumed": False,
        "local_paths_or_raw_payloads_projected": False,
        "matchup_scores_or_probabilities_emitted": False,
        "nested_content_ids_are_structural_not_replay_validated_public_claims": True,
        "network_requests": 0,
        "operational_availability_claimed": False,
        "real_person_or_fide_identity_inferred": False,
        "resolution_publication_clock_bound": False,
        "resolved_rows_are_paired_games": False,
        "resolved_rows_are_source_asymmetric_exclusions_only": True,
        "silent_quarantine_drop_or_zero_relabel_authorized": False,
        "source_universe_v1_modified": False,
        "source_universe_v2_requires_zero_fatal_unresolved_records": True,
    }


@dataclass(frozen=True, slots=True)
class CohortSourceQuarantineReceiptV1:
    cohort_key: str
    tracked_player_ids: tuple[str, ...]
    policy: CohortSourceQuarantinePolicyV1
    bundle_lineages: tuple[CohortQuarantineBundleLineageV1, ...]
    member_receipts: tuple[ChessComQuarantineMemberReceiptV1, ...]
    resolved_exclusions: tuple[CohortPortableQuarantineExclusionV1, ...]
    unresolved_records: tuple[CohortUnresolvedQuarantineRecordV1, ...]
    coverage: CohortSourceQuarantineCoverageV1
    resolution_publication_status: str
    resolution_published_at_utc: None
    operational_available_at_utc: None
    manifest_path: Path = field(repr=False, compare=False)
    contract_version: str = QUARANTINE_RECEIPT_VERSION

    def __post_init__(self) -> None:
        _text(self.cohort_key, "quarantine cohort key", maximum=128)
        players = _canonical_ids(
            self.tracked_player_ids,
            "quarantine tracked players",
            maximum=MAX_COHORT_PLAYERS,
            nonempty=True,
        )
        _validated_instance(self.policy, CohortSourceQuarantinePolicyV1, "quarantine policy")
        if (
            not isinstance(self.manifest_path, Path)
            or not self.manifest_path.is_absolute()
            or self.manifest_path != self.manifest_path.resolve(strict=False)
        ):
            raise CohortSourceQuarantineError("manifest path must be canonical absolute")
        if (
            type(self.bundle_lineages) is not tuple
            or not 1 <= len(self.bundle_lineages) <= self.policy.maximum_bundles
        ):
            raise CohortSourceQuarantineError("quarantine bundle lineages exceed policy")
        if type(self.member_receipts) is not tuple or len(self.member_receipts) > self.policy.maximum_quarantine_members:
            raise CohortSourceQuarantineError("quarantine members exceed policy")
        if type(self.resolved_exclusions) is not tuple or len(self.resolved_exclusions) > self.policy.maximum_quarantine_groups:
            raise CohortSourceQuarantineError("resolved exclusions exceed policy")
        if type(self.unresolved_records) is not tuple or len(self.unresolved_records) > self.policy.maximum_quarantine_groups:
            raise CohortSourceQuarantineError("unresolved records exceed policy")
        for item in self.bundle_lineages:
            _validated_instance(item, CohortQuarantineBundleLineageV1, "quarantine bundle lineage")
        for item in self.member_receipts:
            _validated_instance(item, ChessComQuarantineMemberReceiptV1, "quarantine member")
        for item in self.resolved_exclusions:
            _validated_instance(item, CohortPortableQuarantineExclusionV1, "resolved exclusion")
        for item in self.unresolved_records:
            _validated_instance(item, CohortUnresolvedQuarantineRecordV1, "unresolved record")
        expected_lineages = tuple(
            sorted(
                self.bundle_lineages,
                key=lambda item: (
                    item.cohort_player_id,
                    item.year,
                    item.month,
                    item.source_bundle_id,
                ),
            )
        )
        if self.bundle_lineages != expected_lineages or len(
            {item._bundle_lineage_id for item in self.bundle_lineages}
        ) != len(self.bundle_lineages):
            raise CohortSourceQuarantineError("bundle lineages are not canonical and unique")
        response_order = {"month_json": 0, "month_pgn": 1}
        expected_members = tuple(
            sorted(
                self.member_receipts,
                key=lambda item: (
                    item.cohort_player_id,
                    item.year,
                    item.month,
                    item.source_bundle_id,
                    response_order[item.response_kind],
                    item.record_number,
                    item.source_game_id,
                ),
            )
        )
        if self.member_receipts != expected_members or len(
            {item._member_receipt_id for item in self.member_receipts}
        ) != len(self.member_receipts):
            raise CohortSourceQuarantineError("member receipts are not canonical and unique")
        if self.resolved_exclusions != tuple(
            sorted(self.resolved_exclusions, key=lambda item: item.source_game_id)
        ) or len({item.source_game_id for item in self.resolved_exclusions}) != len(self.resolved_exclusions):
            raise CohortSourceQuarantineError("resolved exclusions are not canonical and unique")
        if self.unresolved_records != tuple(
            sorted(self.unresolved_records, key=lambda item: item.source_game_id)
        ) or len({item.source_game_id for item in self.unresolved_records}) != len(self.unresolved_records):
            raise CohortSourceQuarantineError("unresolved records are not canonical and unique")
        resolved_ids = {item.source_game_id for item in self.resolved_exclusions}
        unresolved_ids = {item.source_game_id for item in self.unresolved_records}
        if resolved_ids & unresolved_ids:
            raise CohortSourceQuarantineError("resolved and unresolved quarantine overlap")
        lineages = {item._bundle_lineage_id: item for item in self.bundle_lineages}
        members = {item._member_receipt_id: item for item in self.member_receipts}
        used_members: set[str] = set()
        admitted_ids: set[str] = set()
        for lineage in self.bundle_lineages:
            if lineage.cohort_player_id not in players:
                raise CohortSourceQuarantineError("lineage player is outside cohort")
            admitted_ids.update(item[1] for item in lineage.json_admitted_members)
            ids_for_lineage: set[str] = set()
            ordinal_by_kind: dict[str, set[int]] = {
                "month_json": {item[0] for item in lineage.json_admitted_members},
                "month_pgn": {item[0] for item in lineage.pgn_admitted_members},
            }
            for response_kind, receipt_ids in (
                ("month_json", lineage.json_quarantine_member_receipt_ids),
                ("month_pgn", lineage.pgn_quarantine_member_receipt_ids),
            ):
                for receipt_id in receipt_ids:
                    member = members.get(receipt_id)
                    if (
                        member is None
                        or member.response_kind != response_kind
                        or member.cohort_player_id != lineage.cohort_player_id
                        or member.year != lineage.year
                        or member.month != lineage.month
                        or member.source_bundle_id != lineage.source_bundle_id
                        or member.acquisition_id
                        != (
                            lineage.json_acquisition_id
                            if response_kind == "month_json"
                            else lineage.pgn_acquisition_id
                        )
                    ):
                        raise CohortSourceQuarantineError("member and bundle lineage provenance differ")
                    if member.record_number in ordinal_by_kind[response_kind]:
                        raise CohortSourceQuarantineError("raw member ordinal is repeated")
                    ordinal_by_kind[response_kind].add(member.record_number)
                    ids_for_lineage.add(member.source_game_id)
                    used_members.add(receipt_id)
            if ordinal_by_kind["month_json"] != set(range(1, lineage.json_raw_record_count + 1)) or ordinal_by_kind["month_pgn"] != set(range(1, lineage.pgn_raw_record_count + 1)):
                raise CohortSourceQuarantineError("raw member ordinal space is incomplete")
            if ids_for_lineage != set(lineage.quarantine_source_game_ids):
                raise CohortSourceQuarantineError("lineage quarantine stable IDs are inexact")
        if used_members != set(members):
            raise CohortSourceQuarantineError("quarantine member coverage is incomplete")
        quarantine_ids = {item.source_game_id for item in self.member_receipts}
        if admitted_ids & quarantine_ids:
            raise CohortSourceQuarantineError("admitted and quarantine stable IDs collide")
        if resolved_ids | unresolved_ids != quarantine_ids:
            raise CohortSourceQuarantineError("quarantine decision partition is incomplete")
        lineage_id_by_source = {
            (item.cohort_player_id, item.source_bundle_id): item._bundle_lineage_id
            for item in self.bundle_lineages
        }
        for decision in (*self.resolved_exclusions, *self.unresolved_records):
            support_members = tuple(members.get(item) for item in decision.supporting_member_receipt_ids)
            support_lineages = tuple(lineages.get(item) for item in decision.supporting_bundle_lineage_ids)
            if any(item is None for item in support_members) or any(item is None for item in support_lineages):
                raise CohortSourceQuarantineError("quarantine decision references unknown support")
            typed_members = tuple(item for item in support_members if item is not None)
            if (
                {item.source_game_id for item in typed_members} != {decision.source_game_id}
                or {item.canonical_game_url for item in typed_members} != {decision.canonical_game_url}
                or {
                    lineage_id_by_source.get(
                        (item.cohort_player_id, item.source_bundle_id)
                    )
                    for item in typed_members
                } != set(decision.supporting_bundle_lineage_ids)
            ):
                raise CohortSourceQuarantineError("quarantine decision support is not exact")
        _validated_instance(self.coverage, CohortSourceQuarantineCoverageV1, "quarantine coverage")
        expected_coverage = _coverage(
            self.bundle_lineages,
            self.member_receipts,
            self.resolved_exclusions,
            self.unresolved_records,
        )
        if self.coverage != expected_coverage:
            raise CohortSourceQuarantineError("quarantine coverage differs from exact content")
        if (
            type(self.resolution_publication_status) is not str
            or self.resolution_publication_status != "unbound"
            or self.resolution_published_at_utc is not None
            or self.operational_available_at_utc is not None
        ):
            raise CohortSourceQuarantineError("quarantine publication clock claim is unsupported")
        if type(self.contract_version) is not str or self.contract_version != QUARANTINE_RECEIPT_VERSION:
            raise CohortSourceQuarantineError("quarantine receipt version is unsupported")
        _, raw = _identified_canonical_json_bytes(
            QUARANTINE_RECEIPT_VERSION,
            "receipt_id",
            self._unchecked_content_mapping(),
        )
        if len(raw) > self.policy.maximum_receipt_bytes:
            raise CohortSourceQuarantineError("quarantine receipt exceeds byte bound")

    def _unchecked_content_mapping(self) -> dict[str, object]:
        return {
            "bundle_lineages": [item._mapping() for item in self.bundle_lineages],
            "claim_boundary": _claim_boundary(),
            "cohort_key": self.cohort_key,
            "contract_version": self.contract_version,
            "coverage": self.coverage._mapping(),
            "member_receipts": [item._mapping() for item in self.member_receipts],
            "operational_available_at_utc": self.operational_available_at_utc,
            "policy": self.policy.to_mapping(),
            "resolution_publication_status": self.resolution_publication_status,
            "resolution_published_at_utc": self.resolution_published_at_utc,
            "resolved_exclusions": [item._mapping() for item in self.resolved_exclusions],
            "tracked_player_ids": list(self.tracked_player_ids),
            "unresolved_records": [item._mapping() for item in self.unresolved_records],
        }

    def _validated_content_mapping(self) -> dict[str, object]:
        try:
            self.__post_init__()
            rebuilt = _build_cohort_source_quarantine_receipt_from_file(
                self.manifest_path,
                policy=self.policy,
            )
            current = self._unchecked_content_mapping()
            _, current_bytes = _identified_canonical_json_bytes(
                QUARANTINE_RECEIPT_VERSION, "receipt_id", current
            )
            _, rebuilt_bytes = _identified_canonical_json_bytes(
                QUARANTINE_RECEIPT_VERSION,
                "receipt_id",
                rebuilt._unchecked_content_mapping(),
            )
            if current_bytes != rebuilt_bytes:
                raise CohortSourceQuarantineError(
                    "quarantine receipt differs from complete fresh source replay"
                )
            return current
        except CohortSourceQuarantineError:
            raise
        except (AttributeError, KeyError, StopIteration, TypeError, ValueError) as exc:
            raise CohortSourceQuarantineError("quarantine receipt is structurally invalid") from exc

    @property
    def receipt_id(self) -> str:
        return semantic_id(
            QUARANTINE_RECEIPT_VERSION, self._validated_content_mapping()
        )

    def to_mapping(self) -> dict[str, object]:
        content = self._validated_content_mapping()
        return {"receipt_id": semantic_id(QUARANTINE_RECEIPT_VERSION, content), **content}


def _coverage(
    lineages: tuple[CohortQuarantineBundleLineageV1, ...],
    members: tuple[ChessComQuarantineMemberReceiptV1, ...],
    resolved: tuple[CohortPortableQuarantineExclusionV1, ...],
    unresolved: tuple[CohortUnresolvedQuarantineRecordV1, ...],
) -> CohortSourceQuarantineCoverageV1:
    admitted_ids = {
        source_game_id
        for lineage in lineages
        for _, source_game_id in lineage.json_admitted_members
    }
    occurrences = sum(item.quarantine_stable_game_count for item in lineages)
    resolved_occurrences = sum(len(item.supporting_bundle_lineage_ids) for item in resolved)
    unresolved_occurrences = sum(
        len(item.supporting_bundle_lineage_ids) for item in unresolved
    )
    admitted_lineages = sum(item.admitted_standard_count for item in lineages)
    json_raw = sum(item.json_raw_record_count for item in lineages)
    pgn_raw = sum(item.pgn_raw_record_count for item in lineages)
    json_quarantine = sum(item.json_quarantine_record_count for item in lineages)
    pgn_quarantine = sum(item.pgn_quarantine_record_count for item in lineages)
    stable_groups = len({item.source_game_id for item in members})
    return CohortSourceQuarantineCoverageV1(
        bundle_lineage_count=len(lineages),
        admitted_standard_lineage_count=admitted_lineages,
        unique_admitted_standard_game_count=len(admitted_ids),
        json_raw_record_count=json_raw,
        pgn_raw_record_count=pgn_raw,
        raw_member_row_count=json_raw + pgn_raw,
        paired_admitted_raw_member_row_count=2 * admitted_lineages,
        json_quarantine_member_count=json_quarantine,
        pgn_quarantine_member_count=pgn_quarantine,
        quarantine_member_receipt_count=len(members),
        quarantine_stable_group_count=stable_groups,
        quarantine_lineage_occurrence_count=occurrences,
        duplicate_quarantine_lineage_count=occurrences - stable_groups,
        resolved_exclusion_count=len(resolved),
        resolved_lineage_occurrence_count=resolved_occurrences,
        fatal_unresolved_record_count=len(unresolved),
        unresolved_lineage_occurrence_count=unresolved_occurrences,
        source_universe_v2_input_status=("ready" if not unresolved else "blocked"),
    )


def _read_routing_replay(
    database_path: Path,
    *,
    username: str,
    bundle_id: str,
) -> object:
    try:
        from probability_lab.chesscom_inventory import (
            ChessComInventoryError,
            _read_trusted_chesscom_bundle_quarantine_routing,
        )

        return _read_trusted_chesscom_bundle_quarantine_routing(
            database_path,
            username=username,
            bundle_id=bundle_id,
        )
    except ChessComInventoryError as exc:
        raise CohortSourceQuarantineError(
            "exact bundle quarantine routing replay failed"
        ) from exc


def _routing_types() -> tuple[type, type, type, type, type, type]:
    from probability_lab.chesscom_inventory import (
        TrustedChessComBundleInventory,
        TrustedChessComMonthBundle,
        _TrustedChessComBundleQuarantineRouting,
        _TrustedChessComBundleQuarantineRoutingReplay,
    )
    from probability_lab.chesscom_variant_quarantine import (
        _JsonQuarantineRoutingFact,
        _PgnQuarantineRoutingFact,
    )

    return (
        _TrustedChessComBundleQuarantineRoutingReplay,
        _TrustedChessComBundleQuarantineRouting,
        TrustedChessComBundleInventory,
        TrustedChessComMonthBundle,
        _JsonQuarantineRoutingFact,
        _PgnQuarantineRoutingFact,
    )


def _source_generation(
    database_path: Path,
    *,
    json_content_hash: str,
    pgn_content_hash: str,
) -> object:
    try:
        return _performance_source_generation(
            database_path,
            json_content_hash=json_content_hash,
            pgn_content_hash=pgn_content_hash,
        )
    except (PerformanceTrustError, OSError, TypeError, ValueError) as exc:
        raise CohortSourceQuarantineError("source generation binding failed") from exc


def _member_from_fact(
    fact: object,
    *,
    fact_type: type,
    response_kind: str,
    cohort_player_id: str,
    year: int,
    month: int,
    source_bundle_id: str,
    acquisition_id: str,
    content_sha256: str,
    parser_version: str,
    retrieved_at_utc: datetime,
    parsed_at_utc: datetime,
) -> ChessComQuarantineMemberReceiptV1:
    if type(fact) is not fact_type:
        raise CohortSourceQuarantineError("raw routing fact has an unexpected type")
    try:
        players = tuple(
            sorted(
                (
                    (_text(color, "raw routing player color"), _identifier(player, "raw routing player"))
                    for color, player in fact.player_ids_by_color
                ),
                key=lambda item: item[0],
            )
        )
        if response_kind == "month_json":
            embedded_state = fact.embedded_pgn_state
            embedded_sha = fact.embedded_pgn_sha256
        else:
            embedded_state = "not_applicable"
            embedded_sha = None
        return ChessComQuarantineMemberReceiptV1(
            cohort_player_id=cohort_player_id,
            year=year,
            month=month,
            source_bundle_id=source_bundle_id,
            response_kind=response_kind,
            acquisition_id=acquisition_id,
            content_sha256=content_sha256,
            parser_version=parser_version,
            retrieved_at_utc=retrieved_at_utc,
            parsed_at_utc=parsed_at_utc,
            record_number=fact.record_number,
            source_game_id=fact.source_game_id,
            canonical_game_url=fact.canonical_game_url,
            reason_code=fact.reason_code,
            normalized_variant=fact.normalized_variant,
            player_ids_by_color=players,
            record_commitment_sha256=fact.raw_record_hash,
            record_commitment_rule=fact.record_commitment_rule,
            embedded_pgn_state=embedded_state,
            embedded_pgn_sha256=embedded_sha,
        )
    except CohortSourceQuarantineError:
        raise
    except (AttributeError, TypeError, ValueError) as exc:
        raise CohortSourceQuarantineError("raw routing fact is malformed") from exc


def _source_presence(
    *,
    json_present: bool,
    pgn_present: bool,
) -> str:
    if json_present and pgn_present:
        return "json_and_pgn"
    if json_present:
        return "json_only"
    if pgn_present:
        return "pgn_only"
    raise CohortSourceQuarantineError("quarantine group has no source member")


def _partition_quarantine_groups(
    members: tuple[ChessComQuarantineMemberReceiptV1, ...],
    lineages: tuple[CohortQuarantineBundleLineageV1, ...],
    *,
    policy: CohortSourceQuarantinePolicyV1,
) -> tuple[
    tuple[CohortPortableQuarantineExclusionV1, ...],
    tuple[CohortUnresolvedQuarantineRecordV1, ...],
]:
    identified_lineages = tuple(
        (item._bundle_lineage_id, item) for item in lineages
    )
    lineage_by_id = dict(identified_lineages)
    lineage_id_by_key = {
        (item.cohort_player_id, item.source_bundle_id): lineage_id
        for lineage_id, item in identified_lineages
    }
    if (
        len(lineage_id_by_key) != len(lineages)
        or len(lineage_by_id) != len(lineages)
    ):
        raise CohortSourceQuarantineError("quarantine bundle lineages are ambiguous")
    admitted_ids_by_lineage = {
        lineage_id: frozenset(
            source_game_id
            for _, source_game_id in (
                *item.json_admitted_members,
                *item.pgn_admitted_members,
            )
        )
        for lineage_id, item in identified_lineages
    }
    pgn_admitted_ids_by_lineage = {
        lineage_id: frozenset(
            source_game_id for _, source_game_id in item.pgn_admitted_members
        )
        for lineage_id, item in identified_lineages
    }
    pgn_quarantine_ids_by_lineage: dict[str, set[str]] = {
        lineage_id: set() for lineage_id, _ in identified_lineages
    }
    grouped: dict[str, list[ChessComQuarantineMemberReceiptV1]] = {}
    for item in members:
        lineage_id = lineage_id_by_key.get(
            (item.cohort_player_id, item.source_bundle_id)
        )
        if lineage_id is None:
            raise CohortSourceQuarantineError("quarantine member lacks bundle lineage")
        grouped.setdefault(item.source_game_id, []).append(item)
        if item.response_kind == "month_pgn":
            pgn_quarantine_ids_by_lineage[lineage_id].add(item.source_game_id)
    resolved: list[CohortPortableQuarantineExclusionV1] = []
    unresolved: list[CohortUnresolvedQuarantineRecordV1] = []
    for source_game_id in sorted(grouped):
        rows = tuple(grouped[source_game_id])
        urls = {item.canonical_game_url for item in rows}
        player_facts = {item.player_ids_by_color for item in rows}
        if len(urls) != 1 or len(player_facts) != 1:
            raise CohortSourceQuarantineError(
                "duplicate quarantine source-neutral facts disagree"
            )
        lineage_rows: dict[str, list[ChessComQuarantineMemberReceiptV1]] = {}
        for row in rows:
            lineage_id = lineage_id_by_key.get(
                (row.cohort_player_id, row.source_bundle_id)
            )
            if lineage_id is None:
                raise CohortSourceQuarantineError("quarantine member lacks bundle lineage")
            lineage_rows.setdefault(lineage_id, []).append(row)
        presences: set[str] = set()
        for lineage_id, lineage_members in lineage_rows.items():
            lineage = lineage_by_id.get(lineage_id)
            if lineage is None:
                raise CohortSourceQuarantineError(
                    "quarantine member lacks exact bundle lineage"
                )
            json_rows = tuple(item for item in lineage_members if item.response_kind == "month_json")
            pgn_rows = tuple(item for item in lineage_members if item.response_kind == "month_pgn")
            if len(json_rows) > 1 or len(pgn_rows) > 1:
                raise CohortSourceQuarantineError("bundle repeats a quarantine stable game")
            if source_game_id in admitted_ids_by_lineage[lineage_id]:
                raise CohortSourceQuarantineError("admitted and quarantine game collide")
            presences.add(
                _source_presence(json_present=bool(json_rows), pgn_present=bool(pgn_rows))
            )
        if len(presences) != 1:
            raise CohortSourceQuarantineError("duplicate quarantine source presence disagrees")
        presence = next(iter(presences))
        for response_kind in _RESPONSE_KINDS:
            same_kind = tuple(item for item in rows if item.response_kind == response_kind)
            if same_kind and (
                len({item.reason_code for item in same_kind}) != 1
                or len({item.normalized_variant for item in same_kind}) != 1
                or len({item.embedded_pgn_state for item in same_kind}) != 1
            ):
                raise CohortSourceQuarantineError(
                    "duplicate quarantine routing facts disagree"
                )
        support_member_ids = tuple(sorted(item._member_receipt_id for item in rows))
        support_lineage_ids = tuple(sorted(lineage_rows))
        reason_codes = tuple(sorted({item.reason_code for item in rows}))
        variants = tuple(
            sorted(
                {
                    item.normalized_variant
                    for item in rows
                    if item.normalized_variant is not None
                }
            )
        )
        json_rows = tuple(item for item in rows if item.response_kind == "month_json")
        unresolved_reason: str | None = None
        if presence != policy.required_source_presence:
            unresolved_reason = "unsupported-source-presence"
        elif any(item.reason_code != policy.approved_reason_code for item in json_rows):
            unresolved_reason = "unsupported-reason-code"
        elif any(item.normalized_variant != policy.approved_normalized_variant for item in json_rows):
            unresolved_reason = "unsupported-normalized-variant"
        elif any(item.embedded_pgn_state != policy.required_embedded_pgn_state for item in json_rows):
            unresolved_reason = "embedded-json-pgn-not-absent"
        elif any(
            source_game_id in pgn_admitted_ids_by_lineage[lineage_id]
            or source_game_id in pgn_quarantine_ids_by_lineage[lineage_id]
            for lineage_id in (
                lineage_id_by_key[
                    (item.cohort_player_id, item.source_bundle_id)
                ]
                for item in json_rows
            )
        ):
            unresolved_reason = "opposite-pgn-absence-not-proven"
        canonical_url = next(iter(urls))
        if unresolved_reason is None:
            resolved.append(
                CohortPortableQuarantineExclusionV1(
                    source_game_id=source_game_id,
                    canonical_game_url=canonical_url,
                    source_presence="json_only",
                    source_reason_code=policy.approved_reason_code,
                    normalized_variant=policy.approved_normalized_variant,
                    embedded_pgn_state=policy.required_embedded_pgn_state,
                    opposite_source_absence_rule=policy.opposite_source_absence_rule,
                    resolution_code="resolved-json-only-bughouse-source-exclusion-v1",
                    event_start_status="unavailable",
                    downstream_disposition=(
                        "source-quarantine-exclusion-only-zero-board-rows-v1"
                    ),
                    supporting_member_receipt_ids=support_member_ids,
                    supporting_bundle_lineage_ids=support_lineage_ids,
                )
            )
        else:
            unresolved.append(
                CohortUnresolvedQuarantineRecordV1(
                    source_game_id=source_game_id,
                    canonical_game_url=canonical_url,
                    source_presence=presence,
                    observed_reason_codes=reason_codes,
                    observed_normalized_variants=variants,
                    unresolved_reason_code=unresolved_reason,
                    supporting_member_receipt_ids=support_member_ids,
                    supporting_bundle_lineage_ids=support_lineage_ids,
                )
            )
    return tuple(resolved), tuple(unresolved)


def _build_cohort_source_quarantine_receipt_from_file(
    manifest_path: Path,
    *,
    policy: CohortSourceQuarantinePolicyV1,
) -> CohortSourceQuarantineReceiptV1:
    if type(policy) is not CohortSourceQuarantinePolicyV1:
        raise CohortSourceQuarantineError("quarantine builder requires exact typed policy")
    _validated_instance(policy, CohortSourceQuarantinePolicyV1, "quarantine policy")
    if (
        not isinstance(manifest_path, Path)
        or not manifest_path.is_absolute()
        or manifest_path != manifest_path.resolve(strict=False)
    ):
        raise CohortSourceQuarantineError("manifest path must be canonical absolute")
    try:
        manifest = load_cohort_manifest(manifest_path)
        initial_manifest = render_cohort_manifest(manifest)
    except (DomainValidationError, OSError) as exc:
        raise CohortSourceQuarantineError("cohort manifest replay failed") from exc
    if type(manifest) is not CohortManifest:
        raise CohortSourceQuarantineError("cohort manifest replay returned wrong type")
    source_rows = tuple(
        (player.username, player.store_path, source)
        for player in manifest.players
        for source in player.sources
    )
    if not 1 <= len(source_rows) <= policy.maximum_bundles:
        raise CohortSourceQuarantineError("manifest source count exceeds policy")
    declared = sum(source.game_count for _, _, source in source_rows)
    if declared > policy.maximum_admitted_standard_lineages:
        raise CohortSourceQuarantineError("manifest admitted count exceeds policy")
    initial_generations = tuple(
        (
            store_path,
            source.json_content_hash,
            source.pgn_content_hash,
            _source_generation(
                store_path,
                json_content_hash=source.json_content_hash,
                pgn_content_hash=source.pgn_content_hash,
            ),
        )
        for _, store_path, source in source_rows
    )
    (
        replay_type,
        routing_type,
        inventory_type,
        trusted_type,
        json_fact_type,
        pgn_fact_type,
    ) = _routing_types()
    members: list[ChessComQuarantineMemberReceiptV1] = []
    lineages: list[CohortQuarantineBundleLineageV1] = []
    total_admitted = 0
    total_quarantine = 0
    total_raw = 0
    for cohort_player_id, store_path, source in source_rows:
        replay = _read_routing_replay(
            store_path,
            username=cohort_player_id,
            bundle_id=source.bundle_id,
        )
        if type(replay) is not replay_type:
            raise CohortSourceQuarantineError("routing replay has an unexpected type")
        try:
            inventory = replay.inventory
            routing = replay.routing
            trusted = routing.trusted_bundle
        except AttributeError as exc:
            raise CohortSourceQuarantineError("routing replay is malformed") from exc
        if (
            type(inventory) is not inventory_type
            or type(routing) is not routing_type
            or type(trusted) is not trusted_type
        ):
            raise CohortSourceQuarantineError("routing replay nested type is invalid")
        inventory.__post_init__()
        trusted.__post_init__()
        if (
            inventory.truncated
            or len(inventory.bundles) != 1
            or inventory.bundles[0] != trusted
            or trusted.username != cohort_player_id
            or trusted.year != source.year
            or trusted.month != source.month
            or trusted.bundle_id != source.bundle_id
            or trusted.json_acquisition_id != source.json_acquisition_id
            or trusted.pgn_acquisition_id != source.pgn_acquisition_id
            or trusted.json_content_hash != source.json_content_hash
            or trusted.pgn_content_hash != source.pgn_content_hash
            or utc_text(trusted.json_retrieved_at_utc)
            != source.json_retrieved_at_utc
            or utc_text(trusted.pgn_retrieved_at_utc)
            != source.pgn_retrieved_at_utc
            or trusted.game_count != source.game_count
        ):
            raise CohortSourceQuarantineError(
                "manifest and exact routing replay provenance disagree"
            )
        json_admitted = _canonical_admitted_members(
            routing.json_admitted_members, "replayed JSON admitted members"
        )
        pgn_admitted = _canonical_admitted_members(
            routing.pgn_admitted_members, "replayed PGN admitted members"
        )
        if (
            len(json_admitted) != trusted.game_count
            or len(pgn_admitted) != trusted.game_count
            or {item[1] for item in json_admitted}
            != {item[1] for item in pgn_admitted}
        ):
            raise CohortSourceQuarantineError("replayed admitted membership is divergent")
        if type(routing.json_quarantines) is not tuple or type(routing.pgn_quarantines) is not tuple:
            raise CohortSourceQuarantineError("routing quarantine collections must be tuples")
        json_members = tuple(
            _member_from_fact(
                fact,
                fact_type=json_fact_type,
                response_kind="month_json",
                cohort_player_id=cohort_player_id,
                year=source.year,
                month=source.month,
                source_bundle_id=source.bundle_id,
                acquisition_id=source.json_acquisition_id,
                content_sha256=source.json_content_hash,
                parser_version=trusted.json_parser_version,
                retrieved_at_utc=trusted.json_retrieved_at_utc,
                parsed_at_utc=routing.json_parsed_at_utc,
            )
            for fact in routing.json_quarantines
        )
        pgn_members = tuple(
            _member_from_fact(
                fact,
                fact_type=pgn_fact_type,
                response_kind="month_pgn",
                cohort_player_id=cohort_player_id,
                year=source.year,
                month=source.month,
                source_bundle_id=source.bundle_id,
                acquisition_id=source.pgn_acquisition_id,
                content_sha256=source.pgn_content_hash,
                parser_version=trusted.pgn_parser_version,
                retrieved_at_utc=trusted.pgn_retrieved_at_utc,
                parsed_at_utc=routing.pgn_parsed_at_utc,
            )
            for fact in routing.pgn_quarantines
        )
        if len({item.source_game_id for item in json_members}) != len(json_members) or len(
            {item.source_game_id for item in pgn_members}
        ) != len(pgn_members):
            raise CohortSourceQuarantineError("one source member repeats a quarantine game")
        admitted_ids = {item[1] for item in (*json_admitted, *pgn_admitted)}
        quarantine_ids = {
            item.source_game_id for item in (*json_members, *pgn_members)
        }
        if admitted_ids & quarantine_ids:
            raise CohortSourceQuarantineError("bundle admitted/quarantine collision")
        json_q = len(json_members)
        pgn_q = len(pgn_members)
        json_raw = trusted.game_count + json_q
        pgn_raw = trusted.game_count + pgn_q
        coverage_values = (
            trusted.json_raw_game_count,
            trusted.pgn_raw_game_count,
            trusted.json_quarantined_game_count,
            trusted.pgn_quarantined_game_count,
            trusted.quarantined_source_game_count,
        )
        if coverage_values == (None, None, None, None, None):
            if json_q != 0 or pgn_q != 0:
                raise CohortSourceQuarantineError(
                    "legacy full-month replay unexpectedly emitted quarantine"
                )
        elif (
            coverage_values
            != (json_raw, pgn_raw, json_q, pgn_q, len(quarantine_ids))
        ):
            raise CohortSourceQuarantineError(
                "trusted subset coverage differs from same-parse routing"
            )
        members.extend((*json_members, *pgn_members))
        lineage = CohortQuarantineBundleLineageV1(
            cohort_player_id=cohort_player_id,
            year=source.year,
            month=source.month,
            source_bundle_id=source.bundle_id,
            json_acquisition_id=source.json_acquisition_id,
            pgn_acquisition_id=source.pgn_acquisition_id,
            json_content_sha256=source.json_content_hash,
            pgn_content_sha256=source.pgn_content_hash,
            json_parser_version=trusted.json_parser_version,
            pgn_parser_version=trusted.pgn_parser_version,
            trust_contract_version=trusted.trust_contract_version,
            source_classifier_version=trusted.source_classifier_version,
            assessor_version=trusted.assessor_version,
            json_retrieved_at_utc=trusted.json_retrieved_at_utc,
            pgn_retrieved_at_utc=trusted.pgn_retrieved_at_utc,
            json_parsed_at_utc=routing.json_parsed_at_utc,
            pgn_parsed_at_utc=routing.pgn_parsed_at_utc,
            bundle_created_at_utc=trusted.created_at_utc,
            manifest_declared_admitted_standard_count=source.game_count,
            admitted_standard_count=trusted.game_count,
            json_raw_record_count=json_raw,
            pgn_raw_record_count=pgn_raw,
            json_quarantine_record_count=json_q,
            pgn_quarantine_record_count=pgn_q,
            quarantine_stable_game_count=len(quarantine_ids),
            json_admitted_members=json_admitted,
            pgn_admitted_members=pgn_admitted,
            json_quarantine_member_receipt_ids=tuple(
                sorted(item._member_receipt_id for item in json_members)
            ),
            pgn_quarantine_member_receipt_ids=tuple(
                sorted(item._member_receipt_id for item in pgn_members)
            ),
            quarantine_source_game_ids=tuple(sorted(quarantine_ids)),
        )
        lineages.append(lineage)
        total_admitted += trusted.game_count
        total_quarantine += json_q + pgn_q
        total_raw += json_raw + pgn_raw
        if (
            total_admitted > policy.maximum_admitted_standard_lineages
            or total_quarantine > policy.maximum_quarantine_members
            or total_raw > policy.maximum_raw_member_rows
        ):
            raise CohortSourceQuarantineError("replayed source coverage exceeds policy")
    for store_path, json_hash, pgn_hash, initial in initial_generations:
        if _source_generation(
            store_path,
            json_content_hash=json_hash,
            pgn_content_hash=pgn_hash,
        ) != initial:
            raise CohortSourceQuarantineError(
                "source generation changed during complete replay"
            )
    try:
        final_manifest = render_cohort_manifest(load_cohort_manifest(manifest_path))
    except (DomainValidationError, OSError) as exc:
        raise CohortSourceQuarantineError("cohort manifest replay failed") from exc
    if final_manifest != initial_manifest:
        raise CohortSourceQuarantineError("cohort manifest changed during replay")
    canonical_lineages = tuple(
        sorted(
            lineages,
            key=lambda item: (
                item.cohort_player_id,
                item.year,
                item.month,
                item.source_bundle_id,
            ),
        )
    )
    response_order = {"month_json": 0, "month_pgn": 1}
    canonical_members = tuple(
        sorted(
            members,
            key=lambda item: (
                item.cohort_player_id,
                item.year,
                item.month,
                item.source_bundle_id,
                response_order[item.response_kind],
                item.record_number,
                item.source_game_id,
            ),
        )
    )
    if len({item.source_game_id for item in canonical_members}) > policy.maximum_quarantine_groups:
        raise CohortSourceQuarantineError("stable quarantine groups exceed policy")
    resolved, unresolved = _partition_quarantine_groups(
        canonical_members,
        canonical_lineages,
        policy=policy,
    )
    coverage = _coverage(
        canonical_lineages,
        canonical_members,
        resolved,
        unresolved,
    )
    return CohortSourceQuarantineReceiptV1(
        cohort_key=manifest.cohort_key,
        tracked_player_ids=tuple(player.username for player in manifest.players),
        policy=policy,
        bundle_lineages=canonical_lineages,
        member_receipts=canonical_members,
        resolved_exclusions=resolved,
        unresolved_records=unresolved,
        coverage=coverage,
        resolution_publication_status="unbound",
        resolution_published_at_utc=None,
        operational_available_at_utc=None,
        manifest_path=manifest_path,
    )


def build_cohort_source_quarantine_receipt_from_file(
    manifest_path: Path,
    *,
    policy: CohortSourceQuarantinePolicyV1 = (
        DEFAULT_COHORT_SOURCE_QUARANTINE_POLICY_V1
    ),
) -> CohortSourceQuarantineReceiptV1:
    """Fresh-replay every exact manifest source into a quarantine audit."""

    return _build_cohort_source_quarantine_receipt_from_file(
        manifest_path,
        policy=policy,
    )


def validate_cohort_source_quarantine_receipt(
    value: CohortSourceQuarantineReceiptV1,
) -> None:
    if type(value) is not CohortSourceQuarantineReceiptV1:
        raise CohortSourceQuarantineError("quarantine receipt must be exact typed root")
    value._validated_content_mapping()


def render_cohort_source_quarantine_receipt_bytes(
    value: CohortSourceQuarantineReceiptV1,
) -> bytes:
    if type(value) is not CohortSourceQuarantineReceiptV1:
        raise CohortSourceQuarantineError("quarantine render requires exact typed root")
    content = value._validated_content_mapping()
    try:
        _, raw = _identified_canonical_json_bytes(
            QUARANTINE_RECEIPT_VERSION,
            "receipt_id",
            content,
        )
    except (TypeError, ValueError) as exc:
        raise CohortSourceQuarantineError(
            "quarantine receipt cannot be canonically rendered"
        ) from exc
    if not 1 <= len(raw) <= value.policy.maximum_receipt_bytes:
        raise CohortSourceQuarantineError("quarantine receipt exceeds byte bound")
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
            if depth > MAX_JSON_DEPTH:
                raise CohortSourceQuarantineError(
                    "quarantine JSON exceeds depth bound"
                )
        elif character in "]}":
            depth -= 1
            if depth < 0:
                raise CohortSourceQuarantineError(
                    "quarantine bytes are not valid JSON"
                )
    if depth != 0 or in_string:
        raise CohortSourceQuarantineError("quarantine bytes are not valid JSON")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    output: dict[str, object] = {}
    for key, value in pairs:
        if key in output:
            raise CohortSourceQuarantineError(
                f"quarantine JSON duplicates key: {key}"
            )
        output[key] = value
    return output


def _parse_integer(value: str) -> int:
    digits = value[1:] if value.startswith("-") else value
    if len(digits) > MAX_JSON_INTEGER_DIGITS:
        raise CohortSourceQuarantineError(
            "quarantine JSON integer exceeds digit bound"
        )
    return int(value)


def _reject_float(value: str) -> float:
    raise CohortSourceQuarantineError("quarantine JSON floats are unsupported")


def _reject_constant(value: str) -> object:
    raise CohortSourceQuarantineError(
        f"quarantine JSON constant is unsupported: {value}"
    )


def _exact_mapping(value: object, keys: set[str], label: str) -> dict[str, object]:
    if type(value) is not dict or set(value) != keys:
        raise CohortSourceQuarantineError(f"{label} has an unsupported schema")
    return value


def validate_cohort_source_quarantine_receipt_bytes(
    raw: bytes,
    *,
    manifest_path: Path,
) -> CohortSourceQuarantineReceiptV1:
    """Validate canonical bytes through a complete fresh manifest/source replay."""

    if type(raw) is not bytes or not 1 <= len(raw) <= MAX_RECEIPT_BYTES:
        raise CohortSourceQuarantineError("quarantine bytes are missing or excessive")
    if not raw.endswith(b"\n") or raw.endswith(b"\n\n"):
        raise CohortSourceQuarantineError("quarantine bytes require exactly one trailing LF")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CohortSourceQuarantineError("quarantine bytes must be UTF-8") from exc
    _json_depth_preflight(text)
    try:
        payload = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_int=_parse_integer,
            parse_float=_reject_float,
            parse_constant=_reject_constant,
        )
    except CohortSourceQuarantineError:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError):
        raise CohortSourceQuarantineError(
            "quarantine bytes are not valid bounded JSON"
        ) from None
    root = _exact_mapping(
        payload,
        {
            "bundle_lineages",
            "claim_boundary",
            "cohort_key",
            "contract_version",
            "coverage",
            "member_receipts",
            "operational_available_at_utc",
            "policy",
            "receipt_id",
            "resolution_publication_status",
            "resolution_published_at_utc",
            "resolved_exclusions",
            "tracked_player_ids",
            "unresolved_records",
        },
        "quarantine root",
    )
    if root["contract_version"] != QUARANTINE_RECEIPT_VERSION:
        raise CohortSourceQuarantineError("quarantine root version is unsupported")
    _identifier(
        root["receipt_id"],
        "quarantine receipt ID",
        prefix=QUARANTINE_RECEIPT_VERSION,
    )
    if root["claim_boundary"] != _claim_boundary():
        raise CohortSourceQuarantineError("quarantine claim boundary is invalid")
    if root["policy"] != DEFAULT_COHORT_SOURCE_QUARANTINE_POLICY_V1.to_mapping():
        raise CohortSourceQuarantineError("quarantine policy mapping is unsupported")
    for name, maximum in (
        ("bundle_lineages", MAX_QUARANTINE_BUNDLES),
        ("member_receipts", MAX_QUARANTINE_MEMBERS),
        ("resolved_exclusions", MAX_QUARANTINE_GROUPS),
        ("unresolved_records", MAX_QUARANTINE_GROUPS),
        ("tracked_player_ids", MAX_COHORT_PLAYERS),
    ):
        value = root[name]
        minimum = 1 if name in {"bundle_lineages", "tracked_player_ids"} else 0
        if (
            type(value) is not list
            or not minimum <= len(value) <= maximum
            or (
                name not in {"tracked_player_ids"}
                and any(type(item) is not dict for item in value)
            )
        ):
            raise CohortSourceQuarantineError(
                f"quarantine {name} exceeds its preflight bound"
            )
    if type(root["coverage"]) is not dict:
        raise CohortSourceQuarantineError("quarantine coverage must be an object")
    _text(root["cohort_key"], "quarantine cohort key", maximum=128)
    tracked_players = tuple(
        _identifier(item, "quarantine tracked player")
        for item in root["tracked_player_ids"]
    )
    if tracked_players != tuple(sorted(set(tracked_players))):
        raise CohortSourceQuarantineError(
            "quarantine tracked players are not canonical and unique"
        )
    if (
        root["resolution_publication_status"] != "unbound"
        or root["resolution_published_at_utc"] is not None
        or root["operational_available_at_utc"] is not None
    ):
        raise CohortSourceQuarantineError(
            "quarantine publication clock claim is unsupported"
        )
    content_without_id = {key: value for key, value in root.items() if key != "receipt_id"}
    if root["receipt_id"] != semantic_id(
        QUARANTINE_RECEIPT_VERSION, content_without_id
    ):
        raise CohortSourceQuarantineError("quarantine receipt identity is invalid")
    rebuilt = _build_cohort_source_quarantine_receipt_from_file(
        manifest_path,
        policy=DEFAULT_COHORT_SOURCE_QUARANTINE_POLICY_V1,
    )
    content = rebuilt._unchecked_content_mapping()
    expected = {
        "receipt_id": semantic_id(QUARANTINE_RECEIPT_VERSION, content),
        **content,
    }
    if root != expected:
        raise CohortSourceQuarantineError(
            "quarantine bytes differ from complete manifest/source replay"
        )
    _, canonical = _identified_canonical_json_bytes(
        QUARANTINE_RECEIPT_VERSION,
        "receipt_id",
        content,
    )
    if raw != canonical:
        raise CohortSourceQuarantineError("quarantine bytes are not canonical")
    return rebuilt


__all__ = [
    "ChessComQuarantineMemberReceiptV1",
    "CohortPortableQuarantineExclusionV1",
    "CohortQuarantineBundleLineageV1",
    "CohortSourceQuarantineCoverageV1",
    "CohortSourceQuarantineError",
    "CohortSourceQuarantinePolicyV1",
    "CohortSourceQuarantineReceiptV1",
    "CohortUnresolvedQuarantineRecordV1",
    "DEFAULT_COHORT_SOURCE_QUARANTINE_POLICY_V1",
    "QUARANTINE_POLICY_VERSION",
    "QUARANTINE_RECEIPT_VERSION",
    "build_cohort_source_quarantine_receipt_from_file",
    "render_cohort_source_quarantine_receipt_bytes",
    "validate_cohort_source_quarantine_receipt",
    "validate_cohort_source_quarantine_receipt_bytes",
]
