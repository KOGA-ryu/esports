"""Outcome-blind exact-prefix planning for bounded post-game engine work.

This module starts no process and writes no file.  It legally replays typed
standard-chess games, collapses identical move prefixes, tags mechanical
events, and identifies the unique before/after positions required to screen
every recorded non-forced decision.  Evaluation swings and blunders are
deliberately absent until a later adapter supplies engine evidence.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import hashlib
from importlib import resources
import io
from itertools import islice
from pathlib import Path, PureWindowsPath
import re
from typing import Final, Iterable

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.chess_classification import (
    MAX_CLASSIFICATION_PLIES,
    MAX_STANDARD_LEGAL_MOVES,
    PositionFacts,
    _legal_uci_move_count,
    replay_uci_positions,
)
from probability_lab.domain import DomainValidationError
from probability_lab.opening_classification import (
    BUNDLED_LICHESS_OPENING_CORPUS_ID,
    BUNDLED_LICHESS_OPENING_SHA256,
    LICHESS_OPENING_TSV_SCHEMA_VERSION,
    MAX_OPENING_CORPUS_BYTES,
    MAX_OPENING_LINE_BYTES,
    MAX_OPENING_PLIES,
    MAX_OPENING_RECORDS,
    OpeningBook,
)
from probability_lab.stockfish import UciGame


ENGINE_EVENT_POLICY_VERSION: Final = "chess-engine-event-policy-v1"
ENGINE_EVENT_PLAN_VERSION: Final = "chess-engine-event-plan-v1"
ENGINE_PREFIX_NODE_VERSION: Final = "chess-engine-prefix-node-v1"
ENGINE_PREFIX_GRAPH_VERSION: Final = "chess-engine-prefix-graph-v1"
ENGINE_EVENT_CANDIDATE_VERSION: Final = "chess-engine-event-candidate-v1"
ENGINE_EVENT_SET_VERSION: Final = "chess-engine-event-candidate-set-v1"
ENGINE_SCREENING_SET_VERSION: Final = "chess-engine-screening-set-v1"
ENGINE_GAME_CONTRACT_VERSION: Final = "chess-engine-game-contract-v1"
ENGINE_GAME_CORPUS_VERSION: Final = "chess-engine-game-corpus-v1"
ENGINE_OPENING_PREFIX_INDEX_VERSION: Final = (
    "chess-engine-opening-prefix-index-v1"
)

MAX_ENGINE_PLAN_GAMES: Final = 10_000
MAX_ENGINE_PLAN_TOTAL_PLIES: Final = 400_000
MAX_ENGINE_PLAN_NODES: Final = MAX_ENGINE_PLAN_TOTAL_PLIES + 1
MAX_ENGINE_PLAN_CANDIDATES: Final = MAX_ENGINE_PLAN_TOTAL_PLIES
MAX_ENGINE_PLAN_OUTPUT_BYTES: Final = 8 * 1024 * 1024
MAX_ENGINE_PLAN_TEXT_BYTES: Final = 512
MAX_ENGINE_OPENING_PREFIX_NODES: Final = MAX_ENGINE_PLAN_NODES
_PINNED_OPENING_TRUST = "pinned-bundled-content-hash"
_TYPED_OPENING_TRUST = "caller-supplied-unattributed-prefix-set"
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]*-v[0-9]+:[0-9a-f]{64}$")
_MOVE_RE = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$")

_TAG_KINDS: Final = frozenset(
    {
        "capture",
        "castling_rights_changed",
        "checkmate_terminal",
        "forced_single_legal_move",
        "gives_check",
        "high_choice_count",
        "in_check_decision",
        "opening_exit",
        "passed_pawn_count_changed",
        "phase_transition",
        "promotion",
        "queen_removed",
        "repeated_position",
        "stalemate_terminal",
    }
)
_SCREEN_REASONS: Final = frozenset(
    {"nonforced_decision_after", "nonforced_decision_before"}
)


class EngineEventPlanError(DomainValidationError):
    """The engine planning policy, graph, event audit, or replay is invalid."""


def _strict_int(value: object, name: str, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise EngineEventPlanError(
            f"{name} must be an integer from {minimum} to {maximum}"
        )
    return value


def _typed_revalidate(value: object, label: str) -> None:
    try:
        value.__post_init__()  # type: ignore[attr-defined]
    except EngineEventPlanError:
        raise
    except (AttributeError, TypeError, ValueError):
        raise EngineEventPlanError(f"{label} is structurally invalid") from None


def _identifier(value: object, label: str) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise EngineEventPlanError(f"{label} is malformed")
    return value


def _portable_text(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or len(value.encode("utf-8")) > MAX_ENGINE_PLAN_TEXT_BYTES
        or "\x00" in value
        or any(character in "\r\n" for character in value)
        or Path(value).is_absolute()
        or PureWindowsPath(value).is_absolute()
    ):
        raise EngineEventPlanError(
            f"{label} is missing, non-portable, or exceeds its text bound"
        )
    return value


def validate_engine_event_source_label(value: str) -> str:
    """Require a bounded opaque label that cannot publish a local path."""

    label = _portable_text(value, "engine event source label")
    if (
        "/" in label
        or "\\" in label
        or label in {".", ".."}
        or bool(PureWindowsPath(label).drive)
    ):
        raise EngineEventPlanError(
            "engine event source label must be opaque non-path text"
        )
    return label


def _prefix_node_id(parent_node_id: str | None, move: str | None) -> str:
    if parent_node_id is None:
        return semantic_id(ENGINE_PREFIX_NODE_VERSION, {"standard_start": True})
    return semantic_id(
        ENGINE_PREFIX_NODE_VERSION,
        {"parent_node_id": parent_node_id, "played_move_uci": move},
    )


ROOT_PREFIX_NODE_ID: Final = _prefix_node_id(None, None)


def _validate_opening_book_structure(book: object) -> OpeningBook:
    """Validate the retained prefix index without replaying 3,810 source rows.

    ``OpeningBook`` construction or its source loader owns UCI/EPD origin
    validation.  This plan makes no opening-origin authentication claim; it
    binds the exact typed index it received and rechecks all identity-bearing
    fields needed by prefix selection.
    """

    if type(book) is not OpeningBook:
        raise EngineEventPlanError("opening_book must be the exact OpeningBook")
    try:
        for record in book.records:
            if (
                not isinstance(record.uci, tuple)
                or not record.uci
                or len(record.uci) > MAX_OPENING_PLIES
                or any(
                    not isinstance(move, str) or not _MOVE_RE.fullmatch(move)
                    for move in record.uci
                )
                or record.corpus_content_sha256 != book.content_sha256
                or semantic_id(
                    "standard-position-epd-v1", {"epd": record.epd}
                )
                != record.position_id
                or semantic_id(
                    "opening-record-v1",
                    {
                        "content_sha256": record.corpus_content_sha256,
                        "eco": record.eco,
                        "epd": record.epd,
                        "first_source_row": record.first_source_row,
                        "name": record.name,
                        "pgn": record.pgn,
                        "schema_version": LICHESS_OPENING_TSV_SCHEMA_VERSION,
                        "uci": list(record.uci),
                    },
                )
                != record.record_id
            ):
                raise EngineEventPlanError("opening record identity is invalid")
        book.__post_init__()
    except DomainValidationError as exc:
        raise EngineEventPlanError("opening book is invalid") from exc
    except (AttributeError, TypeError, ValueError):
        raise EngineEventPlanError("opening book is structurally forged") from None
    return book


def _ordered_receipt_digest(values: Iterable[str]) -> str:
    """Hash one ordered, length-framed receipt sequence without a giant JSON list."""

    digest = hashlib.sha256()
    digest.update(b"chess-engine-ordered-receipts-v1\0")
    for value in values:
        encoded = value.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def _parse_engine_opening_prefix_bytes(
    raw_content: bytes,
) -> tuple[int, tuple[str, ...]]:
    """Parse only the bounded UCI paths needed by the prefix planner."""

    if type(raw_content) is not bytes or not 1 <= len(raw_content) <= MAX_OPENING_CORPUS_BYTES:
        raise EngineEventPlanError("opening prefix source bytes are outside their bound")
    line_count = 0
    line_length = 0
    for byte in raw_content:
        line_length += 1
        if line_length > MAX_OPENING_LINE_BYTES:
            raise EngineEventPlanError("opening prefix source contains an overlong line")
        if byte == 10:
            line_count += 1
            line_length = 0
            if line_count > MAX_OPENING_RECORDS + 1:
                raise EngineEventPlanError("opening prefix source exceeds its row bound")
    if line_length:
        line_count += 1
    if not 2 <= line_count <= MAX_OPENING_RECORDS + 1:
        raise EngineEventPlanError("opening prefix source has no bounded data rows")
    if b"\x00" in raw_content:
        raise EngineEventPlanError("opening prefix source contains NUL")
    try:
        decoded = raw_content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise EngineEventPlanError("opening prefix source must be UTF-8") from exc

    reader = csv.reader(io.StringIO(decoded, newline=""), delimiter="\t", strict=True)
    try:
        header = next(reader)
    except (StopIteration, csv.Error) as exc:
        raise EngineEventPlanError("opening prefix source has no readable header") from exc
    if tuple(header) != ("eco", "name", "pgn", "uci", "epd"):
        raise EngineEventPlanError(
            "opening prefix source header must be exactly eco/name/pgn/uci/epd"
        )

    prefix_node_ids = {ROOT_PREFIX_NODE_ID}
    record_count = 0
    try:
        for row_number, row in enumerate(reader, start=2):
            if row_number > MAX_OPENING_RECORDS + 1:
                raise EngineEventPlanError(
                    "opening prefix source exceeds its row bound"
                )
            if len(row) != 5:
                raise EngineEventPlanError(
                    f"opening prefix row {row_number} must contain five fields"
                )
            moves = tuple(row[3].split(" "))
            if (
                not 1 <= len(moves) <= MAX_OPENING_PLIES
                or any(not _MOVE_RE.fullmatch(move) for move in moves)
            ):
                raise EngineEventPlanError(
                    f"opening prefix row {row_number} has an invalid UCI path"
                )
            record_count += 1
            parent = ROOT_PREFIX_NODE_ID
            for move in moves:
                parent = _prefix_node_id(parent, move)
                prefix_node_ids.add(parent)
                if len(prefix_node_ids) > MAX_ENGINE_OPENING_PREFIX_NODES:
                    raise EngineEventPlanError(
                        "opening prefix index exceeds its node bound"
                    )
    except csv.Error as exc:
        raise EngineEventPlanError("opening prefix source contains malformed TSV") from exc
    if record_count == 0:
        raise EngineEventPlanError("opening prefix source contains no records")
    return record_count, tuple(sorted(prefix_node_ids))


@dataclass(frozen=True, slots=True)
class EngineOpeningPrefixIndex:
    """Exact opening prefixes, optionally authenticated by retained pinned bytes."""

    corpus_id: str
    content_sha256: str
    record_count: int
    prefix_node_ids: tuple[str, ...] = field(repr=False)
    trust_state: str = _TYPED_OPENING_TRUST
    _raw_content: bytes | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        _identifier(self.corpus_id, "opening prefix corpus_id")
        if (
            not isinstance(self.content_sha256, str)
            or not re.fullmatch(r"[0-9a-f]{64}", self.content_sha256)
        ):
            raise EngineEventPlanError("opening prefix content SHA-256 is malformed")
        _strict_int(self.record_count, "opening prefix record_count", 1, MAX_OPENING_RECORDS)
        if (
            type(self.prefix_node_ids) is not tuple
            or not 1 <= len(self.prefix_node_ids) <= MAX_ENGINE_OPENING_PREFIX_NODES
            or self.prefix_node_ids != tuple(sorted(set(self.prefix_node_ids)))
            or ROOT_PREFIX_NODE_ID not in self.prefix_node_ids
            or any(
                not isinstance(node_id, str)
                or not re.fullmatch(
                    re.escape(f"{ENGINE_PREFIX_NODE_VERSION}:") + r"[0-9a-f]{64}",
                    node_id,
                )
                for node_id in self.prefix_node_ids
            )
        ):
            raise EngineEventPlanError("opening prefix nodes are not canonical")
        if self.trust_state not in {_PINNED_OPENING_TRUST, _TYPED_OPENING_TRUST}:
            raise EngineEventPlanError("opening prefix trust state is unsupported")
        if self.trust_state == _PINNED_OPENING_TRUST:
            if (
                self.corpus_id != BUNDLED_LICHESS_OPENING_CORPUS_ID
                or self.content_sha256 != BUNDLED_LICHESS_OPENING_SHA256
                or type(self._raw_content) is not bytes
                or hashlib.sha256(self._raw_content).hexdigest()
                != BUNDLED_LICHESS_OPENING_SHA256
            ):
                raise EngineEventPlanError(
                    "pinned opening prefix index lacks its exact bundled source"
                )
            parsed_count, parsed_nodes = _parse_engine_opening_prefix_bytes(
                self._raw_content
            )
            if parsed_count != self.record_count or parsed_nodes != self.prefix_node_ids:
                raise EngineEventPlanError(
                    "pinned opening prefix index disagrees with retained source bytes"
                )
        elif self._raw_content is not None:
            raise EngineEventPlanError(
                "unattributed opening prefix index must not retain source bytes"
            )

    @classmethod
    def from_opening_book(cls, book: OpeningBook) -> EngineOpeningPrefixIndex:
        validated = _validate_opening_book_structure(book)
        return cls(
            corpus_id=validated.corpus_id,
            content_sha256=validated.content_sha256,
            record_count=len(validated.records),
            prefix_node_ids=tuple(sorted(_opening_prefix_node_ids(validated))),
            trust_state=_TYPED_OPENING_TRUST,
        )

    def _content_mapping_unchecked(self) -> dict[str, object]:
        return {
            "content_sha256": self.content_sha256,
            "corpus_id": self.corpus_id,
            "ordered_prefix_node_digest": _ordered_receipt_digest(
                self.prefix_node_ids
            ),
            "prefix_node_count": len(self.prefix_node_ids),
            "record_count": self.record_count,
            "trust_state": self.trust_state,
        }

    def _index_id_unchecked(self) -> str:
        return semantic_id(
            ENGINE_OPENING_PREFIX_INDEX_VERSION,
            self._content_mapping_unchecked(),
        )

    @property
    def index_id(self) -> str:
        validate_engine_opening_prefix_index(self)
        return self._index_id_unchecked()

    def to_mapping(self) -> dict[str, object]:
        validate_engine_opening_prefix_index(self)
        return {
            "index_id": self._index_id_unchecked(),
            **self._content_mapping_unchecked(),
        }


def validate_engine_opening_prefix_index(index: EngineOpeningPrefixIndex) -> None:
    if type(index) is not EngineOpeningPrefixIndex:
        raise EngineEventPlanError(
            "opening prefix index must be EngineOpeningPrefixIndex"
        )
    try:
        index.__post_init__()
    except EngineEventPlanError:
        raise
    except (AttributeError, TypeError, ValueError):
        raise EngineEventPlanError("opening prefix index is structurally forged") from None


def load_bundled_engine_opening_prefix_index() -> EngineOpeningPrefixIndex:
    """Load only exact UCI prefixes from the immutable bundled corpus bytes."""

    resource = resources.files("probability_lab").joinpath(
        "data", "lichess_openings", "all.tsv"
    )
    with resource.open("rb") as stream:
        raw_content = stream.read(MAX_OPENING_CORPUS_BYTES + 1)
    if len(raw_content) > MAX_OPENING_CORPUS_BYTES:
        raise EngineEventPlanError("bundled opening prefix source exceeds its byte bound")
    if hashlib.sha256(raw_content).hexdigest() != BUNDLED_LICHESS_OPENING_SHA256:
        raise EngineEventPlanError("bundled opening prefix source disagrees with its pin")
    record_count, prefix_node_ids = _parse_engine_opening_prefix_bytes(raw_content)
    return EngineOpeningPrefixIndex(
        corpus_id=BUNDLED_LICHESS_OPENING_CORPUS_ID,
        content_sha256=BUNDLED_LICHESS_OPENING_SHA256,
        record_count=record_count,
        prefix_node_ids=prefix_node_ids,
        trust_state=_PINNED_OPENING_TRUST,
        _raw_content=raw_content,
    )


@dataclass(frozen=True, slots=True)
class EngineEventPolicy:
    """Explicit screening and future deep-validation resource policy."""

    screen_search_nodes_per_position: int = 1_000
    deep_search_nodes_per_position: int = 50_000
    deep_multi_pv: int = 3
    deep_context_before_plies: int = 2
    deep_context_after_plies: int = 3
    high_choice_move_count: int = 30
    contract_version: str = ENGINE_EVENT_POLICY_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != ENGINE_EVENT_POLICY_VERSION:
            raise EngineEventPlanError("engine event policy version is unsupported")
        _strict_int(
            self.screen_search_nodes_per_position,
            "screen_search_nodes_per_position",
            1_000,
            1_000_000,
        )
        _strict_int(
            self.deep_search_nodes_per_position,
            "deep_search_nodes_per_position",
            1_000,
            1_000_000,
        )
        if (
            self.deep_search_nodes_per_position
            <= self.screen_search_nodes_per_position
        ):
            raise EngineEventPlanError(
                "deep search nodes per position must exceed screening"
            )
        _strict_int(self.deep_multi_pv, "deep_multi_pv", 1, 8)
        _strict_int(
            self.deep_context_before_plies,
            "deep_context_before_plies",
            0,
            16,
        )
        _strict_int(
            self.deep_context_after_plies,
            "deep_context_after_plies",
            0,
            32,
        )
        _strict_int(
            self.high_choice_move_count,
            "high_choice_move_count",
            2,
            MAX_STANDARD_LEGAL_MOVES,
        )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "contract_version": self.contract_version,
            "deep_context_after_plies": self.deep_context_after_plies,
            "deep_context_before_plies": self.deep_context_before_plies,
            "deep_multi_pv": self.deep_multi_pv,
            "deep_search_nodes_per_position": self.deep_search_nodes_per_position,
            "high_choice_move_count": self.high_choice_move_count,
            "screen_search_nodes_per_position": (
                self.screen_search_nodes_per_position
            ),
            "screening_scope": "all-unique-nonforced-decision-endpoints-v1",
        }

    @property
    def policy_id(self) -> str:
        _typed_revalidate(self, "engine event policy")
        return semantic_id(ENGINE_EVENT_POLICY_VERSION, self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {"policy_id": self.policy_id, **self._content_mapping()}


DEFAULT_ENGINE_EVENT_POLICY = EngineEventPolicy()


@dataclass(frozen=True, slots=True)
class EngineGameContract:
    game_contract_id: str
    match_id: str
    white_competitor_id: str
    black_competitor_id: str
    move_count: int
    moves_sha256: str

    def __post_init__(self) -> None:
        _identifier(self.game_contract_id, "game_contract_id")
        for value, name in (
            (self.match_id, "match_id"),
            (self.white_competitor_id, "white_competitor_id"),
            (self.black_competitor_id, "black_competitor_id"),
        ):
            _portable_text(value, name)
        if self.white_competitor_id == self.black_competitor_id:
            raise EngineEventPlanError("game contract competitors must differ")
        _strict_int(self.move_count, "game contract move_count", 2, MAX_CLASSIFICATION_PLIES)
        if not re.fullmatch(r"[0-9a-f]{64}", self.moves_sha256):
            raise EngineEventPlanError("moves_sha256 is malformed")

    @classmethod
    def from_game(cls, game: UciGame) -> "EngineGameContract":
        game.__post_init__()
        payload = {
            "black_competitor_id": game.black_competitor_id,
            "match_id": game.match_id,
            "moves": list(game.moves),
            "white_competitor_id": game.white_competitor_id,
        }
        return cls(
            game_contract_id=semantic_id(ENGINE_GAME_CONTRACT_VERSION, payload),
            match_id=game.match_id,
            white_competitor_id=game.white_competitor_id,
            black_competitor_id=game.black_competitor_id,
            move_count=len(game.moves),
            moves_sha256=hashlib.sha256(" ".join(game.moves).encode("ascii")).hexdigest(),
        )

    def _mapping(self) -> dict[str, object]:
        _typed_revalidate(self, "engine game contract")
        return {
            "black_competitor_id": self.black_competitor_id,
            "game_contract_id": self.game_contract_id,
            "match_id": self.match_id,
            "move_count": self.move_count,
            "moves_sha256": self.moves_sha256,
            "white_competitor_id": self.white_competitor_id,
        }


@dataclass(frozen=True, slots=True)
class EnginePrefixNode:
    node_id: str
    parent_node_id: str | None
    played_move_uci: str | None
    ply: int
    fen: str
    position_id: str
    replay_state_id: str
    side_to_move: str
    phase: str
    legal_move_count: int
    repetition_count: int
    opening_prefix_known: bool
    terminal_kind: str | None
    game_ids: tuple[str, ...]
    screen_game_ids: tuple[str, ...]
    screen_status: str
    screen_reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        _identifier(self.node_id, "prefix node_id")
        _strict_int(self.ply, "prefix node ply", 0, MAX_CLASSIFICATION_PLIES)
        _strict_int(
            self.legal_move_count,
            "prefix node legal_move_count",
            0,
            MAX_STANDARD_LEGAL_MOVES,
        )
        _strict_int(
            self.repetition_count,
            "prefix node repetition_count",
            1,
            MAX_CLASSIFICATION_PLIES + 1,
        )
        if self.ply == 0:
            if (
                self.node_id != ROOT_PREFIX_NODE_ID
                or self.parent_node_id is not None
                or self.played_move_uci is not None
            ):
                raise EngineEventPlanError("root prefix node identity is invalid")
        else:
            _identifier(self.parent_node_id, "prefix parent_node_id")
            if not isinstance(self.played_move_uci, str) or not _MOVE_RE.fullmatch(
                self.played_move_uci
            ):
                raise EngineEventPlanError("prefix played_move_uci is malformed")
            if (
                _prefix_node_id(self.parent_node_id, self.played_move_uci)
                != self.node_id
            ):
                raise EngineEventPlanError("prefix node identity disagrees with its edge")
        if not isinstance(self.fen, str) or not self.fen:
            raise EngineEventPlanError("prefix node FEN is missing")
        _identifier(self.position_id, "prefix position_id")
        _identifier(self.replay_state_id, "prefix replay_state_id")
        if self.side_to_move not in {"white", "black"}:
            raise EngineEventPlanError("prefix side_to_move is invalid")
        if self.phase not in {"opening", "middlegame", "endgame"}:
            raise EngineEventPlanError("prefix phase is invalid")
        if type(self.opening_prefix_known) is not bool:
            raise EngineEventPlanError("opening_prefix_known must be boolean")
        if self.terminal_kind not in {None, "checkmate", "stalemate"}:
            raise EngineEventPlanError("prefix terminal_kind is invalid")
        if (self.legal_move_count == 0) != (self.terminal_kind is not None):
            raise EngineEventPlanError("terminal kind disagrees with legal move count")
        for values, label in (
            (self.game_ids, "prefix game_ids"),
            (self.screen_game_ids, "prefix screen_game_ids"),
        ):
            if (
                type(values) is not tuple
                or not all(isinstance(value, str) and value for value in values)
                or tuple(sorted(set(values))) != values
            ):
                raise EngineEventPlanError(f"{label} are not canonical")
        if not self.game_ids or not set(self.screen_game_ids) <= set(self.game_ids):
            raise EngineEventPlanError("prefix screen games exceed its occurrences")
        if self.screen_status not in {
            "not_selected",
            "screen_required",
            "terminal_exact",
        }:
            raise EngineEventPlanError("prefix screen_status is invalid")
        if (
            type(self.screen_reasons) is not tuple
            or tuple(sorted(set(self.screen_reasons))) != self.screen_reasons
            or any(reason not in _SCREEN_REASONS for reason in self.screen_reasons)
        ):
            raise EngineEventPlanError("prefix screen reasons are not canonical")
        if self.screen_status == "screen_required":
            if not self.screen_game_ids or not self.screen_reasons or self.terminal_kind:
                raise EngineEventPlanError("screen-required node has inconsistent coverage")
        elif self.screen_game_ids:
            raise EngineEventPlanError("non-screen node must not retain screen games")
        if self.screen_status == "terminal_exact" and self.terminal_kind is None:
            raise EngineEventPlanError("terminal-exact node is not terminal")
        if self.terminal_kind is not None and self.screen_status != "terminal_exact":
            raise EngineEventPlanError("terminal node must be mechanically resolved")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "fen": self.fen,
            "game_ids": list(self.game_ids),
            "legal_move_count": self.legal_move_count,
            "node_id": self.node_id,
            "opening_prefix_known": self.opening_prefix_known,
            "parent_node_id": self.parent_node_id,
            "phase": self.phase,
            "played_move_uci": self.played_move_uci,
            "ply": self.ply,
            "position_id": self.position_id,
            "repetition_count": self.repetition_count,
            "replay_state_id": self.replay_state_id,
            "screen_game_ids": list(self.screen_game_ids),
            "screen_reasons": list(self.screen_reasons),
            "screen_status": self.screen_status,
            "side_to_move": self.side_to_move,
            "terminal_kind": self.terminal_kind,
        }

    @property
    def content_receipt_id(self) -> str:
        _typed_revalidate(self, "engine prefix node")
        return self._content_receipt_id_unchecked()

    def _content_receipt_id_unchecked(self) -> str:
        return semantic_id(
            "chess-engine-prefix-node-receipt-v1", self._content_mapping()
        )


@dataclass(frozen=True, slots=True)
class EngineEventCandidate:
    candidate_id: str
    parent_node_id: str
    result_node_id: str
    played_move_uci: str
    ply: int
    tag_kinds: tuple[str, ...]
    game_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _identifier(self.candidate_id, "event candidate_id")
        _identifier(self.parent_node_id, "event parent_node_id")
        _identifier(self.result_node_id, "event result_node_id")
        if not isinstance(self.played_move_uci, str) or not _MOVE_RE.fullmatch(
            self.played_move_uci
        ):
            raise EngineEventPlanError("event played_move_uci is malformed")
        _strict_int(self.ply, "event ply", 1, MAX_CLASSIFICATION_PLIES)
        expected = semantic_id(
            ENGINE_EVENT_CANDIDATE_VERSION,
            {
                "parent_node_id": self.parent_node_id,
                "played_move_uci": self.played_move_uci,
                "result_node_id": self.result_node_id,
            },
        )
        if expected != self.candidate_id:
            raise EngineEventPlanError("event candidate identity is inconsistent")
        if (
            type(self.tag_kinds) is not tuple
            or not self.tag_kinds
            or tuple(sorted(set(self.tag_kinds))) != self.tag_kinds
            or any(tag not in _TAG_KINDS for tag in self.tag_kinds)
        ):
            raise EngineEventPlanError("event tag kinds are not canonical")
        if (
            type(self.game_ids) is not tuple
            or not self.game_ids
            or tuple(sorted(set(self.game_ids))) != self.game_ids
        ):
            raise EngineEventPlanError("event game IDs are not canonical")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "game_ids": list(self.game_ids),
            "parent_node_id": self.parent_node_id,
            "played_move_uci": self.played_move_uci,
            "ply": self.ply,
            "result_node_id": self.result_node_id,
            "tag_kinds": list(self.tag_kinds),
        }

    @property
    def content_receipt_id(self) -> str:
        _typed_revalidate(self, "engine event candidate")
        return self._content_receipt_id_unchecked()

    def _content_receipt_id_unchecked(self) -> str:
        return semantic_id(
            "chess-engine-event-candidate-receipt-v1", self._content_mapping()
        )


@dataclass(frozen=True, slots=True)
class EnginePlanCoverage:
    game_count: int
    total_plies: int
    total_position_occurrences: int
    unique_prefix_nodes: int
    shared_prefix_nodes: int
    exact_prefix_searches_avoided: int
    exact_prefix_reuse_millionths: int
    forced_transition_occurrences: int
    nonforced_transition_occurrences: int
    nonforced_endpoint_occurrences: int
    terminal_endpoints_resolved_without_engine: int
    screen_eligible_endpoint_occurrences: int
    screen_game_position_occurrences: int
    unique_screen_nodes: int
    same_game_endpoint_closure_searches_avoided: int
    cross_game_screen_searches_avoided: int
    total_engine_searches_avoided: int
    terminal_position_occurrences: int
    opening_position_occurrences: int
    opening_exit_occurrences: int
    event_candidate_count: int
    event_occurrence_count: int
    tag_occurrence_counts: tuple[tuple[str, int], ...]

    def __post_init__(self) -> None:
        fields = (
            "game_count",
            "total_plies",
            "total_position_occurrences",
            "unique_prefix_nodes",
            "shared_prefix_nodes",
            "exact_prefix_searches_avoided",
            "exact_prefix_reuse_millionths",
            "forced_transition_occurrences",
            "nonforced_transition_occurrences",
            "nonforced_endpoint_occurrences",
            "terminal_endpoints_resolved_without_engine",
            "screen_eligible_endpoint_occurrences",
            "screen_game_position_occurrences",
            "unique_screen_nodes",
            "same_game_endpoint_closure_searches_avoided",
            "cross_game_screen_searches_avoided",
            "total_engine_searches_avoided",
            "terminal_position_occurrences",
            "opening_position_occurrences",
            "opening_exit_occurrences",
            "event_candidate_count",
            "event_occurrence_count",
        )
        for name in fields:
            _strict_int(getattr(self, name), name, 0, 10**12)
        if not 1 <= self.game_count <= MAX_ENGINE_PLAN_GAMES:
            raise EngineEventPlanError("coverage game_count is outside its bound")
        if self.total_plies > MAX_ENGINE_PLAN_TOTAL_PLIES:
            raise EngineEventPlanError("coverage total plies exceed the work budget")
        if not 0 <= self.exact_prefix_reuse_millionths <= 1_000_000:
            raise EngineEventPlanError("prefix reuse rate is outside [0, 1000000]")
        if self.total_position_occurrences != self.total_plies + self.game_count:
            raise EngineEventPlanError("position occurrences do not conserve games and plies")
        if self.exact_prefix_searches_avoided != (
            self.total_position_occurrences - self.unique_prefix_nodes
        ):
            raise EngineEventPlanError("exact-prefix avoided count is inconsistent")
        expected_rate = (
            self.exact_prefix_searches_avoided * 1_000_000
            // self.total_position_occurrences
        )
        if self.exact_prefix_reuse_millionths != expected_rate:
            raise EngineEventPlanError("exact-prefix reuse rate is inconsistent")
        if self.forced_transition_occurrences + self.nonforced_transition_occurrences != self.total_plies:
            raise EngineEventPlanError("forced/non-forced transitions do not partition plies")
        if self.nonforced_endpoint_occurrences != (
            2 * self.nonforced_transition_occurrences
        ):
            raise EngineEventPlanError("non-forced endpoint count is inconsistent")
        if self.screen_eligible_endpoint_occurrences != (
            self.nonforced_endpoint_occurrences
            - self.terminal_endpoints_resolved_without_engine
        ):
            raise EngineEventPlanError("screen-eligible endpoint count is inconsistent")
        if (
            self.terminal_endpoints_resolved_without_engine
            > self.terminal_position_occurrences
        ):
            raise EngineEventPlanError("terminal endpoint coverage is inconsistent")
        if self.same_game_endpoint_closure_searches_avoided != (
            self.screen_eligible_endpoint_occurrences
            - self.screen_game_position_occurrences
        ):
            raise EngineEventPlanError("same-game endpoint closure is inconsistent")
        if self.cross_game_screen_searches_avoided != (
            self.screen_game_position_occurrences - self.unique_screen_nodes
        ):
            raise EngineEventPlanError("cross-game screening reuse is inconsistent")
        if self.total_engine_searches_avoided != (
            self.nonforced_endpoint_occurrences - self.unique_screen_nodes
        ) or self.total_engine_searches_avoided != (
            self.terminal_endpoints_resolved_without_engine
            + self.same_game_endpoint_closure_searches_avoided
            + self.cross_game_screen_searches_avoided
        ):
            raise EngineEventPlanError("total engine-search avoidance is inconsistent")
        if not 0 <= self.shared_prefix_nodes <= self.unique_prefix_nodes:
            raise EngineEventPlanError("shared prefix node count is inconsistent")
        if not 0 <= self.unique_screen_nodes <= self.unique_prefix_nodes:
            raise EngineEventPlanError("unique screen node count is inconsistent")
        if self.event_candidate_count > MAX_ENGINE_PLAN_CANDIDATES:
            raise EngineEventPlanError("event candidate count exceeds its bound")
        if (
            type(self.tag_occurrence_counts) is not tuple
            or tuple(tag for tag, _ in self.tag_occurrence_counts)
            != tuple(sorted(tag for tag, _ in self.tag_occurrence_counts))
            or any(
                tag not in _TAG_KINDS or type(count) is not int or count < 0
                for tag, count in self.tag_occurrence_counts
            )
        ):
            raise EngineEventPlanError("tag occurrence counts are not canonical")

    def _mapping(self) -> dict[str, object]:
        _typed_revalidate(self, "engine plan coverage")
        return {
            "event_candidate_count": self.event_candidate_count,
            "event_occurrence_count": self.event_occurrence_count,
            "exact_prefix_reuse_millionths": self.exact_prefix_reuse_millionths,
            "exact_prefix_searches_avoided": self.exact_prefix_searches_avoided,
            "forced_transition_occurrences": self.forced_transition_occurrences,
            "game_count": self.game_count,
            "nonforced_transition_occurrences": self.nonforced_transition_occurrences,
            "nonforced_endpoint_occurrences": self.nonforced_endpoint_occurrences,
            "opening_exit_occurrences": self.opening_exit_occurrences,
            "opening_position_occurrences": self.opening_position_occurrences,
            "screen_eligible_endpoint_occurrences": (
                self.screen_eligible_endpoint_occurrences
            ),
            "screen_game_position_occurrences": (
                self.screen_game_position_occurrences
            ),
            "same_game_endpoint_closure_searches_avoided": (
                self.same_game_endpoint_closure_searches_avoided
            ),
            "cross_game_screen_searches_avoided": (
                self.cross_game_screen_searches_avoided
            ),
            "shared_prefix_nodes": self.shared_prefix_nodes,
            "tag_occurrence_counts": dict(self.tag_occurrence_counts),
            "terminal_position_occurrences": self.terminal_position_occurrences,
            "terminal_endpoints_resolved_without_engine": (
                self.terminal_endpoints_resolved_without_engine
            ),
            "total_engine_searches_avoided": self.total_engine_searches_avoided,
            "total_plies": self.total_plies,
            "total_position_occurrences": self.total_position_occurrences,
            "unique_prefix_nodes": self.unique_prefix_nodes,
            "unique_screen_nodes": self.unique_screen_nodes,
        }


@dataclass(frozen=True, slots=True)
class EngineEventPlan:
    policy: EngineEventPolicy
    corpus_id: str
    opening_corpus_id: str
    opening_prefix_index_id: str
    graph_id: str
    event_candidate_set_id: str
    screening_set_id: str
    game_contracts: tuple[EngineGameContract, ...]
    coverage: EnginePlanCoverage
    nodes: tuple[EnginePrefixNode, ...] = field(repr=False)
    candidates: tuple[EngineEventCandidate, ...] = field(repr=False)
    _games: tuple[UciGame, ...] = field(repr=False, compare=False)
    _opening_index: EngineOpeningPrefixIndex = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.policy, EngineEventPolicy):
            raise EngineEventPlanError("plan policy must be EngineEventPolicy")
        _typed_revalidate(self.policy, "engine event policy")
        for value, label in (
            (self.corpus_id, "corpus_id"),
            (self.opening_corpus_id, "opening_corpus_id"),
            (self.opening_prefix_index_id, "opening_prefix_index_id"),
            (self.graph_id, "graph_id"),
            (self.event_candidate_set_id, "event_candidate_set_id"),
            (self.screening_set_id, "screening_set_id"),
        ):
            _identifier(value, label)
        if not isinstance(self.coverage, EnginePlanCoverage):
            raise EngineEventPlanError("plan coverage must be EnginePlanCoverage")
        _typed_revalidate(self.coverage, "engine plan coverage")
        if (
            type(self.game_contracts) is not tuple
            or not self.game_contracts
            or len(self.game_contracts) > MAX_ENGINE_PLAN_GAMES
            or tuple(item.match_id for item in self.game_contracts)
            != tuple(sorted(item.match_id for item in self.game_contracts))
        ):
            raise EngineEventPlanError("plan game contracts are not canonical")
        if len({item.match_id for item in self.game_contracts}) != len(self.game_contracts):
            raise EngineEventPlanError("plan game contracts repeat match IDs")
        for item in self.game_contracts:
            if not isinstance(item, EngineGameContract):
                raise EngineEventPlanError("plan game contract is not typed")
            _typed_revalidate(item, "engine game contract")
        if (
            type(self.nodes) is not tuple
            or not self.nodes
            or len(self.nodes) > MAX_ENGINE_PLAN_NODES
            or tuple((item.ply, item.node_id) for item in self.nodes)
            != tuple(sorted((item.ply, item.node_id) for item in self.nodes))
        ):
            raise EngineEventPlanError("plan prefix nodes are not canonical")
        if len({item.node_id for item in self.nodes}) != len(self.nodes):
            raise EngineEventPlanError("plan prefix nodes repeat identities")
        for item in self.nodes:
            if not isinstance(item, EnginePrefixNode):
                raise EngineEventPlanError("plan prefix node is not typed")
            _typed_revalidate(item, "engine prefix node")
        if (
            type(self.candidates) is not tuple
            or len(self.candidates) > MAX_ENGINE_PLAN_CANDIDATES
            or tuple(
                (item.ply, item.parent_node_id, item.result_node_id)
                for item in self.candidates
            )
            != tuple(
                sorted(
                    (item.ply, item.parent_node_id, item.result_node_id)
                    for item in self.candidates
                )
            )
        ):
            raise EngineEventPlanError("plan event candidates are not canonical")
        if len({item.candidate_id for item in self.candidates}) != len(self.candidates):
            raise EngineEventPlanError("plan event candidates repeat identities")
        for item in self.candidates:
            if not isinstance(item, EngineEventCandidate):
                raise EngineEventPlanError("plan event candidate is not typed")
            _typed_revalidate(item, "engine event candidate")
        if (
            type(self._games) is not tuple
            or type(self._opening_index) is not EngineOpeningPrefixIndex
        ):
            raise EngineEventPlanError("plan retained replay inputs are structurally invalid")
        validate_engine_opening_prefix_index(self._opening_index)
        if (
            self.opening_corpus_id != self._opening_index.corpus_id
            or self.opening_prefix_index_id
            != self._opening_index._index_id_unchecked()
        ):
            raise EngineEventPlanError(
                "plan opening identities disagree with retained prefix index"
            )

    def _content_mapping_unchecked(self) -> dict[str, object]:
        return {
            "claim_boundary": {
                "blunders_identified": False,
                "deep_requests_identified": False,
                "engine_process_started": False,
                "evaluation_values_used": False,
                "execution_requires_source_replay": True,
                "network_accessed": False,
                "outcome_blind": True,
                "opening_source_authenticated": (
                    self._opening_index.trust_state == _PINNED_OPENING_TRUST
                ),
                "source_origin_authenticated": False,
                "writes_performed": False,
            },
            "contract_version": ENGINE_EVENT_PLAN_VERSION,
            "corpus": {
                "corpus_id": self.corpus_id,
                "game_contracts": [item._mapping() for item in self.game_contracts],
            },
            "events": {
                "candidate_set_id": self.event_candidate_set_id,
                "candidate_count": len(self.candidates),
                "status": "mechanical-candidates-only",
            },
            "graph": {
                "coverage": self.coverage._mapping(),
                "graph_id": self.graph_id,
                "identity_rule": "exact-parent-prefix-plus-uci-move-v1",
                "transposition_merge": "disabled",
            },
            "opening": {
                "content_sha256": self._opening_index.content_sha256,
                "corpus_id": self.opening_corpus_id,
                "prefix_index_id": self.opening_prefix_index_id,
                "prefix_node_count": len(self._opening_index.prefix_node_ids),
                "prefix_rule": "exact-recorded-uci-prefix-v1",
                "record_count": self._opening_index.record_count,
                "trust_state": self._opening_index.trust_state,
            },
            "policy": self.policy.to_mapping(),
            "screening": {
                "screening_set_id": self.screening_set_id,
                "status": "planned-not-executed",
                "unique_node_count": self.coverage.unique_screen_nodes,
            },
        }

    @property
    def plan_id(self) -> str:
        validate_engine_event_plan(self)
        mapping, _raw = _bounded_engine_event_plan_mapping_unchecked(self)
        return str(mapping["plan_id"])

    def to_mapping(self) -> dict[str, object]:
        validate_engine_event_plan(self)
        mapping, _raw = _bounded_engine_event_plan_mapping_unchecked(self)
        return mapping


def _bounded_engine_event_plan_mapping_unchecked(
    plan: EngineEventPlan,
) -> tuple[dict[str, object], bytes]:
    """Build one bounded canonical mapping after construction or replay."""

    try:
        content = plan._content_mapping_unchecked()
        mapping = {
            "plan_id": semantic_id(ENGINE_EVENT_PLAN_VERSION, content),
            **content,
        }
        raw = (canonical_json(mapping) + "\n").encode("utf-8")
    except (AttributeError, TypeError, ValueError, UnicodeError) as exc:
        raise EngineEventPlanError("plan cannot be canonically emitted") from exc
    if len(raw) > MAX_ENGINE_PLAN_OUTPUT_BYTES:
        raise EngineEventPlanError("canonical engine plan exceeds its byte bound")
    return mapping, raw


@dataclass(slots=True)
class _NodeAccumulator:
    node_id: str
    parent_node_id: str | None
    played_move_uci: str | None
    ply: int
    position: PositionFacts
    repetition_count: int
    game_ids: set[str]


def _same_position(left: PositionFacts, right: PositionFacts) -> bool:
    return (
        left.position_index == right.position_index
        and left.position_id == right.position_id
        and left.replay_state_id == right.replay_state_id
        and left.fen == right.fen
        and left.side_to_move == right.side_to_move
        and left.phase == right.phase
        and left.white == right.white
        and left.black == right.black
    )


def _opening_prefix_node_ids(book: OpeningBook) -> frozenset[str]:
    ids = {ROOT_PREFIX_NODE_ID}
    for record in book.records:
        parent = ROOT_PREFIX_NODE_ID
        for move in record.uci:
            parent = _prefix_node_id(parent, move)
            ids.add(parent)
    return frozenset(ids)


def _game_contracts(games: tuple[UciGame, ...]) -> tuple[EngineGameContract, ...]:
    return tuple(EngineGameContract.from_game(game) for game in games)


def _corpus_id(contracts: tuple[EngineGameContract, ...]) -> str:
    return semantic_id(
        ENGINE_GAME_CORPUS_VERSION,
        {"game_contract_ids": [item.game_contract_id for item in contracts]},
    )


def _node_terminal_kind(position: PositionFacts, legal_count: int) -> str | None:
    if legal_count:
        return None
    side = position.white if position.side_to_move == "white" else position.black
    return "checkmate" if side.king_in_check else "stalemate"


def _base_event_tags(
    before: PositionFacts,
    after: PositionFacts,
    *,
    parent_opening_known: bool,
    child_opening_known: bool,
    child_repetition_count: int,
) -> set[str]:
    tags: set[str] = set()
    before_piece_count = sum(
        getattr(side, name)
        for side in (before.white, before.black)
        for name in ("pawns", "knights", "bishops", "rooks", "queens")
    )
    after_piece_count = sum(
        getattr(side, name)
        for side in (after.white, after.black)
        for name in ("pawns", "knights", "bishops", "rooks", "queens")
    )
    if after_piece_count < before_piece_count:
        tags.add("capture")
    if after.white.queens + after.black.queens < before.white.queens + before.black.queens:
        tags.add("queen_removed")
    mover = before.white if before.side_to_move == "white" else before.black
    opponent_after = after.white if after.side_to_move == "white" else after.black
    if mover.king_in_check:
        tags.add("in_check_decision")
    if opponent_after.king_in_check:
        tags.add("gives_check")
    if before.castling_rights != after.castling_rights:
        tags.add("castling_rights_changed")
    if (
        before.white.passed_pawns,
        before.black.passed_pawns,
    ) != (after.white.passed_pawns, after.black.passed_pawns):
        tags.add("passed_pawn_count_changed")
    if before.phase != after.phase:
        tags.add("phase_transition")
    if parent_opening_known and not child_opening_known:
        tags.add("opening_exit")
    if child_repetition_count >= 2:
        tags.add("repeated_position")
    return tags


def _derive_plan(
    games: tuple[UciGame, ...],
    policy: EngineEventPolicy,
    opening_index: EngineOpeningPrefixIndex,
) -> EngineEventPlan:
    opening_nodes = frozenset(opening_index.prefix_node_ids)
    accumulators: dict[str, _NodeAccumulator] = {}

    for game in games:
        try:
            positions = replay_uci_positions(game.moves, match_id=game.match_id)
        except DomainValidationError as exc:
            raise EngineEventPlanError(
                f"game {game.match_id!r} cannot be legally replayed"
            ) from exc
        parent_node_id: str | None = None
        repetition_counts: dict[str, int] = {}
        for position in positions:
            if position.position_index == 0:
                node_id = ROOT_PREFIX_NODE_ID
                played_move = None
            else:
                played_move = game.moves[position.position_index - 1]
                if parent_node_id is None:
                    raise EngineEventPlanError("prefix replay lost its parent identity")
                node_id = _prefix_node_id(parent_node_id, played_move)
            repetition_count = repetition_counts.get(position.position_id, 0) + 1
            repetition_counts[position.position_id] = repetition_count
            existing = accumulators.get(node_id)
            if existing is None:
                if len(accumulators) >= MAX_ENGINE_PLAN_NODES:
                    raise EngineEventPlanError("prefix graph exceeds its node bound")
                accumulators[node_id] = _NodeAccumulator(
                    node_id=node_id,
                    parent_node_id=parent_node_id,
                    played_move_uci=played_move,
                    ply=position.position_index,
                    position=position,
                    repetition_count=repetition_count,
                    game_ids={game.match_id},
                )
            else:
                if (
                    existing.parent_node_id != parent_node_id
                    or existing.played_move_uci != played_move
                    or existing.ply != position.position_index
                    or existing.repetition_count != repetition_count
                    or not _same_position(existing.position, position)
                ):
                    raise EngineEventPlanError(
                        "an exact move prefix produced contradictory board facts"
                    )
                existing.game_ids.add(game.match_id)
            parent_node_id = node_id

    del game, parent_node_id, position, positions, repetition_counts

    # Downstream policy consumes only cardinality.  Do not sort or retain a
    # second legal-move collection for hundreds of thousands of graph nodes.
    legal_move_counts = {
        node_id: _legal_uci_move_count(item.position, revalidate=False)
        for node_id, item in accumulators.items()
    }
    screen_games: dict[str, set[str]] = {node_id: set() for node_id in accumulators}
    screen_reasons: dict[str, set[str]] = {node_id: set() for node_id in accumulators}
    candidate_values: list[EngineEventCandidate] = []
    tag_occurrences: dict[str, int] = {}
    forced_transition_occurrences = 0
    nonforced_transition_occurrences = 0
    terminal_position_occurrences = 0
    terminal_endpoints_resolved_without_engine = 0
    opening_exit_occurrences = 0

    ordered_accumulators = sorted(
        accumulators.values(), key=lambda item: (item.ply, item.node_id)
    )
    for child in ordered_accumulators:
        if child.parent_node_id is None:
            continue
        parent = accumulators[child.parent_node_id]
        parent_legal_count = legal_move_counts[parent.node_id]
        child_legal_count = legal_move_counts[child.node_id]
        occurrences = len(child.game_ids)
        if parent_legal_count == 0:
            raise EngineEventPlanError("recorded game continues from a terminal position")

        tags = _base_event_tags(
            parent.position,
            child.position,
            parent_opening_known=parent.node_id in opening_nodes,
            child_opening_known=child.node_id in opening_nodes,
            child_repetition_count=child.repetition_count,
        )
        if child.played_move_uci is None:
            raise EngineEventPlanError("non-root prefix edge omitted its move")
        if len(child.played_move_uci) == 5:
            tags.add("promotion")
        is_nonforced_transition = parent_legal_count > 1
        if not is_nonforced_transition:
            tags.add("forced_single_legal_move")
            forced_transition_occurrences += occurrences
        else:
            nonforced_transition_occurrences += occurrences
            screen_games[parent.node_id].update(child.game_ids)
            screen_games[child.node_id].update(child.game_ids)
            screen_reasons[parent.node_id].add("nonforced_decision_before")
            screen_reasons[child.node_id].add("nonforced_decision_after")
        if parent_legal_count >= policy.high_choice_move_count:
            tags.add("high_choice_count")
        terminal_kind = _node_terminal_kind(child.position, child_legal_count)
        if terminal_kind is not None:
            tags.add(f"{terminal_kind}_terminal")
            terminal_position_occurrences += occurrences
            if is_nonforced_transition:
                terminal_endpoints_resolved_without_engine += occurrences
        if "opening_exit" in tags:
            opening_exit_occurrences += occurrences
        if tags:
            ordered_tags = tuple(sorted(tags))
            candidate_values.append(
                EngineEventCandidate(
                    candidate_id=semantic_id(
                        ENGINE_EVENT_CANDIDATE_VERSION,
                        {
                            "parent_node_id": parent.node_id,
                            "played_move_uci": child.played_move_uci,
                            "result_node_id": child.node_id,
                        },
                    ),
                    parent_node_id=parent.node_id,
                    result_node_id=child.node_id,
                    played_move_uci=child.played_move_uci,
                    ply=child.ply,
                    tag_kinds=ordered_tags,
                    game_ids=tuple(sorted(child.game_ids)),
                )
            )
            for tag in ordered_tags:
                tag_occurrences[tag] = tag_occurrences.get(tag, 0) + occurrences

    nodes: list[EnginePrefixNode] = []
    for item in ordered_accumulators:
        legal_count = legal_move_counts[item.node_id]
        terminal_kind = _node_terminal_kind(item.position, legal_count)
        selected_games = screen_games[item.node_id]
        if terminal_kind is not None:
            status = "terminal_exact"
            selected_game_ids: tuple[str, ...] = ()
            reasons: tuple[str, ...] = ()
        elif selected_games:
            status = "screen_required"
            selected_game_ids = tuple(sorted(selected_games))
            reasons = tuple(sorted(screen_reasons[item.node_id]))
        else:
            status = "not_selected"
            selected_game_ids = ()
            reasons = ()
        nodes.append(
            EnginePrefixNode(
                node_id=item.node_id,
                parent_node_id=item.parent_node_id,
                played_move_uci=item.played_move_uci,
                ply=item.ply,
                fen=item.position.fen,
                position_id=item.position.position_id,
                replay_state_id=item.position.replay_state_id,
                side_to_move=item.position.side_to_move,
                phase=item.position.phase,
                legal_move_count=legal_count,
                repetition_count=item.repetition_count,
                opening_prefix_known=item.node_id in opening_nodes,
                terminal_kind=terminal_kind,
                game_ids=tuple(sorted(item.game_ids)),
                screen_game_ids=selected_game_ids,
                screen_status=status,
                screen_reasons=reasons,
            )
        )

    ordered_nodes = tuple(nodes)
    candidates = tuple(
        sorted(
            candidate_values,
            key=lambda item: (item.ply, item.parent_node_id, item.result_node_id),
        )
    )
    del (
        accumulators,
        candidate_values,
        child,
        item,
        legal_move_counts,
        nodes,
        opening_nodes,
        ordered_accumulators,
        parent,
        screen_games,
        screen_reasons,
        selected_games,
        tags,
    )
    contracts = _game_contracts(games)
    corpus_id = _corpus_id(contracts)
    node_receipts = tuple(
        item._content_receipt_id_unchecked() for item in ordered_nodes
    )
    graph_id = semantic_id(
        ENGINE_PREFIX_GRAPH_VERSION,
        {
            "node_count": len(ordered_nodes),
            "ordered_node_receipt_digest": _ordered_receipt_digest(node_receipts),
            "root_node_id": ROOT_PREFIX_NODE_ID,
        },
    )
    event_candidate_set_id = semantic_id(
        ENGINE_EVENT_SET_VERSION,
        {
            "candidate_count": len(candidates),
            "ordered_candidate_receipt_digest": _ordered_receipt_digest(
                item._content_receipt_id_unchecked() for item in candidates
            ),
        },
    )
    screen_nodes = tuple(
        item for item in ordered_nodes if item.screen_status == "screen_required"
    )
    screening_set_id = semantic_id(
        ENGINE_SCREENING_SET_VERSION,
        {
            "ordered_screen_node_receipt_digest": _ordered_receipt_digest(
                receipt
                for item, receipt in zip(ordered_nodes, node_receipts)
                if item.screen_status == "screen_required"
            ),
            "policy_id": policy.policy_id,
            "screen_node_count": len(screen_nodes),
        },
    )
    total_plies = sum(len(game.moves) for game in games)
    total_position_occurrences = total_plies + len(games)
    exact_avoided = total_position_occurrences - len(ordered_nodes)
    screen_game_position_occurrences = sum(
        len(item.screen_game_ids) for item in screen_nodes
    )
    nonforced_endpoint_occurrences = 2 * nonforced_transition_occurrences
    screen_eligible_endpoint_occurrences = (
        nonforced_endpoint_occurrences
        - terminal_endpoints_resolved_without_engine
    )
    same_game_endpoint_closure_searches_avoided = (
        screen_eligible_endpoint_occurrences - screen_game_position_occurrences
    )
    cross_game_screen_searches_avoided = (
        screen_game_position_occurrences - len(screen_nodes)
    )
    event_occurrence_count = sum(len(item.game_ids) for item in candidates)
    coverage = EnginePlanCoverage(
        game_count=len(games),
        total_plies=total_plies,
        total_position_occurrences=total_position_occurrences,
        unique_prefix_nodes=len(ordered_nodes),
        shared_prefix_nodes=sum(len(item.game_ids) > 1 for item in ordered_nodes),
        exact_prefix_searches_avoided=exact_avoided,
        exact_prefix_reuse_millionths=(
            exact_avoided * 1_000_000 // total_position_occurrences
        ),
        forced_transition_occurrences=forced_transition_occurrences,
        nonforced_transition_occurrences=nonforced_transition_occurrences,
        nonforced_endpoint_occurrences=nonforced_endpoint_occurrences,
        terminal_endpoints_resolved_without_engine=(
            terminal_endpoints_resolved_without_engine
        ),
        screen_eligible_endpoint_occurrences=(
            screen_eligible_endpoint_occurrences
        ),
        screen_game_position_occurrences=screen_game_position_occurrences,
        unique_screen_nodes=len(screen_nodes),
        same_game_endpoint_closure_searches_avoided=(
            same_game_endpoint_closure_searches_avoided
        ),
        cross_game_screen_searches_avoided=cross_game_screen_searches_avoided,
        total_engine_searches_avoided=(
            nonforced_endpoint_occurrences - len(screen_nodes)
        ),
        terminal_position_occurrences=terminal_position_occurrences,
        opening_position_occurrences=sum(
            len(item.game_ids) for item in ordered_nodes if item.opening_prefix_known
        ),
        opening_exit_occurrences=opening_exit_occurrences,
        event_candidate_count=len(candidates),
        event_occurrence_count=event_occurrence_count,
        tag_occurrence_counts=tuple(sorted(tag_occurrences.items())),
    )
    return EngineEventPlan(
        policy=policy,
        corpus_id=corpus_id,
        opening_corpus_id=opening_index.corpus_id,
        opening_prefix_index_id=opening_index._index_id_unchecked(),
        graph_id=graph_id,
        event_candidate_set_id=event_candidate_set_id,
        screening_set_id=screening_set_id,
        game_contracts=contracts,
        coverage=coverage,
        nodes=ordered_nodes,
        candidates=candidates,
        _games=games,
        _opening_index=opening_index,
    )


def _resolve_opening_prefix_index(
    *,
    opening_book: OpeningBook | None,
    opening_index: EngineOpeningPrefixIndex | None,
) -> EngineOpeningPrefixIndex:
    if (opening_book is None) == (opening_index is None):
        raise EngineEventPlanError(
            "provide exactly one of opening_book or opening_index"
        )
    if opening_book is not None:
        return EngineOpeningPrefixIndex.from_opening_book(opening_book)
    if opening_index is None:
        raise EngineEventPlanError("opening prefix index is missing")
    validate_engine_opening_prefix_index(opening_index)
    return opening_index


def build_engine_event_plan(
    games: Iterable[UciGame],
    *,
    policy: EngineEventPolicy = DEFAULT_ENGINE_EVENT_POLICY,
    opening_book: OpeningBook | None = None,
    opening_index: EngineOpeningPrefixIndex | None = None,
) -> EngineEventPlan:
    """Replay bounded games into one deterministic, outcome-blind work plan."""

    if isinstance(games, (str, bytes)):
        raise EngineEventPlanError("games must be an iterable of UciGame values")
    try:
        game_values = tuple(islice(iter(games), MAX_ENGINE_PLAN_GAMES + 1))
    except TypeError as exc:
        raise EngineEventPlanError("games must be an iterable of UciGame values") from exc
    if not game_values or len(game_values) > MAX_ENGINE_PLAN_GAMES:
        raise EngineEventPlanError("games are empty or exceed the planning bound")
    if any(type(game) is not UciGame for game in game_values):
        raise EngineEventPlanError("games must contain only UciGame values")
    try:
        total_plies = sum(len(game.moves) for game in game_values)
    except (AttributeError, TypeError):
        raise EngineEventPlanError("game contracts are structurally forged") from None
    if total_plies > MAX_ENGINE_PLAN_TOTAL_PLIES:
        raise EngineEventPlanError(
            "games exceed the total-ply planning work budget"
        )
    ordered_games = tuple(sorted(game_values, key=lambda game: game.match_id))
    if len({game.match_id for game in ordered_games}) != len(ordered_games):
        raise EngineEventPlanError("games contain duplicate match IDs")
    for game in ordered_games:
        try:
            game.__post_init__()
        except DomainValidationError as exc:
            raise EngineEventPlanError("game contract is invalid") from exc
        for value, label in (
            (game.match_id, "game match_id"),
            (game.white_competitor_id, "game white_competitor_id"),
            (game.black_competitor_id, "game black_competitor_id"),
        ):
            _portable_text(value, label)
    if not isinstance(policy, EngineEventPolicy):
        raise EngineEventPlanError("policy must be EngineEventPolicy")
    _typed_revalidate(policy, "engine event policy")
    resolved_opening_index = _resolve_opening_prefix_index(
        opening_book=opening_book,
        opening_index=opening_index,
    )
    return _derive_plan(ordered_games, policy, resolved_opening_index)


def _build_engine_event_plan_mapping(
    games: Iterable[UciGame],
    *,
    policy: EngineEventPolicy = DEFAULT_ENGINE_EVENT_POLICY,
    opening_book: OpeningBook | None = None,
    opening_index: EngineOpeningPrefixIndex | None = None,
) -> tuple[EngineEventPlan, dict[str, object]]:
    """Build and emit the exact same-call mapping without a second replay.

    This private orchestration seam accepts source games, never a prebuilt plan.
    Public IDs, mappings, rendering, and byte validation retain complete replay.
    """

    plan = build_engine_event_plan(
        games,
        policy=policy,
        opening_book=opening_book,
        opening_index=opening_index,
    )
    mapping, _raw = _bounded_engine_event_plan_mapping_unchecked(plan)
    return plan, mapping


def validate_engine_event_plan(plan: EngineEventPlan) -> None:
    """Complete replay validation for every public plan claim."""

    if not isinstance(plan, EngineEventPlan):
        raise EngineEventPlanError("plan must be EngineEventPlan")
    try:
        plan.__post_init__()
        expected = _derive_plan(plan._games, plan.policy, plan._opening_index)
    except EngineEventPlanError:
        raise
    except (AttributeError, TypeError, ValueError, DomainValidationError):
        raise EngineEventPlanError("plan is structurally forged") from None
    for name in (
        "corpus_id",
        "opening_corpus_id",
        "opening_prefix_index_id",
        "graph_id",
        "event_candidate_set_id",
        "screening_set_id",
        "game_contracts",
        "coverage",
        "nodes",
        "candidates",
    ):
        if getattr(plan, name) != getattr(expected, name):
            raise EngineEventPlanError(
                f"plan {name} disagrees with complete retained-game replay"
            )


def render_engine_event_plan_bytes(plan: EngineEventPlan) -> bytes:
    validate_engine_event_plan(plan)
    _mapping, raw = _bounded_engine_event_plan_mapping_unchecked(plan)
    return raw


def validate_engine_event_plan_bytes(
    raw: bytes,
    games: Iterable[UciGame],
    *,
    policy: EngineEventPolicy = DEFAULT_ENGINE_EVENT_POLICY,
    opening_book: OpeningBook | None = None,
    opening_index: EngineOpeningPrefixIndex | None = None,
) -> EngineEventPlan:
    """Rebuild from typed games/policy and require exact canonical plan bytes."""

    if not isinstance(raw, bytes) or not raw or len(raw) > MAX_ENGINE_PLAN_OUTPUT_BYTES:
        raise EngineEventPlanError("engine plan bytes are empty or exceed their bound")
    plan = build_engine_event_plan(
        games,
        policy=policy,
        opening_book=opening_book,
        opening_index=opening_index,
    )
    if render_engine_event_plan_bytes(plan) != raw:
        raise EngineEventPlanError("engine plan bytes disagree with complete source replay")
    return plan


__all__ = [
    "DEFAULT_ENGINE_EVENT_POLICY",
    "ENGINE_EVENT_PLAN_VERSION",
    "ENGINE_EVENT_POLICY_VERSION",
    "ENGINE_OPENING_PREFIX_INDEX_VERSION",
    "MAX_ENGINE_PLAN_GAMES",
    "MAX_ENGINE_PLAN_OUTPUT_BYTES",
    "MAX_ENGINE_PLAN_TOTAL_PLIES",
    "EngineEventCandidate",
    "EngineEventPlan",
    "EngineEventPlanError",
    "EngineEventPolicy",
    "EngineGameContract",
    "EngineOpeningPrefixIndex",
    "EnginePlanCoverage",
    "EnginePrefixNode",
    "build_engine_event_plan",
    "load_bundled_engine_opening_prefix_index",
    "render_engine_event_plan_bytes",
    "validate_engine_event_plan",
    "validate_engine_event_plan_bytes",
    "validate_engine_opening_prefix_index",
    "validate_engine_event_source_label",
]
