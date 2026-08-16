"""Pinned, exact-position opening records and transposition-aware lookup."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import hashlib
from importlib import resources
import io
from itertools import islice
import re
from types import MappingProxyType
from typing import Mapping, Sequence

from probability_lab.canonical import semantic_id
from probability_lab.chess_classification import (
    CHESS_POSITION_ID_VERSION,
    MAX_CLASSIFICATION_PLIES,
    ChessClassificationError,
    PositionFacts,
    classify_uci_game,
    replay_uci_positions,
)
from probability_lab.domain import DomainValidationError, require_nonempty
from probability_lab.stockfish import UciGame


LICHESS_OPENING_TSV_SCHEMA_VERSION = "lichess-chess-openings-all-tsv-v1"
OPENING_CLASSIFIER_VERSION = "deepest-exact-position-backtrack-v1"
DEFAULT_CORPUS_NAME = "lichess-org/chess-openings"
BUNDLED_LICHESS_OPENING_VERSION = (
    "lichess-chess-openings@4b8622759e7ae6f93f011cc6c83a3823401ab45e"
)
BUNDLED_LICHESS_OPENING_SHA256 = (
    "a91978578a76fc52e2aab69f333608a9195eefc70ca5c8fc66a8bd999a4f73c1"
)
BUNDLED_LICHESS_OPENING_CORPUS_ID = (
    "opening-corpus-v1:ecdadc881c8ac4c8c86c8080833edc7032b97a1e117f8e950cd102ac572a94ea"
)
MAX_OPENING_CORPUS_BYTES = 8 * 1024 * 1024
MAX_OPENING_RECORDS = 20_000
MAX_OPENING_LINE_BYTES = 32 * 1024
MAX_OPENING_NAME_CHARS = 300
MAX_OPENING_PGN_CHARS = 4_000
MAX_OPENING_UCI_CHARS = 2_000
MAX_OPENING_PLIES = 200

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ECO_RE = re.compile(r"^[A-E][0-9]{2}$")
_EXPECTED_COLUMNS = ("eco", "name", "pgn", "uci", "epd")


class OpeningClassificationError(DomainValidationError):
    """A pinned corpus or exact-position classification violated its contract."""


def _clean_source_text(value: str, field_name: str, maximum: int) -> str:
    cleaned = require_nonempty(value, field_name)
    if cleaned != value or len(cleaned) > maximum:
        raise OpeningClassificationError(
            f"{field_name} must be trimmed text no longer than {maximum} characters"
        )
    if any(ord(character) < 32 or ord(character) == 127 for character in cleaned):
        raise OpeningClassificationError(f"{field_name} contains a control character")
    return cleaned


@dataclass(frozen=True, slots=True)
class OpeningRecord:
    record_id: str
    eco: str
    name: str
    pgn: str
    uci: tuple[str, ...]
    epd: str
    position_id: str
    corpus_content_sha256: str
    first_source_row: int

    def __post_init__(self) -> None:
        if not isinstance(self.record_id, str) or not re.fullmatch(
            r"opening-record-v1:[0-9a-f]{64}", self.record_id
        ):
            raise OpeningClassificationError("record_id is malformed")
        if not isinstance(self.eco, str) or not _ECO_RE.fullmatch(self.eco):
            raise OpeningClassificationError("eco must be an A00-E99 code")
        _clean_source_text(self.name, "name", MAX_OPENING_NAME_CHARS)
        _clean_source_text(self.pgn, "pgn", MAX_OPENING_PGN_CHARS)
        if not 1 <= len(self.uci) <= MAX_OPENING_PLIES:
            raise OpeningClassificationError("uci path is outside its ply bound")
        if not isinstance(self.epd, str) or len(self.epd.split()) != 4:
            raise OpeningClassificationError("epd must contain exactly four fields")
        if not isinstance(self.position_id, str) or not re.fullmatch(
            re.escape(f"{CHESS_POSITION_ID_VERSION}:") + r"[0-9a-f]{64}",
            self.position_id,
        ):
            raise OpeningClassificationError("position_id is malformed")
        if not isinstance(self.corpus_content_sha256, str) or not _SHA256_RE.fullmatch(
            self.corpus_content_sha256
        ):
            raise OpeningClassificationError("record corpus hash is malformed")
        if semantic_id(CHESS_POSITION_ID_VERSION, {"epd": self.epd}) != self.position_id:
            raise OpeningClassificationError("record position_id disagrees with EPD")
        try:
            replayed = replay_uci_positions(
                self.uci, match_id=f"opening-record:{self.record_id}"
            )[-1]
        except ChessClassificationError as exc:
            raise OpeningClassificationError("record UCI path is not legal") from exc
        if replayed.position_key != self.epd:
            raise OpeningClassificationError("record UCI path disagrees with EPD")
        if (
            isinstance(self.first_source_row, bool)
            or not isinstance(self.first_source_row, int)
            or not 2 <= self.first_source_row <= MAX_OPENING_RECORDS + 1
        ):
            raise OpeningClassificationError("first_source_row is outside its bound")
        expected_record_id = semantic_id(
            "opening-record-v1",
            {
                "content_sha256": self.corpus_content_sha256,
                "eco": self.eco,
                "epd": self.epd,
                "first_source_row": self.first_source_row,
                "name": self.name,
                "pgn": self.pgn,
                "schema_version": LICHESS_OPENING_TSV_SCHEMA_VERSION,
                "uci": list(self.uci),
            },
        )
        if expected_record_id != self.record_id:
            raise OpeningClassificationError("record_id disagrees with record content")

    @property
    def label(self) -> tuple[str, str]:
        return (self.eco, self.name)


@dataclass(frozen=True, slots=True)
class OpeningBook:
    corpus_id: str
    corpus_name: str
    corpus_version: str
    content_sha256: str
    schema_version: str
    records: tuple[OpeningRecord, ...]
    duplicate_row_count: int
    _by_epd: Mapping[str, tuple[OpeningRecord, ...]] = field(
        repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not isinstance(self.corpus_id, str) or not re.fullmatch(
            r"opening-corpus-v1:[0-9a-f]{64}", self.corpus_id
        ):
            raise OpeningClassificationError("corpus_id is malformed")
        _clean_source_text(self.corpus_name, "corpus_name", 300)
        _clean_source_text(self.corpus_version, "corpus_version", 300)
        if not isinstance(self.content_sha256, str) or not _SHA256_RE.fullmatch(
            self.content_sha256
        ):
            raise OpeningClassificationError("content_sha256 is malformed")
        if self.schema_version != LICHESS_OPENING_TSV_SCHEMA_VERSION:
            raise OpeningClassificationError("opening corpus schema is unsupported")
        if not 1 <= len(self.records) <= MAX_OPENING_RECORDS:
            raise OpeningClassificationError("opening corpus record count is outside its bound")
        if len({record.record_id for record in self.records}) != len(self.records):
            raise OpeningClassificationError("opening corpus contains duplicate record IDs")
        expected_corpus_id = semantic_id(
            "opening-corpus-v1",
            {
                "content_sha256": self.content_sha256,
                "corpus_name": self.corpus_name,
                "corpus_version": self.corpus_version,
                "schema_version": self.schema_version,
            },
        )
        if expected_corpus_id != self.corpus_id:
            raise OpeningClassificationError("corpus_id disagrees with corpus metadata")
        if any(
            record.corpus_content_sha256 != self.content_sha256
            for record in self.records
        ):
            raise OpeningClassificationError("record belongs to a different corpus hash")
        if (
            isinstance(self.duplicate_row_count, bool)
            or not isinstance(self.duplicate_row_count, int)
            or not 0 <= self.duplicate_row_count <= MAX_OPENING_RECORDS
        ):
            raise OpeningClassificationError("duplicate_row_count is outside its bound")
        expected: dict[str, list[OpeningRecord]] = {}
        for record in self.records:
            expected.setdefault(record.epd, []).append(record)
        normalized = {
            epd: tuple(sorted(items, key=lambda item: item.record_id))
            for epd, items in sorted(expected.items())
        }
        if dict(self._by_epd) != normalized:
            raise OpeningClassificationError("opening corpus index disagrees with records")
        object.__setattr__(self, "_by_epd", MappingProxyType(normalized))

    def records_for(self, position: PositionFacts) -> tuple[OpeningRecord, ...]:
        if not isinstance(position, PositionFacts):
            raise OpeningClassificationError("position must be PositionFacts")
        return self._by_epd.get(position.position_key, ())


@dataclass(frozen=True, slots=True)
class OpeningPathMatch:
    game_position_index: int
    position_id: str
    epd: str
    record_ids: tuple[str, ...]
    labels: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if (
            isinstance(self.game_position_index, bool)
            or not isinstance(self.game_position_index, int)
            or not 0 <= self.game_position_index <= 700
        ):
            raise OpeningClassificationError("game_position_index is outside its bound")
        if not isinstance(self.position_id, str) or not re.fullmatch(
            re.escape(f"{CHESS_POSITION_ID_VERSION}:") + r"[0-9a-f]{64}",
            self.position_id,
        ):
            raise OpeningClassificationError("path position_id is malformed")
        if not isinstance(self.epd, str) or len(self.epd.split()) != 4:
            raise OpeningClassificationError("path EPD is malformed")
        if semantic_id(CHESS_POSITION_ID_VERSION, {"epd": self.epd}) != self.position_id:
            raise OpeningClassificationError("path position_id disagrees with EPD")
        if not self.record_ids or tuple(sorted(set(self.record_ids))) != self.record_ids:
            raise OpeningClassificationError("path record IDs must be sorted and unique")
        if not self.labels or tuple(sorted(set(self.labels))) != self.labels:
            raise OpeningClassificationError("path labels must be sorted and unique")


@dataclass(frozen=True, slots=True)
class OpeningClassification:
    classification_id: str
    match_id: str
    corpus_id: str
    classifier_version: str
    status: str
    selected_game_position_index: int | None
    selected_position_id: str | None
    eco: str | None
    name: str | None
    matched_record_ids: tuple[str, ...]
    path_matches: tuple[OpeningPathMatch, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.classification_id, str) or not re.fullmatch(
            r"opening-classification-v1:[0-9a-f]{64}", self.classification_id
        ):
            raise OpeningClassificationError("classification_id is malformed")
        require_nonempty(self.match_id, "match_id")
        if not isinstance(self.corpus_id, str) or not re.fullmatch(
            r"opening-corpus-v1:[0-9a-f]{64}", self.corpus_id
        ):
            raise OpeningClassificationError("classification corpus_id is malformed")
        if self.classifier_version != OPENING_CLASSIFIER_VERSION:
            raise OpeningClassificationError("opening classifier version is unsupported")
        if self.status not in {"classified", "unknown", "ambiguous"}:
            raise OpeningClassificationError("opening classification status is unsupported")
        if tuple(sorted(self.path_matches, key=lambda item: item.game_position_index)) != self.path_matches:
            raise OpeningClassificationError("opening path matches are not chronological")
        if len({item.game_position_index for item in self.path_matches}) != len(
            self.path_matches
        ):
            raise OpeningClassificationError("opening path matches repeat a game position")
        if self.status == "unknown":
            if any(
                value is not None
                for value in (
                    self.selected_game_position_index,
                    self.selected_position_id,
                    self.eco,
                    self.name,
                )
            ) or self.matched_record_ids or self.path_matches:
                raise OpeningClassificationError("unknown opening must not carry inferred labels")
            expected_identity = {
                "classifier_version": self.classifier_version,
                "corpus_id": self.corpus_id,
                "match_id": self.match_id,
                "status": "unknown",
            }
            if semantic_id("opening-classification-v1", expected_identity) != self.classification_id:
                raise OpeningClassificationError("classification_id disagrees with unknown result")
            return
        if (
            isinstance(self.selected_game_position_index, bool)
            or not isinstance(self.selected_game_position_index, int)
            or not 0 <= self.selected_game_position_index <= 700
        ):
            raise OpeningClassificationError("selected game position is invalid")
        if not isinstance(self.selected_position_id, str):
            raise OpeningClassificationError("selected position identity is missing")
        if not self.matched_record_ids:
            raise OpeningClassificationError("selected opening has no exact records")
        if not self.path_matches or (
            self.path_matches[-1].game_position_index
            != self.selected_game_position_index
        ):
            raise OpeningClassificationError("selection is not the deepest exact path match")
        selected = self.path_matches[-1]
        if (
            selected.position_id != self.selected_position_id
            or selected.record_ids != self.matched_record_ids
        ):
            raise OpeningClassificationError("selected fields disagree with deepest path match")
        if self.status == "classified":
            if not isinstance(self.eco, str) or not _ECO_RE.fullmatch(self.eco):
                raise OpeningClassificationError("classified opening has no ECO")
            _clean_source_text(self.name, "classified name", MAX_OPENING_NAME_CHARS)
            if selected.labels != ((self.eco, self.name),):
                raise OpeningClassificationError("selected label disagrees with exact records")
        elif self.eco is not None or self.name is not None:
            raise OpeningClassificationError("ambiguous opening must not choose a label")
        elif len(selected.labels) < 2:
            raise OpeningClassificationError("ambiguous opening requires conflicting labels")
        expected_identity = {
            "classifier_version": self.classifier_version,
            "corpus_id": self.corpus_id,
            "eco": self.eco,
            "match_id": self.match_id,
            "name": self.name,
            "path": [
                {
                    "epd": item.epd,
                    "game_position_index": item.game_position_index,
                    "labels": [list(label) for label in item.labels],
                    "position_id": item.position_id,
                    "record_ids": list(item.record_ids),
                }
                for item in self.path_matches
            ],
            "selected_position_id": self.selected_position_id,
            "status": self.status,
        }
        if semantic_id("opening-classification-v1", expected_identity) != self.classification_id:
            raise OpeningClassificationError("classification_id disagrees with result content")


def _bounded_lines(raw_content: bytes) -> None:
    if not isinstance(raw_content, bytes):
        raise OpeningClassificationError("opening corpus must be exact bytes")
    if not 1 <= len(raw_content) <= MAX_OPENING_CORPUS_BYTES:
        raise OpeningClassificationError(
            f"opening corpus must be 1-{MAX_OPENING_CORPUS_BYTES} bytes"
        )
    line_count = 0
    line_length = 0
    for byte in raw_content:
        line_length += 1
        if line_length > MAX_OPENING_LINE_BYTES:
            raise OpeningClassificationError("opening corpus contains an overlong line")
        if byte == 10:
            line_count += 1
            line_length = 0
            if line_count > MAX_OPENING_RECORDS + 1:
                raise OpeningClassificationError("opening corpus exceeds its row bound")
    if line_length:
        line_count += 1
    if not 2 <= line_count <= MAX_OPENING_RECORDS + 1:
        raise OpeningClassificationError("opening corpus has no bounded data rows")


def load_lichess_opening_tsv(
    raw_content: bytes,
    *,
    corpus_version: str,
    expected_sha256: str,
    corpus_name: str = DEFAULT_CORPUS_NAME,
) -> OpeningBook:
    """Load exact local ``dist/all.tsv`` bytes under a mandatory content pin.

    The admitted build schema is ``eco/name/pgn/uci/epd``.  Every UCI path is
    independently replayed, and its resulting legal-position EPD must agree
    exactly with the source EPD before the row can enter the book.
    """

    _bounded_lines(raw_content)
    corpus_name = _clean_source_text(corpus_name, "corpus_name", 300)
    corpus_version = _clean_source_text(corpus_version, "corpus_version", 300)
    if not isinstance(expected_sha256, str) or not _SHA256_RE.fullmatch(
        expected_sha256
    ):
        raise OpeningClassificationError("expected_sha256 must be lowercase SHA-256")
    digest = hashlib.sha256(raw_content).hexdigest()
    if digest != expected_sha256:
        raise OpeningClassificationError("opening corpus content hash disagrees with pin")
    if b"\x00" in raw_content:
        raise OpeningClassificationError("opening corpus contains NUL")
    try:
        text = raw_content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise OpeningClassificationError("opening corpus must be UTF-8") from exc

    reader = csv.reader(io.StringIO(text, newline=""), delimiter="\t", strict=True)
    try:
        header = next(reader)
    except (StopIteration, csv.Error) as exc:
        raise OpeningClassificationError("opening corpus has no readable header") from exc
    if tuple(header) != _EXPECTED_COLUMNS:
        raise OpeningClassificationError(
            "opening corpus header must be exactly eco/name/pgn/uci/epd"
        )
    corpus_id = semantic_id(
        "opening-corpus-v1",
        {
            "content_sha256": digest,
            "corpus_name": corpus_name,
            "corpus_version": corpus_version,
            "schema_version": LICHESS_OPENING_TSV_SCHEMA_VERSION,
        },
    )
    records: list[OpeningRecord] = []
    exact_rows: set[tuple[str, str, str, str, str]] = set()
    duplicate_rows = 0
    try:
        for row_number, row in enumerate(reader, start=2):
            if row_number > MAX_OPENING_RECORDS + 1:
                raise OpeningClassificationError("opening corpus exceeds its row bound")
            if len(row) != len(_EXPECTED_COLUMNS):
                raise OpeningClassificationError(
                    f"opening row {row_number}: expected five TSV fields"
                )
            raw_row = tuple(row)
            if raw_row in exact_rows:
                duplicate_rows += 1
                continue
            exact_rows.add(raw_row)
            eco, name, pgn, uci_text, epd = raw_row
            if not _ECO_RE.fullmatch(eco):
                raise OpeningClassificationError(
                    f"opening row {row_number}: invalid ECO code"
                )
            name = _clean_source_text(name, f"opening row {row_number} name", MAX_OPENING_NAME_CHARS)
            pgn = _clean_source_text(pgn, f"opening row {row_number} pgn", MAX_OPENING_PGN_CHARS)
            uci_text = _clean_source_text(
                uci_text, f"opening row {row_number} uci", MAX_OPENING_UCI_CHARS
            )
            epd = _clean_source_text(epd, f"opening row {row_number} epd", 120)
            uci = tuple(uci_text.split(" "))
            if not 1 <= len(uci) <= MAX_OPENING_PLIES or any(not token for token in uci):
                raise OpeningClassificationError(
                    f"opening row {row_number}: UCI path is outside its bound"
                )
            try:
                final = replay_uci_positions(
                    uci,
                    match_id=f"opening-corpus-row:{row_number}",
                )[-1]
            except ChessClassificationError as exc:
                raise OpeningClassificationError(
                    f"opening row {row_number}: UCI path is not a legal mainline"
                ) from exc
            if final.position_key != epd:
                raise OpeningClassificationError(
                    f"opening row {row_number}: UCI path and EPD disagree"
                )
            records.append(
                OpeningRecord(
                    record_id=semantic_id(
                        "opening-record-v1",
                        {
                            "content_sha256": digest,
                            "eco": eco,
                            "epd": epd,
                            "first_source_row": row_number,
                            "name": name,
                            "pgn": pgn,
                            "schema_version": LICHESS_OPENING_TSV_SCHEMA_VERSION,
                            "uci": list(uci),
                        },
                    ),
                    eco=eco,
                    name=name,
                    pgn=pgn,
                    uci=uci,
                    epd=epd,
                    position_id=final.position_id,
                    corpus_content_sha256=digest,
                    first_source_row=row_number,
                )
            )
    except csv.Error as exc:
        raise OpeningClassificationError("opening corpus contains malformed TSV") from exc
    if not records:
        raise OpeningClassificationError("opening corpus contains no unique records")
    records.sort(key=lambda item: item.record_id)
    by_epd: dict[str, list[OpeningRecord]] = {}
    for record in records:
        by_epd.setdefault(record.epd, []).append(record)
    frozen_index = MappingProxyType(
        {
            epd: tuple(sorted(items, key=lambda item: item.record_id))
            for epd, items in sorted(by_epd.items())
        }
    )
    return OpeningBook(
        corpus_id=corpus_id,
        corpus_name=corpus_name,
        corpus_version=corpus_version,
        content_sha256=digest,
        schema_version=LICHESS_OPENING_TSV_SCHEMA_VERSION,
        records=tuple(records),
        duplicate_row_count=duplicate_rows,
        _by_epd=frozen_index,
    )


def load_bundled_lichess_openings() -> OpeningBook:
    """Load the packaged, reviewed CC0 snapshot under its immutable pins."""

    resource = resources.files("probability_lab").joinpath(
        "data", "lichess_openings", "all.tsv"
    )
    try:
        with resource.open("rb") as stream:
            raw_content = stream.read(MAX_OPENING_CORPUS_BYTES + 1)
    except (FileNotFoundError, IsADirectoryError, OSError) as exc:
        raise OpeningClassificationError(
            "bundled opening corpus is unavailable"
        ) from exc
    if len(raw_content) > MAX_OPENING_CORPUS_BYTES:
        raise OpeningClassificationError("bundled opening corpus exceeds its byte bound")
    book = load_lichess_opening_tsv(
        raw_content,
        corpus_version=BUNDLED_LICHESS_OPENING_VERSION,
        expected_sha256=BUNDLED_LICHESS_OPENING_SHA256,
    )
    if book.corpus_id != BUNDLED_LICHESS_OPENING_CORPUS_ID:
        raise OpeningClassificationError("bundled opening corpus identity disagrees with pin")
    return book


def classify_opening_positions(
    positions: Sequence[PositionFacts], *, book: OpeningBook
) -> OpeningClassification:
    """Classify by scanning backwards to the deepest exact named position."""

    if not isinstance(book, OpeningBook):
        raise OpeningClassificationError("book must be an OpeningBook")
    if isinstance(positions, (str, bytes)):
        raise OpeningClassificationError("positions must be a non-empty sequence")
    try:
        position_list = tuple(
            islice(iter(positions), MAX_CLASSIFICATION_PLIES + 2)
        )
    except TypeError as exc:
        raise OpeningClassificationError(
            "positions must be a non-empty sequence"
        ) from exc
    if not position_list:
        raise OpeningClassificationError("positions must be a non-empty sequence")
    if len(position_list) > MAX_CLASSIFICATION_PLIES + 1:
        raise OpeningClassificationError(
            "opening positions exceed the standard replay bound"
        )
    if any(not isinstance(item, PositionFacts) for item in position_list):
        raise OpeningClassificationError("positions must contain PositionFacts")
    match_id = position_list[0].match_id
    if any(item.match_id != match_id for item in position_list):
        raise OpeningClassificationError("opening positions mix game identities")
    if tuple(item.position_index for item in position_list) != tuple(range(len(position_list))):
        raise OpeningClassificationError("opening positions are not contiguous from zero")

    path: list[OpeningPathMatch] = []
    for position in position_list:
        records = book.records_for(position)
        if not records:
            continue
        if any(
            record.position_id != position.position_id or record.epd != position.position_key
            for record in records
        ):
            raise OpeningClassificationError("opening index returned mismatched position records")
        path.append(
            OpeningPathMatch(
                game_position_index=position.position_index,
                position_id=position.position_id,
                epd=position.position_key,
                record_ids=tuple(sorted(record.record_id for record in records)),
                labels=tuple(sorted({record.label for record in records})),
            )
        )

    if not path:
        identity = {
            "classifier_version": OPENING_CLASSIFIER_VERSION,
            "corpus_id": book.corpus_id,
            "match_id": match_id,
            "status": "unknown",
        }
        return OpeningClassification(
            classification_id=semantic_id("opening-classification-v1", identity),
            match_id=match_id,
            corpus_id=book.corpus_id,
            classifier_version=OPENING_CLASSIFIER_VERSION,
            status="unknown",
            selected_game_position_index=None,
            selected_position_id=None,
            eco=None,
            name=None,
            matched_record_ids=(),
            path_matches=(),
        )

    selected = path[-1]
    status = "classified" if len(selected.labels) == 1 else "ambiguous"
    eco, name = selected.labels[0] if status == "classified" else (None, None)
    identity = {
        "classifier_version": OPENING_CLASSIFIER_VERSION,
        "corpus_id": book.corpus_id,
        "eco": eco,
        "match_id": match_id,
        "name": name,
        "path": [
            {
                "epd": item.epd,
                "game_position_index": item.game_position_index,
                "labels": [list(label) for label in item.labels],
                "position_id": item.position_id,
                "record_ids": list(item.record_ids),
            }
            for item in path
        ],
        "selected_position_id": selected.position_id,
        "status": status,
    }
    return OpeningClassification(
        classification_id=semantic_id("opening-classification-v1", identity),
        match_id=match_id,
        corpus_id=book.corpus_id,
        classifier_version=OPENING_CLASSIFIER_VERSION,
        status=status,
        selected_game_position_index=selected.game_position_index,
        selected_position_id=selected.position_id,
        eco=eco,
        name=name,
        matched_record_ids=selected.record_ids,
        path_matches=tuple(path),
    )


def classify_opening_game(
    game: UciGame,
    *,
    book: OpeningBook,
    expected_fens: Sequence[str] | None = None,
) -> OpeningClassification:
    """Replay and classify an existing source-neutral UCI game."""

    try:
        positions = classify_uci_game(game, expected_fens=expected_fens)
    except ChessClassificationError as exc:
        raise OpeningClassificationError("game cannot be legally replayed") from exc
    return classify_opening_positions(positions, book=book)


__all__ = [
    "BUNDLED_LICHESS_OPENING_CORPUS_ID",
    "BUNDLED_LICHESS_OPENING_SHA256",
    "BUNDLED_LICHESS_OPENING_VERSION",
    "DEFAULT_CORPUS_NAME",
    "LICHESS_OPENING_TSV_SCHEMA_VERSION",
    "MAX_OPENING_CORPUS_BYTES",
    "MAX_OPENING_RECORDS",
    "OPENING_CLASSIFIER_VERSION",
    "OpeningBook",
    "OpeningClassification",
    "OpeningClassificationError",
    "OpeningPathMatch",
    "OpeningRecord",
    "classify_opening_game",
    "classify_opening_positions",
    "load_bundled_lichess_openings",
    "load_lichess_opening_tsv",
]
