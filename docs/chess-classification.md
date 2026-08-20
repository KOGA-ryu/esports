# Deterministic chess classification contract

This layer gives later player-profile and matchup models a fixed vocabulary for
legal board positions. It does not call Stockfish, use a network, estimate move
quality, or infer an opening name from similar-looking positions.

## Public seams

- `replay_uci_positions(moves, match_id=..., expected_fens=None)` replays zero
  through 700 standard-chess UCI plies and returns the initial position plus
  every post-move `PositionFacts` value.
- `classify_uci_game(game, expected_fens=None)` consumes the existing
  source-neutral `stockfish.UciGame` model.
- `classify_performance_game(analysis)` consumes the existing
  `PerformanceGameAnalysis` seam. Engine scores are ignored; its complete FEN
  sequence is used only as an exact alignment assertion.
- `load_lichess_opening_tsv(bytes, corpus_version=..., expected_sha256=...)`
  admits exact local `dist/all.tsv` bytes only after the caller supplies a
  lowercase SHA-256 pin and corpus version.
- `load_bundled_lichess_openings()` reads at most the corpus byte bound from the
  packaged reviewed snapshot and applies its compiled-in version, SHA-256, and
  semantic corpus-ID pins.
- `classify_opening_game(game, book=..., expected_fens=None)` and
  `classify_opening_positions(positions, book=...)` scan backwards to the
  deepest exact named position.

## Position identity

`PositionFacts.fen` uses Stockfish-compatible six-field FEN. The
`position_key` is the first four EPD fields:

1. piece placement;
2. side to move;
3. castling rights; and
4. an en-passant square only when the side to move has a legal en-passant
   capture.

The internal replay state temporarily retains a raw double-push target so that
the next move can be validated. It is not serialized when no legal capture
exists. Halfmove and fullmove counters remain in FEN and `replay_state_id`, but
are intentionally absent from `position_id`. Thus legal transpositions converge
on one opening position while different sides to move, castling rights, or
legally effective en-passant rights remain distinct.

Every public semantic ID is recomputed from its content during construction.
FEN fields, board facts, position chronology, corpus metadata, corpus records,
path selections, and classification labels are cross-checked rather than
trusted because their strings have the right shape.

## Mechanical board facts

Each position records, separately for White and Black:

- piece counts and conventional material points (`P=1, N/B=3, R=5, Q=9`);
- non-pawn material;
- doubled-pawn excess, isolated pawns, passed pawns, and pawn islands;
- king square, current check state, castling availability/history;
- pawns on the three immediately forward king-shield squares; and
- nearby files lacking a friendly pawn.

These are definitions, not claims of strategic strength. For example,
`friendly_pawnless_king_files` is not called an open file because an opposing
pawn may still occupy it.

Phase is a versioned, deterministic heuristic:

- `endgame` when combined non-pawn material is at most 14, or both queens are
  absent and combined non-pawn material is at most 26;
- `opening` through ply 20 while combined non-pawn material is at least 46;
- otherwise `middlegame`.

Changing any formula requires a new classifier version. Stored raw move paths
and positions remain the recalculation source; aggregates should not replace
them.

## Opening corpus boundary

The admitted TSV header is exactly:

```text
eco	name	pgn	uci	epd
```

Before materialization, the loader bounds bytes, lines, rows, and line length.
It then requires UTF-8, an exact header, valid `A00`-`E99` codes, bounded text,
one through 200 UCI plies, and a fully legal standard-start replay. The replayed
EPD must equal the source EPD exactly. Exact duplicate rows are idempotent.
Different ECO/name labels for one exact EPD remain `ambiguous`; the classifier
does not choose between them. If no exact path position appears in the book,
the result is `unknown` with no fabricated label.

The loader is compatible with the locally generated official
`lichess-org/chess-openings` `dist/all.tsv` contract. A read-only acceptance run
against commit `4b8622759e7ae6f93f011cc6c83a3823401ab45e` and SHA-256
`a91978578a76fc52e2aab69f333608a9195eefc70ca5c8fc66a8bd999a4f73c1`
admitted 3,810 unique records and 3,810 exact EPD keys. Those bytes are not
fetched at runtime: the reviewed CC0 snapshot, license, and build provenance are
packaged under `probability_lab/data/lichess_openings/`. A caller may instead
provision another exact reviewed build through the explicit pinned loader.

## Deliberate limits

- Standard chess from the normal initial position only; no Chess960, variants,
  arbitrary FEN starts, or incomplete games.
- Opening labels come only from the pinned local corpus. No fuzzy move-prefix,
  nearest-position, language-model, or online lookup fallback exists.
- Board facts do not include tactics, evaluation, clock pressure, move quality,
  or causality. Those require separately versioned evidence and definitions.
- This layer produces position/path evidence. Chronological aggregation,
  uncertainty, player profiles, matchup scoring, and probability calibration
  remain downstream work.
