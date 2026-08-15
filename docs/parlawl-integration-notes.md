# ParlAWL integration notes

## Review boundary

The local `/Users/kogaryu/dev/parlawl` repository was inspected read-only at
commit `5080fe33932a2be3ed6a30f2a434d4257c8a7c60`. Its pre-existing modified
reporting files were not touched. No cache content or credential value was
opened or copied, no executable was launched, and no Lichess or Stockfish call
was made.

## Reusable contracts found

- `libs/lichess/` has constrained request models and centralized builders for
  Lichess puzzle detail, daily, next, batch, activity, replay, and dashboard
  endpoints. `LichessClient` separates transport results from normalized puzzle
  and source-game objects.
- `PuzzleSupplyCoordinator` provides an injectable batch fetcher, one in-flight
  request, explicit `429` handling, a 60-second cooldown, and cache fallback.
- `PuzzleSupplyCache` uses atomic `QSaveFile` writes, sanitized difficulty keys,
  and JSON batches. `SourceGamePgnCache` atomically caches PGN by sanitized game
  ID, but uses temporary storage and is explicitly not canonical evidence.
- Domain shapes retain puzzle/source identifiers, fetched-at UTC values, player
  names and ratings, raw response JSON, source PGN, opening, FEN, themes, and
  solution moves.
- The C++ PGN helper extracts headers, opening/ECO, and a main-line move list
  after removing comments, variations, annotations, and results.
- `StockfishReviewController` is a local UCI subprocess wrapper. It keys its
  in-memory cache by engine path plus FEN, enables `UCI_ShowWDL`, parses
  centipawn/mate/WDL/PV/best-move output, and normalizes results to White.
- The Python analysis worker uses `python-chess` and a configured local
  Stockfish executable for bounded-depth, multi-PV analysis. Engine path,
  depth, window, and multi-PV settings cross a versioned JSON worker boundary.

## What should not be reused directly

- ParlAWL is Qt/C++ with desktop, puzzle-training, reporting, and persistence
  concerns. Making it a dependency would pull app-specific baggage into a small
  Python probability core.
- Its PGN helpers are useful for display and replay, but they do not enforce the
  strict UTC, required-header, result, identity, or no-lookahead contract needed
  here. Milestone 1's strict parser is intentionally independent.
- Lichess transport is live and token-bearing. ParlAWL resolves a token from the
  process environment or a launch-directory `.env`, and can also retain it in
  desktop settings. Those credential paths must never be imported into evidence
  or copied into this project.
- The puzzle and PGN caches are replaceable runtime conveniences, not
  content-addressed, append-only acquisitions. They cannot seed this ledger as
  authoritative historical evidence.
- Stockfish position evaluation is not a pre-match match-outcome model. Feeding
  post-start moves, FENs, or engine analysis into pre-match forecasts would be
  direct lookahead.

## Reuse decision

Use a **later adapter**, not a repository dependency. The safe future route is:

1. Keep the generic observation/model/ledger contracts in this repository.
2. Design a separate optional Lichess acquisition adapter using ParlAWL's typed
   request and coordinator ideas: constrained request objects, injectable
   transport, explicit cooldown, exact raw preservation, and credential-free
   persisted metadata.
3. If full legal PGN replay or engine analysis becomes necessary, evaluate
   `python-chess` as an explicit optional dependency and record its version and
   license. Keep engine-derived post-game analysis in a separate evidence class.
4. Treat any ParlAWL cache import as an explicit provenance migration, never as
   proof of when the data was publicly available.

No license, copying notice, or third-party notice was tracked in the reviewed
ParlAWL tree. Therefore no ParlAWL source was copied. Licensing and provenance
must be clarified before extraction or redistribution; design-level adaptation
is the only recommendation in this milestone.

## Milestone 3 outcome

The later adapter is now implemented independently. It does not import
`python-chess`, ParlAWL code, or ParlAWL runtime state. A dependency-free strict
SAN replay module emits UCI moves, and a standard-library subprocess boundary
speaks directly to a separately installed Stockfish executable. Engine analysis
remains append-only post-game evidence and is not a pre-match model feature.
