# Architecture

## Boundary map

```text
local PGN bytes OR one bounded public Lichess NDJSON response
    -> exact source acquisition + append-only assessment
    -> strict chess adapter
    -> validated generic match observations
    -> chronological train/held-out split
    -> training-only parameter selection
    -> forecast-before-update backtester with fixed selected parameters
    -> immutable input snapshots + W/D/L forecasts + outcomes
    -> append-only SQLite ledger (authority)
    -> deterministic derived metrics and read-only reports

validated Lichess NDJSON with SAN moves
    -> strict legal SAN replay into UCI moves
    -> one local Stockfish UCI subprocess
    -> fixed-node, one-thread, cleared-hash position evaluations
    -> post-game move and game features
    -> append-only engine evidence tables
    -> read-only Stockfish report
```

The chess adapter is the only chess-specific ingestion boundary. It maps White
to generic side A, Black to side B, and PGN results to generic W/D/L outcomes.
The model is consumed through `ProbabilityModel`, so a later Counter-Strike
adapter and model can produce the same forecast and evaluation objects without
redefining the ledger contract.

## Authority and identities

Semantic identifiers are SHA-256 hashes of canonical JSON identity fields.
Match identity excludes mutable result and rating fields, so a corrected result
cannot masquerade as a new match. Model identity includes every model parameter.
Snapshot and forecast identities include their exact inputs.

SQLite is the authority. Its additive initial migration creates:

- `competitors`
- `match_observations`
- `evidence_inputs`
- `forecasts`
- `outcomes`
- `evaluation_records`

All authority tables reject `UPDATE` and `DELETE` through database triggers.
An identical insert is a no-op. A semantic identity with different content is a
conflict, and the enclosing backtest transaction rolls back. Reports are always
derived reads and cannot rewrite source evidence.

## Source acquisition boundary

The Lichess adapter makes exactly one anonymous request to the configured public
user-game export URL. It requests only finished, rated, standard games in
selected ordinary time controls and chronological order. Calibration disables
moves, engine evaluations, clocks, opening, and annotations. The separate local
Stockfish route requests SAN moves but still disables remote engine evaluation
and every unrelated field. The system caps a
request at 1,000 games, locally caps the selected sample to the requested
number, and hard-caps a response at 1,100 games and 32 MiB. The separate hard
ceiling allows a small server-side overshoot to be preserved and validated
without silently expanding the research sample.

Every HTTP response is written to a content-addressed raw path before status,
host/path/query, content type, NDJSON, result, or chronology classification.
Candidate, parser-error, blocked, and validated assessments are append-only.
Blocked acquisitions are terminal. A match link requires a validated
acquisition through both the Python API and a SQLite trigger.

Before calibration, equal-time or overlapping games are deterministically
excluded until the preceding selected result is strictly observable. They stay
in the immutable raw acquisition, while only no-lookahead-eligible observations
are promoted and linked. The CLI reports response, local-cap, exclusion, and
promotion counts.

The additive source migration creates `source_acquisitions`,
`source_acquisition_assessments`, and `match_source_links`. Raw bytes live beside
the SQLite file under `<database>.evidence/raw/sha256/`; the database remains
the authority for identity and trust state. Repeating identical bytes for the
same request returns the original acquisition and first retrieval time.

## Calibration experiment boundary

The ordered game sequence is divided once by event time. The default first 70%
is training and the remainder is held out. Each draw-parameter/White-advantage
candidate is scored only on training outcomes. Selection uses training Brier
score, then training log loss, then deterministic model identity. Altering only
held-out outcomes cannot change the selected parameters.

Two independent rating contracts are compared:

1. `internal_chronological` starts competitors at the configured initial rating
   and updates only after earlier resolved results.
2. `declared_pre_match` uses the ratings embedded in each historical game and
   never updates them locally.

The selected configuration for each contract is run across the whole sequence.
Held-out forecasts may update internal state after each earlier held-out result,
which is walk-forward evaluation rather than a frozen batch prediction.
`calibration_experiments`, `calibration_candidates`, and
`experiment_forecasts` are append-only derived-audit tables linked to the
validated source acquisition and exact forecast rows.

## Post-game engine boundary

The Stockfish route is deliberately parallel to the forecast path, not an input
to it. Strict SAN replay resolves legal source moves into UCI coordinate moves
without importing ParlAWL or a chess-library dependency. Castling, promotion,
en passant, disambiguation, path blocking, friendly occupancy, and king safety
are enforced. Stockfish's diagnostic FEN must encode the same ply count, so an
ignored or truncated move sequence fails before analysis is trusted.

The local engine must identify itself as Stockfish and expose `Threads`,
`Hash`, `Clear Hash`, and `UCI_ShowWDL`. Every position uses one thread, the
configured fixed node count, and a cleared hash. Only an exact, non-bound score
is accepted. Scores and WDL are normalized to White; mate transitions remain a
separate category and are never presented as centipawn loss.

`engine_analysis_runs`, `engine_analysis_games`,
`engine_position_evaluations`, `engine_move_features`, and
`engine_game_features` are append-only. A run requires a validated acquisition.
Its identity includes that acquisition, engine name and author, binary SHA-256,
resolved executable path, SAN converter version, node limit, hash size, and the
one-thread contract. Offline
replay can repair derived analysis without repeating source acquisition.

## Generic extension seam

A future esport should provide:

1. A source adapter that emits validated UTC `MatchObservation` objects.
2. A `ProbabilityModel` implementation returning normalized W/D/L values (or a
   separately versioned outcome-space extension if draws are impossible).
3. Pre-match features whose observation times satisfy the same no-lookahead
   rules.

Roster, map, veto, patch, travel, and player-form evidence must each carry an
explicit availability time. They cannot be inferred into an earlier snapshot
merely because they appear in a post-match dataset.

The existing ParlAWL application remains an independent Qt/C++ application.
Milestone 1 does not depend on it. Its typed request-builder, cache/coordinator,
and local UCI-engine boundaries are useful design references for future
adapters, but its live credentials, permissive PGN helpers, UI state, and puzzle
analysis are outside this authority. See [ParlAWL integration
notes](parlawl-integration-notes.md).
