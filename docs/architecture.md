# Architecture

## Boundary map

```text
local PGN bytes
    -> strict chess adapter
    -> validated generic match observations
    -> chronological forecast-before-update backtester
    -> immutable input snapshots + W/D/L forecasts + outcomes
    -> append-only SQLite ledger (authority)
    -> deterministic derived metrics and read-only reports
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
