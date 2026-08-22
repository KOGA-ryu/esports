# Two-stage tactical extraction contract

## Purpose and scope

This boundary turns already-obtained standard chess PGNs into reproducible
tactical-puzzle **candidates**. It performs no HTTP requests and does not claim
that an engine threshold is an objective definition of a good puzzle. The
output is post-game research evidence and cannot enter a pre-match forecast.

The reusable library input is a sequence of `UciGame` values. Local PGN is the
first adapter; a future acquisition adapter may construct the same values
without changing engine selection or candidate persistence.

## Local PGN input

The file adapter stats the input and then reads at most 64 MiB plus one byte,
so an oversized file is rejected without first allocating its full contents.
The byte parser independently enforces the same ceiling. The parser:

- reads at most 64 MiB of UTF-8 PGN;
- accepts at most 10,000 games before the tighter engine-position limit;
- requires White, Black, and one matching resolved Result;
- accepts only the ordinary initial position and Standard variant;
- removes brace and semicolon comments, NAGs, and side variations;
- legally replays the remaining SAN main line into UCI coordinate moves;
- hashes and later preserves the exact original bytes.

The 10,000-game ceiling applies to the complete PGN, not merely the selected
slice. No SAN or second result token may appear after the first terminal result.

The strict v4 tactical match identity binds the global game number, normalized
competitors, and legally replayed moves. Exact source SHA-256 remains a
separate source-provenance receipt and does not enter the game ID. Therefore
permuting a validated Result token cannot perturb outcome-blind engine
selection or tie-breaking. An arbitrary PGN header can never mint an
official-source identity. Exact HTTPS `chess.com` and
`www.chess.com` game URLs are canonicalized to
`https://www.chess.com/game/{live|daily}/NUMBER` and preserved separately as
`untrusted_pgn_header`. Credentials, ports, other hosts, HTTP, queries,
fragments, and lookalike domains are discarded. A later bridge may promote the
claim only after matching the tactical source ID and content hash to a
cross-format-validated Chess.com PGN acquisition. Every eligible bundle must
then yield the same normalized game mapping through the parser versions pinned
by that bundle. `Site "Chess.com"` grants no trust, and the tactical boundary
performs no request.

Unfinished games, custom FEN starts, malformed tags/comments/variations,
ambiguous or illegal SAN, and conflicting results fail closed. `--max-games`
and `--game-offset` select a bounded slice in source order. This permits large
local corpora to be processed in deterministic batches without expanding one
engine run. The full source game count, selection offset, and selected count
remain distinct.

## Stage one: cheap scan

The default scan uses Stockfish with one thread, 16 MiB hash, cleared hash per
position, and 2,000 nodes. The executable path must be absolute. Its resolved
path, name, author, and binary SHA-256 enter the stage identity.

Every pre-move position is evaluated. A transition becomes a shallow candidate
only if:

1. the recorded move differs from the shallow best move; and
2. mover-perspective centipawn loss reaches the configured threshold (150 by
   default), or the transition loses material mate ordering value.

Mate scores are used only for deterministic ordering. They are not converted
to or described as centipawns. Candidates are ranked by mate-transition status,
then deterministic loss ordering, then candidate ID, and hard-capped (100 by
default).

## Stage two: selective validation

If stage one returns candidates, a fresh Stockfish process uses the same binary
identity and a larger node limit (50,000 by default). Only two position indexes
per candidate are requested: before the recorded move and after it. Shared
indexes are deduplicated. Returning a different FEN for the same move prefix is
a protocol failure.

The candidate is `validated` when the recorded move still differs from the
deep best move and either the deep centipawn loss reaches the validation
threshold (200 by default) or a losing mate transition remains. Otherwise it
is retained as `rejected` with an explicit reason. Both outcomes keep the
pre-move FEN, recorded move, shallow/deep best moves, shallow/deep PVs, scores,
depths, nodes, and stage run identities.

If stage one finds nothing, no deep process is started and the extraction
records an explicit empty shortlist. Because loss is measured against the next
pre-move position, the final recorded ply is deliberately outside this v1
candidate contract.

## Limits, cleanup, and persistence

One extraction scans at most 5,000 positions and accepts at most 1,000 shallow
candidates. Each response uses the configured 2–120 second timeout and the
existing aggregate engine-output byte ceiling. The engine is invoked directly
without a shell. Normal `quit`, bounded terminate, and bounded kill form the
cleanup sequence.

SQLite and content-addressed files are append-only authorities:

- `tactical_pgn_sources` retains the original v1 source ID, exact byte hash,
  raw PGN path, and parser facts without changing its released shape;
- `tactical_source_preservations` records the first exact-byte replay UTC time
  additively. Upgraded legacy rows remain missing until explicit replay, and
  reports expose that missing state without inference;
- `tactical_pgn_link_claims` retains only strictly sanitized URLs as append-only
  untrusted header claims and contains no promotion timestamp or trust grant;
- `tactical_extraction_runs` records engine provenance, options, limits,
  thresholds, counts, and both stage identities;
- `tactical_candidates` records every deeply validated or rejected shortlist
  entry.

Repeating the identical source/configuration/output is a no-op. Reusing the
same semantic identity with different content fails and rolls back the
transaction. Fresh source and preservation rows are inserted atomically.
`tactical-report` opens SQLite read-only and never creates a missing store.

For an already stored v1 source,
`TacticalEvidenceStore.record_source_preservation(...)` is deliberately
source-only. It verifies the immutable row hash, source ID, SHA-256, byte
length, raw path, response count, and content-addressed file before recording
the first observation time. It does not rewrite the v1 parser field, add Link
claims, or attach a current-parser run. Current-parser re-analysis therefore
uses a new versioned source identity and ingestion instead of mutating history.

## Strict puzzle handoff

`export-tactical-puzzles --store STORE --run RUN --output FILE` is a read-only
plan. It selects only `validated` rows, rechecks the recorded reason and the
deep best-move/PV relationship, then constructs strict
`PuzzleCandidate(status=engine_validated)` records. The full deep PV is the UCI
solution. The deep run, binary hash, adapter, fixed limits, and engine
observations remain explicit evidence.

No tactical theme, human rating, or difficulty label is invented. Theme fields
are empty and difficulty features are limited to numeric deep-engine
observations plus solution length. `--write` explicitly creates canonical
JSONL atomically and refuses to overwrite. Zero validated candidates is an
explicit successful result and writes an empty JSONL only when requested.

## Performance assumption

Engine work is approximately `selected plies × scan nodes`, plus at most
`2 × shortlisted candidates × validation nodes` before shared-index
deduplication. Fixed nodes improve repeatability for a pinned binary and
platform, but do not guarantee identical results across Stockfish versions or
hardware builds.
