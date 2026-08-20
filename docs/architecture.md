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

public Chess.com player archive index
    -> exact append-only index acquisition
    -> bounded selection of official YYYY/MM identities
    -> serial monthly JSON acquisition, then serial monthly PGN acquisition
    -> strict parsing + stable game-URL identities
    -> JSON/PGN identity-set agreement
    -> append-only game versions with complete PGN and movetext
    -> exact validated PGN handoff

exact validated Chess.com PGN OR local standard-start PGN bytes
    -> strict mainline SAN replay into source-neutral UCI games
    -> cheap all-position Stockfish scan with fixed nodes
    -> deterministic move-loss shortlist with a hard candidate cap
    -> deeper Stockfish validation of shortlisted before/after positions only
    -> append-only source, run, validated/rejected candidate evidence
    -> read-only tactical report
    -> strict deep-validated-only puzzle records
    -> dry-run JSONL plan OR explicit atomic no-overwrite export

exact June--July strict-bundle performance evidence
    -> complete source/analyzed membership equality
    -> development-only candidate comparison and one selected variant
    -> content-addressed immutable seal with source-code digests
    -> deterministic June-through-August chronological replay
    -> rating baseline + sealed variant only (no holdout ablations)
    -> August-only metrics and paired UTC-day bootstrap
    -> interim report until the declared August window is complete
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

The Chess.com adapter uses the additive content-type-aware
`source_observations_v2` authority while retaining every v1 table and row. Its
active normalized tables are `chesscom_parsed_observations_v2`,
`chesscom_archive_months_v2`, `chesscom_month_json_games_v2`, and
`chesscom_month_pgn_games_v2`. Every normalized row references an
observation/parser-version pair; database triggers reject normalization unless
that exact observation is validated. The tables are append-only, so changed
bytes for the same month become a new observation and a new set of game-version
rows.

The stable Chess.com source-game identity is derived from the canonical public
game URL, not mutable ratings, PGN, result text, or archive position. Complete
PGN and movetext are retained in normalized rows, while the content-addressed
response remains the exact evidence. JSON and PGN are independently parsed,
then paired in parser-scoped `chesscom_month_bundles_v3` rows. Additive per-game
contract rows retain both normalized-mainline hashes, JSON rules, and evaluated
PGN variant semantics. Append-only v3 assessments admit a pair only when game
identities, player identities, resolved results, and normalized mainlines agree
for those exact parser versions and every game is compatible with the standard
chess pipeline. Unpaired, non-standard, divergent, or later-parser normalized
members remain auditable but are excluded from downstream read/export seams
until their own exact strict pair is validated. Legacy v1/v2 acquisitions and
bundle rows are preserved; no prior bundle trust is copied into v3.

PGN export is a separate read-only boundary. It opens the existing database in
SQLite URI read-only/query-only mode and derives the expected content-addressed
evidence path from the trusted hash. It does not instantiate writable stores or
apply migrations; ingestion is the only Chess.com schema/evidence write path.

The trusted-bundle inventory is another read-only routing boundary. It filters
by canonical username and optional exact month, parses correction timestamps as
UTC values before truncation, and returns strict-v3 bundle/JSON/PGN IDs. Before
exposure, it retains no-follow descriptors for every content-addressed member,
applies aggregate byte bounds to those descriptors, reparses their exact bytes,
and reconstructs source, normalized-game, bundle-game, and assessment rows.
The aggregate game bound uses the reparsed cardinality rather than a stored
summary count. The inventory never chooses a bundle for an operator or grants
engine admission; downstream readers independently repeat source validation.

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

## Tactical extraction boundary

Tactical extraction is independent of HTTP acquisition. Its library seam
accepts normalized `UciGame` objects; the current CLI adapter supplies them from
strictly parsed local PGN bytes. The local parser accepts standard starting
positions only, removes comments, NAGs, and recursive annotation variations,
then sends only the main line through the same legal SAN replay boundary.

Stage one analyses every pre-move position in the selected games with the cheap
fixed-node limit. A transition is shortlisted only when the recorded move is
not the engine's best move and the configured mover-perspective loss threshold
is met (or a losing mate transition is detected). Ranking and the candidate cap
are deterministic. Stage two starts a fresh process using the same engine
identity and analyses only each shortlisted pre-move position plus the position
after the recorded move. Deep validation can preserve a candidate as
`validated` or `rejected`; no shallow candidate silently disappears.

`tactical_pgn_sources`, `tactical_source_preservations`,
`tactical_extraction_runs`, and `tactical_candidates` are append-only. The
preservation table is an additive observation: upgraded legacy source rows stay
explicitly timestamp-free until their exact bytes are replayed.
`tactical_pgn_link_claims` separately retains a strictly canonical Chess.com
HTTPS URL only as an
`untrusted_pgn_header`; it cannot define a tactical match ID or become trusted
without a validated acquisition/content-hash bridge. Run identities include source hash,
engine identity, both fixed-node limits, both thresholds, hash size, timeout,
candidate cap, and the one-thread policy. Candidate identity remains the stable
content-bound match/FEN/ply/played-move identity, while each row links the cheap
and deep run identities and retains both PVs. Exact PGN bytes live beside SQLite under
`<database>.tactical-evidence/raw/sha256/`.

## Tactical puzzle-export boundary

The puzzle adapter opens the existing SQLite store in read-only/query-only
mode. It selects one explicit tactical run and exports only rows whose deep
status is `validated`; rejected rows remain evidence but are ineligible. The
deep PV becomes the solution line only when its first move exactly equals the
recorded deep best move and that move differs from the played move. The
validation reason is rechecked against its numeric loss/mate evidence and is
retained as an explicit `tactical_deep_validation` reference. Any mismatch
fails the entire export before an output path is created.

Chess.com identity is a trust join, not a PGN-header inference. Tactical game
identities are content-bound. A sanitized Link header remains an untrusted
claim until the tactical source ID and byte hash identify the exact validated
monthly PGN acquisition, that PGN belongs to a persisted cross-format-valid
strict v3 month bundle, every eligible bundle agrees on standard variant
semantics and equal normalized-mainline hashes, each normalized game row uses
the parser version pinned by its bundle, and the claim equals the normalized
game URL from that same acquisition. Only then does the puzzle record use the
normalized Chess.com game ID and URL. An acquisition-backed Chess.com PGN that
lacks bundle validation fails closed. An unrelated local PGN uses the tactical
source record ID, exact PGN SHA-256, and separately persisted first-preservation
UTC time instead. Missing preservation provenance also fails closed until exact
replay; migration never invents a timestamp.

The exact-byte replay operation adds only `tactical_source_preservations` after
checking the stored row hash, byte hash and length, path, and raw file. It never
rewrites a v1 source parser label or attaches a v2 extraction to that source.
Running the current parser again requires a new versioned source identity and
ingestion boundary.

The bridge copies the deep engine run ID, adapter version, binary SHA-256,
engine name, fixed limits, and PV into engine evidence. It emits no themes and
no human difficulty or rating. `difficulty_features` contains only numeric
engine observations and the exact solution length. The default CLI is a
read-only plan. Explicit `--write` uses a same-directory temporary file and an
atomic link to refuse overwrites, including racing writers.

## Derived chess-vocabulary boundary

`performance_replay` opens an existing evidence database read-only, under one
query transaction, and reconstructs exact `PerformanceGameAnalysis` values for
caller-selected run IDs. It bounds every requested cardinality before returning
objects and verifies the engine configuration, run, game, position, transition,
aggregate, completion, stored content hash, fingerprint, chronology, and
semantic identity. It does not migrate the database or start Stockfish.

The move layer preserves exact upstream positions and transitions before adding
versioned severity, first-error, best-move, conversion, recovery, and punishment
labels. The classification layer independently replays the UCI mainline,
requires byte-identical stored FENs, records mechanical board facts, and joins
only exact four-field-EPD positions to the pinned local opening corpus. Unknown
and conflicting labels remain explicit states.

`run_analysis_pipeline` installs the two additive append-only schemas only after
the complete read-only selection succeeds. Each game/layer is its own explicit
transaction; partial progress is returned as `inserted`, `existing`, or `error`
instead of being described as a cross-layer rollback. Replays under a changed
engine, source run, move vocabulary, opening corpus, or classifier receive new
content identities. This layer is retrospective evidence and cannot establish
historical availability, causality, or forecast calibration.

## Player-profile adapter boundary

`profile_adapter` admits only caller-pinned performance run IDs under one exact
engine configuration, move vocabulary, opening corpus, rated state, and tracked
player. It reuses the complete source/performance/derived auditors, reconstructs
per-game typed evidence, and emits one chronological
`PlayerProfileObservation` for the selected player per canonical game. It does
not use the aggregate descriptive report as a lossy source of model features.

The observation availability time is the maximum of game completion, both
source retrievals, performance recording, move derivation, and classification
derivation. Those timestamps and the policy version are content-bound. The
shared compiler separately excludes the target event by canonical event ID and
then requires every other eligible observation to be strictly available before
the target start. Postgame Chess.com ratings are not emitted as pregame rating
evidence.

## Cohort automation boundary

`cohort_resolution` turns either explicit monthly bundle IDs or an explicitly
permitted bounded live collection into one immutable resolved-source artifact.
`cohort` then verifies those raw/normalized source contracts, greedily packs
chronological performance windows under the 100-game/5,000-position limits,
and resumes the existing performance and derived-evidence writers. The analysis
manifest is frozen before the engine can start. A corrected source version or
engine binary therefore creates a different lineage instead of changing a
resumed job.

`cohort_automation` is the permission-gated state machine joining those two
layers. Its default execution is read-only. Source-manifest, network, engine,
derived-store, and report writes are separately authorized. Final v1 output is
retrospective descriptive evidence and a coverage index; player profiles and
matchup probabilities remain explicit unsupported states until game-level
rated partitioning, trustworthy pregame ratings, tournament targets, and a
fitted calibration are present.

The versioned vocabulary produces exact per-game quotients for WDL loss, move
severity, engine-best agreement, missed advantages/mates, and player-game
conversion/recovery/punishment facts. Missing and not-applicable cells remain
different closed states. Opening paths remain categorical identities bound to
the exact corpus/classifiers. The CLI returns only a compact read-only batch
audit; prediction and calibration remain separate contracts.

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
