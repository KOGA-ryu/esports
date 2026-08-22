# Replay-bound deep engine execution

`probability_lab.engine_deep_execution` is the explicit execution boundary for
the two requests planned by `EngineEpisodePlan`. It consumes a completely
source-replayed plan, executes only a fixed operational batch, and returns
typed ranked lines. It does not inspect a PGN result, interpret a line as a
confirmed blunder, construct a puzzle, fit a model, or score a player.

## Exact request roles

Every selected transition already has one shared pre-move FEN and two request
IDs. The executor preserves that order and implements the roles literally:

- `root_multipv_alternatives` sets the planned MultiPV count and requires the
  latest coherent exact snapshot to contain ranks `1..N` exactly once at one
  shared depth and node count. A fixed-node stop may interrupt the next depth;
  that partial snapshot is never mixed into the returned ranking. Root moves
  must be distinct, and UCI `bestmove` must agree with Stockfish's latest
  scored rank-one update even when that update is explicitly bounded and
  belongs to a newer partial depth. Bounded lines are never promoted into the
  retained exact ranking.
- `root_played_move` sets MultiPV to one and sends the recorded move through
  UCI `searchmoves`. The returned PV and `bestmove` must both begin with that
  exact move.

Each request sends `ucinewgame`, clears hash state, requires an exact diagnostic
FEN echo, uses the plan's fixed node budget, and requires exact score and WDL
output. MultiPV is set explicitly for every deep request. Single-PV APIs also
reset MultiPV to one, so a prior deep call cannot contaminate ordinary
analysis on the same process.

`EngineDeepEngineContract` content-addresses engine name, author, binary hash,
adapter version, episode policy, node/hash/timeout/thread choices, MultiPV, and
the root-constraint requirement. The resolved executable path is private and
does not enter public mappings or IDs. This binds the claimed binary content;
it does not independently authenticate that an unattended historical process
was genuine.

Adapter `stockfish-uci-deep-lines-v2` retains the last coherent complete exact
MultiPV snapshot while validating terminal `bestmove` against the latest
scored rank-one update, including an explicitly bounded partial-depth update.
Validated `v1` contracts remain replayable, but new execution always emits a
content-distinct `v2` contract; evidence from the two adapters is never merged
under one run ID.

## Batches and public validation

`EngineDeepExecutionPolicy` contains only `request_batch_size`. It changes
restart shape, not the scientific search budget or selection threshold. A
batch is a fixed slice of canonical episode-plan request order. Completed IDs
may suppress requests inside that slice without renumbering or reordering it.

Each `EngineDeepLineObservation` binds:

- episode plan, request, request role, transition, and root node IDs;
- exact FEN and side to move;
- engine contract and line rank;
- normalized White score/WDL, depth, node count, root move, and bounded PV.

Every retained PV is now legally replayed from its exact root FEN at both the
direct Stockfish adapter and public evidence boundary. Syntactically plausible
but illegal roots, continuations, castles, en-passant captures, promotions, or
self-checking moves fail before interpretation.

Public batch/result/evidence IDs, mappings, rendering, and byte validation
replay the retained episode plan before emitting claims. `object.__new__`, a
structurally plausible `dataclasses.replace`, foreign contract IDs, partial
rank groups with no earlier coherent snapshot, duplicate roots, bestmove/rank
disagreement, oversized collections, and noncanonical bytes all fail closed.

## Resumable store

`probability_lab.engine_deep_store` is a dedicated append-only SQLite format.
It creates only a canonical, direct, single-link mode-0600 file whose parent
already exists. Existing files are inspected read-only first and must have the
exact schema; arbitrary databases never receive deep tables.

A transaction records the exact episode plan, engine contract, run, complete
request receipt, and all ranked lines. Exact request/line rows may be reused;
conflicts and partial stored requests fail. Schema definitions, metadata,
foreign keys, row hashes, file and parent identity, mode, link count, size, and
absence of WAL/SHM/journal sidecars are rechecked. Local store paths are never
published by result mappings.

`execute_stockfish_deep_batch_workflow` performs one public episode-plan replay
then selects, evaluates, renders, and records the chosen batch through private
same-call helpers. Standalone public APIs keep their independent full replay.

## CLI gate

Planning remains the default and does not accept an engine or deep-store path:

```sh
probability-lab plan-stockfish-deep-requests-pgn work/games.pgn \
  --source-id local-games-v1 \
  --screen-store /absolute/path/to/screening.sqlite3 \
  --deep-batch-index 0 --deep-request-batch-size 16
```

One batch can run only with the explicit gate and both absolute paths:

```sh
probability-lab plan-stockfish-deep-requests-pgn work/games.pgn \
  --source-id local-games-v1 \
  --screen-store /absolute/path/to/screening.sqlite3 \
  --engine /absolute/path/to/stockfish \
  --deep-store /absolute/path/to/deep.sqlite3 \
  --deep-batch-index 0 --deep-request-batch-size 16 --run-engine
```

The shallow store is replayed read-only. The command performs no network
request. Without `--run-engine`, it starts zero engine processes and writes
nothing. With the gate, it starts one local process and may append only the
selected batch. Tests use authored fake UCI executables.

On 2026-08-22, a controlled local Stockfish 18 acceptance replayed 10 frozen
Hikaru games into 864 complete shallow observations and 48 deep requests / 96
retained lines. A dry Report v2 covered nine games and 24 selected occurrences
with no network request, source-store mutation, or report publication.

A later 50-game expansion replayed 4,328 complete shallow observations and the
policy-capped 128 deep requests / 256 retained lines. The run exposed a valid
fixed-node termination where `bestmove` followed a newer bounded rank-one line
after the last complete exact MultiPV snapshot. That behavior is the adapter
`v2` boundary above and is pinned by both synthetic and exact-position
regressions. Dry reporting covered all 33 selected games / 64 occurrences
across two exact persisted performance lineages; no report was published.

## Interpretation boundary

Deep line execution remains measurement, not interpretation. The separate
[`engine_deep_interpretation`](engine-deep-interpretation.md) contract now
performs the outcome-blind paired-root comparison, defines strict ambiguity
and categorical mate rules, and retains exact selected episode/game
occurrences. It still does not attach result, clocks, opening names, player
identity, or human-facing claims; those belong to a later replay-bound report
adapter.
