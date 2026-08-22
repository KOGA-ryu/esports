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
  final exact line group to contain ranks `1..N` exactly once. Root moves must
  be distinct and rank one must agree with UCI `bestmove`.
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
rank groups, duplicate roots, oversized collections, and noncanonical bytes
all fail closed.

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
selected batch. Test coverage uses authored fake UCI executables; no real
engine or corpus acceptance run is part of this checkpoint.

## Interpretation boundary

Deep line execution remains measurement, not interpretation. The separate
[`engine_deep_interpretation`](engine-deep-interpretation.md) contract now
performs the outcome-blind paired-root comparison, defines strict ambiguity
and categorical mate rules, and retains exact selected episode/game
occurrences. It still does not attach result, clocks, opening names, player
identity, or human-facing claims; those belong to a later replay-bound report
adapter.
