# Replay-bound shallow engine screening

`probability_lab.engine_screening` turns a validated exact-prefix engine event
plan into deterministic shallow-screen requests. It is the boundary between
outcome-blind position planning and later local Stockfish measurements.

## Request identity

Every request binds:

- the complete source-replayed engine-event plan and screening-set IDs;
- the exact prefix-node and node-content receipt IDs;
- position/replay-state IDs and the canonical FEN;
- side to move and exact ply;
- a deterministic representative game and its game-contract ID;
- every game occurrence served by the request; and
- the event plan's per-position shallow node limit.

Requests are sorted by `node_id`. Fixed batches are slices of that order, so a
resume set can remove completed requests without renumbering or reordering any
remaining work. Batch size, hash size, timeout, one-thread execution, WDL, and
per-request hash reset are content-addressed by `EngineScreenExecutionPolicy`.

## Execution seam

`execute_engine_screen_batch` accepts a typed evaluator. Tests use a fake
evaluator. `StockfishScreenEvaluator` is the explicit local adapter and cannot
start an engine until entered as a context manager. It passes the exact
source-replayed FEN to the existing bounded UCI runner, requires Stockfish to
echo that FEN, sends `ucinewgame`, clears hash state, and uses the event plan's
fixed `go nodes` budget.

An `EngineScreenBatchResult` binds structurally valid WDL/score/PV evidence to
the exact request and engine-binary content hash. It deliberately reports that
engine origin is not independently authenticated: a durable local result can
bind which binary and values were recorded, but cannot cryptographically prove
that an unsupervised historical engine process produced them.

## Current checkpoint boundary

The CLI remains dry by default:

```sh
probability-lab plan-stockfish-screen-batch-pgn work/games.pgn \
  --source-id local-games-v1 --request-batch-size 256 --batch-index 0
```

It performs source replay and prints the compact work/batch contract. It starts
zero engine processes, performs no network request, and writes no file.

Execution requires all three explicit arguments:

```sh
probability-lab plan-stockfish-screen-batch-pgn work/games.pgn \
  --source-id local-games-v1 --request-batch-size 256 --batch-index 0 \
  --engine /absolute/path/to/stockfish \
  --store /absolute/path/to/screening.sqlite3 --run-engine
```

The store is a dedicated append-only SQLite format. A new direct mode-0600
file can be initialized by the explicit execution route. An existing file must
already contain the exact screening schema; the adapter will not install its
tables into an arbitrary database. Each batch commits atomically, exact rows
are reusable, conflicting rows fail, and completed request IDs are replayed
against the full work plan before they can suppress work. Rollback-journal mode
is fixed and WAL/SHM/journal sidecars must be absent after the transaction.

`execute_stockfish_screen_batch_workflow` is the public composition boundary.
It completely replays an externally supplied event plan once, then derives,
selects, evaluates, renders, and records the batch inside that same call. The
CLI uses the equivalent private seam because it has just built and replayed
the event plan from the local PGN. Standalone DTO, renderer, and store APIs
still perform their own complete replay; the optimization does not turn off
their public forgery checks.

Screening itself still does not derive swings, episodes, blunders, deep
requests, or model inputs. Those first three planning steps now live behind
the separate [outcome-blind engine episode plan](engine-episode-plan.md).
The planned request roles can now be run through the separate
[replay-bound deep executor](engine-deep-execution.md). Interpretation of those
deep lines, confirmation language, and puzzle construction remain later gates.
