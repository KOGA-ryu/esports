# Selective analysis batch workflow

`chess-selective-analysis-batch-workflow-v2` is the read-only run coordinator
for Selective Game Analysis Report v2. It reconstructs the event graph,
screening evidence, episode plan, deep evidence, and interpretation once for a
bounded PGN slice. It then emits one ordinary fail-closed Report v2 for every
already-selected game that joins exactly to one of up to 16 retained
performance runs and to exact classification and clock evidence.

It does not run Stockfish. It audits what the current screen/deep stores can
already support.

## Selection and exact joins

The coordinator completes the engine lane before it reads the persisted
performance run. Its report candidates are derived only from:

1. game IDs already retained by selected deep-interpretation occurrences;
2. the exact tactical-PGN Link claim for each engine game;
3. a unique performance game across every pinned run with the same canonical
   URL;
4. a unique clock-PGN Link claim for that URL; and
5. an exact current-corpus classification selector, followed by a full
   classification source replay.

The rank key is `(performance_game.start_time_utc, source_game_id)`. Result,
W/D/L, ratings, clock values, opening labels, performance feature values, and
engine score values do not participate in inclusion or ordering. A consistent
outcome permutation may change each postgame report ID, but cannot change the
selected games, their order, or their selection receipts.

Missing engine links, performance games, clock links, and classification
snapshots are explicit exclusion counts. Duplicate URL/identity joins are hard
errors for selected games, not an arbitrary run-order choice. Overlap outside
the selected game set does not affect the join. Incomplete screen and deep
stores remain visible blockers. An unselected move or game is never reported
as safe, accurate, or fully analysed.

## Typed API and trust boundary

```python
from probability_lab.selective_analysis_batch_workflow import (
    SelectiveAnalysisBatchBounds,
    SelectiveAnalysisMultiRunWorkflowRequest,
    rebuild_selective_game_analysis_reports_from_multi_run_workflow,
)

reports = rebuild_selective_game_analysis_reports_from_multi_run_workflow(request)
```

`SelectiveAnalysisBatchBounds` caps engine games, report count, and selected
occurrences. Exceeding a cap fails; it never silently truncates.

`performance_run_ids` must be a tuple of 1–16 unique exact run IDs. The
coordinator sorts those IDs before one bounded performance-store transaction,
so input order cannot affect resolution, report order, report identity, or the
immediate audit. The original single-run request/function remain available as
the narrow compatibility API.

The request is structural and deliberately has no ID or mapping. The public
function returns only ordinary `SelectiveGameAnalysisReport` objects, whose
IDs, mappings, and renderers each repeat complete retained-source validation.
The run coverage mapping used by the CLI is a private same-call operational
summary. It explicitly says it is not durable evidence, preventing a forged
batch DTO from claiming source replay.

For immediate dry-run rendering, the coordinator also creates one private
same-call shared-source receipt after fully validating the interpretation,
clock batch, and raw engine PGN. The receipt has no ID or mapping and is not
retained by any report. It can therefore remove repeated construction work
without giving a public report a cache or bypass: calling a returned report's
ID, mapping, renderer, validator, or writer still performs the ordinary full
replay. Write mode consequently retains the stronger per-file validation cost.

The three SQLite inputs must remain direct, single-link regular files without
WAL, SHM, or journal sidecars. Device, inode, mode, link count, size, mtime, and
ctime are pinned across the full run. Rebinding or mutation is a hard error.
Local paths are excluded from canonical report bytes.

## CLI

```sh
probability-lab report-selective-chess-batch-v2 \
  --performance-store /absolute/performance.sqlite3 \
  --performance-run-id '<performance-run-id>' \
  --performance-run-id '<another-performance-run-id>' \
  --engine-pgn /absolute/frozen-engine-source.pgn \
  --engine-source-id portable-engine-source \
  --engine-max-games 100 --engine-game-offset 0 \
  --screen-store /absolute/screen.sqlite3 \
  --screen-engine-contract-id '<screen-contract-id>' \
  --screen-request-batch-size 256 \
  --screen-hash-mebibytes 16 \
  --screen-timeout-milliseconds 30000 \
  --deep-store /absolute/deep.sqlite3 \
  --deep-engine-contract-id '<deep-contract-id>' \
  --clock-pgn /absolute/frozen-clock-source.pgn \
  --clock-source-id portable-clock-source \
  --clock-max-games 100 --clock-game-offset 0 \
  --report-directory /absolute/existing/private/report-directory
```

Dry run is the default and creates no report. `--write` may publish only the
individual canonical Report v2 files. Each file uses the established direct,
single-link, mode-0600, crash-safe, no-overwrite/exact-reuse writer. The CLI
preflights all existing destinations before creating an absent file and reports
only current `verified-present` status, never an unauthenticated historical
created/reused claim.

`--performance-run-id` is repeatable. All pins must resolve in the same exact
performance store. The CLI reports the canonical sorted run IDs and per-run
game counts, but never publishes the local store path.

The workflow starts zero engines, makes zero network requests, and writes zero
databases. It does not acquire games, schedule missing engine work, fit a model,
score a matchup, consume a holdout, or claim effective sample size. Scheduling
new screen/deep work is a separate permission-gated milestone.

## Cost model

The expensive opening/event graph, screen-store replay, episode derivation,
deep-store replay, and interpretation are shared once per batch. The pinned
performance runs are reconstructed in one read-only transaction. Classification
selectors remain lineage-specific. Each emitted report still repeats its own
public presentation/report source validation; that cost is intentional because
each report is independently portable and fail-closed. No cache or batch
receipt is trusted as a substitute for those public boundaries.

On the controlled 2026-08-22 50-game dry acceptance, joining the exact 19-game
and 40-game performance runs produced the same 33 report names and identical
28,830-byte CLI receipt before and after the shared fast path (SHA-256
`7f7c26707b427a0e8aa158821744b42ea6e8a7e3be24dfc87d3876460e6d96a2`).
Elapsed time fell from 126.76 seconds to 17.89 seconds on that machine. This is
an observed workflow-cost reduction, not a model, chess-quality, or effective
sample-size claim.
