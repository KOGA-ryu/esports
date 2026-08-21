# Permissioned exact game-analysis execution

`chess-game-analysis-execution-result-v1` is the narrow action boundary behind
the read-only exact-game workflow planner. It does not implement a general job
runner. It supports only two already-defined, game-local operations:

1. derive and persist the selected performance lineage's missing deterministic
   move and opening evidence; and
2. publish the selected lineage's canonical postgame report.

Source acquisition and engine analysis are explicit permission fields, but no
exact adapters are bound in this slice. Granting either permission produces a
typed blocker when that stage is needed; it never starts a network request or
engine process.

## API and permission boundary

The public Python API is:

- `GameAnalysisExecutionPermissions`
- `GameAnalysisExecutionSpec`
- `GameAnalysisExecutionResult`
- `build_game_analysis_execution_spec`
- `execute_game_analysis_workflow`
- `render_game_analysis_execution_result`
- `validate_game_analysis_execution_result_bytes`

The content-addressed spec binds the canonical game URL, complete workflow
policy, and optional exact performance run ID. Multiple retained lineages are
never silently ranked: the executor requires the exact run pin that the
planner requested.

Permissions are capability requests, not durable evidence that an action ran.
The result is therefore an after-state receipt. Every constructor, `result_id`,
mapping, render, and byte-validation call replays the current private store,
the selected lineage, derived evidence, source PGN/clock evidence, and report.
When publication is requested it also rereads the direct output file and
requires exact canonical bytes, mode 0600, a regular non-symlink inode, and the
same report ID. The public status is only `not_requested` or
`verified_present`; it never claims `created` or `reused`.

Database and output paths are private orchestration inputs. They do not enter
the spec, result mapping, or semantic identity, so an exact relocated store
produces the same dry result.

## Supported actions

`allow_derived_evidence_write` can write only missing evidence for the selected
`source_game_id` in the selected persisted run. The executor:

1. builds and source-replays the workflow plan;
2. resolves the unique lineage or exact run pin;
3. derives all requested objects in memory from persisted performance evidence
   without starting an engine;
4. records only missing move/opening evidence through their append-only stores;
5. verifies the SQLite inode did not change; and
6. rebuilds the complete workflow plan from the store.

The built-in move vocabulary and either the exact supplied opening book or the
bundled content-addressed corpus must match the workflow policy. Unsupported
policy identities remain typed blockers.

`allow_report_publication` requires an absolute canonical output path. Output
existence, parent directness, and parent identity are preflighted before any
derived write. Publication uses the existing exclusive, parent-pinned,
mode-0600, fsynced, no-overwrite report writer. The result then independently
binds the file's exact bytes back to a newly rebuilt report.

There is intentionally no cross-resource transaction between SQLite evidence
and the report file. A crash after an append-only evidence write is recovered
by re-planning; a later invocation sees and reuses the exact retained rows.
The no-overwrite report writer never treats a conflicting file as reusable.

## CLI

Dry run is the default:

```console
probability-lab execute-game-analysis \
  --store /absolute/path/player.sqlite3 \
  --game-url https://www.chess.com/game/live/173024806672
```

For ambiguous retained analyses, pin the exact run:

```console
probability-lab execute-game-analysis \
  --store /absolute/path/player.sqlite3 \
  --game-url https://www.chess.com/game/live/173024806672 \
  --run-id performance-analysis-run-v1:EXACT_SHA256
```

Permit only deterministic target-local evidence writes:

```console
probability-lab execute-game-analysis \
  --store /absolute/path/player.sqlite3 \
  --game-url https://www.chess.com/game/live/173024806672 \
  --allow-derived-writes
```

Publish only a ready canonical report:

```console
probability-lab execute-game-analysis \
  --store /absolute/path/player.sqlite3 \
  --game-url https://www.chess.com/game/live/173024806672 \
  --write-report \
  --output /absolute/new/report.json
```

An output path without `--write-report`, a missing output path with it, an
existing target, a symlinked path, or noncanonical path is rejected. The CLI
does not expose an automatic acquisition, Stockfish, HTML, fitting, scoring,
or holdout option.

## Claim boundary

The executor does not prove historical side-effect counts. A caller can freely
construct permission objects, so a permission bit cannot authenticate what a
past process did. The replayed result proves only current retained semantics
and current report-file presence.

This boundary performs no FIDE identity inference, training-row conversion,
model fitting, probability estimation, matchup scoring, or holdout
consumption. A future FIDE adapter must use authenticated federation/event/game
identifiers and must never infer a FIDE person from a Chess.com handle.
