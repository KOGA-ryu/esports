# Exact game-analysis workflow plan

`chess-game-analysis-workflow-plan-v1` is the read-only front door for one
already-frozen Chess.com game. It replaces the expert requirement to manually
find a performance run ID, source game ID, raw monthly PGN file, and PGN game
offset before the postgame report can be built.

The planner accepts an absolute direct SQLite store path and a Chess.com game
URL. The local path is private orchestration state and is never included in the
plan mapping or semantic ID. `https://chess.com/game/...` is normalized to the
canonical `https://www.chess.com/game/...` form.

## What the planner proves

For every bounded performance run containing the requested URL, the planner:

1. replays the persisted performance run from its exact frozen JSON and PGN
   source bundle;
2. verifies the source game, bundle, acquisition, engine, and game fingerprint
   lineage;
3. reads exact persisted move-vocabulary and opening-classification evidence
   under the policy's vocabulary and corpus IDs when those rows exist;
4. loads the content-addressed PGN source member, finds the unique one-based
   record number carrying the requested `Link` claim, and legally replays only
   that game into clock evidence;
5. constructs the existing `chess-game-analysis-report-v1` in memory when all
   dependencies are present.

The `Link` remains an untrusted PGN header claim. Its agreement with the
source-replayed JSON/PGN game pair is useful source consistency, not proof that
Chess.com, a player, or an organizer authenticated the local bytes.

Public plan construction, `plan_id`, mapping, rendering, and byte validation
all fail closed through a fresh replay of the private retained inputs. A copied
store and evidence directory produce the same plan bytes and ID. Symlinked,
missing, rebound, corrupted, or source-mismatched inputs fail rather than
emitting a stale readiness claim.

## Selection and statuses

The frozen selection rule is
`unique-report-ready-lineage-otherwise-explicit-v1`:

- one report-ready lineage: `selected_ready` / `report_ready`;
- one incomplete lineage: `selected_incomplete` / `analysis_incomplete`;
- multiple ready or incomplete lineages: `ambiguous` and an exact performance
  run must be pinned by a later executor;
- no persisted performance lineage: `not_found` /
  `game_not_in_frozen_store`.

The planner never silently selects between different existing engine runs.
Missing move or opening evidence is reported as missing and proposed as an
explicit future action; it is not derived or persisted by this command.

## CLI

```console
probability-lab plan-game-analysis \
  --store /absolute/path/player.sqlite3 \
  --game-url https://www.chess.com/game/live/173024806672
```

The command prints a compact plan receipt with the canonical plan ID, byte
hash/size, candidate run summaries, selection, and required actions. It has no
`--write` or execution permission. Every invocation is read-only and reports:

- zero network requests;
- zero engine processes;
- zero database writes;
- no output artifact.

The Python API is:

- `GameAnalysisWorkflowPolicy`
- `GameAnalysisWorkflowPlan`
- `build_game_analysis_workflow_plan`
- `render_game_analysis_workflow_plan`
- `validate_game_analysis_workflow_plan_bytes`

## Claim boundary and executor

`report_ready` means only that the deterministic postgame report can be rebuilt
from existing frozen evidence. It does not authorize publication, acquisition,
Stockfish work, database mutation, model fitting, probability estimation, or
matchup scoring. The engine configuration ID remains resolved-path-bound, while
the resolved executable path itself is not published.

The permissioned executor consumes the exact selected IDs from this plan and
re-plans immediately before and after every supported action. Its contract and
CLI are documented in [chess-game-analysis-execution.md](chess-game-analysis-execution.md).
Acquisition, engine work, derived-evidence writes, and report publication
remain separate permissions; presentation remains outside this slice.

For a future FIDE source adapter, replace the Chess.com URL locator with an
authenticated event/game receipt carrying federation player IDs, event, round,
board, colors, official PGN, and published time control. Never infer a FIDE
identity from a Chess.com handle.
