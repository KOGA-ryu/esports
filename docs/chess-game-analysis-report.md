# Chess Game Analysis Report v1

`chess-game-analysis-report-v1` is the deterministic postgame join between an
already-persisted performance analysis and exact local PGN clock evidence. It
answers the practical game-review questions—what opening occurred, where the
recorded engine saw the largest losses, which alternatives it recorded, when
those moves occurred, and how much server-accounted clock time was observed—
without starting Stockfish, using the network, or changing a source database.

## Public API

The core API is in `probability_lab.game_analysis_report`:

- `GameAnalysisReportPolicy` freezes the critical-moment display threshold and
  cap;
- `build_game_analysis_report(...)` joins one exact source game, move evidence,
  opening classification, engine contract, and clock batch;
- `GameAnalysisReport.report_id` and `to_mapping()` re-run the complete retained
  input validation and join before emitting a claim;
- `render_game_analysis_report_json(...)` produces canonical UTF-8 JSON with a
  trailing newline;
- `write_game_analysis_report(...)` creates one mode-`0600` file atomically and
  never overwrites an existing target.

The local source-game DTO is retained so URL, start/end time, participants,
result, rated status, control, and exact acquisition lineage remain bound to the
move and opening evidence. PGN, source-store, and output locators are
orchestration-only and are not published. The inherited engine configuration
ID is intentionally the exact upstream ID and is path-bound by the existing
performance contract; the report exposes that limitation without publishing
the resolved engine path itself.

## Exact join

The report rebuilds the facts-first annotated replay from the retained move and
classification evidence under the pinned engine and replay policies. It also
replays the clock batch from its retained raw PGN bytes. A clock game is admitted
only when all of these agree:

1. exactly one raw PGN `Link` claim equals the source game's canonical URL;
2. that claim identifies exactly one selected clock game;
3. White and Black names agree case-insensitively;
4. move count, ply, mover, move number, UCI, and independently generated SAN
   agree at every ply.

The `Link` string is useful for binding but remains explicitly
`untrusted_pgn_header`; this adapter does not authenticate Chess.com or official
origin. The report also does not claim that freely constructible typed inputs
came from a particular SQLite store. It proves complete consistency of the
retained inputs it was given.

## Report contents

Every move records:

- legal SAN and UCI, player, color, move number, and mechanical move facts;
- opening/middlegame/endgame phase from the pre-move board rule;
- remaining clock, decision-start clock, elapsed value/status, resolution, and
  pressure thresholds;
- mover-perspective expected score before/after, WDL loss, centipawn loss when
  comparable, severity, first-error status, and missed winning/mate flags;
- the pinned engine's alternative status and displayed SAN line, labelled
  `engine line, not played`.

The report also includes opening classification and the first ply after the
deepest exact corpus match, per-phase coverage, per-player severity/timing
summaries, longest observed moves, conversion/recovery/punishment facts, and a
structured outcome-path audit.

The outcome-path audit reports the source result, mechanically observed
checkmate when present, first recorded winning-threshold positions, and the
winner's opportunity facts. If checkmate is not mechanically present, a PGN
`Termination` value may be retained verbatim as an `untrusted_pgn_header`
claim; it is never silently promoted to authenticated fact. The audit is
explicitly an observed postgame path, not a causal explanation of why a player
won.

## Critical-moment policy

Critical moments are eligible when they meet the policy severity threshold or
carry a missed-win/missed-mate flag. The deterministic rank is:

1. missed forced mate, descending;
2. missed winning advantage, descending;
3. severity, descending;
4. WDL loss, descending;
5. ply, ascending.

Result, winner, clock time, phase, and later outcome are excluded from both the
rank and stopping rule. Timing is attached after selection for postgame review.
This protects the selection from circular stories such as treating a long move
as important because the player later lost.

## Command

```sh
probability-lab report-chess-game \
  --store /ABSOLUTE/PATH/TO/evidence.sqlite3 \
  --run-id performance-analysis-run-v1:... \
  --game-id chesscom-game-v1:... \
  --clock-pgn /ABSOLUTE/PATH/TO/month.pgn \
  --clock-game-offset 0 \
  --clock-max-games 20 \
  --output /ABSOLUTE/PATH/TO/game-report.json
```

The default is a read-only dry run. The clock offset/count select a bounded
slice of a potentially large monthly PGN response; the exact canonical `Link`
and complete mainline still decide whether the requested game is present. Add
`--write` to publish only the canonical report. The parent must already exist
and be a direct directory; the target must not exist.

## Claim boundary

The report makes no claim about private cognitive thinking time, player intent,
practical difficulty, cheating, causality, or objective chess truth. Clock
values are server-accounted observations. Engine values are observations from
one recorded binary/configuration/node budget. Opening labels are exact matches
to one pinned corpus. Geometry does not prove tactical soundness. Postgame
ratings remain explicitly postgame observations.

The report does not acquire games, run an engine, fit a model, create a matchup
probability, consume a holdout, or mutate source evidence.

## FIDE extension boundary

The clock layer already accepts standard PGN controls, including staged forms
such as `40/5400:1800+30`, so its timing and phase DTOs do not assume online
blitz. Report v1's source adapter and exact `Link` binding are Chess.com-specific.
A future FIDE adapter should add an authenticated event/game source receipt and
map federation player IDs, round, board, colors, and published time-control
rules into the same game-centered evidence seam. It must not equate a Chess.com
handle with a FIDE person or reuse an untrusted PGN header as identity. The
postgame join, critical-moment policy, clock semantics, and causal limitations
can then remain unchanged.

## Bounds

- one source game and one exact matching clock game;
- 2 to 700 joined plies under the upstream contracts;
- at most 64 critical moments, default 12;
- upstream clock batch limits of 10,000 games and 50,000 selected plies;
- at most 16 MiB canonical report output.
