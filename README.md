# Esports Probability Lab

An evidence-first probability research project. Chess is the clean calibration
test bed while the domain, model interface, forecast ledger, evaluation, and
source boundaries remain reusable for later esports adapters.

This is research and education software, **not gambling advice**. The included
synthetic games demonstrate mechanics only. They do not establish predictive
quality, profitability, or an edge over any market.

## What works

- Strict Python 3.11+ typed domain objects for competitors, events, immutable
  pre-match snapshots, W/D/L forecasts, and outcomes.
- A documented forecast-before-update boundary with UTC-only timestamps.
- A configurable Davidson draw-aware Elo baseline. Initial rating, rating
  scale, update factor, white/side-A advantage, and draw parameter are explicit.
- Chronological backtesting from local PGN files. Internal ratings use only
  earlier resolved matches; declared PGN Elo is retained as evidence but does
  not silently enter the baseline model.
- An append-only SQLite authority for source observations, exact feature
  snapshots, forecasts, outcomes, and individual evaluation records.
- Deterministic multiclass Brier score, bounded log loss, accuracy, and
  fixed-bin one-vs-rest calibration summaries.
- Read-only PGN inspection, report, and forecast-ledger commands.
- A bounded public Lichess user-game export adapter. It makes one anonymous
  request, preserves exact NDJSON before parsing, validates `createdAt` versus
  `lastMoveAt`, enforces the requested sample cap locally, excludes timing
  overlaps from sequential calibration, and links accepted matches to their
  acquisition.
- Append-only candidate, validated, parser-error, and blocked source assessments.
- Deterministic parameter selection on a chronological training partition and
  a held-out test report for both internal chronological ratings and Lichess's
  declared pre-match ratings.
- A dependency-free SAN replay boundary and direct local Stockfish UCI runner.
  It uses one thread, a fixed node budget, a fixed hash size, clears hash before
  every position, validates every returned FEN, and records the exact engine
  binary hash.
- Append-only post-game position evaluations, move-loss categories, separate
  mate transitions, per-game aggregates, offline acquisition replay, and a
  read-only Stockfish report.
- A typed Chess.com PubAPI archive adapter for public player history. It
  validates the chronological archive index, then fetches monthly JSON and PGN
  strictly in series. Exact bytes, stable game IDs, complete PGN, and movetext
  remain available for offline tactical extraction.
- A recognizable operator-contact User-Agent boundary, one bounded retry for
  HTTP 429, and append-only normalized Chess.com game versions. Dry-run is the
  default and creates no store.
- Strict local standard-start PGN mainline import for tactical research. Exact
  bytes are content-addressed, comments/NAGs/variations are excluded, and SAN
  is legally replayed into source-neutral engine games.
- Two-stage tactical extraction: a cheap fixed-node pass shortlists meaningful
  move losses, then a larger fixed-node pass revisits only the candidate
  position and its played-move result. Validated and rejected candidates retain
  both run identities, FEN, played/best moves, PVs, scores, and limits.
- Append-only tactical source, extraction, and candidate evidence with
  an additive first-preservation observation, idempotent replay, and a
  read-only tactical report.
- A read-only tactical-to-puzzle bridge. It emits only deep-validated rows as
  strict `engine_validated` puzzle JSONL, carries the exact source and engine
  evidence forward, and leaves themes and human difficulty labels empty.
- Resumable, complete-position Stockfish performance evidence for exact
  Chess.com strict-v3 archive bundles. The legacy full-month writer keeps its
  v1 identities; an additive v2 receipt can persist registry-selected standard
  subsets, typed custom-start exclusions, and overlap audits without weakening
  source replay. Move, classification, descriptive, profile, and candidate
  inventory adapters accept that v2 lineage only after replaying its complete
  retained source receipt. This does not unlock holdout use, fitting, or
  scoring.
- A content-addressed cohort performance router maps legacy full-month sources
  only to the v1 writer and standard-subset sources only to the source-replayed
  v2 writer. Planning is read-only, dry-run execution starts no engine, and
  exact resume retains separate stable-plan and pending-snapshot identities.
  See [cohort performance routing](docs/cohort-performance-routing.md).
- A content-addressed June--July development seal and August-only temporal
  holdout replay. Evaluation runs only the rating baseline and one frozen
  feature variant, with a deterministic paired UTC-day bootstrap.
- A versioned move-analysis vocabulary plus append-only raw/derived evidence
  for loss severity, first errors, conversions, recoveries, and punishments.
- Dependency-free legal board replay, mechanical phase/structure facts, and a
  bundled pinned 3,810-record exact-position opening classifier.
- A bounded stored-run pipeline that reconstructs and verifies prior Stockfish
  evidence before deriving both layers; it never starts the engine itself.
- A content-addressed, read-only player report with exact denominators,
  engine/vocabulary/corpus lineage, opening/opponent/color intersections,
  move-phase summaries, and explicit missingness.
- A typed chronological player-profile and matchup research API that keeps
  rating authorities, competition contexts, opening/metric vocabularies, and
  strictly-pregame evidence separate. It is a calibrated-research foundation,
  not a tournament prediction claim.
- A strict read-only adapter from exact stored Stockfish/move/opening evidence
  to chronological player-profile observations. It binds operational
  availability, rejects duplicate game revisions, and never treats postgame
  Chess.com ratings as pregame evidence.
- A manifest-driven cohort operator that freezes exact source corrections,
  greedily packs bounded Stockfish windows, resumes completed game/config
  pairs, derives evidence, and creates per-player descriptive reports. Every
  network, engine, derived-store, and report permission remains explicit.
- A frozen-cohort chronological matchup dataset builder with separate
  retrospective-research and operational-replay timelines. It reconstructs
  coefficient-free past-only rows with complete blocker/lineage receipts, but
  does not fit a model, consume a holdout, or score a future target.
- A deterministic annotated-game replay that regenerates strict SAN, separates
  source/mechanical/opening/engine/threshold facts, legally checks stored
  fixed-budget PVs before showing them as temporary alternatives, and records
  the exact return to the immutable played mainline.
- Network-free deterministic tests and a freely authored synthetic fixture.

## Quick start

No core runtime dependency beyond Python 3.11 is required. Stockfish analysis
requires a separately installed Stockfish executable; no engine binary is
bundled with this repository.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e .
probability-lab inspect-pgn tests/fixtures/synthetic_games.pgn \
  --source-id synthetic-fixture-v1
```

Run an offline backtest into an explicit store:

```sh
probability-lab backtest-pgn tests/fixtures/synthetic_games.pgn \
  --source-id synthetic-fixture-v1 \
  --store work/chess-lab.sqlite3 \
  --initial-rating 1500 \
  --rating-scale 400 \
  --k-factor 20 \
  --side-a-advantage 35 \
  --draw-parameter 0.6
```

Read the derived report and exact forecast ledger:

```sh
probability-lab report --store work/chess-lab.sqlite3 --bins 10
probability-lab show-ledger --store work/chess-lab.sqlite3
```

Plan a multi-player analysis without network access, engine processes, or
writes, then explicitly allow the phases you want to execute:

```sh
probability-lab automate-chess-cohort --spec /ABS/cohort-spec.json
probability-lab automate-chess-cohort --spec /ABS/cohort-spec.json \
  --freeze-sources --live-source --run-engine \
  --write-derived --write-reports --write-profiles
```

The first successful source phase freezes exact monthly corrections before
Stockfish. Rerunning the same command resumes pending bounded batches rather
than rediscovering “latest.” The profile phase publishes a separate rated-only
evidence artifact per player: every selected game is still verified, excluded
unrated games remain audited, and both retrospective and operational pregame
rating timelines remain explicit. It does not manufacture matchup coefficients
or a win probability. See
[the cohort automation contract](docs/cohort-analysis.md).

Prepare one strict two-player target without network, engine, fitting, scoring,
or writes:

```sh
probability-lab prepare-chess-cohort-matchup \
  --manifest /ABS/analysis-manifest.json \
  --target-event /ABS/target-event.json
```

Add `--write` only to publish the canonical prepared-matchup and
calibration-readiness receipts. A readiness receipt is not a fitted model or a
probability. See [the frozen-cohort matchup contract](docs/cohort-matchup.md).

Construct chronological matchup feature rows from every player in a frozen
cohort, still without fitting or scoring:

```sh
probability-lab build-chess-matchup-training-dataset \
  --manifest /ABS/analysis-manifest.json \
  --mode retrospective-research \
  --time-class blitz --time-control 300 \
  --window-start 2026-08-01T00:00:00Z \
  --window-end 2026-09-01T00:00:00Z
```

Run the same frozen window with `--mode operational-replay` to measure what the
pipeline actually knew at each historical timestamp. Add `--write` only to
create or exactly reuse the canonical dataset artifact. `rows_constructed` is
not fit readiness or validation; sample-size, outcome-diversity, and sealed
holdout gates remain separate. See
[the chronological cohort dataset contract](docs/cohort-training.md).

`inspect-pgn`, `report`, and `show-ledger` do not create a database. A missing
read-only store is an error. Replaying the identical backtest is idempotent;
redefining an existing identity with different evidence fails closed.

Plan one bounded Lichess calibration without network access or filesystem
writes:

```sh
probability-lab calibrate-lichess-user USERNAME \
  --store work/lichess-lab.sqlite3 --max-games 200
```

Make the single public request explicitly, then inspect its evidence and
held-out report:

```sh
probability-lab calibrate-lichess-user USERNAME \
  --store work/lichess-lab.sqlite3 --max-games 200 \
  --perf-types blitz,rapid,classical --train-fraction 0.7 --live
probability-lab source-acquisitions --store work/lichess-lab.sqlite3
probability-lab calibration-report --store work/lichess-lab.sqlite3
```

No token is accepted or required for this public endpoint. The adapter never
retries automatically. Lichess asks API clients to make one request at a time
and, after HTTP 429, wait a full minute before resuming; the command preserves
that response and exits with the same instruction.

## Chess.com player archives

Plan a recent Hikaru archive capture without making a request or creating a
database:

```sh
probability-lab ingest-chesscom-player hikaru \
  --store work/hikaru.sqlite3 --months 3
```

Live use is explicit and requires public operator contact information for the
recognizable User-Agent recommended by Chess.com. The contact is sent only in
the request header and is not part of a request ID, canonical URL, acquisition,
SQLite row, or CLI result:

```sh
export PROBABILITY_LAB_CHESSCOM_CONTACT='operator@example.com'
probability-lab ingest-chesscom-player hikaru \
  --store work/hikaru.sqlite3 --months 3 --live
```

The live sequence is one archive-index request followed by monthly JSON and
PGN requests for each selected month. Requests are strictly serial. A 429 body
is preserved and the collector waits for the bounded `Retry-After` interval,
then tries exactly once more. No other response is retried automatically.

Inspect normalized versions or the generic acquisition ledger:

```sh
probability-lab chesscom-games --store work/hikaru.sqlite3
probability-lab source-acquisitions --store work/hikaru.sqlite3
```

Recover the exact trusted monthly bundle, JSON, and PGN IDs later without
depending on saved terminal output:

```sh
probability-lab list-chesscom-bundles hikaru \
  --store work/hikaru.sqlite3 --year 2026 --month 6
```

This inventory is bounded and read-only. It reopens and reparses the exact
content-addressed JSON/PGN bytes, verifies strict-v3 trust and normalized rows,
and returns every retained corrected version in deterministic order.

Plan an exact monthly PGN export, then explicitly create it without overwriting
an existing file:

```sh
probability-lab export-chesscom-pgn \
  --store work/hikaru.sqlite3 --acquisition ACQUISITION_ID \
  --output work/hikaru-month.pgn
probability-lab export-chesscom-pgn \
  --store work/hikaru.sqlite3 --acquisition ACQUISITION_ID \
  --output work/hikaru-month.pgn --write
```

`probability_lab.chesscom.load_validated_chesscom_pgn_read_only` returns exact
raw monthly PGN bytes only after both the PGN observation and its persisted,
parser-version-scoped strict v3 JSON/PGN month bundle are validated. Validation
requires identical normalized mainlines, JSON `rules=chess`, and standard PGN
variant semantics across both views. It opens the existing ledger read-only and
never applies migrations. `read_chesscom_game_rows` likewise returns only exact
parser rows from strict validated bundles, with complete per-game PGN and
movetext, a stable `source_game_id`, and the exact JSON observation ID.
Independently valid but unpaired observations, later parser versions, changed
mainlines, non-standard variants, divergent pairs, and legacy v1/v2 bundle
trust remain auditable but fail closed at these downstream seams. These are the
offline handoffs for a later Stockfish/tactical-puzzle stage; this milestone
does not run an engine or manufacture puzzles.
See [the trusted bundle inventory contract](docs/chesscom-inventory.md).

Automated source tests remain network-free and use freely authored fixtures.
A later isolated, operator-approved live acceptance captured the official
`magnuscarlsen` August 2026 archive snapshot: 50 games through three serial
HTTP 200 requests (index, JSON, and PGN), validated into a strict v3 bundle in
an ignored local store. No real source response, database, raw acquisition, or
generated replay is committed.

## Retrospective player research

The player-research lane turns an exact archive bundle into numeric postgame
evidence, then asks whether lagged form, mistake-rate, opportunity, and
head-to-head features improve historical probabilities over an internal
rating-only baseline. Archive ratings and Stockfish measurements never enter
the same game's forecast. Source corrections require explicit lineage IDs,
engine batches are capped at 5,000 positions, and studies are capped at 2,000
games.

Plan the batch without starting Stockfish, add `--run-engine` to append its
evidence, then compare only the returned exact run ID:

```sh
probability-lab analyse-chesscom-performance hikaru \
  --store work/hikaru.sqlite3 --acquisition JSON_ACQUISITION_ID \
  --bundle BUNDLE_ID --pgn-acquisition PGN_ACQUISITION_ID \
  --engine /ABSOLUTE/PATH/TO/stockfish --max-games 50

probability-lab compare-player-research hikaru \
  --store work/hikaru.sqlite3 --config CONFIG_ID --run-id RUN_ID \
  --output work/hikaru-player-study.json
```

The comparison is read-only by default; `--write` creates the report atomically
without overwrite. Its historical availability boundary is explicitly
counterfactual: the report also preserves the later source-retrieval and local
analysis times. See [the player-research contract](docs/player-research.md).

Lock a development-only model choice, then evaluate an August snapshot without
running post-hoc August ablations:

```sh
probability-lab seal-player-holdout hikaru \
  --store work/hikaru.sqlite3 --config CONFIG_ID \
  --development-run-id RUN_ID \
  --development-bundle-id JUNE_BUNDLE_ID \
  --development-bundle-id JULY_BUNDLE_ID \
  --selected-model 'ablation_without:opponent_history' \
  --output work/hikaru-june-july-seal.json

probability-lab evaluate-player-holdout \
  --store work/hikaru.sqlite3 \
  --seal work/hikaru-june-july-seal.json \
  --development-run-id DEVELOPMENT_RUN_ID \
  --holdout-run-id AUGUST_RUN_ID \
  --holdout-bundle-id AUGUST_BUNDLE_ID \
  --output work/hikaru-august-interim.json
```

Both commands are read-only by default; add `--write` to create their
mode-`0600`, no-overwrite JSON artifacts. Repeat the run-ID options for every
exact batch and the bundle-ID options for every exact source month/snapshot.
See [the locked retrospective holdout contract](docs/player-holdout.md).

## Deterministic move and opening analysis

Existing complete-position Stockfish runs can now be translated into a strict,
versioned chess vocabulary without running the engine again. The derived layer
preserves every raw position and move before assigning operational labels for
WDL-loss severity, first major error, best-move agreement, advantage
conversion, recovery, and punishment. A separate legal-board classifier records
phase, material, pawn structure, king exposure, and exact transposition-aware
opening evidence.

The bundled opening book is the reviewed CC0 `lichess-org/chess-openings`
snapshot at commit `4b8622759e7ae6f93f011cc6c83a3823401ab45e`: 3,810
records under SHA-256
`a91978578a76fc52e2aab69f333608a9195eefc70ca5c8fc66a8bd999a4f73c1`.
Unknown and conflicting positions remain `unknown` or `ambiguous`; there is no
fuzzy or AI-generated opening label.

First run a complete read-only derivation plan:

```sh
probability-lab derive-chess-analysis \
  --store work/hikaru.sqlite3 \
  --run-id PERFORMANCE_RUN_ID \
  --max-games 100 --max-positions 100000 --max-transitions 100000
```

The plan verifies the stored engine configuration and every selected run,
game, position, transition, aggregate, content hash, and semantic identity. It
prints bounded descriptive counts while making no database change, network
request, or Stockfish call. Add `--write` to install the two additive schemas
and append both evidence layers. Identical replay reports `existing`; changed
source, vocabulary, or corpus lineage receives a different identity or fails
closed rather than overwriting old facts.

One exact game can also be rendered directly from its persisted run without
installing the derived schemas or rerunning Stockfish:

```sh
probability-lab annotate-chess-game \
  --store work/hikaru.sqlite3 \
  --run-id PERFORMANCE_RUN_ID \
  --game-id CHESSCOM_GAME_ID \
  --output /ABSOLUTE/PATH/TO/annotated-game.json
```

The default is a read-only preview. Add `--write` to atomically create the
mode-`0600`, no-overwrite JSON artifact. Any displayed alternative is labelled
`engine line, not played`, must legally replay from the exact pre-move
checkpoint, and carries the exact restoration to the recorded move. See the
[annotated replay contract](docs/annotated-replay.md).

Once the derived evidence is recorded, build a read-only player report from
the exact same run IDs. The command reports outcomes, loss distributions,
first errors, best-move agreement, conversion/recovery/punishment, openings,
opponents, colors, time controls, phases, severe-error move buckets, and
bounded intersection groups with their exact contributing evidence:

```sh
probability-lab describe-chess-analysis hikaru \
  --store work/hikaru.sqlite3 \
  --run-id PERFORMANCE_RUN_ID \
  --minimum-group-games 5 --minimum-group-moves 20
```

Repeat `--run-id` for every exact batch. By default the command selects the
current move vocabulary and bundled opening corpus; their content identities
are printed in the report and may be supplied explicitly when replaying an
older evidence version. The database remains read-only.

These labels are retrospective definitions under one pinned engine budget, not
causal explanations or calibrated tournament probabilities. See
[the move vocabulary](docs/move-analysis-vocabulary.md),
[board/opening contract](docs/chess-classification.md), and
[analysis pipeline](docs/analysis-pipeline.md), plus the
[descriptive report contract](docs/descriptive-analysis.md).

The same exact run selection can be adapted into chronological player-profile
observations without writing a file or database row:

```sh
probability-lab profile-chess-analysis hikaru \
  --store work/hikaru.sqlite3 \
  --run-id PERFORMANCE_RUN_ID \
  --engine-config PERFORMANCE_ENGINE_CONFIG_ID \
  --rated
```

Repeat `--run-id` for every exact batch. The compact result prints a
content-addressed batch ID, operational availability window, outcome/color/
opening/control counts, and measurement status totals. The 10-metric,
52-cell-per-game vocabulary keeps missing and not-applicable values distinct;
same-event evidence is excluded unconditionally by the shared profile compiler.
Source ratings remain absent because the archived values are postgame facts.
See [the profile adapter contract](docs/profile-adapter.md).

Local acceptance on 2026-08-16 exercised all 38 stored Hikaru performance
batches: 1,476 games, 132,058 positions, and 130,582 move transitions. A
disposable copy accepted 1,476 new move and classification evidence sets with
zero errors; exact replay returned 1,476 `existing` and zero inserts/errors.
SQLite integrity and foreign-key checks passed. The deterministic,
Hikaru-perspective report covered 65,542 moves and recorded 1,204 wins, 101
draws, and 171 losses under report ID
`descriptive-analysis-report-v1:d41c19dbfbe6f344e30c9cd523f06ec31e9a94c43bfa32478b85220f99d53a77`.
Those figures are descriptive evidence under the pinned engine/vocabulary, not
a tournament forecast. The authoritative store remained byte-identical at
SHA-256 `e53308c734eb31313ef5b18bd2bbde894464e231b68463015302c4ab90ee5b69`;
the disposable acceptance artifacts were removed afterward.

A separate disposable 50-game adapter acceptance emitted 2,600 typed profile
cells under batch ID
`profile-observation-batch-v1:ea9085fda84c15e0d265ab041ad42583027ce91c8da72fab9b2a54d5f0bd3fa6`.
The repeat was byte/mtime read-only. Its evidence became operationally
available in August, so it is not presented as a June historical forecast.

## Live acceptance

On 2026-08-15, one isolated public export for `thibault` requested at most 100
finished rated blitz, rapid, or classical games. Lichess returned 108 NDJSON
objects. The exact 51,514-byte response was preserved with SHA-256
`c0118db546a4896a2b224972fdf79d400a46127a9bb9797848262d55856af4aa`.

The first strict parser pass correctly stopped instead of silently accepting
the server-side overshoot. The repaired parser validated every returned object,
locally capped the sample at 100, excluded six games whose result was not known
strictly before the next selected game began, and promoted 94 linked matches.
The chronological split contained 65 training and 29 held-out games. Two model
contracts produced 188 immutable forecasts. SQLite integrity and foreign-key
checks passed. The isolated live database and raw evidence were not added to
the repository.

On this small historical sample, the declared-rating model's held-out Brier
score was `0.4694258398`, compared with `0.5242311764` for the internally
updated baseline. This is a pipeline acceptance result, not evidence of a
repeatable predictive or betting edge.

## Local Stockfish analysis

Plan a two-game move acquisition and local engine run without network access,
starting Stockfish, or creating a store:

```sh
probability-lab stockfish-lichess-user USERNAME \
  --store work/stockfish-lab.sqlite3 \
  --engine /ABSOLUTE/PATH/TO/stockfish --max-games 2
```

Run the source and engine boundaries explicitly, then read the post-game
report:

```sh
probability-lab stockfish-lichess-user USERNAME \
  --store work/stockfish-lab.sqlite3 \
  --engine /ABSOLUTE/PATH/TO/stockfish --max-games 2 \
  --node-limit 10000 --live-source --run-engine
probability-lab stockfish-report --store work/stockfish-lab.sqlite3
```

If engine parsing fails after the source has already been validated, replay the
preserved bytes without contacting Lichess:

```sh
probability-lab stockfish-replay-acquisition USERNAME \
  --store work/stockfish-lab.sqlite3 --acquisition ACQUISITION_ID \
  --engine /ABSOLUTE/PATH/TO/stockfish --max-games 2 \
  --node-limit 10000 --run-engine
```

On 2026-08-15, the isolated acceptance run preserved two public historical
games in one acquisition with content SHA-256
`894b14b23d679dfaa95d360983e3d51e874460934eed4f9fff8cd9bacc9a5b5c`.
The first source pass exposed SAN rather than UCI move notation. After strict
SAN replay was added, Stockfish exposed a final bounded score; the runner was
repaired to select the latest exact score and reject runs containing only
bounds. Offline replay then analysed 73 positions and 71 transitions with
Stockfish 18 at 10,000 nodes, one thread, and 16 MiB hash.

The run ID is
`stockfish-analysis-run-v1:592d699a2faebaf69f17bdaf428c12275e4eb646007ad3d2279d7c8ce026c082`.
An identical replay produced zero new rows, and SQLite integrity and
foreign-key checks passed. Mate-driven transitions are counted separately from
centipawn loss rather than converted into misleading enormous values. The live
store and engine output were not committed.

Plan exact-prefix reuse and mechanical Stockfish-worthy events from a local
PGN without starting an engine or writing a store:

```sh
probability-lab plan-stockfish-events-pgn work/games.pgn \
  --source-id local-games-v1 --max-games 100 --game-offset 0
```

The compact canonical receipt identifies shared move-prefix nodes, exact
searches avoided, forced moves, terminal boards, opening exits, mechanical
event candidates, and the unique non-forced decision endpoints requiring a
future shallow screen. It contains no outcomes or engine scores and cannot
claim a blunder. See
[the exact-prefix engine event plan](docs/engine-event-plan.md).

Turn a source-replayed event plan into one deterministic, fixed shallow-screen
batch without starting Stockfish:

```sh
probability-lab plan-stockfish-screen-batch-pgn work/games.pgn \
  --source-id local-games-v1 --request-batch-size 256 --batch-index 0
```

The batch binds every unique node to its exact FEN, representative game,
occurrence lineages, event policy, and operational engine policy while keeping
those large private request details out of the compact CLI receipt. Completed
request IDs can filter a fixed batch without changing its identity or order.
See [replay-bound shallow screening](docs/engine-screening.md). The current CLI
is dry by default. Explicit `--run-engine` additionally requires absolute
`--engine` and `--store` paths; it may append only one fixed batch to the
dedicated mode-0600, append-only screening store. It will not install screening
tables into an arbitrary existing SQLite database. WDL swing interpretation,
episode coalescing, and deep-request selection remain a separate boundary.

Interpret one exact shallow-screen run into outcome-blind WDL swings,
per-game critical episodes, and bounded deep-search requests without starting
Stockfish:

```sh
probability-lab plan-stockfish-deep-requests-pgn work/games.pgn \
  --source-id local-games-v1 \
  --screen-store /absolute/path/to/screening.sqlite3
```

The default content-addressed policy requires complete shallow coverage,
coalesces only nearby events, caps per-game and global concentration, and
deduplicates shared exact-prefix transitions. Every selected transition plans
one MultiPV alternative search and one recorded-move-constrained search.
The command is read-only and dry: it starts no engine and does not authorize
the deep requests. Add `--run-engine` only with absolute `--engine` and
`--deep-store` paths to execute one fixed deep batch:

```sh
probability-lab plan-stockfish-deep-requests-pgn work/games.pgn \
  --source-id local-games-v1 \
  --screen-store /absolute/path/to/screening.sqlite3 \
  --engine /absolute/path/to/stockfish \
  --deep-store /absolute/path/to/deep.sqlite3 \
  --deep-batch-index 0 --deep-request-batch-size 16 --run-engine
```

The executor requires the latest coherent complete ranked MultiPV snapshot and
separately constrains the recorded move with UCI `searchmoves`. A newer partial
depth reached at the fixed-node stop is not mixed into that ranking. It binds
every line to the exact
episode plan and engine binary, then atomically appends or exactly reuses the
complete request in a dedicated mode-0600 store. It still does not use game
outcomes, declare a blunder confirmed, manufacture a puzzle, or run a model.
See [outcome-blind engine episode planning](docs/engine-episode-plan.md) and
[replay-bound deep execution](docs/engine-deep-execution.md).

Library callers can then pass one replayed `EngineDeepEvidenceSet` to
`build_engine_deep_interpretation`. The pure adapter compares unrestricted
rank-one/MultiPV evidence with the separately constrained played move, retains
signed instability instead of inventing a loss, keeps mate findings
categorical, and maps one shared measurement to its exact selected game
occurrences. Its canonical coverage is explicitly selective rather than
whole-game coverage. See
[outcome-blind deep decision interpretation](docs/engine-deep-interpretation.md).

For a human-facing per-game view, the Report v2 workflow replays the full
engine PGN slice, screen/deep stores, and interpretation before it reads the
performance result, opening classification, or independent clock PGN. Engine
and clock sources bind separately by canonical Link, participants, and complete
legal UCI replay; their record-number-derived tactical IDs need not match.
`report-selective-chess-game-v2` is dry by default, and `--write` may publish
only the canonical direct single-link mode-0600 report. Selection is not
repeated; unselected plies remain explicitly
`not_selected_for_deep_assessment`. See [Selective Game Analysis Report
v2](docs/selective-game-analysis-report-v2.md).

For a bounded run, `report-selective-chess-batch-v2` shares the expensive
outcome-blind event/screen/episode/deep/interpretation lane once, then emits
only exact-joinable individual Report v2 objects. Repeat
`--performance-run-id` to reconstruct up to 16 exact runs in one read-only
performance-store transaction; run order cannot change routing or report
identity, and a selected game present in multiple runs is rejected as
ambiguous. Dry run creates nothing;
`--write` may publish only direct mode-0600 report files. Missing evidence and
partial engine coverage remain explicit rather than triggering Stockfish or
being relabelled complete. Shared dry-run validation is process-local and is
never retained by the reports; every public report mapping, renderer, validator,
and writer remains independently fail-closed. See
[the selective analysis batch workflow](docs/selective-analysis-batch-workflow.md).

When downstream automation needs a portable index rather than many large report
bodies, `catalog-selective-chess-reports-v1` rebuilds the same exact multi-run
lane and emits one content-addressed catalog of report IDs, hashes, sizes,
lineages, chronology, and structural coverage. The catalog contains no result,
W/D/L, engine-value, rating, probability, or local-path fields; its opaque
report IDs still bind the full postgame reports they identify. Dry run is the
default, and optional write publishes only the direct mode-0600 catalog. See
[the selective report catalog contract](docs/selective-game-report-catalog.md).

For normal production delivery, `deliver-selective-chess-analysis-v1` derives
the complete Report v2 set and its catalog from one shared retained-source
resolution. Dry run returns a content-addressed, path-private delivery receipt
and creates nothing. Explicit `--write` preflights the entire destination set,
processes direct mode-0600 reports before the catalog destination, and then
verifies every exact byte string. It makes no historical created/reused claim,
and a crash-safe retry may exactly reuse a partial report set. This removes the
redundant second full replay from the ordinary report-plus-catalog workflow.
See [selective analysis delivery](docs/selective-analysis-delivery.md).

## Tactical candidates from local PGN

Inspect a bounded extraction plan without starting Stockfish or creating a
store:

```sh
probability-lab extract-tactical-pgn work/games.pgn \
  --source-id local-games-v1 \
  --store work/tactics.sqlite3 \
  --engine /ABSOLUTE/PATH/TO/stockfish \
  --max-games 20 --game-offset 0
```

Run the two engine stages explicitly and inspect every deep assessment:

```sh
probability-lab extract-tactical-pgn work/games.pgn \
  --source-id local-games-v1 \
  --store work/tactics.sqlite3 \
  --engine /ABSOLUTE/PATH/TO/stockfish \
  --max-games 20 --scan-node-limit 2000 \
  --validation-node-limit 50000 --max-candidates 100 \
  --run-engine
probability-lab tactical-report --store work/tactics.sqlite3
```

Plan a strict puzzle export from one recorded extraction run, then explicitly
create it without overwriting an existing file:

```sh
probability-lab export-tactical-puzzles \
  --store work/tactics.sqlite3 --run TACTICAL_RUN_ID \
  --output work/puzzles.jsonl
probability-lab export-tactical-puzzles \
  --store work/tactics.sqlite3 --run TACTICAL_RUN_ID \
  --output work/puzzles.jsonl --write
```

The default command opens the store read-only and writes nothing. `--write`
atomically creates the output but refuses to replace any existing path. A run
with no deep-validated candidates is reported explicitly; an explicit write
then creates a valid empty JSONL file. Rejected shallow candidates never enter
the export.

When the tactical bytes are the exact acquisition-backed Chess.com monthly
PGN, the export requires the persisted cross-format month validation. It maps
each persisted Link claim to that acquisition's normalized game identity only
after every eligible strict v3 bundle agrees through its recorded JSON and PGN
parser versions, standard-chess semantics, and equal normalized-mainline
hashes. Re-observing semantically identical JSON bytes does not invalidate a
shared PGN when all strict validated mappings still agree. A PGN header by
itself is never identity evidence. Truly local PGNs retain their
content-addressed tactical source and separately persisted first-preservation
time. A legacy tactical source without that additive observation must be
replayed from the exact PGN bytes before export; no timestamp is inferred during
migration. In either case, an inconsistent deep PV/best move or validation
reason stops the
export. No theme or human difficulty is inferred; only numeric engine
observations are placed in `difficulty_features`.

Library callers upgrade an existing v1 tactical source with
`TacticalEvidenceStore.record_source_preservation(...)`. That operation checks
the immutable source row and content-addressed PGN, then records provenance
only: it does not relabel the old parser or attach a current-parser extraction.
Re-analysis under the current parser requires a new versioned source identity
and ingestion rather than an in-place upgrade.

The default shallow threshold is 150 centipawns and the default validation
threshold is 200. A recorded move must also differ from Stockfish's best move.
Mate transitions are ranked separately and are never labelled as centipawn
loss. These are configurable research labels produced by the pinned binary and
limits, not objective puzzle-quality claims.

Every strict v4 tactical game identity binds the normalized competitors,
global record number, and legally replayed moves. Exact PGN content remains a
separate source receipt, so a validated Result-token permutation cannot alter
outcome-blind engine planning. Exact HTTPS Link hosts `chess.com` and
`www.chess.com` are normalized to the canonical `www` form and retained
only as untrusted claims; neither can grant an official Chess.com game identity
without a separate validated-acquisition bridge.

One invocation scans at most 5,000 pre-move positions and validates at most
1,000 candidates. The final recorded ply cannot become a candidate because
this contract intentionally has no following pre-move evaluation with which to
measure its loss. Exact PGN bytes are preserved beside the SQLite store under
`<store>.tactical-evidence/raw/sha256/`. See the
[tactical extraction contract](docs/tactical-extraction.md).

Large PGNs are processed in deterministic source-order batches by advancing
`--game-offset` (for example `0`, `20`, `40`) while reusing the same source ID
and store. The exact source bytes are stored once; each selected batch receives
its own extraction identity.

Run the deterministic gate:

```sh
PYTHONPATH=src python3 -W error::ResourceWarning -m unittest discover -s tests -v
git diff --check
```

## PGN input contract

Milestone 1 intentionally accepts a narrow local format. Each game must contain
non-empty `Event`, `Site`, `Round`, `White`, `Black`, `WhiteElo`, `BlackElo`,
`Result`, `UTCDate`, and `UTCTime` headers. Dates and times must be exact UTC
values (`YYYY.MM.DD` and `HH:MM:SS`); unknown components are rejected. Only
resolved `1-0`, `1/2-1/2`, and `0-1` results are accepted.

Because ordinary PGN does not provide a trustworthy result-publication time,
the strict fallback records the outcome at the event timestamp but enforces a
same-event **forecast first, outcome second** sequence. Different games sharing
one timestamp are rejected rather than guessed into an order. This is a
retrospective simulation contract, not proof that a forecast existed live.

See [architecture](docs/architecture.md), the
[no-lookahead contract](docs/no-lookahead.md), and the
[model card](docs/model-card.md). The exact live-source boundary is in the
[Lichess source contract](docs/lichess-source-contract.md), the
[Chess.com source contract](docs/chesscom-source-contract.md), and the
[Stockfish contract](docs/stockfish-contract.md). A read-only review of the user's existing
ParlAWL chess application is recorded in
[ParlAWL integration notes](docs/parlawl-integration-notes.md); no code, cache,
credential, or live service was imported.

## Candidate inventory

The game-centered, dual-perspective candidate boundary is documented in
[`docs/candidate-inventory.md`](docs/candidate-inventory.md). Its CLI is dry-run
by default and never fits or scores:

```sh
python -m probability_lab audit-chess-candidate-inventory \
  --manifest /absolute/path/to/analysis-manifest.json
```

## Candidate corpus expansion

The next planning-only boundary is documented in
[`docs/candidate-expansion.md`](docs/candidate-expansion.md). It ranks exact
player-month units from an outcome-blind structural projection and keeps all
unseen archive yield explicitly unknown:

```sh
python -m probability_lab plan-chess-candidate-expansion \
  --manifest /absolute/path/to/analysis-manifest.json
```

Dry run performs no acquisition, engine work, database write, fitting, scoring,
or holdout construction. Selected units require a later explicit exact-bundle
and store-locator binding before they can become a cohort source intent.

Audit that exact local binding without invoking resolution or collection:

```sh
python -m probability_lab audit-chess-candidate-expansion-sources \
  --manifest /absolute/path/to/analysis-manifest.json \
  --store-bindings /absolute/path/to/private-store-bindings.json
```

The optional store-bindings file stays local and is excluded from every public
identity. Omitting it produces explicit unbound statuses. An optional strict
`--policy` supplies reviewed exact bundle selections; `--write` may publish
only the canonical binding plan.

Collect only the selected fixed historical months through the separate,
permission-gated boundary documented in
[`docs/candidate-expansion-acquisition.md`](docs/candidate-expansion-acquisition.md):

```sh
python -m probability_lab acquire-chess-candidate-expansion-sources \
  --manifest /absolute/path/to/analysis-manifest.json \
  --checkpoint-directory /absolute/private/checkpoints \
  --store-bindings /absolute/private/store-bindings.json
```

Dry run is the default. `--freeze-sources` may checkpoint an already replayed
single exact bundle without network; adding `--live-source` permits only the
missing fixed-month JSON/PGN requests and may initialize a named absent store
destination. The result never auto-selects a correction or emits a cohort
source intent.

For an archive month that mixes standard chess with unsupported variants, use
the explicit additive quarantine contract (dry-run by default):

```sh
python -m probability_lab ingest-chesscom-standard-subset PLAYER \
  --store /absolute/path/to/player.sqlite3
```

See [`docs/chesscom-variant-quarantine.md`](docs/chesscom-variant-quarantine.md).
It accounts for every raw record and admits only an exact standard JSON/PGN
set; it never claims full-month completeness or unlocks engine/model work.

Bind an explicit, outcome-blind chronological partition and dyadic dependence
audit with a required reviewed spec:

```sh
python -m probability_lab audit-chess-candidate-partition \
  --manifest /absolute/path/to/analysis-manifest.json \
  --spec /absolute/path/to/partition-spec.json
```

This remains a retrospective planning receipt, not an untouched holdout or a
training dataset. Add `--write` only to create or exactly reuse its canonical
planning artifact.

Run the complete planning DAG through one source replay when all policies are
already frozen:

```sh
python -m probability_lab audit-chess-candidate-master \
  --manifest /absolute/path/to/analysis-manifest.json \
  --partition-spec /absolute/path/to/partition-spec.json \
  --checkpoint-directory /absolute/private/mode-0700/checkpoints
```

The master command emits one compact canonical JSON line to stdout. It has no
writer or `--write` option and shares a fresh in-process inventory only within
that one call. It also reports fixed-month acquisition readiness from the same
expansion/source-binding witnesses without collecting or writing. See
[`docs/candidate-master.md`](docs/candidate-master.md).

Freeze the source-free policy for a later prospective matchup experiment with
an already reviewed canonical mode-0600 spec:

```sh
python -m probability_lab seal-chess-matchup-experiment-v1 \
  --spec /absolute/private/prospective-matchup-seal.json \
  --output-directory /absolute/private/seals
```

The seal fixes the exact Chess.com player/control estimand, player-month
retrieval schedule, pregame feature/missingness policy, and dependence-aware
evaluation policy. Dry run is the default. Optional `--write` publishes only
the path-private content-addressed seal. It does not acquire evidence,
construct rows, fit, score, or consume a holdout, and its local hash does not
claim third-party timestamping or noninspection. See
[`docs/matchup-experiment-seal.md`](docs/matchup-experiment-seal.md).

Rehearse that future experiment immediately with deterministic synthetic games:

```sh
python -m probability_lab simulate-chess-matchup-experiment-v1 \
  --seal /absolute/private/prospective-matchup-seal.json \
  --policy /absolute/private/synthetic-simulation-policy.json
```

This command advances the sealed windows on a simulated clock and prints only
a compact audit. It generates balanced repeated-player/pair schedules,
pregame-only feature availability, typed missingness, known latent player
truth, exact oracle W/D/L probabilities, and deterministic synthetic outcomes.
It never fabricates Chess.com provenance: every ID and claim is explicitly
synthetic, evaluation outcomes are visibly unsealed, and no fitter, scorer,
engine, network client, writer, or source database is touched. See
[`docs/synthetic-matchup-experiment.md`](docs/synthetic-matchup-experiment.md).

Build the first raw evidence layer for player-specific temporal portfolios from
an exact local PGN:

```sh
python -m probability_lab analyze-chess-temporal-decisions \
  /absolute/path/to/clock-bearing-games.pgn \
  --source-id portable-source-label
```

This read-only command joins server-accounted clock observations to exact
pre-move board phase and legal-move forcedness. It caches shared replay states
instead of expanding repeated opening branches. Source acquisition time and
move-quality evidence remain explicitly unbound, and the output contains no
psychological labels, player-relative normalization, fitted coefficients, or
matchup probabilities. See
[`docs/temporal-decision-evidence.md`](docs/temporal-decision-evidence.md).

Authenticate those raw clock/mechanical observations against one frozen
game-centered cohort without collecting, analyzing, fitting, or writing:

```sh
python -m probability_lab audit-cohort-temporal-sources \
  /absolute/path/to/analysis-manifest.json
```

This strict read-only boundary performs one authenticated build, preserves
every acquisition lineage, binds the PGN observations to stable games, exact
player/color/control facts, separate source/derived clocks, and existing
move-evidence identities, then emits only a compact coverage receipt. Full
decisions remain typed and outcome-free; raw source hashes are opaque integrity
commitments rather than model features. See
[`docs/cohort-temporal-source-adapter.md`](docs/cohort-temporal-source-adapter.md).

Materialize that authenticated decision layer as a normalized immutable SQLite
snapshot, still dry-run by default:

```sh
python -m probability_lab materialize-cohort-temporal-evidence-store \
  /absolute/path/to/analysis-manifest.json \
  /absolute/private/mode-0700-output-directory
```

The plan builds and verifies deterministic SQLite bytes in memory and writes
nothing. Explicit `--write` may publish only the content-addressed, direct
mode-0600 snapshot. It stores game, lineage, decision, and exact identity joins
without duplicating PGNs/FENs or projecting results, ratings, engine values,
coefficients, probabilities, or holdout membership. See
[`docs/temporal-evidence-store.md`](docs/temporal-evidence-store.md).

Audit whether player-relative temporal histories are structurally available
before any feature-row or model work:

```sh
python -m probability_lab audit-cohort-temporal-feature-readiness \
  /absolute/path/to/analysis-manifest.json \
  /absolute/private/mode-0700-work-directory
```

This read-only command replays the canonical store once, applies strict prior
game and operational availability clocks, and reports exact 10/50/200-game
window coverage by player, normalized control, color, phase, and pair. It does
not read outcomes, construct feature vectors, estimate effective sample size,
bind a holdout, fit, or write an artifact. See
[`docs/temporal-feature-readiness.md`](docs/temporal-feature-readiness.md).

After every selected player-month is frozen and bound to one exact bundle, the
typed API in
[`docs/cohort-expanded-sources.md`](docs/cohort-expanded-sources.md) merges it
with the base cohort and audits current performance/move/classification
readiness. This boundary remains read-only: it derives capacity from exact
source entries, distinguishes pending rows from source-validated evidence, and
does not start the engine or emit training rows. A manifest-authenticated CLI
wrapper is intentionally a later gate.

The next typed boundary creates separate-inode, private analysis copies of the
exact SQLite plus JSON/PGN source evidence and plans one canonical pending
Stockfish window by default. Clone creation and engine execution have separate
explicit permissions; dry run performs neither. Successful windows commit
atomically and a later failure remains resumable without changing the frozen
acquisition stores. See
[`docs/cohort-performance-slices.md`](docs/cohort-performance-slices.md).

Once analysis copies contain a mixture of completed performance runs, missing
derived rows, and pending engine windows, plan the cheapest exact next stage:

```sh
python -m probability_lab plan-chess-cohort-analysis-work \
  --manifest /ABS/base-analysis-manifest.json \
  --binding-policy /ABS/exact-source-binding-policy.json \
  --store-bindings /ABS/private-store-bindings.json \
  --clone-root /ABS/private-analysis-copy
```

The path-free, content-addressed plan ranks whole persisted player-run groups
for deterministic move/classification derivation before queuing more Stockfish
work. It retains exact game/run/window IDs, separates current coverage from
conditional post-work coverage, and exposes no executor or write flag. Outcomes,
engine values, fitting, scoring, effective-sample-size claims, and holdout use
remain outside the boundary. See
[`docs/cohort-analysis-work-plan.md`](docs/cohort-analysis-work-plan.md).

Execute a bounded whole-run prefix from one already-ranked deterministic
derivation unit under a separate permission boundary:

```sh
python -m probability_lab derive-chess-cohort-analysis-slice \
  --manifest /ABS/base-analysis-manifest.json \
  --binding-policy /ABS/exact-source-binding-policy.json \
  --store-bindings /ABS/private-store-bindings.json \
  --clone-root /ABS/private-analysis-copy \
  --max-runs 4 \
  --max-games 200 \
  --max-positions 20000
```

This is read-only unless `--allow-derived-writes` is present. With explicit
permission it may append only move/classification evidence to the selected
analysis clone, then returns a freshly replayed current work plan. The caps are
content-addressed, selection never splits a persisted run, and the default
bounded prefix keeps large player units resumable without paying full replay
overhead once per run. It never starts Stockfish,
touches an acquisition origin, publishes a result artifact, or advances to
fitting/scoring. See
[`docs/cohort-derivation-slices.md`](docs/cohort-derivation-slices.md).

## Deliberate non-goals

No live odds, wagering, money movement, market comparison, Discord alerts, AI
analysis, crawling, UI, roster/map/patch features, or committed bulk-downloaded
chess corpus is included. The live source paths are an explicit bounded public
Lichess export and serial public Chess.com archives. Tactical analysis consumes
local PGN files, including explicitly exported validated Chess.com evidence.
Stockfish output is post-game evidence only. Market
probabilities, when introduced in a future milestone, must remain separate from
model probabilities.
