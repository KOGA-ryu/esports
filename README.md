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
[Lichess source contract](docs/lichess-source-contract.md) and the
[Stockfish contract](docs/stockfish-contract.md). A read-only review of the user's existing
ParlAWL chess application is recorded in
[ParlAWL integration notes](docs/parlawl-integration-notes.md); no code, cache,
credential, or live service was imported.

## Deliberate non-goals

No live odds, wagering, money movement, market comparison, Discord alerts, AI
analysis, crawling, UI, roster/map/patch features, or bulk downloaded chess
corpus is included. The only live source path is one explicit bounded public
Lichess export. Stockfish output is post-game evidence only. Market
probabilities, when introduced in a future milestone, must remain separate from
model probabilities.
