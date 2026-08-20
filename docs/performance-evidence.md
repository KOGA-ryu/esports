# Player performance evidence

This lane turns an already-preserved, exact Chess.com JSON/PGN bundle into
typed game inputs and, under a separately supported persistence contract,
post-game Stockfish measurements. It performs no network requests and does not
produce a forecast by itself.

## Source boundary

The immutable registry in `chesscom_bundle_contracts.py` admits exactly two
four-part tuples: JSON parser, PGN parser, bundle trust contract, and bundle
assessor. Each entry freezes its replay strategy and whether the existing
performance persistence schema supports it. Unknown or crossed tuples fail
closed; consumers do not grow a routing `if` ladder.

`read_validated_performance_games` opens an existing SQLite ledger read-only.
The caller supplies one canonical username and one monthly **JSON acquisition
ID**. If that JSON was paired with more than one corrected/re-observed PGN,
the caller must also supply `PerformanceSourceSelector(bundle_id=...)`,
`PerformanceSourceSelector(pgn_acquisition_id=...)`, or both. The adapter never
chooses between valid correction lineages silently. It requires exactly one
selected `chesscom_month_bundles_v3` pair with:

- validated, non-blocked JSON and PGN observations;
- one exact registry parser/trust/assessor tuple;
- a validated, non-divergent bundle assessment;
- standard-chess declarations and equal normalized mainlines;
- the same game ID, URL, players, result, start timestamp, and replayed UCI
  mainline in both members.

The legacy full-month strategy preserves the original adapter contract and
fingerprints: it re-opens both exact content-addressed raw observations and
requires canonical paths, regular non-symlink files, safe size bounds, and
matching SHA-256 hashes. Missing, modified, redirected, or path-escaped
observations fail closed.

The additive standard-subset strategy is stricter. Before it emits one game it
invokes the complete trusted-inventory replay for the selected month: exact raw
JSON and PGN are reparsed under their pinned subset parsers; normalized rows,
typed quarantines, parse receipts, bundle receipts, assessments, admitted game
identity sets, and count conservation are reconstructed. Only admitted
standard games within the current start-position adapter become performance
inputs. `full_month_completeness_claimed` remains false.

`read_validated_performance_source_bundle` selects by exact `bundle_id` and,
after one replay, partitions every admitted source identity into a typed
performance input or typed adapter exclusion. This is the efficient read-only
preflight boundary for large months. The older bounded game reader wraps the
same boundary, but admits only contracts already supported by the append-only
performance schema before applying its engine-batch offset and 100-game cap.

The complete acquisition is checked before `game_offset` and `max_games` are
applied. Duplicate IDs, missing bundle members, ambiguous bundles, nonstandard
positions, failed SAN replay, start-at/after-end timestamps, or overlapping
player games fail closed.

Each immutable `ValidatedPerformanceGame` retains the exact source game ID,
bundle and acquisition IDs, both source-retrieval times, parser versions,
canonical URL, UTC start/end, result, color, time class/control, source ratings,
and `UciGame`. Start time is derived only from `UTCDate` plus `UTCTime` or
`StartTime`; if both clock tags are present they must agree.

Chess.com's archived per-game rating fields are named
`white_rating_postgame_observed` and `black_rating_postgame_observed`. They are
treated as observed at `end_time_utc`. They are not asserted to be pregame
ratings and must never be used to predict that same game. The chronological
reader repeats this boundary as `ratings_observed_for_game_at_utc`.

`ValidatedPerformanceSourceBundle` additionally retains the resolved registry
contract and separate admitted/raw/quarantined counts. It is an in-memory typed
result, not a published artifact or engine authorization. A standard-chess game
with `SetUp`/`FEN` is retained as a typed
`unsupported_nonstandard_start_position` adapter exclusion because the current
UCI boundary is pinned to ordinary `startpos`; it is never silently dropped or
replayed from the wrong board. The bundle also audits exact overlapping/equal
chronology pairs. The legacy bounded engine reader preserves its stricter
behavior and refuses a bundle with either exclusions or ambiguous overlaps.

The current append-only performance migration and persisted replay support only the
legacy full-month contract; the registry therefore marks subset persistence
unsupported. A subset can pass read-only preflight without unlocking
Stockfish, database writes, fitting, scoring, or holdout use.

## Engine boundary and measurements

`CompleteStockfishPerformanceEngine` uses the existing bounded UCI contract:

- a separately installed, absolute Stockfish executable;
- one thread;
- fixed nodes per position;
- fixed hash size and hash clearing;
- `UCI_ShowWDL=true`;
- executable SHA-256, engine identity, path, adapter version, node limit, hash
  size, and thresholds in every configuration identity.

It evaluates the initial position, every position before a played move, and
the board after the final move. Thus an N-ply game has N+1 position rows and N
move-transition rows. A checkmate/stalemate terminal board has no legal best
move; the adapter records Stockfish's exact `mate 0`/`cp 0` terminal state and
synthesizes only its forced WDL outcome.

The complete pending batch is rejected before the engine is called if it would
request more than 5,000 positions. Stockfish's actual reported node count is
preserved as evidence and may slightly exceed the requested `go nodes` budget;
the safety bound applies to requested games/positions, not reported counters.
The wrapper rejects re-entry and closes a process if any post-handshake contract
construction fails.

WDL expected score is exact integer arithmetic. For White:

```text
expected_millionths = (2 * white_win_per_mille + draw_per_mille) * 500
```

Black uses `white_loss_per_mille` in place of White wins. A move's loss is:

```text
max(0, mover_expected_before - mover_expected_after)
```

The default explicit thresholds are 25,000, 50,000, and 100,000 millionths
(2.5, 5, and 10 percentage points of expected score). Each player/game row
contains move count, mean/max/nearest-rank-p90 WDL loss, threshold counts,
mean/max centipawn loss where both adjacent positions have centipawn scores,
winning-threshold crossings, and lost forced mates. A centipawn loss is null
across a mate score; it is never fabricated from a mate distance.

## Append-only and resumable storage

Constructing `PerformanceEvidenceStore` adds only migration
`2026-08-15-player-performance-evidence-v1` to an existing strict-v3 store. It
adds these append-only tables:

- `performance_engine_configs_v1`
- `performance_analysis_runs_v1`
- `performance_games_v1`
- `performance_positions_v1`
- `performance_move_transitions_v1`
- `performance_player_game_aggregates_v1`
- `performance_completed_games_v1`

Database triggers require every run/game to remain linked to its exact trusted
v3 bundle. The library re-reads the requested source window and requires exact
dataclass equality immediately before recording. It also independently
re-derives every transition and player summary from the stored positions and
configuration; caller-supplied derived values cannot be promoted on trust. The
recording timestamp must be at or after game end and both exact source retrieval
times. A single transaction writes the run, every
position/transition/aggregate, and completion markers.

The original v1 table shape and migration ID remain unchanged. Retrieval-time
provenance is read through the immutable run-to-source acquisition links, so a
store that already applied v1 remains append-compatible.

`performance_completed_games_v1` is keyed by engine/config ID, bundle ID, and
source game ID. `run_performance_batch` checks this table before invoking the
engine, so an interrupted sequence can continue with the same
`game_offset`/`max_games` windows without reanalyzing completed exact games.
Changing executable, engine identity, node budget, hash size, adapter version,
WDL thresholds, or winning threshold produces a new configuration identity and
therefore a separate analysis version.

The planner and readers never create or migrate a database:

```python
plan_performance_batch(...)
read_performance_status(...)
read_performance_dataset_provenance(...)
read_chronological_player_performance(...)
```

`PerformanceDatasetSelection` provides bounded exact filters for bundle, JSON
acquisition, PGN acquisition, and run IDs. Filter dimensions are ANDed and IDs
within one dimension are ORed. Every requested ID must resolve, and readers stop
at an explicit row bound. This permits a multi-month dataset while forcing an
explicit choice when two bundles contain corrected versions of the same logical
game.

Status reports `completion_versions` separately from
`distinct_logical_games`. The provenance reader returns exact bundle/JSON/PGN
IDs, both retrieval times, computation time, analysed game/position/transition
counts, strict bundle item count, engine name/author/adapter, and explicit
winning-expectation threshold for every selected run. It also exposes the
contract version, executable path/hash, thread count, node/hash budgets, and WDL
thresholds: together these fields reconstruct `PerformanceEngineContract` and
its exact `config_id`. The reader performs that reconstruction and fails if the
stored identity differs.

The chronological reader requires an exact configuration ID. It exposes two
different temporal boundaries:

- `retrospective_features_eligible_at_utc` is game end, which is the earliest
  conceptual postgame boundary;
- `features_available_at_utc` is the actual analysis recording time and cannot
  precede either source retrieval.

It also exposes both retrieval times, computation time, exact source lineage,
engine name/author, executable hash, node/hash budget, adapter version, WDL loss
thresholds, and winning-expectation threshold alongside every player/game row.
The last field is required to interpret `missed_winning_advantages` standalone.
It also includes the source adapter, contract version, executable path, and
single-thread setting, then reconstructs and verifies `config_id`. These
postgame fields must not enter that game's own pre-match snapshot.

## Library use

```python
from datetime import datetime, timezone
from pathlib import Path

from probability_lab.performance import (
    CompleteStockfishPerformanceEngine,
    PerformanceSourceSelector,
)
from probability_lab.performance_evidence import (
    PerformanceDatasetSelection,
    read_performance_dataset_provenance,
    run_performance_batch,
)
from probability_lab.stockfish import StockfishConfig

with CompleteStockfishPerformanceEngine(
    StockfishConfig(
        Path("/absolute/path/to/stockfish"),
        node_limit=10_000,
        hash_mebibytes=16,
    )
) as engine:
    result = run_performance_batch(
        Path("work/hikaru.sqlite3"),
        username="hikaru",
        acquisition_id="source-observation-v2:...",  # monthly JSON member
        source_selector=PerformanceSourceSelector(bundle_id="chesscom-bundle-v3:..."),
        engine=engine,
        recorded_at_utc=datetime.now(timezone.utc),
        game_offset=0,
        max_games=20,
    )

provenance = read_performance_dataset_provenance(
    Path("work/hikaru.sqlite3"),
    config_id=result.config_id,
    selection=PerformanceDatasetSelection(bundle_ids=("chesscom-bundle-v3:...",)),
)
```

There is intentionally no network acquisition, model fitting, probability
forecast, Parquet export, semantic chess vocabulary, clock reconstruction, or
claim that a Stockfish feature is causal in this milestone. Engine evaluation
is post-game evidence and is specific to the recorded executable and budget.
