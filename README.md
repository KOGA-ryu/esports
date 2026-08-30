# Clean Chess Analysis Engine

This is a standalone backend for turning PGN games into useful mechanical
analysis and descriptive chess statistics. It is intentionally separate from
the older esports research repository and from ParlAWL's desktop application.

The first version does six things:

1. reads one or more standard PGN games;
2. legally replays every mainline move and records mechanical board facts;
3. optionally screens every position with Stockfish and deeply analyzes only a
   bounded set of important moments;
4. stores immutable per-game JSON payloads in SQLite and produces player,
   opponent, opening, timing, result, mechanical-event, and selected-engine-
   moment summaries.
5. resolves openings from the deepest exact board position reached by the
   legally replayed moves, independently of optional PGN opening headers;
6. reports which games have mechanical analysis, selective engine analysis,
   pending engine work, incomplete results, source bindings, and intake issues.

## ParlAWL extraction boundary

The project keeps only a few proven ideas from ParlAWL:

- a source game is identified independently of a local filename;
- engine evidence retains played move, best move, score, mate state, depth,
  nodes, and principal variation;
- critical moments are bounded and retain their selection reasons;
- mechanical board facts and engine judgments remain separate.

No ParlAWL source file was copied wholesale. The Qt desktop application,
widgets, avatars, Lichess client, puzzle runner, database migrations, worker
protocol, report formatter, tests, fixtures, golden files, and local attempt
journal are not part of this project. No test file has been ported.

## What is measured

Each move can include:

- legal move count and before/after FEN;
- SAN and UCI notation;
- opening, middlegame, or endgame phase;
- capture, en passant, castling, promotion, check, checkmate, fork, and newly
  created pin tags;
- material change from the mover's perspective;
- recorded clock remaining and derived think time when PGN clock comments are
  present;
- a `long-think` tag for the three longest recorded thinks in that game.

Opening names come from a pinned 3,810-record snapshot of
`lichess-org/chess-openings`. Every catalog UCI line is legally replayed and
checked against its recorded position before the local catalog is admitted.
The deepest exact position match handles transpositions. Original PGN ECO,
opening, and variation headers remain visible as source claims, while a
separate status says whether those headers match, are compatible with,
conflict with, or cannot be verified against the move-derived result. Unknown
and ambiguous positions remain typed as such rather than being guessed.

PGN chronology is retained separately from the display `Date` field. Complete
`UTCDate` plus `UTCTime` or `StartTime` produces exact UTC event-start
evidence; agreeing clock headers are required when both are present. A complete
calendar date without a trustworthy clock remains `date-only`. Conflicting,
partial, malformed, and missing date evidence stays explicitly unavailable.
These headers identify the game start, not an authenticated completion or
postgame-availability time.

Optional Stockfish analysis uses one shallow call per mainline position. It
then selects a bounded set of mechanical or evaluation-loss moments for deeper
MultiPV analysis. The shallow results are retained as one compact
mover-perspective evaluation row per played move: played and best moves,
before/after centipawn or mate state, ordinary centipawn loss when applicable,
classification, depth, nodes, selection reasons, and whether a deep result was
retained. Mate states remain separate from ordinary centipawn loss. The engine
does not run a full deep search at every ply.

Statistics are retrospective and descriptive. Selected engine moments are not
an accuracy score for the entire game, and no output claims player intent,
psychology, causality, independence, prediction, or effective sample size.
When the v3 screening timeline is present, summaries additionally report
all-move classifications, ordinary loss distributions, mate-state coverage,
selection reasons, and the number of moves receiving deeper analysis. Missing
or legacy timelines remain visible rather than being interpreted as zero loss.

Screening summaries also break those same move-level observations down by
phase, color, resolved opening label, exact PGN time-control label, and clock
pressure. Each bucket retains its move, screened, unscreened, ordinary-loss
observed, and ordinary-loss-not-applicable denominators. Rates are `null` when
their denominator is zero, and aggregate loss means are calculated from the
bucket's summed centipawn losses and observed-loss count rather than by
averaging game-level means. Clock pressure compares a recorded remaining clock
with the initial base time for simple `base` and `base+increment` controls:
critical is at most 10%, low at most 25%, medium at most 50%, and high above
50%. Missing clocks and staged or unsupported controls remain `unavailable`.

Each player summary also contains same-game player-minus-opponent comparisons.
They are available overall and by phase, the player's color, opening, time
control, clock pressure, and opponent. Both sides retain their own move,
screening, mate-state, classification, and ordinary-loss denominators. A paired
ordinary-loss comparison includes a game in a bucket only when both players
have at least one ordinary centipawn observation in that same game and bucket;
the output retains both sides' exact loss sums and observation counts. It keeps
the all-observed pooled delta separate from the stricter paired-game-subset
pooled delta. Positive ordinary-loss deltas mean that the named player lost
more centipawns than the opponent. Games can appear in more than one phase or
clock-pressure bucket, so paired-game counts across those buckets are
explicitly non-additive. These are retrospective descriptions, not player
ratings, predictive features, or claims of independent evidence.

## Chronological player snapshots

Build a read-only retrospective snapshot for one player at an explicit cutoff:

```bash
.venv/bin/chess-analysis snapshot \
  --database corpus.sqlite3 \
  --player hikaru \
  --cutoff-utc 2026-08-29T12:00:00Z
```

Exact event starts must be strictly earlier than the cutoff; equality is
excluded. Date-only games are admitted only when their calendar date is before
the cutoff's UTC date, so same-day games with unknown ordering are excluded.
Every player game receives an admitted/excluded reason, including legacy rows
without timestamp evidence. The result embeds the same denominator-aware
player statistics calculated from admitted games only.

This is deliberately named an event-start snapshot. PGN alone does not prove
when a game finished or when its result and engine measurements became
available, so the snapshot makes no operational or pregame-evidence claim. A
separate completion-source adapter adds the stronger clock described below
without relabeling this weaker snapshot.

## Completion-aware pregame snapshots

Chess.com monthly archive JSON includes a source-provided `end_time`. Bind one
of those raw archive responses to matching stored analyses with a read-only dry
run first:

```bash
.venv/bin/chess-analysis bind-chesscom archive.json \
  --database corpus.sqlite3
```

Execute the binding explicitly:

```bash
.venv/bin/chess-analysis bind-chesscom archive.json \
  --database corpus.sqlite3 \
  --execute
```

The adapter hashes the complete raw JSON document, legally replays every
standard-chess PGN, and requires the stable game identity, players, result,
time control, start position, and move sequence to match the stored analysis.
Variants remain counted but are not bound. Unmatched standard games remain
visible in the report. The command never downloads data or starts Stockfish.

Execution records when the engine first observed and validated that exact
local document. It deliberately does not use file creation or modification
times as a historical retrieval clock. Rebinding identical bytes is an exact
reuse and keeps the earlier observation. Conflicting source game keys or end
times are rejected.

Once completion evidence is bound, build a strict local operational snapshot:

```bash
.venv/bin/chess-analysis pregame-snapshot \
  --database corpus.sqlite3 \
  --player hikaru \
  --cutoff-utc 2026-08-29T12:00:00Z
```

A game is admitted only when all three clocks are strictly earlier than the
cutoff: Chess.com's source-provided game end, local source observation, and the
database's current analysis-record time. Equality on any clock is excluded.
The effective availability time is their maximum, and every excluded game
retains its blocking clocks. Multiple consistent source lineages remain stored;
the snapshot reports their count and deterministically selects the lineage with
the earliest effective availability.

This is a local research provenance boundary, not cryptographic proof that an
arbitrary file originated at Chess.com. The raw bytes and their hash are bound,
and the `end_time` is treated as a provider-attributed source claim. The direct
HTTPS command below adds a retrieval receipt without changing the conservative
three-clock admission rule.

## Direct Chess.com archive acquisition

Plan one monthly PubAPI retrieval without making a network request or writing
anything:

```bash
.venv/bin/chess-analysis fetch-chesscom \
  --player hikaru \
  --year 2026 \
  --month 8 \
  --archive raw/hikaru-2026-08.json \
  --database corpus.sqlite3 \
  --contact-email you@example.com
```

Execute it explicitly:

```bash
.venv/bin/chess-analysis fetch-chesscom \
  --player hikaru \
  --year 2026 \
  --month 8 \
  --archive raw/hikaru-2026-08.json \
  --database corpus.sqlite3 \
  --contact-email you@example.com \
  --execute
```

Execution makes one serial HTTPS request to the exact player-month endpoint,
using the contact email only in a descriptive `User-Agent`. It
preserves the response bytes at the requested path and writes a companion
`hikaru-2026-08.json.receipt.json`; both files are direct-created with mode
`0600`. The receipt retains the request and final URL, local retrieval clock,
HTTP status, selected response headers, response hash and size, but never the
contact email or a local path. The downloaded archive is fully replayed against
the existing database before publication and then passed through the same
strict binding logic as `bind-chesscom`. The archive's parent directory must
already exist; the command will not silently create or redirect it.

An exact existing archive/receipt pair is validated and reused without another
network request. A one-file partial pair can be repaired only by an explicit
execution whose current response exactly matches the retained half. Changed,
noncanonical, symlinked, non-regular, or non-`0600` outputs are refused rather
than overwritten. There are no parallel calls or automatic retries; HTTP 429 is
reported with `Retry-After` when supplied.

During a fresh execution, Python's default certificate and hostname checks are
used and the receipt records the resulting request metadata. The receipt format
itself is deliberately not treated as proof that a historical network request
occurred: it is not server-signed, and anyone with write access could replace a
raw file and its self-consistent receipt. Exact reuse proves byte and request
consistency only; the report truthfully shows that it made zero new network
requests. Operational snapshots remain conservative: the database binding
clock is recorded at execution and is never backdated to file metadata.

## Incremental closed-month sync

Plan a serial, resumable sync without using the network, writing files, changing
SQLite, or starting Stockfish:

```bash
.venv/bin/chess-analysis sync-chesscom \
  --player caesar \
  --month 2025-06 \
  --month 2025-07 \
  --archive-root raw/chesscom \
  --database corpus.sqlite3 \
  --contact-email you@example.com
```

Add `--execute` to perform the operation. Add `--stockfish /path/to/stockfish`
and the existing engine-policy flags only when missing selective engine stages
should also be completed. The database and archive root must already exist.
The database must already contain the current clean-engine schema; this runner
does not create or migrate schema before its database guard is active. Months
are explicit, deduplicated, sorted chronologically, and must be closed; the
mutable current month is deliberately refused. One run accepts at most 240
months and 20,000 projected standard games; either excess is refused without
truncation.

For each month, the runner exact-reuses or acquires the raw JSON and receipt.
For every projected standard-chess game it requires a bounded stable source
UUID, requires the JSON participants to agree with the PGN, requires the
requested account on exactly one side, and requires the source-provided game
end time to belong to the requested UTC month. Nonstandard variants are counted
and excluded before projection; the runner does not claim those excluded rows
carry the same chess-game scope fields. It writes a deterministic monthly PGN
and runs all materialized PGNs through one resumable mechanical corpus intake.
PGN comments are retained for clock evidence while side variations are omitted
from the mainline analysis bundle. The raw archive is then bound again so newly
stored games receive Chess.com's provider-attributed end-time evidence before
any optional Stockfish repair begins. A month containing only variants creates
no empty PGN and starts no analysis.

Preparation is bounded month by month: raw JSON, parsed games, and derived PGN
bodies are released before the next month, leaving only receipts and compact
game fingerprints. Retained source files are replayed when needed. Immediately
after a selected PGN is parsed, its exact SHA-256 and size are checked again
before any game can be saved, so a changed file cannot commit foreign games and
then fail only during a later audit. Before the first corpus repair, compact
source-key, stable-game, URL, end-clock, and normalized-PGN facts are reconciled
across every selected month, prior Chess.com bindings, and matching stored
games. A cross-month or prior-source contradiction therefore fails before
mechanical rows are written.

Raw archives, receipts, and derived PGNs are mode-`0600`, exact-reuse files.
Publication uses a fully synced staging inode followed by an atomic no-clobber
link, so an interrupted write never exposes partial bytes at the final name.
Any changed retained bytes are a hard conflict rather than an overwrite. One
nonblocking advisory lock on a persistent mode-`0600` coordination file beside
the database prevents two `sync-chesscom` runners from duplicating expensive
work without conflicting with SQLite's own locks. A crash releases the OS lock;
unrelated commands are not claimed to honor it. The runner also reuses one
SQLite connection opened relative to the retained database-directory
descriptor for its complete operation. It also inspects the newly opened
SQLite file descriptor and requires its device/inode to match the separately
pinned database file, closing the transient same-directory filename-swap gap.
The retained device/inode guard runs before and after each package write, so a
later rebound database path is refused as well. Opening that
descriptor-relative connection briefly changes the process working directory,
so the runner refuses to start when another Python thread is active; the normal
CLI process is single-threaded. On a later executing run,
same-target staging files whose recorded process no longer exists are removed;
live or ambiguous staging owners are left alone.

When a dry run finds no local archive, future game and analysis counts are
reported as unknown rather than zero. The stdout report is an operational
summary, not an authenticated artifact. A stored engine-complete game is
skipped; that does not prove equivalence to a newly requested Stockfish binary
or policy, and policy upgrades require a separate deliberate reanalysis. When
Stockfish does run, its executable path, inode, and content digest are
validated before launch and again after the process exits before a result can
be saved. This detects persistent path or content drift. On the supported
macOS/Python execution path the child is launched by pathname, so the report
explicitly does not claim that the bytes executed by the child are
descriptor-authenticated against a transient parent-directory swap.

## Storage choice

SQLite is the corpus and query boundary. JSON is used inside each immutable
game payload and for display/export. Re-analyzing an existing game with exactly
the same bytes is a reuse; a conflicting replacement requires the explicit
`--replace` flag.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
```

Analyze PGNs mechanically:

```bash
.venv/bin/chess-analysis analyze games.pgn --database corpus.sqlite3
```

Add selective Stockfish analysis:

```bash
.venv/bin/chess-analysis analyze games.pgn \
  --database corpus.sqlite3 \
  --stockfish /path/to/stockfish \
  --replace
```

Display corpus statistics:

```bash
.venv/bin/chess-analysis summary --database corpus.sqlite3
```

Inspect operational coverage and unfinished work:

```bash
.venv/bin/chess-analysis coverage --database corpus.sqlite3
```

Inventory and resumably process a PGN directory:

```bash
.venv/bin/chess-analysis ingest /path/to/pgn-library \
  --database corpus.sqlite3 \
  --stockfish /path/to/stockfish
```

`ingest` walks PGN files in deterministic path order. It records the exact
source-file hash, local source path, and game ordinal separately from the game
analysis. A second run skips an existing matching game before invoking
Stockfish, while still retaining a newly encountered source lineage. Changed
normalized PGN content is reported as a conflict unless replacement is
explicitly requested. Invalid files are reported without making them disappear
from the intake summary. Use `--dry-run` to inventory and mechanically parse the
corpus without creating a database or starting Stockfish.

Actual (non-dry-run) intake also records the latest observed state of each
input file. `coverage` combines that file-level record with stored games and
reports `mechanical-analysis-only`, `selective-engine-analysis-available`, or
`analysis-incomplete` per game. A game with zero selected engine moments is
not described as perfect; it only means the bounded selector retained no deep
moment. File conflicts and invalid PGNs remain visible as intake issues.

## Incremental repair

Plan unfinished work without writing the database or starting Stockfish:

```bash
.venv/bin/chess-analysis repair \
  --database corpus.sqlite3 \
  --stockfish /path/to/stockfish
```

Execute exactly that repair pass explicitly:

```bash
.venv/bin/chess-analysis repair \
  --database corpus.sqlite3 \
  --stockfish /path/to/stockfish \
  --execute
```

With no positional inputs, `repair` revisits recorded invalid, partial, or
unavailable files and source files needed by an unfinished stored game. It
skips accepted files that support no pending stage. Completed selective engine
analysis is preserved and is not run again. A dry run reports `would_repair`
and never changes SQLite or launches the engine.

Engine analyses created before the compact v3 move timeline are reported as
`timeline-refresh-required`. Their retained deep evidence remains readable,
but only an explicitly configured Stockfish repair can promote them to current
engine-complete status. Mechanical-only legacy rows can be refreshed without
starting Stockfish.

Existing v3 timeline analyses remain readable as engine-complete evidence after
the v4 game schema adds event-time provenance. A mechanical refresh can attach
the new PGN timestamp evidence while preserving the existing v3 move timeline;
it does not require another Stockfish run.

Supplying paths expands the pass to newly downloaded PGNs:

```bash
.venv/bin/chess-analysis repair /path/to/new-pgn-directory \
  --database corpus.sqlite3 \
  --execute
```

Each executed attempt is retained in append-only intake history while
`coverage` shows the latest state per file and the total attempt count. A
corrected invalid file can therefore become accepted without erasing the
earlier failure. A changed normalized game is still a conflict: repair never
silently chooses or overwrites a conflicting revision.

The opening data snapshot and its CC0 license/provenance live under
`src/chess_analysis_engine/data/lichess_openings/`. No legacy application code
or test fixture was copied with it.

The clean project still has no UI, prediction model, or imported legacy test
suite. Acquisition is explicit, serial, dry-run-first, and limited to the
documented Chess.com archive workflows.
