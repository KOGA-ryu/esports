# Persisted analysis pipeline

The integration layer converts already-recorded Stockfish performance runs
into two additional, append-only evidence layers. It does not start Stockfish,
read a network source, alter the original performance rows, or infer an opening
when the pinned corpus has no exact match.

## Read-only reconstruction

`read_persisted_performance_runs(...)` accepts exact performance run IDs and
returns `PersistedPerformanceRun` objects containing the original
`PerformanceEngineContract` and complete `PerformanceGameAnalysis` objects.

The reader:

- opens the database in read-only/query-only mode;
- performs every query in one explicit read transaction;
- uses caller limits plus one extra row to detect bound overflow;
- validates every performance-v1 row content hash;
- requires the complete strict-v3 source, parser, assessment, bundle, and
  completion tables;
- resolves exactly one validated, non-divergent JSON/PGN bundle whose two
  source observations are validated and not blocked;
- reopens both content-addressed raw observations without following symlinks
  and verifies their canonical paths, regular-file sizes, and SHA-256 bytes;
- reconstructs the exact chronological source slice selected by the persisted
  offset/max-games contract, including bounded adjacent games needed to reject
  a changed or overlapping order;
- reconstructs and verifies the engine config identity, source-game
  fingerprint, run identity, source lineage, completion rows, and row counts;
- re-derives every move transition and both player summaries from the stored
  positions under the exact engine contract; and
- leaves the database and raw evidence tree byte-for-byte and mtime-for-mtime
  unchanged (covered by regression tests).

Hard ceilings are 64 selected run IDs, 6,400 games, 500,000 positions, and
500,000 transitions per call. `PerformanceReplayBounds` can lower those limits
for a particular job. Large corpora should be processed as explicit run-ID
batches rather than by an unbounded scan. The database argument must name a
direct regular file; a final path symlink is rejected. Persisted JSON, PGN, PV,
and metadata cells are bounded before or while they are decoded.

## Classification evidence

`ClassificationEvidenceStore` installs a v1 additive schema with five
append-only tables and an independent v2 guard migration:

- pinned opening-corpus provenance;
- one classification evidence set per source run/game/corpus/classifier tuple;
- every deterministic board-position fact;
- every exact opening-path match; and
- exact snapshots of every opening record referenced by those paths.

The v2 migration adds `BEFORE INSERT` guards for every declared primary and
unique key. This keeps all five tables append-only even if a caller uses
`INSERT OR REPLACE` with SQLite recursive triggers disabled. Databases that
already applied v1 receive v2 without rewriting any existing row. The move
evidence schema has the same additive v2 protection for every one of its
declared primary and unique keys.

`derive_game_classification_evidence(...)` independently replays the UCI
mainline, byte-compares every replayed FEN with the persisted performance FEN,
computes mechanical board facts, and performs deepest exact-position opening
lookup. `classified`, `ambiguous`, and `unknown` are distinct stored states.
An unknown result has no chosen ECO/name or record snapshots. An ambiguous
result retains all conflicting exact record IDs and does not choose a label.

Recording requires both the source `PerformanceGameAnalysis` and the exact
`OpeningBook`. Inside the same write transaction, the store rechecks the
performance run, config, game, completion, source retrieval times, positions,
transitions, summaries, and all upstream row hashes. The semantic identity and
exact row comparison bind player names, result, game end, acquisition/parser
IDs, retrieval times, the engine config, the complete performance digest, and
the source run. It also verifies the exact child key sets and recomputes the
classification from the supplied pinned book before the transaction can
succeed. A changed upstream row, extra child, substituted book, or forged
unknown/ambiguous result aborts without accepting a partial snapshot.

`read_classification_evidence(..., book=exact_book)` uses an explicit read
snapshot, validates every exact stored row and bounded JSON cell, reproduces
the classification under the required book, and then reuses the strict
performance reconstruction boundary to confirm that the upstream run and raw
source are still trusted. Unknown and ambiguous evidence therefore cannot be
accepted as complete without the exact corpus authority.

The operational derivation timestamp is not part of the semantic evidence ID.
On an identical replay, the first timestamp is preserved and every inserted
row count is zero.

## Run-scoped orchestration

`run_analysis_pipeline(...)` takes:

- an existing evidence database path;
- exact performance run IDs;
- one already-loaded, content-pinned `OpeningBook`;
- one versioned `MoveVocabularyParameters` object; and
- a UTC clock callable.

It first validates and reconstructs the selected runs without mutation, then
installs the two additive evidence schemas. Within each run it prepares every
game's two deterministic evidence objects, including the single shared clock
decision for that game, before recording the layers independently. It never
receives an engine object, so this path cannot accidentally rerun Stockfish.

For v2 performance runs, each layer uses a private, one-use run scope. The
scope performs a bounded complete source replay for the run, freshly derives
the expected evidence, and binds the exact store, book where applicable,
source analysis, and evidence object identities. It then removes only the
redundant per-game full-source replay. Every game still owns its original
SQLite transaction, upstream-row verification, idempotent insert checks, and
complete persisted-snapshot verification. Ordinary public `record(...)`
calls outside this lexical scope continue to perform their own complete source
replay. The scope is neither serializable nor a public persistence receipt.

The source/database/raw-file generation is checked around scoped writes and
again when the scope closes. Before `run_analysis_pipeline(...)` returns a
result, it repeats the selected performance replay and requires it to equal the
initial reconstruction. A source mutation may therefore leave already-valid
append-only rows, but it cannot produce a successful pipeline result.

Each layer reports `inserted`, `existing`, or `error`, its semantic evidence
ID when available, exact inserted-row counts, and a bounded diagnostic on
failure. The game status is `error` if either independent layer fails,
`inserted` if at least one layer inserted new evidence and neither failed, and
`existing` only when both layers were already present.

The two layers use independent SQLite transactions and independent run-scoped
source proofs. A failure in one layer does not authorize, suppress, or pretend
to roll back the other. Partial progress is explicit in the per-layer audit
and processing continues with the next game. Re-running the same inputs safely
converges through semantic idempotency.

The clock is called only when at least one semantic evidence layer is absent.
If both exact evidence IDs already exist, the pipeline validates those records
using their first accepted timestamp and does not request a new derived time.
If only one layer is missing, a clock failure is audited for that missing layer
while the existing layer is still validated and reported accurately.

Library example:

```python
from datetime import datetime, timezone
from pathlib import Path

from probability_lab.analysis_pipeline import run_analysis_pipeline
from probability_lab.move_vocabulary import MoveVocabularyParameters
from probability_lab.opening_classification import load_bundled_lichess_openings

result = run_analysis_pipeline(
    Path("/absolute/path/to/evidence.sqlite3"),
    run_ids=("performance-analysis-run-v1:<exact-sha256>",),
    opening_book=load_bundled_lichess_openings(),
    move_vocabulary=MoveVocabularyParameters(),
    clock=lambda: datetime.now(timezone.utc),
)

assert result.error_games == 0
```

This is a library seam only. It deliberately adds no CLI command, background
worker, live source, model call, or notification behavior.
