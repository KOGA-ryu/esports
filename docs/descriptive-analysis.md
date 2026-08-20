# Descriptive analysis contract

`probability_lab.descriptive_analysis` is the read-only reporting boundary for
the persisted move-vocabulary and chess-classification layers. It answers
questions such as “where did this player make severe errors?” and “what was
observed under this exact opening/opponent/color intersection?” It does not
forecast a result, estimate a probability, train a model, or claim that one
observed factor caused another.

## Exact selection

The public entry point is `build_descriptive_report`. A caller must supply:

- an existing SQLite database path;
- one or more exact performance `source_run_ids`;
- the tracked username;
- one exact move `vocabulary_id`;
- one exact opening `opening_corpus_id`; and
- an explicit `DescriptiveAnalysisBounds` object.

The report never selects a “latest” vocabulary, corpus, run, classifier, or
corrected game. Duplicate run IDs, a game repeated across selected run
lineages, missing evidence, or more than one matching evidence row fails the
whole report. All selected runs must use one exact engine configuration. That
`engine_config_id` is retained by both the report and every game lineage row.

```python
from pathlib import Path

from probability_lab.descriptive_analysis import (
    DescriptiveAnalysisBounds,
    build_descriptive_report,
)

report = build_descriptive_report(
    Path("/absolute/path/to/lab.sqlite3"),
    source_run_ids=("performance-analysis-run-v1:...",),
    tracked_username="player-name",
    vocabulary_id="move-vocabulary-v1:...",
    opening_corpus_id="opening-corpus-v1:...",
    bounds=DescriptiveAnalysisBounds(
        max_runs=8,
        max_games=800,
        max_moves=80_000,
        max_positions=81_000,
        max_opening_rows=20_000,
        max_groups=10_000,
        minimum_group_games=10,
        minimum_group_moves=30,
    ),
)

print(report.report_id)
```

The `report_id` is content-addressed from the exact selection, bounds,
definitions, exact selected-row counts, evidence lineage, summaries, subgroups,
and minimum-count disclosures. Replaying unchanged evidence yields the same
identity; there is no wall-clock field in that identity. The retained
`selected_counts` records runs, games, move-shaped rows, position rows, opening
rows, and groups. Report construction checks every count against its matching
embedded bound, so replacing a valid report's bounds with smaller limits fails.

## Read and trust boundary

The database path must be a direct regular file; final-component symlinks and
non-files are rejected. The database is opened with SQLite `mode=ro`,
`PRAGMA query_only = ON`, a reduced SQLite maximum value length, and one
explicit read transaction. Input run IDs are bounded with a look-ahead before
they are materialized. Game/evidence headers and their declared row counts are
bounded before child rows are fetched, and every child query has its own
look-ahead limit. Selected text cells are size-checked in SQLite before Python
materializes them. Performance and classification move arrays are checked in
SQLite for 2–700 plies before JSON decoding.

Both v1 evidence migrations and their v2 INSERT-conflict-guard migrations are
required. A v1-only ledger fails closed. Every selected performance header,
move row, classification row, vocabulary row, and corpus row has its content
hash checked. The complete preserved performance run is reconstructed inside
that same transaction: engine configuration, semantic run ID, games,
positions, transitions, two player summaries, and one completion row per game.
Transitions and summaries are independently re-derived from the preserved
positions. Domain objects are reconstructed so position, move, label,
opportunity, opening, replay, classification, evidence, source-game, engine,
and run semantic identities are recomputed. The exact performance-game digest
must equal the digest committed by classification evidence, while the move
snapshot must equal the same performance positions and transitions. Move and
classification snapshots must also agree on the exact game, moves, FEN stream,
source run, engine configuration, acquisitions, parser versions, players,
result, and fingerprint.

The explicit report trust scope is `preserved-derived-evidence-only`. The
report authenticates the complete preserved performance and derived SQLite
evidence, including exact engine/run/game digests. It does **not** reopen or
rehash the original raw acquisition files. A workflow that needs raw-source
acceptance must run the upstream strict source/raw verification boundary
separately before treating this retrospective report as source acceptance.

## Reported observations

All move values use the tracked player’s color. WDL loss is the stored exact
non-negative mover-perspective expectation drop in millionths. Its mean and
median are reduced integer ratios, not floating-point approximations. P90 uses
the documented nearest-rank rule. Every distribution retains an immutable,
sorted value/count histogram. Count, sum, mean, median, and P90 are all checked
against that histogram, and subgroup partitions must merge to the exact overall
histogram rather than merely sharing a count and sum. A distribution is `None`
when it has no denominator.

The overall and game-group summaries contain:

- tracked-perspective wins, draws, and losses;
- game and move counts;
- none/inaccuracy/mistake/severe counts and exact rates;
- exact WDL-loss sum, mean, median, and P90;
- the first qualifying error distribution by ply and full-move number;
- best-move agreements, disagreements, missing best moves, and an exact rate;
- advantage-conversion, recovery, and punishment eligibility, success,
  failure, not-applicable, missing, and exact success rates; and
- explicit WDL-missing, centipawn-available, non-centipawn-transition, and
  best-move-missing counts.

No-denominator rates are `None`. “Not applicable” and “missing” opportunity
facts never become zero successes.

## Grouping and joins

Game summaries are grouped independently by terminal/deepest exact opening,
opponent, tracked color, time class, and exact time control. The bounded report
also records the intersections:

- opening + opponent;
- opening + tracked color; and
- opponent + tracked color + time class.

Opening keys always include `opening_status`, `opening_eco`, `opening_name`,
`opening_selected_position_id`, and the canonical
`opening_matched_record_ids_json`. Therefore two terminal/deepest corpus
positions carrying the same ECO/name remain separate exact groups. Unknown
classifications keep empty label/position fields and `[]`; ambiguous
classifications retain their terminal position and competing record IDs while
keeping ECO/name empty. No label is inferred.

Move summaries include deterministic board phase and severe-error full-move
buckets (`01-10`, `11-20`, `21-30`, `31-40`, `41+`). Phase is joined by exact
index to the classification position immediately before the move (`ply - 1`).
Indexed SQLite joins and in-memory maps keep source reconstruction linear in
the bounded row count; the fixed set of group dimensions adds only constant
passes.

Every subgroup carries every contributing source run ID, source game ID,
engine configuration ID, source game fingerprint, move evidence ID,
classification evidence ID, vocabulary ID, and opening corpus ID. It also
states observed and required game and move counts plus separate booleans for
meeting each minimum. Small groups remain visible and are explicitly marked;
they are never silently mixed into a larger group.

Every public report DTO is frozen and slot-backed. Nested collections must be
tuples, not lists. Constructors validate identity formats, sorted uniqueness,
category partitions, exact-rate denominators and distributions, first-error
coherence, opportunity partitions, missingness denominators, unique source
run/game lineage keys, normalized tracked usernames, lineage subsets, selected
counts against bounds, group partitions, minimum-count flags, and the pinned
definition set. A caller cannot use the exported classes to manufacture an
internally contradictory report that still receives a content identity.
