# Game-centered candidate inventory

The candidate inventory is the public boundary between frozen, fully analyzed
Chess.com evidence and any later scientific design. It emits one canonical
record per stable `source_game_id`, ordered by `(event_start_utc,
source_game_id)`, with White and Black perspectives in every record.

It is deliberately not a training dataset. The inventory does not create
calibration rows, fit coefficients, consume a holdout, estimate effective
sample size, or score a matchup. Its retrospective eligibility flag identifies
necessary candidates only; a later, separately reviewed boundary would still
have to decide feature completeness, dependence handling, development/holdout
partitioning, and model validity.

## Source and lineage contract

Construction starts from a direct mode-0600 cohort manifest and rebuilds typed
evidence from the frozen SQLite stores. Previously exported profile, matchup,
or training JSON is not accepted as origin authority.

The portable inventory retains and replays the complete typed evidence graph,
but deliberately does not retain local SQLite paths. Consequently, the public
result DTO claims only that its retained typed evidence replay was validated.
It does not claim that an external manifest/store origin is authenticated: no
authenticated manifest/store receipt is embedded in this contract. Cohort
orchestration performs those reads before construction, but a caller-created
DTO cannot turn a declared manifest ID into source-origin proof.

Nested DTO construction is structural only. Every public inventory ID,
`to_mapping()` emission, canonical render, cohort result, and publication
consumer performs one complete retained-source rebuild and exact comparison
first. This binds entry facts, the deterministic complete-evidence
representative, selected rating acquisition lineages, and every chronological
history game/evidence pair before serialized claims can escape.

Each stable game retains every manifest-selected acquisition, performance run,
source fingerprint, move-evidence ID, classification-evidence ID, retrieval
clock, and derived clock. Duplicate acquisitions are collapsed only after a
lineage-neutral projection of the source game, two performance summaries,
move/label/player facts, board replay, and opening classification agrees. The
named canonical analysis lineage is selected by the earliest complete
operational clock and then lineage ID; all other lineages remain in the entry.
A contradiction is a hard error.

Chess.com ratings in a target game remain postgame observations. Two rating
views are carried independently:

- retrospective research: a compatible rating fact is available at its source
  game end;
- operational source: it is available only after game end and both exact
  source retrievals.

Both policies require strict `< target_start`; equality and future evidence are
excluded. Each player perspective also retains exact same-normalized-control,
same-color prior game and side-evidence IDs under both clocks.

Duplicate-acquisition clocks are reconciled independently by evidence type.
Rating observations use the retained lineage with the earliest source-only
availability (`max(game_end, JSON retrieval, PGN retrieval)`), and each selected
rating resolution names that exact acquisition lineage. Side features and
operational history continue to use complete-evidence availability, including
performance, move, and classification completion. A later-retrieved duplicate
therefore cannot erase an earlier source-available rating merely because its
derived analysis completed sooner.

## Tiers and coverage

Every entry reports rated admission plus atomic facts for both participants
seen strictly prior, same-control/same-color prior histories, target-evidence
feature coverage, and operational history. Those atomic facts are not changed
merely because a game is unrated. Policy rating checks on unrated games are
canonically `not_applicable` with reason
`unrated-excluded-from-rating-corpus`; they are never mislabeled as missing.
Only final retrospective and operational eligibility are gated by rated
admission.

The coverage audit keeps the cumulative rated funnel separate from atomic fact
counts. It also reports retrospective-candidate White/draw/Black outcomes,
control counts, player exposures, unordered-pair counts, feature observability
statuses, and player/pair concentration. Both largest-player share of games and
share of two-sided exposures are explicit. HHI and largest shares describe
repeated evidence; raw game count is never relabeled as an independent effective
sample size.

## Command

Dry run is the default and performs no output write:

```sh
python -m probability_lab audit-chess-candidate-inventory \
  --manifest /absolute/path/to/analysis-manifest.json
```

Explicit `--write` may publish only the canonical candidate inventory beneath
the manifest output directory. Publication is direct mode 0600,
create-or-exact-reuse, no-overwrite, parent-pinned, and crash-safe. Canonical
bytes are validated against a fresh retained-typed-evidence replay before
publication. This protects canonical DTO algebra; it is not an authenticated
receipt for an external manifest or SQLite pathname. The internal immediate
writer may distinguish `created` from `reused`, but that historical branch is
not projected into a freely constructible or serializable public DTO. A
standalone file receipt identifies only a direct path plus byte count and
SHA-256; it carries no inventory ID and makes no inventory-semantic claim. Only
the fully replayed cohort result binds such a receipt to its exact canonical
inventory. A requested write is reported publicly only as `verified-present`,
and only while the direct file matches its canonical byte count, SHA-256, and
replayed inventory. Dry-run `not-requested` planning does not require a
destination file.
