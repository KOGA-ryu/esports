# Chronological matchup dataset construction

`build-chess-matchup-training-dataset` rebuilds every player profile from one
frozen cohort manifest and constructs source-validated, coefficient-free
matchup rows. It is the bridge from automated chess evidence to a later
statistical calibration experiment.

It does not access the network, start Stockfish, write a database, write player
profiles, fit coefficients, consume a holdout, score a target, or emit a
calibrated target probability.

## Command

The default is a read-only dry run:

```sh
probability-lab build-chess-matchup-training-dataset \
  --manifest /ABS/analysis-manifest.json \
  --mode retrospective-research \
  --time-class blitz \
  --time-control 300 \
  --window-start 2026-08-01T00:00:00Z \
  --window-end 2026-09-01T00:00:00Z
```

The manifest must be the direct, canonical, mode-`0600` artifact produced by
the cohort workflow and must contain at least two players. Each player's typed
profile evidence is rebuilt exactly once from the manifest-bound local store;
previously exported profile JSON is not trusted as an input.

The window is half-open: a game must start at or after `--window-start` and
strictly before `--window-end`. Its outcome must also be available before the
window ends. The time class and time control bind one exact Chess.com rating
pool and normalized control. Standard online rated chess is the only supported
competition context in this version.

`--chronology-mode` is accepted as a longer alias for `--mode`.

## Two timelines that must not be mixed

`retrospective-research` reconstructs what the historical evidence would have
looked like after each source game ended. It uses retrospective lagged ratings
and admits a profile observation at game end. This is useful for walk-forward
research, but it is not proof that the running system possessed the source data
at that historical time.

`operational-replay` retains the source and derived-evidence timestamps at which
this pipeline actually had each observation. It uses operational lagged
ratings and never backdates a later acquisition. A row can therefore exist in
retrospective research while being correctly blocked in operational replay.

The two modes have different policy and rating-context identities and produce
different content-addressed dataset identities. They cannot be pooled silently.

## Row contract

One candidate exists only when two independently rebuilt player corpora contain
the same source game with reciprocal participants, colors, outcome, opening,
and source-neutral replay and rating facts. White is always side A and Black is
always side B.

For every admitted candidate:

- both lagged ratings must resolve from a different game strictly before the
  target start;
- both player snapshots contain only observations available strictly before
  that start under the selected timeline;
- the target game is excluded from both snapshots;
- the target opening is always marked pregame-missing;
- every feature is built from earlier, exactly paired historical opening paths
  and metric evidence through the same coefficient-free kernel used by the
  scorer;
- the rating-only W/D/L baseline at that historical start is retained as a
  comparison input for a later calibration experiment, not as a newly scored
  target forecast;
- raw `score` is excluded; `rating_residual` and the versioned engine-derived
  profile metrics form the deterministic feature set;
- the outcome is retained only as the later training label.

Each rejected candidate remains in the audit with exact blocker codes. The
dataset records candidate, admitted, blocked, observation-view, feature-cell,
and W/D/L counts plus complete source/profile/rating/kernel lineage.

## Readiness is not calibration

Dataset readiness has two states:

- `blocked`: no chronological row was admitted;
- `rows_constructed`: at least one chronological row was admitted.

`rows_constructed` does not mean enough examples exist to fit a stable model.
The CLI reports a separate next gate using the default calibration sample,
outcome, and per-feature variation requirements and always reports the absent
sealed untouched holdout. A feature with fewer than two distinct development
values is listed under `nonvarying_feature_names`; an integration that does not
provide row values is blocked as `feature_variation_not_audited`. This command
never crosses that gate itself.

In particular, a one-row dataset is useful pipeline evidence but remains
blocked from a credible fit by sample size, outcome diversity, feature
variation, paired-evidence completeness, repeated-player/pair dependence, and
holdout requirements. `no_paired_evidence` is never treated as an observed
neutral zero: the dataset counts those cells and rows, and calibration
conversion rejects any row with an incomplete feature receipt. The current
next gate also remains blocked until a player/pair dependence policy and a
chronologically disjoint sealed-holdout partition are bound. The compact CLI
result contains no forecast; a published dataset contains only the explicitly
identified historical rating baselines required for later comparison.

## Optional publication

Add `--write` only after inspecting the dry run:

```sh
probability-lab build-chess-matchup-training-dataset \
  --manifest /ABS/analysis-manifest.json \
  --mode operational-replay \
  --time-class blitz \
  --time-control 300 \
  --window-start 2026-08-01T00:00:00Z \
  --window-end 2026-09-01T00:00:00Z \
  --write
```

The only permitted output is
`matchup-chronological-dataset-<dataset-digest>.json` under the manifest's
frozen output directory. Publication is crash-safe and creates a direct
mode-`0600` artifact or exactly reuses identical existing bytes. A different
existing file, an unsafe path, or an unsafe mode fails closed.

Source stores remain read-only. A live acceptance should record source database
hash, size, modification time, inode, and absence of SQLite sidecars before and
after both chronology modes.

## Bounded real-corpus acceptance: 2026-08-17

The frozen August Hikaru/Magnus acceptance manifest was rebuilt without
network, Stockfish, database, profile, fitting, holdout, or scoring permission.
The final retrospective receipt is:

```text
dataset: matchup-chronological-dataset-v1:a5249ea6ee26811ddf554b25fd147f0da94df8932102476b326858934805b23d
SHA-256: 113a9503c5f5ea84dd5db99102a4565667fd44b97d97bdb43529251f2422946d
bytes: 81686
mode: 0600
```

It contains one reciprocal August 4 game, one admitted draw row, and eleven
declared feature cells. All eleven cells are explicit
`no_paired_evidence` zeros, so the row is incomplete under the version-1
complete-case policy. The fit gate remains blocked by incomplete paired
evidence, 1 versus 220 required examples, missing wins/losses and outcome
diversity, nonvarying features, unaudited repeated-player/pair dependence, and
an unbound sealed holdout partition. No coefficients or probabilities were
created.

Operational replay found the same reciprocal candidate but admitted zero rows:
the prior compatible ratings were not operationally available before the
historical target. Its read-only dataset identity is
`matchup-chronological-dataset-v1:680fa281e727d3ab8d6a332ca471253c41dafa59a45a8f8551a13adb18b4a966`.

The source SQLite files retained their exact pre-run hashes, sizes, mtimes, and
inodes, and no WAL, SHM, journal, or temporary sidecars remained. The earlier
local `1585ab...` chronological receipt predates the builder-v2 evidence counts
and trust wording; it is superseded and must not be cited as the accepted
artifact.
