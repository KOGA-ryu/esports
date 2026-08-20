# Frozen-cohort matchup preparation

`prepare-chess-cohort-matchup` joins one exact two-player cohort to one strict
Chess.com target-event artifact. It rebuilds both player evidence artifacts
from the frozen stores, prepares reciprocal pregame snapshots using operational
source availability, and records whether the exact historical corpora are ready
for a later development fit.

It does not run Stockfish, access the network, write a database, fit
coefficients, invoke the matchup scorer, or emit a probability.

## Dry run and publication

The default is read-only:

```sh
probability-lab prepare-chess-cohort-matchup \
  --manifest /ABS/analysis-manifest.json \
  --target-event /ABS/target-event.json
```

Both inputs must be direct, canonical, mode-`0600` files. The manifest must
contain exactly two canonical Chess.com usernames, and those usernames must be
exactly the target's white and black players. Target color order controls the
prepared sides; manifest ordering does not.

Publication is a separate permission:

```sh
probability-lab prepare-chess-cohort-matchup \
  --manifest /ABS/analysis-manifest.json \
  --target-event /ABS/target-event.json \
  --write
```

`--write` creates or exactly reuses only these content-addressed files under the
manifest's frozen output directory:

- `prepared-matchup-<artifact-digest>.json`;
- `matchup-calibration-readiness-<artifact-digest>.json`.

Both publications are direct mode-`0600`, no-overwrite artifacts. Existing
different bytes, unsafe paths, or unsafe file modes fail closed. Profile
artifacts remain owned by `automate-chess-cohort --write-profiles`; this command
rebuilds the two typed inputs and does not trust, rewrite, or require their JSON
copies. A stopped two-file publication is resumable: an exact first file is
reused on the next invocation, and neither file means a fitted model exists.

## Source trust boundary

The low-level `prepare_player_matchup` API accepts two already-built typed
profile-evidence artifacts. It checks their internal identities, reciprocal
facts, target context, and rating availability, but it does not by itself prove
that a caller rebuilt those profiles from a frozen cohort.

This command adds that stronger cohort boundary. It strictly loads the exact
manifest, recovers the authoritative run IDs from each frozen local store,
requires complete performance and derived evidence, and rebuilds each player
artifact exactly once before preparation. Previously exported profile JSON is
not an input and cannot substitute for that replay.

These checks prove deterministic consistency and lineage inside the recorded
evidence. Content hashes do not authenticate Chess.com, establish a person's
real-world identity, or prove that an upstream statement was true.

## Readiness context and claim boundary

The version-1 workflow assesses every configured profile metric except raw
`score`. The selection is deterministic and does not inspect outcomes. Because
readiness must bind the eventual scorer's semantics, the workflow freezes this
explicit audit context:

| Field | Value |
| --- | ---: |
| base draw probability | 0.25 |
| draw rating decay | 400 |
| opening prior strength | 20 |
| maximum absolute logit adjustment | 1.5 |
| minimum probability | 1e-12 |
| maximum scoring work | 250,000 |

These are named by `matchup-readiness-audit-context-v1` and serialized into the
readiness artifact. They are audit assumptions, not fitted parameters. Any
actual fit must use a separately frozen calibration specification and must not
reuse this readiness command as permission to train or score.

The readiness audit consumes the two typed profile corpora, not summary counts.
It records exact shared-game IDs, reciprocal verified games, complete
retrospective pregame ratings, actual chronological eligibility, constructed
feature rows, and outcome counts. Shared presence alone is never eligibility:
history must have been observed strictly before each candidate target.

The current feature-row builder is intentionally unavailable, and the command
passes an explicit typed `no_holdout` value. Therefore a truthful current result
is `blocked`, with exact blocker codes. `ready_for_development_fit`, if reached
in a later contract, still would not mean calibrated, holdout-validated, or safe
to score.

## Target evidence

A declared scenario is useful for deterministic pipeline testing, but it is not
schedule evidence. A real scheduled-event claim requires
`SourceObservedScheduleProvenance` with an exact source record captured before
the event. The target contract is Chess.com, online, standard chess only; it
does not identify a handle as a person or FIDE identity and cannot relabel the
online evidence as over-the-board tournament evidence.

## Real two-player acceptance

The 2026-08-17 offline acceptance used the frozen cohort manifest
`chess-cohort-manifest-v1:23967ce008a802f54c59f39d6141d3c7f5cad8827e8d7d6958d3d1750325d128`
and a declared, future Chess.com 5+0 scenario with Hikaru as White and
MagnusCarlsen as Black. It was a pipeline scenario, not evidence of a scheduled
game.

The command rebuilt these exact rated profile corpora from the frozen stores:

| Side | Verified games | Included rated | Excluded | Target-compatible profile observations | Selected pregame rating |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hikaru, White | 179 | 178 | 1 | 5 | 3435 |
| MagnusCarlsen, Black | 50 | 50 | 0 | 5 | 3340 |

The target ratings were admitted under the operational source-availability
policy and exact 5+0 control. The prepared artifact is
`prepared-chesscom-matchup-v1:09b96bb06dd06ad864ef05755a6981068d8dcf31ecc42a3160c18b455c76fbae`.
Its descriptive state is `ready-with-missingness` because the declared future
opening is unknown. It emits no probability.

The matching calibration-readiness artifact is
`matchup-calibration-readiness-artifact-v1:755103782bfa36652423ad007714bac04107b35c2f32aae5382665ea5304eb54`.
It found one shared source game and verified it reciprocally across the two
independent acquisitions, but found zero rating-complete chronological
development examples and zero constructed feature rows. The result is
therefore `blocked`, as required.

The dry run created nothing. Publication created two direct mode-`0600`
artifacts; an identical rerun reused both byte-for-byte. Source SQLite bytes,
sizes, modification times, and inodes remained unchanged, and no SQLite
journal, WAL, shared-memory file, or temporary publication remained.
