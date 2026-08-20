# Outcome-blind candidate expansion planning

The candidate expansion planner is a planning-only boundary over a freshly
source-replayed `GameCandidateInventory`. It ranks exact Chess.com player-month
units that could broaden reciprocal acquisition coverage without collecting a
source, running an engine, changing a database, constructing training rows,
fitting coefficients, consuming a holdout, or scoring a matchup.

## Outcome-blind decision boundary

The ranker receives a narrow neutral projection containing only stable game
membership, event start/end, canonical participants and colors, rated/rules,
time class/control, normalized control, event month, and current acquisition
ownership. It cannot access result, W/D/L, postgame rating values, player or
opponent outcomes, feature values, engine scores, moves, openings, or any future
label. Synthetic acceptance rebuilds two valid inventories with permuted
outcomes and move-derived features and requires the same decision plan ID,
order, and selection.

The source inventory ID necessarily changes when source content changes. The
contract therefore separates two identities:

- `plan_id` is the outcome-blind decision identity.
- `artifact_id` binds the complete source-inventory receipt, detailed evidence
  lineages, policy, post-selection audits, and canonical bytes.

Every public plan ID, artifact ID, mapping, render, byte validator, and cohort
result performs complete retained-inventory replay and exact plan rebuilding.
Raw nested DTO construction cannot emit a validated plan claim.

## Frozen policy

The default `chess-candidate-expansion-policy-v1` freezes:

- objective `known-overlap-opportunity-then-diversity-v1`;
- rated chess targets in bullet, blitz, and rapid;
- one prior calendar-month lookback;
- minimum one retained stable-game overlap opportunity for selection;
- at most 14 selected units and 256 ranked units;
- split-readiness thresholds of 200 candidates, 32 players, 40 pairs,
  player game share at most 0.5, and pair share at most 0.1.

These values are content-addressed policy choices, not CLI flags. An optional
strict policy JSON can replace the default. Threshold satisfaction means only
that expansion planning has actionable units; it never proves effective sample
size, independence, split validity, or model validity.

## Ranking and gains

Ranking is deterministic greedy lexicographic ordering. Observed overlap months
come before planning-only lookbacks. At each step it compares marginal known
overlap opportunities, marginal players and pairs, exact-rational
counterfactual pair/player HHI and largest shares, neutral same-control/same-
color history gaps, distinct control/color scopes, earliest target time, then
canonical player ID and month.

A retained stable game establishes a known reciprocal-overlap opportunity for
the participant's observed month. It does not establish that a future exact
counterpart bundle will still contain that game. Actual
`coverage_known_after_selected` therefore remains equal to current coverage;
the separate `known_overlap_counterfactual_after_selected` receipt is
conditional on later exact-bundle confirmation. Each unit retains the exact
`source_game_id`, side evidence ID, and every acquisition lineage ID that
justifies the opportunity. The planner guarantees no new game, rating repair,
history repair, feature repair, eligibility change, or model benefit. Archive
existence and all yield remain `unknown-not-estimated`. Historical operational
eligibility is post-hoc and is explicitly impossible to repair.

Current frozen player-months are reconstructed from exact retained acquisition
owners and event months and are excluded. Every exact selected bundle and
lineage remains in the audit. If multiple exact bundles occur for one
player-month, all remain visible and no correction/revision preference is
invented. Proposed units require a later exact bundle selection.

## Chronology and source-resolution handoff

An observed target-month unit is justified only as reciprocal coverage; it is
not called pregame evidence. A lookback month is proposed only for a later
target with a neutral history gap, and only when the end of the requested
month is strictly earlier than target start. Equality and future evidence are
excluded. Yield within that month remains unknown.

The plan is not itself a `CohortSourceIntent`: it lacks operator-bound store
locators and exact bundle IDs by design. A later reviewed step may translate
selected units into `CohortSourcePlayerIntent` entries after those values are
bound. The planner never invokes cohort resolution or automation.

## Split-readiness audit

The separate audit reports current retrospective-candidate count, chronology,
controls, players, pairs, and exact-rational concentration. It always keeps
`fit_unlock=false`, does not estimate effective N, and exposes blockers such as:

- `dependence_policy_not_frozen`;
- `sealed_holdout_partition_not_bound`;
- `effective_sample_size_not_estimated`;
- `operational_evidence_unavailable`;
- `expansion_yield_unverified`;
- `exact_bundle_selection_not_bound`;
- `outcome_balance_unassessed`;
- `target_feature_observability_unassessed`;
- `exact_rating_history_replay_after_expansion_pending`;
- `source_completeness_conflict_pending`;
- any frozen threshold shortfall.

No development or holdout rows are created. A plain identifier is not enough to
bind either a dependence policy or a sealed holdout: both blockers remain until
a future typed, replayable receipt exists. Holdout consumption is therefore
reported as unverifiable rather than as a proven sealed-partition exclusion.

## CLI and publication

Dry run is the default:

```sh
python -m probability_lab plan-chess-candidate-expansion \
  --manifest /absolute/path/to/analysis-manifest.json
```

An optional direct mode-0600 policy file is supplied with `--policy ABS`.
Policy loading pins every parent component and revalidates the final pathname.
Explicit `--write` may
publish only the canonical plan under the manifest output directory. The writer
uses direct mode 0600, parent pinning, no-overwrite hard-link publication,
exact-byte reuse, fsync, and ownership-guarded cleanup. The public file receipt
contains only path, SHA-256, byte count, and `not-requested` or
`verified-present`; it makes no plan or source claim. Only the replayed cohort
result binds those bytes to the canonical plan.
