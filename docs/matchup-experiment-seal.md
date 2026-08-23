# Prospective matchup experiment seal

`chess-prospective-matchup-seal-v1` freezes the policy for a later online
Chess.com matchup experiment. It is a planning artifact, not a fitted model,
forecast, holdout dataset, or proof that a holdout was untouched.

The seal contains four independently content-addressed policies:

- `ChessMatchupEstimandPolicy` fixes the exact Chess.com player IDs, rated
  standard-chess control, White/Draw/Black orientation, and half-open
  development/evaluation windows. Version 1 deliberately permits exactly one
  full UTC calendar month of development immediately followed by exactly one
  full UTC calendar month of evaluation.
- `MatchupAcquisitionSchedulePolicy` fixes exact player-month retrieval intents
  and times. Each player requires a pre-evaluation evidence snapshot and a
  post-window capture for that exact evaluation month. A development snapshot
  from another month does not satisfy coverage. Missed retrievals cannot be backdated,
  and any correction requires an explicit bundle selection through the existing
  source resolver.
- `MatchupFeaturePolicy` fixes the Davidson-Elo rating baseline, the one bounded
  ridge-regularized enrichment family, feature vocabulary, three-penalty search
  cap, missingness behavior, and separate source-only rating versus
  complete-derived history clocks.
- `MatchupDependenceEvaluationPolicy` fixes the primary paired multiclass
  log-loss comparison, dyadic cluster method, UTC-day bootstrap sensitivities,
  influence checks, and structural planning thresholds.

No outcome, W/D/L count, target feature value, engine score, training row,
coefficient, probability, or matchup score can enter the schema. Prior-game
features may later be constructed only when their policy-specific operational
availability is strictly earlier than the target start; equality is excluded.

## Claim boundary

A SHA-256/content ID proves the exact local bytes. It does **not** prove when a
human chose them, that the choice was outcome-blind, or that future evaluation
evidence was inaccessible. Consequently every v1 seal reports
`planning-only` and retains these blockers, among others:

- `external_timestamp_attestation_not_bound`
- `evaluation_evidence_access_controls_not_independently_verified`
- `outcome_blind_policy_choice_not_externally_attested`
- `effective_sample_size_not_estimated`
- `power_simulation_receipt_not_bound`
- `sealed_holdout_partition_not_bound`

The retained inventory and partition IDs are caller-asserted references at this
source-free boundary. They are not relabeled as source-authenticated. A later
authenticated wrapper may replay those inputs and bind an external timestamp;
it must not weaken or rewrite this seal.

The declared thresholds—32 players, 40 unordered pairs, 8 event days, a 50%
largest-player share cap, a 10% largest-pair share cap, 80% feature
availability, alpha 0.05, power 0.80, and a 0.01 nats/game minimum meaningful
improvement—are governance choices. Satisfying them is planning readiness, not
proof of effective sample size, independence, calibration, or predictive edge.

## Typed construction

Library callers construct the four strict policy DTOs, canonicalize exact
player IDs and acquisition units with the provided helpers, and then create a
`ProspectiveMatchupExperimentSeal`. Construction requires a declared UTC time
strictly before evaluation begins. The renderer emits canonical JSON plus one
LF; the strict loader accepts only a direct, single-link, mode-0600 file and
replays every derived policy ID.

This layer uses Chess.com handle IDs only. It never infers a real-person or
FIDE identity from a handle. A future FIDE experiment needs a separate,
source-proven identity/crosswalk contract and a new estimand policy rather than
silently widening this one.

## CLI

Given a reviewed canonical mode-0600 seal spec:

```sh
python -m probability_lab seal-chess-matchup-experiment-v1 \
  --spec /absolute/private/prospective-matchup-seal.json \
  --output-directory /absolute/private/seals
```

Dry run is the default and creates nothing. It reports the derived filename,
byte count, hash, seal ID, policies, and honest blockers without exposing an
absolute local path. Add `--write` only to create or exactly reuse that one
content-addressed mode-0600 seal. The writer never overwrites conflicting
bytes and does not claim whether the current invocation created or reused the
file.

The command performs no network request, Chess.com acquisition, Stockfish
work, SQLite write, training-row conversion, fit, score, or holdout access.
