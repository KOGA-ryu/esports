# Matchup calibration evidence

Matchup scoring is capability-gated by evidence, not by a label. A caller
cannot supply a calibration ID or coefficient mapping to
`MatchupScoringConfig`. The only accepted input is a complete
`FittedMatchupCalibrationArtifact` whose retained chronological development
rows deterministically reproduce every coefficient and diagnostic.

This does not make a development fit an externally validated model. Every
current fitted artifact is labeled `development_fit_unvalidated`; its claim
boundary says that calibrated matchup probabilities are unavailable and that
it is not production-forecast eligible.

## Readiness artifact

`assess_profile_pair_calibration_readiness(...)` consumes two exact
`PlayerProfileEvidenceArtifact` objects. It never accepts caller-entered game
counts. The audit binds:

- both complete profile-artifact and profile-selection identities;
- a named `matchup-readiness-audit-context-v1` scoring context;
- the exact `PlayerProfileConfig`, metric definitions, feature formula,
  source/rating/opening identities, and scoring constants;
- the source-event development window;
- a typed holdout state: `no_holdout` or `sealed_untouched` with its frozen
  dataset ID;
- exact shared-game, reciprocal-game, retrospective-rating-complete,
  actual-chronology-eligible, and constructed-row counts and identities;
- deterministic blocker codes and a conservative claim boundary.

Shared source IDs are only an overlap audit. A shared game becomes reciprocal
only when source-neutral replay facts, participants, color, result, start and
end times, engine contract, rated state, control, and opening facts agree
across opposite player perspectives. It still is not a feature row. The
acquisition-specific performance fingerprint is deliberately not compared:
it binds bundle/retrieval IDs and the tracked username, so independently
verified perspectives of the same public game legitimately differ there.

The chronology gate uses the profile observation's actual
`observed_at_utc < target event start` condition. Current post-hoc August
acquisition and derivation timestamps are not backdated into June or July.
When strictly prior profile timelines cannot be built, the artifact reports
`retrospective_profile_timeline_not_available`. The current code also reports
`reciprocal_feature_row_builder_not_implemented`: it does not silently infer
coefficient-ready feature values from overlap.

A typed `no_holdout` remains visible as
`sealed_untouched_holdout_required`. Other blockers include insufficient
reciprocal examples, incomplete pregame ratings, insufficient constructed
rows, and insufficient counts for each W/D/L outcome. Requirements are at
least 30 rows, at least 20 rows per fitted feature, and at least five examples
of each outcome by default.

The real Hikaru/Magnus corpora therefore produce a blocked readiness artifact,
not coefficients. They do not currently supply a strictly prior reciprocal
profile-feature development set with the required sample and outcome coverage.

The 2026-08-17 frozen-corpus acceptance produced readiness artifact
`matchup-calibration-readiness-artifact-v1:755103782bfa36652423ad007714bac04107b35c2f32aae5382665ea5304eb54`.
Its exact audit counted one shared source game, one reciprocal verified game,
zero retrospectively rating-complete examples, zero actual-chronology-eligible
examples, zero constructed feature rows, and zero examples in every W/D/L
outcome class. Its blockers are:

- `incomplete_pregame_ratings`;
- `insufficient_constructed_feature_rows`;
- `insufficient_draws`;
- `insufficient_reciprocal_examples`;
- `insufficient_side_a_wins`;
- `insufficient_side_b_wins`;
- `reciprocal_feature_row_builder_not_implemented`;
- `sealed_untouched_holdout_required`.

This is a successful safety result: the evidence pipeline reached the
calibration boundary and refused to turn sparse overlap into coefficients or a
match probability.

## Development fit

The synthetic/tested unlock path demonstrates the future contract without
claiming real evidence. A `MatchupCalibrationDevelopmentDataset` retains every
row, including:

- event and outcome-observation times;
- player, profile snapshot, and source profile-artifact identities;
- exact baseline W/D/L probabilities;
- an explicit value for every declared feature;
- feature evidence identities and the resolved W/D/L outcome.

Chronological row construction and live scoring share the coefficient-free
`build_matchup_feature_kernel(...)` implementation. For each declared metric,
the kernel sums exact-terminal path/phase components:

```text
opening_compatibility_weight
* min(side_a_shrinkage_weight, side_b_shrinkage_weight)
* (side_a_normalized_quality - side_b_normalized_quality)
```

The formula ID is `matchup-unscaled-metric-contribution-sum-v1`. Every metric
has a canonical evidence receipt, including an explicit zero
`no_paired_evidence` receipt. The target game's opening is never a feature
selector; it is only part of reciprocal target validation. The row's
rating-only baseline likewise comes from the shared calibration-context helper,
so the dataset builder does not reproduce either scorer formula independently.

Rows must be canonically chronological, fall inside the frozen development
window, use bound profile artifacts, contain exact nonmissing feature coverage,
meet sample and W/D/L diversity gates, and show variation for every feature.
The holdout object contains identity only. Holdout rows and outcomes are not an
input to fitting, so the algorithm cannot tune on them.

`fit_matchup_calibration(...)` uses the versioned
`bounded-coordinate-grid-log-loss-ridge-v1` algorithm. Its coefficient grid,
round limit, L2 penalty, code version, and work cap are part of artifact
identity. All metric coefficients are explicit, including a legitimately
selected zero; there is no omitted metric, implicit zero, or fallback scale.
The constructor and loader replay the fit and reject changed coefficients,
diagnostics, dataset summaries, or identities.

Diagnostics bind development row/outcome counts, baseline and fitted mean log
loss, baseline and fitted mean multiclass Brier score, regularized objective,
rounds completed, and candidate evaluations. They are development diagnostics,
not holdout performance.

## Serialization and publication

Both artifact families use semantic SHA-256 identity over complete canonical
content. Renderers emit bounded canonical UTF-8 JSON with exactly one trailing
line feed. Loaders reject duplicate keys, nonfinite JSON numbers, nesting over
32 levels, unknown schemas, changed IDs or derived summaries, and noncanonical
bytes.

`write_matchup_calibration_readiness_artifact(...)` publishes readiness bytes
only to an absolute canonical path under direct non-symlink directories. It
uses a mode-0600 fsynced temporary file, exclusive hard-link publication,
directory fsync, bounded no-follow reads, file/path identity rebinding, exact
reuse, and no overwrite. Existing wrong-mode or conflicting files fail closed
without mutation. The typed result records created/reused status, path,
artifact ID, SHA-256, and byte count.

The readiness writer does not modify either source SQLite store, run an engine,
use the network, fit a model, or consume holdout results.
