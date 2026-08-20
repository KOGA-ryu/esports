# Chronological matchup training rows

`probability_lab.matchup_training` is the source-validated bridge between
frozen player-profile evidence and calibration development rows. It emits one
canonical row for one reciprocal historical game only when both players'
pregame state can be reconstructed without reading that game's result, moves,
opening, ratings, or derived metrics as features.

This is still a research boundary. It does not fit coefficients, consume a
holdout, invoke the matchup scorer, or make a calibrated probability
available.

## Public workflow

```python
window = MatchupTrainingWindow(
    start_utc=development_start,
    end_utc=development_end,
    purpose=MatchupDatasetPurpose.DEVELOPMENT,
)
policy = MatchupTrainingPolicy(
    chronology_mode=MatchupChronologyMode.RETROSPECTIVE_RESEARCH,
    window=window,
    rating_scope=exact_chesscom_scope,
)
dataset = build_chronological_matchup_dataset(
    profile_artifacts,
    profile_config=profile_config,
    features=feature_definitions,
    context=calibration_context,
    policy=policy,
)
```

The policy binds one exact rating authority, pool, competition context,
environment, normalized-control policy, and normalized-control identity. The
profile config and calibration context must bind those same identities. A
single dataset cannot mix controls or chronology modes.

The typed `dataset.readiness` is only construction readiness. Its status is
`blocked` or `rows_constructed`; it records candidate, admitted, blocked, and
W/D/L counts plus exact candidate blocker codes. It does not replace the
separate calibration sample-size, feature-variation, outcome-diversity, and
sealed-holdout gates.

## Two non-interchangeable clocks

`RETROSPECTIVE_RESEARCH` admits a prior profile observation at its source game
end and uses the retrospective reconstructed rating timeline. This answers a
historical research question: what could be reconstructed from the frozen
archive if each completed game were made available at game end? Engine and
classification work may actually have happened later, so this mode can never
support a claim about what the running pipeline possessed at the time.

`OPERATIONAL_REPLAY` keeps each profile observation's actual
`observed_at_utc` and uses operational source availability for ratings. A
post-hoc corpus acquired or derived after its historical games therefore
correctly produces no earlier operational history.

Both modes use strict inequality. Every feature observation and selected
rating must be available strictly before the target start. A target beginning
at the same instant as another fact cannot use that fact. Target starts are in
the half-open window `[start, end)`, and the resolved label must also be
available strictly before the window end.

## Reciprocal event admission

Version 1 requires one exact `PlayerProfileEvidenceArtifact` per tracked
subject. A game becomes a candidate only when the artifacts for both actual
participants contain it. The builder reconciles source-neutral facts:

- source game and canonical event identities;
- engine configuration, start and end time, participants, colors, and rated
  state;
- reciprocal outcome, exact online context and control, and opening evidence;
- the two source-game rating facts and scopes.

Independent acquisitions may legitimately have different bundle IDs,
retrieval timestamps, source fingerprints, run IDs, or replay entry IDs. Those
acquisition-specific identities are retained on both sides rather than
declared equal. A source-neutral contradiction fails the whole build; it is not
downgraded to a missing row. One source game can produce at most one row.

White is always side A and Black is always side B. This canonical orientation
prevents the two reciprocal perspectives from becoming duplicate examples and
makes the W/D/L label unambiguous.

## Pregame snapshots and ratings

For each source artifact, the builder creates a policy-specific observation
view. The receipt binds the original observation and profile-lineage IDs, its
actual and admitted timestamps, both walk-forward rating-resolution IDs, and
the derived viewed-observation ID. Historical rating evidence is attached only
when it matches the profile config's exact authority, pool, policy-specific
rating context, and observation control; legitimate gaps remain missing.

The candidate target is then built twice, with reciprocal colors and ratings.
Each player's target rating comes from that player's own exact artifact and
must be an unambiguous, exact-scope, strictly prior selection. Both target
objects use:

```text
opening status: missing
reason: pregame-opening-unavailable
```

The target game's observed opening is label-time information and never enters
the pregame target. `compile_player_profile` also partitions the target event
itself as same-event evidence, so its outcome and engine-derived metrics cannot
enter either snapshot.

## One shared coefficient-free feature kernel

Training and live scoring call the same kernel in
`probability_lab.matchup_features`. There is no second training-only formula.
For metric `m`, the unscaled feature is:

```text
x_m = sum over exact shared historical opening paths and metric phases of
      opening_compatibility_weight
    * min(side_a_shrinkage_weight, side_b_shrinkage_weight)
    * (side_a_normalized_quality - side_b_normalized_quality)
```

Normalized quality uses the metric's exact lower and upper bounds and reverses
lower-is-better metrics. Opening compatibility uses the scorer's fixed
smoothed historical-frequency overlap and reliability formula. The target
opening is never consulted when selecting paths.

The kernel emits an explicit receipt for every declared non-`score` feature.
No paired evidence is represented by numeric zero plus
`no_paired_evidence`; it is not mislabeled as an observed neutral effect. Row
identity binds the kernel, per-feature receipts and components, opening audits,
both snapshot IDs, and the exact feature values. Coefficients are applied only
later by the fitter/scorer.

The rating-only W/D/L baseline is also computed by the shared calibration
helper used by scoring. The target game supplies only the later W/D/L label and
its label-availability time.

## Windows and holdout claims

Build development and holdout partitions separately with frozen time windows.
A holdout dataset ID can be committed to the development fit through
`MatchupCalibrationHoldout`, while holdout rows and outcomes remain absent from
the fitter input. An ID is a deterministic commitment, not cryptographic proof
that no person inspected the holdout.

Later holdout targets may use facts from earlier holdout games when those facts
were strictly available. That is a rolling, prequential evaluation. It must not
be described as a fixed-profile batch evaluation.

`to_calibration_development_dataset(...)` is available only for a development
partition. Before conversion it deterministically rebuilds the chronological
dataset from its retained exact profile artifacts. It also applies a deliberate
complete-case version-1 policy: every declared feature on every admitted row
must have paired observed evidence. A numeric zero carrying
`no_paired_evidence` is never converted into an observed-neutral training
value. The existing calibration DTO then enforces minimum rows, W/D/L
diversity, and feature variation before fitting.

Complete-case inclusion is a conservative policy for this first bridge, not a
universal statistical rule. A later missing-data design may retain
observability masks and coverage features, but that policy must be frozen
before outcomes are inspected. Likewise, fitting must remain disabled until
the downstream calibration dataset retains the source chronological dataset
identity and per-feature observability receipts; compact coefficient rows by
themselves are not independent proof that this source-replay gate ran.

## Bounds, serialization, and publication

Hard caps are 64 source artifacts, 10,000 reciprocal candidates/rows, 32
features, 320,000 feature cells, five million construction work units, and a
64 MiB compact artifact. The builder preflights profile compilation work and
checks cumulative kernel and lineage work. Collections are canonical tuples;
duplicate subjects, events, rows, or semantic IDs fail closed.

The compact JSON receipt is not a portable trust-on-read copy of the large
profile artifacts. Validation requires the exact source artifacts, profile
config, features, context, policy, and bounds, rebuilds every row, and compares
canonical bytes:

```python
raw = render_chronological_matchup_dataset_bytes(dataset)
validated = validate_chronological_matchup_dataset_bytes(
    raw,
    source_profile_artifacts=profile_artifacts,
    profile_config=profile_config,
    features=feature_definitions,
    context=calibration_context,
    policy=policy,
)
```

`write_chronological_matchup_dataset(path, dataset)` accepts only an absolute
canonical path under direct directories. It creates a mode-`0600`, fsynced
staging inode, publishes without overwrite, fsyncs the directory, verifies the
published inode and bytes through pinned directory descriptors, and removes a
new destination if a parent/path rebind or staging mutation is detected. An
existing mode-`0600` file is reused only when its bytes are exact. The result
records `created` or `reused`, path, dataset ID, SHA-256, and byte count.

Content addressing detects changes relative to known inputs. It does not
authenticate Chess.com, identify a handle as a person, prove a holdout was
untouched, or make a development fit production-eligible.
