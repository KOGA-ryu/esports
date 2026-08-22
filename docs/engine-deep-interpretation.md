# Outcome-blind deep decision interpretation

`probability_lab.engine_deep_interpretation` is the pure interpretation
boundary after selective deep execution. It consumes one completely replayed
`EngineDeepEvidenceSet`; it starts no engine, opens no database, reads no game
result, and writes no artifact.

## What is compared

Each selected transition must retain exactly two planned requests with the
same transition, root FEN/node, shallow observation, played move, episode
lineage, and search policy:

- the unrestricted, ranked `root_multipv_alternatives` result; and
- the one-line `root_played_move` result constrained by UCI `searchmoves`.

The interpreter preserves the complete legal line catalog and references its
ranked alternative and played observations from each decision assessment.
Every selected episode becomes one game occurrence. A shared transition may
therefore have one engine measurement and several game occurrences; those
occurrences are not reported as independent measurements.

## Frozen interpretation policy

`EngineDeepInterpretationPolicy` content-addresses the full move-vocabulary
threshold payload, not only its ID. The v1 duplicate-line stability rule is
deliberately strict: when the played move also appears in MultiPV, its score
kind, centipawn/mate value, and WDL must exactly equal the separately
constrained result. A disagreement is `ambiguous_engine_instability`; no loss
or severity is published. A played line that evaluates above unrestricted
rank one also remains an ambiguity, and its signed WDL delta is retained
rather than clamped to zero.

Non-mate severity uses mover-perspective WDL expectation only:

```text
expectation = (2 * wins + draws) * 500
signed delta = unrestricted rank-one expectation - played expectation
```

A nonnegative, stable delta reuses the frozen inaccuracy, mistake, and severe
thresholds. Centipawn loss is supplementary and exists only when both lines
are centipawn lines and the pair is stable. It never substitutes for WDL.

Mate scores are not converted to centipawns. They remain mover-relative,
categorical facts: retained mate at equal/slower distance, a missed forced
mate, a move allowing mate against the mover, a mate reversal, or an
engine-instability case where the played line appears better than rank one.

## Coverage and claim boundary

Coverage buckets are mutually exclusive and exhaustive across planned deep
transitions: incomplete, ambiguous, rank-one match, below threshold,
confirmed missed opportunity, confirmed severe error, or categorical mate
comparison. Occurrence count is reported separately.

The public mapping explicitly states:

- coverage applies only to outcome-blind candidates selected by the shallow
  and episode policies, not every move in a game;
- an absent assessment does not mean a move was accurate;
- the engine claim is limited to the recorded contract and is not objective
  chess truth;
- engine origin is not independently authenticated and no store presence is
  claimed;
- no outcome, persistence, puzzle readiness, fitting, or scoring is involved.

Public IDs, mappings, line resolution, rendering, and byte validation replay
the retained deep evidence and its complete episode plan. Forged DTOs,
noncanonical bytes, illegal retained PVs, mismatched lineages, oversized JSON,
and resume-batch forgery fail closed.

## Presentation remains separate

This module does not attach players, SAN, clock values, opening names, result,
or termination. A future selective Game Analysis Report v2 must join those
facts only after outcome-blind interpretation and must independently replay
the exact source game at each occurrence. It must label unselected moves as
`not_selected_for_deep_assessment`, never `no_error`, and must not coerce this
selective evidence into the complete-position `MoveGameEvidence` used by
Game Analysis Report v1.
