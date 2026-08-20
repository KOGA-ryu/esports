# Strict pregame Chess.com ratings

`probability_lab.pregame_ratings` converts the postgame rating fields already
present in strict reconstructed `ValidatedPerformanceGame` or
`PerformanceGameAnalysis` objects into leakage-safe `RatingEvidence`. It is a
pure in-memory adapter: it does not read or write a database, fetch a source,
run Stockfish, fill a missing rating, fit a model, or expose a CLI.

## The two clocks

Chess.com archive fields are `white_rating_postgame_observed` and
`black_rating_postgame_observed`. A target game's own values are never its
pregame ratings. Each extracted `PostgameRatingObservation` records two
different availability timestamps:

- `retrospective_available_at_utc` is the source game's end. It supports an
  honest historical reconstruction of the rating sequence.
- `operational_available_at_utc` is the maximum of game end, exact JSON
  retrieval, and exact PGN retrieval. It supports a claim that this pipeline
  actually possessed the source evidence before a target.

The resolver uses strict inequality. The relevant availability timestamp and
the rating observation's game end must both be earlier than the target start.
Equality is excluded. The target `source_game_id` is excluded separately, so
changing a target timestamp cannot admit its own rating.

Use the policies explicitly:

```python
RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED
RatingAvailabilityPolicy.OPERATIONAL_SOURCE
```

Retrospective evidence must not be described as a live forecast input. The
emitted `RatingEvidence` protects this boundary even when separated from its
lineage: its `evidence_id`, `as_of_utc`, `competition_context_id`, and explicit
normalized-control identities bind the selected availability policy, admitted
timestamp, and exact control. An operational and a retrospective selection
therefore cannot satisfy the same exact `PlayerProfileConfig.rating_context_id`,
and a rating selected for one exact control cannot be attached to another
profile observation or target.

## Exact compatibility

A prior observation is eligible only when all of these match the target:

- casefolded subject player;
- Chess.com postgame-rating source authority;
- exact Chess.com rating pool, derived from `time_class`;
- exact online competition context, including rules and rated status;
- environment (`online`, never OTB);
- normalized-control policy; and
- exact normalized control, derived from both `time_class` and `time_control`.

No rapid rating falls back into a blitz target. Two blitz controls such as
`300` and `180+2` are also different. Online Chess.com evidence cannot enter an
OTB context. Unrated and rated contexts do not mix.

The public identity helpers are:

```python
CHESSCOM_RATING_SOURCE_AUTHORITY_ID
chesscom_rating_pool_id(time_class)
chesscom_rating_competition_context_id(rules=..., rated=...)
chesscom_normalized_control_id(time_class=..., time_control=...)
chesscom_rating_scope(game)
pregame_rating_context_id(scope, availability_policy)
```

The last value is the exact `rating_context_id` expected by a matching
`PlayerProfileConfig`.

## Public workflow

Build a bounded batch from already reconstructed games:

```python
bounds = PregameRatingBounds(
    max_games=2_000,
    max_observations=4_000,
    max_targets=4_000,
    max_candidate_checks=12_000,
)
rating_batch = build_postgame_rating_observations(
    admitted_games,
    bounds=bounds,
)
```

`RatingObservationBatch` contains two reciprocal observations per game and
exposes `batch_id`, `source_game_ids`, and a complete `to_mapping()`. When a
separate rated-game partition owns admission, the composing artifact must
assert exact set equality between that partition's included game IDs and
`rating_batch.source_game_ids`, then retain both identities. This adapter does
not accept an unverified partition ID and pretend it checked the relationship.

For one target, use the exhaustive audit path:

```python
target = pregame_rating_target(game, subject_player_id="player-name")
resolution = resolve_pregame_rating(
    rating_batch,
    target,
    availability_policy=RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED,
)
```

`PregameRatingResolution` contains a typed `RatingEvidence` and
`RatingEvidenceLineage`, or no evidence plus one `RatingMissingReason`. Its
canonical `RatingCandidateDecision` tuple accounts for every batch
observation. `resolve_game_pregame_ratings(...)` returns an exhaustive
white/black pair for one target game.

For a complete history, use the compact indexed path:

```python
walk_forward = resolve_walk_forward_pregame_ratings(
    admitted_games,
    availability_policy=RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED,
    bounds=bounds,
)
```

It returns a `WalkForwardRatingBatch` with one
`CompactPregameRatingResolution` per participant per game. Exact scope groups
are sorted and swept once in availability order. Selection is O(n log n), and
the artifact remains O(n): each target records partition counts, a chained
eligible-state digest, and selected source lineage instead of materializing
every rejected target/candidate pair. `indexed_work` is checked before the
sweep against `max_candidate_checks`. The batch also retains its immutable
`RatingObservationBatch` and deterministically rebuilds every target, compact
audit, missing reason, and selected latest-prior lineage during validation.
Replacing a selected lineage with an older compatible observation, or merely
relabeling a missing reason, therefore cannot produce a valid walk-forward
batch.

## Selection and missingness

Among exact-compatible available candidates, the selected rating comes from
the game with the latest end time. Older compatible candidates remain visible
in the exhaustive audit. Two distinct compatible source games at the same
latest end time are not ordered by an arbitrary ID; selection closes with
`ambiguous-latest-prior-observation`.

Other typed missing reasons distinguish:

- no observation for the subject;
- no observation in the exact scope;
- no strictly prior compatible observation; and
- a prior compatible observation that was not operationally available.

Numeric zero, an internal Elo prior, another time class, a later acquisition,
or a target game's postgame value is never substituted.

## Identity and bounds

Observation, batch, target, rating fact, policy-specific rating evidence,
lineage, exhaustive resolution, compact audit, compact resolution, per-game
pair, and walk-forward batch all have deterministic semantic IDs. The
walk-forward mapping refers to the content-addressed source batch rather than
duplicating all source observations; the typed batch retains that source
object and replays it before accepting the compact graph. Their public DTOs
expose deterministic `to_mapping()` representations suitable for a containing
profile artifact.

Caller limits are capped at 6,400 games, 12,800 observations, 12,800 targets,
and 20,000,000 indexed work units. Iterables are consumed only up to the
selected game bound. Duplicate source games, observation collisions,
non-canonical DTO order, incompatible reciprocal pairs, unsafe identifiers,
and invalid UTC chronology fail closed.

The adapter deliberately does not infer tournament/FIDE ratings. Adding OTB
evidence requires a separate authority, pool, context, acquisition lineage,
and validation contract rather than relabeling Chess.com values.
