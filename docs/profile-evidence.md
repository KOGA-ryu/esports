# Player profile evidence artifact

`probability_lab.profile_evidence` composes the verified chess profile adapter
and leakage-safe pregame rating adapter into one immutable, content-addressed
artifact. It is an evidence-preparation boundary. It does not publish a fitted
profile, a calibrated matchup probability, or a tournament forecast.

## Public API

```python
from probability_lab.profile_evidence import (
    build_player_profile_evidence,
    render_player_profile_evidence_bytes,
)

artifact = build_player_profile_evidence(
    database_path,
    selection=selection,
    opening_book=opening_book,
    profile_bounds=profile_bounds,
    rating_bounds=rating_bounds,  # optional
)

artifact.artifact_id
artifact.verified_game_count
artifact.included_game_count
artifact.excluded_game_count
payload = artifact.to_mapping()
publication = render_player_profile_evidence_bytes(artifact)
```

The builder is read-only. It uses the existing query-only readers, never runs
Stockfish, never repairs or migrates the store, and has no output path. A
caller that chooses to publish `to_mapping()` is responsible for safe file
publication and strict reload validation.

## Exact composition sequence

1. `read_player_profile_observations` fully verifies the selected performance,
   move, classification, vocabulary, and opening-corpus lineage.
2. Only after whole-selection verification, the adapter records one explicit
   rated-status include/exclude decision per game.
3. The artifact builder strictly re-reads the exact pinned performance run IDs
   and binds every game snapshot digest, fingerprint, run ID, engine ID,
   profile-lineage ID, and partition-entry ID.
4. Excluded games remain in `performance_replay`, `verified_lineage`, and the
   rated partition. They do not enter the profile observations or rating
   corpus.
5. Each included game emits exactly two postgame rating facts, one for each
   participant. `rating_observation_batch.source_game_ids` must equal the
   partition's `included_game_ids` exactly.
6. Every included game has exactly two compact walk-forward rating targets
   under each availability policy.

There is no fallback from exact time class, time control, rules, rated status,
source authority, competition context, or environment. Legitimate gaps remain
typed missing results.

## Separate rating claims

The artifact always retains both policies. They are not interchangeable.

| Policy | Earliest admitted availability | Permitted claim |
| --- | --- | --- |
| retrospective reconstructed | source game end | Historical walk-forward reconstruction only |
| operational source | source game end and both exact source retrievals | What this pipeline could actually possess before the target |

Every selected compact resolution retains its policy, target, audit, rating
evidence, complete source observation, admitted availability, and lineage ID.
The rating evidence identity and rating context identity also include the
policy, so equal numeric values under the two policies are still distinct
evidence.

The target game's own postgame rating cannot enter its pregame result. A source
game must end strictly before the target, and policy availability must also be
strictly before the target.

## Artifact mapping and identity

`PlayerProfileEvidenceArtifact.to_mapping()` contains:

- `artifact_id` and contract version;
- verified, included, and excluded game counts;
- exact replay entries and complete profile verification lineage;
- complete rated partition and admitted profile observations;
- exact postgame rating facts and their semantic IDs;
- retrospective and operational compact walk-forward batches, including full
  selected lineages and explicit missing reasons;
- indexed-work counts and the fixed serialization limit; and
- an explicit claim boundary.

`artifact_id` is the semantic hash of every field except the ID itself.
Ordering is canonical at every collection boundary. Repeating an exact build
against unchanged evidence produces an equal object, mapping, and artifact ID.

The publication is limited to 256 MiB, measured over the complete canonical
UTF-8 `to_mapping()` JSON including `artifact_id` and exactly one trailing LF.
The public builder enforces this complete publication bound before returning;
`render_player_profile_evidence_bytes` returns those exact bounded bytes.
Profile, replay, rating-observation, target, and indexed-work bounds are also
checked before or while allocating their respective collections. The compact
walk-forward resolver uses indexed bounded work; it does not materialize a
target-by-candidate decision matrix. A publication layer should apply a lower
operational size limit if its storage format requires one, or use a separately
versioned streaming/JSONL format rather than truncating this mapping.

## Claim boundary

This artifact is scoped to Chess.com online chess evidence. It deliberately
sets the following claims to false:

- calibrated matchup probability available;
- over-the-board context supported; and
- tournament context supported.

It does not identify a Chess.com handle as a human/FIDE identity, establish a
scheduled game, infer a target color or control, fit coefficients, or create a
placeholder calibration ID. Those require separate source-scoped evidence and
later versioned contracts.
