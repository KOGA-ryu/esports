# Exact Chess.com matchup preparation

This lane prepares evidence for one two-player Chess.com target. It does not
produce a forecast. A prepared artifact contains two chronological profile
receipts, two policy-specific pregame-rating resolutions, and explicit
missingness. It never constructs a matchup scoring config, accepts a
calibration ID, or emits W/D/L probabilities.

## Target-event evidence

`ChessComTargetEventArtifact` pins:

- one UTC start strictly after the declaration or schedule retrieval;
- distinct casefolded white and black Chess.com usernames;
- the fixed `chesscom` / `online` / `chess` context;
- rated status, exact Chess.com time class and raw time control;
- the derived rating authority, pool, competition context, normalized-control
  policy, and normalized-control identity;
- the profile adapter's exact source and competition identities; and
- one shared `OpeningEvidence` value with exact vocabulary, corpus, classifier,
  status, and path or missing reason.

The provenance is an exact tagged union:

```json
{
  "kind": "declared-scenario",
  "declaration_id": "scenario:example-v1",
  "declared_at_utc": "2026-01-01T00:00:00Z"
}
```

The reserved future shape is:

```json
{
  "kind": "source-observed-scheduled-event",
  "source_authority_id": "schedule-source:example-v1",
  "source_record_id": "schedule-record:example-v1",
  "source_payload_sha256": "<lowercase SHA-256>",
  "source_retrieved_at_utc": "2026-01-01T00:00:00Z"
}
```

A declaration is never serialized as schedule evidence. Version 1 rejects the
reserved source-observed shape even when its fields and hash are internally
consistent: no verified schedule-source adapter exists yet, so caller-supplied
authority, record, hash, and retrieval fields are not evidence. A declared
scenario may explicitly declare an opening, but that remains part of the
hypothetical scenario.

The complete target mapping has exactly these top-level keys:

```text
artifact_id
claim_boundary
contract_version
event
event_id
provenance
```

`parse_chesscom_target_event(...)` reconstructs all derived contexts and both
semantic IDs. `render_chesscom_target_event(...)` emits bounded canonical UTF-8
JSON plus one LF. `load_chesscom_target_event(...)` accepts only an absolute,
direct, stable, mode-`0600` regular file and requires exact canonical bytes.
Duplicate keys, non-finite JSON, unknown fields, forged contexts, a rebound
pathname, and noncanonical bytes fail closed.

## Pure preparation

```python
prepared = prepare_player_matchup(
    white_profile_evidence,
    black_profile_evidence,
    target_event=target,
    availability_policy=RatingAvailabilityPolicy.OPERATIONAL_SOURCE,
)
```

Both inputs must be internally valid `PlayerProfileEvidenceArtifact` objects.
Their tracked subjects must equal the target's white and black usernames, their
rated partitions must equal the target status, and they must share one exact
metric and opening vocabulary. Cross-color substitution and inconsistent typed
graphs fail closed. This pure function does **not** authenticate where a
caller-created profile artifact came from: content addressing detects changes
relative to a known ID, but it is not a signature and does not prove source
origin.

For each side, preparation:

1. builds one future `PregameRatingTarget` with the target's exact rating scope;
2. resolves the latest strictly prior compatible rating from that player's own
   exact rating-observation batch under the selected operational or
   retrospective availability policy;
3. constructs reciprocal `PlayerProfileTarget` values with opposite colors and
   swapped typed target ratings; and
4. compiles one `PlayerProfileSnapshot` from the artifact's exact observations.

Historical observations keep their rating fields absent. The profile config
has one exact target rating pool/context, while a corpus may contain multiple
controls and pools. Retrofitting mixed-control historical ratings would violate
that binding. The target resolutions are retained separately and completely;
historical score and engine-derived profile metrics still compile normally,
while historical `rating_residual` remains explicitly missing.

## Prepared receipt and readiness

`PreparedMatchup.to_mapping()` contains:

- the complete target artifact and its IDs;
- the availability policy and complete derived `PlayerProfileConfig`;
- for each color, the source profile artifact/batch/partition IDs, complete
  target rating resolution and lineage, and a compact profile snapshot receipt;
- exact snapshot IDs, eligible observation IDs and counts, exclusion counts,
  comparable-context counts, and estimate/opening-frequency digests; and
- aggregate descriptive readiness, rating status, missing reasons, and scoring
  blockers.

`rating_status` is `complete`, `partial`, or `missing`. Descriptive status is
`ready` or `ready-with-missingness`. Missing reasons identify the exact side and
include absent ratings, no strictly prior profile history, no exact
control/color history, and a nonclassified target opening.

`calibrated_scoring_status` is always `blocked`, and
`fitted-frozen-calibration-artifact-required-v1` is always present. If a target
rating is missing, its side-specific rating blocker is also present. The claim
boundary records that no calibration artifact was supplied, no matchup scorer
was invoked, no probability is available, and no source database was written.

Public construction and `dataclasses.replace` rebuild both rating resolutions,
both snapshots, readiness, and every compact receipt from the supplied typed
inputs. Inconsistent nested state is rejected before its artifact ID can be
used. A caller can still construct a different, internally consistent profile
graph with a different content ID; the low-level preparation API does not call
the source stores to authenticate that graph.

## Rendering, reuse, and publication

`render_prepared_matchup(...)` revalidates the complete graph before emitting
bounded canonical JSON plus one LF.

The compact receipt is not a standalone trust-on-read serialization of the two
large profile corpora. Safe reuse requires both original typed profile
artifacts and the exact target:

```python
validated = validate_prepared_matchup_bytes(
    raw,
    white_evidence=white_profile_evidence,
    black_evidence=black_profile_evidence,
    target_event=target,
    availability_policy=policy,
)
```

This reconstructs the entire prepared result and requires byte equality. A
generic prepared-receipt loader is intentionally absent.

`write_prepared_matchup(absolute_path, prepared)` uses a mode-`0600`, fsynced
temporary file and exclusive atomic publication after checking every parent is
a direct directory. It never overwrites. An existing direct mode-`0600` file is
reused only when its bytes exactly equal the reconstructed artifact; otherwise
publication fails. The result status is `created` or `reused` and includes the
artifact ID, SHA-256, byte count, and absolute path.

The source-trusted production boundary is the frozen-cohort command. It loads a
direct canonical cohort manifest, rebuilds each profile from the exact pinned
stores, and accepts existing output only after repeating that reconstruction.
Its result explicitly records `profiles_rebuilt_from_frozen_manifest=true`.
The generic prepared file remains a compact receipt, not portable proof of its
source origin.

These guarantees make the reconstructed artifact suitable as input to a later,
separately versioned fitted-calibration gate. They do not establish that a
declared scenario is a real scheduled game or that any matchup probability is
calibrated. Source-observed schedules remain unavailable until a strict source
adapter can prove their bytes, parser, authority, record, and retrieval time.
