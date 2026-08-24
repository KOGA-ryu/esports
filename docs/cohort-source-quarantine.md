# Cohort source-quarantine receipt v1

`probability_lab.cohort_source_quarantine` is the read-only trust boundary for
Chess.com records that were authenticated as part of a selected monthly source
bundle but were not admitted to the paired standard-chess game set.

The resolver does not make those records playable. It distinguishes one narrow
source exclusion from every other quarantine case:

- the record occurs in the exact monthly JSON member;
- its canonical URL derives its stable `chesscom-game-v1` identity;
- the pinned JSON parser reports `nonstandard_json_rules`;
- the exact normalized rules token is `bughouse`;
- the JSON object omits the `pgn` key entirely;
- the same stable identity is absent from the complete monthly PGN member;
- the requested Chess.com handle occurs exactly once among the two validated
  JSON player facts; and
- the stable identity does not collide with an admitted standard game.

An explicit JSON `"pgn": null` is not equivalent to an absent key under v1.
It is retained as a typed unresolved record. A later policy may review that
case, but v1 does not silently broaden its meaning.

## Public API

The root API is:

```python
from pathlib import Path

from probability_lab.cohort_source_quarantine import (
    build_cohort_source_quarantine_receipt_from_file,
    render_cohort_source_quarantine_receipt_bytes,
    validate_cohort_source_quarantine_receipt_bytes,
)

receipt = build_cohort_source_quarantine_receipt_from_file(
    Path("/absolute/canonical/cohort.json")
)
raw = render_cohort_source_quarantine_receipt_bytes(receipt)
replayed = validate_cohort_source_quarantine_receipt_bytes(
    raw,
    manifest_path=Path("/absolute/canonical/cohort.json"),
)
```

Construction and all public validation are read-only. There is no CLI or
writer in this milestone.

The public root contract is
`chess-cohort-source-quarantine-receipt-v1`. Its policy is the fixed
`chess-cohort-source-quarantine-policy-v1`; there are no hidden scientific
choices in command-line flags.

## Authority chain

For every source selected by the complete cohort manifest, the resolver:

1. binds the direct SQLite file and both content-addressed raw members;
2. selects the exact manifest `bundle_id`, never the latest correction;
3. reuses the inventory parser's same-call raw JSON and PGN replay;
4. compares the trusted bundle, acquisitions, hashes, retrieval clocks and
   admitted count to the manifest source;
5. retains admitted raw ordinals and every quarantine routing fact;
6. rechecks all source generations and the manifest bytes after the complete
   multi-store replay; and
7. partitions every stable quarantine identity into exactly one resolved or
   unresolved decision.

The private inventory seam emits routing facts from the same parser invocation
that authenticates persisted rows. The resolver does not run a second parser
and does not trust persisted quarantine rows by themselves.

Legacy full-month bundles remain in the receipt. Their public inventory
coverage continues to be `None`; the resolver conservatively normalizes their
same-parse membership to `A` JSON records, `A` PGN records and zero quarantine
records. It never skips a legacy lineage.

## Conservation

For each exact bundle:

```text
JSON raw records = admitted standard games + JSON quarantine records
PGN raw records  = admitted standard games + PGN quarantine records
raw member rows  = 2 * admitted standard games + JSON q + PGN q
quarantine stable groups = union(JSON q IDs, PGN q IDs)
```

The admitted JSON and PGN stable-ID sets must agree. Their raw record ordinals,
together with their channel's quarantine ordinals, must exactly cover
`1..raw_record_count`. Every quarantine member belongs to exactly one retained
bundle lineage. Duplicate stable quarantine identities are deduplicated only at
the portable exclusion layer; all acquisition lineages remain attached.

Across the cohort, admitted and quarantine stable identities must be disjoint.
A collision, URL/identity disagreement, duplicate source-neutral conflict,
malformed routing fact, count error, clock error, parser failure or source
generation change aborts the whole receipt.

## Resolved and unresolved records

A resolved `CohortPortableQuarantineExclusionV1` is source-neutral. Its portable
ID excludes paths, acquisitions, hashes, clocks and evidence-lineage IDs. The
root receipt still binds all of those supporting fields.

Resolved records are only evidence that a nonstandard source member is outside
the standard-chess corpus. They have:

- no event-start clock;
- no BoardStructure row;
- no pregame or operational history;
- no result, rating, time-control or move evidence;
- no feature, style or quality label; and
- no real-person or FIDE identity inference.

Well-formed but out-of-policy groups become
`CohortUnresolvedQuarantineRecordV1` with one of these reasons:

- `unsupported-source-presence`
- `unsupported-reason-code`
- `unsupported-normalized-variant`
- `embedded-json-pgn-not-absent`
- `opposite-pgn-absence-not-proven`

Any unresolved row sets `source_universe_v2_input_status` to `blocked`.
Exactly zero unresolved rows sets it to `ready`, meaning only that the receipt
may become an input to a separately implemented and reviewed SourceUniverse V2.
It does not modify or bypass SourceUniverse V1.

## Clocks

The receipt keeps distinct persisted clocks for:

- JSON retrieval;
- PGN retrieval;
- JSON parse;
- PGN parse; and
- selected bundle creation/authentication.

The v1 receipt has no authenticated resolution-publication clock. Therefore
`resolution_publication_status` is `unbound`, and both
`resolution_published_at_utc` and `operational_available_at_utc` are `null`.
Filesystem creation time, mtime and the caller's current clock are not accepted
as publication evidence. No resolved exclusion can be used as strictly-prior
operational evidence.

## Path privacy and content identity

The canonical mapping and all semantic IDs exclude:

- `manifest_path`;
- source `store_path` values;
- the path-sensitive cohort `manifest_id`;
- output directories and engine paths; and
- raw JSON, PGN and move payloads.

The manifest path exists only as private replay authority on the root DTO.
Relocating identical source stores and retained evidence produces identical
canonical receipt bytes.

The JSON record commitment is named
`canonical-json-record-sha256-v1`; it is not described as a raw-byte hash. The
PGN commitment is `trimmed-utf8-pgn-block-sha256-v1`.

## Fail-closed public boundary

Nested DTO construction and nested IDs are structural only. Nested DTOs expose
no public `to_mapping()` method. The public root's `receipt_id`, `to_mapping()`,
render function and byte validator all repeat the complete manifest and raw
source replay, then compare identified canonical bytes.

This rejects ordinary `dataclasses.replace` substitution and `object.__new__`
bypass before a public claim can be emitted. Byte validation also rejects,
before source replay:

- byte subclasses;
- missing or excessive bytes;
- malformed UTF-8;
- duplicate JSON keys;
- floats and nonfinite values;
- excessive integer digits;
- excessive nesting;
- unsupported schemas or versions; and
- invalid semantic identities or noncanonical bytes.

## Explicit non-claims

The receipt performs no network request, Chess.com collection, engine process,
database write, feature derivation, training-row conversion, calibration,
model fitting, scoring, probability calculation or holdout consumption.

SourceUniverse V1 retains its existing nonzero-quarantine refusal. A future V2
must add a distinct fourth source-exclusion partition and prove full-universe
conservation against a freshly replayed zero-unresolved quarantine receipt.
