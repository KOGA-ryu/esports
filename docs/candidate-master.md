# Candidate planning master dry run

`cohort_candidate_master` is the atomic, dry orchestration boundary for the
game-candidate planning DAG. It rebuilds the frozen game inventory once, then
uses that fresh in-process result across the planning branches:

```text
frozen manifest + direct stores
              |
       candidate inventory
          /           \
 expansion plan     retrospective partition
       |                    |
 source binding       dependence audit
       |
 acquisition readiness
          \           /
        compact master result
```

This removes repeated manifest/store reconstruction between independently
invoked cohort commands. It does not weaken any standalone public contract:
inventory, expansion, binding, partition, and dependence APIs still perform
their normal complete replay when called directly.

The acquisition-readiness branch consumes the exact expansion and source-
binding objects built in that call. It derives readiness once without invoking
the standalone public expansion or binding builders again; inexpensive path and
directory authority checks are repeated at their trust boundaries.

## One-call witness boundary

The shared inventory is a private lexical witness created inside one master
call. It is never returned, cached, stored on a DTO, serialized, or accepted as
an input. Private branch builders can consume it only after the cohort inventory
builder has completed its retained-source replay. A second public master call
always rebuilds again.

The master emits canonical bytes directly rather than returning a reusable
claim-bearing object. Its byte validator independently reruns the whole master
operation and requires exact canonical equality. Malformed, duplicate-key,
non-finite, deeply nested, oversized, and noncanonical input is rejected before
that expensive replay.

## Source integrity

The deduplicated union of manifest stores and optional operator-bound stores is
opened through pinned, no-follow parent descriptors. The master records
SHA-256, size, device, inode, mode, mtime, and ctime before the replay, rejects
SQLite WAL/SHM/journal sidecars, and repeats the complete fingerprint afterward.
Any content, metadata, pathname, parent-binding, or sidecar change invalidates
the run.

These are local run receipts. They do not authenticate who produced the
manifest or stores, so the result explicitly keeps
`external_manifest_store_origin_authenticated=false`. Absolute local paths are
never serialized. The portable `decision_id` excludes local filesystem
fingerprints; the full `result_id` binds them.

## Scientific claim boundary

The master requires a reviewed, source-free partition spec. It does not choose
development, embargo, holdout, dependence, or concentration thresholds. If no
spec has been frozen, the correct state is blocked; inventing dates or defaults
would silently make a scientific decision.

Expansion and partition decisions remain outcome-blind. Local bundle resolution
is deliberately excluded from the neutral master decision and remains in the
full source-bound result. Full source artifacts may change when retained
outcomes, bundle bytes, or provenance change, but outcome permutation must not
change the master decision, expansion plan, or neutral partition decision. The
result always states that:

- acquisition and automation were not executed;
- acquisition readiness is a present-state audit, not permission to collect;
- network requests, engine processes, database writes, and output writes are
  zero;
- no training rows, fitting, calibration, scoring, or holdout evaluation ran;
- the retrospective corpus cannot prove an untouched holdout;
- raw game count is not effective sample size and ESS remains unestimated.

## CLI

All file arguments are strict absolute inputs. Policy and spec loaders enforce
their own canonical, direct mode-0600 contracts.

```sh
python -m probability_lab audit-chess-candidate-master \
  --manifest /absolute/path/to/analysis-manifest.json \
  --partition-spec /absolute/path/to/partition-spec.json \
  --checkpoint-directory /absolute/private/mode-0700/checkpoints \
  --expansion-policy /absolute/path/to/expansion-policy.json \
  --binding-policy /absolute/path/to/source-binding-policy.json \
  --acquisition-policy /absolute/path/to/acquisition-policy.json \
  --store-bindings /absolute/path/to/private-store-bindings.json
```

`--manifest`, `--partition-spec`, and an existing private mode-0700
`--checkpoint-directory` are required. The policy arguments use the already-
defined defaults when omitted. `--store-bindings` names existing local evidence
only; it is not writable-destination authority. Absent destination planning and
live collection remain confined to the separate permission-gated acquisition
command. There is deliberately no `--write` flag: stdout is the only output.
