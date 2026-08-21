# Chess clock evidence

`chess-clock-evidence-v1` turns exact, already-obtained standard-chess PGN
bytes into deterministic per-move clock evidence. It is a postgame descriptive
boundary. It makes no network request, starts no engine, writes no database,
uses no result in its derivation, and does not authenticate the publisher of a
local PGN.

## Claim boundary

PGN `%clk` is the clock displayed after the preceding mainline move. PGN `%emt`
is an explicit elapsed-move annotation. Both are retained separately, with
their source text and display resolution.

The adapter reports `server_accounted_not_cognitive_time`. Online clocks may
include lag handling, premove rules, or server corrections. A long observed
elapsed time is not proof of deliberation, and timing aligned with an error is
not proof that time caused the error.

Variations are ignored. A clock directive must attach unambiguously to one
mainline move. Duplicated directives, malformed values, illegal SAN, divergent
mainline replay, excess depth/size, and unsupported time-control syntax fail
closed.

## Elapsed reconstruction

For an ordinary or increment stage, elapsed time is reconstructed only when the
previous same-player clock and the current clock are both known:

```text
elapsed = previous remaining + increment + newly added stage time
          - current remaining
```

The initial allocation is the first move's previous clock. At a moves-per-stage
boundary, the next stage's allocation is added after the boundary move and is
therefore not counted as elapsed time. Small negative values inside the stated
clock resolution are retained as a rounded zero. Larger unexplained clock
increases become `clock_increase_unreconciled`; no duration is invented.

An explicit `%emt` remains the reported elapsed value. When `%clk` can also
produce a comparison, the adapter records either
`consistent_within_resolution` or `different_server_semantics` rather than
silently choosing a causal interpretation.

Other typed gaps include:

- `missing_clock_annotation`
- `missing_prior_clock`
- `missing_time_control`
- `missing_time_control_stage`
- `not_applicable_untimed`
- `unsupported_hourglass`

## Time controls and FIDE readiness

The parser supports the standard PGN forms used by online and over-the-board
games:

- sudden death, such as `600`
- increment, such as `180+2`
- moves per period, such as `40/5400`
- ordered stages, such as `40/5400:1800+30`
- explicit unknown (`?`), untimed (`-`), and hourglass (`*60`) states

An absent `TimeControl` tag remains a distinct typed `missing` state; it is not
silently rewritten as an explicit `?` declaration.

Each move records its per-side stage, increment, and any newly added stage
allocation. The existing versioned mechanical board classifier supplies the
decision position's `opening`, `middlegame`, or `endgame` label and exact phase
rule.

FIDE identity and event authority are intentionally not inferred here. A later
source adapter must separately bind exact FIDE IDs, rating-list observations,
organizer PGNs, event/round/board metadata, and DGT or broadcast clock evidence.
Names alone never establish a real-person identity. Delay controls and richer
DGT semantics also require that explicit source adapter; standard PGN does not
carry enough information to guess them.

## Coverage summaries

Every game retains every move observation and separate White/Black summaries:

- clock and elapsed observation counts
- explicit `%emt` count
- observed elapsed sum (never mislabeled complete total time)
- nearest-rank p50 and p90 over observed elapsed values
- longest observed moves
- decision-start counts at or below 60, 30, 10, 5, and 1 seconds
- exact clock-coverage and elapsed-coverage flags

The artifact contains no game result, engine evaluation, accuracy, probability,
matchup score, or effective-sample-size claim.

## Canonical API and CLI

Core entry points are:

```python
from probability_lab.clock_evidence import (
    build_clock_evidence_batch,
    render_clock_evidence_batch,
    validate_clock_evidence_bytes,
)

batch = build_clock_evidence_batch(raw_pgn_bytes)
canonical = render_clock_evidence_batch(batch)
validated = validate_clock_evidence_bytes(
    canonical,
    source_raw_content=raw_pgn_bytes,
)
```

All public batch mapping, ID, rendering, and byte validation rerun the retained
PGN and compare the complete derived mapping. The local path is excluded from
the mapping and identity; moving identical bytes does not change the default
source ID or batch ID. Canonical validation requires the separately retained
source bytes, so a digest alone cannot manufacture a replay claim.

The read-only CLI prints JSON to stdout:

```bash
probability-lab analyze-chess-clock-pgn game.pgn
probability-lab analyze-chess-clock-pgn month.pgn \
  --source-id exact-acquisition-label --game-offset 20 --max-games 20
```

One canonical batch is capped at 50,000 total plies as well as the source,
game, per-game, JSON-depth, and output byte limits. Larger archives must be
processed as explicit deterministic slices.

There is no write flag in this milestone. A future unified game report may join
this timing evidence to source-authenticated opening, move, and engine evidence;
that join must replay every source boundary again.
