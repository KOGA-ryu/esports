# Temporal decision evidence v1

`chess-temporal-decision-evidence-v1` is the first evidence boundary for the
player-portfolio research engine. It transforms exact, already-obtained PGN
bytes into one raw observation for every recorded legal mainline decision.
The output is descriptive evidence, not a fitted temporal model or a matchup
forecast.

## What is measured

Each observation joins two existing deterministic boundaries:

- PGN `%clk` and `%emt` clock replay;
- legal standard-chess board replay before the recorded move.

It retains:

- exact source game and clock-evidence IDs;
- an optional canonical Chess.com `Link` string retained strictly as an
  `untrusted-pgn-header` claim;
- source player labels and color without real-person inference;
- ply, SAN, and UCI;
- exact pre-move position and replay-state IDs;
- mechanical opening/middlegame/endgame phase;
- exact legal-move count;
- `forced-single-legal-move` versus `nonforced`;
- decision-start clock, clock after the move, elapsed milliseconds, clock
  resolution, increment, stage addition, consistency, and typed gaps.

Clock values remain `server-accounted-not-cognitive-time`. They may include
lag handling, premove rules, or server corrections. The adapter does not infer
deliberation, confidence, surprise, calculation depth, confusion, weakness, or
intent.

## Deliberately unresolved joins

V1 exposes two categorical fields rather than inventing evidence:

- `source_availability_status=not-bound`: a source-neutral PGN does not prove
  when an acquisition lineage became available;
- `move_quality_availability=not-joined`: no Stockfish or move-vocabulary
  evidence is consumed by this boundary.

The coverage audit therefore always retains blockers for the unbound source
clock, unjoined move quality, unfitted player-relative time model, unbound
real-person identity, unassessed sufficiency, and unestimated effective sample
size. A later cohort adapter may resolve some of these by replaying exact
candidate-inventory lineages; it may not backdate them.

## Feature registry

Every raw field is declared in a content-addressed
`chess-temporal-feature-registry-v1`. A definition must state:

- value kind and unit;
- opportunity rule;
- availability clock;
- missingness rule;
- claim scope;
- maturity state;
- whether outcome use or psychological interpretation is authorized.

V1 permits only `raw-evidence`, requires outcome use to be false, and forbids
psychological interpretation. Player-relative residuals, calculation carry,
reinvestment, recovery, and failure episodes require later policies and are
not silently embedded here.

## Efficiency

Every move is legally replayed, but no Stockfish search runs. Exact repeated
replay states share one legal-move-count computation, so common opening
prefixes do not repeat that mechanical work. The artifact stores identifiers
and cardinalities, not legal-move branches or FEN duplicates.

Coverage reports raw decision counts, typed clock completeness, forced versus
nonforced decisions, phase coverage, replay-state cache reuse, player-label
concentration, and HHI. Raw decision count is explicitly not effective sample
size.

## API

```python
from probability_lab.temporal_decision_evidence import (
    build_temporal_decision_evidence_from_pgn,
    render_temporal_decision_evidence_bytes,
    validate_temporal_decision_evidence_bytes,
)

evidence = build_temporal_decision_evidence_from_pgn(
    exact_pgn_bytes,
    source_id="portable-source-label",
)
canonical = render_temporal_decision_evidence_bytes(evidence)
replayed = validate_temporal_decision_evidence_bytes(
    canonical,
    source_raw_content=exact_pgn_bytes,
)
```

Public evidence IDs, mappings, and rendering fully replay the retained PGN and
compare every derived observation. Canonical byte validation requires the
separately retained exact PGN, rejects duplicate keys, floats, nonfinite
values, excessive integers, deep input, and source mismatches. Local paths are
not part of identity.

## CLI

```sh
python -m probability_lab analyze-chess-temporal-decisions /absolute/game.pgn \
  --source-id portable-source-label \
  --max-games 20 \
  --game-offset 0
```

The command reads one direct regular PGN and prints a compact ID, claim, and
coverage audit. It has no writer or write flag. It starts no engine, makes no
network request, modifies no database, fits no model, and emits no matchup
score.

## Next data boundary

The next layer should source-bind these raw observations to exact candidate
inventory acquisitions and event clocks. In particular, it must authenticate
any retained PGN `Link` against the paired JSON/PGN bundle before using it to
deduplicate or assign a stable source-game ID. It can then report coverage by player,
control, color, month, and opponent. Only after that coverage is adequate may
a separate development-only policy fit expected time conditional on remaining
clock, phase, forcedness, and position complexity. Synthetic observations may
test software and statistical procedures but may never increase real evidence
denominators.
