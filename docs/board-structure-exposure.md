# Board-structure exposure evidence v1

`probability_lab.board_structure_exposure` is the bounded, read-only,
engine-free contract for ordinary board-structure statistics. It replays
trusted paired Chess.com JSON/PGN source evidence into legal standard-chess
positions and publishes descriptive player-game receipts. It does not require
performance evidence, Stockfish, a candidate inventory, classification
evidence, player-game trajectory evidence, a fitted model, or a holdout.

V1 answers narrow mechanical questions: which documented board states were
present when a player had a move, how those states changed across actual legal
moves, what the material relation was, and whether castling was actually
completed. It does not infer style, preference, strategy, intent, skill,
preparation, strength, weakness, causality, or predictive value.

## Frozen population and source boundary

The v1 population is Chess.com online standard rated 3+0. A source game is
admitted only when the authenticated paired source projection establishes all
of the following exact predicates:

- JSON `rules == "chess"`;
- JSON `rated is True`;
- raw JSON `time_class == "blitz"`;
- raw JSON `time_control == "180"`; and
- JSON and PGN identify the same canonical game, participants, result, and
  complete mainline under the repository's trusted month-bundle contract.

The raw control comparison is deliberate. `180+0`, 3+2, 5+0, bullet, rapid,
unrated, and variant games are outside this population. V1 does not add a
tournament filter, so an online tournament game satisfying the exact source
predicates remains in scope. That does not authorize a tournament-only,
over-the-board, FIDE, or online-to-tournament transfer claim.

Construction starts from one direct frozen cohort manifest and its existing
read-only SQLite source stores. Each manifest source is resolved to exactly
one trusted JSON/PGN month bundle; both preserved members are checked against
the manifest identities, hashes, parser contracts, retrieval times, bundle
receipt, and game count. The complete paired source is reparsed. The builder
makes no Chess.com request, starts no engine, and writes no database row.
The implementation reuses the repository's pre-engine
`read_validated_performance_source_bundle` source reader despite that helper's
historical module name; it consumes `ValidatedPerformanceSourceBundle` only as
an authenticated JSON/PGN replay result. No performance run, engine position,
move-quality row, or derived performance evidence is read.

V1 requires each selected bundle's `quarantined_source_game_count` to be zero.
A nonzero quarantine count refuses the whole construction; it is not silently
dropped or treated as a 3+0 population exclusion. A standard game with an
unsupported nonstandard initial position is different: the existing source
adapter returns a typed `unsupported_nonstandard_start_position` exclusion,
which coverage conserves without trying to replay it from the normal initial
board.

One stable game may occur in more than one player's archive. V1 deduplicates by
the authenticated stable source-game identity, retains every source lineage,
and requires every duplicate lineage to reproduce the same frozen source and
board projection. A disagreement is an error, not a majority vote and not a
new observation. Source-game identity and merge membership cannot use result,
rating, a later engine measurement, a target matchup, or the statistic
eventually produced. Result and postgame rating are checked only as duplicate-
lineage integrity facts: disagreement refuses the game rather than splitting
or choosing a lineage, and agreement is never projected into a board metric.

V1 is bounded to 400 source bundles, 800 retained game lineages, 400 unique
games, 800 reciprocal player-games, 280,000 plies, 280,400 replayed positions,
700 plies and 701 positions per game, 350 focal decisions per player-game, and
a 32 MiB canonical artifact. Every bound applies fail-closed; none authorizes
silent truncation. The current expanded source sets exceed the 400-game bound.
Their use therefore requires a separately frozen, content-addressed,
outcome-blind chunk plan before derivation. That plan must state the complete
source universe, stable membership and ordering rule, chunk IDs, disjointness
and conservation checks, and maximum bundles, lineages, games, plies,
positions, and bytes per chunk. Chunk membership and order may depend on the
stable URL-derived game ID, source clocks, and a predeclared cohort/player
grouping. A player-aware chunk must label its restricted population and cannot
be generalized to the whole cohort. Membership and order must not depend on
W/D/L, ratings, board structures, engine evidence, a target matchup, or later
model performance. Opaque source content IDs that would change under a pure
outcome permutation are unsuitable ordering keys. A collection of convenient
first-400 runs is not population coverage.

## Three units and exact denominators

V1 keeps three units separate.

1. **Source game.** This is the deduplication, provenance, and primary
   dependence unit. A game contributes one legal position path and two
   reciprocal player-game projections.
2. **Player-game.** This is the primary descriptive unit. White and Black each
   receive one focal-oriented row. The rows share a game, unordered pair, UTC
   day, event context, and every board transition; they are not independent.
3. **Position or move transition within a player-game.** A decision-start
   exposure is a pre-move position at which the focal player is the side to
   move. A transition is one adjacent legal pair `P_i -> P_(i+1)` and is
   labeled by whether its actor is the focal player or the opponent. These are
   repeated opportunities within a player-game, not independent games.

`player_id` and `opponent_id` are canonical casefolded Chess.com handles.
Manifest-tracked flags distinguish declared cohort players from opponent-only
sides within this source universe. Neither field binds a legal person, FIDE
identity, official event entrant, or complete player archive. `utc_day` is the
UTC calendar date of `event_start_utc`, not a local-time or circadian label.
Player-game rows are canonically ordered by event start, stable source-game ID,
then color text (`black` before `white`).

For a complete mainline of `M` moves, legal replay yields exactly `M + 1`
positions `P_0, ..., P_M`. The decision-start universe is exactly
`P_0, ..., P_(M-1)`: one position for every recorded move. `P_M` is excluded
from every decision-start exposure denominator because no following source
move was observed there. This remains true when `P_M` is nonterminal after a
resignation, timeout, or agreement. The initial position `P_0` is included
because it precedes White's first move.

For focal player `f`, let

```text
D_f = { i in [0, M-1] : side_to_move(P_i) == f }
```

Every exposure denominator is a count over `D_f`, never over all `M + 1`
positions and never over selected engine occurrences. Every legal move supplies
one transition. In the focal-oriented row it is labeled `focal_player` when
`side_to_move(P_i) == f`, otherwise `opponent`. Thus actor transition counts
partition the game's `M` moves exactly. The after-state `P_(i+1)` may be the
final position even though that position is not itself a decision-start
exposure.

V1 stops at player-game receipts and performs no cohort aggregation. A later
equal-player-game mean and a pooled decision/transition rate answer different
questions; the latter is length weighted and must be labeled as such. Raw
decisions, transitions, two reciprocal sides, and duplicate acquisition
lineages do not increase the independent game count.

## Exact deterministic board predicates

Every predicate is evaluated from the focal player's orientation using the
existing `SidePositionFacts` produced by legal replay. `own` denotes the focal
side and `opponent` the other side. V1 freezes exactly these five binary
predicates:

| Predicate ID | True exactly when | Honest wording |
| --- | --- | --- |
| `both_queens_absent` | `own.queens == 0 and opponent.queens == 0` | both queens are absent at this position |
| `own_passed_pawn_present` | `own.passed_pawns >= 1` | the focal side has at least one mechanically classified passed pawn |
| `own_isolated_pawn_present` | `own.isolated_pawns >= 1` | the focal side has at least one mechanically classified isolated pawn |
| `own_doubled_pawn_excess_present` | `own.doubled_pawn_excess >= 1` | the focal side has at least one pawn beyond one pawn per occupied file |
| `own_two_or_more_bishops_present` | `own.bishops >= 2` | the focal side has at least two bishops on the board |

These are state predicates, not action or origin claims. In particular,
`both_queens_absent` does not assert that a queen trade occurred;
`own_two_or_more_bishops_present` is not necessarily retention of the original
bishop pair because promotion can create bishops; and pawn predicates use the
pinned mechanical board vocabulary, not an engine judgment of quality.

For each predicate and phase cell, `BinaryDecisionExposure` reports the focal
decision-start opportunity count, exposed/true count, and exact exposed share.
The false count is the exact complement, not a separately sampled quantity:

```text
decision_start_count = true_count + false_count
```

A phase-specific numeric share is defined only when that phase contains at
least one focal decision start. A zero-opportunity cell is `not_applicable`
with reason `no_player_decisions_in_phase`; it is not a numeric zero.

## Phase cells

The phase attached to a decision exposure is the deterministic phase of its
pre-move position `P_i`. V1 reuses the existing phase classifier and exact
phase-rule receipt; it does not mint an alternate opening/middlegame/endgame
definition. Cells are canonically ordered `all`, `opening`, `middlegame`, then
`endgame`. The `all` cell is the exact partition of the three named phases.

V1 transition matrices are deliberately all-game only and contain no phase
field. An adjacent legal move can cross the deterministic phase rule, so a
phase-specific transition would require another frozen attribution convention.
That convention is deferred rather than silently assigning a crossing move to
its before- or after-phase.

Phase exposure means that a board state occurred at a focal decision start. It
does not prove that the focal player deliberately sought, preferred, or was
proficient in that phase. The existing trajectory `PhaseReachReceipt` already
answers whether a complete game path reached a phase. This module does not
duplicate that metric under a new name.

## Binary state transitions

`BinaryStructureTransition` applies each focal-oriented predicate to both
ends of every adjacent legal transition. For each predicate and actor, the
four exact all-game cells are:

```text
false -> false
false -> true
true  -> false
true  -> true
```

The canonical serialized order is `false_false`, `false_true`, `true_false`,
then `true_true`.

The four counts conserve the transition opportunity count. The two
`ConditionalTransitionRate` receipts condition separately on the before
state:

```text
false_start_count = false_to_false + false_to_true
true_start_count  = true_to_false  + true_to_true
```

The `false -> true` rate is defined only over false starts; the
`true -> false` rate is defined only over true starts. If a conditioning state
never occurs, the conditional rate is closed as not applicable with no numeric
value. The exact reasons are `no_actor_move_transitions`,
`no_unexposed_origin_transitions` for an entry denominator, and
`no_exposed_origin_transitions` for an exit denominator. None may be imputed as
zero.

Actor labels are descriptive bookkeeping. A `focal_player` transition records
the board immediately before and after that player's legal move; an `opponent`
transition records the board immediately before and after the opponent's move,
still evaluating the predicate from the focal player's orientation. Even a
focal-actor state change is not proof of intent: captures can be forced,
promotions can create pieces, and a move can have several simultaneous
effects. Actor receipts are canonically ordered `focal_player`, then
`opponent`.

## Material relation exposure and transitions

`MaterialDecisionExposure` uses the existing fixed material-point vocabulary
from `SidePositionFacts`; it does not use centipawns, WDL, position evaluation,
or the game result. At each focal decision start, the focal relation is exactly
one of three mutually exclusive states determined by comparing focal and
opponent material points. Their canonical serialized order is `ahead`,
`equal`, then `behind`:

```text
ahead  : own.material_points > opponent.material_points
equal  : own.material_points == opponent.material_points
behind : own.material_points < opponent.material_points
```

The three exposure counts partition the focal decision-start denominator in
each phase cell. The receipt also retains the exact signed material-delta sum
and minimum/maximum delta over those decisions. Equality means equal points
under the pinned `1/3/3/5/9` piece values, not an objectively equal chess
position. A phase with no focal decision is `not_applicable` with
`no_player_decisions_in_phase` and has no fabricated counts, sum, or extrema.

`MaterialRelationTransition` evaluates the same focal-oriented state before
and after every adjacent legal move, separately for focal-player and opponent
actors but across the complete game. Its 3-by-3 table contains all nine ordered
cells from `{ahead, equal, behind}` to `{ahead, equal, behind}` and conserves
the transition count. Serialization is row-major in that state order:
`ahead_ahead`, `ahead_equal`, `ahead_behind`, `equal_ahead`, `equal_equal`,
`equal_behind`, `behind_ahead`, `behind_equal`, `behind_behind`. V1 publishes
exact counts rather than inventing a phase-specific or selected conditional
denominator. No cell is called a
comeback, collapse, conversion, sacrifice, advantage, or error: those terms
need outcome, evaluation, or intent evidence that this contract does not
contain.

## Actual castling completion

`CastlingCompletionEvent` records actual completion for both sides from the
legal transition to a replay state whose castling status is
`castled_kingside` or `castled_queenside`. Each player-game receipt uses exact
focal and opponent values in canonical vocabulary `kingside`, `queenside`, or
`not_castled`. It also publishes exactly one joint category:
`same_wing`, `opposite_wing`, or `one_or_both_not_castled`. Reciprocal rows
must swap focal/opponent events and retain the same joint category.

Losing a castling right, moving a rook, moving the king without castling,
beginning or ending in `no_rights`, or merely having a castled-looking king
position is not a castling event. A player can complete castling at most once
in a legal standard-chess game. `not_castled` is a complete observed non-event,
not missing source evidence. The bounded event receipt is backed by the
player-game's exact UCI-mainline and position-sequence commitments; it does not
publish the move as a separate independent row. Castling incidence is
descriptive and does not by itself measure willingness, preparation, king
safety, or the quality of castling.

## Evidence clocks and faux-pregame use

Source and historical clocks remain distinct. Every source lineage retains the
game end, paired JSON and PGN retrieval times, and exact
`source_available_at_utc = max(game_end_utc, json_retrieved_at_utc,
pgn_retrieved_at_utc)`. The player-game's
`retrospective_available_after_utc` is exactly game end and is historical
research semantics only. Its operational source lineage is the lineage with
the earliest coherent source-availability clock, breaking a tie by canonical
lineage ID; the player-game source clock must equal that chosen lineage. No
engine, move-derivation, classification-derivation, or rating clock is
synthesized because none is a prerequisite here.

This artifact describes completed historical games. A later faux-pregame
portfolio may admit a player-game only when the policy-selected source clock is
strictly earlier than the target game's start. Equality is excluded. The
target source-game ID must also be excluded regardless of timestamps, so its
own mainline and board path can never enter its pregame snapshot. A
retrospective game-end clock must not be relabeled as proof that the system
possessed the paired source evidence live.

Chess.com ratings and results remain source metadata outside the scientific
board projection. They may be required to establish population membership or
paired-source agreement, but they are not inputs to predicates, phase cells,
transitions, material states, castling events, chunk selection, or board
metric IDs.

## Missingness, exclusions, and refusal

Population mismatch is an audited exclusion, not missing board evidence. Once
a game is admitted, V1 requires a complete paired mainline and complete legal
replay. It does not publish partially observed board paths. A structurally
absent conditional opportunity is `not_applicable` with a closed reason and no
numeric payload; a complete false predicate or absent castling event is an
observed zero/non-event. These cases must never be interchanged.

Construction fails closed on any of the following:

- a malformed, noncanonical, indirect, or mutable manifest/store input;
- a manifest source that does not resolve to exactly one trusted paired bundle;
- raw content, hashes, parsers, receipts, retrieval times, or counts that
  disagree with the manifest;
- JSON/PGN identity or mainline disagreement;
- an incompatible duplicate projection for the same stable game;
- a malformed, nonstandard, incomplete, excessive, or illegal UCI mainline;
- a position/move/side-to-move, phase, board-fact, transition, castling, or
  conservation contradiction;
- missing numeric payload for an observed cell, or numeric payload attached to
  a not-applicable cell;
- a final position entering a decision-start exposure denominator;
- silent truncation or any source/game/ply/artifact bound being exceeded;
- no admitted exact-3+0 game in the requested bounded source universe; or
- a public object or canonical byte stream that cannot be reproduced by a
  fresh complete retained-source replay.

Missing source evidence never becomes numeric zero. A source contradiction is
an error, not ambiguity. The builder does not search a broader time control or
another player's archive merely to fill a sparse cell.

## Coverage, concentration, and dependence

`BoardStructureCoverage` audits the complete bounded source partition. It
reports bundles; source game lineages; unique, replayable, adapter-excluded,
population-excluded, and admitted games; reciprocal player-games; manifest-
tracked versus opponent-only sides; dual-tracked games; distinct players,
unordered pairs, and UTC days; total plies and positions; exact counts of
binary exposure cells, binary transition receipts, material exposure cells,
material transition receipts, and castling receipts; and the largest player
and pair game concentrations. All counts must conserve their declared
universes, and each admitted game must produce exactly two reciprocal
player-game rows. `no_decision_player_game_count` is retained explicitly; it
must be zero under V1's complete minimum-two-ply source-game contract, where
each reciprocal side has at least one recorded move.

The largest-player and largest-pair shares use `admitted_game_count`, not
player-game or move count, as their denominator and the policy's integer
round-half-up parts-per-million rule. They are concentration diagnostics, not
confidence scores.

Exclusion counts use the complete canonical vocabulary `unrated`,
`time_class_not_blitz`, `time_control_not_exact_180`, and
`unsupported_nonstandard_start_position`. The source adapter's nonstandard-
start exclusion is kept distinct from population exclusions even though the
single ordered count table conserves both. For replayable games, the first
three reasons are also the assignment priority, so each excluded game receives
exactly one population reason.

Coverage is not statistical readiness. Repeated games by one player, repeated
pairs, same-day sessions, and the reciprocal rows induce dependence. Within a
game, phase, predicate, material, and transition cells are deterministic
functions of one shared path. The artifact reports concentration but no
decorative effective N. Its public claim boundary fixes calibration-row
construction, coefficient fitting, probabilities, matchup scoring, and
holdout consumption to false. It retains the canonical blockers
`dependence_not_estimated`, `effective_sample_size_not_estimated`,
`feature_qualification_not_performed`, `model_fitting_not_authorized`,
`prospective_holdout_not_consumed`, and `style_ontology_not_established`.

Any later inferential aggregation must use the game/player/pair/day identifiers
to apply the separately frozen dependence policy. It may not treat positions,
moves, transition cells, reciprocal rows, or duplicate lineages as independent
samples.

## Content, replay, and public claim boundary

`BoardStructureExposurePolicy` is content-addressed and freezes the exact
population predicates, five board predicates, phase and actor vocabularies,
material relation rule, transition rules, duplicate rule, clock rule, and all
bounds. `BoardStructureMetricDefinition` and
`BoardStructureMetricRegistry` bind each metric's code, kind, predicate rule,
source fields, exposure unit, phase/actor scope, and mechanical-only claim
boundary. The policy and receipt validators freeze opportunity denominators
and missingness. Changing a predicate, denominator, state order, rule, or bound
must change the applicable content ID or fail validation.

`SourceBundleProjection`, `SourceProjection`, and `SourceLineage` bind the
deduplicated game to every authenticated manifest source without projecting
ratings or outcomes into the board metrics.
The `source_neutral_facts_id` commits to canonical game URL and ID, chronology,
players, rules/rated/control membership, start-time source, and complete UCI
mainline; result and postgame ratings are absent from that projection. They are
used only by the private duplicate-integrity equality guard described above.
`PlayerGameBoardStructureEvidence` contains `BinaryDecisionExposure`,
`BinaryStructureTransition` plus `BinaryTransitionActor` and
`ConditionalTransitionRate`, `MaterialDecisionExposure`,
`MaterialRelationTransition` plus `MaterialTransitionActor`, and
`CastlingCompletionEvent` receipts. The complete artifact is
`BoardStructureExposureEvidence` with one `BoardStructureCoverage` receipt.
Contract and replay failures use `BoardStructureExposureError`.

The intended public seam is:

```python
from probability_lab.board_structure_exposure import (
    build_board_structure_exposure_from_file,
    render_board_structure_exposure_bytes,
    validate_board_structure_exposure_bytes,
)

evidence = build_board_structure_exposure_from_file(manifest_path)
canonical = render_board_structure_exposure_bytes(evidence)
replayed = validate_board_structure_exposure_bytes(
    canonical,
    manifest_path=manifest_path,
)
```

The builder is read-only. V1 intentionally has no CLI, output-path argument,
file writer, or file receipt. Construction and rendering are dry-run operations,
not publication. SQLite remains the authority for preserved source bytes and
bundle receipts; canonical JSON carries only bounded policy, provenance,
coverage, and player-game receipts.

The runtime manifest/store paths are not semantic content. Public artifact ID,
mapping, renderer, and byte validator require exact typed objects plus a fresh
complete source replay and canonical-byte comparison. Input order and
filesystem relocation cannot change semantic identity. In particular,
`SourceProjection` intentionally omits the upstream path-sensitive
`resolved_source_id`; its own ID binds the path-free cohort key, tracked player
handles, and exact bundle/acquisition/content/parser/classifier/trust
projections instead. Raw
dataclass construction is structural only: `dataclasses.replace`,
`object.__new__`, forged nested DTOs, copied IDs, and hand-authored
canonical-looking JSON cannot emit a validated public claim. Duplicate JSON
keys, nonfinite numbers, excessive depth/size/integer digits, unknown fields,
noncanonical order, and trailing bytes are rejected.

The byte validator accepts no caller-supplied policy override. It parses and
validates the exact policy embedded in the bounded bytes, rebuilds from the
runtime manifest under that policy, compares the complete root mapping, and
then requires byte-for-byte canonical encoding.

Only the root `BoardStructureExposureEvidence.evidence_id`, mapping, render,
and byte-validation boundary is a fresh-replay public claim. A player-game's
`structural_player_game_id` and every nested receipt, lineage, projection, and
content ID are structural commitments inside that root; they are not
independently replay-validated public evidence IDs. The claim boundary fixes
`nested_content_ids_are_structural_not_replay_validated_public_claims` and
`raw_source_ids_are_opaque_integrity_commitments` to true.

A validated v1 artifact may claim only that the bound manifest sources were
freshly replayed, exact in-population games were deduplicated, and the
documented mechanical board-state receipts were derived under the frozen
policy. Raw source and lineage IDs are opaque integrity commitments. It may
also claim that no network request, source acquisition, engine process,
performance/candidate/trajectory prerequisite, database write, model fit,
matchup score, or holdout inspection occurred.

A pure outcome or postgame-rating permutation cannot change the
`source_neutral_facts_id`, board predicates, denominators, transitions,
castling categories, or outcome-blind chunk membership. It may change opaque
raw acquisition/content/bundle commitments and therefore the root provenance
ID; that is provenance sensitivity, not permission to treat the changed
outcome or rating as a board feature.

It may not claim player style, preference, strategy, intent, skill, causal
effect, preparation, psychological state, predictive value, independent raw
N, effective sample size, archive completeness, live readiness, or transfer to
another control, platform, event format, identity authority, or domain.

## Deliberately deferred regular statistics

V1 is a foundation, not a complete chess ontology. The following remain
separate future tiers:

- a true **queen-trade event** requiring the action sequence that removed the
  queens, rather than the state `both_queens_absent`;
- original bishop/rook/knight-pair retention, which requires piece-lineage
  identity and promotion-aware semantics rather than a current piece count;
- exact castling opportunity or declined-castling rates, which require a
  frozen legal-opportunity and timing definition;
- material-imbalance families such as exchange, queen-versus-pieces, opposite-
  colored bishops, rook endings, minor-piece endings, pawn endings, and other
  endgame material ontologies;
- richer pawn quantities such as passed-pawn count, pawn islands, king shield,
  pawnless king files, and their opportunity-conditioned transitions;
- checks, captures, sacrifices, forcing sequences, mobility, complexity,
  tactical motifs, and engine-evaluated quality;
- outcome-dependent conversion, save, relapse, comeback, and failure-path
  summaries;
- strictly prior player portfolios, matchup interactions, feature
  qualification, coefficients, forecasts, and scoring.

Each deferred metric needs its own frozen population, opportunity denominator,
clock, missingness, dependence, and claim boundary. None may be backfilled from
selected engine-report events or inferred from the v1 state tables alone.
