# Selective Game Analysis Report v2

`chess-selective-game-analysis-report-v2` is the human-facing consumer of the
outcome-blind deep-engine interpretation pipeline. It does not discover events,
rank moves, start Stockfish, access a network, or write evidence. It joins the
already-selected engine occurrences to one exact source game only after replaying
the complete retained presentation evidence.

## Two boundaries

The core API is split deliberately:

- `SelectiveGamePresentationContext` binds one `ValidatedPerformanceGame`, its
  `GameClassificationEvidence`, a raw-replayed `ClockEvidenceBatch`, an
  `EngineDeepInterpretation`, and, for the production tactical-PGN lane, the
  exact full `TacticalPgnBatch` used to derive the engine plan;
- `SelectiveGameAnalysisReport` presents that validated context and the exact
  referenced engine lines without making another selection.

Use:

```python
from probability_lab.selective_game_presentation import (
    build_selective_game_presentation_context,
)
from probability_lab.selective_game_report import (
    build_selective_game_analysis_report,
)

context = build_selective_game_presentation_context(
    source_game,
    classification_evidence,
    clock_batch=clock_batch,
    interpretation=interpretation,
    engine_source_batch=engine_source_batch,
)
report = build_selective_game_analysis_report(context)
canonical_bytes = render_selective_game_analysis_report_bytes(report)
```

The presentation and report IDs, mappings, renderers, and byte validators all
repeat complete retained-source replay. Raw dataclass construction is not a
shortcut to a validated public claim.

## Exact join

The context requires all of the following to agree:

1. the source game and opening classification acquisition IDs, parsers, source
   fingerprint, participants, result, timestamps, and complete UCI mainline;
2. complete replay of the full engine-PGN slice and exact equality between all
   replayed games and the event plan's retained source games;
3. exactly one canonical Chess.com `Link` claim in that engine slice, followed
   by normalized participant and complete UCI agreement with the performance
   game;
4. the engine plan's exact tactical `EngineGameContract` for that source-bound
   game (or the separately labelled stable typed-UCI mode used by direct API
   callers without an engine PGN);
5. independent legal replay of every source move and classification FEN;
6. exactly one independent canonical `Link` claim in the clock PGN, plus PGN
   participants, result, time control, move count, SAN, UCI, mover, phase, and
   ply agreement;
7. for each selected occurrence, the interpretation's root FEN, phase, mover,
   ply, and played UCI against the exact source position.

Engine and clock PGNs are separate sources. The same game may have different
record numbers—and therefore different tactical IDs—in each. The workflow
never equates those IDs; it binds each source independently through its Link,
participants, and complete legal mainline.

The mapping makes the two engine trust modes explicit:

- `strict_raw_pgn_tactical_identity` sets `raw_engine_pgn_replayed=true`;
- `stable_source_game_id` sets `stable_typed_uci_source_replayed=true` and does
  not imply that raw engine-PGN bytes were retained.

The PGN `Link` and non-mechanical `Termination` strings remain explicitly
untrusted header claims. Typed-input consistency does not authenticate a source
store or Chess.com origin.

## Outcome-blind selection receipt

The context emits a separate
`chess-selective-game-selection-receipt-v1`. Its identity contains only:

- the source-neutral engine game contract;
- the already-replayed interpretation and episode-plan IDs;
- exact occurrence, assessment, episode, transition, ply, phase, move, and
  interpretation-priority facts;
- the fixed ordering rule.

Result, termination, clock, opening labels, postgame ratings, and later narrative
are absent. Permuting a fully consistent result changes the context and report
IDs but cannot change the selection receipt, occurrence order, or chosen moves.

## Mainline and selected moments

Every legal source ply is emitted. A ply is labelled either:

- `selected_for_deep_assessment`; or
- `not_selected_for_deep_assessment`.

The second status does not mean the move is safe, accurate, engine-approved, or
uninteresting. It says only that the bounded upstream screening/episode policy
did not select it for this deep assessment artifact.

Each selected report moment includes:

- exact source SAN/UCI, mover, player, phase, pre/post FEN, mechanics, and clock;
- the mover-relative deep assessment and its ambiguity/incompleteness status;
- all referenced MultiPV observations;
- the separately constrained played-move observation when available;
- exact occurrence and episode lineage.

Alternative lines are labelled `engine_alternative_line_not_played`. They are
fixed-budget engine observations, not claims about player intent or objective
truth. Mate comparisons remain categorical.

## Claim boundary

The report does not claim:

- complete deep coverage of every move;
- that an unselected move was good;
- objective chess truth or a causal explanation of the result;
- private thinking time, practical difficulty, cheating, or player intent;
- effective sample size, independence, model validity, or puzzle readiness;
- authenticated source origin or current store presence.

It performs no engine process, network request, fitting, scoring, holdout use,
or database mutation. Publication is a separate explicit CLI action.

## Read-only workflow and CLI

The typed store-to-report boundary is:

```python
from probability_lab.selective_game_report_workflow import (
    SelectiveGameReportWorkflowRequest,
    rebuild_selective_game_analysis_report_from_workflow,
)

report = rebuild_selective_game_analysis_report_from_workflow(request)
```

The request pins the performance run and game, classification evidence, full
engine PGN slice, screen/deep stores and engine contracts, screen execution
policy, opening corpus, clock PGN, and replay bounds. It is structural input;
it has no public mapping or workflow ID. Only the fully replayed report can emit
a validated public mapping or ID.

The CLI exposes the same boundary:

```sh
probability-lab report-selective-chess-game-v2 \
  --performance-store /absolute/performance.sqlite3 \
  --performance-run-id '<performance-run-id>' \
  --game-id '<stable-source-game-id>' \
  --classification-evidence-id '<classification-evidence-id>' \
  --engine-pgn /absolute/frozen-engine-source.pgn \
  --engine-source-id portable-engine-source \
  --engine-max-games 100 --engine-game-offset 0 \
  --screen-store /absolute/screen.sqlite3 \
  --screen-engine-contract-id '<screen-contract-id>' \
  --screen-request-batch-size 256 \
  --screen-hash-mebibytes 16 \
  --screen-timeout-milliseconds 30000 \
  --deep-store /absolute/deep.sqlite3 \
  --deep-engine-contract-id '<deep-contract-id>' \
  --clock-pgn /absolute/frozen-clock-source.pgn \
  --clock-source-id portable-clock-source \
  --clock-max-games 20 --clock-game-offset 0 \
  --output /absolute/report.json
```

Dry run is the default. It reads and replays the retained stores and PGNs, then
prints a bounded receipt; it does not create the output. `--write` is the only
publication gate. It may create or exactly reuse canonical bytes through the
single-link, direct mode-0600, no-overwrite writer. The public receipt reports
only `verified-present`, never an unauthenticated historical `created` versus
`reused` claim. The writer re-reads the final file and the CLI requires its
bytes to equal the freshly replayed canonical report.

Engine, clock, performance, screen, and deep local paths are orchestration-only
and are excluded from report bytes. Explicit portable source IDs make report
identity deterministic when identical PGNs are relocated. PGN Link headers
remain untrusted and local store presence does not authenticate Chess.com
origin.

## Bounds and operational cost

Both canonical context and report bytes are capped at 16 MiB and inherit the
upstream limits of 700 mainline plies, 512 selected assessments, and 256 plies
per retained deep variation. Performance replay has independent caller bounds
for games, positions, and transitions; tactical and clock PGNs retain their
separate byte/game/ply bounds.

Public IDs, mappings, renderers, and publication repeat complete replay. The
workflow itself uses private same-call receipts between event planning,
screen/deep store reconstruction, interpretation, and final canonical rendering
so those intermediate layers do not re-derive the same event graph merely to
hand a value to the next line of the same call. The pinned opening loader also
legally replays each unique TSV mainline exactly once at its public
`OpeningRecord` boundary. These receipts cannot hydrate a report or validate a
caller-supplied object; public emission ignores them and remains fail-closed.
