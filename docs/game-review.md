# Game review display adapter

`probability_lab.game_review` turns one existing Selective Game Analysis Report
v2 mapping into a compact object for the desktop viewer. It performs no engine
work and writes nothing.

The projection keeps:

- game, participant, result, control, and termination context;
- opening name/ECO and the first move after the deepest exact book match;
- every mainline move with FEN, SAN/UCI, phase, mechanical flags, and clock;
- server-accounted timing totals by player/phase and each player's longest
  observed move;
- every selected engine moment with played/best moves, comparison values,
  retained principal variations, and deterministic neutral coach text.

Use `load_game_review_from_report_file(path)` for an existing report JSON file,
or `build_game_review_from_report_mapping(mapping)` for an already decoded
mapping. `GameReview.to_mapping()` is deterministic and display-oriented.

The source report's structural content address is checked. This does not repeat
its source/database replay and does not create a second evidence authority.
Unselected moves are not declared safe, clock time is not private cognitive
time, engine values are bounded observations rather than objective truth, and
the text makes no claim about intent, causality, skill, or statistical meaning.

## Standalone viewer delivery

ParlAWL does not import or spawn Python. Prepare its sidecars separately:

```sh
PYTHONPATH=src .venv/bin/python -m probability_lab.game_review_export \
  --report-directory /absolute/report-v2-directory \
  --output-directory /absolute/game-review-directory \
  --write
```

Without `--write`, the command is a dry run and prints only an operator summary.
Written files are private mode-0600 JSON named
`game-review-display-v1-<source-report-digest>.json`. Each contains exactly one
`chess-game-review-display-v1` mapping and joins to the viewer by
`game.source_game_id`. Existing exact bytes are reused; conflicts are refused.
