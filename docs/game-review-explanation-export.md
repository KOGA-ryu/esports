# Mechanical game-review explanation delivery

`probability_lab.game_review_explanation_export` prepares the mechanical facts
already derived by `game_review_explanation` for a standalone viewer. It does
not run an engine, contact a source, read a database, or change Report-v2.

The accepted `chess-game-review-display-v1` files remain separate and
unchanged. Each companion file contains one
`chess-game-review-mechanical-explanation-v1` mapping and joins to a display
review only when both `source_game_id` and `source_report_id` agree. Moment rows
then join by `review_index` and `ply`.

Dry-run is the default:

```sh
PYTHONPATH=src .venv/bin/python \
  -m probability_lab.game_review_explanation_export \
  --report-directory /absolute/report-v2-directory \
  --output-directory /absolute/explanation-directory
```

Add `--write` to create or exactly reuse private mode-0600 files named
`game-review-mechanical-explanation-v1-<source-report-digest>.json`. Conflicting
files, duplicate reports or games, symlinked directories, mismatched report
filenames, and malformed reports are refused.

The sidecars preserve two separate statements for every selected moment:

- `mechanical_fact_status` reports whether replayed board geometry established
  a concrete fact;
- `comparison_status` reports what the retained engine contract permits the UI
  to say about the played-versus-preferred comparison.

An unstable engine comparison does not erase an observed capture, check, pin,
fork, material relation, opening boundary, or retained timing fact. Conversely,
the viewer must not turn a mechanical fact into a claim about intent, cause,
skill, objective truth, or complete game coverage.
