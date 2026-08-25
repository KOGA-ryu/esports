# Game-review coverage index

`probability_lab.game_review_coverage` creates one compact viewer index over a
complete local PGN and the review files currently delivered beside it. The
index exists so a game without a selected Report-v2 does not disappear from the
viewer.

The three display states are deliberately narrow:

- `review_available`: an exact display-v1 file is present;
- `analysis_incomplete`: a selected Report-v2 exists but its display file is
  missing;
- `no_selected_report_available`: the source game exists but the delivered set
  contains no selected Report-v2.

The final state does **not** mean clean, perfect, accurate, or mistake-free. It
also does not independently prove that a prior screening run completed. This
delivery index does not have the unavailable Linux screen/deep stores, so it
uses the UI label “No deep review available” rather than inventing “screened —
no moment selected.”

Mechanical explanations are an optional enhancement. A missing companion does
not disable an otherwise exact display review. Existing display and explanation
files must match fresh deterministic projections of their source reports.

Dry-run is the default:

```sh
PYTHONPATH=src .venv/bin/python -m probability_lab.game_review_coverage \
  --source-pgn /absolute/source.pgn \
  --report-directory /absolute/reports \
  --display-directory /absolute/reviews \
  --explanation-directory /absolute/explanations \
  --output-file /absolute/game-review-coverage-index-v1.json
```

Add `--write` to create or exactly reuse one direct private mode-0600 JSON
file. The mapping contains no local paths. Its content address identifies the
delivery inventory at build time; it does not authenticate the original source
replay, run an engine, access a database or network, or claim complete error
coverage.
