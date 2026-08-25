# Mechanical game-review explanations

`probability_lab.game_review_explanation` explains selected review moments from
already-published Report-v2 engine lines. It performs legal board replay only;
it does not run an engine, query a database, write a file, or evaluate a new
position.

The kernel can state exact mechanical facts about:

- captures, checks, checkmates, castling, and promotions;
- geometric forks and absolute pins identified by the existing notation layer;
- material differences after an equal number of retained best/played plies;
- the first move beyond the deepest exact opening match;
- the longest observed server-accounted move for either player.

It refuses illegal or crossed retained lines. When the preferred move is quiet
and the retained lines do not expose a supported mechanism, the result says so
instead of inventing a tactical story. Ambiguous or below-threshold engine
comparisons stay explicitly limited.

Use `build_game_review_explanations_from_report_mapping(mapping)` for decoded
Report-v2 JSON, or `build_game_review_explanations(report)` for a typed upstream
report. The result is a deterministic in-memory mapping only. It is not yet
part of `chess-game-review-display-v1`, whose runtime contract remains frozen
while the standalone viewer integrates it.
