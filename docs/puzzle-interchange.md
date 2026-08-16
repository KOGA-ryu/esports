# Puzzle candidate and solve-probability contract v1

## Purpose and boundary

This contract lets a tactical extractor hand engine-confirmed *candidate
positions* to later validators, puzzle applications, and probability research
without coupling those components to one Python module or database. The wire
format is canonical JSON Lines. Import accepts ordinary mappings, so an
extractor can construct a record without importing its own types here.

This milestone is offline. It does not collect games, launch Stockfish, prove
that a candidate is a sound puzzle, assign a human difficulty rating, or
fabricate solve outcomes.

## Two identities and two trust states

`puzzle_id` is the deduplication identity. It hashes the normalized first five
FEN fields and full UCI solution line. The sixth field, fullmove number, affects
display numbering but not legal moves, so otherwise identical records at
fullmoves 12 and 40 deduplicate. The halfmove clock remains in the identity
because it affects a fifty-move draw claim. The complete six-field FEN remains
in `record_id`, so provenance does not lose either counter.

`record_id` hashes the full record: puzzle identity, source provenance, trust
state, engine reference, annotations, evidence, and numeric features. A
candidate and its later validation deliberately share `puzzle_id` but have
different `record_id` values. Both records can be retained; validation does not
rewrite or erase discovery evidence.

The status lifecycle is deliberately small:

1. `candidate` means a position has been proposed for puzzle validation. It may
   carry the extraction run's engine evidence, but it cannot carry validation
   evidence.
2. `engine_validated` requires both an engine identity/run reference and at
   least one explicit validation-evidence reference. The interchange parser
   validates structure and identity; it does not independently rerun the
   engine.

A consumer should only present `engine_validated` records for solving. If it
chooses to display candidates for review, it must retain the candidate label.

## Puzzle record fields

Every `esports-probability-lab/puzzle-candidate/v1` record contains:

- `source_game`: provider, source game ID, source ply, credential-free source
  URL (optional), acquisition identity, exact acquisition SHA-256, acquisition
  time, optional game time, and string metadata. V1 source URLs are deliberately
  query-free and fragment-free; a future provider that needs public query fields
  requires an explicit canonical allowlist instead of a credential-name
  blacklist;
- normalized `fen`, redundant and checked `side_to_move`, and a non-empty UCI
  `solution_uci` line;
- declared `themes` and evidence slots keyed only by those declared themes;
- optional `engine_evidence` with run ID, engine name, binary SHA-256, adapter
  version, source position index, and explicit analysis parameters;
- `validation_evidence`, which is mandatory only after engine validation;
- finite JSON-number `difficulty_features`, including exact `solution_plies`.

Difficulty features are observations, not labels. Values must arrive as JSON
integers or floats; booleans and numeric strings are rejected. V1 rejects
feature keys such as `difficulty`, `rating`, and `solve_probability`. An engine
evaluation swing, legal-move count, material count, or mate distance may be
preserved, but no rule silently turns one of those values into “easy” or
“hard.”

The sanitized fixture
`tests/fixtures/puzzle_candidates_v1.jsonl` contains the same synthetic puzzle
in candidate and engine-validated states.

## Attempt records

`esports-probability-lab/puzzle-attempt/v1` is a separate JSONL record. It pins
both the puzzle dedupe identity and the exact validated record version. It also
records a solver ID, session ID, UTC start and outcome-observation times,
`solved` or `failed`, optional duration, wrong-move and hint counts, reveal
state, and string metadata.

An attempt has no “unknown” outcome. Incomplete sessions are not training
records. A revealed solution cannot be marked solved. These rules prevent
abandoned sessions, engine demonstrations, or missing data from becoming
invented success labels.

`logical_attempt_id` hashes solver ID, session ID, puzzle ID, and UTC start.
`attempt_id` separately hashes the complete observed record. Exact repeats are
idempotent, but two different records—especially `solved` and `failed`—for one
logical attempt are rejected during import, export, and model fitting. V1 has
no correction-version policy, so a conflict cannot silently contribute two
training labels.

`load_puzzle_jsonl` / `dump_puzzle_jsonl` and
`load_attempt_jsonl` / `dump_attempt_jsonl` are strict, deterministic, and
idempotent for exact duplicate record identities. The import boundary rejects
unknown fields, unknown schema versions, duplicate object keys at any nesting
level, invalid FEN/UCI syntax, non-finite or incorrectly typed numbers,
oversized lines, aggregate inputs larger than 64 MiB, and tampered semantic
identities. Path readers use bounded binary `readline` before UTF-8 decoding, so
a line exceeding 1 MiB is never read or decoded in full. The `TextIO` API uses
bounded 64 KiB character reads for `StringIO` and other correctly behaved text
streams, and applies the aggregate budget to their UTF-8 representation. The
parser does not claim to be a legal chess engine; engine validation remains a
separate stage.

## Solve-probability baseline

`EmpiricalPuzzleSolveModel` is scoped to one `solver_id`. It refuses to train
without that solver's observed attempts and refuses attempts pinned to
candidate-only records.

The global probability is the observed solve count with an explicit uniform
Beta prior:

```text
global_p = (solves + 1) / (attempts + 2)
```

For a target puzzle, v1 finds prior attempts sharing at least one declared
theme or the exact solution length. Each attempt is counted once even if it
shares multiple features. Its empirical count is shrunk toward `global_p` by
the configured prior strength:

```text
solve_p = (matching_solves + prior_strength * global_p)
          / (matching_attempts + prior_strength)
```

With no matching attempt, the estimate is `global_p`. This is intentionally a
small auditable baseline, not a claim that solution length and theme fully
explain puzzle difficulty. The estimate includes its model identity, training
count, matching attempt IDs, and shared feature tokens.

V1 treats a hint-assisted completion as the recorded outcome `solved`; the hint
count remains explicit for later stratified models. It therefore estimates the
solver's completion rate under the observed mixture of hint policies, not a
separate unaided-solve rate. A fully revealed solution remains ineligible for a
solved label.

`walk_forward_puzzle_calibration` evaluates each attempt using only outcomes
observed strictly before that attempt began. Overlapping attempts are excluded
from one another's training data. It reports binary Brier score, log loss, and
fixed-width calibration bins. The implementation advances an observation-time
cursor and incremental feature masks instead of refitting and rescanning every
earlier attempt for every target; its probabilities and evidence identities are
identical to the direct-prefix calculation. This is an honest personal-history
diagnostic; it is not a universal puzzle rating, population study, or betting
edge.

## Tactical-extractor handoff

The extraction workstream can emit a plain mapping with the v1 fields. It does
not need to import the extractor's internal engine or game classes. At minimum,
the planner must map:

- preserved game acquisition identity/hash into `source_game`;
- evaluated position index into both `source_game.source_ply` and the engine
  reference's `source_position_index` according to its documented indexing
  convention;
- engine run identity, binary hash, adapter version, and fixed analysis
  parameters into `engine_evidence`;
- candidate FEN, active side, proposed full UCI line, numeric observations,
  and any rule-derived themes/evidence into their corresponding fields.

An extractor that has only proposed a position should emit `candidate`. The
two-stage tactical pipeline is also a deterministic validator: its larger
fixed-node pass records the before/after evaluations, best move, full PV,
threshold result, and explicit reason. `export-tactical-puzzles` can therefore
emit `engine_validated` directly, but only for those deep-validated rows and
only after rechecking that the PV begins with the recorded best move, the best
move differs from the played move, and the reason agrees with the numeric
evidence. The reason is retained in `validation_evidence`; importing a record
alone never promotes it.

This adapter declares no themes and assigns no human difficulty. Its numeric
features are the observed deep engine loss/mate values, depths, node counts,
and solution length. Exact source provenance is either a bundle-validated
Chess.com acquisition plus its normalized game mapping, or the
content-addressed local tactical PGN and its first-preservation timestamp.
