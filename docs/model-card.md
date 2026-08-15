# Model card: Davidson-Elo baseline v1

## Purpose

This is a transparent W/D/L baseline for exercising chronological evaluation
and calibration mechanics. Chess is useful because outcomes and rating concepts
are simple enough to audit. It is a test bed for the pipeline, not a claim that
Elo alone is a strong chess predictor or that chess results transfer directly
to esports.

## Formula

For side-A rating \(R_A\), side-B rating \(R_B\), explicit side-A advantage
\(h\), rating scale \(s\), and Davidson draw parameter \(nu\):

```text
d = R_A - R_B + h
x = ln(10) * d / (2s)
w_A = exp(x)
w_D = 2nu
w_B = exp(-x)
Z = w_A + w_D + w_B
P(A win) = w_A / Z
P(draw)  = w_D / Z
P(B win) = w_B / Z
```

The implementation evaluates this as a stable softmax to avoid overflow. The
default parameters are an initial rating of 1500, scale 400, update factor 20,
side-A/White advantage 35 rating points, and draw parameter 0.6. These are
visible starting values, not fitted estimates.

After observing an outcome, side A receives score 1, 0.5, or 0. Its expected
score is `P(A win) + 0.5 * P(draw)`. The zero-sum update is:

```text
delta = K * (actual_score - expected_score)
R_A' = R_A + delta
R_B' = R_B - delta
```

## Evaluation

- Multiclass Brier score is the unscaled sum of squared error across the three
  outcomes, with range 0 through 2.
- Log loss is `-ln(max(1e-15, probability_of_actual_outcome))`; the floor makes
  the value finite and explicitly bounded.
- Accuracy uses deterministic outcome order A win, draw, B win to break exact
  probability ties.
- Calibration is reported one-vs-rest for each outcome with fixed-width bins.
  Empty bins remain visible.

## Assumptions and limitations

- One scalar rating represents all relevant competitor strength.
- Parameters are not fitted or validated on a real corpus.
- Color advantage and draw tendency are constant across players and time.
- The update ignores opening, time control, tournament format, fatigue, and
  rating uncertainty.
- Synthetic fixtures cannot demonstrate calibration or generalization.
- Retrospective PGN chronology is not live evidence availability.
- There is no market probability, price, expected value, bankroll, or execution
  logic. The output must not be interpreted as betting advice.

For esports, the rating baseline should remain a benchmark while separately
versioned models add only pre-match roster, map, veto, patch, travel, and form
evidence with independently verified availability timestamps.
