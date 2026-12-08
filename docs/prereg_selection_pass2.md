# Preregistration: selection experiment, pass 2

We commit this file before any pass-2 run and do not edit it afterward. The
results section in `docs/baselines.md` scores each prediction against this
text. A prediction is scored as held only if every condition in it holds;
otherwise it is scored as failed, with the failing condition named.

**Why a second pass.** The first pass is the section headed "Selection
discipline, part 2" in `docs/baselines.md` (part 2 of the World Series
analysis, not of this experiment). It had six defects:
- Several tuned values landed on the end of their grid.
- Calibration was reported as a single worst-bin deviation with no ECE.
- The MLB embargo removed one day of games before a refit that happens
  every 7 days, so it could barely change the training set.
- The MLB scaled arm was gated on point estimates.
- The NFL ridge had no recalibration while the ensemble it was compared
  with did.
- Seven MLB Kalshi prices logged after first pitch entered the market
  comparison.

This pass fixes those and adds stability selection and an entropy-based
measure of model disagreement. We wrote the predictions below after seeing
the first pass's results, so they ask whether those results hold up under
the corrected method; they are not new hypotheses.

## Terms

- **Margin NLL:** the Gaussian negative log-likelihood of the final margin
  (runs or points) under the model's predicted mean mu and SD sigma,
  averaged per game. **Log loss:** the binary negative log-likelihood of
  the home team winning, averaged per game.
- **p_home** = Phi(mu / (c sigma)), with Phi the standard normal CDF and c
  the recalibration scale.
- **Live set (MLB):** the 17 `feature_cols` in `data/mlb/model_config.json`.
  **Tier A:** the live set minus the starter and bullpen columns in
  `PITCHER_COLS`. **NFL set:** the 12 `V3_COLS` in `src/nfl/rundown.py`.
- **Current arm and scaled arm:** the same feature set, raw and with each
  performance differential divided by its causal season SD
  (`src/core/season_scale.py`, unchanged from pass 1). Every arm is tuned
  and recalibrated separately.
- **Refit survival:** the share of walk-forward refits in which a feature's
  lasso coefficient is nonzero.
- **H(p):** the entropy of a win/loss outcome with probability p, in nats.

## Design

**Harness.** MLB tunes on the 2022 season and walks forward over 2023-2025,
refitting every 7 calendar days. NFL tunes on the 2020 season and walks
forward over 2021-2025, refitting every game week. Seasons are the season
labels in the data, not calendar years.

**Tuning order, for each arm.**
1. lam and half-life are searched jointly (every pair in the product of the
   two grids) and the pair with the lowest validation-season margin NLL is
   kept.
2. With those fixed, c is chosen by the lowest validation-season log loss.
3. If a pick sits on an end of its grid, that grid gets the extension points
   listed below and the search in that step is repeated once over the
   widened grid (for lam and half-life, over the full new product). A pick
   still on an end is reported as an end pick. A half-life of inf means no
   decay at all; it is the natural top of that grid and is reported as no
   decay rather than extended.

| Grid | Values | Low-end extension | High-end extension |
|---|---|---|---|
| MLB ridge lam | 1, 3, 10, 30, 100 | 0.1, 0.3 | 300, 1000 |
| MLB half-life (seasons) | 2, 4, 8, inf | 0.2, 0.5, 1 | none |
| NFL ridge lam | 10, 30, 100, 300, 1000 | 1, 3 | 3000, 10000 |
| NFL half-life (seasons) | 1, 2, 4, inf | 0.1, 0.2, 0.5 | none |
| c, both sports | 0.700 to 1.500 by 0.025 | 0.500 to 0.675 by 0.025 | 1.525 to 2.000 by 0.025 |
| MLB lasso alpha | 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2 | 1e-5, 2e-5, 5e-5 | 0.1, 0.2, 0.5 |
| NFL lasso alpha | 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.2, 0.5, 1, 2 | 1e-4, 3e-4 | 5, 10, 20 |

Lasso alpha is chosen by validation-season margin NLL, separately for the
unscaled and scaled feature sets. The lasso's season half-life stays at 4
(MLB) and 2 (NFL), as in pass 1.

**Confidence intervals.** Every CI is a 95% percentile bootstrap with 2,000
draws and seed 0. Each draw resamples season-weeks with replacement, pooled
across seasons, and the statistic is the total over sampled games divided by
the number of sampled games.

**Per-season scaling stage.** The scaled arm passes the gate only if all of
these hold:
- MLB only: its margin NLL and Brier are both lower than those of
  `home_always` and of `elo_lite`.
- In each tenth of p_home ([0, 0.1), [0.1, 0.2), and so on) holding at
  least 50 games, the mean p_home is within 0.10 of the observed home win
  rate, a strict inequality.
- With an embargo, the margin NLL rises by no more than 2%, measured as
  100 x (embargoed − plain) / plain. The embargo excludes from each refit's
  training data the games of the last 7 days for MLB (one refit interval;
  pass 1 used 1 day) and of the last game week for NFL (also one refit
  interval, as in pass 1). Both arms are run with and without it.
- New in pass 2: the per-game margin-NLL gain of the scaled arm over the
  current arm has a CI whose lower bound is above 0. Pass 1 compared point
  estimates.

The NFL deep ensemble is re-run on the scaled set if and only if the NFL
scaled ridge's gain CI has a lower bound above 0, whatever the other gate
conditions show.

**Calibration reported for every arm.**
- ECE and MCE in the hollance/reliability-diagrams convention. The predicted
  side is home when p_home > 0.5 and away otherwise, and its confidence is
  the probability given to that side. Confidence falls in [0.5, 1], so only
  the bins from (0.4, 0.5] upward can hold games: six of the ten
  equal-width bins.
- Log loss and Brier.
- The largest deviation over the p_home tenths above. We also report the
  game count of the smallest qualifying tenth and that tenth's binomial
  standard error.

**Lasso stage**, run on both the unscaled and scaled sets.
- Refit survival at half, one and two times the chosen alpha: MLB refits at
  the start of each 28-day block of 2023-2025, NFL at weeks 1 and 9 of each
  season 2021-2025. Every refit's coefficients are saved.
- Stability selection (Meinshausen and Buhlmann, 2010). For each test
  season, take every played game before that season's first game. Draw 100
  half-samples of whole season-weeks without replacement (seed 0), and fit
  the lasso at the chosen alpha with the same season-decay weights. A
  feature's selection probability pi is the share of the 100 fits in which
  its coefficient is nonzero. A feature counts as stable when pi >= 0.8.
  Their bound on the expected number of falsely selected features is
  q^2 / ((2 x 0.8 − 1) p), where q is the mean number of features selected
  per fit and p the number of features. We report it.

**Model-gap stage.**
- Pairs: the MLB live set against Tier A, and the NFL ridge (current arm)
  against the cached deep-ensemble predictions
  (`data/nfl/wf_ensemble_margins.csv`). Those predictions already carry
  `RECAL_SCALE`; the ensemble also gets its own c, chosen on 2020 as above
  and applied on top.
- Disagreement per game is the epistemic term of the two models taken as an
  equal-weight ensemble: H((p_a + p_b) / 2) − (H(p_a) + H(p_b)) / 2.
- Four samples, each cut into fifths of that term on its own:
  - MLB 2023-2025 games, graded on outcomes.
  - MLB 2026 games with a pre-game Kalshi price.
  - NFL 2021-2025 games with a Vegas closing moneyline.
  - NFL 2026 games with a pre-kickoff Kalshi price.
  Ties are broken by row order.
- 2026 predictions come from extending each walk-forward through 2026.
  The 2026 samples are frozen at games played on or before 2026-12-07.
- In each fifth we report the per-game difference in Brier between the two
  models of the pair, with its CI.
- Kalshi price per game: the last logged model run whose run timestamp is
  strictly earlier than the scheduled start (MLB `game_datetime_utc`, NFL
  `kick_iso`). Games with no such run are dropped. The market probability
  is ask_home / (ask_home + ask_away).
- Vegas probability: the closing-moneyline implied probabilities normalized
  to sum to 1.
- Paper ROI by fifth is reported but not tested. Kalshi: bet a side when
  the model's probability minus the ask minus the fee is at least 0.04.
  Vegas: bet a side when the model's probability exceeds the normalized
  close by at least 0.04, paid at the closing odds (`ops/backtest_nfl_ml.py`).

**Saved.** Per-game predictions for every arm and stage, every refit's lasso
coefficients, every stability draw's selections, and the reliability
figures.

## Predictions

Each row is one condition.

| # | Prediction |
|---|---|
| P1 | MLB: the scaled arm's margin-NLL gain CI contains 0. |
| P2 | MLB: the scaled arm fails the gate. |
| P3 | NFL: the scaled ridge's margin-NLL gain CI contains 0, so the ensemble is not re-run. |
| P4 | MLB: the scaled arm's ECE is within 0.01 of the current arm's. |
| P5 | NFL: the scaled ridge's ECE is within 0.01 of the current ridge's. |
| P6 | MLB: lam is 10 or less for both arms. |
| P7 | MLB: the lasso alpha is 0.002 or less for both the unscaled and scaled sets. |
| P8 | NFL: the lasso alpha is 0.2 or more for both the unscaled and scaled sets. |
| P9 | NFL, unscaled set: `kalman_diff`, `qb_fam_diff` and `off_rush_diff` have pi >= 0.8 before every test season. |
| P10 | NFL, unscaled set: `cpoe_diff` has pi < 0.5 before every test season. |
| P11 | MLB, unscaled set: before each test season, at least 14 of the 21 features have pi >= 0.8 (which ones may change by season). |
| P12 | In the top-disagreement fifth of each of the four model-gap samples, the Brier-difference CI contains 0. |
| P13 | MLB 2026, games with a pre-game Kalshi price: Kalshi's Brier is lower than both the live set's and Tier A's. |
| P14 | MLB: the 7-day embargo changes margin NLL by less than 0.5% in absolute value, for both arms. |
| P15 | NFL 2021-2025 games with a Vegas close: the recalibrated ridge's ECE is within 0.01 of the ensemble's. |

**Limits on what these can show.** P1, P3 and P12 predict that no
difference is detected. In a small sample, a CI that contains 0 is weak
support, so we report the width of every CI with its result. The top fifth
of the 2026 NFL Kalshi sample holds about 36 games, and P12 is expected to
hold there whatever the truth. P12 covers four intervals. We apply no
multiplicity correction, because widening them would only make P12 easier
to hold.
