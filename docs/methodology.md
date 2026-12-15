# Methodology

Rules every model in this repo follows. The betting-system extensions were
first written for `crude-edge` and carried over unchanged; the NFL model is
David's original model (Bayesian ridge, Kalman ratings, deep ensemble) and sets
the pattern the MLB model copies.

## Source-of-truth principles

| Principle | Where it shows up |
|---|---|
| uv only, never pip/conda/venv directly | `pyproject.toml`, `uv sync`, `uv run` |
| `regression_report()` after every regression fit | `src/core/eval.py` |
| Scaler fit on train only | `LinearGaussianModel.fit` standardizes on train; `DeepEnsemble` likewise |
| RMSE=0 or R² near 1 = leakage red flag | `src/core/eval.py:assert_no_leakage` (MLB ceiling 0.60, see below) |
| Baseline first, then complexity | `src/{nfl,mlb}/baselines.py` + `docs/baselines.md` |
| Synthetic data only for plumbing tests | `tests/` never trains a model on real data |

## Extensions for a betting system

### 1. Walk-forward with embargo

`src/core/walkforward.py` refits on every game strictly before the test step
(`week` for NFL, `day_index` for MLB) and predicts that step. `refit_every`
reuses a fit for N steps to keep daily sports tractable; it is still causal.
`embargo_steps` drops the last k steps before the test step from training,
mirroring `src/core/splits.py`. Report the primary run and the embargo run;
if NLL degrades more than 2% under embargo, something inside a series is
leaking and the model does not ship until it is found.

### 2. Calibration before any probability is bet

- **Brier score** against the constant base-rate floor `p(1-p)`.
- **Reliability diagram**: no populated decile (n ≥ 50) may deviate more than
  0.10 from the diagonal. If it does, isotonic/Platt on the *validation*
  season only, never on test.
- `RECAL_SCALE` (a multiplier on sigma before Φ) is fit on the validation
  season by binary NLL and frozen.

If calibration cannot be made acceptable, the model is not safe to bet,
however well it ranks games.

## MLB-specific rules

- **Tune on 2022 only. Headline test 2023–2025. 2026 is partial and labeled so.**
- **Trainable game** = `abstractGameState == "Final"` and both scores present.
  Postponed/cancelled rows are dropped; suspended games keep only the
  resumption row (it carries the final score).
- **Leakage traps named:** `decisions` (W/L/SV) in the schedule payload is
  post-game and is never a feature. `leagueRecord` is confusable with the
  end-of-season record; form is derived from `result` in the causal loop
  instead. Park factors and the league FIP constant are expanding-window.
- **`assert_no_leakage(r2_ceiling=0.60)`**: a legitimate MLB run-differential
  model explains roughly 3–8% of variance. The default 0.999 ceiling would
  never fire on a broken model.
- **Narrative edge is not a feature.** It is applied to the predictive
  distribution at rundown time, bounded to ±1 run, and always widens sigma.
  Both streams are logged (`data/mlb/narrative/log.csv`) and scored
  separately.

## Forward record

The forward record is the evidence a market's edge is real: only picks the
system made before the game, at the price it saw, under settings locked in
advance, scored after fees and against the closing price. Backtests, in-game
picks and human leans are not part of it. The selection is
`src/mlb/forward.py`; closing quotes come from `src/core/kalshi.py`.

**Definitions.**

- **Flagged:** the same rule the site uses to show a flag
  (`src/core/flags.py`, `strict=True`).
  - Moneyline: the HIGH VALUE verdict. It is set on the unrounded edge
    being above 4% and the price being no older than 15 minutes. The log
    rounds the edge to 3 decimals, so a logged 0.040 can be a flag.
  - Run line and totals: a call plus a logged edge strictly above 0.04.
  - Favorite no-cover is tracked under the same rule, though the site shows
    it as research only.

  Every flag counts. Since 2026-12-14 the paper record (`ops/paper_trade.py`)
  uses the same pregame runs and the same rule, so the two agree pick for
  pick.
- **Forward (MLB):** the latest logged run strictly before scheduled first
  pitch (`games.csv` `game_datetime_utc`). A run logged at or after first
  pitch never counts. A game with no earlier run contributes nothing.
  Doubleheaders are separate games (`src/mlb/forward.py`).
- **Scored:** at the logged price, after Kalshi fees, on one flat unit per
  pick.
- **Closing-line value:** in cents, on the side bought. The cost of that side
  at the last 1-minute Kalshi candle at or before first pitch, minus the
  price paid. A YES side's cost is the YES ask; a NO side's cost is 1 minus
  the YES bid. Positive means the pick beat the close. Candles come from
  Kalshi's public API after the game and are cached in
  `data/kalshi_close_cache.csv`.
- **Recent half:** picks dated on or after the middle distinct date
  (`src/core/metrics.py`).
- **Locked settings:** `data/mlb/config_freeze.json` holds the sha256 of each
  live MLB config and the edge bar. Every rundown log row carries the
  `config_hash` it ran with. A pick counts only when its row's hash equals
  the manifest's and its date is on or after `window_start`. Rewriting the
  manifest (`uv run python -m src.mlb.freeze --write`) restarts the count.
  The 2026 forward month (8/29 to 9/27) was not made under locked settings
  and is a pilot.
- **Published after settlement:** the public page and the public logs show a
  pick only once its game is final.

**Why backtests don't count.** A historic replay is more optimistic than
the live system in ways a forward log is not:

- Historic probable pitchers match the actual starters in about 99.9% of
  games, so a replay never sees a late scratch.
- Training uses the observed game-time weather; a live run uses a forecast.
- Doubleheader game 2 is built after game 1's result is known; the live
  morning run builds it before.
- The moneyline market backtest (`ops/backtest_mlb_market.py`) keeps the
  last logged run per game without checking it came before first pitch.

## Anti-patterns this repo will not repeat

- Synthetic data for training (the deleted `add_consensus()` in the old
  crude-edge made a backtest meaningless).
- Reporting a metric that was not produced by the harness in this repo.
- A full-sample park factor or season-average stat used as a pre-game feature.
