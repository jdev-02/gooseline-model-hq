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

## Qualifying bar

Decided 2026-12-13. A market has proven it makes money only when it clears
this bar. The bar is fixed here before any 2027 data comes in and is not
loosened after the fact. The arithmetic is `src/core/qualify.py`; the report
is `uv run python -m ops.qualify_mlb`.

The bar is judged per market: one sport and one bet kind, for example MLB
totals. A market qualifies only when all five hold:

1. **Forward bets only.** A bet counts only if the system flagged it and it
   was logged with its price and timestamp before the game. Its result is
   computed at that price, after Kalshi fees, on a flat stake. Paper bets
   count. Backtests, in-game bets and human leans don't count.
2. **Frozen rules.** The window opens on a set date with the model config and
   thresholds frozen. Any change to features, thresholds or staking restarts
   the count for that market.
3. **Size.** At least 400 settled bets, spread over at least 3 calendar months.
4. **Profit.** ROI after fees must be at least 1.4 / sqrt(N): about +7% at 400
   bets, +5% at 800, +3.5% at 1,600. That is the 90% one-sided lower bound at
   a per-bet return SD of about 1.1. The most recent half of the bets must
   also be positive.
5. **Beats the close.** Mean closing-line value must be positive, and the
   lower end of its 95% interval must be above 0.

After a market qualifies, re-check it monthly, and stop if ROI over the
rolling last 200 bets goes negative.

**Definitions.**

- **Flagged:** the same rule the site uses to show a flag
  (`src/core/flags.py`, `strict=True`).
  - Moneyline: the HIGH VALUE verdict. It is set on the unrounded edge
    being above 4% and the price being no older than 15 minutes. The log
    rounds the edge to 3 decimals, so a logged 0.040 can be a flag.
  - Run line and totals: a call plus a logged edge strictly above 0.04.
  - Favorite no-cover is tracked under the same rule, though the site shows
    it as research only.

  Every flag counts, whatever tier the market is on that day. The tier is
  computed from this same record, so counting only BET and SMALL BET rows
  would be circular. Since 2026-12-14 the paper record behind the tiers
  (`ops/paper_trade.py`) uses the same pregame runs and the same rule, so
  the two agree bet for bet.
- **Forward (MLB):** the latest logged run strictly before scheduled first
  pitch (`games.csv` `game_datetime_utc`). A run logged at or after first
  pitch never counts. A game with no earlier run contributes nothing.
  Doubleheaders are separate games (`src/mlb/forward.py`).
- **Closing-line value:** in cents, on the side bought. The cost of that side
  at the last 1-minute Kalshi candle at or before first pitch, minus the
  price paid. A YES side's cost is the YES ask; a NO side's cost is 1 minus
  the YES bid. Positive means the bet beat the close. Candles come from
  Kalshi's public API after the game and are cached in
  `data/kalshi_close_cache.csv`.
- **Recent half:** bets dated on or after the middle distinct date. This is
  the same cut as the tier rule in `src/mlb/labels.py`.
- **Frozen:** `data/mlb/config_freeze.json` holds the sha256 of each live MLB
  config and the edge bar. Every rundown log row carries the `config_hash` it
  ran with. A bet counts only when its row's hash equals the manifest's and
  its date is on or after `window_start`. Rewriting the manifest
  (`uv run python -m src.mlb.freeze --write`) restarts the count.
- **Window:** `window_start` is null until Jon sets it, at Opening Day 2027.
  The 2026 forward month (8/29 to 9/27) is a pilot. It was not made under a
  frozen config and does not count (`ops.qualify_mlb --pilot`).
- **Totals:** judged pooled, overs and unders together. The report also
  shows each side for information.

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
