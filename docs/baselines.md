# Baselines

The named floors every model must beat on the walk-forward harness. No model
advances unless it beats both on NLL **and** Brier, with every populated
calibration decile within 0.10. If it does not, investigate features, not
hyperparameters, and do not add another block as a rescue.

## MLB

Defined in `src/mlb/baselines.py`. Walk-forward 2023–2025 (7,289 games),
each season's baseline fit on strictly prior seasons.

| Name | Definition |
|---|---|
| `home_always` | `mu = mean(result)` on train; `p_home = P(home win)` on train |
| `elo_lite` | Elo on wins, K=4, home edge 24 Elo points; one OLS scale from Elo gap to run margin |
| `market_implied` | de-vigged Kalshi mid, 2026-forward only where a price was logged (the ceiling) |

### Results

Produced by `uv run python -m src.mlb.run_phase0`, written to
`figures/mlb/phase0/phase0_results.csv`.

| Model | Games | NLL | RMSE (runs) | Brier | Max calib. dev. | Beats home_always | Beats elo_lite |
|---|---|---|---|---|---|---|---|
| home_always | 7289 | 2.9255 | 4.511 | 0.2496 | 0.019 | — | — |
| elo_lite | 7289 | 2.9129 | 4.454 | 0.2445 | — | yes | — |
| linear, Tier A (schedule-only features, quick Kalman grid) | 7289 | 2.9090 | 4.437 | 0.2449 | 0.062 | yes | NLL yes, Brier **no** (0.2449 vs 0.2445) |
| linear, Tier A + pitcher block (boxscores 2021–2026, train from 2015) | 7289 | 2.9076 | 4.431 | 0.2438 | 0.071 | yes | yes |
| **linear, Tier A + pitcher block, train from 2008** (boxscores 2008–2026) | 7289 | **2.9075** | **4.429** | **0.2436** | **0.064** | **yes** | **yes** |

Embargo check: NLL 2.9075 with `embargo_steps=1` vs 2.9076 without. No
within-series leakage signal. `assert_no_leakage(r2_ceiling=0.60)` passed on
every fold (R² = 0.035).

Frozen config (`data/mlb/model_config.json`, 2026-08-27, train from 2008):
Kalman `obs_var=19, step_q=0.001, season_inflate=0.1, season_revert=0.75`
(HFA learned at 0.04 runs); ridge `lam=10`, season half-life 4.0;
`RECAL_SCALE=0.90`.

Reading: the gate passes, narrowly. The pitcher block is worth about 0.0011
Brier over the schedule-only model; extending training history from 2015 back
to 2008 (with boxscores throughout) adds another 0.0002 and tightens
calibration from 0.071 to 0.064. On a 4.4-run sigma that is a real but small
edge, and it is the reason most cards on the site are passes. StatsAPI
boxscores are reliable back to 2008; 2008 is now the floor of the training
set.

## NFL

David's model. Walk-forward 2021–2025 season tables live on the site's Track
Record tab (`src/site/nfl_site.py:history_tables`).

### Against the market (`ops/backtest_nfl_ml.py`, run 2026-09-10)

The Track Record tab reports the model picks winners 63.9% of the time. That
is not the bettor's question. The bettor's question is whether the model's
disagreements with the market's *price* make money. Paper-traded against the
de-vigged Vegas closing moneyline, $15 flat, betting every game where the
model's win probability beat the market by the threshold:

| Slice | Bets | Win % | ROI |
|---|---|---|---|
| 2021 | 182 | 35.2% | −5.2% |
| 2022 | 169 | 32.5% | −19.5% |
| 2023 | 165 | 33.3% | −11.3% |
| 2024 | 179 | 36.3% | −19.2% |
| 2025 | 176 | 40.3% | −6.4% |
| **All, edge ≥ 4%** | **871** | **35.6%** | **−12.3%** |
| edge ≥ 8% | 474 | 36.3% | −6.6% |
| edge ≥ 12% | 240 | 35.8% | −4.4% |
| edge ≥ 20% | 58 | 37.9% | +1.1% |
| model backs the favorite | 170 | 61.2% | −4.5% |
| model backs the underdog | 701 | 29.4% | −14.1% |
| week 1 | 55 | 41.8% | −8.3% |
| weeks 5+ | 650 | 34.0% | −13.3% |

Every season negative. Every threshold below 20% negative. Every week
negative. Against the spread the same walk-forward shows 49.2% (breakeven
52.4%). The favorite row is the cleanest reading: −4.5% is the vig, meaning
when the model backs a favorite it carries no information the price does
not already hold. The underdog row is where the money goes: the model
systematically overrates underdogs, and 701 of its 871 flags are underdogs.

**Verdict: the NFL model does not beat the market on any tested market.**
By this repo's own rule it has not passed its gate, and its HIGH VALUE
badges should not be read as bets until something changes that.

What this does *not* say: it does not say the model is badly built. Picking
64% of winners with public data is competent. It says the market is better,
which is the normal finding for public-data NFL models and the reason the
methodology insists on this test before any probability is bet.

### Ensemble check (`ops/backtest_nfl_ml_ensemble.py --season 2025`, run 2026-09-10)

The table above walks forward the linear model, because `history_tables`
uses it as a fast proxy. The live badges come from the deep ensemble. Walked
forward over 2025 alone (272 games, refit weekly):

| Slice | Bets | Win % | ROI |
|---|---|---|---|
| edge ≥ 4% | 189 | 38.6% | **−17.5%** |
| edge ≥ 8% | 110 | 37.3% | −20.0% |
| edge ≥ 12% | 61 | 42.6% | −5.1% |
| backs the favorite | 65 | 60.0% | −10.4% |
| backs the underdog | 124 | 27.4% | −21.2% |

The ensemble is worse than the linear proxy on every slice (linear 2025:
−6.4%). The nonlinearity buys confidence, not information. Caveat closed:
the model that produces the site's verdicts does not beat the market.

### Does the model add anything to the market? (`ops/experiment_nfl_market_blend.py`)

Blend `a*model + (1-a)*market` and find the `a` that minimises Brier. If it is
zero, the model carries no information the price does not already hold.

| | Brier |
|---|---|
| Vegas alone (a=0) | **0.2118** |
| model alone (a=1) | 0.2215 |
| best blend, pooled | a = **0.0** |
| best blend, walk-forward (choose a on prior seasons) | a* -> 0.00 by 2024; market wins every season |

Calibration by market bucket shows the mechanism. Where Vegas says 23%, home
teams win 23% and the model says 31%. Where Vegas says 78%, they win 80% and
the model says 73%. **The model is shrunk toward 50/50**; every disagreement
it has with the market is "this game is closer than you think", and it is
wrong. That is not a tuning problem. The feature set does not contain
information Vegas lacks, and no reweighting of it will. An NFL edge would
need new inputs (injury reports, weather, line movement), not a better fit.

Kalshi tracks Vegas within about 1.2 cents on NFL moneylines (max 3.3c over
week 1, 2026), so there is no Kalshi-specific mispricing to exploit either.

### Weather layer, issue #26 (`ops/backtest_nfl_weather_layer.py`, run 2026-12-07)

The section above says an NFL edge would need new inputs, weather among them.
This tests weather as a separate adjustment applied after the margin model,
whose features and fit stay as they were. The margin model here is the deep
ensemble the rundown runs live, and its win probability is called the base
below. We fixed four terms before looking at any result: rain × run game,
wind × deep passing, cold × pass-heavy offense and rain × ball security. The
same rule settled the one open choice in advance, whether the wind term reads
sustained wind or gusts, by taking whichever fit the 2014-2021 tuning seasons
better. Each term multiplies a weather reading by a home-minus-away matchup
trait, with no intercept and no rescaling, so a roofed game contributes zero
and an outdoor game contributes only when it is wet, windy or colder than
70°F. The rain reading is log(1 + mm of rain), wind is in mph, and cold is
degrees below 70°F divided by 10. OLS fits the terms to the base model's
walk-forward residuals (actual home margin minus predicted margin) over
2012-2026, refitting every week.

**Inputs.** Weather comes from Open-Meteo's ERA5 reanalysis for every outdoor
home game from 2010 through 2026-12-01, 3,008 games. Temperature and wind are
averaged from kickoff to three hours later, and rain is summed over the same
window. games.csv also carries a stadium-reported temperature for 2,830 of
those games; on them the two sources agree at r = 0.977, with no season below
0.958. When the play-by-play weather text mentions rain or snow, ERA5 shows at
least 0.5 mm 77% of the time, against 9% when the text is silent. The
run-game trait is the margin model's own rushing EPA differential. The other
three are exponentially weighted moving averages with an 8-game half-life,
built from nflverse play-by-play and lagged so a game never sees itself: air
yards per attempt for deep passing, pass rate over expected for pass-heavy
offense, and giveaways (fumbles plus interceptions) per play for ball
security.

**Selection, tuning seasons 2014-2021** (2,064 games, 1,473 outdoor). The
first fit trains on 2012-2013, so selection starts in 2014. The table gives
each term's change in out-of-sample Gaussian NLL per game, where a positive
number means a better fit, with a 95% CI from resampling whole weeks. A term
keeps a weight only when the fit lost by removing it from the full set has a
CI that excludes zero.

| Term | Alone vs base | Fit lost when removed | Weight |
|---|---|---|---|
| rain × run game | −0.0006 [−0.0052, +0.0048] | −0.0002 [−0.0052, +0.0055] | 0 |
| wind × deep passing (gusts) | −0.0012 [−0.0027, +0.0003] | −0.0010 [−0.0024, +0.0002] | 0 |
| cold × pass-heavy offense | −0.0004 [−0.0013, +0.0004] | −0.0003 [−0.0011, +0.0004] | 0 |
| rain × ball security | −0.0001 [−0.0006, +0.0005] | +0.0003 [−0.0011, +0.0017] | 0 |
| all four together | −0.0018 [−0.0075, +0.0041] | | |

On its own, every term makes the out-of-sample fit slightly worse. Rain × ball
security is the one term whose removal costs any fit, +0.0003, but its CI
includes zero, so it fails the rule like the rest. Gusts beat sustained wind
by a hair (−0.0018 against −0.0019 for all four terms). Run on the ridge
model's residuals instead, the same selection also gives every term zero.

**Sigma.** A second test let weather widen the margin distribution: the
model's standard deviation, sigma, was multiplied by exp(γ·w), where w is the
rain reading or sustained wind in mph and γ is fitted by maximum likelihood.
Letting sigma move this way lowered the out-of-sample fit for both, −0.0014
[−0.0045, +0.0019] per game for rain and −0.0034 [−0.0084, +0.0021] for wind,
so sigma stays fixed. David's upstream repo (`HowlsCastle97/nfl-model-hq`)
found that letting temperature and wind widen sigma did not help its totals
model either.

**Market check** (2012-2021). This asks whether Vegas already prices the
terms. How far each final home margin landed from the Vegas spread is
regressed on the four terms. For three terms the CI spans zero. Rain × ball
security comes out at −107 [−205, −10] points of margin per unit of the term,
where a unit is log(1 + mm of rain) times the home-minus-away giveaway-per-play
gap. In a typical wet game a one-standard-deviation gap is worth about 2
points, with the more turnover-prone home team falling short of the line.
Against the base model's miss the same coefficient is −75 [−187, +24]. Four
terms checked against two references, Vegas and the model, make eight
intervals, and if those were independent, at least one would exclude zero by
chance about a third of the time. We are keeping the rain and giveaway
pairing as a lead for a later study, and no weight rides on it.

**Holdout 2022-2025** (1,087 games), first examined after the selection was
frozen. The selected layer has no terms and so matches the base exactly. To
show what the terms would have done, the table also forces all four in, with
OLS refitted every week on all earlier games:

| | Base | All four terms | Vegas |
|---|---|---|---|
| Brier | 0.2220 | 0.2219 | **0.2102** |
| Moneyline vs Vegas, edge ≥ 4% | 708 bets, −8.7% | 720 bets, −9.9% | |
| Spread, flagged bets at −110 | 544 bets, −4.9% | 555 bets, −3.7% | |
| Best blend weight on the model | 0.00 | 0.00 | |

On outdoor games alone (695), Brier is 0.2245 for both, and moneyline return
drops from −1.9% at base to −4.2% with the terms. The holdout uses observed
weather, which is more accurate than the forecasts the layer receives live,
and even with that advantage the terms lower the moneyline return.

**2026 at Kalshi** (168 games, priced at the Kalshi ask the daily rundown
logged before each kickoff): the base loses 9.8% on 94 bets. The layer picks
those same 94 bets at the same −9.8%, since it changes no probability.

**Result.** Every weight ships at zero, stored in
`data/nfl/weather_layer.json`. For each game the rundown logs the forecast and
an adjusted probability that currently equals the base, and the game card says
weather has shown no measurable effect. Until a term earns a weight, the
BET/PASS decision reads only the base probability. Re-running the script
refits everything, and a term gets a weight only by meeting the selection
rule above.

### MLB moneyline against Kalshi (`ops/backtest_mlb_market.py`, run 2026-09-11)

Every game the daily run priced since 2026-08-27, not just the flagged ones,
against the live Kalshi ask it was priced at, settled by `settle_log.py`.
166 games. This is the market the model actually bets, so it is the test
that matters; the Elo gate above only showed the model knows *something*.

| | Brier |
|---|---|
| Kalshi alone (a=0) | **0.2397** |
| model alone (a=1) | 0.2464 |
| best blend weight on the model | **0.00** (pooled and on an honest first-half/second-half split) |

| Paper trade, $15 flat, after fee | Bets | Win % | ROI |
|---|---|---|---|
| edge ≥ 4% (the HIGH VALUE rule) | 46 | 34.8% | **−20.3%** |
| edge ≥ 8% | 11 | 18.2% | −47.2% |
| backs the underdog (≥ 4%) | 40 | 32.5% | −22.2% |

The ROI gets *worse* as the threshold rises: the more the model disagrees
with Kalshi, the more wrong it is. Same shape as the NFL result, same
mechanism — where Kalshi says 69% the model says 61%; where Kalshi says 60%
the model says 55%. Shrunk toward 50/50, over-rating underdogs.

`ops/paper_trade.py` (the site's Live Bet Performance section) agrees to the
bet: 46 bets, 34.8%, −20.3%. The +24.6% it showed on 2026-09-03 was 17 bets.

**Verdict: the MLB moneyline model does not beat Kalshi either.** Same
disease as NFL, same conclusion: the moneyline feature set is exhausted.

 the MLB gate above compared against Elo and
home-always baselines, not against the market, because `games.csv` for MLB
carries no historical odds. MLB's only market evidence is the live paper
trade since 2026-08-27, which is positive but small. MLB is unproven against
the market, not proven; running this same backtest for MLB needs a
historical-odds source and is the next thing to do.

### MLB totals against Kalshi (`ops/backtest_mlb_totals_market.py`, run 2026-09-11)

The only market in either sport where the model has not been shown to be
worse than the price. 85 games with both a model and a Kalshi quote.

| Line | Brier, pooled | Brier, 2nd half only | ≥4% paper, pooled | ≥4% paper, 2nd half |
|---|---|---|---|---|
| O/U 7.5 | model 0.2357 < Kalshi 0.2375 | **Kalshi** 0.2323 < model 0.2360 | 26 bets, +10.3% | 12 bets, −23.3% |
| O/U 8.5 | model 0.2398 < Kalshi 0.2439 | **Kalshi** 0.2449 < model 0.2455 | 29 bets, +2.9% | 11 bets, +3.7% |
| O/U 9.5 | Kalshi 0.2273 < model 0.2285 | Kalshi 0.2301 < model 0.2322 | 22 bets, +25.1% | 8 bets, +30.9% |

Read carefully: the pooled Brier advantage at 7.5 and 8.5 is carried
entirely by the first 37 games and **does not replicate on the second 48**,
where Kalshi wins at every line. The positive paper ROIs sit on 8–29 bets
and swing from −100% to +54% as the threshold moves, which is what noise
looks like. One mildly consistent lean: when the model says UNDER, the
over hits 2–4 points less often than Kalshi implies, at all three lines.

**Caveat found 2026-09-15 (code review):** every UNDER edge in this table
was priced as `1 - over_ask`. A NO contract costs `1 - over_bid`, so the
UNDER side was overstated by the full bid-ask spread (typically 2–6¢), and
the "model says UNDER" rows above are inflated by that amount. The rundown
now prices the under off the bid and logs `mkt_under_X`; this backtest
must be re-run against bid-priced unders (the snapshot db carries bids)
before the totals result is quoted again. The OVER rows are unaffected.

### Totals against Kalshi, under priced off the bid (re-run 2026-09-15, 145 games)

| Line | Brier, pooled | ≥4% paper, under off bid | 1st half | 2nd half |
|---|---|---|---|---|
| O/U 7.5 | Kalshi 0.2326 = model 0.2326 | 37 bets, **−6.2%** | +3.6% | **−17.8%** |
| O/U 8.5 | **Kalshi** 0.2436 < model 0.2448 | 32 bets, +6.8% | +27.6% | **−20.0%** |
| O/U 9.5 | **Kalshi** 0.2449 < model 0.2468 | 35 bets, +7.6% | +31.2% | **−14.7%** |

At 145 games Kalshi's Brier is better at every line, and every line's
second half is negative. The pooled positive ROI is the first half, the
sample the idea was born on. The ask-priced version (the "old" line in the
script) flattered 7.5 by 10 points and the under side generally.

**Verdict: not alive.** No market in either sport has beaten Kalshi.
The site now says so by rule rather than by prose: a market shows BET only
when its live paper trade (`data/mlb/paper_trades.csv`) has ≥100 settled
bets, positive overall and positive over the most recent half
(`src/mlb/labels.py`); SMALL BET (half a unit) is the same test on ≥20 bets;
everything else the model flags is PASS, shown with the market's record on
the card so the disagreement is visible but not acted on. Totals at
79 settled bets (+1.9%, recent +4.0%) is SMALL BET. It is not
bettable on 85 games. It needs several hundred, and it needs the inputs
that actually move totals and that the market may under-price: home-plate
umpire, weather and wind at outdoor parks, posted lineups. Those are the
research direction; nothing else in this file is.

### Late-season totals: Over calls get overconfident (`ops/experiment_late_season.py`, run 2026-09-24)

User's instinct, checked rather than taken on faith: late September has
teams locked into (or out of) playoff seeding, and games stop being played
at full effort — division winners rest starters, eliminated teams run out
call-ups, bullpens get emptied for evaluation rather than the win. None of
that is a feature this model sees. Split 2023-2025 held-out predictions
from the exact frozen configs the site runs (moneyline and the negative-
binomial totals model) into the last 14 days of each season's own schedule
vs. everything earlier:

| Market | Window | n | Brier | Actual rate | Model rate |
|---|---|---|---|---|---|
| Moneyline | early | 6754 | 0.2439 | 53.0% home | 50.7% home |
| Moneyline | last 14 days | 535 | 0.2392 | 50.5% home | 51.2% home |
| Total O/U 7.5 | early | 6754 | 0.2469 | 57.6% over | 59.2% over |
| Total O/U 7.5 | last 14 days | 535 | **0.2617** | **52.2% over** | **61.5% over** |
| Total O/U 8.5 | early | 6754 | 0.2530 | 50.5% over | 49.9% over |
| Total O/U 8.5 | last 14 days | 535 | **0.2579** | **43.2% over** | **52.3% over** |
| Total O/U 9.5 | early | 6754 | 0.2437 | 40.2% over | 41.1% over |
| Total O/U 9.5 | last 14 days | 535 | 0.2395 | 35.9% over | 43.5% over |

Moneyline shows no late-season effect (if anything, marginally better —
535 games is a small, noisy sample either way). **Totals shows a real,
directional failure**: at every line, the real over-rate drops 5–9 points
in the last two weeks of the season while the model's own stated P(over)
goes *up* or holds flat — the model does not adjust for lower-scoring
late-season baseball, and at 7.5/8.5 the Brier cost is well above sampling
noise. The miscalibration has a direction: it is specifically Over calls
that get overconfident, not Under calls.

**Fix shipped same day**: `rundown.py` logs `days_before_season_end` on
every row (last day of that season's own schedule minus the game's date,
so it needs no external clinch/elimination data). `labels.py` caps any
Over total call inside that window one tier down (BET → SMALL BET → PASS)
regardless of the market's aggregate record, and the card's "why" sentence
says so specifically rather than quoting the generic market record. Under
calls in the same window are untouched — nothing here shows they are
harmed, and by the same asymmetry they may be mildly *underconfident*, an
open question for after the season. `LATE_SEASON_DAYS = 14` is a proxy for
"seeding is mostly decided," not a reconstructed clinch date; a sharper
version (per-team, from actual standings) is future work.

### Totals: umpire and weather (`ops/run_totals.py`, run 2026-09-11)

StatsAPI's schedule hydrates the home-plate umpire and game-time weather
for every game back to 2008 (44,631 games; umpire and temperature 100%,
wind ≥ 93%). Walk-forward 2023–2025, negative binomial, against the
park-adjusted floor:

| Feature set | Brier @7.5 | Brier @8.5 | Brier @9.5 | RMSE | count NLL |
|---|---|---|---|---|---|
| park_adjusted_mean (floor) | — | 0.2499 | — | 4.482 | — |
| previous set (pitchers, park, form) | 0.2424 | 0.2485 | 0.2377 | 4.465 | 2.8633 |
| + umpire + temperature + wind + roof | 0.2416 | 0.2475 | 0.2366 | 4.452 | 2.8605 |
| − umpire | 0.2416 | 0.2476 | 0.2367 | 4.453 | 2.8607 |
| − temperature | 0.2424 | 0.2483 | 0.2376 | 4.463 | 2.8628 |
| − wind | 0.2417 | 0.2476 | 0.2367 | 4.453 | 2.8608 |

The margin over the floor went from 0.0014 to 0.0024 Brier, the first
feature addition to move this model since the pitcher block, and
**temperature is the whole of it**. The raw relationship is a monotone
two-run climb: open-roof games average 8.43 runs below 60°F and 10.56
above 90°F. Its standardised coefficient (+0.035) is second only to park
factor (+0.054). Wind and the umpire are each worth 0.0001, which is noise;
wind stays for its physical sign, the umpire is computed for study but not
shipped (`STUDY_COLS`), since the assignment is also not public until
lineups post, hours after the daily run.

Shipped set (`data/mlb/totals_config.json`): previous columns plus
`temp_c70`, `wind_out`, `roof_closed`. Gate PASS; every populated decile
within 0.049 at all three traded lines.

The inference problem: StatsAPI leaves the weather blank until about first
pitch, so the daily run would have priced every game at 70°F. The rundown
now takes game-hour temperature from the Open-Meteo forecast
(`src/mlb/weather.py`), falling back to the venue's month-of-year history
(R² 0.54 against the actual, residual 7.6°F vs 11.1°F raw) and treating a
venue that closes its roof in half or more of that month's games as closed.
The temperature the model used is written to the narrative log so the
forecast can be checked against the recorded value once the game settles.

What this does not say: it does not say the market misses temperature.
Every sportsbook prices weather. It says the model now has the input, and
the paper trade against Kalshi (`ops/backtest_mlb_totals_market.py`,
re-run nightly) is the only test of whether the price already holds it.

### Spread / run line, tracked live from 2026-09-15

Until 2026-09-15 the run line (MLB ±1.5) and the NFL spread were shown as a
probability with no Kalshi price, no logged bet and no live record, so a
claim like "the model went 5-1 on the spread" could not be checked. Both
rundowns now price the spread against Kalshi's actual "wins by over X.5"
contracts (`KXMLBSPREAD`, `KXNFLSPREAD`; NFL at the rung nearest the Vegas
line), on all four sides (a +line side is the NO of the opponent's −line
contract, costed at 1 − bid), log `spread_call` / `spread_edge` /
`spread_price`, and paper-trade it as its own market (`SPREAD`). The
record accrues under Live Bet Performance; the card word for the run line
is decided by that record like the other two markets.

### Totals ladder widened to 6.5–12.5 (2026-09-15)

Until this date the rundown priced three rungs, 7.5 / 8.5 / 9.5, which is
where Kalshi's main line sits on an ordinary night. Kalshi lists eleven
rungs (5.5–15.5) and at Coors Field the main line is 10.5 or 11.5, so the
model was pricing only the low tail there and flagging a long-shot Under
8.5 while never looking at the rung being traded. `TOTAL_LINES` is now
6.5–12.5 (the rungs listed on nearly every game; the outer tails stay out
because the count model is least trusted there and they are listed on a
minority of games). The pick is still the best fee-adjusted edge across
the ladder, and the card now says how often the model expects the pick to
win, what the price implies, and where the main line is when the pick sits
elsewhere. **Record continuity:** the 79-bet live totals record was earned
on the three-rung ladder; bets from here on can land on 6.5, 10.5, 11.5
or 12.5. The backtest (`ops/backtest_mlb_totals_market.py`) still evaluates
7.5–9.5 only; re-run it on the full ladder once the log has a month of
wide-ladder rows.

### Team skill block: offensive K%, ISO, staff K% (`ops/experiment_skill_feats.py`, run 2026-09-15)

A public analysis of World Series winners 2010–2025 (season z-scores, lasso
logistic, 15 positives in 450 team seasons) kept wRC+/xwOBA, starter
ERA/xERA, offensive strikeout rate, DRS/OAA, ISO and bullpen swinging-strike
rate. Three of those are free from the boxscores we already hold, so they
were built as per-team EWMAs in the causal feature loop (`SKILL_COLS` in
`src/mlb/features.py`: `off_k_diff` = opponent K/PA − own, `iso_diff`,
`pit_k_diff` = staff K/BF, all oriented positive-favors-home) and put
through the same gate as everything else: tune on 2022, walk forward
2023–2025 weekly refits, same frozen Kalman.

| Arm | NLL | RMSE | Brier | max calib dev |
|---|---|---|---|---|
| A. shipped set, ridge | 2.9071 | 4.428 | 0.2433 | 0.066 |
| B. A + skill, ridge | 2.9072 | 4.429 | 0.2434 | 0.073 |
| C. A + skill, lasso (α=0.002) | 2.9072 | 4.429 | 0.2435 | 0.077 |

The raw signal is there (correlation with home margin over 2015+:
`pit_k_diff` 0.14, `iso_diff` 0.11, `off_k_diff` 0.06) but it is already
carried by the Kalman rating, the FIP block and the form EWMAs; adding it
changes nothing at the fourth decimal and loosens calibration slightly.
The lasso arm, which is the method the source used, prunes to the same
answer. **Not shipped**: the columns are computed and tested
(`tests/test_mlb_skill_feats.py`) but stay out of `MLB_FEATURE_COLS`.

What that analysis found is a *season-level* ranking of who is built for
October, which is not the same question as who wins tonight, and the
market already knows both. The remaining candidates from it need new
ingest: xwOBA / xERA / OAA from Baseball Savant (a per-team-season CSV
export, cheap; per-game splits need the statcast search endpoint), and
bullpen swinging-strike rate needs pitch-level data. Neither is worth
building for the moneyline, which is dead on this feature set regardless;
the only place they could matter is totals, where xwOBA-against by the
probable starter is the one untested input. Logged as the next totals
experiment after lineups.

### Selection discipline, part 2: per-season scaling, lasso survival, model gap (`ops/experiment_mlb_selection.py`, `ops/experiment_nfl_selection.py`, run 2026-12-07)

The section above took three features and one lasso arm from the World Series
analysis. This runs the rest of its method on both margin models:
- normalizing features within each season
- an L1 (lasso) screen whose surviving features are tracked across many refits
- a test of whether disagreement between two models we already run tells us
  which one is right

Grading uses this repo's walk-forward harness. The analysis's own check
(whether each champion ranked in a model's top five) is not used. Nothing
here changes a live model.

We fixed the following before any run.

The analysis Z-scored each team metric within its season. Our features are
home-minus-away differences read from the same league state, so the league
mean cancels and centering would add only noise. The port therefore divides
by a season SD and does not center (`src/core/season_scale.py`):
- For a game on date d, the running variance comes from the n games of that
  season dated before d, so same-day games never see each other.
- That running variance is combined with the prior season's full variance,
  with weight n/(n + n0) on the running one. n0 is 500 games for MLB and 48
  for NFL, about three weeks of each.
- Only the performance differentials are scaled. `kalman_var`, rest, park,
  day/night, division, indoor and `qb_fam_diff` stay raw.

For the lasso, the 2022 season (MLB) and the 2020 season (NFL) picked one
alpha by out-of-sample NLL, and survival is reported at half, one and two
times that alpha. MLB refits at the start of every 28-day block of
2023-2025 (21 refits). NFL refits at weeks 1 and 9 of each season 2021-2025
(10 refits).

For the gap test, p_a and p_b are the two models' home win probabilities.
Games are split into fifths by |p_a − p_b|, and for each fifth we report
each model's Brier and the difference between them, with a 95% CI from
resampling whole weeks. The NFL ensemble would be re-run on scaled features
only if the ridge's NLL gain had a CI above zero.

Two terms used below:
- NLL is the Gaussian negative log-likelihood of the final margin, in runs
  or points, which is why it sits near 2.9 and 4.0 rather than 0.69.
- The embargo check refits with a one-step gap (one day for MLB, one week
  for NFL) and reports the change in NLL. The repo's rule is that a model
  does not ship if NLL degrades by more than 2%.

**Per-season scaling.** MLB uses the live 17-column set on the skill
block's harness: Kalman parameters frozen from `kalman_params.json`, lam
and half-life tuned on 2022, weekly walk-forward over 2023-2025. NFL uses
the ridge on `V3_COLS` over 2021-2025, the same span as the moneyline table
above. "Max calib. dev." is the largest |stated − observed| win rate over
probability deciles holding at least 50 games.

| | NLL | Brier | Max calib. dev. | Embargo NLL change | NLL gain over current, 95% CI |
|---|---|---|---|---|---|
| MLB, current | 2.9073 | 0.2436 | 0.073 | +0.00% | |
| MLB, scaled | 2.9073 | 0.2434 | 0.085 | +0.00% | +0.0000 [−0.0003, +0.0004] |
| NFL ridge, current | 3.9866 | 0.2215 | 0.116 | +0.01% | |
| NFL ridge, scaled | 3.9862 | 0.2214 | 0.120 | +0.01% | +0.0004 [−0.0006, +0.0015] |

MLB baselines on the same folds: `home_always` NLL 2.9255 and Brier 0.2492;
`elo_lite` NLL 2.9129 and Brier 0.2445.

The scaled MLB set meets the gate as written:
- it beats both baselines on NLL and Brier
- every decile is within 0.10
- the embargo check is flat
- it is lower than the current set on Brier by 0.0002 and on NLL by less
  than 0.0001

None of that rises above noise. The NLL gain's CI is centered on zero,
calibration loosens from 0.073 to 0.085, and the recalibration scale moves
from 0.88 to 0.80, meaning the scaled model's raw sigma is wider than its
errors warrant and has to be shrunk further. We have not switched the live
set to it; that would be a separate decision.

The scaled NFL ridge fails calibration, as does the current ridge, which
carries no recalibration. Its gain CI includes zero, so the ensemble re-run
did not trigger. Both ridges standardize each feature over the whole
training window, so per-season scaling can help only where a feature's
spread shifts from one season to the next. We did not measure those shifts
directly, and on these results scaling does not move either model beyond
noise.

**Lasso survival, MLB.** The screen covers 21 features: the 18 columns of
`MLB_FEATURE_COLS` (the live 17 plus `sp_short_il_diff`) and the three skill
columns from the section above. The 2022 season picked alpha = 0.002, the
lightest penalty in the grid. This conditions everything that follows: a
penalty this light zeroes very little, so survival here is weak evidence of
value. In the unscaled set, 17 features survive every refit at half that
alpha, 16 at the chosen alpha and 14 at double it, and no feature drops out
entirely at any of the three.

At the chosen alpha, five features survive 81 to 95% of refits and change
sign from one refit to another: `kalman_var`, `off_k_diff`,
`bp_workload_diff`, `rest_diff` and `rd_ewma_diff`. Every family survives
every refit.

We rank families by the mean over refits of their members' summed absolute
standardized coefficients:

| Family | Weight |
|---|---|
| team strength | 0.60 |
| rotation | 0.39 |
| run form | 0.34 |
| context | 0.16 |
| pitching skill (`pit_k_diff`) | 0.15 |
| contact (`iso_diff`, `off_k_diff`) | 0.11 |
| bullpen | 0.09 |

The scaled set gives the same order. `pit_k_diff` and `iso_diff` survive
every refit, yet adding them produced no out-of-sample gain in the section
above, which is what a light penalty would let through.

`sp_short_il_diff` also survives every refit, with a coefficient of 0.10,
and the live config leaves it out. On this harness the live 17-column set
scores Brier 0.2436 and the 18-column set from the skill experiment scored
0.2433. No CI was computed for that difference, so treat it as a lead.

**Lasso survival, NFL.** The screen covers the 12 `V3_COLS`. The 2020
season picked alpha = 0.2, the heaviest penalty in the grid, so the optimum
may prune harder than what is reported here.
- `kalman_diff`, `off_rush_diff` and `qb_fam_diff` survive every refit at
  half, one and two times that alpha.
- `cpoe_diff` survives no refit at the chosen alpha. `def_pass_diff`
  survives 1 of 10 (2 of 10 in the scaled set).
- At double the alpha, `kalman_var`, `def_pass_diff` and `div_game` also
  never survive.

Family weights on the same measure: team strength 3.27, quarterback 1.39,
point form 1.07, rushing 0.80, passing 0.31 and context 0.29. Of the two
efficiency families, passing (pass EPA for and against, plus CPOE) carries
less than half the weight of rushing (rush EPA for and against). Lasso
chooses among correlated columns, and the Kalman rating and point form were
not removed to test it, so this result is about passing once those two are
in the model.

**Model gap.** For MLB, Tier A is the live set minus the pitcher block (the
starter and bullpen columns in `PITCHER_COLS`). This is a column ablation,
not `run_phase0 --tier-a`, and it is compared with the full live set.

Over 2023-2025 (7,289 games), the Pearson correlation of |p_a − p_b| with
each model's absolute margin error is −0.004 for the full set and −0.003 for
Tier A. With this many games, a 95% band around zero is about ±0.023. In the
widest-gap fifth (|gap| from 0.033 to 0.173), the full set's Brier is lower
than Tier A's by 0.0012 [−0.0014, +0.0037], a CI that spans zero.

Against Kalshi in 2026 (396 games), probabilities come from the logged asks,
de-vigged as ask_home / (ask_home + ask_away). Brier is 0.2349 for Kalshi,
0.2371 for the full set and 0.2379 for Tier A. Paper ROI at a 4% edge after
fees runs from +51% to −39% across the fifths, on 21-25 bets each, with no
monotonic trend.

For NFL, the comparison is the ridge against the cached deep-ensemble
walk-forward. Over 2021-2025 with a Vegas close (1,359 games), the same
correlations are +0.006 and +0.016, inside a 95% band of about ±0.053. In
the widest-gap fifth, the ridge's Brier minus the ensemble's is −0.0013
[−0.0122, +0.0099].

The de-vigged Vegas close has a lower Brier than both models overall (0.2118
against 0.2215 for the ridge and 0.2216 for the ensemble) and in four of the
five fifths. In the narrowest fifth both models score lower than Vegas
(0.2133 and 0.2134 against 0.2173), with no CI computed.

At the 2026 Kalshi asks (177 games), the widest fifth favors the ensemble by
0.0195 [−0.0031, +0.0430]. That fifth holds only 36 games, so the test has
little power there.

Across both sports the gap shows no detectable information about which model
is right or where the market is wrong. A small effect, especially in the
36-game NFL fifth, cannot be ruled out. The gap is not added to the live
logs.

A related figure from the same run: against the Vegas close at a 4% edge,
the ridge's 871 bets at −12.3% reproduce the moneyline table above exactly.
The cached ensemble loses 4.5% on 898 bets over the same five seasons, while
the −17.5% in the ensemble section covers 2025 alone. The ensemble's sigma
carries `RECAL_SCALE` and the ridge's does not (item 5 below), so the two
are not calibrated alike. Both lose money.

**Statcast, updated.** We checked Savant's pages on 2026-12-07:
- The expected-statistics leaderboard (xwOBA, xERA, xBA) selects by whole
  season only, with no as-of date. Used for in-season games, it would leak
  end-of-season values into earlier ones.
- Statcast Search takes a game-date range, and its CSV rows carry
  `game_date` and `game_pk`. A causal team or starter feature would have to
  be aggregated from those rows, date by date.
- Neither page says whether downloads need a key or how many rows one
  request returns.

The earlier conclusion holds: Statcast inputs are worth building for the
totals model, and the moneyline gives no reason to build them.

**Found while doing this.** Each of these needs a decision, and none is
fixed here:
1. The live MLB rundown trains from 2015 (the `load_games` default), while
   the frozen config above is described as trained from 2008.
2. `sp_short_il_diff` is in `MLB_FEATURE_COLS` but not in the live config.
   Re-running `run_phase0` would add it silently.
3. `run_phase0` rewrites `model_config.json` and `kalman_params.json` on
   every run, `--tier-a` included.
4. `run_phase0` prints the embargo NLL but does not include the 2% rule in
   its gate check.
5. The NFL Track Record's ridge applies no `RECAL_SCALE`, while the
   ensemble does, so the two ROI figures in this file are not calibrated
   alike.

**Result.** Per-season scaling does not improve either model beyond noise.
The MLB variant passes the gate only on point estimates and loosens
calibration, so it stays out of the live set. At the light penalty its
validation season chose, the MLB lasso screen keeps nearly every feature.
At the heavy penalty the NFL chose, it keeps the team rating, rushing and
quarterback familiarity, and ranks passing efficiency well below rushing
once the rating is in. With the samples available, disagreement between
models carries no detectable information. The conclusion of the mandate
table below is unchanged: an edge needs information the market lacks, and
this feature set does not contain any.

### Where this leaves the mandate

| Market | Result | Status |
|---|---|---|
| NFL moneyline | −12% (linear) / −17% (ensemble), blend weight 0 | dead on this feature set |
| NFL spread | 49.2% vs 52.4% breakeven | dead |
| MLB moneyline | −20% at the HIGH VALUE rule, blend weight 0 | dead on this feature set |
| MLB run line | 40–44% cover rate | dead |
| MLB totals | indistinguishable from Kalshi on 85 games; temperature added 2026-09-11 (Brier 0.2485 → 0.2476) | **track; lineups next** |
| NFL totals | no model | not built |

Both moneyline models share one mechanism: tuned to minimise error against
*outcomes*, they converge on the base rate and sit shrunk toward 50/50,
under-rating favorites by 5–7 points. A market is already calibrated to
outcomes; being calibrated too is not an edge. An edge needs information
the market misprices, and this feature set does not contain any.
