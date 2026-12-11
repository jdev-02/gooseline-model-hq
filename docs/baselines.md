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

Frozen config (`data/mlb/model_config.json`, 2026-08-27, selected on the run
that trains from 2008):
Kalman `obs_var=19, step_q=0.001, season_inflate=0.1, season_revert=0.75`
(HFA learned at 0.04 runs); ridge `lam=10`, season half-life 4.0;
`RECAL_SCALE=0.90`.

The live rundown does not train from 2008. `build_frame` in
`src/mlb/rundown.py` calls `load_games` without a first season, so the
moneyline model trains from 2015, the `load_games` default. Only the totals
model trains from 2008, the `first_season` in `data/mlb/totals_config.json`.
`tests/test_mlb_config.py` pins both seasons and the values above, so a change
to either fails the suite until this section says the same.

Reading: the gate passes, narrowly. The pitcher block is worth about 0.0011
Brier over the schedule-only model; extending training history from 2015 back
to 2008 (with boxscores throughout) adds another 0.0002 and tightens
calibration from 0.071 to 0.064. On a 4.4-run sigma that is a real but small
edge, and it is the reason most cards on the site are passes. StatsAPI
boxscores are reliable back to 2008, so 2008 is the floor for selection runs
and for the totals model. Whether the live moneyline model should move from
2015 to 2008 is still open (item 1 under "Found while doing this" below).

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

### Selection discipline, part 2: per-season scaling, lasso screening, model gap (`ops/experiment_mlb_selection.py`, `ops/experiment_nfl_selection.py`, 2026-12-07)

The section above took three features and one lasso arm from the World Series
analysis. This one applies the rest of its method to both margin models. We
divide each performance differential by its season's SD, computed from games
already played that season; we screen features with an L1 (lasso) penalty;
and we test whether, when two models we already run disagree, one of them
scores better. Grading uses this repo's walk-forward harness rather than the
analysis's own check of whether each champion ranked in a model's top five.
The experiment scripts write only under `figures/` and never call
`run_phase0`, so no live model or config changes.

The experiment ran twice. The first pass appeared under this heading at
commit 15b557f (PR #75), and its outputs remain in `figures/*/selection`.
Its defects are listed in `docs/prereg_selection_pass2.md`, which we
committed, with fifteen predictions, before the second pass ran. The second
pass adds ECE, recalibration for every model, an embargo of one full refit
interval, a gate on the gain's CI, prices restricted to before the scheduled
start, stability selection and an entropy-based measure of disagreement. It
extends any grid whose pick sits on an end, once, as preregistered; three
MLB picks are still on an end after that, and we explain why below. The
results that follow are the second pass's (outputs in
`figures/*/selection/pass2`) unless a sentence says otherwise. The prereg
defines the terms margin NLL, log loss, p_home, live set, Tier A, current
and scaled arms, refit survival and pi.

**Scorecard.** A prediction holds only if every condition in it holds.

| # | Prediction | Result | Scored |
|---|---|---|---|
| P1 | MLB scaled arm's margin-NLL gain CI contains 0 | +0.00012 [−0.00018, +0.00042] | held |
| P2 | MLB scaled arm fails the gate | fails on the gain CI | held |
| P3 | NFL scaled ridge's gain CI contains 0; no ensemble re-run | +0.00031 [−0.00065, +0.00127]; not re-run | held |
| P4 | MLB: scaled ECE within 0.01 of current | 0.0094 against 0.0102 | held |
| P5 | NFL: scaled ECE within 0.01 of current | 0.0153 against 0.0204 | held |
| P6 | MLB lam 10 or less, both arms | 0.1 for both, the bottom of the extended grid | held |
| P7 | MLB lasso alpha 0.002 or less, both sets | 1e-5 for both, the bottom of the extended grid | held |
| P8 | NFL lasso alpha 0.2 or more, both sets | 0.5 for both, inside the grid | held |
| P9 | NFL, unscaled set: `kalman_diff`, `qb_fam_diff`, `off_rush_diff` at pi >= 0.8 before every test season | `kalman_diff` 0.74 before 2024; `off_rush_diff` 0.74 before 2021 | **failed** |
| P10 | NFL, unscaled set: `cpoe_diff` at pi < 0.5 before every test season | at most 0.28 | held |
| P11 | MLB, unscaled set: at least 14 of 21 features at pi >= 0.8 before each test season | 21 of 21 every season | held |
| P12 | Top-disagreement fifth's Brier-difference CI contains 0 in all four samples | excludes 0 for NFL 2021-2025: +0.0125 [+0.0001, +0.0244] | **failed** |
| P13 | MLB 2026: Kalshi's Brier below both models' | 0.2350 against 0.2370 and 0.2378 | held |
| P14 | MLB 7-day embargo changes margin NLL by less than 0.5% | −0.0002% and −0.0004% | held |
| P15 | NFL 2021-2025: recalibrated ridge's ECE within 0.01 of the ensemble's | 0.0204 against 0.0130 | held |

Thirteen held and two failed. Four of the held predictions carry little
information: P6, P7 and P11 held because the validation curves are flat and
nothing gets penalized (see Tuning and the MLB lasso paragraph), and P14
held because a week of games is a small share of the training data (see the
embargo paragraph). P13 held on point estimates, which is what it predicted,
but the differences behind it are not detected (see Model gap).

**Per-season scaling.** For MLB we use the live 17-column set, tune on 2022
and walk forward over 2023-2025; for NFL, the ridge on `V3_COLS`, tuned on
2020 and walked forward over 2021-2025. ECE and MCE use 10 equal-width bins
on the confidence of the predicted side. "Worst tenth" is the largest gap
between mean p_home and the observed home win rate over tenths of p_home
holding at least 50 games. In every arm the worst tenth is also the smallest
qualifying one, the 0.2-0.3 tenth, so beside its gap we give its game count
and binomial SE. The embargo column is the percent change in margin NLL, and
the last column is the per-game margin-NLL gain of the scaled arm.

| Arm | lam, half-life, c | Margin NLL | Brier | Log loss | ECE | MCE | Worst tenth (games, SE) | Embargo | Margin-NLL gain, 95% CI |
|---|---|---|---|---|---|---|---|---|---|
| MLB, current | 0.1, inf, 0.875 | 2.9073 | 0.2436 | 0.6801 | 0.0102 | 0.027 | 0.073 (63, 0.056) | −0.0002% | |
| MLB, scaled | 0.1, 8, 0.800 | 2.9072 | 0.2436 | 0.6801 | 0.0094 | 0.032 | 0.087 (94, 0.046) | −0.0004% | +0.00012 [−0.00018, +0.00042] |
| NFL ridge, current | 300, 1, 0.800 | 3.9924 | 0.2228 | 0.6372 | 0.0204 | 0.035 | 0.108 (74, 0.051) | +0.014% | |
| NFL ridge, scaled | 300, 1, 0.750 | 3.9921 | 0.2227 | 0.6370 | 0.0153 | 0.061 | 0.093 (78, 0.049) | +0.016% | +0.00031 [−0.00065, +0.00127] |

MLB baselines on the same folds: `home_always` margin NLL 2.9255 and Brier
0.2492, `elo_lite` 2.9129 and 0.2445. Neither gain CI excludes zero, so we
detect no change in margin NLL from scaling in either sport, and both scaled
arms fail the gate on that condition. Note that the NFL scaled ridge does
show a lower ECE (0.0153 against 0.0204) and passes the worst-tenth rule
that the current ridge misses, but we computed no CI for either difference,
and the current ridge's miss is a gap of 0.108 in a tenth of 74 games, 2.1
SEs. The first pass read MLB calibration as loosening from 0.073 to 0.085.
In this pass the corresponding gaps are 0.073 and 0.087, 1.3 and 1.9 SEs in
tenths of 63 and 94 games, while ECE moved the other way by 0.0008, so we
withdraw that reading; the NFL miss above deserves the same caution.

The embargo now removes one full refit interval from each refit's training
data, 7 days for MLB, and margin NLL changes by less than 0.001%. Each MLB
refit trains on 15,000 to 25,000 games (the window expands from 2015), so a
week of games is under 1% of the data, and only a leak concentrated in the
most recent days could make this check fail.

**Tuning.** MLB lam came out at 0.1, the bottom of the grid after the
preregistered extension, for both arms. On 2022 the curve is flat: with
half-life inf, every lam from 0.1 to 10 gives the same margin NLL to within
0.000002. With 15,000 or more training games and 17 features a ridge
penalty in this range barely moves the coefficients, so the end pick shows
that the penalty does not matter here, and we do not read it as an optimum
outside the grid. For the NFL ridge, which the first pass ran untuned at lam
100 and half-life 2, tuning on 2020 picked lam 300, in the middle of the
original grid, and a half-life of 1 season. A half-life of 1 was the bottom
of the original half-life grid; after the extension to 0.1 it is an interior
pick. On 2021-2025 the tuned ridge's margin NLL is 3.9924 against 3.9866 for
the untuned one. We computed no CI on that gap, so it shows only that tuning
on a single 256-game season did not help here. Similarly, the cached
ensemble's own recalibration on 2020 came out at 1.225 on top of
`RECAL_SCALE`, and with it the ensemble's Brier on the 1,359 games of
2021-2025 with a Vegas close is 0.2219, against 0.2216 without it.

**Lasso, MLB.** The screen covers 21 features: the 18 in `MLB_FEATURE_COLS`
(the live 17 plus `sp_short_il_diff`) and the three skill columns from the
section above (`off_k_diff`, `iso_diff`, `pit_k_diff`). Alpha chosen on 2022
margin NLL came out at 1e-5 for both the unscaled and scaled sets, again the
bottom of the extended grid and again on a flat curve: from 1e-5 to 2e-3,
2022 margin NLL changes by less than 0.00005. The first pass's alpha of
0.002 was an end pick on the same flat stretch. At half, one and two times
the chosen alpha, all 21 features survive every one of the 21 refits, and
in stability selection all 21 have pi = 1 before each test season. That
makes q = 21, and the Meinshausen-Buhlmann bound on expected false
selections, 35, exceeds the number of features, so it gives no control.
Read together, the flat curve and the full survival mean that on this
sample the L1 penalty has no measurable effect, and screening this way
removes nothing.

For a ranking we sum the absolute standardized coefficients (per SD of each
feature) within each family, as the experiment scripts' `FAMILIES` maps
group them, and average over the 21 refits, on the unscaled set. Team
strength comes first at 0.62, then run form and rotation at 0.40 each,
context 0.17, pitching skill 0.15, contact 0.12 and bullpen 0.09. Rotation's
total includes `sp_short_il_diff` at 0.10, a column the live config leaves
out (item 2 below).

**Lasso, NFL.** The screen covers the 12 `V3_COLS`, and alpha chosen on 2020
margin NLL came out at 0.5 for both sets, inside the grid. Refit survival
uses the full training data at each of the 10 refits. At the chosen alpha,
`kalman_diff`, `off_rush_diff` and `qb_fam_diff` survive all 10, and
`kalman_var`, `def_pass_diff`, `cpoe_diff` and `div_game` survive none. At
half the alpha the same three survive every refit and only `cpoe_diff`
never does; at double it, only `kalman_diff` and `qb_fam_diff` survive every
refit, and seven features never do.

Stability selection refits on half-samples of the weeks, a different
measure from refit survival. On the unscaled set it keeps two to four
features per season at pi >= 0.8, with q between 4.9 and 5.7 and a bound of
3.3 to 4.5 expected false selections, which is about as many features as
the stable set holds, so the bound does not separate signal from noise
here. P9 failed on this measure: `kalman_diff` had pi = 0.74 before 2024,
and `off_rush_diff` had 0.74 before 2021, the first test season. An
exploratory count, not preregistered, helps read the first of these.
`kalman_diff` and `pdiff_ewma_diff` correlate at 0.98 over games before
2025, and in every half-sample of every season at least one of the two is
kept (before 2024, pi = 0.74 and 0.95). The team-strength signal itself is
selected every time, and the instability is in which of the two near-copies
carries it. The scaled set gives the same picture (`kalman_diff` 0.87
before 2024, `off_rush_diff` 0.71 before 2021). `cpoe_diff` never reaches
0.5 (P10), and within the passing family as a whole the mean summed
coefficient over refits is 0.20, against 0.52 for rushing.

**Model gap.** Disagreement per game is the epistemic term of the two models
taken as an equal-weight ensemble: the entropy of their average forecast
minus the average of their entropies, in nats. For a given gap between the
two probabilities it is larger near 0 or 1 than near 0.5. In each sample
we cut the games into fifths on this term and compare the two models'
Brier in each fifth. The difference is the second model's Brier minus the
first's, so a positive value favors the first model named.

| Sample | First, second model | Top fifth (of all) | Brier, first | Brier, second | Second − first, 95% CI | Market Brier |
|---|---|---|---|---|---|---|
| MLB 2023-2025, outcomes | live set, Tier A | 1,458 (7,289) | 0.2441 | 0.2453 | +0.0011 [−0.0014, +0.0037] | |
| MLB 2026, Kalshi pre-game | live set, Tier A | 79 (395) | 0.2340 | 0.2341 | +0.0001 [−0.0046, +0.0042] | 0.2323 |
| NFL 2021-2025, Vegas close | ensemble, ridge | 272 (1,359) | 0.2291 | 0.2416 | +0.0125 [+0.0001, +0.0244] | 0.2223 |
| NFL 2026, Kalshi pre-kickoff | ensemble, ridge | 36 (177) | 0.2054 | 0.2295 | +0.0241 [−0.0059, +0.0538] | 0.2011 |

For MLB we detect no difference in the top fifth of either sample. Seven of
the 397 games with a logged Kalshi price had their last price logged after
the scheduled start; restricting to model runs logged before the start
dropped two of them, which had no earlier price, and gave the other five an
earlier price. Over all 395 games Kalshi's Brier is 0.2350, against 0.2370
for the live set and 0.2378 for Tier A, the order P13 predicted. Exploratory
paired CIs, which the prereg did not call for, put Kalshi minus the live set
at −0.0020 [−0.0065, +0.0020] and Kalshi minus Tier A at −0.0029 [−0.0065,
+0.0003], so neither gap is detected. Of the twenty fifths across the four
samples, two have an interval that excludes zero, against one expected by
chance at 95%: the second-lowest fifth of MLB 2026 (Tier A's Brier lower by
0.0015 [+0.0008, +0.0022]) and the NFL top fifth below.

For NFL the top fifth of 2021-2025 favors the ensemble by 0.0125, with a CI
whose lower bound is +0.0001, so P12 fails. The 2026 top fifth has the same
sign, but at 36 games the prereg already called it uninformative. Further,
in the 2021-2025 top fifth the Vegas close's Brier (0.2223) is lower than
the ensemble's by 0.0068 [−0.0186, +0.0050] and lower than the ridge's by
0.0193 [−0.0310, −0.0079], both exploratory, so the ensemble's advantage is
over the ridge and not over the market.

We also reran the same top-fifth comparison, exploratory, on the first
pass's two models (ridge at lam 100 and half-life 2 with no recalibration,
ensemble as cached). There the difference is −0.0031 [−0.0140, +0.0080]
on the epistemic term and −0.0013 [−0.0122, +0.0099] on the absolute gap.
The first-pass and second-pass intervals overlap, so this does not show that
retuning the models produced the P12 failure; it shows that the result
depends on which comparison models are used, and that we should not treat
it as stable until it holds under a fresh preregistration. Paper ROI by
fifth, which the prereg lists without a test, is in the stage outputs. In
the NFL top fifth against the Vegas close it is +16.6% on 201 ensemble bets
and −21.2% on 178 ridge bets; over all fifths both models lose (−6.5% on
917 and −11.9% on 875). At the 2026 Kalshi asks, over all fifths, the live
set returns +7.2% on 113 bets and Tier A −5.1% on 122, and in the NFL the
ensemble +3.8% on 112 and the ridge +6.5% on 97; single fifths of 17 to 31
bets range from +51% to −44%. We draw no betting conclusion from any of
these.

ECE on the 1,359 NFL games of 2021-2025 with a Vegas close is 0.0204 for
the recalibrated ridge and 0.0130 for the ensemble (P15). The ensemble's MCE
there is 0.432, from a confidence bin holding two games; because MCE takes
the largest gap over any bin with at least one game, a value from a bin
that small carries no weight.

**Statcast, updated from the skill-block section above.** We checked
Savant's pages on 2026-12-07:
- The expected-statistics leaderboard (xwOBA, xERA, xBA) selects by whole
  season only, with no as-of date. Used for in-season games, it would leak
  end-of-season values into earlier ones.
- Statcast Search takes a game-date range, and its CSV rows carry
  `game_date` and `game_pk`, so a causal team or starter feature would have
  to be aggregated from those rows, date by date.
- Neither page says whether downloads need a key or how many rows one
  request returns.

Nothing in this section tests the totals model, so the skill-block
section's view stands: we would try Statcast inputs on totals first, and
the moneyline results here give no reason to try them there.

**Deferred.** The epistemic term above treats two different models as an
ensemble. The deep ensemble's own decomposition, from its five members'
probabilities, needs a fresh ensemble walk-forward that saves each member,
and we did not run it.

**Found while doing this.** Each of these needs a decision, and none is
fixed here:
1. The live MLB rundown trains from 2015 (the `load_games` default), while
   the frozen config described in the MLB section above is said to train
   from 2008.
2. `sp_short_il_diff` is in `MLB_FEATURE_COLS` but not in the live config.
   Re-running `run_phase0` would add it silently.
3. `run_phase0` rewrites `model_config.json` and `kalman_params.json` on
   every run, `--tier-a` included.
4. `run_phase0` prints the embargo NLL but does not include the 2% rule in
   its gate check.
5. The ridge behind the NFL Track Record tab on the site applies no
   `RECAL_SCALE`, while the ensemble does, so the linear and ensemble ROI
   figures in the NFL sections of this file are not calibrated alike. This
   section's figures are not affected, because both models here are
   recalibrated.

Items 1 and 2 are not fixed, only pinned: `tests/test_mlb_config.py` fails
if the live moneyline season, the totals season or the live feature list
stops matching what this file and `docs/mlb_data.md` state.

Items 3 and 4 were fixed afterwards. A `run_phase0` run now writes a
candidate to `figures/mlb/phase0/model_config.candidate.json` and prints how
it differs from the live config, and only `run_phase0 --promote` changes the
live files. Its gate now includes the 2% embargo rule, with the embargo set
to one 7-day refit interval as in this pass, and `--promote` refuses a
candidate that failed the gate or came from a `--tier-a` or `--quick` run.

**Result.** Per-season scaling produced no detected change in margin NLL
for either model, and both scaled arms fail the gate. On MLB the
validation curves for both penalties are flat, so the lasso screen keeps
all 21 features and stability selection offers no error control. On NFL
the screen consistently keeps team strength (through `kalman_diff` or its
near-copy `pdiff_ewma_diff`), offensive rushing and quarterback
familiarity, and the passing family adds little once those are in. We
detect no information in model disagreement in three of the four samples;
in the fourth, the ensemble scores better than a retuned ridge where they
disagree most, by a margin that does not survive a change of comparison
models and does not beat the Vegas close. None of this changes the mandate
table below. In every market comparison here the market's Brier is lower
than both models', by a detected margin against the NFL ridge and by an
undetected one in MLB 2026.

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
