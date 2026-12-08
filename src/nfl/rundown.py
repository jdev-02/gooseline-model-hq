import os
import argparse
import os
import re
import sqlite3
import sys
import numpy as np
import pandas as pd

from src.nfl.features import load_games, load_team_game_stats, build_features, FEATURE_COLS
from src.core.kalman import TeamKalman
from src.core.models import LinearGaussianModel
from src.core.walkforward import season_decay_weights
from src.core.clock import slate_today

KALMAN_PARAMS = {"obs_var": 150.0, "weekly_q": 0.8, "season_inflate": 8.0,
                 "season_revert": 0.7}
V3_COLS = ["kalman_diff", "kalman_var"] + FEATURE_COLS + ["qb_fam_diff", "indoor"]
RECAL_SCALE = 1.039
LIN_LAM = 100.0
DECAY_HL = 2.0
TICKER_RE = re.compile(r"^KXNFLGAME-(\d{2}[A-Z]{3}\d{2})([A-Z]+)$")


def norm_cdf(z):
    from scipy.stats import norm
    return norm.cdf(z)


def kalshi_fee(p):
    return 0.07 * p * (1 - p)


def build_frame(games_path, stats_path):
    games = load_games(games_path, first_season=2010, keep_unplayed=True)
    stats = load_team_game_stats(stats_path)
    df = build_features(games, stats, form_half_life_games=8)
    df = TeamKalman(**KALMAN_PARAMS).run(df)
    return df


def fit_models(df, asof_season):
    from src.core.ensemble import DeepEnsemble  # torch is an optional extra
    train = df[df["result"].notna()]
    sw = season_decay_weights(train["season"].values, asof_season, DECAY_HL)
    X, y = train[V3_COLS].values, train["y"].values
    lin = LinearGaussianModel(lam=LIN_LAM).fit(X, y, sample_weight=sw)
    ens = DeepEnsemble(n_members=5, hidden=16, weight_decay=1e-2,
                       epochs=200, seed=0).fit(X, y, sample_weight=sw)
    return lin, ens


def neutral_row(train_X):
    """The value of each input for a game where that input says nothing.

    Every feature in V3_COLS except one is a home-minus-away difference or a
    flag, so zero genuinely means "these two teams are level here" or "this does
    not apply". kalman_var is the exception: it is a sum of two variances and is
    never zero, so its neutral is the training median, meaning "the filter knows
    these teams about as well as it knows anyone".
    """
    neu = np.zeros(train_X.shape[1], dtype=float)
    for i, col in enumerate(V3_COLS):
        if col == "kalman_var":
            neu[i] = float(np.median(train_X[:, i]))
    return neu


def feature_contributions(model, X, neutral):
    """Points of margin attributable to each input, per game.

    Each number is the deployed model evaluated twice: once on the game as it
    is, once with a single input replaced by its neutral value. So every figure
    is a true statement about the ensemble that produced the prediction on the
    page, not a linear surrogate fitted alongside it. That matters here: the
    site's mu comes from the deep ensemble, so ridge coefficients would explain
    a number the reader is not being shown.

    The price of that honesty is that the parts do not sum to the whole, because
    a network is not additive. The page says so rather than quietly rescaling
    them into a tidy total that would misrepresent the model.
    """
    base = model.predict_split(X)[0]
    out = np.zeros((X.shape[0], X.shape[1]), dtype=float)
    for j in range(X.shape[1]):
        Xj = X.copy()
        Xj[:, j] = neutral[j]
        out[:, j] = base - model.predict_split(Xj)[0]
    return out


STALE_MINUTES = 15


def _kick_iso(row):
    """Kickoff as a UTC instant from gameday + gametime (Eastern, nflverse)."""
    try:
        gt = getattr(row, "gametime", None)
        gt = gt if isinstance(gt, str) and gt else "13:00"
        return (pd.Timestamp(f"{row.gameday.date()} {gt}")
                .tz_localize("America/New_York").tz_convert("UTC").isoformat())
    except Exception:
        return ""


def nfl_event_key(event_ticker, market_ticker):
    """parse_event callback for core.kalshi.live_prices."""
    m = TICKER_RE.match(event_ticker or "")
    if not m:
        return None
    return m.group(2), market_ticker.rsplit("-", 1)[-1]


def live_prices_nfl():
    """Fetch NFL prices from Kalshi at read time.

    Same reason as the MLB side: a verdict computed against a logged quote the
    market has already moved past is indistinguishable from a live one, and
    football lines move on inactive reports late in the week.
    """
    from src.core.kalshi import live_prices
    return live_prices("KXNFLGAME", nfl_event_key)


def latest_prices(db_path):
    if not db_path or not os.path.exists(db_path):
        return {}
    con = sqlite3.connect(db_path)
    rows = con.execute("""
        SELECT ticker, event_ticker, yes_bid, yes_ask, last_price
        FROM snapshots WHERE series_ticker='KXNFLGAME'
        AND ts_utc = (SELECT MAX(ts_utc) FROM snapshots s2
                      WHERE s2.ticker = snapshots.ticker)""").fetchall()
    con.close()
    prices = {}
    for ticker, event, bid, ask, last in rows:
        team = ticker.rsplit("-", 1)[-1]
        m = TICKER_RE.match(event or "")
        if not m:
            continue
        prices.setdefault(m.group(2), {})[team] = {
            "bid": bid, "ask": ask, "last": last}
    return prices


def match_event(prices, away, home):
    """Kalshi may spell a team differently from nflverse; every alias comes
    from the one registry (src/core/teams.py), not a dict kept here."""
    from src.core.teams import aliases
    for a in aliases("nfl", away):
        for h in aliases("nfl", home):
            ev = prices.get(f"{a}{h}")
            if ev:
                if a != away or h != home:
                    ev = {(away if k == a else home if k == h else k): v
                          for k, v in ev.items()}
                return ev
    return None


def render_html(table, trained_through, out_path="rundown.html"):
    css = """
    :root{--ink:#12190f;--slate:#1c2a1e;--chalk:#ece9df;--turf:#3a8a54;
      --amber:#e0a32e;--dim:#8fa08f;}
    *{box-sizing:border-box;margin:0}
    body{background:var(--ink);color:var(--chalk);
      font:16px/1.5 "Segoe UI",system-ui,sans-serif;padding:24px 16px;max-width:760px;margin:0 auto}
    h1{font-family:"Arial Narrow","Segoe UI",sans-serif;font-weight:700;
      font-size:2rem;letter-spacing:.04em;text-transform:uppercase}
    .sub{color:var(--dim);margin:4px 0 24px;font-size:.9rem}
    details{background:var(--slate);border-radius:10px;padding:14px 18px;margin-bottom:24px}
    summary{cursor:pointer;font-weight:600;color:var(--amber)}
    details p{margin:10px 0 0;font-size:.92rem;color:var(--chalk)}
    .card{background:var(--slate);border-radius:12px;padding:16px 18px;margin-bottom:14px}
    .match{display:flex;justify-content:space-between;align-items:baseline}
    .teams{font-family:"Arial Narrow",sans-serif;font-size:1.35rem;font-weight:700;
      letter-spacing:.03em;text-transform:uppercase}
    .date{color:var(--dim);font-size:.85rem}
    .call{margin:8px 0 12px;font-size:.95rem}
    .call b{font-variant-numeric:tabular-nums}
    .strip{position:relative;height:34px;background:
      repeating-linear-gradient(90deg,#24382a 0 10%,#203225 10% 20%);
      border-radius:6px;overflow:hidden}
    .gapfill{position:absolute;top:0;bottom:0;background:rgba(224,163,46,.35)}
    .mark{position:absolute;top:0;bottom:0;width:3px}
    .mark.model{background:var(--turf)}
    .mark.market{background:var(--amber)}
    .legend{display:flex;gap:18px;margin-top:6px;font-size:.8rem;color:var(--dim)}
    .dotm,.dotk{display:inline-block;width:10px;height:10px;border-radius:2px;
      margin-right:5px;vertical-align:-1px}
    .dotm{background:var(--turf)}.dotk{background:var(--amber)}
    .verdict{display:inline-block;margin-top:10px;padding:3px 12px;border-radius:99px;
      font-size:.82rem;font-weight:700;letter-spacing:.05em;text-transform:uppercase}
    .v-pass{background:#2a3a2e;color:var(--dim)}
    .v-cand{background:var(--amber);color:var(--ink)}
    .v-none{background:transparent;border:1px solid var(--dim);color:var(--dim)}
    footer{color:var(--dim);font-size:.8rem;margin-top:28px}
    """
    explainer = """
    <details><summary>How to read this</summary>
    <p><b>The call.</b> The model predicts the final scoring margin for every game,
    for example "Chiefs by 3". No model can predict football precisely: the honest
    give-or-take on any NFL prediction is about two touchdowns, and the number after
    the &plusmn; says exactly how much for that game.</p>
    <p><b>The field strip.</b> The green marker is the model's chance that the home
    team wins. The gold marker is what the market currently charges for that outcome
    (a 65&cent; price means the market calls it 65%). The shaded zone between them is
    the disagreement. A bet only makes sense when that zone is wide, in the right
    direction, and survives the trading fee.</p>
    <p><b>Verdicts.</b> PASS means the price is fair; most games are passes and that
    is normal. CANDIDATE means the model sees value after fees, pending a news check:
    the model cannot see this week's injuries or resting starters, so a human looks
    before anything happens. NO PRICE means the market has not opened yet.</p>
    </details>"""

    cards = []
    for r in table.itertuples(index=False):
        pm = r.p_home
        call = (f"Model: <b>{r.home}</b> by <b>{abs(r.mu):.0f}</b>" if r.mu >= 0
                else f"Model: <b>{r.away}</b> by <b>{abs(r.mu):.0f}</b>")
        call += f" &plusmn;{r.sigma:.0f} &nbsp;&middot;&nbsp; home win chance <b>{pm*100:.0f}%</b>"
        if r.mkt_home is not None and not (isinstance(r.mkt_home, float) and np.isnan(r.mkt_home)):
            mk = float(r.mkt_home)
            lo, hi = sorted([pm * 100, mk * 100])
            strip = (f'<div class="strip">'
                     f'<div class="gapfill" style="left:{lo:.1f}%;width:{hi-lo:.1f}%"></div>'
                     f'<div class="mark model" style="left:{pm*100:.1f}%"></div>'
                     f'<div class="mark market" style="left:{mk*100:.1f}%"></div></div>'
                     f'<div class="legend"><span><span class="dotm"></span>model '
                     f'{pm*100:.0f}%</span><span><span class="dotk"></span>market '
                     f'{mk*100:.0f}&cent;</span></div>')
        else:
            strip = ('<div class="strip"></div>'
                     '<div class="legend"><span>market not open yet</span></div>')
        v = str(r.verdict)
        if v.startswith("CANDIDATE"):
            badge = f'<span class="verdict v-cand">{v}</span>'
        elif v == "pass":
            badge = '<span class="verdict v-pass">Pass &mdash; price is fair</span>'
        else:
            badge = '<span class="verdict v-none">No price yet</span>'
        cards.append(
            f'<div class="card"><div class="match"><span class="teams">{r.away} @ '
            f'{r.home}</span><span class="date">{r.date}</span></div>'
            f'<div class="call">{call}</div>{strip}{badge}</div>')

    html = (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>NFL Model Rundown</title><style>{css}</style></head><body>'
            f'<h1>NFL Model Rundown</h1>'
            f'<p class="sub">Bayesian margin model &middot; trained through '
            f'{trained_through} &middot; generated {slate_today().date()}</p>'
            f'{explainer}{"".join(cards)}'
            f'<footer>Green: model probability. Gold: market price. Shaded: the '
            f'disagreement. Nothing here is financial advice; it is one model, '
            f'honestly uncertain.</footer></body></html>')
    with open(out_path, "w") as f:
        f.write(html)
    return out_path


def rundown(games_path="data/nfl/games.csv", stats_path="data/nfl/team_game_stats.csv",
            db_path="data/kalshi_prices.db", horizon_days=8, edge_threshold=0.04,
            html_out=None, use_live_prices=True,
            log_path="data/nfl/rundown_log.csv", df=None):
    # `df` lets the site build pass the frame it already built for the
    # Track Record, so the cards it renders are exactly this function's
    # rows -- one fit, one price fetch, one verdict -- instead of a second
    # implementation that had already drifted (code review, 2026-09-15).
    if df is None:
        df = build_frame(games_path, stats_path)
    from src.core.clock import slate_today
    today = slate_today()
    window = df[df["result"].isna()
                & (df["gameday"] >= today)
                & (df["gameday"] <= today + pd.Timedelta(days=horizon_days))]

    # `result` is only filled once nflverse posts a final score, sometimes
    # hours after the game ends, so it does not tell us a game has *started*.
    # On 2026-09-13 a run at 14:34 ET priced all eight 13:00 ET games against
    # live, already-in-progress Kalshi prices while comparing them to a
    # static pregame model number -- three read as 30-40% "edges", which is
    # not a real market inefficiency, it is the model not knowing the score.
    # gametime is Eastern local (nflverse convention); kickoff has passed
    # once now (in ET) is at or past gameday + gametime.
    now_et = pd.Timestamp.now(tz="America/New_York")
    kickoff = pd.to_datetime(
        window["gameday"].dt.strftime("%Y-%m-%d") + " " + window["gametime"].fillna("13:00"),
        errors="coerce",
    ).dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT")
    started = kickoff.notna() & (kickoff <= now_et)
    if started.any():
        live = window.loc[started, ["gameday", "away_team", "home_team", "gametime"]]
        print(f"rundown: excluding {len(live)} game(s) already past kickoff "
              f"(would price a pregame model against a live market): "
              + "; ".join(f"{r.away_team}@{r.home_team} {r.gametime}ET"
                          for r in live.itertuples()), file=sys.stderr)
    upcoming = window[~started]
    if len(upcoming) == 0:
        print("No games in the horizon window.")
        return None

    asof_season = int(upcoming["season"].max())
    lin, ens = fit_models(df, asof_season)

    Xu = upcoming[V3_COLS].values
    lin_mu = lin.predict_mu(Xu)
    mu, ale, epi = ens.predict_split(Xu)
    sigma = RECAL_SCALE * np.sqrt(ale + epi)
    p_home = norm_cdf(mu / sigma)

    # Weather layer (#26): computed beside the base, never instead of it.
    # Display and log only: every verdict below still comes from p_home.
    from src.nfl.weather_layer import live_adjust, TERMS as WX_TERMS
    wxl = live_adjust(df, upcoming.index, mu, sigma)

    prices, price_source = {}, "snapshot log"
    if use_live_prices:
        prices = live_prices_nfl()
        price_source = "live" if prices else "snapshot log"
    if not prices:
        prices = latest_prices(db_path)
    # Spread: priced against Kalshi's "wins by over X.5" contracts at the
    # rung nearest the Vegas line, logged and paper-traded like the
    # moneyline. Live, then the snapshot log.
    from src.core.kalshi import live_prices as _lp, latest_prices as _latest, nfl_spread_key, spread_sides
    sp_prices = _lp("KXNFLSPREAD", nfl_spread_key) if use_live_prices else {}
    if not sp_prices:
        sp_prices = _latest(db_path, "KXNFLSPREAD", nfl_spread_key) if db_path and os.path.exists(db_path) else {}

    def _spread_quotes(away, home):
        from src.core.teams import aliases
        for a in aliases("nfl", away):
            for h in aliases("nfl", home):
                q = sp_prices.get(f"{a}{h}")
                if q:
                    # re-key the team half of "TEAM:line" back to our codes
                    return {(k.replace(a + ":", away + ":") if k.startswith(a + ":")
                             else k.replace(h + ":", home + ":") if k.startswith(h + ":") else k): v
                            for k, v in q.items()}
        return {}
    now = pd.Timestamp.now(tz="UTC")
    out = []
    for j, row in enumerate(upcoming.itertuples(index=False)):
        rec = {"date": row.gameday.date(), "away": row.away_team,
               "home": row.home_team, "lin_mu": round(lin_mu[j], 1),
               "mu": round(mu[j], 1), "sigma": round(sigma[j], 1),
               "epi_sig": round(np.sqrt(epi[j]), 2),
               "p_home": round(p_home[j], 3),
               "mkt_home": None, "mkt_away": None, "edge": None, "verdict": "no price",
               "price_age_min": None,
               "spread_line": getattr(row, "spread_line", None),
               "kick_iso": _kick_iso(row)}
        p_wx = None
        if wxl is not None:
            w = wxl.iloc[j]
            p_wx = float(w["p_home_wx"])
            rec.update({"p_home_wx": round(p_wx, 3), "mu_wx_delta": round(float(w["mu_wx_delta"]), 2),
                        "sigma_wx_mult": round(float(w["sigma_wx_mult"]), 3), "wx_src": w["wx_src"],
                        "wx_temp": round(float(w["wx_temp"]), 1), "wx_wind": round(float(w["wx_wind"]), 1),
                        "wx_gust": None if pd.isna(w["wx_gust"]) else round(float(w["wx_gust"]), 1),
                        "wx_precip": None if pd.isna(w["wx_precip"]) else round(float(w["wx_precip"]), 2),
                        **{f"wx_c_{t}": round(float(w[f"wx_c_{t}"]), 2) for t in WX_TERMS},
                        "coef_version": w["coef_version"]})
        ev = match_event(prices, row.away_team, row.home_team)
        if ev:
            side = None
            hp = ev.get(row.home_team)
            ap = ev.get(row.away_team)
            if hp and hp.get("ask") is not None:
                e_home = p_home[j] - hp["ask"] - kalshi_fee(hp["ask"])
                rec["mkt_home"] = hp["ask"]
                if e_home > edge_threshold:
                    side = (row.home_team, e_home)
                if p_wx is not None:   # shown beside the base edge; decides nothing
                    rec["edge_wx_home"] = round(p_wx - hp["ask"] - kalshi_fee(hp["ask"]), 3)
            if ap and ap.get("ask") is not None:
                # Logged so the paper trade settles away-side bets at the
                # price the model judged, not at 1 - home_ask (the away bid).
                rec["mkt_away"] = ap["ask"]
                e_away = (1 - p_home[j]) - ap["ask"] - kalshi_fee(ap["ask"])
                if e_away > edge_threshold and (side is None or e_away > side[1]):
                    side = (row.away_team, e_away)
                if p_wx is not None:
                    rec["edge_wx_away"] = round((1 - p_wx) - ap["ask"] - kalshi_fee(ap["ask"]), 3)
            asof = (hp or {}).get("asof") or (ap or {}).get("asof")
            age = ((now - pd.Timestamp(asof)).total_seconds() / 60.0
                   if asof is not None else None)
            if age is None and price_source != "live":
                from src.core.kalshi import latest_snapshot_ts
                ts = latest_snapshot_ts(db_path)
                if ts:
                    # Same fix as src/mlb/rundown.py: a snapshot timestamp
                    # may already carry an offset, and tz_localize on a
                    # tz-aware value raises instead of no-op'ing.
                    t = pd.Timestamp(ts)
                    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
                    age = (now - t).total_seconds() / 60.0
                else:
                    age = None
            rec["price_age_min"] = None if age is None else round(age, 1)
            stale = age is not None and age > STALE_MINUTES
            if stale:
                # A stale quote wearing a CANDIDATE badge is the single most
                # dangerous output this produces: it looks exactly like a live
                # one. Downgrade rather than annotate.
                best = side[1] if side else None
                rec["edge"] = round(best, 3) if best is not None else None
                rec["verdict"] = f"STALE PRICE — re-check ({age:.0f} min old)"
            elif side:
                rec["edge"] = round(side[1], 3)
                rec["verdict"] = f"CANDIDATE {side[0]}"
            else:
                rec["edge"] = round(p_home[j] - hp["ask"] - kalshi_fee(hp["ask"]), 3) \
                    if hp and hp.get("ask") is not None else None
                rec["verdict"] = "pass"
        # ---- spread ----
        sl = rec.get("spread_line")
        if sl is not None and not pd.isna(sl) and abs(float(sl)) > 0:
            sl = float(sl)
            # Kalshi rungs are X.5; take the one nearest the Vegas line
            # (a whole-number line rounds down, the more conservative rung).
            rung = float(int(abs(sl))) + 0.5 if abs(sl) % 1 == 0 else abs(sl)
            if abs(sl) % 1 == 0:
                rung = max(0.5, abs(sl) - 0.5)
            sq = _spread_quotes(row.away_team, row.home_team)
            p_hc = float(norm_cdf((mu[j] - rung) / sigma[j]))        # home wins by > rung
            p_ac = float(norm_cdf((-mu[j] - rung) / sigma[j]))       # away wins by > rung
            best_s = None
            for call, p_s, cost in spread_sides(sq, row.home_team, row.away_team, rung, p_hc, p_ac):
                e_s = p_s - cost - kalshi_fee(cost)
                if best_s is None or e_s > best_s[0]:
                    best_s = (e_s, call, cost, p_s)
            rec["spread_rung"] = rung
            if best_s is not None:
                rec["spread_edge"] = round(best_s[0], 3)
                rec["spread_price"] = round(best_s[2], 3)
                rec["spread_p"] = round(best_s[3], 3)
                rec["spread_call"] = (best_s[1] if best_s[0] > edge_threshold
                                      else f"no edge (best {best_s[1]})")
        out.append(rec)

    # Deterministic slate order: kickoff instant, then away, then home.
    from src.core.teams import slate_sort_key
    out.sort(key=slate_sort_key)
    table = pd.DataFrame(out)
    if log_path:
        # Same discipline as the MLB side: every verdict is recorded with the
        # price it was computed against, so paper trading can settle it later.
        from pathlib import Path as _P
        _P(log_path).parent.mkdir(parents=True, exist_ok=True)
        new = table.assign(
            run_ts=pd.Timestamp.utcnow().isoformat(timespec="seconds"),
            game_id=[f"{r.date}_{r.away}_{r.home}" for r in table.itertuples(index=False)],
            result=np.nan)
        if _P(log_path).exists():
            new = pd.concat([pd.read_csv(log_path), new], ignore_index=True)
        new.to_csv(log_path, index=False)
    print(f"\n=== Rundown: next {horizon_days} days, prices: {price_source}, trained through "
          f"{int(df[df['result'].notna()]['season'].max())} week "
          f"{int(df[df['result'].notna()].iloc[-1]['week'])} ===")
    print(table.to_string(index=False))
    print("\nCANDIDATE means model edge exceeds threshold after estimated fees. "
          "Always apply the news check (injuries, rest decisions) before acting; "
          "the model cannot see them.")
    if html_out:
        done = df[df["result"].notna()]
        meta = f"{int(done['season'].max())} week {int(done.iloc[-1]['week'])}"
        path = render_html(table, meta, html_out)
        print(f"HTML report written to {path}")
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", default="data/nfl/games.csv")
    ap.add_argument("--stats", default="data/nfl/team_game_stats.csv")
    ap.add_argument("--db", default="data/kalshi_prices.db")
    ap.add_argument("--days", type=int, default=8)
    ap.add_argument("--edge", type=float, default=0.04)
    ap.add_argument("--html", nargs="?", const="rundown.html", default=None,
                    help="also write an HTML report (default rundown.html; "
                         "use docs/index.html for GitHub Pages)")
    ap.add_argument("--snapshot-prices", action="store_true",
                    help="read the sqlite log instead of fetching live prices")
    ap.add_argument("--no-log", action="store_true")
    args = ap.parse_args()
    rundown(args.games, args.stats, args.db, args.days, args.edge, args.html,
            use_live_prices=not args.snapshot_prices,
            log_path=None if args.no_log else "data/nfl/rundown_log.csv")
