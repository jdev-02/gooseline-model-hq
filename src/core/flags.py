"""Turn one logged rundown row into the bets it flagged.

Shared by ops/paper_trade.py (the graded record behind the MLB tiers) and
src/mlb/forward.py (the qualifying bar's forward-bet set), so both read a
flag the same way. Moved here verbatim from paper_trade.py on 2026-12-13;
paper_trades.csv regenerates byte-identical.

`r` is a row from DataFrame.itertuples() with dots in column names replaced
by underscores ("p_over_8.5" -> "p_over_8_5"), exactly as paper_trade.py
prepares it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.kalshi import kalshi_fee


def _over(edge, min_edge, strict):
    return edge > min_edge if strict else edge >= min_edge


def extract_flags(r, pk, result, total, min_edge, edge_col="edge", verd_col="verdict",
                  strict=False):
    """-> list of bet dicts (date, game_pk, market, pick, ask, p_model, edge,
    won, price_age_min) for one logged run of one played game.

    strict=False keeps paper_trade.py's historical `edge >= min_edge`; the
    site and the qualifying bar use strict=True (`edge > min_edge`)."""
    rows = []

    # ---- moneyline ----
    edge = getattr(r, edge_col, np.nan)
    verdict = str(getattr(r, verd_col, ""))
    if pd.notna(edge) and _over(edge, min_edge, strict) and "STALE" not in verdict:
        side = (verdict.split("&mdash;")[-1].strip()
                .replace("small edge on ", "")
                .replace("CANDIDATE ", "").strip())
        if side in (r.home, r.away):
            mh = r.mkt_home
            ma = getattr(r, "mkt_away", None)
            if side == r.home:
                ask = float(mh) if pd.notna(mh) else np.nan
            elif ma is not None and pd.notna(ma):
                ask = float(ma)
            elif pd.notna(mh):
                ask = 1.0 - float(mh)   # NFL logs only the home ask
            else:
                ask = np.nan
            if not np.isfinite(ask):
                # paper_trade.py skipped the whole row here (a `continue`),
                # so no spread, favno or total flag from this run either.
                return rows
            p_model = float(r.p_home if side == r.home else 1 - r.p_home)
            won = (result > 0) if side == r.home else (result < 0)
            rows.append(dict(date=r.date, game_pk=pk, market="ML", pick=side,
                             ask=ask, p_model=p_model, edge=float(edge), won=bool(won),
                             price_age_min=getattr(r, "price_age_min", np.nan)))

    # ---- spread ----
    se = getattr(r, "spread_edge", np.nan)
    scall = str(getattr(r, "spread_call", "") or "")
    sprice = getattr(r, "spread_price", np.nan)
    if (pd.notna(se) and _over(se, min_edge, strict) and scall
            and not scall.startswith("no edge") and pd.notna(sprice)):
        parts = scall.split()
        if len(parts) == 2 and parts[1][0] in "+-":
            team, line = parts[0], float(parts[1])
            # result is home minus away; the team's own margin flips for away.
            tm = result if team == r.home else -result
            # "TEAM -1.5" (line=-1.5) wins if the team's margin > 1.5;
            # "TEAM +1.5" (line=+1.5) wins if the team's margin > -1.5.
            # Both are margin > -line.
            won = tm > -line
            p_model = float(getattr(r, "spread_p", np.nan))
            rows.append(dict(date=r.date, game_pk=pk, market="SPREAD", pick=scall,
                             ask=float(sprice), p_model=p_model, edge=float(se), won=bool(won),
                             price_age_min=getattr(r, "price_age_min", np.nan)))

    # ---- favno: base-rate fade of an ordinary favorite's run line ----
    fe = getattr(r, "favno_edge", np.nan)
    fcall = str(getattr(r, "favno_call", "") or "")
    fprice = getattr(r, "favno_price", np.nan)
    if (pd.notna(fe) and _over(fe, min_edge, strict) and fcall
            and not fcall.startswith("no edge") and pd.notna(fprice)):
        parts = fcall.split()      # "TEAM NO -1.5"
        if len(parts) == 3:
            team = parts[0]
            tm = result if team == r.home else -result
            won = tm <= 1          # the favorite did NOT win by 2+
            p_model = float(getattr(r, "favno_p", np.nan))
            rows.append(dict(date=r.date, game_pk=pk, market="FAVNO", pick=fcall,
                             ask=float(fprice), p_model=p_model, edge=float(fe), won=bool(won),
                             price_age_min=getattr(r, "price_age_min", np.nan)))

    # ---- total ----
    te = getattr(r, "total_edge", np.nan)
    call = str(getattr(r, "total_call", ""))
    if pd.notna(te) and _over(te, min_edge, strict) and call and not call.startswith("no edge"):
        parts = call.split()
        if len(parts) == 2:
            direction, line = parts[0], float(parts[1])
            p_over = getattr(r, f"p_over_{line:g}".replace(".", "_"), np.nan)
            if pd.notna(p_over):
                p_model = float(p_over) if direction == "OVER" else 1 - float(p_over)
                won = (total > line) if direction == "OVER" else (total < line)
                # Use the price the rundown actually saw for the side it
                # called: mkt_over_X for OVER, mkt_under_X (1 - bid) for
                # UNDER. Older rows without mkt_under fall back to
                # back-solving from the logged edge, which is what this did
                # for every row before the under was priced off the bid.
                col = f"mkt_over_{line:g}" if direction == "OVER" else f"mkt_under_{line:g}"
                logged = getattr(r, col.replace(".", "_"), np.nan)
                if pd.notna(logged):
                    ask = float(logged)
                else:
                    ask = float(p_model - te - kalshi_fee(max(min(p_model - te, .99), .01)))
                rows.append(dict(date=r.date, game_pk=pk, market=f"{direction} {line:g}",
                                 pick=call, ask=ask, p_model=p_model, edge=float(te),
                                 won=bool(won),
                                 price_age_min=getattr(r, "price_age_min", np.nan)))
    return rows
