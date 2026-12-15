"""Small record metrics shared by the forward record and the site.

recent_half is the cut the site uses for "the most recent half" of a
market's settled record; clv is closing-line value, the forward record's
check on whether a pick beat the price the market closed at.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def recent_half(dates) -> pd.Series:
    """Boolean mask: rows dated on or after the middle distinct date."""
    dates = pd.Series(dates)
    uniq = sorted(dates.unique())
    if not uniq:
        return pd.Series(False, index=dates.index)
    cut = uniq[len(uniq) // 2]
    return dates >= cut


def clv(entry_cost, close_cost):
    """Closing-line value in cents on the side bought.

    Both costs are the price of the side actually bought, before fees: a YES
    side's cost is the YES ask; a NO side's cost is 1 minus the YES bid.
    Positive means the pick got a better price than the market closed at."""
    return 100.0 * (np.asarray(close_cost, dtype=float) - np.asarray(entry_cost, dtype=float))
