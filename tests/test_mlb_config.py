"""The live MLB config, the code that reads it and the docs that describe it
must agree. These tests read files and intercept the first data load; no
model is fit. A failure means one of the three moved without the others."""
import inspect
import json
import re
from pathlib import Path

import pytest

from src.core.kalman import TeamKalman
from src.mlb import compile as mlb_compile
from src.mlb import rundown
from src.mlb.compile import DATA
from src.mlb.features import MLB_FEATURE_COLS
from src.mlb.totals import TOTAL_FEATURE_COLS

DOCS = Path(__file__).resolve().parents[1] / "docs"


class _Stop(Exception):
    pass


def _first_season(monkeypatch, call):
    """The first season `call` would load, read from the arguments it passes
    to `load_games` (defaults applied), without loading anything."""
    seen = {}

    def fake(*args, **kwargs):
        bound = inspect.signature(mlb_compile.load_games).bind(*args, **kwargs)
        bound.apply_defaults()
        seen.update(bound.arguments)
        raise _Stop

    monkeypatch.setattr(rundown, "load_games", fake)
    with pytest.raises(_Stop):
        call()
    return seen["first_season"]


def _doc(name):
    return " ".join((DOCS / name).read_text(encoding="utf-8").split())


def _stated(text, pattern):
    m = re.search(pattern, text)
    assert m, f"docs no longer state {pattern!r}"
    return int(m.group(1))


def _live():
    return json.loads((DATA / "model_config.json").read_text())


def _totals():
    return json.loads((DATA / "totals_config.json").read_text())


def test_moneyline_first_season_matches_docs(monkeypatch):
    season = _first_season(monkeypatch, lambda: rundown.build_frame(rundown.load_config()))
    assert season == _stated(_doc("baselines.md"), r"the moneyline model trains from (\d{4})")
    assert season == _stated(_doc("mlb_data.md"), r"moneyline model from season (\d{4})")


def test_live_config_has_no_ignored_first_season(monkeypatch):
    # build_frame never reads a first_season key, so one added to the live
    # config would look like a setting while changing nothing.
    season = _first_season(monkeypatch, lambda: rundown.build_frame(rundown.load_config()))
    assert _live().get("first_season", season) == season


def test_totals_first_season_matches_config_and_docs(monkeypatch):
    cfg = _totals()
    season = _first_season(monkeypatch, lambda: rundown.price_totals(None, None, cfg))
    assert season == cfg["first_season"]
    assert season == _stated(_doc("baselines.md"), r"totals model trains from (\d{4})")
    assert season == _stated(_doc("mlb_data.md"), r"totals_config\.json`, season (\d{4})")


def test_live_features_are_known_and_unique():
    cols = _live()["feature_cols"]
    assert len(cols) == len(set(cols))
    assert set(cols) <= set(MLB_FEATURE_COLS)


def test_live_feature_gap_is_the_documented_one():
    # docs/baselines.md item 2 under "Found while doing this". If a promote
    # closes or widens this gap, update that item and this pin together.
    missing = set(MLB_FEATURE_COLS) - set(_live()["feature_cols"])
    assert missing == {"sp_short_il_diff"}
    assert "`sp_short_il_diff` is in `MLB_FEATURE_COLS` but not in the live config" in _doc("baselines.md")


def test_totals_features_match_code():
    assert _totals()["feature_cols"] == TOTAL_FEATURE_COLS


def test_kalman_files_agree_and_fit_the_filter():
    kal = _live()["kalman"]
    assert json.loads((DATA / "kalman_params.json").read_text()) == kal
    assert set(kal) <= set(inspect.signature(TeamKalman.__init__).parameters) - {"self"}


def test_frozen_config_values_match_docs():
    text = (DOCS / "baselines.md").read_text(encoding="utf-8")
    para = text.split("Frozen config (`data/mlb/model_config.json`", 1)[1].split("\n\n", 1)[0]
    para = " ".join(para.split())
    cfg = _live()
    stated = {
        ("kalman", "obs_var"): r"obs_var=([\d.]+)",
        ("kalman", "step_q"): r"step_q=([\d.]+)",
        ("kalman", "season_inflate"): r"season_inflate=([\d.]+)",
        ("kalman", "season_revert"): r"season_revert=([\d.]+)",
        ("lam",): r"`lam=([\d.]+)`",
        ("half_life_seasons",): r"half-life ([\d.]+)",
        ("recal_scale",): r"RECAL_SCALE=([\d.]+)",
    }
    for path, pattern in stated.items():
        m = re.search(pattern, para)
        assert m, f"frozen-config paragraph no longer states {pattern!r}"
        value = cfg
        for k in path:
            value = value[k]
        assert round(float(value), 4) == round(float(m.group(1)), 4), path
