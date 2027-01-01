"""The published page shows no unsettled game: no cards, no Start-here list,
no Parlay Lab, and no sizing words, whatever slate it is handed."""
import importlib.util
from datetime import date
from pathlib import Path

import pytest

from src.mlb import labels
from src.site import build as site_build
from src.site import mlb_page

ROOT = Path(__file__).resolve().parents[1]


def _health_module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "ops" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_public_mlb_page_ignores_the_slate():
    slate = [{"home": "STL", "away": "SF", "mu": 0.4, "sigma": 4.3, "p_home": 0.54,
              "verdict": "HIGH VALUE &mdash; STL", "edge": 0.06, "mkt_home": 0.5,
              "mkt_away": 0.51, "kick_iso": "2027-04-01T23:15:00+00:00"}]
    html = mlb_page.render(slate, date(2027, 4, 1), None, public=True)
    assert 'data-teams="' not in html
    assert "Start here" not in html
    assert "Parlay Lab" not in html
    assert mlb_page.PUBLIC_SLATE_NOTE in html
    for word in ("one unit", "half a unit", "SMALL BET"):
        assert word not in html


def test_public_code_carries_no_sizing_rule():
    assert not labels.has_tier_rule()
    assert not hasattr(labels, "MIN_BETS") and not hasattr(labels, "UNIT")
    src = (ROOT / "src" / "mlb" / "labels.py").read_text(encoding="utf-8")
    for word in ("one unit", "half a unit"):
        assert word not in src


def test_private_build_refuses_the_public_path():
    with pytest.raises(SystemExit):
        site_build.build(out="docs/index.html", public=False)


@pytest.mark.parametrize("name", ["healthcheck", "healthcheck_nfl"])
def test_public_health_check_fails_on_any_game_card(tmp_path, name):
    hc = _health_module(name)
    today = date.today()
    page = tmp_path / "index.html"
    page.write_text(f"generated {today} <div class=\"health ok\"></div>"
                    '<div class="card tier-pass" data-teams="SF@STL"></div>', encoding="utf-8")
    rep = hc.Report("site") if name == "healthcheck" else hc.Report()
    hc.stage_site(rep, today, public=True, site=str(page))
    assert any(c["name"] == "public page shows no unsettled game" for c in rep.hard_failures)

    page.write_text(f"generated {today} <div class=\"health ok\"></div>", encoding="utf-8")
    rep = hc.Report("site") if name == "healthcheck" else hc.Report()
    hc.stage_site(rep, today, public=True, site=str(page))
    assert not rep.hard_failures


@pytest.mark.parametrize("on", [True, False])
def test_public_page_says_when_the_record_is_paused(tmp_path, monkeypatch, on):
    from src.core import publishing
    monkeypatch.setattr(publishing, "prices_published", lambda *a: on)
    monkeypatch.chdir(ROOT)
    out = tmp_path / "index.html"
    site_build.build(str(out), skip_nfl=True)
    assert (site_build.PAUSED_NOTE in out.read_text(encoding="utf-8")) is (not on)
