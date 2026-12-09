"""run_phase0's guard on the live MLB config: the gate (embargo rule
included), the diff it prints, and --promote. Synthetic only; nothing is fit."""
import json

import pytest

from src.mlb import run_phase0 as p0
from src.mlb.features import MLB_FEATURE_COLS

BASELINES = [{"nll": 2.95, "brier": 0.250}, {"nll": 2.93, "brier": 0.248}]
GOOD = {"nll": 2.90}


def live_cfg():
    return {"kalman": {"obs_var": 19.0, "step_q": 0.001}, "lam": 10.0,
            "half_life_seasons": 4.0, "recal_scale": 0.9,
            "feature_cols": [c for c in MLB_FEATURE_COLS if c != "sp_short_il_diff"]}


def write_candidate(path, cfg=None, gate_pass=True, tier_a=False, quick=False):
    cfg = cfg or {**live_cfg(), "feature_cols": list(MLB_FEATURE_COLS), "lam": 1.0}
    path.write_text(json.dumps({"config": cfg,
                                "gate": {"NLL beats both baselines": gate_pass, "pass": gate_pass},
                                "run": {"tier_a": tier_a, "quick": quick}}))
    return cfg


def seed_live(data_dir):
    (data_dir / "model_config.json").write_text(json.dumps(live_cfg()))
    (data_dir / "kalman_params.json").write_text(json.dumps(live_cfg()["kalman"]))
    return {f: (data_dir / f).read_bytes() for f in ("model_config.json", "kalman_params.json")}


def test_gate_fails_on_embargo_rise_alone():
    over = p0.gate_checks(GOOD, 0.240, 0.05, BASELINES, embargo_pct=2.1)
    assert not all(over.values())
    assert [k for k, v in over.items() if not v] == ["embargo NLL rise <= 2%"]
    assert all(p0.gate_checks(GOOD, 0.240, 0.05, BASELINES, embargo_pct=2.0).values())


def test_gate_names_each_other_failure():
    checks = p0.gate_checks({"nll": 2.94}, 0.249, 0.12, BASELINES, embargo_pct=0.0)
    assert [k for k, v in checks.items() if not v] == [
        "NLL beats both baselines", "Brier beats both baselines", "calibration deviation < 0.10"]


def test_config_diff_shows_the_silent_feature_and_changed_values():
    cand = {**live_cfg(), "feature_cols": list(MLB_FEATURE_COLS), "lam": 1.0,
            "kalman": {"obs_var": 21.0, "step_q": 0.001}}
    diff = p0.config_diff(live_cfg(), cand)
    assert "+ sp_short_il_diff" in diff
    assert "lam: 10.0 -> 1.0" in diff
    assert "kalman.obs_var: 19.0 -> 21.0" in diff
    assert p0.config_diff(live_cfg(), live_cfg()) == []


@pytest.mark.parametrize("kwargs, reason", [
    ({"gate_pass": False}, "failed the gate"),
    ({"tier_a": True}, "--tier-a"),
    ({"quick": True}, "--quick"),
    ({"cfg": {**live_cfg(), "feature_cols": ["not_a_feature"]}}, "does not build"),
])
def test_promote_refuses_and_leaves_live_files_alone(tmp_path, kwargs, reason):
    before = seed_live(tmp_path)
    cand = tmp_path / "candidate.json"
    write_candidate(cand, **kwargs)
    ok, msg = p0.promote(cand, tmp_path)
    assert not ok and reason in msg
    assert {f: (tmp_path / f).read_bytes() for f in before} == before


def test_promote_refuses_without_a_candidate(tmp_path):
    before = seed_live(tmp_path)
    ok, msg = p0.promote(tmp_path / "missing.json", tmp_path)
    assert not ok and "no candidate" in msg
    assert {f: (tmp_path / f).read_bytes() for f in before} == before


def test_promote_writes_both_live_files(tmp_path):
    seed_live(tmp_path)
    cand = tmp_path / "candidate.json"
    cfg = write_candidate(cand)
    ok, msg = p0.promote(cand, tmp_path)
    assert ok and "+ sp_short_il_diff" in msg
    live = json.loads((tmp_path / "model_config.json").read_text())
    assert set(live) == set(p0.CONFIG_KEYS)
    assert live["feature_cols"] == cfg["feature_cols"]
    assert json.loads((tmp_path / "kalman_params.json").read_text()) == cfg["kalman"]


def test_promote_flag_runs_nothing(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("--promote must not rebuild the frame")
    calls = []
    monkeypatch.setattr(p0, "frame", boom)
    monkeypatch.setattr(p0, "promote", lambda: calls.append(1) or (False, "no candidate"))
    assert p0.main(["--promote"]) == 1 and calls == [1]
    monkeypatch.setattr(p0, "promote", lambda: (True, "promoted"))
    assert p0.main(["--promote"]) == 0
