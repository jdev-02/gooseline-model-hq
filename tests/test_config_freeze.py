"""The config freeze behind the qualifying bar: the live MLB configs match the
manifest, any change shows up as a new hash, and the rundown stamps the hash
it actually ran with onto every logged row."""
import inspect
import json
import shutil

import pytest

from src.mlb import freeze, rundown
from src.mlb.compile import DATA


def test_live_configs_match_the_manifest():
    m = freeze.load_manifest()
    assert freeze.file_hashes() == m["files"], (
        "A live MLB config changed. Bets from it will not count toward the "
        "qualifying bar until the freeze is deliberately rewritten "
        "(uv run python -m src.mlb.freeze --write), which restarts the count.")
    assert freeze.config_hash() == m["config_hash"]
    assert m["edge_bar"] == freeze.EDGE_BAR == 0.04


def test_any_config_change_changes_the_hash(tmp_path):
    for name in freeze.CONFIG_FILES:
        shutil.copy(DATA / name, tmp_path / name)
    base = freeze.config_hash(tmp_path)
    cfg = json.loads((tmp_path / "totals_config.json").read_text())
    cfg["half_life_seasons"] = cfg.get("half_life_seasons", 1) + 1
    (tmp_path / "totals_config.json").write_text(json.dumps(cfg))
    assert freeze.config_hash(tmp_path) != base
    assert freeze.config_hash(DATA, edge_bar=0.05) != freeze.config_hash(DATA)


def test_line_endings_do_not_change_the_hash(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_bytes(b'{\n  "x": 1\n}\n')
    b.write_bytes(b'{\r\n  "x": 1\r\n}\r\n')
    assert freeze.file_hash(a) == freeze.file_hash(b)


def test_counts_only_frozen_hash_inside_the_window():
    m = {"config_hash": "abc", "window_start": "2027-03-25"}
    assert freeze.counts("abc", "2027-04-01", m)
    assert not freeze.counts("abc", "2027-03-24", m)
    assert not freeze.counts("zzz", "2027-04-01", m)
    assert not freeze.counts(float("nan"), "2027-04-01", m)   # rows logged before stamping
    assert not freeze.counts("abc", "2027-04-01", {**m, "window_start": None})


def test_write_manifest_round_trips(tmp_path):
    for name in freeze.CONFIG_FILES:
        shutil.copy(DATA / name, tmp_path / name)
    m = freeze.write_manifest(tmp_path / "freeze.json", tmp_path, window_start="2027-03-25")
    assert freeze.load_manifest(tmp_path / "freeze.json") == m
    assert m["config_hash"] == freeze.config_hash(tmp_path)


def test_rundown_stamps_the_hash_it_ran_with():
    """The rundown needs live schedules and prices to run, so this guards the
    logging line itself: every appended row carries config_hash computed with
    the edge threshold that run used."""
    src = inspect.getsource(rundown.rundown)
    assert "config_hash=config_hash(edge_bar=edge_threshold)" in src
    assert rundown.config_hash is freeze.config_hash
