"""The publishing setting: off, missing or broken all mean do not publish, and
a snapshot can go to a second database without going to the public one."""
import sqlite3
from datetime import datetime, timezone

import pytest

from src.core import kalshi, price_history
from src.core.publishing import prices_published


@pytest.mark.parametrize("text,want", [
    ('{"kalshi_prices": true}', True),
    ('{"kalshi_prices": false}', False),
    ('{"kalshi_prices": "true"}', False),
    ('{}', False),
    ('not json', False),
    ('[true]', False),
])
def test_only_a_literal_true_publishes(tmp_path, text, want):
    (tmp_path / "publishing.json").write_text(text, encoding="utf-8")
    assert prices_published(tmp_path) is want


def test_a_missing_file_does_not_publish(tmp_path):
    assert prices_published(tmp_path) is False


def _db(path, ts):
    con = kalshi._open_snapshots(path)
    con.execute("INSERT INTO snapshots (ts_utc, ticker) VALUES (?, 'T')", (ts,))
    con.commit()
    con.close()
    return path


def _rows(path):
    con = sqlite3.connect(path)
    try:
        return con.execute("SELECT ts_utc, ticker FROM snapshots ORDER BY ts_utc").fetchall()
    finally:
        con.close()


def test_append_adds_rows_and_keeps_the_old_ones(tmp_path):
    a = _db(tmp_path / "a.db", "2027-01-02T00:00:00+00:00")
    b = _db(tmp_path / "b.db", "2027-01-01T00:00:00+00:00")
    kalshi.append_snapshots(a, b)
    assert [r[0][:10] for r in _rows(b)] == ["2027-01-01", "2027-01-02"]


def test_a_damaged_database_raises_only_for_itself(tmp_path):
    a = _db(tmp_path / "a.db", "2027-01-02T00:00:00+00:00")
    bad = tmp_path / "bad.db"
    bad.write_bytes(b"not a database" * 100)
    with pytest.raises(sqlite3.Error):
        kalshi.append_snapshots(a, bad)
    assert len(_rows(a)) == 1


NOW = datetime(2027, 1, 2, 12, tzinfo=timezone.utc)


@pytest.mark.parametrize("private_ts,copied", [
    ("2027-01-02T11:00:00+00:00", True),
    ("2027-01-01T00:00:00+00:00", False),
])
def test_only_a_newer_private_history_is_used(tmp_path, private_ts, copied):
    (tmp_path / "p").mkdir()
    _db(tmp_path / "p" / "kalshi_prices.db", private_ts)
    (tmp_path / "d").mkdir()
    _db(tmp_path / "d" / "kalshi_prices.db", "2027-01-02T00:00:00+00:00")
    price_history.use(tmp_path / "p", tmp_path / "d", NOW)
    assert (_rows(tmp_path / "d" / "kalshi_prices.db")[0][0] == private_ts) is copied


@pytest.mark.parametrize("content", [None, b"", b"not a database" * 100])
def test_unusable_private_history_leaves_the_public_copy(tmp_path, content):
    (tmp_path / "p").mkdir()
    if content is not None:
        (tmp_path / "p" / "kalshi_prices.db").write_bytes(content)
    (tmp_path / "d").mkdir()
    _db(tmp_path / "d" / "kalshi_prices.db", "2027-01-02T00:00:00+00:00")
    assert price_history.use(tmp_path / "p", tmp_path / "d", NOW)
    assert len(_rows(tmp_path / "d" / "kalshi_prices.db")) == 1
