"""Regression tests for training cutoffs and replay continuity."""
import pandas as pd
import pytest

import data
from gui.state import AppState


def test_history_limit_uses_indian_calendar():
    assert str(data.history_limit("2026-12-12 18:29:59+00:00")) == "2026-12-06"
    assert str(data.history_limit("2026-12-12 18:30:00+00:00")) == "2026-12-07"
    assert data.yahoo_history_end("2026-12-07", "2026-12-13") == "2026-12-08"
    for invalid in ["2026-12-08", "2026-12-13", "2026-12-14", "2018-01-01", ""]:
        with pytest.raises(ValueError):
            data.yahoo_history_end(invalid, "2026-12-13")


def test_private_download_excludes_future_rows(monkeypatch):
    def fake_download(ticker, start_date, end_date):
        assert ticker == data.STOCKS["TCS"]
        assert start_date == data.START_DATE
        assert end_date == "2024-01-08"
        return data.load_stock("TCS").loc["2023-12-01":"2024-01-10"]

    monkeypatch.setattr(data, "download_one", fake_download)
    prices = data.prediction_history("TCS", "2024-01-07")
    assert prices.index.max() == pd.Timestamp("2024-01-05")


def test_draft_survives_replay_and_forward_jump(tmp_path):
    session = AppState("continuity", save_dir=str(tmp_path))
    sim = session.sim
    start = sim.i
    session.trade_ticket.update(limit=103.25, trigger=102.30, qty=73)
    draft = session.trade_ticket.copy()
    session.tick_day()
    session.tick_day(5)
    assert sim.i == start + 6
    assert session.trade_ticket == draft
    session.jump_to_date(str(sim.dates[start + 9].date()))
    assert sim.i == start + 9
    assert session.trade_ticket == draft


def test_whole_market_history(tmp_path, monkeypatch):
    from gui import history

    def fake(ticker, start_date, end_date):
        name = {v: k for k, v in {**data.STOCKS, **data.BENCHMARK}.items()}[ticker]
        prices = data.load_stock(name)
        return prices.loc[prices.index < end_date]

    monkeypatch.setattr(data, "download_one", fake)
    monkeypatch.setattr(data.time, "sleep", lambda _: None)
    session = AppState("alice", save_dir=str(tmp_path), autosave=True)
    other = AppState("bob", save_dir=str(tmp_path))
    session.tick_day(3)
    day = session.sim.today
    cutoff = "2024-06-30"
    snapshot = history.acquire(tmp_path, cutoff)
    assert session.apply_market(cutoff, snapshot)
    assert session.sim.today == day
    assert session.sim.dates[-1] == pd.Timestamp("2024-06-28")
    assert session.sim.close_df.index.max() == session.sim.dates[-1]
    assert len(session.sim.bench) == len(session.sim.dates)
    assert other.sim.dates[-1] > session.sim.dates[-1]
    restored = AppState("alice", save_dir=str(tmp_path))
    assert restored.load_state()
    assert restored.sim.dates.equals(session.sim.dates)
    assert restored.sim.today == day
    assert restored.sim.market_cutoff == cutoff
    assert restored.market_summary()["latest_date"] == "2024-06-28"
    earlier = history.acquire(tmp_path, "2022-01-31")
    assert not session.apply_market("2022-01-31", earlier)
    assert session.sim.today == day
    assert session.apply_market("2022-01-31", earlier, restart=True)
    assert restored.load_state(session._session_save_path() + ".before-restart")
    assert restored.sim.today == day
    monkeypatch.setattr(data, "download_one", lambda *a, **kw: None)
    with pytest.raises(ValueError):
        history.acquire(tmp_path, cutoff)
    assert session.sim.market_cutoff == "2022-01-31"
