import pandas as pd
import pytest

import data
import montecarlo as mc
from gui import accounts, state


def test_joint_forecast_excludes_target():
    bars = data.load_stock("TCS").loc["2024-01-01":"2024-04-30"].copy()
    target = bars.index[-1]
    f = mc.forecast_open_close(bars, target)
    bars.loc[target, ["Open", "Close"]] *= 5
    again = mc.forecast_open_close(bars, target)
    for prefix in ("open_", ""):
        assert f[prefix+"low"] < f[prefix+"median"] < f[prefix+"high"]
        assert (again[prefix+"curves"] == f[prefix+"curves"]).all()
    assert f["median"] == mc.forecast_daily_close(bars.Close, target)["median"]
    assert f["last_date"] < target.date()


def test_exact_day_only(monkeypatch):
    frame = data.load_stock("TCS").loc["2024-01-01":"2024-01-02"]
    calls = []
    def fake(ticker, **kwargs):
        calls.append((ticker, kwargs))
        return frame
    monkeypatch.setattr(data, "download_one", fake)
    monkeypatch.setattr(data, "latest_completed_session_date", lambda: pd.Timestamp("2024-01-03"))
    with pytest.raises(ValueError):
        data.verification_prices("TCS", "2024-01-04")
    assert not calls
    with pytest.raises(ValueError):
        data.verification_prices("TCS", "2024-01-03")
    actual = data.verification_prices("TCS", "2024-01-02")
    assert actual["open"] == frame.Open.iloc[-1]
    assert actual["close"] == frame.Close.iloc[-1]
    assert calls[-1][1]["end_date"] == "2024-01-03"


def test_verification_saved_and_isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(state, "SAVE_DIR", str(tmp_path))
    profile = accounts.register("TestSave", "test-password-123")[1]
    fields = dict(symbol="TCS", start="2020-01-01", end="2024-01-01", target="2024-01-02")
    f = dict(last_date=pd.Timestamp("2024-01-01").date(), last_close=90,
             low=95, median=105, high=110, open_low=90, open_median=95, open_high=99)
    actual = dict(open=100, close=100)
    accounts.save_forecast(profile, fields, f, actual)
    accounts.save_forecast(profile, fields, f)
    row, = accounts.saved_forecasts(profile)
    from gui.views.admin import prediction_record
    assert prediction_record(row)["Open error"] == "5.00%"
    assert row["verified_at"] and row["actual_open"] == row["actual_close"] == 100
    score = mc.verification_metrics(row, actual)
    assert [r["error"] for r in score] == [5, 5]
    assert [r["inside"] for r in score] == [False, True]
    assert score[0]["baseline"] == 10
    with pytest.raises(ValueError):
        accounts.verify_saved("another", row["id"], actual)
    assert not accounts.saved_forecasts("another")
