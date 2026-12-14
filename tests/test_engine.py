"""
Automatic checks for the engine. Run from the stock_sim folder:   python tests/test_engine.py

These tests use small SYNTHETIC price series built inside this file, only so the logic
can be checked without internet. The dashboard itself always uses the real CSV data.
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orderbook import OrderBook, typical_app_fill, slippage_curve, TICK, tick_size, round_tick, is_valid_tick
from models import charges, Portfolio, Order
from engine import Simulator
import montecarlo as mc
import data as data_mod
import indicators as ind


# ---------- helpers that build test data ----------
def gbm_stock(seed, n=1500, s0=1000.0, mu=0.0004, sigma=0.015, adv=2_000_000, start="2019-01-01"):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n)
    close = s0 * np.exp(np.cumsum(rng.normal(mu, sigma, n)))
    openp = np.concatenate([[s0], close[:-1]]) * (1 + rng.normal(0, 0.002, n))
    high = np.maximum(openp, close) * (1 + np.abs(rng.normal(0, 0.004, n)))
    low = np.minimum(openp, close) * (1 - np.abs(rng.normal(0, 0.004, n)))
    vol = rng.lognormal(np.log(adv), 0.3, n).round()
    return pd.DataFrame({"Open": openp, "High": high, "Low": low, "Close": close, "Volume": vol},
                        index=dates)


def crafted_stock(prices, volume=1_000_000, start="2023-01-02"):
    """Exact prices, so orders can be tested deterministically (High/Low = Open/Close)."""
    dates = pd.bdate_range(start, periods=len(prices))
    p = np.array(prices, dtype=float)
    prev = np.concatenate([[p[0]], p[:-1]])
    return pd.DataFrame({"Open": prev, "High": np.maximum(prev, p), "Low": np.minimum(prev, p),
                         "Close": p, "Volume": float(volume)}, index=dates)


def flat_then(prices_after, n_flat=60, level=100.0):
    return crafted_stock([level] * n_flat + list(prices_after))


def approx(a, b, tol=1e-6):
    return abs(a - b) <= tol * max(1.0, abs(b))


# ---------- order book ----------
def test_book_basics():
    b = OrderBook("X", liquidity=1.0)
    b.set_day(1000.0, 1_000_000)
    assert b.ltp == 1000.0
    assert b.best_bid() < 1000.0 < b.best_ask()
    assert np.all(np.diff(b._levels("BUY")[0]) > 0) and np.all(np.diff(b._levels("SELL")[0]) < 0)
    d = b.depth(5)
    assert len(d) == 5 and d[0][1] < d[0][2]


def test_walk_and_slippage():
    b = OrderBook("X", liquidity=0.05)
    b.set_day(1000.0, 1_000_000)
    small = b.estimate("BUY", 5)
    assert small.filled == 5 and small.fills[0][0] == b.best_ask()
    big = b.estimate("BUY", 400)
    assert big.filled == 400 and len(big.fills) > 1
    assert big.avg_price > b.best_ask() and big.slippage_bps > small.slippage_bps
    assert big.slippage_total > 0
    # numbers add up
    assert approx(big.notional, sum(p * q for p, q in big.fills))
    # sells receive less than the displayed price
    sell = b.estimate("SELL", 400)
    assert sell.avg_price < b.ltp and sell.slippage_total > 0
    # slippage grows with size
    curve = slippage_curve(b, "BUY", [10, 100, 500, 1000])
    s = [c[2] for c in curve]
    assert all(s[k] <= s[k + 1] + 1e-9 for k in range(len(s) - 1))


def test_partial_fill_when_book_is_exhausted():
    b = OrderBook("X", liquidity=0.01)
    b.set_day(500.0, 200_000)
    vis = b.visible_quantity("BUY")
    r = b.estimate("BUY", vis * 3)
    assert r.filled == vis and r.remaining == vis * 2


def test_estimate_does_not_change_book_but_execute_does():
    b = OrderBook("X", liquidity=0.05)
    b.set_day(1000.0, 1_000_000)
    ask0, vis0 = b.best_ask(), b.visible_quantity("BUY")
    b.estimate("BUY", 600)
    assert b.best_ask() == ask0 and b.visible_quantity("BUY") == vis0 and b.ltp == 1000.0
    r = b.execute("BUY", 600)
    assert b.visible_quantity("BUY") == vis0 - r.filled
    assert b.best_ask() > ask0           # cheap sellers used up
    assert b.ltp > 1000.0                # price impact: price moved up to the last fill


def test_refill():
    b = OrderBook("X", liquidity=0.05)
    b.set_day(1000.0, 1_000_000)
    ask0 = b.best_ask()
    b.execute("BUY", 800)
    impact0 = b.impact
    assert impact0 > 0
    for _ in range(8):
        b.set_day(1000.0, 1_000_000)     # new days, same price
    assert abs(b.impact) < impact0 * 0.01
    assert b.best_ask() == ask0


def test_limit_stops_walk():
    b = OrderBook("X", liquidity=0.05)
    b.set_day(1000.0, 1_000_000)
    r = b.estimate("BUY", 5000, limit=b.best_ask())
    assert all(p <= b.best_ask() for p, _ in r.fills)
    assert r.filled < 5000


def test_typical_app_has_no_slippage():
    r = typical_app_fill("BUY", 1000, 500.0)
    assert r.slippage_total == 0 and r.avg_price == 500.0


# ---------- models ----------
def test_charges():
    buy, sell = charges("BUY", 1_000_000), charges("SELL", 1_000_000)
    assert buy["stamp"] > 0 and sell["stamp"] == 0
    assert buy["brokerage"] == 20.0                   # capped at Rs 20
    assert approx(charges("BUY", 10_000)["brokerage"], 3.0)   # 0.03 % when smaller
    assert buy["total"] > sell["total"] > 0


def test_portfolio_accounting():
    p = Portfolio(100_000)
    o = Order(p.new_order_id(), "A", "BUY", "MARKET", 100, "2023-01-02")
    p.orders.append(o)
    fee1 = p.apply_fill(o, [(100.0, 60), (101.0, 40)], "2023-01-02", 40.0)
    assert o.status == "EXECUTED" and o.filled == 100
    assert approx(p.cash, 100_000 - 10_040 - fee1)
    assert approx(p.holdings["A"].avg_price, 100.4)
    o2 = Order(p.new_order_id(), "A", "SELL", "MARKET", 100, "2023-01-03")
    p.orders.append(o2)
    p.apply_fill(o2, [(110.0, 100)], "2023-01-03")
    assert "A" not in p.holdings
    assert approx(p.realized_pnl, (110 - 100.4) * 100)
    assert p.total_slippage == 40.0 and len(p.transactions) == 2


# ---------- engine ----------
def make_sim(**kw):
    stocks = {"A": gbm_stock(1), "B": gbm_stock(2, s0=500, adv=5_000_000)}
    bench = gbm_stock(3)
    return Simulator(stocks, bench, start_index=300, **kw)


def test_replay_follows_real_prices():
    s = make_sim()
    assert s.ltp("A") == round(float(s.arr["A"]["C"][s.i]), 2)
    d0 = s.today
    s.tick()
    assert s.today > d0 and s.ltp("A") == round(float(s.arr["A"]["C"][s.i]), 2)
    assert len(s.history_frame("A")) == s.i + 1        # nothing from the future is visible


def test_market_buy_and_sell():
    s = make_sim(cash=1_000_000, liquidity=0.01)
    ltp = s.ltp("A")
    r = s.place_order("A", "BUY", 250)
    assert r["ok"] and r["fill"].filled == 250
    pos = s.portfolio.holdings["A"]
    assert pos.qty == r["fill"].filled
    assert s.portfolio.cash < 1_000_000 - r["fill"].notional      # charges were paid too
    if r["fill"].filled >= 100:
        assert s.ltp("A") >= ltp                                  # price moved up (or equal)
    r2 = s.place_order("A", "SELL", pos.qty)
    assert r2["ok"] and "A" not in s.portfolio.holdings
    assert s.total_value() < 1_000_000                            # round trip costs money
    assert s.total_value() <= 1_000_000 - s.portfolio.total_charges + 1e-6


def test_rejections():
    s = make_sim(cash=10_000)
    assert not s.place_order("A", "BUY", 10_000)["ok"]            # not enough cash
    assert not s.place_order("A", "SELL", 5)["ok"]                # nothing to sell
    assert not s.place_order("A", "BUY", 0)["ok"]
    assert not s.place_order("A", "BUY", 1, "SL", trigger=1.0)["ok"]       # stop-loss is sell-only
    s2 = make_sim()
    s2.place_order("A", "BUY", 10)
    assert not s2.place_order("A", "SELL", 10, "SL", trigger=s2.ltp("A") * 2)["ok"]  # trigger above price
    assert not s2.place_order("A", "BUY", 1, "LIMIT")["ok"]       # no limit price


def test_limit_order_waits_then_fills():
    stock = flat_then([100, 100, 90, 90, 90])         # dips to 90 on the 3rd day after start
    s = Simulator({"A": stock}, None, start_index=59, cash=1_000_000, liquidity=1.0)
    r = s.place_order("A", "BUY", 100, "LIMIT", price=95.0)
    assert r["ok"] and r["fill"] is None and r["order"].status == "OPEN"
    s.tick(); s.tick()
    assert r["order"].status == "OPEN"                # price still 100
    s.tick()                                          # day the price drops to 90
    o = r["order"]
    assert o.status == "EXECUTED" and approx(o.avg_price, 95.0)   # filled at the limit, not at 90
    assert s.portfolio.holdings["A"].qty == 100


def test_limit_order_partial_fill_in_thin_market():
    stock = crafted_stock([100.0] * 60 + [90.0] * 5, volume=10_000)
    s = Simulator({"A": stock}, None, start_index=59, cash=1_000_000, liquidity=0.01)
    r = s.place_order("A", "BUY", 1000, "LIMIT", price=95.0)
    s.tick()
    o = r["order"]
    assert o.status == "PARTIAL" and 0 < o.filled < 1000           # only a slice could fill
    for _ in range(4):
        s.tick()
    assert o.filled >= 1 and o.filled <= 1000


def test_marketable_limit_fills_immediately():
    s = make_sim()
    px = round_tick(s.ltp("A") * 1.05, tick=s.books["A"].current_tick)
    r = s.place_order("A", "BUY", 10, "LIMIT", price=px)
    assert r["fill"] is not None and r["order"].status == "EXECUTED"


def test_stop_loss_triggers_on_drop():
    stock = flat_then([100, 100, 85, 85])
    s = Simulator({"A": stock}, None, start_index=59, cash=1_000_000, liquidity=1.0)
    s.place_order("A", "BUY", 100)
    r = s.place_order("A", "SELL", 100, "SL", trigger=90.0)
    assert r["ok"] and r["order"].status == "OPEN"
    assert s.portfolio.available_quantity("A") == 0               # shares are locked
    s.tick(); s.tick()
    assert r["order"].status == "OPEN"
    s.tick()                                                      # price gaps down to 85
    o = r["order"]
    assert o.triggered and o.status == "EXECUTED"
    assert o.avg_price <= 90.0 + 1e-9                             # sold at/below the trigger
    assert "A" not in s.portfolio.holdings


def test_cancel_frees_shares():
    s = make_sim()
    s.place_order("A", "BUY", 50)
    px = round_tick(s.ltp("A") * 3, tick=s.books["A"].current_tick)
    r = s.place_order("A", "SELL", 50, "LIMIT", price=px)
    assert s.portfolio.available_quantity("A") == 0
    assert s.cancel_order(r["order"].id) and r["order"].status == "CANCELLED"
    assert s.portfolio.available_quantity("A") == 50


def test_alerts():
    stock = flat_then([100, 103, 108])
    s = Simulator({"A": stock}, None, start_index=59)
    s.add_alert("A", "above", 105)
    s.tick(); s.tick()
    assert not s.alerts[0]["triggered"]
    s.tick()
    assert s.alerts[0]["triggered"] and any("ALERT" in e for e in s.event_log)


def test_jump_and_end():
    s = make_sim()
    target = s.dates[s.i + 40]
    assert s.jump_to(target) and s.today == target
    assert not s.jump_to(s.dates[s.i - 5])                        # cannot go backwards
    s.jump_to(s.dates[-1])
    assert s.at_end and not s.tick()


def test_save_and_load():
    s = make_sim(liquidity=0.05)
    s.place_order("A", "BUY", 30)
    px_b = round_tick(s.ltp("B") * 0.5, tick=s.books["B"].current_tick)
    s.place_order("B", "BUY", 20, "LIMIT", price=px_b)
    s.add_alert("A", "above", 99999)
    s.tick_many(5)
    path = os.path.join(tempfile.mkdtemp(), "saved", "p.json")
    s.save(path)
    t = make_sim(liquidity=0.05)
    t.load(path)
    assert t.today == s.today and approx(t.portfolio.cash, s.portfolio.cash)
    assert t.portfolio.quantity("A") == s.portfolio.quantity("A")
    assert len(t.portfolio.orders) == len(s.portfolio.orders) and len(t.history) == len(s.history)
    assert t.alerts == s.alerts
    t.tick()                                                      # keeps working after loading


def test_risk_stats_and_tables():
    s = make_sim()
    s.place_order("A", "BUY", 100)
    s.tick_many(30)
    st = s.risk_stats()
    assert st["volatility_pct"] >= 0 and st["max_drawdown_pct"] <= 0
    assert len(s.market_table()) == 2 and set(["LTP", "Change %"]) <= set(s.market_table().columns)
    h = s.history_df()
    assert h["benchmark"].notna().all() and approx(h["benchmark"].iloc[0], s.start_cash)


# ---------- Monte Carlo ----------
def test_calibration_recovers_parameters():
    df = pd.DataFrame({"A": gbm_stock(7, n=20000, mu=0.0005, sigma=0.012)["Close"]})
    c = mc.calibrate(df)
    assert abs(c["mu"][0] - 0.0005) < 0.0002 and abs(np.sqrt(c["cov"][0, 0]) - 0.012) < 0.0008


def test_simulation_shape_and_statistics():
    mu = np.array([0.0004, 0.0002])
    cov = np.array([[0.015 ** 2, 0.7 * 0.015 * 0.02], [0.7 * 0.015 * 0.02, 0.02 ** 2]])
    p = mc.simulate_paths([100.0, 200.0], mu, cov, 30, n_paths=20000, correlated=True, seed=1)
    assert p.shape == (20000, 31, 2) and np.all(p[:, 0, :] == [100.0, 200.0]) and np.all(p > 0)
    lr = np.diff(np.log(p), axis=1).reshape(-1, 2)
    assert abs(lr[:, 0].mean() - 0.0004) < 0.0003 and abs(lr[:, 0].std() - 0.015) < 0.0006
    assert abs(np.corrcoef(lr.T)[0, 1] - 0.7) < 0.03
    q = mc.simulate_paths([100.0, 200.0], mu, cov, 30, n_paths=20000, correlated=False, seed=1)
    lr2 = np.diff(np.log(q), axis=1).reshape(-1, 2)
    assert abs(np.corrcoef(lr2.T)[0, 1]) < 0.03                   # independent when switched off


def test_daily_forecast_cutoff_and_weekday_horizon():
    history = pd.Series([100.0, 110.0, 121.0], index=pd.bdate_range("2026-10-28", periods=3))
    target = pd.Timestamp("2026-11-03")
    result = mc.forecast_daily_close(history, target)
    assert result["horizon"] == 2 and result["observations"] == 3
    assert np.allclose([result[k] for k in ("low", "median", "high")], 121 * 1.1 ** 2)
    later = pd.Series([800, 900], index=pd.bdate_range(target, periods=2))
    assert mc.forecast_daily_close(pd.concat([later, history]), target) == result
    with np.testing.assert_raises_regex(ValueError, "weekday"):
        mc.forecast_daily_close(history, "2026-10-31")


def test_bands_and_risk_summary():
    p = mc.simulate_paths([100.0], [0.0], [[0.02 ** 2]], 60, n_paths=5000, seed=3)
    v = mc.portfolio_paths(p, [100], cash=0.0)
    b = mc.bands(v)
    assert np.all(b[5] <= b[50]) and np.all(b[50] <= b[95])
    s = mc.risk_summary(v, 10_000.0)
    assert 0.4 < s["prob_loss"] < 0.6 and s["p5"] < s["median"] < s["p95"]
    assert s["worst_case_loss"] > 0 and s["cvar_loss"] >= s["worst_case_loss"]


def test_backtest_on_known_model_has_good_coverage():
    covs = []
    for seed in range(6):
        close = pd.DataFrame({"A": gbm_stock(100 + seed, n=1500)["Close"],
                              "B": gbm_stock(200 + seed, n=1500, sigma=0.02)["Close"]})
        bt = mc.run_backtest(close, close.index[1000], horizon=250, n_paths=800, seed=seed)
        covs.append(np.mean([r["coverage"] for r in bt["per_stock"].values()]))
        assert bt["n_test"] == 250 and 0 <= bt["portfolio"]["coverage"] <= 1
    assert np.mean(covs) > 0.75, covs


def test_backtest_uses_only_training_data():
    close = pd.DataFrame({"A": gbm_stock(5, n=1200)["Close"], "B": gbm_stock(6, n=1200)["Close"]})
    t = close.index[800]
    a = mc.run_backtest(close, t, horizon=100, n_paths=200, seed=1)
    tampered = close.copy()
    tampered.loc[tampered.index > t] *= 50                         # wreck the "future"
    b = mc.run_backtest(tampered, t, horizon=100, n_paths=200, seed=1)
    assert np.allclose(a["calibration"]["mu"], b["calibration"]["mu"])
    assert np.allclose(a["calibration"]["cov"], b["calibration"]["cov"])
    assert np.allclose(a["per_stock"]["A"]["p50"], b["per_stock"]["A"]["p50"])   # same forecast


def test_backtest_errors():
    close = pd.DataFrame({"A": gbm_stock(5, n=300)["Close"]})
    for end in (close.index[20], close.index[295]):
        try:
            mc.run_backtest(close, end)
            raise AssertionError("should have raised")
        except ValueError:
            pass


# ---------- Phase 2-9 Regression Tests ----------

def test_market_order_full_execution():
    stock = flat_then([100.0] * 5)
    s = Simulator({"A": stock}, None, start_index=59, cash=1_000_000, liquidity=1.0)
    r = s.place_order("A", "BUY", 100, "MARKET")
    assert r["ok"] and r["order"].status == "EXECUTED"
    assert r["fill"].filled == 100 and r["order"].remaining == 0
    assert not r["order"].is_open and r["order"] not in s.portfolio.open_orders()


def test_market_order_partial_ioc():
    stock = crafted_stock([100.0] * 65, volume=200_000)
    s = Simulator({"A": stock}, None, start_index=59, cash=5_000_000, liquidity=0.01)
    vis = s.books["A"].visible_quantity("BUY")
    cap = s.daily_participation_cap("A")
    expected_fill = min(vis, cap)
    assert expected_fill > 0
    r = s.place_order("A", "BUY", vis + 500, "MARKET")
    assert r["ok"]
    o = r["order"]
    assert o.status == "PARTIAL_CANCELLED"
    assert o.filled == expected_fill and o.cancelled_qty == (vis + 500 - expected_fill)
    assert not o.is_open and o not in s.portfolio.open_orders()
    # Advancing days must NEVER execute the cancelled remainder
    filled_before = s.portfolio.quantity("A")
    s.tick_many(5)
    assert s.portfolio.quantity("A") == filled_before


def test_market_order_no_fill_cancellation():
    dates = pd.bdate_range("2023-01-02", periods=65)
    df = pd.DataFrame({
        "Open": 100.0, "High": 100.0, "Low": 100.0, "Close": 100.0,
        "Volume": [0.0] * 60 + [1_000_000.0] * 5,
    }, index=dates)
    s = Simulator({"A": df}, None, start_index=59, cash=1_000_000, liquidity=1.0)
    assert s.books["A"].visible_quantity("BUY") == 0
    r = s.place_order("A", "BUY", 10, "MARKET")
    assert not r["ok"]
    assert r["order"].status == "CANCELLED"
    assert r["fill"].filled == 0
    assert not r["order"].is_open and r["order"] not in s.portfolio.open_orders()
    # Advancing to days with fresh liquidity must NOT trigger the cancelled IOC order
    s.tick_many(3)
    assert s.portfolio.quantity("A") == 0


def test_market_order_affordability_uses_executable_liquidity():
    stock = crafted_stock([100.0] * 65, volume=200_000)
    s = Simulator({"A": stock}, None, start_index=59, cash=100_000, liquidity=0.01)
    vis = s.books["A"].visible_quantity("BUY")
    cap = s.daily_participation_cap("A")
    expected_fill = min(vis, cap)
    assert expected_fill * 105 < 100_000 < 10_000 * 100
    r = s.place_order("A", "BUY", 10_000, "MARKET")
    assert r["ok"] and r["fill"].filled == expected_fill
    assert r["order"].status == "PARTIAL_CANCELLED"


def test_competing_buy_orders_reserve_cash():
    stock = flat_then([100.0, 90.0, 90.0])
    s = Simulator({"A": stock}, None, start_index=59, cash=10_000, liquidity=1.0)
    r1 = s.place_order("A", "BUY", 80, "LIMIT", price=95.0)
    assert r1["ok"] and s.portfolio.reserved_cash() > 7_500
    assert s.portfolio.available_cash() < 2_500
    # Second BUY LIMIT competing for same cash must be rejected
    r2 = s.place_order("A", "BUY", 50, "LIMIT", price=95.0)
    assert not r2["ok"] and "available cash" in r2["message"].lower()
    # Even a MARKET BUY exceeding unreserved cash must be rejected
    r3 = s.place_order("A", "BUY", 50, "MARKET")
    assert not r3["ok"]


def test_cancel_releases_reserved_cash():
    stock = flat_then([100.0, 100.0])
    s = Simulator({"A": stock}, None, start_index=59, cash=10_000, liquidity=1.0)
    r1 = s.place_order("A", "BUY", 80, "LIMIT", price=95.0)
    assert r1["ok"] and s.portfolio.available_cash() < 2_500
    assert s.cancel_order(r1["order"].id)
    assert approx(s.portfolio.reserved_cash(), 0.0)
    assert approx(s.portfolio.available_cash(), 10_000.0)
    r2 = s.place_order("A", "BUY", 80, "LIMIT", price=95.0)
    assert r2["ok"]


def test_cash_reservation_updates_on_partial_fill():
    stock = crafted_stock([100.0] * 60 + [90.0] * 4, volume=10_000)
    s = Simulator({"A": stock}, None, start_index=59, cash=100_000, liquidity=0.01)
    r = s.place_order("A", "BUY", 500, "LIMIT", price=95.0)
    assert r["ok"]
    res0 = s.portfolio.reserved_cash()
    assert res0 > 47_500
    s.tick()  # partial fill at 95 (2 shares = 0.02 * 10000 * 0.01)
    o = r["order"]
    assert o.status == "PARTIAL" and o.filled > 0
    assert 0 < s.portfolio.reserved_cash() < res0
    assert approx(s.portfolio.available_cash(), s.portfolio.cash - s.portfolio.reserved_cash())
    # Cancelling releases remaining reservation cleanly
    s.cancel_order(o.id)
    assert approx(s.portfolio.reserved_cash(), 0.0)
    assert approx(s.portfolio.available_cash(), s.portfolio.cash)


def test_sell_quantity_locking_and_partial_fills():
    stock = crafted_stock([100.0] * 60 + [110.0] * 4, volume=10_000)
    s = Simulator({"A": stock}, None, start_index=59, cash=1_000_000, liquidity=1.0)
    s.place_order("A", "BUY", 100)
    r1 = s.place_order("A", "SELL", 60, "LIMIT", price=105.0)
    assert r1["ok"] and s.portfolio.available_quantity("A") == 40
    # Second sell exceeding remaining 40 must fail
    r_bad = s.place_order("A", "SELL", 50, "LIMIT", price=105.0)
    assert not r_bad["ok"]
    # Exact 40 succeeds
    r2 = s.place_order("A", "SELL", 40, "SL", trigger=90.0)
    assert r2["ok"] and s.portfolio.available_quantity("A") == 0


def test_input_validation_rejections():
    stock = flat_then([100.0] * 5)
    s = Simulator({"A": stock}, None, start_index=59, cash=1_000_000, liquidity=1.0)
    assert not s.place_order("NOPE", "BUY", 10)["ok"]                  # unknown symbol
    assert not s.place_order("A", "HOLD", 10)["ok"]                     # invalid side
    assert not s.place_order("A", "BUY", 10, "FOK")["ok"]               # invalid otype
    assert not s.place_order("A", "BUY", 10.5)["ok"]                    # fractional qty
    assert not s.place_order("A", "BUY", True)["ok"]                    # boolean qty
    assert not s.place_order("A", "BUY", -5)["ok"]                      # negative qty
    assert not s.place_order("A", "BUY", float("nan"))["ok"]            # nan qty
    assert not s.place_order("A", "BUY", 5, "LIMIT", price=-10.0)["ok"]
    assert not s.place_order("A", "BUY", 5, "LIMIT", price=float("inf"))["ok"]
    assert not s.place_order("A", "BUY", 5, "LIMIT", price=100.03)["ok"]  # invalid tick for Rs 100 (0.05)
    s.place_order("A", "BUY", 10)
    assert not s.place_order("A", "SELL", 5, "SL", trigger=90.03)["ok"]   # invalid tick trigger


def test_zero_volume_limit_order_no_fill():
    dates = pd.bdate_range("2023-01-02", periods=65)
    vols = [1_000_000.0] * 60 + [0.0] * 5
    closes = [100.0] * 60 + [90.0] * 5
    df = pd.DataFrame({
        "Open": closes, "High": closes, "Low": closes, "Close": closes, "Volume": vols
    }, index=dates)
    s = Simulator({"A": df}, None, start_index=59, cash=1_000_000, liquidity=1.0)
    r = s.place_order("A", "BUY", 10, "LIMIT", price=95.0)
    assert r["ok"]
    s.tick_many(3)
    assert r["order"].filled == 0 and r["order"].status == "OPEN"


def test_stop_loss_gap_down_execution():
    dates = pd.bdate_range("2023-01-02", periods=63)
    opens = [100.0] * 60 + [100.0, 80.0, 80.0]
    closes = [100.0] * 60 + [100.0, 79.0, 80.0]
    highs = np.maximum(opens, closes)
    lows = np.minimum(opens, closes)
    df = pd.DataFrame({"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": 1_000_000.0}, index=dates)
    s = Simulator({"A": df}, None, start_index=59, cash=1_000_000, liquidity=1.0)
    s.place_order("A", "BUY", 50)
    r = s.place_order("A", "SELL", 50, "SL", trigger=92.0)
    s.tick()  # day 60: still 100
    assert r["order"].status == "OPEN"
    s.tick()  # day 61: gaps down at Open=80 (< trigger 92)
    o = r["order"]
    assert o.triggered and o.status == "EXECUTED"
    assert o.avg_price < 81.0  # executes around gap-down open 80, NOT trigger 92


def test_benchmark_no_backward_lookahead():
    dates = pd.bdate_range("2023-01-02", periods=65)
    stock = crafted_stock([100.0] * 65)
    # Benchmark has no observations until day 62
    bench = pd.DataFrame({"Close": [200.0, 210.0, 220.0]}, index=dates[62:])
    s = Simulator({"A": stock}, bench, start_index=59, cash=1_000_000)
    # Benchmark values on day 59..61 must remain NaN/None (no backward-fill from day 62)
    assert np.isnan(s.bench[59]) and np.isnan(s.bench[61])
    assert s.history[0]["benchmark"] is None
    assert s.bench[62] == 200.0


def test_tick_size_slabs_and_historical_boundaries():
    # Pre-2024-06-10 uniform 0.05
    assert tick_size(100.0, date="2023-05-01") == 0.05
    assert tick_size(3000.0, date="2023-05-01") == 0.05
    # 2024-06-10 to 2025-04-14: <250 -> 0.01, >=250 -> 0.05
    assert tick_size(249.99, date="2024-07-01") == 0.01
    assert tick_size(250.00, date="2024-07-01") == 0.05
    assert tick_size(2500.00, date="2024-07-01") == 0.05
    # Post-2025-04-15 (CMTR/67133 boundaries)
    d = "2025-05-01"
    assert tick_size(249.99, date=d) == 0.01
    assert tick_size(250.00, date=d) == 0.05
    assert tick_size(1000.00, date=d) == 0.05
    assert tick_size(1000.10, date=d) == 0.10
    assert tick_size(5000.00, date=d) == 0.10
    assert tick_size(5000.50, date=d) == 0.50
    assert tick_size(10000.00, date=d) == 0.50
    assert tick_size(10001.00, date=d) == 1.00
    assert tick_size(20000.00, date=d) == 1.00
    assert tick_size(20005.00, date=d) == 5.00
    # Decimal-safe rounding & validation
    assert round_tick(1500.14, tick=0.10) == 1500.10
    assert round_tick(1500.16, tick=0.10) == 1500.20
    assert is_valid_tick(1500.10, tick=0.10) and not is_valid_tick(1500.15, tick=0.10)
    # Per-security override
    assert tick_size(200.0, date=d, symbol="XYZ", custom_ticks={"XYZ": 0.25}) == 0.25


def test_quote_consistency_with_impact_and_decay():
    b = OrderBook("X", liquidity=0.05)
    b.set_day(1000.0, 1_000_000, date="2024-01-05")
    r1 = b.execute("BUY", 800)
    assert r1.slippage_total > 0 and b.impact > 0
    # Next day, residual impact decays by REFILL; quotes rebuild around (base + impact)
    b.set_day(1000.0, 1_000_000, date="2024-01-08")
    assert b.best_bid() < b.ltp < b.best_ask()
    # Buying on the next day must NEVER produce negative slippage from stale anchors
    r2 = b.estimate("BUY", 10)
    assert r2.slippage_total > 0 and r2.avg_price >= b.ltp


def test_slippage_decomposition_buy_and_sell():
    b = OrderBook("X", liquidity=0.05)
    b.set_day(1000.0, 1_000_000, date="2024-01-05")
    for side in ("BUY", "SELL"):
        res = b.estimate(side, 400)
        dec = res.decomposition()
        assert dec["best_bid"] < dec["ref_price"] < dec["best_ask"]
        assert approx(dec["mid_price"], 0.5 * (dec["best_bid"] + dec["best_ask"]))
        assert dec["spread_cost_total"] > 0
        assert dec["market_impact_total"] > 0
        assert approx(dec["spread_cost_total"] + dec["market_impact_total"], dec["implementation_shortfall"])
        assert approx(dec["implementation_shortfall"], res.slippage_total)


def test_zero_liquidity_orderbook():
    b = OrderBook("X", liquidity=1.0)
    b.set_day(500.0, 0.0, date="2024-01-05")
    assert b.visible_quantity("BUY") == 0 and b.visible_quantity("SELL") == 0
    r = b.execute("BUY", 10)
    assert r.filled == 0 and r.remaining == 10 and b.impact == 0.0


def test_cumulative_brokerage_cap_across_partial_fills():
    p = Portfolio(1_000_000.0)
    o = Order(p.new_order_id(), "A", "BUY", "LIMIT", 1000, "2024-01-02", price=100.0)
    p.orders.append(o)
    # 5 fills of 200 shares * Rs 100 = Rs 20,000 each -> total turnover Rs 1,00,000
    for k in range(5):
        p.apply_fill(o, [(100.0, 200)], f"2024-01-0{k+2}")
    assert o.status == "EXECUTED"
    assert approx(o.brokerage_charged, 20.0)  # Cumulative Rs 20 cap across all 5 fills!


def test_gst_includes_sebi_and_charge_accounting():
    c = charges("BUY", 1_000_000.0)
    expected_gst = round((c["brokerage"] + c["exchange"] + c["ipft"] + c["sebi"]) * 0.18, 2)
    assert approx(c["gst"], expected_gst)
    assert approx(c["total"], c["brokerage"] + c["stt"] + c["exchange"] + c["ipft"] + c["sebi"] + c["gst"] + c["stamp"])


def test_gross_net_pnl_and_portfolio_conservation():
    p = Portfolio(500_000.0)
    o1 = Order(p.new_order_id(), "A", "BUY", "MARKET", 100, "2024-01-02")
    p.orders.append(o1)
    f1 = p.apply_fill(o1, [(100.0, 100)], "2024-01-02")
    o2 = Order(p.new_order_id(), "A", "SELL", "MARKET", 50, "2024-01-03")
    p.orders.append(o2)
    f2 = p.apply_fill(o2, [(120.0, 50)], "2024-01-03")
    prices = {"A": 130.0}
    summ = p.pnl_summary(prices)
    # Gross realized = (120 - 100)*50 = 1000; unrealized = (130 - 100)*50 = 1500
    assert approx(summ["gross_realized_pnl"], 1000.0)
    assert approx(summ["unrealized_pnl"], 1500.0)
    assert approx(summ["total_charges"], f1 + f2)
    assert approx(summ["net_total_pnl"], summ["gross_realized_pnl"] + summ["unrealized_pnl"] - summ["total_charges"])
    assert approx(summ["total_value"] - p.starting_cash, summ["net_total_pnl"])


def test_save_load_preserves_reservations_and_cumulative_brokerage():
    stock = crafted_stock([100.0] * 60 + [90.0] * 5, volume=10_000)
    s = Simulator({"A": stock}, None, start_index=59, cash=200_000, liquidity=0.01)
    r = s.place_order("A", "BUY", 500, "LIMIT", price=95.0)
    s.tick()  # partial fill + updated brokerage_charged + updated reserved_cash
    path = os.path.join(tempfile.mkdtemp(), "saved", "session.json")
    s.save(path)
    t = Simulator({"A": stock}, None, start_index=59, cash=200_000, liquidity=0.01)
    t.load(path)
    assert approx(t.portfolio.reserved_cash(), s.portfolio.reserved_cash())
    assert approx(t.portfolio.available_cash(), s.portfolio.available_cash())
    assert approx(t.portfolio.orders[0].brokerage_charged, s.portfolio.orders[0].brokerage_charged)
    # Also test loading legacy V1 payload without reserved_cash field
    with open(path) as f:
        legacy = __import__("json").load(f)
    for o in legacy["portfolio"]["orders"]:
        o.pop("reserved_cash", None)
    with open(path, "w") as f:
        __import__("json").dump(legacy, f)
    u = Simulator({"A": stock}, None, start_index=59, cash=200_000, liquidity=0.01)
    u.load(path)
    assert u.portfolio.reserved_cash() > 0


def test_var_and_cvar_definitions():
    # Synthetic terminal distribution: 100 paths evenly 51..150, current_value = 100
    vals = np.column_stack([np.full(100, 100.0), np.arange(51.0, 151.0)])
    summ = mc.risk_summary(vals, 100.0)
    assert summ["p5"] == summ["p5_value"]
    assert summ["var_5_loss"] == summ["worst_case_loss"]
    assert approx(summ["var_5_loss"], max(0.0, 100.0 - summ["p5"]))
    assert summ["cvar_5_loss"] >= summ["var_5_loss"]
    # When all terminal paths exceed current value, VaR and CVaR loss must be 0
    up_vals = np.column_stack([np.full(100, 100.0), np.arange(110.0, 210.0)])
    summ_up = mc.risk_summary(up_vals, 100.0)
    assert summ_up["var_5_loss"] == 0.0 and summ_up["cvar_5_loss"] == 0.0


def test_montecarlo_validation_and_walk_forward():
    bad = pd.DataFrame({"A": [100.0, -5.0, 102.0]})
    try:
        mc.calibrate(bad)
        raise AssertionError("Negative price should fail calibration")
    except ValueError:
        pass
    close = pd.DataFrame({
        "A": gbm_stock(11, n=1800, start="2019-01-01")["Close"],
        "B": gbm_stock(22, n=1800, start="2019-01-01")["Close"],
    })
    wf = mc.run_walk_forward(close, horizon=120, n_paths=300, seed=42)
    assert wf["summary"]["n_windows"] >= 3
    assert 0.0 <= wf["summary"]["mean_portfolio_coverage"] <= 1.0
    assert 0.0 <= wf["summary"]["simultaneous_portfolio_coverage_rate"] <= 1.0
    assert len(wf["limitations"]) >= 4


def test_data_cleaning_validation_and_empty_protection():
    dates = pd.to_datetime(["2024-01-03", "2024-01-01", "2024-01-01", "2024-01-04",
                            "2024-01-05", "2024-01-08", "2024-01-09", "2024-01-10"])
    raw = pd.DataFrame({
        "Open":   [100.0, 100.0, 100.0, np.nan, float("inf"), 100.0, 105.0, 101.0],
        "High":   [105.0, 105.0, 105.0, 105.0, 105.0, 102.0, 102.0, 105.0],
        "Low":    [99.0,  99.0,  99.0,  99.0,  99.0,  99.0,  104.0, 99.0],  # row 6 Low>High; row 5 Open/Close check
        "Close":  [102.0, 102.0, 102.0, 102.0, 102.0, 100.0, 103.0, 103.0],
        "Volume": [1000,  1000,  1000,  1000,  1000,  -50,   1000,  1000],  # row 5 negative vol
    }, index=dates)
    cleaned, rep = data_mod.clean(raw, "TEST")
    assert len(cleaned) == 3  # sorted unique valid rows: 2024-01-01, 2024-01-03, 2024-01-10
    assert cleaned.index.is_monotonic_increasing
    assert (cleaned["Open"] >= cleaned["Low"]).all() and (cleaned["Open"] <= cleaned["High"]).all()
    assert (cleaned["Close"] >= cleaned["Low"]).all() and (cleaned["Close"] <= cleaned["High"]).all()
    assert (cleaned["Volume"] >= 0).all()
    # Missing required columns raises ValueError
    try:
        data_mod.clean(pd.DataFrame({"Close": [100.0]}), "BAD")
        raise AssertionError("Should fail on missing OHLCV columns")
    except ValueError:
        pass
    # Empty protection never overwrites existing CSV
    tmp = tempfile.mkdtemp()
    dest = os.path.join(tmp, "TEST.csv")
    cleaned.to_csv(dest)
    try:
        data_mod._save_csv_safe(cleaned.iloc[0:0], dest)
        raise AssertionError("Refuse saving empty df")
    except ValueError:
        pass
    assert len(pd.read_csv(dest)) == 3
    # IST timezone handling avoids UTC date shift
    ist_idx = pd.to_datetime(["2024-01-15 00:00:00+05:30", "2024-01-16 00:00:00+05:30"])
    ist_df = pd.DataFrame({
        "Open": [100.0, 101.0], "High": [102.0, 103.0],
        "Low": [99.0, 100.0], "Close": [101.0, 102.0], "Volume": [1000, 1000]
    }, index=ist_idx)
    c_ist, _ = data_mod.clean(ist_df, "IST")
    assert [str(d.date()) for d in c_ist.index] == ["2024-01-15", "2024-01-16"]


def test_indicators_sma_ema_and_rsi_edge_cases():
    s = pd.Series([float(i) for i in range(1, 31)])
    sm = ind.sma(s, 5)
    assert sm.iloc[:4].isna().all() and approx(sm.iloc[4], 3.0)
    em = ind.ema(s, 5)
    assert em.iloc[:4].isna().all() and em.iloc[4:].notna().all()

    # RSI warm-up + pure rising = 100
    r_up = ind.rsi(pd.Series([100.0 + i for i in range(30)]), window=14)
    assert r_up.iloc[:14].isna().all()
    assert (r_up.iloc[14:] == 100.0).all()

    # RSI pure falling = 0
    r_dn = ind.rsi(pd.Series([100.0 - i for i in range(30)]), window=14)
    assert r_dn.iloc[:14].isna().all()
    assert (r_dn.iloc[14:] == 0.0).all()

    # RSI completely flat = 50.0 (no NaN)
    r_flat = ind.rsi(pd.Series([100.0] * 30), window=14)
    assert r_flat.iloc[:14].isna().all()
    assert (r_flat.iloc[14:] == 50.0).all()


def test_orderbook_recalculates_bids_and_asks_after_trade():
    b = OrderBook("X", liquidity=0.05)
    b.set_day(1000.0, 1_000_000, date="2024-01-05")
    vis_ask0 = b.visible_quantity("BUY")
    vis_bid0 = b.visible_quantity("SELL")
    bid0 = b.best_bid()
    r1 = b.execute("BUY", 800)
    assert r1.filled == 800
    assert b.ltp > 1000.0
    # Immediate quote recalculation: best_bid MUST move up with updated LTP, NOT stay at 999.90
    assert b.best_bid() > bid0
    assert b.best_bid() < b.ltp < b.best_ask()
    # Tick-size alignment and level ordering must hold
    assert is_valid_tick(b.best_bid(), tick=b.current_tick)
    assert is_valid_tick(b.best_ask(), tick=b.current_tick)
    assert np.all(np.diff(b._levels("BUY")[0]) > 0) and np.all(np.diff(b._levels("SELL")[0]) < 0)
    # Consumed ask depth MUST stay consumed (NO artificial replenishment!)
    assert b.visible_quantity("BUY") == vis_ask0 - 800
    assert b.visible_quantity("SELL") == vis_bid0

    # Subsequent SELL on same day executes against the UPDATED bids, NOT stale anchor
    r2 = b.execute("SELL", 200)
    assert r2.filled == 200
    assert r2.avg_price > bid0
    assert b.best_bid() < b.ltp < b.best_ask()
    assert b.visible_quantity("SELL") == vis_bid0 - 200
    # Partial second BUY sees preserved depletion
    vis_mid = b.visible_quantity("BUY")
    r3 = b.execute("BUY", vis_mid + 50)
    assert r3.filled == vis_mid and b.visible_quantity("BUY") == 0


def test_aggregate_daily_participation_budget_shared_across_orders():
    # V=10,000, PARTICIPATION=0.02, liquidity=1.0 -> exact aggregate cap = 200 shares/day
    stock_a = crafted_stock([100.0] * 60 + [90.0] * 5, volume=10_000)
    stock_b = crafted_stock([100.0] * 60 + [90.0] * 5, volume=20_000)
    s = Simulator({"A": stock_a, "B": stock_b}, None, start_index=59, cash=5_000_000, liquidity=1.0)
    assert s.daily_participation_cap("A") == 200
    assert s.daily_participation_cap("B") == 400

    # Three pending BUY LIMIT orders of 200 shares each -> total filled MUST NOT exceed 200!
    o1 = s.place_order("A", "BUY", 200, "LIMIT", price=95.0)["order"]
    o2 = s.place_order("A", "BUY", 200, "LIMIT", price=95.0)["order"]
    o3 = s.place_order("A", "BUY", 200, "LIMIT", price=95.0)["order"]
    # Stock B independent order
    ob = s.place_order("B", "BUY", 300, "LIMIT", price=95.0)["order"]

    s.tick()  # Day 60 drops to 90
    total_a_day1 = o1.filled + o2.filled + o3.filled
    assert total_a_day1 == 200
    # Deterministic FIFO priority: o1 fills 200, o2 & o3 still 0
    assert o1.filled == 200 and o2.filled == 0 and o3.filled == 0
    # Stock B has an independent 400 budget
    assert ob.filled == 300
    # Calling additional MARKET execution same day on A must see 0 remaining allowance!
    mkt = s.place_order("A", "BUY", 50, "MARKET")
    assert not mkt["ok"] and mkt["fill"].filled == 0

    # Next trading session resets daily allowance cleanly
    s.tick()
    assert s.remaining_daily_budget("A") == 0 or (o2.filled == 200)
    assert o2.filled == 200 and o3.filled == 0


def test_aggregate_budget_mixed_buy_sell_and_partial_fills():
    dates = pd.bdate_range("2023-01-02", periods=65)
    # Volume=10_000 -> cap=200/day; Day 61 drops then stays flat
    df = pd.DataFrame({
        "Open": 100.0, "High": 105.0, "Low": 95.0, "Close": 100.0,
        "Volume": [1_000_000.0] * 60 + [10_000.0] * 5,
    }, index=dates)
    s = Simulator({"A": df}, None, start_index=59, cash=5_000_000, liquidity=1.0)
    s.place_order("A", "BUY", 500, "MARKET")  # Build inventory on Day 59 (high volume)
    s.tick()  # Day 60: cap = 200
    assert s.daily_participation_cap("A") == 200
    # BUY 120 market consumes 120 of 200 budget -> 80 remaining
    r_buy = s.place_order("A", "BUY", 120, "MARKET")
    assert r_buy["ok"] and r_buy["fill"].filled == 120
    assert s.remaining_daily_budget("A") == 80
    # Repeated estimate must not reset allowance
    est, _ = s.estimate("A", "SELL", 150, "MARKET")
    assert est.filled <= 80
    assert s.remaining_daily_budget("A") == 80
    # SELL 150 market can only fill 80 remaining out of shared 200 budget
    r_sell = s.place_order("A", "SELL", 150, "MARKET")
    assert r_sell["ok"] and r_sell["fill"].filled == 80
    assert r_sell["order"].status == "PARTIAL_CANCELLED"
    assert s.remaining_daily_budget("A") == 0


def test_nse_march_2026_charges_and_intraday_vs_delivery():
    one_crore = 10_000_000.0
    del_buy = charges("BUY", one_crore, segment="DELIVERY", trade_date="2026-03-15")
    del_sell = charges("SELL", one_crore, segment="DELIVERY", trade_date="2026-03-15")
    assert approx(del_buy["exchange"], 306.99)
    assert approx(del_buy["ipft"], 0.01)
    assert approx(del_buy["exchange"] + del_buy["ipft"], 307.00)
    assert approx(del_buy["sebi"], 10.00)
    assert approx(del_buy["stt"], 10_000.00)
    assert approx(del_buy["stamp"], 1_500.00)
    assert approx(del_buy["brokerage"], 20.00)
    assert approx(del_buy["gst"], round((20.0 + 306.99 + 0.01 + 10.0) * 0.18, 2))
    assert approx(del_sell["stamp"], 0.0) and approx(del_sell["stt"], 10_000.00)

    # Intraday cash rates: 0.025% STT on SELL only, 0.003% stamp duty on BUY only
    intra_buy = charges("BUY", one_crore, segment="INTRADAY", trade_date="2026-03-15")
    intra_sell = charges("SELL", one_crore, segment="INTRADAY", trade_date="2026-03-15")
    assert intra_buy["stt"] == 0.0 and approx(intra_buy["stamp"], 300.00)
    assert approx(intra_sell["stt"], 2_500.00) and intra_sell["stamp"] == 0.0

    # Effective-dated historical breakdown prior to March 1, 2026
    hist_buy = charges("BUY", one_crore, segment="DELIVERY", trade_date="2025-05-01")
    assert approx(hist_buy["exchange"], 297.00) and approx(hist_buy["ipft"], 10.00)


def test_var_p5_distinction_exact_synthetic():
    # Exact 100 outcomes: 60..159 on V0 = 100,000 -> P5 value around 64.95*1000? Construct clean 100k exact percentiles
    # 101 paths so percentiles are exact integers: terminal 80_000..180_000 (step 1_000), P5 = 85_000 -> Wait:
    # Make exact P5 = 80_000 with 101 paths starting at 100_000:
    # 5 paths = 70_000, 1 path = 80_000 (5th idx!), 95 paths = 110_000..204_000
    final = np.array([70_000.0] * 5 + [80_000.0] + [110_000.0 + 1000.0 * k for k in range(95)])
    vals = np.column_stack([np.full(len(final), 100_000.0), final])
    summ = mc.risk_summary(vals, 100_000.0)
    assert approx(summ["p5_value"], 80_000.0)
    assert approx(summ["var_5_loss"], 20_000.0)
    assert approx(summ["var_5_pct"], 20.0)
    # Bottom 5% tail is [70_000]*5 + [80_000] -> mean = 430_000/6 = 71_666.67 -> cvar_loss = 28_333.33
    assert summ["cvar_5_loss"] > summ["var_5_loss"]


def test_montecarlo_predictive_t_and_evaluation_metrics():
    close = pd.DataFrame({
        "A": gbm_stock(11, n=1800, start="2019-01-01")["Close"],
        "B": gbm_stock(22, n=1800, start="2019-01-01")["Close"],
    })
    comp = mc.compare_models_walk_forward(close, horizons=(60, 120), n_paths=300, seed=42)
    assert len(comp) == 4
    methods = {row["method"] for row in comp}
    assert methods == {"gbm", "predictive_t"}
    for row in comp:
        assert row["mean_portfolio_rmse"] >= 0
        assert row["mean_portfolio_interval_score"] > 0
        assert 0.0 <= row["mean_portfolio_var_exception_rate"] <= 1.0


def test_data_dynamic_end_date_and_multiindex():
    # Pre-close timestamp (00:00 IST on Wed) rolls back to Tue completed session -> exclusive Wed
    assert data_mod.default_end_date(now="2026-11-25 00:00:00", use_env=False) == "2026-11-25"
    # Post-close timestamp (16:30 IST on Wed) includes Wed -> exclusive Thu
    assert data_mod.default_end_date(now="2026-11-25 16:30:00", use_env=False) == "2026-11-26"
    # MultiIndex flattening support
    idx = pd.date_range("2025-01-01", periods=3)
    cols = pd.MultiIndex.from_product([["Open", "High", "Low", "Close", "Volume"], ["RELIANCE.NS"]])
    raw = pd.DataFrame([[100, 105, 99, 102, 1000]] * 3, index=idx, columns=cols)
    cleaned, _ = data_mod.clean(raw, "REL")
    assert list(cleaned.columns) == data_mod.COLUMNS and len(cleaned) == 3


# ---------- Second-Round Regression & Statistical Tests ----------

def test_engine_delivery_vs_intraday_segment_end_to_end():
    stock = crafted_stock([100.0] * 60 + [100.0] * 5, volume=1_000_000)
    # Use post-2026-03-01 dates so current stamp/STT/FA73061 apply clearly
    dates = pd.bdate_range("2026-01-01", periods=65)
    df = stock.copy()
    df.index = dates
    s = Simulator({"A": df}, None, start_index=59, cash=1_000_000.0, liquidity=1.0)
    assert str(s.today.date()) >= "2026-03-01"

    # 1. Invalid segment rejected safely
    assert not s.place_order("A", "BUY", 10, "MARKET", segment="FNO")["ok"]

    # 2. Estimate matches settlement for INTRADAY BUY (0% STT, 0.003% stamp) vs DELIVERY BUY (0.1% STT, 0.015% stamp)
    est_intra, fee_est_i = s.estimate("A", "BUY", 100, "MARKET", segment="INTRADAY")
    est_del, fee_est_d = s.estimate("A", "BUY", 100, "MARKET", segment="DELIVERY")
    assert fee_est_i < fee_est_d

    cash_before = s.portfolio.cash
    r_ibuy = s.place_order("A", "BUY", 100, "MARKET", segment="INTRADAY")
    assert r_ibuy["ok"] and r_ibuy["order"].segment == "INTRADAY"
    tx_ibuy = s.portfolio.transactions[-1]
    assert tx_ibuy["segment"] == "INTRADAY" and tx_ibuy["stt"] == 0.0
    assert approx(tx_ibuy["charges"], fee_est_i)
    assert approx(s.portfolio.cash, cash_before - r_ibuy["fill"].notional - tx_ibuy["charges"])

    # Intraday SELL pays 0.025% STT (NOT 0.1% Delivery STT)
    r_isell = s.place_order("A", "SELL", 100, "MARKET", segment="INTRADAY")
    assert r_isell["ok"] and r_isell["order"].segment == "INTRADAY"
    tx_isell = s.portfolio.transactions[-1]
    assert tx_isell["segment"] == "INTRADAY" and approx(tx_isell["stt"], round(r_isell["fill"].notional * 0.00025, 2))
    assert "A" not in s.portfolio.holdings

    # 3. Delivery BUY & SELL apply Delivery STT (0.1%) & Delivery Stamp (0.015% buy only)
    r_dbuy = s.place_order("A", "BUY", 100, "MARKET", segment="DELIVERY")
    assert r_dbuy["ok"] and s.portfolio.transactions[-1]["segment"] == "DELIVERY"
    assert s.portfolio.transactions[-1]["stt"] > 0 and s.portfolio.transactions[-1]["stamp"] > 0
    r_dsell = s.place_order("A", "SELL", 100, "MARKET", segment="DELIVERY")
    assert r_dsell["ok"] and approx(s.portfolio.transactions[-1]["stt"], round(r_dsell["fill"].notional * 0.001, 2))
    assert s.portfolio.transactions[-1]["stamp"] == 0.0


def test_delivery_partial_fill_segment_preservation_and_brokerage_cap():
    dates = pd.bdate_range("2026-01-01", periods=65)
    df = pd.DataFrame({
        "Open": [100.0] * 60 + [90.0] * 5,
        "High": [100.0] * 60 + [95.0] * 5,
        "Low":  [100.0] * 60 + [90.0] * 5,
        "Close": [100.0] * 60 + [92.0] * 5,
        "Volume": [100_000.0] * 60 + [25_000.0, 25_000.0, 200_000.0, 200_000.0, 200_000.0],
    }, index=dates)
    s = Simulator({"A": df}, None, start_index=59, cash=500_000.0, liquidity=1.0)
    est_need = s._cash_needed("A", 1000, "LIMIT", 95.0, segment="DELIVERY")
    r = s.place_order("A", "BUY", 1000, "LIMIT", price=95.0, segment="DELIVERY")
    assert r["ok"] and r["order"].segment == "DELIVERY"
    assert approx(s.portfolio.reserved_cash(), est_need)

    s.tick()  # Day 60 fills 500 @ 90.0
    o = r["order"]
    assert o.status == "PARTIAL" and o.filled == 500 and o.segment == "DELIVERY"
    assert s.portfolio.transactions[-1]["segment"] == "DELIVERY"
    assert s.portfolio.transactions[-1]["stt"] > 0

    s.tick()  # Day 61 fills remaining 500 @ 90.0
    assert o.status == "EXECUTED" and o.filled == 1000 and o.segment == "DELIVERY"
    assert approx(o.brokerage_charged, 20.00)
    assert approx(sum(t["brokerage"] for t in s.portfolio.transactions if t["order_id"] == o.id), 20.00)


def test_intraday_partial_fill_same_session_expiry_and_brokerage_cap():
    dates = pd.bdate_range("2026-01-01", periods=65)
    df = pd.DataFrame({
        "Open": [500.0] * 60 + [480.0] * 5,
        "High": [500.0] * 60 + [505.0] * 5,
        "Low":  [500.0] * 60 + [480.0] * 5,
        "Close": [500.0] * 60 + [490.0] * 5,
        "Volume": [1_000_000.0] * 65,
    }, index=dates)
    s = Simulator({"A": df}, None, start_index=59, cash=2_000_000.0, liquidity=0.01)
    vis = s.books["A"].visible_quantity("BUY")
    cap = s.daily_participation_cap("A")  # int(0.02 * 1e6 * 0.01) = 200 shares
    # INTRADAY BUY reserves equal future SELL capacity, so only half of the raw
    # daily participation cap is available for opening inventory.
    first_fill = min(vis, cap // 2)
    assert first_fill == 100
    r = s.place_order("A", "BUY", first_fill + 300, "LIMIT", price=510.0, segment="INTRADAY")
    assert r["ok"]
    o = r["order"]
    assert o.status == "PARTIAL" and o.filled == first_fill and o.remaining == 300
    assert s.portfolio.reserved_cash() > 0

    # A second partial fill brings cumulative notional above Rs 1,00,000 while
    # keeping the synthetic test fill within the total round-trip participation cap.
    s.portfolio.apply_fill(o, [(510.0, 100)], s.today.date())
    assert o.filled == first_fill + 100 and o.remaining == 200
    assert o.value_filled > 100_000.0
    assert approx(o.brokerage_charged, 20.00)

    # Session end expires the remaining 200 shares, preserves the 200 completed shares,
    # and releases the BUY cash reservation.
    s.tick()
    assert o.status == "EXPIRED" and o.filled == first_fill + 100 and o.cancelled_qty == 200
    assert o.expired_date == str(dates[59].date())
    assert approx(s.portfolio.reserved_cash(), 0.0)
    assert approx(s.portfolio.available_cash(), s.portfolio.cash)
    assert s.portfolio.quantity("A", segment="INTRADAY") == first_fill + 100
    assert s.portfolio.quantity("A", segment="DELIVERY") == 0


def test_cvar_empirical_quantile_ties_and_edge_cases():
    # 1. Reproduced example: N=101, 5 paths=70k, 1 path=80k (P5), 95 paths=110k..204k on V0=100k
    final = np.array([70_000.0] * 5 + [80_000.0] + [110_000.0 + 1000.0 * k for k in range(95)])
    vals = np.column_stack([np.full(len(final), 100_000.0), final])
    summ = mc.risk_summary(vals, 100_000.0)
    assert approx(summ["var_5_loss"], 20_000.0)
    assert abs(summ["cvar_5_loss"] - 29_900.99) < 0.01

    # 2. Many repeated values tied at 5th percentile threshold (50 tied @ 80k!)
    tied = np.array([70_000.0] * 2 + [80_000.0] * 50 + [110_000.0] * 49)
    vals_tied = np.column_stack([np.full(len(tied), 100_000.0), tied])
    summ_tied = mc.risk_summary(vals_tied, 100_000.0)
    expected_tail_mean = (2 * 70_000.0 + 3.05 * 80_000.0) / 5.05
    assert abs(summ_tied["cvar_5_loss"] - (100_000.0 - expected_tail_mean)) < 0.01

    # 3. Many identical values (degenerate zero-vol distribution)
    same = np.column_stack([np.full(50, 100_000.0), np.full(50, 90_000.0)])
    s_same = mc.risk_summary(same, 100_000.0)
    assert approx(s_same["var_5_loss"], 10_000.0) and approx(s_same["cvar_5_loss"], 10_000.0)

    # 4. Small samples (N=1, N=5)
    small = np.column_stack([np.full(5, 100.0), np.array([70.0, 90.0, 105.0, 110.0, 120.0])])
    s_small = mc.risk_summary(small, 100.0)
    assert approx(s_small["cvar_5_loss"], 30.0)  # m=0.25 <= 1 -> worst outcome 70.0
    assert approx(mc.risk_summary(np.array([[100.0, 85.0]]), 100.0)["cvar_5_loss"], 15.0)

    # 5. All positive returns -> VaR and CVaR loss strictly 0
    pos = np.column_stack([np.full(100, 100.0), np.linspace(105.0, 200.0, 100)])
    s_pos = mc.risk_summary(pos, 100.0)
    assert s_pos["var_5_loss"] == 0.0 and s_pos["cvar_5_loss"] == 0.0

    # 6. Continuous distribution no ties -> CVaR >= VaR
    cont = np.column_stack([np.full(1000, 100.0), np.linspace(50.0, 150.0, 1000)])
    s_cont = mc.risk_summary(cont, 100.0)
    assert s_cont["cvar_5_loss"] >= s_cont["var_5_loss"] > 0

    # 7. Non-finite rejection
    try:
        mc.risk_summary(np.array([[100.0, np.nan]]), 100.0)
        raise AssertionError("Should reject NaN terminal values")
    except ValueError:
        pass


def test_completed_session_end_date_and_override_validation():
    # Market open weekday (Wed 12:00 IST) -> latest completed is Tue -> exclusive is Wed
    assert data_mod.latest_completed_session_date("2026-11-25 12:00:00").strftime("%Y-%m-%d") == "2026-11-24"
    assert data_mod.default_end_date("2026-11-25 12:00:00", use_env=False) == "2026-11-25"
    # Weekend (Sun 2026-11-22) -> rolls back to Fri 2026-11-20 -> exclusive Sat 2026-11-21
    assert data_mod.latest_completed_session_date("2026-11-22 14:00:00").strftime("%Y-%m-%d") == "2026-11-20"
    assert data_mod.default_end_date("2026-11-22 14:00:00", use_env=False) == "2026-11-21"
    # Monday open (Mon 10:00 IST 2026-11-23) -> rolls back over weekend to Fri 2026-11-20
    assert data_mod.latest_completed_session_date("2026-11-23 10:00:00").strftime("%Y-%m-%d") == "2026-11-20"

    # Environment override validation (future & malformed rejected)
    old_env = os.environ.get("STOCK_SIM_END_DATE")
    try:
        os.environ["STOCK_SIM_END_DATE"] = "2099-01-01"
        try:
            data_mod.default_end_date("2026-11-25 17:00:00", use_env=True)
            raise AssertionError("Future override should be rejected")
        except ValueError:
            pass
        os.environ["STOCK_SIM_END_DATE"] = "not-a-date"
        try:
            data_mod.default_end_date("2026-11-25 17:00:00", use_env=True)
            raise AssertionError("Malformed override should be rejected")
        except ValueError:
            pass
        os.environ["STOCK_SIM_END_DATE"] = "2025-12-31"
        assert data_mod.default_end_date("2026-11-25 17:00:00", use_env=True) == "2025-12-31"
    finally:
        if old_env is None:
            os.environ.pop("STOCK_SIM_END_DATE", None)
        else:
            os.environ["STOCK_SIM_END_DATE"] = old_env

    # Dataset summary inspects actual loaded CSVs
    summ = data_mod.dataset_summary()
    assert summ["first_date"] is not None and summ["latest_date"] is not None and summ["equity_rows"] > 100


def test_historical_stamp_duty_boundaries():
    one_crore = 10_000_000.0
    # Pre July 1, 2020: historical pre-unified stamp duty is 0.0 (not fabricated)
    pre_buy = charges("BUY", one_crore, segment="DELIVERY", trade_date="2020-06-30")
    assert pre_buy["stamp"] == 0.0 and pre_buy["stt"] == 10_000.0
    # On and after July 1, 2020: centralized 0.015% delivery / 0.003% intraday on BUY only
    post_buy_del = charges("BUY", one_crore, segment="DELIVERY", trade_date="2020-07-01")
    post_buy_int = charges("BUY", one_crore, segment="INTRADAY", trade_date="2020-07-01")
    post_sell = charges("SELL", one_crore, segment="DELIVERY", trade_date="2020-07-01")
    assert approx(post_buy_del["stamp"], 1_500.0)
    assert approx(post_buy_int["stamp"], 300.0)
    assert post_sell["stamp"] == 0.0
    # Explicit state-level override works for pre-2020 analysis
    custom_pre = charges("BUY", one_crore, segment="DELIVERY", trade_date="2019-05-10", stamp_pct=0.0001)
    assert approx(custom_pre["stamp"], 1_000.0)


def test_predictive_t_independence_and_correlation_statistics():
    mu = np.array([0.0003, 0.0002])
    cov = np.array([[0.015 ** 2, 0.7 * 0.015 * 0.02], [0.7 * 0.015 * 0.02, 0.02 ** 2]])
    s0 = np.array([100.0, 200.0])
    ek = np.array([3.0, 3.0])

    # 1. Independent Gaussian
    g_ind = mc.simulate_paths(s0, mu, cov, 20, n_paths=1500, correlated=False, seed=7, method="gbm")
    lr_gi = np.diff(np.log(g_ind), axis=1).reshape(-1, 2)
    assert abs(np.corrcoef(lr_gi.T)[0, 1]) < 0.03
    assert abs(np.corrcoef(np.abs(lr_gi).T)[0, 1]) < 0.03

    # 2. Independent Predictive-t: BOTH linear corr AND abs-return (volatility) corr near 0!
    t_ind = mc.simulate_paths(s0, mu, cov, 20, n_paths=1500, correlated=False, seed=7,
                              method="predictive_t", n_days=1000, excess_kurtosis=ek)
    lr_ti = np.diff(np.log(t_ind), axis=1).reshape(-1, 2)
    assert abs(np.corrcoef(lr_ti.T)[0, 1]) < 0.04
    assert abs(np.corrcoef(np.abs(lr_ti).T)[0, 1]) < 0.04

    # 3. Correlated Predictive-t: preserves linear correlation (~0.7) AND shared tail dependence (> 0.05)
    t_cor = mc.simulate_paths(s0, mu, cov, 20, n_paths=1500, correlated=True, seed=7,
                              method="predictive_t", n_days=1000, excess_kurtosis=ek)
    lr_tc = np.diff(np.log(t_cor), axis=1).reshape(-1, 2)
    assert abs(np.corrcoef(lr_tc.T)[0, 1] - 0.7) < 0.05
    assert np.corrcoef(np.abs(lr_tc).T)[0, 1] > 0.25

    # 4. Exact seed reproducibility
    t_ind_2 = mc.simulate_paths(s0, mu, cov, 20, n_paths=1500, correlated=False, seed=7,
                                method="predictive_t", n_days=1000, excess_kurtosis=ek)
    assert np.array_equal(t_ind, t_ind_2)


# ---------- Final Round-3 Regression Tests: Intraday Expiry & Segment Segregation ----------

def test_intraday_pending_orders_expire_at_session_end_and_release_reservations():
    # Setup: Day 59 is 2026-03-25/26, Day 60 dips to 85 (would trigger BUY 95 / SELL SL 90 / SELL LIMIT 105 if still open)
    dates = pd.bdate_range("2026-01-01", periods=65)
    df = pd.DataFrame({
        "Open":  [100.0] * 60 + [110.0, 85.0, 90.0, 95.0, 100.0],
        "High":  [100.0] * 60 + [112.0, 95.0, 95.0, 100.0, 105.0],
        "Low":   [100.0] * 60 + [85.0,  85.0, 85.0, 90.0,  95.0],
        "Close": [100.0] * 60 + [92.0,  90.0, 92.0, 96.0,  102.0],
        "Volume": [1_000_000.0] * 65,
    }, index=dates)
    s = Simulator({"A": df}, None, start_index=59, cash=500_000.0, liquidity=1.0)
    # Buy intraday holdings first so we can test INTRADAY SELL LIMIT and SL pending orders too
    s.place_order("A", "BUY", 20, "MARKET", segment="INTRADAY")
    # Also buy delivery to confirm DELIVERY limit orders persist across session end
    r_del_lim = s.place_order("A", "BUY", 10, "LIMIT", price=95.0, segment="DELIVERY")

    r_buy_lim = s.place_order("A", "BUY", 50, "LIMIT", price=95.0, segment="INTRADAY")
    r_sell_lim = s.place_order("A", "SELL", 10, "LIMIT", price=105.0, segment="INTRADAY")
    r_sell_sl = s.place_order("A", "SELL", 10, "SL", trigger=90.0, segment="INTRADAY")
    assert r_buy_lim["ok"] and r_sell_lim["ok"] and r_sell_sl["ok"] and r_del_lim["ok"]
    assert s.portfolio.reserved_cash() > 4_700
    assert s.portfolio.locked_quantity("A", segment="INTRADAY") == 20
    assert s.portfolio.available_quantity("A", segment="INTRADAY") == 0

    day0 = str(s.today.date())
    # Repeated end_intraday_session calls must be idempotent
    res1 = s.end_intraday_session()
    assert len(res1["expired_orders"]) == 3
    cash_after_exp = s.portfolio.cash
    avail_after_exp = s.portfolio.available_cash()
    res2 = s.end_intraday_session()
    assert res2["expired_orders"] == []
    assert approx(s.portfolio.cash, cash_after_exp) and approx(s.portfolio.available_cash(), avail_after_exp)

    # All 3 intraday pending orders EXPIRED, reservations freed, DELIVERY order still OPEN
    for r_ord in (r_buy_lim, r_sell_lim, r_sell_sl):
        o = r_ord["order"]
        assert o.status == "EXPIRED" and o.expired_date == day0 and not o.is_open
    assert s.portfolio.reserved_cash() > 0  # only r_del_lim cash remains reserved!
    assert approx(s.portfolio.reserved_cash(), r_del_lim["order"].reserved_cash)
    assert s.portfolio.locked_quantity("A", segment="INTRADAY") == 0
    assert s.portfolio.available_quantity("A", segment="INTRADAY") == 20

    # Advancing tick moves to Day 60 where Low=85, High=112 -> DELIVERY fills, EXPIRED INTRADAY orders NEVER execute!
    s.tick()
    assert r_del_lim["order"].status == "EXECUTED" and r_del_lim["order"].filled == 10
    for r_ord in (r_buy_lim, r_sell_lim, r_sell_sl):
        assert r_ord["order"].filled == 0 and r_ord["order"].status == "EXPIRED"


def test_canonical_delivery_and_intraday_inventory_segregation():
    # Exact canonical example: DELIVERY 10 @ 100, INTRADAY 2 @ 120, INTRADAY SELL 5 rejected!
    dates = pd.bdate_range("2026-01-01", periods=65)
    df = crafted_stock([100.0] * 65, volume=1_000_000)
    df.index = dates
    s = Simulator({"A": df, "B": df.copy()}, None, start_index=59, cash=1_000_000.0, liquidity=1.0)
    pf = s.portfolio

    o_del = Order(pf.new_order_id(), "A", "BUY", "MARKET", 10, str(s.today.date()), segment="DELIVERY")
    pf.orders.append(o_del)
    pf.apply_fill(o_del, [(100.0, 10)], s.today.date())

    o_int = Order(pf.new_order_id(), "A", "BUY", "MARKET", 2, str(s.today.date()), segment="INTRADAY")
    pf.orders.append(o_int)
    pf.apply_fill(o_int, [(120.0, 2)], s.today.date())

    # Separate cost basis & quantities strictly maintained
    assert pf.quantity("A") == 12
    assert pf.quantity("A", segment="DELIVERY") == 10
    assert pf.quantity("A", segment="INTRADAY") == 2
    assert approx(pf.holdings["A"].delivery_avg_price, 100.0)
    assert approx(pf.holdings["A"].intraday_avg_price, 120.0)

    seg_rows = pf.segment_holdings_rows({"A": 130.0, "B": 100.0})
    assert len(seg_rows) == 2
    by_seg = {r["Segment"]: r for r in seg_rows}
    assert by_seg["DELIVERY"]["Qty"] == 10 and approx(by_seg["DELIVERY"]["Avg price"], 100.0)
    assert approx(by_seg["DELIVERY"]["P&L"], 300.0)
    assert by_seg["INTRADAY"]["Qty"] == 2 and approx(by_seg["INTRADAY"]["Avg price"], 120.0)
    assert approx(by_seg["INTRADAY"]["P&L"], 20.0)

    # Attempt INTRADAY SELL 5 -> MUST reject without consuming DELIVERY shares!
    r_bad = s.place_order("A", "SELL", 5, "MARKET", segment="INTRADAY")
    assert not r_bad["ok"] and "DELIVERY" in r_bad["message"]
    assert pf.quantity("A", segment="DELIVERY") == 10
    assert pf.quantity("A", segment="INTRADAY") == 2

    # Sell valid 2 INTRADAY @ 130 -> realized_pnl calculated strictly from Rs 120 basis (+20), DELIVERY untouched!
    o_isell = Order(pf.new_order_id(), "A", "SELL", "MARKET", 2, str(s.today.date()), segment="INTRADAY")
    pf.orders.append(o_isell)
    pf.apply_fill(o_isell, [(130.0, 2)], s.today.date())
    assert pf.quantity("A", segment="DELIVERY") == 10
    assert pf.quantity("A", segment="INTRADAY") == 0
    assert approx(pf.holdings["A"].delivery_avg_price, 100.0)
    assert approx(pf.intraday_realized_pnl, 20.0)
    assert approx(pf.delivery_realized_pnl, 0.0)
    assert approx(pf.unrealized_pnl({"A": 130.0, "B": 100.0}), 300.0)

    # Independent multi-symbol inventories
    s.place_order("B", "BUY", 4, "MARKET", segment="DELIVERY")
    s.place_order("B", "BUY", 3, "MARKET", segment="INTRADAY")
    assert pf.quantity("B", segment="DELIVERY") == 4 and pf.quantity("B", segment="INTRADAY") == 3
    assert pf.quantity("A", segment="DELIVERY") == 10


def test_segment_specific_sell_reservations_and_partial_sells():
    # Exact Section 4 scenario: DELIVERY=10, INTRADAY=2 -> INTRADAY SELL 2 (ok), INTRADAY SELL 1 (reject), DELIVERY SELL 10 (ok)
    dates = pd.bdate_range("2026-01-01", periods=65)
    df = crafted_stock([100.0] * 65, volume=1_000_000)
    df.index = dates
    s = Simulator({"A": df}, None, start_index=59, cash=1_000_000.0, liquidity=1.0)
    pf = s.portfolio

    o_d = Order(pf.new_order_id(), "A", "BUY", "MARKET", 10, str(s.today.date()), segment="DELIVERY")
    pf.orders.append(o_d)
    pf.apply_fill(o_d, [(100.0, 10)], s.today.date())
    o_i = Order(pf.new_order_id(), "A", "BUY", "MARKET", 2, str(s.today.date()), segment="INTRADAY")
    pf.orders.append(o_i)
    pf.apply_fill(o_i, [(120.0, 2)], s.today.date())

    hi_px = round_tick(s.ltp("A") * 1.5, tick=s.books["A"].current_tick)
    r_i1 = s.place_order("A", "SELL", 1, "LIMIT", price=hi_px, segment="INTRADAY")
    r_i2 = s.place_order("A", "SELL", 1, "LIMIT", price=hi_px, segment="INTRADAY")
    r_i_over = s.place_order("A", "SELL", 1, "LIMIT", price=hi_px, segment="INTRADAY")
    assert r_i1["ok"] and r_i2["ok"] and not r_i_over["ok"]
    assert pf.available_quantity("A", segment="INTRADAY") == 0
    assert pf.available_quantity("A", segment="DELIVERY") == 10

    # Delivery reservations remain cleanly isolated from intraday locks
    r_d1 = s.place_order("A", "SELL", 6, "LIMIT", price=hi_px, segment="DELIVERY")
    r_d2 = s.place_order("A", "SELL", 4, "LIMIT", price=hi_px, segment="DELIVERY")
    r_d_over = s.place_order("A", "SELL", 1, "LIMIT", price=hi_px, segment="DELIVERY")
    assert r_d1["ok"] and r_d2["ok"] and not r_d_over["ok"]
    assert pf.locked_quantity("A", segment="DELIVERY") == 10
    assert pf.available_quantity("A", segment="DELIVERY") == 0

    # Cancel one intraday & partially fill delivery -> check reservation conservation
    assert s.cancel_order(r_i1["order"].id)
    assert pf.available_quantity("A", segment="INTRADAY") == 1
    pf.apply_fill(r_d1["order"], [(110.0, 4)], s.today.date())
    assert pf.quantity("A", segment="DELIVERY") == 6
    assert pf.locked_quantity("A", segment="DELIVERY") == (6 - 4) + 4  # 2 remaining on r_d1 + 4 on r_d2 = 6
    assert pf.available_quantity("A", segment="DELIVERY") == 0
    assert approx(pf.delivery_realized_pnl, 40.0)

    # Save & reload preserves separate segment avg prices, quantities, realized P&L, and segment locks
    path = os.path.join(tempfile.mkdtemp(), "seg.json")
    s.save(path)
    t = Simulator({"A": df}, None, start_index=59, cash=1_000_000.0, liquidity=1.0)
    t.load(path)
    assert t.portfolio.quantity("A", segment="DELIVERY") == 6
    assert t.portfolio.quantity("A", segment="INTRADAY") == 2
    assert approx(t.portfolio.holdings["A"].delivery_avg_price, 100.0)
    assert approx(t.portfolio.holdings["A"].intraday_avg_price, 120.0)
    assert t.portfolio.locked_quantity("A", segment="DELIVERY") == 6
    assert t.portfolio.locked_quantity("A", segment="INTRADAY") == 1
    assert approx(t.portfolio.delivery_realized_pnl, 40.0)
    assert approx(t.portfolio.total_value(t.prices()), t.portfolio.cash + t.portfolio.holdings_value(t.prices()))


def test_intraday_auto_square_off_policy_on_session_end():
    dates = pd.bdate_range("2026-01-01", periods=65)
    df = crafted_stock([100.0] * 65, volume=1_000_000)
    df.index = dates
    # Explicit auto_square_off_intraday=True closes open INTRADAY positions at session end via synthetic book
    s = Simulator({"A": df}, None, start_index=59, cash=1_000_000.0, liquidity=1.0,
                  auto_square_off_intraday=True)
    s.place_order("A", "BUY", 20, "MARKET", segment="DELIVERY")
    s.place_order("A", "BUY", 15, "MARKET", segment="INTRADAY")
    # Also pending INTRADAY BUY LIMIT must expire FIRST rather than executing before square-off
    r_pend = s.place_order("A", "BUY", 10, "LIMIT", price=95.0, segment="INTRADAY")
    assert s.portfolio.quantity("A", segment="INTRADAY") == 15

    s.tick()  # Closes Day 59 session automatically
    assert r_pend["order"].status == "EXPIRED"
    assert s.portfolio.quantity("A", segment="INTRADAY") == 0
    assert s.portfolio.quantity("A", segment="DELIVERY") == 20  # DELIVERY NEVER squared off or touched!
    assert approx(s.portfolio.reserved_cash(), 0.0)
    assert s.portfolio.transactions[-1]["segment"] == "INTRADAY"
    assert s.portfolio.transactions[-1]["side"] == "SELL"


# ---------- Final-round regression tests: reserved intraday exits & final-session closure ----------

def test_intraday_entry_reserves_capacity_for_automatic_square_off():
    dates = pd.bdate_range("2026-01-01", periods=65)
    df = crafted_stock([100.0] * 65, volume=1_000)
    df.index = dates
    # 2% x 1,000 x 1.0 liquidity = 20 shares for the entire session.
    s = Simulator({"A": df}, None, start_index=63, cash=1_000_000.0, liquidity=1.0,
                  auto_square_off_intraday=True)
    assert s.tick() and s.at_end
    assert s.daily_participation_cap("A") == 20

    # A 20-share INTRADAY request may open at most 10 shares because 10 shares
    # of participation capacity are protected for the closing SELL.
    entry = s.place_order("A", "BUY", 20, "MARKET", segment="INTRADAY")
    assert entry["ok"] and entry["order"].filled == 10
    assert entry["order"].status == "PARTIAL_CANCELLED"
    assert s._daily_vol_used["A"] == 10
    assert s._daily_vol_reserved_exit["A"] == 10
    assert s.remaining_unreserved_daily_budget("A") == 0

    # Other order types cannot steal the reserved closing capacity.
    delivery_attempt = s.place_order("A", "BUY", 1, "MARKET", segment="DELIVERY")
    assert not delivery_attempt["ok"]

    result = s.end_intraday_session()
    assert result["unclosed_positions"] == {}
    assert s.portfolio.quantity("A", segment="INTRADAY") == 0
    assert s._daily_vol_used["A"] == 20
    assert s._daily_vol_reserved_exit["A"] == 0
    assert s.portfolio.transactions[-1]["side"] == "SELL"
    assert s.portfolio.transactions[-1]["segment"] == "INTRADAY"
    assert s.portfolio.transactions[-1]["qty"] == 10


def test_intraday_square_off_reports_unclosed_quantity_when_position_exceeds_session_cap():
    dates = pd.bdate_range("2026-01-01", periods=65)
    volumes = [10_000] * 64 + [1_000]
    df = pd.DataFrame({
        "Open": [100.0] * 65, "High": [100.0] * 65, "Low": [100.0] * 65,
        "Close": [100.0] * 65, "Volume": volumes,
    }, index=dates)
    s = Simulator({"A": df}, None, start_index=63, cash=1_000_000.0, liquidity=1.0,
                  auto_square_off_intraday=False)
    # Current session cap = 200, allowing 50 shares to open while reserving 50 for the exit.
    entry = s.place_order("A", "BUY", 50, "MARKET", segment="INTRADAY")
    assert entry["ok"] and entry["order"].filled == 50
    assert s._daily_vol_reserved_exit["A"] == 50

    # Next session cap falls to 20. Only 20 of the carried 50 shares can be closed.
    assert s.tick()
    assert s.daily_participation_cap("A") == 20
    assert s._daily_vol_reserved_exit["A"] == 20
    # Turn on automatic EOD handling for this carried position: the close result must
    # explicitly report the 30 shares that cannot fit inside this session's cap.
    s.auto_square_off_intraday = True
    eod = s.end_intraday_session()
    results = eod["squared_off"]
    assert len(results) == 1 and results[0]["fill"].filled == 20
    assert results[0]["order"].status == "PARTIAL_CANCELLED"
    assert eod["unclosed_positions"] == {"A": 30}
    assert s.portfolio.quantity("A", segment="INTRADAY") == 30
    assert any("square-off incomplete" in event.lower() for event in s.event_log)


def test_intraday_exit_reservation_survives_save_and_load():
    dates = pd.bdate_range("2026-01-01", periods=65)
    df = crafted_stock([100.0] * 65, volume=1_000)
    df.index = dates
    s = Simulator({"A": df}, None, start_index=63, cash=1_000_000.0, liquidity=1.0)
    assert s.tick() and s.at_end
    entry = s.place_order("A", "BUY", 20, "MARKET", segment="INTRADAY")
    assert entry["order"].filled == 10

    path = os.path.join(tempfile.mkdtemp(), "reserved_exit.json")
    s.save(path)
    restored = Simulator({"A": df}, None, start_index=63, cash=1_000_000.0, liquidity=1.0)
    restored.load(path)
    assert restored._daily_vol_used["A"] == 10
    assert restored._daily_vol_reserved_exit["A"] == 10
    result = restored.square_off_intraday()
    assert result[0]["fill"].filled == 10
    assert restored.portfolio.quantity("A", segment="INTRADAY") == 0


def test_attempting_to_advance_past_final_date_closes_last_intraday_session_once():
    dates = pd.bdate_range("2026-01-01", periods=65)
    df = crafted_stock([100.0] * 65, volume=1_000_000)
    df.index = dates
    s = Simulator({"A": df}, None, start_index=63, cash=1_000_000.0, liquidity=1.0)
    assert s.tick() and s.at_end

    pending = s.place_order("A", "BUY", 10, "LIMIT", price=95.0, segment="INTRADAY")
    assert pending["ok"] and pending["order"].is_open
    assert s.portfolio.reserved_cash() > 0
    final_date = str(s.today.date())

    assert s.tick() is False
    assert pending["order"].status == "EXPIRED"
    assert pending["order"].expired_date == final_date
    assert approx(s.portfolio.reserved_cash(), 0.0)
    assert s._intraday_session_closed_index == s.i

    event_count = len(s.event_log)
    assert s.tick() is False
    assert len(s.event_log) == event_count
    rejected = s.place_order("A", "BUY", 1, "MARKET", segment="INTRADAY")
    assert not rejected["ok"] and "session has already been closed" in rejected["message"].lower()


def test_final_historical_session_auto_square_off_runs_before_replay_stops():
    dates = pd.bdate_range("2026-01-01", periods=65)
    df = crafted_stock([100.0] * 65, volume=1_000)
    df.index = dates
    s = Simulator({"A": df}, None, start_index=63, cash=1_000_000.0, liquidity=1.0,
                  auto_square_off_intraday=True)
    assert s.tick() and s.at_end

    entry = s.place_order("A", "BUY", 20, "MARKET", segment="INTRADAY")
    assert entry["order"].filled == 10
    pending = s.place_order("A", "BUY", 10, "LIMIT", price=95.0, segment="INTRADAY")
    assert pending["ok"] and pending["order"].is_open

    assert s.tick() is False
    assert pending["order"].status == "EXPIRED"
    assert s.portfolio.quantity("A", segment="INTRADAY") == 0
    assert s.portfolio.quantity("A", segment="DELIVERY") == 0
    assert s.portfolio.transactions[-1]["side"] == "SELL"
    assert s.portfolio.transactions[-1]["segment"] == "INTRADAY"
    assert s._daily_vol_used["A"] == 20


# ---------- Feature-completion regression tests (Final Milestone) ----------

def test_parse_date_strict_formats_and_future_override():
    assert data_mod.parse_date_strict("2026-01-15").strftime("%Y-%m-%d") == "2026-01-15"
    bad_inputs = [
        "",
        "   ",
        None,
        20260115,
        "2026/01/15",
        "15-01-2026",
        "01-02-2026",
        "2026-02-30",
        "2026-13-01",
        "2026-01-15T10:00:00",
        "2026-01-15 10:00:00+05:30",
        "2026-01-15T00:00:00Z",
        "today",
    ]
    for val in bad_inputs:
        try:
            data_mod.parse_date_strict(val)
            raise AssertionError(f"Expected ValueError for strict date input: {val!r}")
        except ValueError:
            pass

    prev = os.environ.get("STOCK_SIM_END_DATE")
    try:
        os.environ["STOCK_SIM_END_DATE"] = "2099-01-01"
        try:
            data_mod.default_end_date(use_env=True)
            raise AssertionError("Should reject future STOCK_SIM_END_DATE")
        except ValueError:
            pass
    finally:
        if prev is None:
            os.environ.pop("STOCK_SIM_END_DATE", None)
        else:
            os.environ["STOCK_SIM_END_DATE"] = prev


def test_data_quality_report_drops_without_repair():
    dates = [
        "2026-01-01", "2026-01-01",  # duplicate date
        "bad-date",                  # invalid date
        "2026-01-02",                # NaN close
        "2026-01-05",                # negative price
        "2026-01-06",                # invalid OHLC (Low > High)
        "2026-01-07",                # negative volume
        "2026-01-08",                # valid zero-volume kept
        "2026-01-20",                # valid with >7d gap & >20% move
    ]
    df = pd.DataFrame({
        "Open":   [100, 100, 100, 100, -10, 100, 100, 100, 130],
        "High":   [105, 105, 105, 105, 105,  90, 105, 102, 135],
        "Low":    [ 95,  95,  95,  95, -15, 110,  95,  98, 125],
        "Close":  [100, 100, 100, np.nan, 100, 100, 100, 100, 130],
        "Volume": [1000, 1000, 1000, 1000, 1000, 1000, -5, 0, 5000],
    }, index=dates)
    cleaned, _, stats = data_mod.clean_detailed(df, name="TEST")
    assert stats["original_rows"] == 9
    assert stats["repaired_rows"] == 0
    assert stats["invalid_dates_removed"] == 1
    assert stats["duplicates_removed"] == 1
    assert stats["non_finite_removed"] == 1
    assert stats["bad_price_removed"] == 1
    assert stats["invalid_ohlc_removed"] == 1
    assert stats["invalid_volume_removed"] == 1
    assert stats["final_rows"] == 3
    assert stats["dropped_rows"] == 6
    assert stats["zero_volume_rows"] == 1
    assert stats["unusual_gaps_count"] == 1
    assert stats["unusual_moves_count"] == 1
    assert len(cleaned) == 3

    qrep = data_mod.dataset_quality_report()
    assert len(qrep) == 5
    assert all(r["repaired_rows"] == 0 and r["final_rows"] > 1000 for r in qrep)


def test_watchlist_management_and_persistence():
    dates = pd.bdate_range("2026-01-01", periods=65)
    stocks = {s: crafted_stock([100.0] * 65, volume=100_000) for s in ("RELIANCE", "TCS", "INFY")}
    for df in stocks.values():
        df.index = dates
    s = Simulator(stocks, None, start_index=50, cash=1_000_000.0)
    assert s.watchlist == ["RELIANCE", "TCS", "INFY"]
    assert s.remove_to_ok if hasattr(s, "remove_to_ok") else s.remove_from_watchlist("INFY")
    assert not s.add_to_watchlist("TCS")  # duplicate returns False without duplicating
    s.set_watchlist(["TCS", "TCS", "RELIANCE"])
    assert s.watchlist == ["TCS", "RELIANCE"]

    try:
        s.set_watchlist(["UNKNOWN_STOCK"])
        raise AssertionError("Should reject invalid/empty watchlist")
    except ValueError:
        pass
    assert s.remove_from_watchlist("RELIANCE")
    try:
        s.remove_from_watchlist("TCS")
        raise AssertionError("Should prevent empty watchlist")
    except ValueError:
        pass

    path = os.path.join(tempfile.mkdtemp(), "wl.json")
    s.save(path)
    t = Simulator(stocks, None, start_index=50, cash=1_000_000.0)
    t.load(path)
    assert t.watchlist == ["TCS"]


def test_jump_to_date_forward_backward_confirmation_and_bounds():
    dates = pd.bdate_range("2026-01-01", periods=65)
    closes = [100.0] * 55 + [90.0] * 10
    df = crafted_stock(closes, volume=1_000_000)
    df.index = dates
    s = Simulator({"A": df}, None, start_index=50, cash=1_000_000.0, liquidity=1.0)
    s.place_order("A", "BUY", 10, "LIMIT", price=95.0, segment="DELIVERY")
    s.add_alert("A", "below", 92.0)

    # Out of bounds rejected cleanly
    oob = s.jump_to_date("2020-01-01")
    assert not oob["ok"] and oob["action"] == "rejected"

    # Forward jump runs intermediate days (fills limit + triggers alert)
    target_fwd = str(dates[57].date())
    fwd = s.jump_to_date(target_fwd)
    assert fwd["ok"] and fwd["action"] == "advanced"
    assert s.i == 57
    assert s.portfolio.quantity("A") == 10
    evts = s.consume_notifications()
    assert any("ALERT:" in e for e in evts)

    # Backward jump without confirmation must NOT discard simulated state
    target_back = str(dates[51].date())
    back_unconf = s.jump_to_date(target_back, confirm_reset=False)
    assert not back_unconf["ok"] and back_unconf["action"] == "needs_confirm"
    assert s.i == 57 and s.portfolio.quantity("A") == 10

    # Confirmed backward jump resets cleanly to target date
    back_conf = s.jump_to_date(target_back, confirm_reset=True)
    assert back_conf["ok"] and back_conf["action"] == "reset_jumped"
    assert s.i == 51 and s.portfolio.quantity("A") == 0


def test_price_alert_notifications_single_fire_and_isolation():
    dates = pd.bdate_range("2026-01-01", periods=65)
    closes = [100.0] * 52 + [110.0, 115.0, 115.0] + [100.0] * 10
    df = crafted_stock(closes, volume=1_000_000)
    df.index = dates
    s = Simulator({"A": df}, None, start_index=50, cash=1_000_000.0)
    s.add_alert("A", "above", 105.0)
    s.add_alert("A", "above", 108.0)
    s.add_alert("A", "below", 90.0)  # will be removed before trigger
    assert s.consume_notifications() == []  # creating alerts never notifies prematurely

    s.tick()  # day 51: 100 -> nothing triggers
    assert s.consume_notifications() == []

    s.tick()  # day 52: 110 -> BOTH 'above 105' and 'above 108' trigger simultaneously
    notes = s.consume_notifications()
    assert len([n for n in notes if n.startswith("ALERT:")]) == 2
    assert s.alerts[0]["triggered"] and s.alerts[1]["triggered"]

    # Advancing again does NOT re-fire triggered alerts; deleting pending alert prevents firing
    s.remove_alert(2)
    s.tick()
    assert [n for n in s.consume_notifications() if n.startswith("ALERT:")] == []


def test_fill_result_slippage_pct_and_place_order_charges():
    dates = pd.bdate_range("2026-01-01", periods=65)
    df = crafted_stock([1000.0] * 65, volume=1_000_000)
    df.index = dates
    s = Simulator({"A": df}, None, start_index=55, cash=5_000_000.0, liquidity=0.05)
    res = s.place_order("A", "BUY", 200, "MARKET", segment="DELIVERY")
    assert res["ok"] and res["fill"].filled > 0
    fill = res["fill"]
    assert approx(fill.slippage_pct, fill.slippage_bps / 100.0)
    assert fill.slippage_pct >= 0.0
    assert approx(res["charges"], s.portfolio.transactions[-1]["charges"])


def test_price_alert_ohlc_crossing_validation_and_restart():
    # Build deterministic OHLCV dataset starting at idx=50 (base close = 100.0)
    dates = pd.bdate_range("2026-01-01", periods=70)
    n = len(dates)
    o = [100.0] * n
    h = [101.0] * n
    l = [99.0] * n
    c = [100.0] * n
    # Bar 51: never reaches 104/105 or 96/95 (H=103.5, L=96.5, C=100)
    h[51], l[51], c[51] = 103.5, 96.5, 100.0
    # Bar 52: crosses ABOVE 105 intraday (H=107) and closes BACK BELOW at 101!
    o[52], h[52], l[52], c[52] = 100.0, 107.0, 99.5, 101.0
    # Bar 53: crosses BELOW 95 intraday (L=93) and closes BACK ABOVE at 99!
    o[53], h[53], l[53], c[53] = 101.0, 102.0, 93.0, 99.0
    # Bar 54: opening gap UP through 108 (prev_c=99 < 108 <= O=110, H=112, C=111)
    o[54], h[54], l[54], c[54] = 110.0, 112.0, 109.0, 111.0
    # Bar 55: opening gap DOWN through 96 (prev_c=111 > 96 >= L=90, O=92, C=93)
    o[55], h[55], l[55], c[55] = 92.0, 94.0, 90.0, 93.0
    # Bar 56: crossed close above 104 (prev_c=93 < 104, H=106, C=105)
    o[56], h[56], l[56], c[56] = 95.0, 106.0, 94.0, 105.0

    df = pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c, "Volume": [1_000_000] * n}, index=dates)
    s = Simulator({"A": df}, None, start_index=50, cash=1_000_000.0)

    # 7. Threshold already satisfied at creation MUST raise ValueError (exact user scenario check)
    for bad_dir, bad_px in [("above", 100.0), ("above", 90.0), ("below", 100.0), ("below", 110.0), ("above", -5.0)]:
        try:
            s.add_alert("A", bad_dir, bad_px)
            raise AssertionError(f"Expected ValueError for satisfied/invalid alert {(bad_dir, bad_px)}")
        except ValueError:
            pass

    # Legacy defensive check: even if an un-migrated alert had above=90 when prev_c=100, it must NOT trigger!
    s.alerts.append({"symbol": "A", "direction": "above", "price": 90.0, "triggered": False, "triggered_date": None})
    s.add_alert("A", "above", 105.0)   # idx 1: crosses intraday on bar 52
    s.add_alert("A", "below", 95.0)    # idx 2: crosses intraday on bar 53
    s.add_alert("A", "above", 108.0)   # idx 3: gap up on bar 54
    s.add_alert("A", "below", 96.0)    # idx 4: gap down on bar 55 (note: prev_c was 100 > 96, bar54 prev_c=111 > 96, wait bar53 low was 93!)
    s.add_alert("A", "above", 120.0)   # idx 5: never reached
    s.add_alert("A", "above", 104.0)   # idx 6: crosses on bar 52 simultaneously with idx 1!

    # Bar 51: nothing triggers
    assert s.tick()
    assert s.consume_notifications() == []
    assert not s.alerts[0]["triggered"]  # legacy already-above alert did NOT trigger falsely!

    # Bar 52: intraday high=107 crosses BOTH above 105 and above 104 even though close=101!
    assert s.tick()
    n52 = [ev for ev in s.consume_notifications() if ev.startswith("ALERT:")]
    assert len(n52) == 2
    assert s.alerts[1]["triggered"] and s.alerts[6]["triggered"]
    assert s.alerts[1]["triggered_date"] == str(dates[52].date())
    assert s.consume_notifications() == []  # no duplicate notifications

    # Bar 53: intraday low=93 crosses BOTH below 95 and below 96 even though close=99!
    assert s.tick()
    n53 = [ev for ev in s.consume_notifications() if ev.startswith("ALERT:")]
    assert len(n53) == 2
    assert s.alerts[2]["triggered"] and s.alerts[4]["triggered"]

    # Add a pending BELOW 96 after bar 53 close=99 -> gap down on bar 55 tests opening gap below
    s.add_alert("A", "below", 96.0)  # idx 7: current ltp=99 > 96 valid
    # Bar 54: opening gap UP through 108 (O=110, prev_c=99 < 108)
    assert s.tick()
    n54 = [ev for ev in s.consume_notifications() if ev.startswith("ALERT:")]
    assert len(n54) == 1 and s.alerts[3]["triggered"]
    assert not s.alerts[7]["triggered"]

    # Persist & reload before bar 55 gap-down -> pending alert #7 and triggered alerts must survive restart!
    path = os.path.join(tempfile.mkdtemp(), "alert_restart.json")
    s.save(path)
    restored = Simulator({"A": df}, None, start_index=50, cash=1_000_000.0)
    restored.load(path)
    assert restored.consume_notifications() == []  # reload must not replay old events
    assert restored.alerts[1]["triggered"] and not restored.alerts[7]["triggered"]

    # Bar 55 on restored simulator: gap down open 92, low 90 <= 96 (prev_c=111 > 96) triggers alert #7!
    assert restored.tick()
    n55 = [ev for ev in restored.consume_notifications() if ev.startswith("ALERT:")]
    assert len(n55) == 1 and restored.alerts[7]["triggered"]
    assert not restored.alerts[5]["triggered"]  # 120 never reached

    # Exact reproduction of prompt example: LTP=1241.11, setting ABOVE 1228.70 must fail creation
    df2 = pd.DataFrame({
        "Open": [1241.11] * 60 + [1237.46] * 5,
        "High": [1245.0] * 60 + [1240.0] * 5,
        "Low": [1235.0] * 60 + [1230.0] * 5,
        "Close": [1241.11] * 60 + [1237.46] * 5,
        "Volume": [1_000_000] * 65,
    }, index=pd.bdate_range("2026-01-01", periods=65))
    s_ex = Simulator({"R": df2}, None, start_index=59, cash=1_000_000.0)
    try:
        s_ex.add_alert("R", "above", 1228.70)
        raise AssertionError("Should reject ABOVE 1228.70 when current LTP is 1241.11")
    except ValueError:
        pass


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  ok   {name}")
        except Exception as e:
            failed += 1
            print(f"  FAIL {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
