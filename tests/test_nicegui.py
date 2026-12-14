"""
tests/test_nicegui.py - Headless integration test suite for NiceGUI views, profile
persistence across restarts, watchlist/movers, date jumping, alert notifications,
comparison non-mutation, and isolation.
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from nicegui import ui
from gui.state import (
    AppState,
    ReplayTimerController,
    clear_all_sessions,
    get_cached_data_summary,
    get_cached_quality_report,
    get_session_state,
    refresh_market_data_from_yahoo,
    release_session_state,
    state,
    use_session,
    validate_session_id,
)
from gui.views import (
    comparison,
    forecast_vs_actual,
    market,
    overview,
    portfolio,
    risk_forecast,
    trade,
)
from gui.charts import (
    allocation_donut,
    candlestick_chart,
    correlation_heatmap,
    depth_ladder_chart,
    fan_chart,
    portfolio_performance_chart,
    slippage_curve_chart,
)
from gui.theme import DARK_TEXT, LIGHT_TEXT
from orderbook import round_tick


def test_state_and_simulation():
    print("Testing AppState and Simulator integration...")
    assert state.sim is not None
    assert len(state.sim.symbols) >= 4
    today = state.sim.today
    state.tick_day(1)
    assert state.sim.today > today
    print("  ✓ AppState simulation tick verified")


def test_charts_generation():
    def luminance(color):
        rgb = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        linear = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb]
        return sum(channel * weight for channel, weight in zip(linear, (0.2126, 0.7152, 0.0722)))

    with use_session("chart_contrast") as session:
        session.tick_day(1)
        sim = session.sim
        sym = session.selected_symbol
        book = sim.books[sym]
        dates = sim.history_df()["date"]
        bands = {5: [90, 85], 50: [100, 105], 95: [110, 115]}
        for is_dark in (True, False):
            text_color = DARK_TEXT if is_dark else LIGHT_TEXT
            figures = [
                candlestick_chart(sim, sym, is_dark=is_dark),
                candlestick_chart(sim, sym, kind="Line", is_dark=is_dark),
                depth_ladder_chart(book, is_dark=is_dark),
                portfolio_performance_chart(sim, is_dark=is_dark),
                allocation_donut(sim, is_dark=is_dark),
                fan_chart(dates, bands, current=100, is_dark=is_dark),
                correlation_heatmap([sym], np.eye(1), is_dark=is_dark),
                slippage_curve_chart(book, "BUY", [1, 10], is_dark=is_dark),
            ]
            for fig in figures:
                hover = fig.layout.hoverlabel
                assert hover.font.color == text_color
                assert fig.layout.legend.font.color == text_color
                darker, lighter = sorted((luminance(hover.bgcolor), luminance(hover.font.color)))
                assert (lighter + 0.05) / (darker + 0.05) >= 4.5
            portfolio_chart = figures[3]
            assert portfolio_chart.layout.hovermode == "x unified"
            assert portfolio_chart.data[1].line.color == text_color


def test_views_headless():
    print("Testing headless view rendering...")
    dummy_refresh = lambda: None
    with ui.column():
        overview.render(dummy_refresh)
        market.render(dummy_refresh)
        trade.render(dummy_refresh)
        portfolio.render(dummy_refresh)
        risk_forecast.render(dummy_refresh)
        risk_forecast.render_stock_prediction(dummy_refresh)
        forecast_vs_actual.render(dummy_refresh)
        comparison.render(dummy_refresh)
    print("  ✓ All 8 views rendered cleanly")


def test_trade_ticket_integration_and_segments():
    print("Testing Trade Ticket exact input & segment propagation...")
    with use_session("test_ticket") as st:
        sim = st.sim
        sym = sim.symbols[0]
        book = sim.books[sym]
        tick = book.current_tick

        custom_limit = round_tick(book.ltp * 0.85, tick=tick)
        r_lim = trade.submit_trade_order(sim, sym, "BUY", 10, "LIMIT", limit_raw=custom_limit, segment="DELIVERY")
        assert r_lim["ok"], r_lim["message"]
        assert abs(r_lim["order"].price - custom_limit) < 1e-6
        assert r_lim["order"].segment == "DELIVERY"

        sim.place_order(sym, "BUY", 20, "MARKET", segment="DELIVERY")
        custom_trig = round_tick(book.ltp * 0.88, tick=tick)
        r_sl = trade.submit_trade_order(sim, sym, "SELL", 10, "SL", trigger_raw=custom_trig, segment="DELIVERY")
        assert r_sl["ok"] and abs(r_sl["order"].trigger - custom_trig) < 1e-6

        _, exp_fee = sim.estimate(sym, "BUY", 10, "MARKET", segment="INTRADAY")
        r_mkt_i = trade.submit_trade_order(sim, sym, "BUY", 10, "MARKET", segment="INTRADAY")
        assert r_mkt_i["ok"] and r_mkt_i["order"].segment == "INTRADAY"
        assert sim.portfolio.transactions[-1]["segment"] == "INTRADAY"
        assert abs(sim.portfolio.transactions[-1]["charges"] - exp_fee) < 1e-6
        assert abs(r_mkt_i["charges"] - exp_fee) < 1e-6

        assert not trade.submit_trade_order(sim, sym, "BUY", 5, "MARKET", segment="FUTURES")["ok"]
        off_tick = round(book.ltp * 0.90 + tick * 0.37, 4)
        for bad_px in (-5.0, 0.0, float("nan"), float("inf"), off_tick):
            assert not trade.submit_trade_order(sim, sym, "BUY", 5, "LIMIT", limit_raw=bad_px)["ok"]
        assert not trade.submit_trade_order(sim, sym, "BUY", 2.5, "MARKET")["ok"]
    print("  ✓ Trade ticket integration & segment propagation verified")


def test_market_watchlist_and_movers():
    print("Testing Market watchlist controls, symbol fallback, and Top Gainers/Losers...")
    clear_all_sessions()
    with use_session("wl_a") as st_a:
        st_a.selected_symbol = "RELIANCE"
        assert len(st_a.sim.watchlist) >= 4
        # Remove selected symbol -> falls back cleanly
        st_a.remove_watchlist_symbol("RELIANCE")
        assert "RELIANCE" not in st_a.sim.watchlist
        assert st_a.selected_symbol in st_a.sim.watchlist and st_a.selected_symbol != "RELIANCE"
        rows = market.watchlist_table_rows(st_a.sim)
        assert {r["Stock"] for r in rows} == set(st_a.sim.watchlist)
        # Re-add without duplicates
        assert st_a.add_watchlist_symbol("RELIANCE") is True
        assert st_a.add_watchlist_symbol("RELIANCE") is False

        gainers, losers = market.compute_market_movers(st_a.sim, top_n=2)
        assert len(gainers) == 2 and len(losers) == 2
        assert gainers[0]["Change %"] >= gainers[1]["Change %"]
        assert losers[0]["Change %"] <= losers[1]["Change %"]

        # Advance day -> movers recalculate without mutating other session
        st_a.tick_day(3)
        gainers2, _ = market.compute_market_movers(st_a.sim, top_n=2)
        assert len(gainers2) == 2

    with use_session("wl_b") as st_b:
        assert "RELIANCE" in st_b.sim.watchlist and st_b.sim.i == st_b.sim.start_index
    clear_all_sessions()
    print("  ✓ Market watchlist and movers verified")


def test_date_jump_and_alert_notifications():
    print("Testing Jump-to-Date bounds, backward confirmation, and alert notifications...")
    clear_all_sessions()
    with use_session("jump_alert") as st:
        sim = st.sim
        sym = sim.symbols[0]
        d0 = sim.today
        cur_ltp = sim.ltp(sym)
        # Find a strictly un-crossed threshold inside the next 10 sessions' High/Low window
        hi_fut = float(max(sim.arr[sym]["H"][sim.i + 1:sim.i + 11]))
        lo_fut = float(min(sim.arr[sym]["L"][sim.i + 1:sim.i + 11]))
        if hi_fut > cur_ltp + 0.05:
            sim.add_alert(sym, "above", round(0.5 * (cur_ltp + hi_fut), 2))
        else:
            sim.add_alert(sym, "below", round(0.5 * (cur_ltp + lo_fut), 2))
        assert sim.consume_notifications() == []

        target_fwd = str(sim.dates[sim.i + 10].date())
        res_f = st.jump_to_date(target_fwd)
        assert res_f["ok"] and res_f["action"] == "advanced"
        assert sim.today > d0
        notes = sim.consume_notifications()
        assert any("ALERT:" in n for n in notes)
        assert sim.consume_notifications() == []  # single-fire guarantee

        # Backward jump requires explicit confirmation
        back_req = st.jump_to_date(str(d0.date()), confirm_reset=False)
        assert not back_req["ok"] and back_req["action"] == "needs_confirm"
        assert sim.today > d0

        back_ok = st.jump_to_date(str(d0.date()), confirm_reset=True)
        assert back_ok["ok"] and back_ok["action"] == "reset_jumped"
        assert str(sim.today.date()) == str(d0.date())
    clear_all_sessions()
    print("  ✓ Date jumping and single-fire notifications verified")


def test_comparison_non_mutating_and_prediction():
    print("Testing non-mutating Comparison engine & held-out closing price...")
    with use_session("cmp_user") as st:
        sim = st.sim
        sym = sim.symbols[0]
        book = sim.books[sym]
        vis_before = book.visible_quantity("BUY")
        ltp_before = book.ltp
        used_before = sim._daily_vol_used.get(sym, 0)

        res = comparison.compute_two_fill_comparison(sim, sym, "BUY", max(10, int(vis_before * 0.4)))
        assert res["app"]["avg_price"] == ltp_before
        assert res["ours"]["filled"] > 0
        assert book.visible_quantity("BUY") == vis_before
        assert book.ltp == ltp_before
        assert sim._daily_vol_used.get(sym, 0) == used_before

        date, estimate, actual, error = comparison.check_close(sim, sym)
        assert estimate["last_date"] < date.date() <= sim.today.date()
        assert actual == sim.history_frame(sym).at[date, "Close"]
        assert error == abs(estimate["median"] - actual)


def test_session_specific_portfolio_persistence():
    print("Testing profile persistence across restart, isolation & path validation...")
    tmp_dir = tempfile.mkdtemp()

    for bad_id in ("../secret", "a/b", "a\\b", "", "   ", "bad\x00id"):
        try:
            validate_session_id(bad_id)
            raise AssertionError(f"Should reject invalid session_id: {bad_id!r}")
        except ValueError:
            pass

    st_a = AppState(session_id="client_1", profile_id="profile_alpha", save_dir=tmp_dir, autosave=True)
    st_b = AppState(session_id="client_2", profile_id="profile_beta", save_dir=tmp_dir, autosave=True)
    st_a.reset_account(cash=2_000_000.0)
    st_b.reset_account(cash=7_500_000.0)

    st_a.sim.place_order("RELIANCE", "BUY", 50, "MARKET", segment="DELIVERY")
    st_a.sim.place_order("TCS", "BUY", 10, "MARKET", segment="INTRADAY")
    st_a.sim.add_alert("RELIANCE", "above", 99999.0)
    st_a.remove_watchlist_symbol("ADANIENT")
    st_a.tick_day(3)
    path_a = st_a.save_state()

    st_b.sim.place_order("INFY", "BUY", 20, "MARKET", segment="INTRADAY")
    path_b = st_b.save_state()
    assert path_a != path_b
    assert os.path.basename(path_a) == "portfolio_profile_alpha.json"

    cash_a = st_a.sim.portfolio.cash
    date_a = str(st_a.sim.today.date())
    orders_a = len(st_a.sim.portfolio.orders)
    wl_a = list(st_a.sim.watchlist)

    # Simulate browser closing + full app restart + reconnecting with a brand-new client ID for profile_alpha
    clear_all_sessions()
    st_a_reconnected = AppState(session_id="new_client_99", profile_id="profile_alpha", save_dir=tmp_dir)
    assert st_a_reconnected.load_state()
    assert abs(st_a_reconnected.sim.portfolio.cash - cash_a) < 1e-6
    assert str(st_a_reconnected.sim.today.date()) == date_a
    assert st_a_reconnected.sim.portfolio.quantity("RELIANCE", segment="DELIVERY") == 50
    assert st_a_reconnected.sim.portfolio.quantity("TCS", segment="INTRADAY") == 10
    assert len(st_a_reconnected.sim.portfolio.orders) == orders_a
    assert len(st_a_reconnected.sim.alerts) == 1
    assert st_a_reconnected.sim.watchlist == wl_a

    # Profile gamma must NOT see profile_alpha's portfolio
    st_gamma = AppState(session_id="client_3", profile_id="profile_gamma", save_dir=tmp_dir)
    assert st_gamma.load_state() is False
    assert st_gamma.sim.portfolio.quantity("RELIANCE") == 0

    # Corrupt file handled safely
    corrupt_path = os.path.join(tmp_dir, "corrupt.json")
    with open(corrupt_path, "w") as f:
        f.write("{corrupted_json")
    assert st_a_reconnected.load_state(path=corrupt_path) is False
    assert abs(st_a_reconnected.sim.portfolio.cash - cash_a) < 1e-6
    clear_all_sessions()
    print("  ✓ Restart-safe profile persistence & isolation verified")


def test_replay_timer_controller_behavior():
    print("Testing ReplayTimerController pause, resume, speed change, and cancellation...")
    created_timers = []

    class MockTimer:
        def __init__(self, interval, callback):
            self.interval = interval
            self.callback = callback
            self.cancelled = False
            created_timers.append(self)

        def cancel(self):
            self.cancelled = True

        def fire(self):
            if not self.cancelled:
                self.callback()

    steps = []
    ctrl = ReplayTimerController(on_step=lambda: steps.append(1), timer_factory=MockTimer)
    ctrl.start(1.0)
    assert len(created_timers) == 1 and created_timers[0].interval == 1.0
    created_timers[0].fire()
    assert len(steps) == 1

    ctrl.set_speed(0.2)
    assert created_timers[0].cancelled and not created_timers[1].cancelled
    assert created_timers[1].interval == 0.2
    created_timers[1].fire()
    assert len(steps) == 2

    ctrl.pause()
    assert created_timers[1].cancelled and not ctrl.has_active_timer()
    created_timers[1].callback()
    assert len(steps) == 2

    ctrl.start()
    assert len(created_timers) == 3 and created_timers[2].interval == 0.2
    print("  ✓ ReplayTimerController verified")


def test_session_isolation_and_data_freshness():
    print("Testing multi-session memory isolation & data quality/freshness integration...")
    clear_all_sessions()
    ds = get_cached_data_summary()
    assert ds["first_date"] is not None and ds["latest_date"] is not None and ds["equity_rows"] > 100
    assert ds["latest_benchmark_date"] is not None
    qrep = get_cached_quality_report()
    assert len(qrep) == 5 and all(r["repaired_rows"] == 0 for r in qrep)

    with use_session("client_alpha") as st_a:
        st_a.is_dark = False
        st_a.selected_symbol = "TCS"
        st_a.sim.place_order("RELIANCE", "BUY", 25, "MARKET")
        st_a.tick_day(3)
        cash_a = st_a.sim.portfolio.cash
        date_a = st_a.sim.today

    with use_session("client_beta") as st_b:
        assert st_b.is_dark is True
        assert st_b.selected_symbol != "TCS"
        assert len(st_b.sim.portfolio.orders) == 0
        assert st_b.sim.portfolio.cash == st_b.sim.start_cash
        assert st_b.sim.today < date_a and st_b.sim.portfolio.cash != cash_a
    clear_all_sessions()
    print("  ✓ Session isolation & data quality/freshness verified")


def test_risk_and_backtest_controls_recalculation():
    print("Testing Risk Forecast & Backtest parameter recalculation...")
    with use_session("test_calc") as st:
        sim = st.sim
        r30, _ = risk_forecast.compute_risk_forecast(sim, horizon=30, n_paths=500, window="1 year", correlated=True)
        r90, _ = risk_forecast.compute_risk_forecast(sim, horizon=90, n_paths=1000, window="3 years", correlated=False, method="predictive_t")
        assert r30["horizon"] == 30 and r90["horizon"] == 90
        assert r30["summ"]["var_5_loss"] != r90["summ"]["var_5_loss"]
        assert r30["summ"]["p5_value"] != r30["summ"]["var_5_loss"]

        bt1 = forecast_vs_actual.compute_backtest_view(sim.close_df, "2023-12-31", horizon=120, n_paths=500, correlated=True)
        bt2 = forecast_vs_actual.compute_backtest_view(sim.close_df, "2024-12-31", horizon=120, n_paths=500, correlated=True)
        assert bt1["train_end"] < bt2["train_end"] and bt1["n_train"] < bt2["n_train"]
    print("  ✓ Forecast control recalculations verified")


if __name__ == "__main__":
    test_state_and_simulation()
    test_charts_generation()
    test_views_headless()
    test_trade_ticket_integration_and_segments()
    test_market_watchlist_and_movers()
    test_date_jump_and_alert_notifications()
    test_comparison_non_mutating_and_prediction()
    test_session_specific_portfolio_persistence()
    test_replay_timer_controller_behavior()
    test_session_isolation_and_data_freshness()
    test_risk_and_backtest_controls_recalculation()
    print("\nALL NICEGUI & INTEGRATION TESTS PASSED SUCCESSFULLY!")
