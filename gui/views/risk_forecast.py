"""
gui/views/risk_forecast.py - Monte Carlo Portfolio Risk Forecasting (Novelty 2).
"""

import sqlite3
from nicegui import run, ui
from gui.history_controls import history_action
import data
import numpy as np
import pandas as pd

from gui.state import state, inr, get_shared_market_data
from gui.components import stat_card, section_header
from gui.charts import fan_chart, correlation_heatmap, stock_prediction_chart
import montecarlo as mc
from gui import accounts


def compute_risk_forecast(sim, horizon, n_paths, window, correlated, method="gbm"):
    """Compute Monte Carlo portfolio paths and VaR/CVaR metrics for explicit parameters."""
    pf, prices = sim.portfolio, sim.prices()
    if pf.holdings:
        syms = list(pf.holdings)
        qty = np.array([pf.holdings[s].qty for s in syms], dtype=float)
        cash = pf.cash
        holdings_note = f"Simulating active portfolio ({len(syms)} stocks + {inr(cash)} cash)"
    else:
        syms = list(sim.symbols)
        qty = np.array([(sim.start_cash / len(syms)) / prices[s] for s in syms], dtype=float)
        cash = 0.0
        holdings_note = "No active holdings: simulating an equal-weight basket across all stocks"

    current_val = float((qty * np.array([prices[s] for s in syms])).sum() + cash)
    hist = sim.close_df[syms].iloc[:sim.i + 1]
    n_days = {"1 year": 252, "3 years": 756, "All history": len(hist)}.get(window, 756)
    hist = hist.tail(n_days)

    if len(hist) < 60:
        return None, "Not enough trading history before this replay date to calibrate (need >= 60 days)."

    cal = mc.calibrate(hist)
    s0 = np.array([prices[s] for s in syms], dtype=float)
    paths = mc.simulate_paths(
        s0,
        cal["mu"],
        cal["cov"],
        int(horizon),
        int(n_paths),
        bool(correlated),
        seed=42,
        method=method,
        n_days=cal["n_days"],
        excess_kurtosis=cal["excess_kurtosis"],
    )
    values = mc.portfolio_paths(paths, qty, cash)
    b = mc.bands(values)
    summ = mc.risk_summary(values, current_val)
    return {
        "syms": syms,
        "holdings_note": holdings_note,
        "current_val": current_val,
        "hist_days": len(hist),
        "cal": cal,
        "values": values,
        "bands": b,
        "summ": summ,
        "horizon": int(horizon),
        "n_paths": int(n_paths),
        "window": window,
        "correlated": bool(correlated),
        "method": method,
    }, None


def verification_summary(estimate, actual):
    ui.label(f"Yahoo Finance · adjusted prices · baseline {inr(estimate['last_close'])}").classes("desk-caption")
    with ui.grid().classes("w-full grid-cols-1 md:grid-cols-2 gap-3"):
        for row in mc.verification_metrics(estimate, actual):
            with ui.column().classes("w-full gap-1 rounded-xl border border-gray-500/30 p-3"):
                ui.label(f"Actual {row['label'].lower()}  {inr(row['actual'])}").classes("text-base font-bold")
                ui.label(f"Predicted {inr(row['predicted'])} · {row['error']:.2f}% error").classes("font-semibold")
                coverage = "Inside" if row["inside"] else "Outside"
                ui.label(f"{coverage} 90% range · Last-close error {row['baseline']:.2f}%").classes("text-xs")


def verify_button(inputs, estimate, display, record_id=None):
    profile = state.profile_id
    target_date = inputs["target"]

    async def verify():
        button.disable()
        button.set_text("Checking…")
        try:
            actual = await run.io_bound(data.verification_prices, inputs["symbol"], target_date)
            if button.is_deleted or not actual:
                return
            mc.verification_metrics(estimate, actual)
            if record_id is None:
                accounts.save_forecast(profile, inputs, estimate, actual)
            else:
                accounts.verify_saved(profile, record_id, actual)
            display.clear()
            with display:
                verification_summary(estimate, actual)
            button.set_text("Verified · saved")
            return
        except ValueError as exc:
            ui.notify(str(exc), type="warning")
        except (sqlite3.Error, OSError):
            ui.notify("Could not save verification. Please retry.", type="negative")
        except Exception:
            ui.notify("Yahoo Finance unavailable. Please retry.", type="warning")
        if not button.is_deleted:
            button.set_text("Verify prediction")
            button.enable()

    button = ui.button("Verify prediction", icon="fact_check", color=None,
                       on_click=verify).props("unelevated no-caps").classes("primary-action")
    if pd.Timestamp(target_date) > data.latest_completed_session_date():
        button.disable()
        ui.label("Available after 4 PM IST on the prediction date.").classes("text-xs")


def render_stock_prediction(refresh_container):
    card_bg = "bg-[#0A0A0A] border-[#1F1F1F]" if state.is_dark else "bg-white border-gray-200"
    today = pd.Timestamp.now(tz="Asia/Kolkata").date()
    stocks = state.market_frames or get_shared_market_data()[0]
    limit = data.history_limit().isoformat()
    with ui.card().classes(f"w-full p-4 rounded-2xl border shadow-sm {card_bg}"):
        def open_saved():
            try:
                rows = accounts.saved_forecasts(state.profile_id)
            except (OSError, sqlite3.Error):
                ui.notify("Could not read your saved predictions.", type="negative")
                return
            saved_list.clear()
            with saved_list:
                if not rows:
                    ui.label("Use Save prediction to keep your first estimate here.")
                for row in rows:
                    with ui.column().classes("w-full gap-1 py-3 border-b border-gray-500/30"):
                        ui.label(f"{row['symbol']} · {row['target']}").classes("font-bold")
                        if row["open_median"] is not None:
                            ui.label(f"Open {inr(row['open_median'])} · 90% range {inr(row['open_low'])} – {inr(row['open_high'])}")
                        ui.label(f"Close {inr(row['median'])} · 90% range {inr(row['low'])} – {inr(row['high'])}")
                        if row["verified_at"]:
                            verification_summary(row, {"open": row["actual_open"], "close": row["actual_close"]})
                            ui.label(f"Verified {row['verified_at']} UTC").classes("text-xs")
                        else:
                            display = ui.column().classes("w-full gap-2")
                            verify_button(row, row, display, row["id"])
                        ui.label(f"History {row['start']} to {row['end']} · Last close {inr(row['last_close'])} on {row['last_date']}").classes("text-xs")
                        ui.label(f"Saved {row['saved_at']} UTC").classes("text-xs")
                        ui.button("Reuse dates", on_click=lambda item=row: restore(item)).props("flat dense no-caps")
            dialog.open()

        def restore(row):
            if row["end"] > limit:
                ui.notify(f"History is currently limited to {limit}.", type="warning")
                return
            dialog.close()
            fields = {"symbol": symbol, "start": start, "end": end, "target": target}
            if any(field.value != row[key] for key, field in fields.items()):
                saved.update({key: row[key] for key in fields})
                refresh_container()

        with ui.dialog() as dialog, ui.card().classes("w-full max-w-xl"):
            with ui.row().classes("w-full justify-between items-center"):
                ui.label("Saved predictions").classes("text-xl font-bold")
                ui.button(icon="close", on_click=dialog.close).props("flat round aria-label=Close")
            saved_list = ui.column().classes("w-full gap-1")
        with ui.row().classes("w-full justify-between items-center"):
            section_header("Stock prediction", "Estimate adjusted opening and closing prices from your chosen history.")
            ui.button("Saved predictions", icon="bookmarks", on_click=open_saved).props("flat no-caps")
        saved = state.prediction_inputs
        latest = min(max(frame.index.max().date() for frame in stocks.values()).isoformat(), limit)
        ui.label(f"Yahoo Finance downloads start on {data.START_DATE}. The latest end date is {limit}, "
                 "six calendar days before today in India. Apply to simulation updates all stocks and NIFTY 50.").classes("text-sm")
        default_date = pd.offsets.BDay().rollforward(pd.Timestamp(today)).date()
        with ui.row().classes("items-center gap-3 w-full"):
            symbol = ui.select(list(stocks), value=saved.get("symbol", next(iter(stocks))), label="Stock").props("dense outlined").classes("w-40")
            start = ui.input("Model history from", value=saved.get("start", data.START_DATE)).props("type=date outlined dense")
            end = ui.input("History through", value=saved.get("end", latest)).props(
                f"type=date outlined dense min={data.START_DATE} max={limit}")
            target = ui.input("Prediction date", value=saved.get("target", default_date.isoformat())).props("type=date outlined dense")
        with ui.row().classes("items-center gap-3"):
            def remember_fields():
                saved.update(symbol=symbol.value, start=start.value, target=target.value)

            history_action(end, refresh_container, remember_fields)
            source = ui.label().classes("text-xs")
        result = ui.column().classes("w-full")

        def show_estimate():
            result.clear()
            with result:
                source.set_text("")
                from_yahoo = bool(state.sim.market_key)
                frame = stocks[symbol.value]
                history = frame["Close"]
                try:
                    if not start.value or not end.value or not target.value:
                        raise ValueError("Choose a history start, history end, and prediction date.")
                    data.yahoo_history_end(end.value)
                    prediction_date = pd.Timestamp(target.value).date()
                    first, last = pd.Timestamp(start.value).date(), pd.Timestamp(end.value).date()
                    if first > last or last >= prediction_date:
                        raise ValueError("The history end must be on or after its start and before the prediction date.")
                    dates = history.index.date
                    history = history.loc[(dates >= first) & (dates <= last)].sort_index()
                    if not history.empty:
                        origin = "Yahoo Finance · saved replay" if from_yahoo else "Local data"
                        source.set_text(f"{origin} · {len(history):,} closes through {history.index[-1]:%d %b %Y}")
                    if end.value > (state.sim.market_cutoff or frame.index.max().date().isoformat()):
                        ui.label("Choose Apply to simulation to download this period from yfinance.")
                        return
                    f = mc.forecast_open_close(frame.loc[history.index], prediction_date)
                except ValueError as exc:
                    ui.label(str(exc))
                    return
                saved.update(symbol=symbol.value, start=start.value, end=end.value, target=target.value)
                inputs = saved.copy()

                def save_prediction():
                    try:
                        accounts.save_forecast(state.profile_id, inputs, f)
                    except (OSError, sqlite3.Error):
                        ui.notify("Could not save this prediction. Try again.", type="negative")
                        return
                    ui.notify("Prediction saved to your account.", type="positive")

                with ui.row().classes("w-full justify-between items-center"):
                    ui.label(f"{symbol.value} · {prediction_date:%A, %d %b %Y}").classes("desk-caption")
                    ui.button("Save prediction", icon="bookmark_add", on_click=save_prediction).props("flat no-caps")
                with ui.grid().classes("w-full grid-cols-1 md:grid-cols-3 gap-3"):
                    stat_card("Predicted open", inr(f["open_median"]),
                              sub=f"90% range  {inr(f['open_low'])} – {inr(f['open_high'])}", icon="wb_sunny")
                    stat_card("Predicted close", inr(f["median"]),
                              sub=f"90% range  {inr(f['low'])} – {inr(f['high'])}", icon="query_stats")
                    stat_card("Starting close", inr(f["last_close"]), sub=f"{f['last_date']:%d %b %Y} · {f['horizon']} weekdays projected", icon="event")
                actions = ui.row().classes("w-full items-center gap-3")
                display = ui.column().classes("w-full gap-2")
                with actions:
                    verify_button(inputs, f, display)
                    ui.label("Verification uses yfinance and saves the result automatically.").classes("text-xs")
                with ui.row().classes("w-full items-center justify-between"):
                    price_type = ui.toggle(["Open", "Close"], value="Close").props("dense no-caps unelevated")
                    focus = ui.toggle(["Full history", "Forecast detail"], value=saved.get("focus", "Full history")).props("dense no-caps unelevated")

                def figure():
                    prices = frame.loc[history.index, price_type.value]
                    visible = prices.tail(min(60, max(3, f["horizon"]))) if focus.value == "Forecast detail" else prices
                    return stock_prediction_chart(visible, f, state.is_dark, price_type.value)

                plot = ui.plotly(figure()).classes("w-full market-plot")

                def update_focus():
                    saved["focus"] = focus.value
                    plot.update_figure(figure())

                price_type.on_value_change(update_focus)
                focus.on_value_change(update_focus)
                with ui.expansion("Assumptions and historical accuracy").classes("w-full"):
                    ui.label(f"10,000 simulations use historical overnight and intraday returns. The model assumes returns and "
                             f"volatility continue for {f['horizon']} weekdays, including exchange holidays.")
                    if len(history) >= 63 and (history.tail(60).index.weekday < 5).all():
                        accuracy = mc.backtest_daily_close(history)
                        ui.label(f"Last 60 closing forecasts averaged {accuracy['mape']:.2f}% error "
                                 f"({inr(accuracy['mae'])}). Using the previous close averaged "
                                 f"{accuracy['previous_close_mape']:.2f}% error.")
                        ui.label(f"{accuracy['within_2_pct']:.0f}% were within 2% of the actual close. "
                                 f"The 90% range covered {accuracy['coverage']:.0f}% of closes.")

        symbol.on_value_change(lambda _: show_estimate())
        start.on_value_change(lambda _: show_estimate())
        end.on_value_change(lambda _: show_estimate())
        target.on_value_change(lambda _: show_estimate())
        show_estimate()


def render(refresh_container):
    sim = state.sim
    card_bg = "bg-[#0A0A0A] border-[#1F1F1F]" if state.is_dark else "bg-white border-gray-200"
    text_main = "text-white" if state.is_dark else "text-gray-900"
    text_muted = "text-neutral-400" if state.is_dark else "text-gray-500"

    rp = state.risk_params

    with ui.column().classes("w-full gap-4"):
        with ui.card().classes(f"w-full p-4 rounded-2xl border shadow-sm {card_bg}"):
            with ui.row().classes("w-full items-center justify-between flex-wrap gap-3"):
                with ui.row().classes("items-center gap-3 flex-wrap"):
                    ui.label("Horizon:").classes(f"text-xs font-bold {text_muted}")
                    h_sel = ui.select([30, 60, 90], value=rp["horizon"]).props("dense outlined").classes("w-24")

                    ui.label("Paths:").classes(f"text-xs font-bold {text_muted}")
                    n_sel = ui.select([500, 1000, 2000], value=rp["n_paths"]).props("dense outlined").classes("w-28")

                    ui.label("History Window:").classes(f"text-xs font-bold {text_muted}")
                    w_sel = ui.select(["1 year", "3 years", "All history"], value=rp["window"]).props("dense outlined").classes("w-32")

                    ui.label("Model:").classes(f"text-xs font-bold {text_muted}")
                    m_sel = ui.select({"gbm": "Standard GBM", "predictive_t": "Predictive-t (Copula/Indep)"}, value=rp.get("method", "gbm")).props("dense outlined").classes("w-48")

                corr_toggle = ui.switch("Correlated Stocks", value=rp["correlated"]).props("color=emerald dense")

        output_container = ui.column().classes("w-full gap-4")

        def recalculate():
            rp["horizon"] = int(h_sel.value)
            rp["n_paths"] = int(n_sel.value)
            rp["window"] = w_sel.value
            rp["correlated"] = bool(corr_toggle.value)
            rp["method"] = m_sel.value

            output_container.clear()
            with output_container:
                res, err = compute_risk_forecast(
                    sim, rp["horizon"], rp["n_paths"], rp["window"], rp["correlated"], rp["method"]
                )
                if err:
                    ui.label(err).classes("text-amber-400 p-4")
                    return

                summ = res["summ"]
                current_val = res["current_val"]
                cal = res["cal"]
                syms = res["syms"]
                b = res["bands"]
                values = res["values"]

                # Active Parameters Confirmation Strip
                mode_desc = (
                    ("Predictive-t (Multivariate t-Copula)" if res["correlated"] else "Predictive-t (Independent Marginals)")
                    if res["method"] == "predictive_t"
                    else ("Standard GBM (Correlated)" if res["correlated"] else "Standard GBM (Independent)")
                )
                ui.badge(
                    f"Active Forecast: {res['horizon']}d · {res['n_paths']:,} paths · {res['window']} ({res['hist_days']} obs) · {mode_desc}",
                    color=None,
                ).props("outline").classes("tradesim-muted-badge")

                # Risk KPI Strip: P5 Portfolio Value is distinctly separated from 5% VaR Loss Threshold & CVaR Loss
                with ui.grid().classes("w-full grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3"):
                    stat_card("Probability of Loss", f"{summ['prob_loss'] * 100:.1f}%", sub="Futures below today", icon="warning")
                    stat_card("Median Outcome", inr(summ["median_value"], 0), trend=(summ["median_value"] / current_val - 1) * 100, icon="trending_up")
                    stat_card("5th Percentile Value", inr(summ["p5_value"], 0), trend=(summ["p5_value"] / current_val - 1) * 100, sub="Tail terminal portfolio value", icon="analytics")
                    stat_card("5% VaR (Loss Limit)", inr(summ["var_5_loss"], 0), trend=-summ["var_5_pct"] if summ["var_5_loss"] > 0 else 0.0, sub=f"Max loss below {inr(current_val, 0)} (95% conf)", icon="report_problem")
                    stat_card("5% CVaR (Shortfall)", inr(summ["cvar_5_loss"], 0), trend=-summ["cvar_5_pct"] if summ["cvar_5_loss"] > 0 else 0.0, sub="Avg loss in worst 5% outcomes", icon="shield")

                with ui.card().classes(f"w-full p-5 rounded-2xl border shadow-sm {card_bg}"):
                    with ui.row().classes("w-full justify-between items-center mb-1"):
                        section_header(f"Portfolio Simulation Fan Chart ({res['horizon']} Trading Days)", res["holdings_note"])
                        ui.badge(f"90% Terminal Value Cone: {inr(summ['p5_value'], 0)} → {inr(summ['p95_value'], 0)}", color=None).props("outline").classes("tradesim-muted-badge")

                    x_dates = pd.bdate_range(sim.today, periods=res["horizon"] + 1)
                    pick = np.random.default_rng(0).choice(res["n_paths"], size=min(25, res["n_paths"]), replace=False)
                    fig = fan_chart(x_dates, b, current=current_val, samples=values[pick], is_dark=state.is_dark)
                    ui.plotly(fig).classes("w-full h-96")

                with ui.grid().classes("w-full grid-cols-1 lg:grid-cols-2 gap-4"):
                    with ui.card().classes(f"p-5 rounded-2xl border shadow-sm {card_bg}"):
                        section_header("Historical Calibration", f"Drift & volatility measured from {res['hist_days']} days")
                        cal_df = pd.DataFrame({
                            "Stock": syms,
                            "Annual Return": [(np.exp(r) - 1) * 100 for r in cal["ann_return"]],
                            "Annual Volatility": [v * 100 for v in cal["ann_vol"]],
                        })
                        with ui.element("table").classes("w-full text-left font-mono text-xs trading-table mt-2"):
                            with ui.element("thead"):
                                with ui.element("tr").classes(f"border-b border-[#222222] {text_muted}"):
                                    ui.element("th").classes("p-2")._text = "STOCK"
                                    ui.element("th").classes("p-2 text-right")._text = "ANNUAL RETURN"
                                    ui.element("th").classes("p-2 text-right")._text = "ANNUAL VOLATILITY"
                            with ui.element("tbody"):
                                for _, row in cal_df.iterrows():
                                    with ui.element("tr").classes(f"border-b border-[#1A1A1A] {text_main}"):
                                        ui.element("td").classes("p-2 font-bold")._text = row["Stock"]
                                        ui.element("td").classes("p-2 text-right")._text = f"{row['Annual Return']:+.2f}%"
                                        ui.element("td").classes("p-2 text-right")._text = f"{row['Annual Volatility']:.2f}%"

                    with ui.card().classes(f"p-5 rounded-2xl border shadow-sm {card_bg}"):
                        section_header("Return Correlation Matrix", "Empirical covariance structure")
                        if len(syms) > 1:
                            ui.plotly(correlation_heatmap(syms, cal["corr"], state.is_dark)).classes("w-full h-64")
                        else:
                            ui.label("Add more stocks to view the correlation heatmap.").classes(f"text-xs {text_muted}")

        h_sel.on_value_change(lambda _: recalculate())
        n_sel.on_value_change(lambda _: recalculate())
        w_sel.on_value_change(lambda _: recalculate())
        m_sel.on_value_change(lambda _: recalculate())
        corr_toggle.on_value_change(lambda _: recalculate())

        recalculate()

    return recalculate
