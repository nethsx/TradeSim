"""
gui/views/overview.py - Executive Summary Dashboard, Dataset Freshness & Quality Dialog,
and Non-Blocking Yahoo Finance Refresh Controls.
"""

from nicegui import ui
from gui.history_controls import history_bar
import data
import plotly.graph_objects as go

from gui.state import (
    get_cached_quality_report,
    inr,
    state,
)
from gui.components import live_region, stat_card, section_header
from gui.charts import apply_theme_layout, portfolio_performance_chart


def render(refresh_container, update_scene=None):
    sim = state.sim
    pf = sim.portfolio
    ds_info = state.market_summary()
    card_bg = "bg-[#0A0A0A] border-[#1F1F1F]" if state.is_dark else "bg-white border-gray-200"
    text_main = "text-white" if state.is_dark else "text-gray-900"
    text_muted = "text-neutral-400" if state.is_dark else "text-gray-500"

    # Data Quality Report Dialog
    with ui.dialog() as dq_dialog, ui.card().classes(f"p-5 max-w-4xl w-full rounded-2xl border {card_bg} {text_main}"):
        section_header(
            "Dataset Quality & Validation Report",
            "Invalid/missing OHLCV rows are strictly dropped — 0 replacement prices are fabricated or interpolated."
        )
        qrows = data.dataset_quality_report(state.market_folder()) if sim.market_key else get_cached_quality_report()
        with ui.column().classes("w-full overflow-x-auto mt-2"):
            with ui.element("table").classes("w-full text-left font-mono text-xs trading-table"):
                with ui.element("thead"):
                    with ui.element("tr").classes(f"border-b border-[#222222] {text_muted}"):
                        for h in ("SYMBOL", "ORIG ROWS", "FINAL ROWS", "DROPPED", "REPAIRED", "DUPS", "ZERO-VOL", "GAPS>7D", ">20% MOVES", "SPAN"):
                            ui.element("th").classes("p-2 text-right" if h not in ("SYMBOL", "SPAN") else "p-2")._text = h
                with ui.element("tbody"):
                    for q in qrows:
                        with ui.element("tr").classes(f"border-b border-[#1A1A1A] {text_main}"):
                            ui.element("td").classes("p-2 font-bold")._text = q.get("name", "-")
                            ui.element("td").classes("p-2 text-right")._text = f"{q.get('original_rows', 0):,}"
                            ui.element("td").classes("p-2 text-right font-semibold text-emerald-400")._text = f"{q.get('final_rows', 0):,}"
                            ui.element("td").classes("p-2 text-right")._text = f"{q.get('dropped_rows', 0):,}"
                            ui.element("td").classes("p-2 text-right text-neutral-400")._text = f"{q.get('repaired_rows', 0)}"
                            ui.element("td").classes("p-2 text-right")._text = f"{q.get('duplicates_removed', 0)}"
                            ui.element("td").classes("p-2 text-right")._text = f"{q.get('zero_volume_rows', 0)}"
                            ui.element("td").classes("p-2 text-right")._text = f"{q.get('unusual_gaps_count', 0)}"
                            ui.element("td").classes("p-2 text-right")._text = f"{q.get('unusual_moves_count', 0)}"
                            ui.element("td").classes("p-2")._text = f"{q.get('start_date', '-')} → {q.get('end_date', '-')}"

        # Per-symbol row summary details
        with ui.column().classes("w-full gap-1 mt-3 text-[11px] font-mono"):
            for sym, sdata in (ds_info.get("symbols") or {}).items():
                if "rows" in sdata:
                    ui.label(f"{sym}: {sdata['rows']:,} bars ({sdata['start']} → {sdata['end']})").classes(text_muted)

        with ui.row().classes("w-full justify-end mt-3"):
            ui.button("Close", on_click=dq_dialog.close).props("flat color=white")

    with ui.column().classes("w-full gap-4"):
        history_bar(refresh_container)

        def navigate(page):
            state.current_page = page
            refresh_container()

        with ui.row().classes("w-full justify-between items-center"):
            ui.label("Portfolio snapshot").classes("text-lg font-bold")
            with ui.row().classes("items-center gap-2"):
                ui.button("Stock prediction", icon="query_stats", on_click=lambda: navigate("Stock prediction")).props("flat no-caps")
                ui.button("New order", icon="add", color=None, on_click=lambda: navigate("Trade")).props("unelevated no-caps").classes("primary-action")

        @live_region
        def metrics():
            total_val = sim.total_value()
            pnl = total_val - sim.start_cash
            pnl_pct = (pnl / sim.start_cash) * 100

            # Top KPI Cards
            with ui.grid().classes("w-full grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5"):
                stat_card("Portfolio value", inr(total_val, 0), sub=f"Starting: {inr(sim.start_cash, 0)}", trend=pnl_pct, icon="account_balance_wallet")
                stat_card("Available cash", inr(pf.available_cash(), 0), sub=f"Total: {inr(pf.cash, 0)} · Res: {inr(pf.reserved_cash(), 0)}", icon="payments")
                stat_card("Slippage", inr(pf.total_slippage), sub="Cumulative execution cost", icon="trending_down")
                stat_card("Open orders", str(len(pf.open_orders())), sub=f"{len(pf.holdings)} active stock positions", icon="receipt_long")

        with ui.element("div").classes("market-layout"):
            with ui.card().classes(f"p-5 rounded-2xl border min-w-0 {card_bg}"):
                with ui.row().classes("w-full justify-between items-center gap-2"):
                    heading = ui.label().classes("text-lg font-bold")
                    span = ui.toggle(["1M", "3M", "6M", "1Y", "All"], value=state.overview_span).props("dense no-caps unelevated").classes("time-tabs")
                with ui.row().classes("items-baseline gap-3") as price_line:
                    price = ui.label().classes("desk-title")
                    change_label = ui.label()
                plot = ui.plotly(go.Figure()).classes("w-full market-plot")
            with ui.card().classes(f"p-5 rounded-2xl border min-w-0 gap-2 {card_bg}"):
                section_header("Market watch", "Select a stock to chart its replay history")
                rows = {}

                @live_region
                def quotes():
                    rows.clear()
                    for item in sim.market_table().to_dict("records"):
                        symbol = item["Stock"]
                        change = item["Change %"]
                        with ui.button(color=None, on_click=lambda name=symbol: select_series(name)).props("flat no-caps").classes("quote-row") as row:
                            rows[symbol] = row
                            ui.label(symbol).classes("font-bold")
                            points = sim.history_frame(symbol)["Close"].tail(24)
                            prices = ",".join(str(float(value)) for value in points)
                            ui.element("canvas").props(f'data-prices="{prices}" aria-hidden=true').classes(
                                "price-wave spark" + (" falling" if change < 0 else ""))
                            with ui.column().classes("gap-0 items-end"):
                                ui.label(inr(item["LTP"])).classes("font-mono text-sm")
                                ui.label(f"{change:+.2f}%").classes("quote-up" if change >= 0 else "quote-down")

                ui.button("Portfolio vs NIFTY 50", icon="show_chart", on_click=lambda: select_series("Portfolio")).props("flat no-caps").classes("w-full")

        def select_series(name):
            if state.overview_symbol != name:
                state.overview_symbol = name
                if update_scene:
                    update_scene()
            price_line.set_visibility(name != "Portfolio")
            for ticker, button in rows.items():
                button.classes(add="selected" if ticker == name else None, remove="selected" if ticker != name else None)
            span.set_visibility(name != "Portfolio")
            if name == "Portfolio":
                heading.set_text("Portfolio performance")
                fig = portfolio_performance_chart(sim, state.is_dark)
            else:
                heading.set_text(f"{name}  /  NSE")
                state.overview_span = span.value
                history = sim.history_frame(name)["Close"]
                series = history.tail({"1M": 21, "3M": 63, "6M": 126, "1Y": 252}.get(span.value, len(history)))
                move = (series.iloc[-1] / series.iloc[0] - 1) * 100
                price.set_text(inr(series.iloc[-1]))
                change_label.set_text(f"{move:+.2f}%  ·  {span.value}")
                change_label.classes(replace="quote-up" if move >= 0 else "quote-down")
                color = "#c6f550" if state.is_dark else "#327541"
                fig = go.Figure(go.Scatter(
                    x=series.index.strftime("%Y-%m-%d").tolist(), y=series.tolist(),
                    mode="lines", line=dict(color=color, width=2.4), fill="tozeroy",
                    fillcolor="rgba(158,210,60,0.10)", hovertemplate="₹%{y:,.2f}<extra></extra>"))
                pad = max((series.max() - series.min()) * 0.15, series.iloc[-1] * 0.003)
                fig.update_yaxes(range=[series.min() - pad, series.max() + pad], side="right")
                fig.update_layout(height=266, hovermode="x unified", dragmode="zoom")
                apply_theme_layout(fig, state.is_dark)
            fig.update_layout(uirevision=f"{name}-{span.value}")
            plot.update_figure(fig)

        span.on_value_change(lambda: select_series(state.overview_symbol))
        select_series(state.overview_symbol or state.selected_symbol)

        # Dataset Freshness & Quality Strip
        dl_at = ds_info.get("downloaded_at_ist")
        dl_txt = f" · Updated: {dl_at}" if dl_at else " · Origin: Bundled snapshot"
        bench_dt = ds_info.get("latest_benchmark_date") or "-"
        with ui.row().classes(f"w-full justify-between items-center flex-wrap gap-2 px-3 py-2 rounded-lg border text-[11px] {card_bg} {text_muted}"):
            with ui.row().classes("items-center gap-2 flex-wrap"):
                ui.label(
                    f"Dataset: {ds_info.get('first_date')} → {ds_info.get('latest_date')} "
                    f"({ds_info.get('equity_rows', 0):,} equity / NIFTY50 thru {bench_dt})"
                ).classes("font-mono")
                ui.badge(f"{ds_info.get('source', 'Bundled historical CSV')}{dl_txt}", color=None).props("outline dense").classes("tradesim-muted-badge")
            with ui.row().classes("items-center gap-1.5"):
                ui.button("Data Quality", on_click=dq_dialog.open, icon="fact_check").props("flat dense size=xs color=white")


        with ui.row().classes("items-center gap-2"):
            ui.button("Execution comparison", icon="compare_arrows", on_click=lambda: navigate("Comparison")).props("flat no-caps")
            ui.button("Portfolio risk", icon="insights", on_click=lambda: navigate("Risk forecast")).props("flat no-caps")
            ui.button("Forecast vs actual", icon="fact_check", on_click=lambda: navigate("Forecast vs actual")).props("flat no-caps")

        def on_day():
            metrics()
            quotes()
            select_series(state.overview_symbol)

        return on_day
