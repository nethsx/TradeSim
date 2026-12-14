"""
gui/views/market.py - Watchlist Table, Add/Remove Controls, Top Gainers/Losers,
Interactive Charts, and Price Alerts.
"""

from nicegui import ui
import pandas as pd

from gui.state import state, inr, indian_format
from gui.components import live_region, section_header
from gui.charts import candlestick_chart
from gui.history_controls import history_bar


def compute_market_movers(sim, top_n=2):
    """
    Compute Top Gainers and Top Losers strictly from the current replay session's `market_table()`.
    Sorted deterministically by Change % (and Stock name as tie-breaker); safe on ties/empty data.
    """
    df = sim.market_table()
    if df is None or df.empty:
        return [], []
    records = df.to_dict("records")
    gainers = sorted(records, key=lambda r: (-float(r["Change %"]), str(r["Stock"])))[:top_n]
    losers = sorted(records, key=lambda r: (float(r["Change %"]), str(r["Stock"])))[:top_n]
    return gainers, losers


def watchlist_table_rows(sim):
    """Return market_table rows restricted to the current session's `sim.watchlist`."""
    df = sim.market_table()
    if df is None or df.empty:
        return []
    by_sym = {row["Stock"]: row for row in df.to_dict("records")}
    return [by_sym[s] for s in sim.watchlist if s in by_sym]


def render(refresh_container):
    sim = state.sim
    ds_info = state.market_summary()
    card_bg = "bg-[#0A0A0A] border-[#1F1F1F]" if state.is_dark else "bg-white border-gray-200"
    text_main = "text-white" if state.is_dark else "text-gray-900"
    text_muted = "text-neutral-400" if state.is_dark else "text-gray-500"

    if not sim.watchlist and sim.symbols:
        sim.set_watchlist([sim.symbols[0]])
    if state.selected_symbol not in sim.watchlist and sim.watchlist:
        state.selected_symbol = sim.watchlist[0]

    prefs = state.market_chart_prefs

    with ui.column().classes("w-full gap-4"):
        history_bar(refresh_container)

        # Compact Watchlist Strip (for fast chart symbol switching)
        @live_region
        def strip():
            wl_rows = watchlist_table_rows(sim)
            with ui.row().classes("w-full gap-3 overflow-x-auto pb-1 no-wrap"):
                for row in wl_rows:
                    sym = row["Stock"]
                    chg = row["Change %"]
                    is_selected = (sym == state.selected_symbol)
                    border = "border-white bg-white/10" if is_selected else card_bg
                    chg_color = "text-emerald-400" if chg >= 0 else "text-rose-400"
                    sign = "+" if chg > 0 else ""

                    def select_sym(s=sym):
                        state.selected_symbol = s
                        refresh_container()

                    with ui.card().classes(f"p-3 rounded-xl border cursor-pointer min-w-44 shadow-sm {border}").on("click", select_sym):
                        with ui.row().classes("w-full justify-between items-center no-wrap"):
                            ui.label(sym).classes(f"font-bold text-xs {text_main}")
                            ui.label(f"{sign}{chg:.2f}%").classes(f"text-[11px] font-semibold {chg_color}")
                        ui.label(inr(row["LTP"])).classes(f"font-mono font-bold text-base {text_main} mt-0.5")
                        ui.label(f"Vol: {int(row['Volume']):,}").classes(f"text-[10px] {text_muted}")

        # Watchlist Detailed Table + Top Gainers & Losers
        with ui.grid().classes("w-full grid-cols-1 lg:grid-cols-3 gap-4"):
            # Detailed Watchlist Card (2 cols)
            with ui.card().classes(f"lg:col-span-2 p-5 rounded-2xl border shadow-sm {card_bg}"):
                with ui.row().classes("w-full justify-between items-center flex-wrap gap-2 mb-2"):
                    section_header(
                        f"Watchlist ({len(sim.watchlist)}/{len(sim.symbols)} NSE Stocks)",
                        "Supported validated universe: RELIANCE, TCS, INFY, ADANIENT (NIFTY50 benchmark)"
                    )
                    unwatched = [s for s in sim.symbols if s not in sim.watchlist]
                    with ui.row().classes("items-center gap-2"):
                        add_sel = ui.select(
                            unwatched if unwatched else ["All stocks watched"],
                            value=unwatched[0] if unwatched else "All stocks watched",
                        ).props("dense outlined").classes("w-44 text-xs")

                        def do_add():
                            if not unwatched:
                                ui.notify("All supported validated stocks are already in your watchlist.", type="info")
                                return
                            target = add_sel.value
                            try:
                                if state.add_watchlist_symbol(target):
                                    ui.notify(f"Added {target} to watchlist", type="positive")
                                    refresh_container()
                                else:
                                    ui.notify(f"{target} is already in watchlist", type="warning")
                            except ValueError as exc:
                                ui.notify(str(exc), type="negative")

                        add_btn = ui.button("Add", on_click=do_add, icon="add").props("dense outline size=sm color=emerald")
                        if not unwatched:
                            add_btn.disable()

                @live_region
                def watch():
                    wl_rows = watchlist_table_rows(sim)
                    with ui.column().classes("w-full overflow-x-auto"):
                        with ui.element("table").classes("w-full text-left font-mono text-xs trading-table"):
                            with ui.element("thead"):
                                with ui.element("tr").classes(f"border-b border-[#222222] {text_muted}"):
                                    ui.element("th").classes("p-2")._text = "STOCK"
                                    ui.element("th").classes("p-2 text-right")._text = "LTP (₹)"
                                    ui.element("th").classes("p-2 text-right")._text = "CHANGE (₹)"
                                    ui.element("th").classes("p-2 text-right")._text = "CHANGE %"
                                    ui.element("th").classes("p-2 text-right")._text = "DAY HIGH"
                                    ui.element("th").classes("p-2 text-right")._text = "DAY LOW"
                                    ui.element("th").classes("p-2 text-right")._text = "VOLUME"
                                    ui.element("th").classes("p-2 text-right")._text = "AVG VOL (20D)"
                                    ui.element("th").classes("p-2 text-center")._text = "ACTION"

                            with ui.element("tbody"):
                                for r in wl_rows:
                                    sym = r["Stock"]
                                    chg_px = float(r["Change"])
                                    chg_pct = float(r["Change %"])
                                    up = chg_pct >= 0
                                    mv_cls = "text-emerald-400" if up else "text-rose-400"
                                    sign = "+" if chg_pct > 0 else ("-" if chg_pct < 0 else "")
                                    px_sign = "+" if chg_px > 0 else ("-" if chg_px < 0 else "")
                                    with ui.element("tr").classes(f"border-b border-[#1A1A1A] {text_main}"):
                                        with ui.element("td").classes("p-2 font-bold"):
                                            ui.button(sym, on_click=lambda s=sym: (setattr(state, "selected_symbol", s), refresh_container())).props("flat dense no-caps").classes("font-mono font-bold text-xs p-0 min-h-0")
                                        ui.element("td").classes("p-2 text-right font-semibold")._text = f"₹{r['LTP']:,.2f}"
                                        ui.element("td").classes(f"p-2 text-right {mv_cls}")._text = f"{px_sign}₹{abs(chg_px):,.2f}"
                                        ui.element("td").classes(f"p-2 text-right font-bold {mv_cls}")._text = f"{sign}{abs(chg_pct):.2f}%"
                                        ui.element("td").classes("p-2 text-right")._text = f"₹{r['Day high']:,.2f}"
                                        ui.element("td").classes("p-2 text-right")._text = f"₹{r['Day low']:,.2f}"
                                        ui.element("td").classes("p-2 text-right")._text = f"{int(r['Volume']):,}"
                                        ui.element("td").classes("p-2 text-right")._text = f"{int(r['Avg volume (20d)']):,}"
                                        with ui.element("td").classes("p-2 text-center"):
                                            def do_rm(s=sym):
                                                try:
                                                    state.remove_watchlist_symbol(s)
                                                    ui.notify(f"Removed {s} from watchlist", type="info")
                                                    refresh_container()
                                                except ValueError as exc:
                                                    ui.notify(str(exc), type="warning")

                                            ui.button(icon="close", on_click=do_rm).props("flat dense round size=xs color=grey")

            @live_region
            def movers():
                # Market Movers Card (Top Gainers & Losers)
                with ui.card().classes(f"p-5 rounded-2xl border shadow-sm {card_bg}"):
                    section_header("Market Movers", f"Ranked by replay-day % change ({sim.today.strftime('%d %b %Y')})")
                    gainers, losers = compute_market_movers(sim, top_n=2)
                    if not gainers:
                        ui.label("No market data available for movers ranking.").classes(f"text-xs mt-2 {text_muted}")
                    else:
                        ui.label("TOP GAINERS").classes("text-[10px] font-bold tracking-wider text-emerald-400 mt-1")
                        for r in gainers:
                            pct = float(r["Change %"])
                            cls = "text-emerald-400" if pct >= 0 else "text-rose-400"
                            with ui.row().classes("w-full justify-between items-center py-1.5 border-b border-[#1E1E1E]"):
                                ui.label(r["Stock"]).classes(f"font-bold text-xs {text_main}")
                                with ui.row().classes("items-center gap-3 font-mono text-xs"):
                                    ui.label(inr(r["LTP"])).classes(text_muted)
                                    ui.label(f"{pct:+.2f}%").classes(f"font-bold {cls}")

                        ui.label("TOP LOSERS").classes("text-[10px] font-bold tracking-wider text-rose-400 mt-3")
                        for r in losers:
                            pct = float(r["Change %"])
                            cls = "text-emerald-400" if pct >= 0 else "text-rose-400"
                            with ui.row().classes("w-full justify-between items-center py-1.5 border-b border-[#1E1E1E] last:border-0"):
                                ui.label(r["Stock"]).classes(f"font-bold text-xs {text_main}")
                                with ui.row().classes("items-center gap-3 font-mono text-xs"):
                                    ui.label(inr(r["LTP"])).classes(text_muted)
                                    ui.label(f"{pct:+.2f}%").classes(f"font-bold {cls}")

        # Main Chart Card
        with ui.card().classes(f"w-full p-5 rounded-2xl border shadow-sm {card_bg}"):
            with ui.row().classes("w-full justify-between items-center flex-wrap gap-3 mb-2"):
                with ui.row().classes("items-center gap-3"):
                    def on_chart_sym(e):
                        state.selected_symbol = e.value
                        refresh_container()

                    ui.select(sim.watchlist, value=state.selected_symbol, on_change=on_chart_sym).props("dense outlined").classes("w-36 font-bold")
                    @live_region
                    def quote():
                        ui.label(inr(sim.ltp(state.selected_symbol))).classes(f"text-lg font-mono font-bold {text_main}")
                        chg_val = sim.change_pct(state.selected_symbol)
                        ui.badge(f"{chg_val:+.2f}%", color="emerald" if chg_val >= 0 else "rose").props("dense")

                # Chart Controls Bar (persisted on session AppState)
                with ui.row().classes("items-center gap-1.5 flex-wrap"):
                    for sp in ["1M", "3M", "6M", "1Y", "All"]:
                        def set_span(s=sp):
                            prefs["span"] = s
                            refresh_container()
                        props = "unelevated color=grey-9" if prefs["span"] == sp else "flat"
                        ui.button(sp, on_click=set_span).props(f"dense size=sm {props}").classes("text-xs")

                    ui.separator().props("vertical").classes("h-5 mx-1")

                    for k in ["Candles", "Line"]:
                        def set_kind(val=k):
                            prefs["kind"] = val
                            refresh_container()
                        props = "unelevated color=grey-9" if prefs["kind"] == k else "flat"
                        ui.button(k, on_click=set_kind).props(f"dense size=sm {props}").classes("text-xs")

                    ui.separator().props("vertical").classes("h-5 mx-1")

                    def toggle_extra(name):
                        if name in prefs["extras"]:
                            prefs["extras"].remove(name)
                        else:
                            prefs["extras"].append(name)
                        refresh_container()

                    for ext in ["Volume", "SMA 20", "SMA 50", "EMA 20", "RSI (14)"]:
                        active = ext in prefs["extras"]
                        color = "white" if active else "grey-8"
                        ui.chip(ext, on_click=lambda e=ext: toggle_extra(e), color=color).props("outline dense clickable size=sm")

            def figure():
                fig = candlestick_chart(
                    sim,
                    state.selected_symbol,
                    kind=prefs["kind"],
                    span=prefs["span"],
                    extras=prefs["extras"],
                    is_dark=state.is_dark,
                )
                fig.update_layout(uirevision=state.selected_symbol)
                return fig

            plot = ui.plotly(figure()).classes("w-full h-[480px]")

        # Bottom Grid: Stock Metrics & Price Alerts Manager
        with ui.grid().classes("w-full grid-cols-1 lg:grid-cols-2 gap-4"):
            with ui.card().classes(f"p-5 rounded-2xl border shadow-sm {card_bg}"):
                @live_region
                def metrics():
                    section_header(
                        f"{state.selected_symbol} Daily Metrics",
                        f"NSE OHLCV on replay date · Dataset range: {ds_info.get('first_date')} → {ds_info.get('latest_date')} ({ds_info.get('source')})"
                    )
                    sym_row = sim.market_table().set_index("Stock").loc[state.selected_symbol]
                    with ui.grid().classes("grid-cols-2 gap-3 mt-2"):
                        with ui.column().classes("gap-0.5"):
                            ui.label("Day High / Low").classes(f"text-[11px] {text_muted}")
                            ui.label(f"₹{sym_row['Day high']:,.2f} / ₹{sym_row['Day low']:,.2f}").classes(f"font-mono font-bold text-sm {text_main}")
                        with ui.column().classes("gap-0.5"):
                            ui.label("Prev Close").classes(f"text-[11px] {text_muted}")
                            ui.label(f"₹{sim.prev_close(state.selected_symbol):,.2f}").classes(f"font-mono font-bold text-sm {text_main}")
                        with ui.column().classes("gap-0.5"):
                            ui.label("Volume Today").classes(f"text-[11px] {text_muted}")
                            ui.label(f"{int(sym_row['Volume']):,}").classes(f"font-mono font-bold text-sm {text_main}")
                        with ui.column().classes("gap-0.5"):
                            ui.label("20-Day ADV").classes(f"text-[11px] {text_muted}")
                            ui.label(f"{int(sym_row['Avg volume (20d)']):,}").classes(f"font-mono font-bold text-sm {text_main}")

            with ui.card().classes(f"p-5 rounded-2xl border shadow-sm {card_bg}"):
                section_header(
                    "Price Alerts",
                    "Daily OHLC crossing rule: triggers once when prior close precedes threshold & High/Low crosses it (exact intraday time unavailable)"
                )
                with ui.row().classes("w-full items-center gap-2 mt-2"):
                    alert_sym = ui.select(sim.symbols, value=state.selected_symbol).props("dense outlined").classes("w-32")
                    alert_dir = ui.select(["above", "below"], value="above").props("dense outlined").classes("w-28")
                    init_target = round(sim.ltp(state.selected_symbol) * 1.02, 2)
                    alert_px = ui.number("Target (₹)", value=init_target, step=0.5, format="%.2f").props("dense outlined").classes("w-32")

                    def _sync_default_alert_px(_=None):
                        cur = sim.ltp(alert_sym.value)
                        factor = 1.02 if alert_dir.value == "above" else 0.98
                        alert_px.set_value(round(cur * factor, 2))

                    alert_sym.on_value_change(_sync_default_alert_px)
                    alert_dir.on_value_change(_sync_default_alert_px)

                    def add_alert():
                        try:
                            sim.add_alert(alert_sym.value, alert_dir.value, float(alert_px.value))
                            state.autosave_if_needed()
                            refresh_container()
                        except (TypeError, ValueError) as exc:
                            ui.notify(f"Invalid alert: {exc}", type="negative")

                    ui.button("Add Alert", on_click=add_alert, icon="add_alert").props("dense color=white outline size=sm")

                @live_region
                def alerts():
                    if sim.alerts:
                        with ui.column().classes("w-full gap-2 mt-3"):
                            for idx, a in enumerate(sim.alerts):
                                tdate = a.get("triggered_date")
                                status_badge = f"Triggered ({tdate})" if (a["triggered"] and tdate) else ("Triggered" if a["triggered"] else "Pending")
                                color = "rose" if a["triggered"] else "emerald"
                                with ui.row().classes("w-full justify-between items-center p-2 rounded-lg bg-[#141414] border border-[#222222]"):
                                    ui.label(f"{a['symbol']} {a['direction']} ₹{a['price']:,.2f}").classes(f"text-xs font-mono font-semibold {text_main}")
                                    with ui.row().classes("items-center gap-2"):
                                        ui.badge(status_badge, color=color).props("dense")
                                        def del_alert(i=idx):
                                            sim.remove_alert(i)
                                            state.autosave_if_needed()
                                            refresh_container()
                                        ui.button(icon="close", on_click=del_alert).props("flat dense round size=xs color=grey")
                    else:
                        ui.label("No active price alerts set.").classes(f"text-xs mt-3 {text_muted}")


        def on_day():
            strip()
            watch()
            movers()
            quote()
            metrics()
            alerts()
            plot.update_figure(figure())

        return on_day
