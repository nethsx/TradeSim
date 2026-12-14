"""
gui/views/portfolio.py - Segment-Separated Holdings, Allocation, and Audit Ledger.
"""

from nicegui import ui
import pandas as pd

from gui.state import state, inr
from gui.components import live_region, stat_card, section_header
from gui.charts import allocation_donut


def render(refresh_container):
    sim = state.sim
    pf = sim.portfolio
    card_bg = "bg-[#0A0A0A] border-[#1F1F1F]" if state.is_dark else "bg-white border-gray-200"
    text_main = "text-white" if state.is_dark else "text-gray-900"
    text_muted = "text-neutral-400" if state.is_dark else "text-gray-500"

    with ui.column().classes("w-full gap-4"):
        @live_region
        def summary():
            prices = sim.prices()
            rows = pf.segment_holdings_rows(prices)
            invested = sum(r["Invested"] for r in rows)
            hv = pf.holdings_value(prices)
            total_val = pf.cash + hv
            unrealized = pf.unrealized_pnl(prices)
            risk = sim.risk_stats()
            open_intra_qty = sum(r["Qty"] for r in rows if r["Segment"] == "INTRADAY")

            with ui.grid().classes("w-full grid-cols-2 md:grid-cols-4 gap-3.5"):
                stat_card("Total Value", inr(total_val, 0), trend=(total_val / sim.start_cash - 1) * 100, icon="account_balance_wallet")
                stat_card("Available Cash", inr(pf.available_cash(), 0), sub=f"Total: {inr(pf.cash, 0)} · Res: {inr(pf.reserved_cash(), 0)}", icon="payments")
                stat_card("Unrealized P&L", inr(unrealized, 0), trend=(unrealized / invested * 100) if invested else 0, sub=f"Invested: {inr(invested, 0)}", icon="show_chart")
                stat_card("Realized P&L", inr(pf.realized_pnl, 0), sub=f"Deliv: {inr(pf.delivery_realized_pnl, 0)} · Intra: {inr(pf.intraday_realized_pnl, 0)}", icon="paid")

            with ui.grid().classes("w-full grid-cols-2 md:grid-cols-4 gap-3.5"):
                stat_card("Slippage Incurred", inr(pf.total_slippage), sub="Execution drag so far", icon="trending_down")
                stat_card("Charges Paid", inr(pf.total_charges), sub="Brokerage, STT, Stamp, NSE, GST", icon="receipt")
                stat_card("Annual Volatility", f"{risk['volatility_pct']:.1f}%", sub="Portfolio standard deviation", icon="waves")
                stat_card("Max Drawdown", f"{risk['max_drawdown_pct']:.1f}%", sub=f"{len(pf.orders)} lifetime orders", icon="waterfall_chart")

            with ui.grid().classes("w-full grid-cols-1 lg:grid-cols-3 gap-4"):
                with ui.card().classes(f"lg:col-span-2 p-5 rounded-2xl border shadow-sm {card_bg}"):
                    with ui.row().classes("w-full justify-between items-center flex-wrap gap-2 mb-2"):
                        eod_mode = "Auto-EOD Close" if sim.auto_square_off_intraday else "Manual Close"
                        if open_intra_qty > 0:
                            intra_status = f"Intraday Open: {open_intra_qty:,} shares ({eod_mode})"
                        elif pf.intraday_realized_pnl != 0:
                            intra_status = f"Intraday Squared Off (Net Booked · {eod_mode})"
                        else:
                            intra_status = f"No open intraday positions ({eod_mode})"
                        section_header("Current Holdings (By Segment)", f"DELIVERY and INTRADAY cost basis strictly separated · {intra_status}")
                        if open_intra_qty > 0:
                            def do_square_off():
                                res_list = sim.square_off_intraday()
                                filled_tot = sum(r["fill"].filled for r in res_list if r.get("fill"))
                                remaining_tot = sum(
                                    sim.portfolio.quantity(sym, segment="INTRADAY")
                                    for sym in sim.symbols
                                )
                                if remaining_tot:
                                    ui.notify(
                                        f"Partial square-off: {filled_tot} shares closed; "
                                        f"{remaining_tot} intraday shares remain open. Check the Event Log.",
                                        type="warning",
                                    )
                                else:
                                    ui.notify(f"Intraday square-off complete: {filled_tot} shares closed", type="positive")
                                state.autosave_if_needed()
                                refresh_container()
                            ui.button("Square Off Intraday", on_click=do_square_off, icon="bolt").props("outline size=sm color=amber")

                    if rows:
                        with ui.column().classes("w-full overflow-x-auto"):
                            with ui.element("table").classes("w-full text-left font-mono text-xs trading-table"):
                                with ui.element("thead"):
                                    with ui.element("tr").classes(f"border-b border-[#222222] {text_muted}"):
                                        ui.element("th").classes("p-2")._text = "STOCK"
                                        ui.element("th").classes("p-2")._text = "SEGMENT"
                                        ui.element("th").classes("p-2 text-right")._text = "QTY"
                                        ui.element("th").classes("p-2 text-right")._text = "AVAIL"
                                        ui.element("th").classes("p-2 text-right")._text = "LOCKED"
                                        ui.element("th").classes("p-2 text-right")._text = "AVG PRICE"
                                        ui.element("th").classes("p-2 text-right")._text = "LTP"
                                        ui.element("th").classes("p-2 text-right")._text = "CURRENT VALUE"
                                        ui.element("th").classes("p-2 text-right")._text = "P&L (₹)"
                                        ui.element("th").classes("p-2 text-right")._text = "P&L (%)"

                                with ui.element("tbody"):
                                    for r in rows:
                                        pnl = r["P&L"]
                                        pnl_color = "text-emerald-400" if pnl >= 0 else "text-rose-400"
                                        sign = "+" if pnl > 0 else ""
                                        with ui.element("tr").classes(f"border-b border-[#1A1A1A] {text_main}"):
                                            ui.element("td").classes("p-2 font-bold")._text = r["Stock"]
                                            ui.element("td").classes("p-2 text-neutral-400")._text = r["Segment"]
                                            ui.element("td").classes("p-2 text-right")._text = f"{r['Qty']:,}"
                                            ui.element("td").classes("p-2 text-right text-emerald-400")._text = f"{r['Available']:,}"
                                            ui.element("td").classes("p-2 text-right text-amber-400")._text = f"{r['Reserved']:,}"
                                            ui.element("td").classes("p-2 text-right")._text = f"₹{r['Avg price']:,.2f}"
                                            ui.element("td").classes("p-2 text-right")._text = f"₹{r['LTP']:,.2f}"
                                            ui.element("td").classes("p-2 text-right font-bold")._text = f"₹{r['Current value']:,.2f}"
                                            ui.element("td").classes(f"p-2 text-right font-bold {pnl_color}")._text = f"{sign}₹{pnl:,.2f}"
                                            ui.element("td").classes(f"p-2 text-right font-bold {pnl_color}")._text = f"{sign}{r['P&L %']:.2f}%"
                    else:
                        ui.label("No active stock positions held. Head to the Trade tab to place orders.").classes(f"text-xs py-4 {text_muted}")

                with ui.card().classes(f"p-5 rounded-2xl border shadow-sm {card_bg}"):
                    section_header("Asset Allocation", "Cash vs Equities Distribution")
                    ui.plotly(allocation_donut(sim, state.is_dark)).classes("w-full h-64")

        with ui.card().classes(f"w-full p-5 rounded-2xl border shadow-sm {card_bg}"):
            with ui.row().classes("w-full justify-between items-center mb-2"):
                section_header("Audit Ledger", "Full record of fills, orders, and market events")
                @live_region
                def export():
                    if pf.transactions:
                        def download_csv():
                            tdf = pd.DataFrame(pf.transactions)
                            ui.download(tdf.to_csv(index=False).encode(), "tradesim_transactions.csv")
                        ui.button("Export CSV", on_click=download_csv, icon="download").props("outline size=sm color=white")
            with ui.tabs().classes("w-full") as tabs:
                t_trades = ui.tab("Trades Ledger")
                t_orders = ui.tab("Order History")
                t_events = ui.tab("Event Log")
            with ui.tab_panels(tabs, value=t_trades).classes("w-full bg-transparent"):
                with ui.tab_panel(t_trades):
                    @live_region
                    def transactions():
                        if pf.transactions:
                            with ui.column().classes("w-full max-h-64 overflow-y-auto font-mono text-xs"):
                                for t in reversed(pf.transactions):
                                    with ui.row().classes("w-full justify-between items-center py-1.5 border-b border-[#1E1E1E]"):
                                        with ui.row().classes("items-center gap-2"):
                                            ui.badge(t["side"], color="emerald" if t["side"] == "BUY" else "rose").props("dense")
                                            ui.badge(t.get("segment", "DELIVERY"), color="grey-8").props("outline dense")
                                            ui.label(f"{t['date']} · {t['qty']} {t['symbol']} @ ₹{t['price']:,.2f}").classes(f"font-semibold {text_main}")
                                        with ui.row().classes("items-center gap-4"):
                                            ui.label(f"Charges: ₹{t['charges']:,.2f}").classes(text_muted)
                                            ui.label(f"Slippage: ₹{t['slippage']:,.2f}").classes("text-rose-400 font-bold")
                                            ui.label(f"Total: ₹{t['value']:,.2f}").classes(f"font-bold {text_main}")
                        else:
                            ui.label("No transactions recorded yet.").classes(f"text-xs {text_muted}")

                with ui.tab_panel(t_orders):
                    @live_region
                    def orders():
                        if pf.orders:
                            with ui.column().classes("w-full max-h-64 overflow-y-auto font-mono text-xs"):
                                for o in reversed(pf.orders):
                                    with ui.row().classes("w-full justify-between items-center py-1.5 border-b border-[#1E1E1E]"):
                                        ui.label(f"#{o.id} {o.date} · {o.side} {o.qty} {o.symbol} ({o.otype} · {o.segment})").classes(f"font-semibold {text_main}")
                                        with ui.row().classes("items-center gap-2"):
                                            ui.badge(o.status, color="grey-8").props("dense")
                                            if o.note:
                                                ui.label(f"({o.note})").classes(f"text-[10px] {text_muted}")
                        else:
                            ui.label("No orders placed yet.").classes(f"text-xs {text_muted}")

                with ui.tab_panel(t_events):
                    @live_region
                    def events():
                        if sim.event_log:
                            with ui.column().classes("w-full max-h-64 overflow-y-auto font-mono text-xs"):
                                for ev in reversed(sim.event_log[-50:]):
                                    ui.label(ev).classes(f"py-1 border-b border-[#1A1A1A] {text_muted}")
                        else:
                            ui.label("No events logged yet.").classes(f"text-xs {text_muted}")


        def on_day():
            summary()
            export()
            transactions()
            orders()
            events()

        return on_day
