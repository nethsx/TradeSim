"""Check closing price predictions and compare simulated order fills."""
import montecarlo as mc
from nicegui import ui
import numpy as np

from gui.state import state, inr
from gui.components import section_header, stat_card, live_region
from gui.charts import slippage_curve_chart
from orderbook import typical_app_fill


def check_close(sim, symbol):
    """Keep the final eligible replay close out of calibration."""
    prices = sim.history_frame(symbol)["Close"]
    weekdays = prices.index[prices.index.weekday < 5]
    if not len(weekdays):
        raise ValueError("No weekday close available yet.")
    date = weekdays[-1]
    forecast = mc.forecast_daily_close(prices.loc[prices.index < date], date)
    actual = float(prices.at[date])
    error = abs(actual - forecast["median"])
    return date, forecast, actual, error


def compute_two_fill_comparison(sim, sym, side, qty):
    """
    Compute non-mutating single-price baseline (`typical_app_fill`) vs TradeSim synthetic book
    (`book.estimate`) comparison for identical order inputs.
    """
    q = max(1, int(qty))
    book = sim.books[sym]
    app = typical_app_fill(side, q, book.ltp)
    ours = book.estimate(side, q)
    diff_per_share = (ours.avg_price - app.avg_price) if ours.filled else 0.0
    diff_pct = ours.slippage_pct
    return {
        "symbol": sym,
        "side": side,
        "requested": q,
        "ref_price": book.ltp,
        "app": {
            "filled": app.filled,
            "avg_price": app.avg_price,
            "notional": app.notional,
            "slippage_total": app.slippage_total,
            "slippage_bps": app.slippage_bps,
        },
        "ours": {
            "filled": ours.filled,
            "remaining": ours.remaining,
            "avg_price": ours.avg_price,
            "notional": ours.notional,
            "slippage_total": ours.slippage_total,
            "slippage_bps": ours.slippage_bps,
            "slippage_pct": diff_pct,
            "diff_per_share": diff_per_share,
            "fills": list(ours.fills),
        },
    }


def render(refresh_container):
    sim = state.sim
    cp = state.comparison_params
    if cp.get("symbol") not in sim.books:
        cp["symbol"] = sim.symbols[0]
    sym = cp["symbol"]
    book = sim.books[sym]

    card_bg = "bg-[#0A0A0A] border-[#1F1F1F]" if state.is_dark else "bg-white border-gray-200"
    text_main = "text-white" if state.is_dark else "text-gray-900"
    text_muted = "text-neutral-400" if state.is_dark else "text-gray-500"

    with ui.column().classes("w-full gap-4"):
        with ui.card().classes(f"w-full p-5 rounded-2xl border {card_bg}"):
            with ui.row().classes("w-full justify-between items-center"):
                section_header("Stock prediction check", "Move the replay forward to test another closing price.")
                check_symbol = ui.select(sim.symbols, value=state.selected_symbol, label="Stock").props(
                    "dense outlined").classes("w-40")

            @live_region
            def verification():
                try:
                    date, f, actual, error = check_close(sim, check_symbol.value)
                except ValueError as exc:
                    ui.label(str(exc))
                    return
                ui.label(f"{check_symbol.value} · {date:%d %b %Y} · Trained through {f['last_date']:%d %b %Y}").classes("desk-caption")
                with ui.grid().classes("w-full grid-cols-1 md:grid-cols-3 gap-3"):
                    stat_card("Predicted close", inr(f["median"]), sub="Median of 10,000 simulations")
                    stat_card("Actual close", inr(actual), sub="Adjusted historical price")
                    stat_card("Absolute error", inr(error), sub=f"{100 * error / actual:.2f}% of actual close")
                position = "inside" if f["low"] <= actual <= f["high"] else "outside"
                ui.label(f"The actual close was {position} the 90% range of {inr(f['low'])} to {inr(f['high'])}.")

            check_symbol.on_value_change(lambda _: verification())

        # A. Same Order, Two Fills Side-by-Side Comparison
        with ui.card().classes(f"w-full p-5 rounded-2xl border shadow-sm {card_bg}"):
            with ui.row().classes("w-full justify-between items-center flex-wrap gap-3 mb-2"):
                section_header(
                    "Same Order, Two Fills Comparison (Non-Mutating)",
                    "Compares an illustrative single-price fill baseline against TradeSim's 20-level synthetic book without consuming depth or budget."
                )
                with ui.row().classes("items-center gap-2 flex-wrap"):
                    sym_sel = ui.select(sim.symbols, value=sym).props("dense outlined").classes("w-32")
                    side_toggle = ui.toggle(["BUY", "SELL"], value=cp.get("side", "BUY")).props(
                        "dense no-caps rounded toggle-color=white toggle-text-color=black color=grey-10 text-color=white"
                    )
                    qty_in = ui.number("Quantity", value=int(cp.get("qty", 100)), min=1, step=10).props("dense outlined").classes("w-32")

            comp_holder = ui.column().classes("w-full gap-3")

            def update_two_fill():
                s_val = sym_sel.value
                sd_val = side_toggle.value
                try:
                    q_val = max(1, int(float(qty_in.value or 1)))
                except (TypeError, ValueError):
                    q_val = 1
                cp["symbol"] = s_val
                cp["side"] = sd_val
                cp["qty"] = q_val
                state.selected_symbol = s_val

                cmp_data = compute_two_fill_comparison(sim, s_val, sd_val, q_val)
                app_d = cmp_data["app"]
                ours_d = cmp_data["ours"]

                comp_holder.clear()
                with comp_holder:
                    with ui.grid().classes("w-full grid-cols-1 md:grid-cols-2 gap-4"):
                        # Baseline Card
                        with ui.card().classes("p-4 rounded-xl border border-[#222222] bg-[#111111]"):
                            ui.label("COMPARISON 1 · SINGLE-PRICE BASELINE (ILLUSTRATIVE)").classes("text-[10px] font-bold tracking-wider text-neutral-400")
                            ui.label("Fills Everything at Displayed LTP").classes(f"text-sm font-bold {text_main} mt-0.5")
                            with ui.grid().classes("grid-cols-2 gap-2 mt-3 font-mono text-xs"):
                                ui.label(f"Requested: {cmp_data['requested']:,}").classes(text_muted)
                                ui.label(f"Filled: {app_d['filled']:,}").classes(f"font-bold {text_main}")
                                ui.label(f"Avg Price: ₹{app_d['avg_price']:,.2f}").classes(f"font-bold {text_main}")
                                ui.label(f"Total Notional: {inr(app_d['notional'])}").classes(f"font-bold {text_main}")
                                ui.label("Slippage: ₹0.00 (0.00%)").classes("text-emerald-400 font-bold col-span-2")
                            ui.label(
                                "Note: Illustrative zero-slippage model representing basic paper apps; NOT a claim about live exchange matching at Kite, Groww, Upstox, or Dhan."
                            ).classes(f"text-[10px] mt-2 {text_muted}")

                        # TradeSim Book Card
                        with ui.card().classes("p-4 rounded-xl border border-emerald-500/40 bg-[#111111]"):
                            ui.label("COMPARISON 2 · TRADESIM SYNTHETIC 20-LEVEL BOOK").classes("text-[10px] font-bold tracking-wider text-emerald-400")
                            ui.label("Walks Price Levels Sequentially").classes(f"text-sm font-bold {text_main} mt-0.5")
                            avg_str = f"₹{ours_d['avg_price']:,.2f}" if ours_d["filled"] else "No liquidity"
                            with ui.grid().classes("grid-cols-2 gap-2 mt-3 font-mono text-xs"):
                                ui.label(f"Requested: {cmp_data['requested']:,}").classes(text_muted)
                                ui.label(f"Filled: {ours_d['filled']:,} (Rem: {ours_d['remaining']:,})").classes(f"font-bold {text_main}")
                                ui.label(f"Avg Price: {avg_str}").classes(f"font-bold {text_main}")
                                ui.label(f"Total Notional: {inr(ours_d['notional'])}").classes(f"font-bold {text_main}")
                                ui.label(f"Slippage: {inr(ours_d['slippage_total'])} ({ours_d['slippage_bps']:+.1f} bps)").classes("text-rose-400 font-bold")
                                ui.label(f"Diff vs Baseline: {ours_d['diff_per_share']:+,.2f}/sh ({ours_d['slippage_pct']:+.4f}%)").classes(f"font-bold {text_main}")

                            if ours_d["fills"]:
                                with ui.column().classes("w-full gap-1 font-mono text-[11px] mt-2 max-h-32 overflow-y-auto pt-2 border-t border-[#222222]"):
                                    for idx, (fpx, fqty) in enumerate(ours_d["fills"], 1):
                                        with ui.row().classes("w-full justify-between"):
                                            ui.label(f"Level {idx}: {fqty:,} @ ₹{fpx:,.2f}").classes(text_muted)
                                            ui.label(inr(fpx * fqty)).classes(text_main)

            # B. Slippage vs Order Size Curve Card
            curve_holder = ui.column().classes("w-full mt-2")

            def update_all_cmp(_=None):
                update_two_fill()
                cur_sym = sym_sel.value
                cur_side = side_toggle.value
                cur_book = sim.books[cur_sym]
                vis = max(2, cur_book.visible_quantity(cur_side))
                sizes = np.unique(np.round(np.geomspace(1, int(vis * 1.5), 30)).astype(int))
                fig = slippage_curve_chart(cur_book, cur_side, sizes, state.is_dark)
                curve_holder.clear()
                with curve_holder:
                    ui.label(
                        f"Synthetic ADV Assumptions ({cur_sym} · {cur_side}): 20-level synthetic ladder scaled to 0.2% 20d-ADV top depth, "
                        f"50%/day refill; real exchange L2 order queues are not used."
                    ).classes(f"text-[11px] {text_muted}")
                    ui.plotly(fig).classes("w-full h-72")

            sym_sel.on_value_change(update_all_cmp)
            side_toggle.on_value_change(update_all_cmp)
            qty_in.on_value_change(update_all_cmp)
            update_all_cmp()

    def on_day():
        verification()
        update_all_cmp()

    return on_day
