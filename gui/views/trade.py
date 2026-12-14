"""
gui/views/trade.py - Order Ticket (Novelty 1), Segment Selector (Delivery/Intraday),
Level-2 Depth Ladder, and Order Management.
"""

import math
from nicegui import ui

from gui.state import state, inr
from gui.components import live_region, section_header
from gui.charts import depth_ladder_chart
from orderbook import round_tick, is_valid_tick
from models import VALID_SEGMENTS


def _parse_positive_int(raw):
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        f = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f) or f <= 0 or not f.is_integer():
        return None
    return int(f)


def _parse_finite_price(raw):
    if isinstance(raw, bool) or raw is None or raw == "":
        return None
    try:
        f = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return f


def validate_and_prepare_order(sim, sym, side, qty_raw, otype, limit_raw=None,
                               trigger_raw=None, segment="DELIVERY"):
    """
    Frontend pre-submission validator using central backend tick-size and segment rules.
    Returns (ok: bool, msg_or_none: str|None, payload: dict|None).
    """
    if sym not in sim.books:
        return False, "Unknown stock symbol.", None
    if side not in ("BUY", "SELL"):
        return False, f"Invalid side '{side}'.", None
    if otype not in ("MARKET", "LIMIT", "SL"):
        return False, f"Unsupported order type '{otype}'.", None
    if segment is None or isinstance(segment, bool) or str(segment).upper() not in VALID_SEGMENTS:
        return False, f"Invalid trading segment '{segment}'. Use DELIVERY or INTRADAY.", None
    seg = str(segment).upper()

    qty = _parse_positive_int(qty_raw)
    if qty is None:
        return False, "Quantity must be a positive whole number of shares.", None

    book = sim.books[sym]
    tick = book.current_tick
    ltp = book.ltp

    price = None
    trigger = None

    if otype == "LIMIT":
        price = _parse_finite_price(limit_raw)
        if price is None or price <= 0:
            return False, "Enter a positive finite Limit Price.", None
        if not is_valid_tick(price, tick=tick):
            nearest = round_tick(price, tick=tick)
            return False, (
                f"Limit Price ₹{price:.2f} does not align with tick size ₹{tick:.2f}. "
                f"Nearest valid tick: ₹{nearest:.2f}."
            ), None

    if otype == "SL":
        if side != "SELL":
            return False, "Stop-loss orders are SELL-only.", None
        trigger = _parse_finite_price(trigger_raw)
        if trigger is None or trigger <= 0:
            return False, "Enter a positive finite Stop Trigger Price.", None
        if not is_valid_tick(trigger, tick=tick):
            nearest = round_tick(trigger, tick=tick)
            return False, (
                f"Stop Trigger ₹{trigger:.2f} does not align with tick size ₹{tick:.2f}. "
                f"Nearest valid tick: ₹{nearest:.2f}."
            ), None
        if trigger >= ltp:
            return False, f"Stop Trigger (₹{trigger:.2f}) must be strictly below current LTP (₹{ltp:.2f}).", None

    return True, None, {
        "sym": sym,
        "side": side,
        "qty": qty,
        "otype": otype,
        "segment": seg,
        "price": price,
        "trigger": trigger,
    }


def submit_trade_order(sim, sym, side, qty_raw, otype, limit_raw=None,
                       trigger_raw=None, segment="DELIVERY"):
    """Validate visible ticket inputs cleanly and route exact parameters to Simulator.place_order."""
    ok, err, payload = validate_and_prepare_order(
        sim, sym, side, qty_raw, otype,
        limit_raw=limit_raw, trigger_raw=trigger_raw, segment=segment
    )
    if not ok:
        return {"ok": False, "message": err, "order": None, "fill": None}
    return sim.place_order(
        payload["sym"],
        payload["side"],
        payload["qty"],
        payload["otype"],
        price=payload["price"],
        trigger=payload["trigger"],
        segment=payload["segment"],
    )


def render(refresh_container):
    sim = state.sim
    pf = sim.portfolio
    sym = state.selected_symbol
    book = sim.books[sym]
    tick = book.current_tick

    card_bg = "bg-[#0A0A0A] border-[#1F1F1F]" if state.is_dark else "bg-white border-gray-200"
    text_main = "text-white" if state.is_dark else "text-gray-900"
    text_muted = "text-neutral-400" if state.is_dark else "text-gray-500"

    ticket = state.trade_ticket
    if ticket.get("symbol") != sym:
        ticket["symbol"] = sym
        ticket["limit"] = None
        ticket["trigger"] = None
    if ticket.get("limit") is None:
        ticket["limit"] = round_tick(book.ltp, tick=tick)
    if ticket.get("trigger") is None:
        default_trig = round_tick(book.ltp * 0.95, tick=tick)
        if default_trig >= book.ltp:
            default_trig = round_tick(max(tick, book.ltp - tick), tick=tick)
        ticket["trigger"] = default_trig
    if ticket.get("segment") not in VALID_SEGMENTS:
        ticket["segment"] = "DELIVERY"

    with ui.column().classes("w-full gap-4"):
        with ui.grid().classes("w-full grid-cols-1 lg:grid-cols-2 gap-4"):

            # ----------------- LEFT: ORDER TICKET -----------------
            with ui.card().classes(f"p-5 rounded-2xl border shadow-sm flex flex-col justify-between {card_bg}"):
                with ui.column().classes("w-full gap-4"):
                    with ui.row().classes("w-full justify-between items-center"):
                        @live_region
                        def balances():
                            section_header(
                                "Order Ticket",
                                f"Avail Cash: {inr(pf.available_cash())} (Res: {inr(pf.reserved_cash())}) · "
                                f"Deliv: {pf.available_quantity(sym, 'DELIVERY')}/{pf.quantity(sym, 'DELIVERY')} · "
                                f"Intra: {pf.available_quantity(sym, 'INTRADAY')}/{pf.quantity(sym, 'INTRADAY')} · Tick: ₹{tick:.2f}"
                            )

                        def on_sym_change(e):
                            state.selected_symbol = e.value
                            ticket["symbol"] = e.value
                            ticket["limit"] = None
                            ticket["trigger"] = None
                            refresh_container()

                        ui.select(sim.symbols, value=sym, on_change=on_sym_change).props("dense outlined").classes("w-36")

                    with ui.row().classes("w-full gap-2"):
                        buy_btn = ui.button("BUY", color="emerald").classes("flex-1 font-bold h-10")
                        sell_btn = ui.button("SELL", color="rose").classes("flex-1 font-bold h-10")

                    with ui.row().classes("w-full gap-3 items-center flex-wrap"):
                        with ui.row().classes("gap-2 items-center"):
                            ui.label("Type:").classes(f"text-xs font-bold {text_muted}")
                            otype_toggle = ui.toggle(
                                ["MARKET", "LIMIT", "SL"], value=ticket.get("otype", "MARKET")
                            ).props("dense no-caps rounded toggle-color=white toggle-text-color=black color=grey-10 text-color=white")

                        with ui.row().classes("gap-2 items-center"):
                            ui.label("Product:").classes(f"text-xs font-bold {text_muted}")
                            seg_toggle = ui.toggle(
                                ["DELIVERY", "INTRADAY"], value=ticket.get("segment", "DELIVERY")
                            ).props("dense no-caps rounded toggle-color=white toggle-text-color=black color=grey-10 text-color=white")

                    with ui.column().classes("w-full gap-1"):
                        qty_input = ui.number(
                            "Quantity (Shares)", value=ticket.get("qty", 50), min=1, step=1
                        ).props("dense outlined").classes("w-full")
                        with ui.row().classes("gap-1"):
                            for q in [10, 50, 100, 500, 1000]:
                                def set_q(val=q):
                                    ticket["qty"] = val
                                    qty_input.value = val
                                    update_estimate()
                                ui.chip(f"+{q}", on_click=set_q).props("dense outline clickable size=xs color=grey-8")

                    extra_inputs = ui.column().classes("w-full gap-2")
                    input_refs = {"limit": None, "trigger": None}
                    estimate_container = ui.card().classes("w-full p-4 rounded-xl border bg-[#111111] border-[#222222]")
                    action_btn = ui.button(f"EXECUTE {sym} ORDER", color="emerald").classes("w-full font-bold h-11 text-sm tracking-wide mt-2")

                    def render_conditional_inputs():
                        extra_inputs.clear()
                        input_refs["limit"] = None
                        input_refs["trigger"] = None
                        ot = otype_toggle.value
                        with extra_inputs:
                            if ot == "LIMIT":
                                with ui.row().classes("w-full items-center gap-2 no-wrap"):
                                    lim_in = ui.number(
                                        f"Limit Price (₹, tick {tick:.2f})",
                                        value=ticket["limit"],
                                        step=tick,
                                        format="%.2f",
                                    ).props("dense outlined").classes("flex-1")

                                    def on_lim_change(e):
                                        ticket["limit"] = e.value
                                        update_estimate()

                                    def snap_limit():
                                        val = _parse_finite_price(lim_in.value)
                                        if val and val > 0:
                                            snapped = round_tick(val, tick=tick)
                                            lim_in.value = snapped
                                            ticket["limit"] = snapped
                                            update_estimate()

                                    lim_in.on_value_change(on_lim_change)
                                    ui.button("Snap Tick", on_click=snap_limit).props("flat dense size=xs color=grey")
                                    input_refs["limit"] = lim_in
                            elif ot == "SL":
                                with ui.row().classes("w-full items-center gap-2 no-wrap"):
                                    trig_in = ui.number(
                                        f"Stop Trigger Price (₹, tick {tick:.2f})",
                                        value=ticket["trigger"],
                                        step=tick,
                                        format="%.2f",
                                    ).props("dense outlined").classes("flex-1")

                                    def on_trig_change(e):
                                        ticket["trigger"] = e.value
                                        update_estimate()

                                    def snap_trig():
                                        val = _parse_finite_price(trig_in.value)
                                        if val and val > 0:
                                            snapped = round_tick(val, tick=tick)
                                            trig_in.value = snapped
                                            ticket["trigger"] = snapped
                                            update_estimate()

                                    trig_in.on_value_change(on_trig_change)
                                    ui.button("Snap Tick", on_click=snap_trig).props("flat dense size=xs color=grey")
                                    input_refs["trigger"] = trig_in

                    def update_estimate():
                        side = ticket["side"]
                        ot = otype_toggle.value
                        seg = seg_toggle.value
                        ticket["otype"] = ot
                        ticket["segment"] = seg
                        raw_qty = qty_input.value
                        raw_lim = input_refs["limit"].value if input_refs["limit"] is not None else ticket["limit"]
                        raw_trig = input_refs["trigger"].value if input_refs["trigger"] is not None else ticket["trigger"]

                        estimate_container.clear()
                        with estimate_container:
                            ui.label(f"PRE-TRADE SLIPPAGE & {seg} TAX ESTIMATE").classes("text-[10px] font-bold tracking-wider text-neutral-400 mb-2")
                            ok, err, payload = validate_and_prepare_order(
                                sim, sym, side, raw_qty, ot,
                                limit_raw=raw_lim, trigger_raw=raw_trig, segment=seg
                            )
                            if not ok:
                                ui.label(err).classes("text-xs text-rose-400 font-semibold")
                                return

                            res, fee = sim.estimate(sym, side, payload["qty"], ot, payload["price"], segment=seg)

                            if ot == "SL":
                                ui.label(
                                    f"[{seg}] Waits until {sym} falls to ₹{payload['trigger']:,.2f}, then sells via synthetic book."
                                ).classes(f"text-xs {text_muted}")
                            elif res.filled == 0:
                                if ot == "MARKET":
                                    ui.label("No executable liquidity / participation allowance left today — IOC market order would cancel.").classes("text-xs text-rose-400")
                                else:
                                    ui.label(f"[{seg}] No fills immediately possible at ₹{payload['price']:,.2f}. Order will rest in queue.").classes("text-xs text-amber-400")
                            else:
                                slip_bps = res.slippage_bps
                                slip_tot = res.slippage_total
                                avg_px = res.avg_price
                                net_val = res.notional + fee if side == "BUY" else res.notional - fee

                                with ui.grid().classes("grid-cols-3 gap-2 text-center"):
                                    with ui.column().classes("gap-0"):
                                        ui.label("Avg Fill Price").classes(f"text-[10px] {text_muted}")
                                        ui.label(f"₹{avg_px:,.2f}").classes(f"font-mono font-bold text-sm {text_main}")
                                    with ui.column().classes("gap-0"):
                                        ui.label("Estimated Slippage").classes(f"text-[10px] {text_muted}")
                                        ui.label(f"₹{slip_tot:,.2f}").classes(f"font-mono font-bold text-sm {'text-rose-400' if slip_tot > 0 else 'text-emerald-400'}")
                                    with ui.column().classes("gap-0"):
                                        ui.label("Slippage Impact").classes(f"text-[10px] {text_muted}")
                                        ui.label(f"{slip_bps:.1f} bps").classes(f"font-mono font-bold text-sm {text_main}")

                                with ui.row().classes("w-full justify-between items-center text-xs mt-2 pt-2 border-t border-[#222222]"):
                                    ui.label(f"Taxes & Brokerage ({seg}): {inr(fee)}").classes(text_muted)
                                    ui.label(f"{'Total Outlay' if side == 'BUY' else 'Net Proceeds'}: {inr(net_val)}").classes(f"font-bold {text_main}")

                                if res.remaining > 0:
                                    if ot == "MARKET":
                                        ui.label(
                                            f"Partial IOC estimate: {res.filled:,} of {payload['qty']:,} shares fill now; "
                                            f"remaining {res.remaining:,} shares would cancel immediately."
                                        ).classes("text-[11px] text-amber-400 mt-1")
                                    elif ot == "LIMIT":
                                        exp_hint = " (expires at session end)" if seg == "INTRADAY" else ""
                                        ui.label(
                                            f"Partial immediate fill: {res.filled:,} of {payload['qty']:,} shares fill now; "
                                            f"remaining {res.remaining:,} shares remain PENDING{exp_hint}."
                                        ).classes("text-[11px] text-amber-400 mt-1")

                            if seg == "INTRADAY" and ot in ("LIMIT", "SL"):
                                ui.label("Intraday session expiry: unfilled quantity expires automatically at session end (Next Day).").classes("text-[10px] text-amber-400 mt-1")

                    def _sync_btn_label():
                        action_btn.set_text(f"{ticket['side']} {sym} ({otype_toggle.value} · {seg_toggle.value})")

                    def set_side(s):
                        ticket["side"] = s
                        if s == "BUY":
                            buy_btn.props("unelevated")
                            sell_btn.props("outline")
                            action_btn.props("color=emerald")
                        else:
                            sell_btn.props("unelevated")
                            buy_btn.props("outline")
                            action_btn.props("color=rose")
                        _sync_btn_label()
                        update_estimate()

                    def on_otype_change(e):
                        ticket["otype"] = e.value
                        render_conditional_inputs()
                        _sync_btn_label()
                        update_estimate()

                    def on_seg_change(e):
                        ticket["segment"] = e.value
                        _sync_btn_label()
                        update_estimate()

                    def on_qty_change(e):
                        ticket["qty"] = e.value
                        update_estimate()

                    buy_btn.on("click", lambda: set_side("BUY"))
                    sell_btn.on("click", lambda: set_side("SELL"))
                    otype_toggle.on_value_change(on_otype_change)
                    seg_toggle.on_value_change(on_seg_change)
                    qty_input.on_value_change(on_qty_change)

                    def execute_order():
                        before_ltp = sim.ltp(sym)
                        raw_lim = input_refs["limit"].value if input_refs["limit"] is not None else ticket["limit"]
                        raw_trig = input_refs["trigger"].value if input_refs["trigger"] is not None else ticket["trigger"]
                        res = submit_trade_order(
                            sim,
                            sym,
                            ticket["side"],
                            qty_input.value,
                            otype_toggle.value,
                            limit_raw=raw_lim,
                            trigger_raw=raw_trig,
                            segment=seg_toggle.value,
                        )
                        res["before_ltp"] = before_ltp
                        res["after_ltp"] = sim.ltp(sym)
                        state.last_trade_result = res
                        state.autosave_if_needed()
                        ui.notify(res["message"], type="positive" if res["ok"] else "negative")
                        refresh_container()

                    action_btn.on("click", execute_order)
                    render_conditional_inputs()
                    set_side(ticket.get("side", "BUY"))

            # ----------------- RIGHT: ORDER BOOK & DEPTH -----------------
            with ui.card().classes(f"p-5 rounded-2xl border shadow-sm {card_bg}"):
                @live_region
                def depth():
                    with ui.row().classes("w-full justify-between items-center mb-1"):
                        section_header("Level-2 Market Depth", f"{sym} Simulated Book · {book.visible_quantity('BUY'):,} Asks / {book.visible_quantity('SELL'):,} Bids")
                        ui.badge(f"LTP ₹{book.ltp:,.2f}", color=None).props("outline").classes("tradesim-muted-badge")

                    apx, aq = book._levels("BUY")
                    bpx, bq = book._levels("SELL")

                    with ui.column().classes("w-full gap-1 font-mono text-xs my-2"):
                        with ui.row().classes(f"w-full justify-between font-bold text-[10px] {text_muted} pb-1 border-b border-[#222222]"):
                            ui.label("BID QTY").classes("w-20 text-left")
                            ui.label("BID PRICE").classes("w-24 text-center")
                            ui.label("ASK PRICE").classes("w-24 text-center")
                            ui.label("ASK QTY").classes("w-20 text-right")

                        for k in range(min(6, len(apx))):
                            with ui.row().classes("w-full justify-between items-center py-0.5"):
                                ui.label(f"{int(bq[k]):,}").classes("w-20 text-left text-emerald-400 font-semibold")
                                ui.label(f"₹{bpx[k]:,.2f}").classes("w-24 text-center text-emerald-400")
                                ui.label(f"₹{apx[k]:,.2f}").classes("w-24 text-center text-rose-400")
                                ui.label(f"{int(aq[k]):,}").classes("w-20 text-right text-rose-400 font-semibold")

                depth_plot = ui.plotly(depth_ladder_chart(book, state.is_dark)).classes("w-full h-48 mt-2")

        @live_region
        def orders():
            # ----------------- BOTTOM: LAST FILL REPORT & OPEN ORDERS -----------------
            with ui.grid().classes("w-full grid-cols-1 lg:grid-cols-2 gap-4"):
                with ui.card().classes(f"p-5 rounded-2xl border shadow-sm {card_bg}"):
                    section_header("Last Order & Execution Report", "Full FillResult breakdown · positive slippage = adverse cost vs ref price")
                    lt = state.last_trade_result
                    if lt and lt.get("order") is not None:
                        ord_obj = lt["order"]
                        px_info = (f"Limit: ₹{ord_obj.price:,.2f}" if ord_obj.otype == "LIMIT" and ord_obj.price
                                   else f"Trigger: ₹{ord_obj.trigger:,.2f}" if ord_obj.otype == "SL" and ord_obj.trigger
                                   else "Market IOC")
                        ui.label(
                            f"Order #{ord_obj.id}: {ord_obj.side} {ord_obj.qty:,} {ord_obj.symbol} · {ord_obj.segment} · "
                            f"{px_info} · Status: {ord_obj.status} · Rem: {ord_obj.remaining:,}"
                        ).classes(f"text-xs font-mono font-semibold mb-2 {text_main}")

                    if lt and lt.get("fill") and lt["fill"].filled > 0:
                        fill = lt["fill"]
                        before_ltp = lt.get("before_ltp", fill.ref_price)
                        after_ltp = lt.get("after_ltp", before_ltp)
                        px_impact = after_ltp - before_ltp
                        px_impact_pct = (px_impact / before_ltp * 100.0) if before_ltp else 0.0
                        ord_obj = lt.get("order")
                        charges_val = float(lt.get("charges", 0.0))

                        with ui.grid().classes("grid-cols-2 sm:grid-cols-4 gap-2 mb-3 text-center"):
                            with ui.column().classes("gap-0"):
                                ui.label("Filled / Req / Rem").classes(f"text-[10px] {text_muted}")
                                ui.label(f"{fill.filled:,} / {fill.requested:,} / {fill.remaining:,}").classes(f"font-mono font-bold text-xs {text_main}")
                            with ui.column().classes("gap-0"):
                                ui.label("Avg / Ref Price").classes(f"text-[10px] {text_muted}")
                                ui.label(f"₹{fill.avg_price:,.2f} / ₹{fill.ref_price:,.2f}").classes(f"font-mono font-bold text-xs {text_main}")
                            with ui.column().classes("gap-0"):
                                ui.label("Total Traded Value").classes(f"text-[10px] {text_muted}")
                                ui.label(inr(fill.notional)).classes(f"font-mono font-bold text-xs {text_main}")
                            with ui.column().classes("gap-0"):
                                ui.label("Charges & Brokerage").classes(f"text-[10px] {text_muted}")
                                ui.label(inr(charges_val)).classes(f"font-mono font-bold text-xs {text_main}")

                        with ui.grid().classes("grid-cols-2 sm:grid-cols-4 gap-2 mb-3 text-center pt-2 border-t border-[#1E1E1E]"):
                            with ui.column().classes("gap-0"):
                                ui.label("Slippage (₹)").classes(f"text-[10px] {text_muted}")
                                ui.label(inr(fill.slippage_total)).classes("font-mono font-bold text-xs text-rose-400")
                            with ui.column().classes("gap-0"):
                                ui.label("Slippage (bps)").classes(f"text-[10px] {text_muted}")
                                ui.label(f"{fill.slippage_bps:+.2f} bps").classes(f"font-mono font-bold text-xs {text_main}")
                            with ui.column().classes("gap-0"):
                                ui.label("Slippage (%)").classes(f"text-[10px] {text_muted}")
                                ui.label(f"{fill.slippage_pct:+.4f}%").classes(f"font-mono font-bold text-xs {text_main}")
                            with ui.column().classes("gap-0"):
                                ui.label("Price Impact").classes(f"text-[10px] {text_muted}")
                                ui.label(f"{px_impact:+,.2f} ({px_impact_pct:+.2f}%)").classes(f"font-mono font-bold text-xs {text_main}")

                        if fill.remaining > 0 and ord_obj is not None:
                            if ord_obj.otype == "MARKET":
                                msg = f"MARKET IOC rule: {fill.filled:,} filled; {fill.remaining:,} unfilled remainder was cancelled immediately."
                            elif ord_obj.otype == "LIMIT":
                                msg = f"LIMIT rule: {ord_obj.remaining:,} unfilled shares remain pending in the queue."
                            else:
                                msg = f"SL policy: triggered stop-loss executes immediately via closing book and cancels any unfilled remainder."
                            ui.label(msg).classes("text-[11px] text-amber-400 mb-2")

                        with ui.column().classes("w-full gap-1 font-mono text-xs max-h-36 overflow-y-auto"):
                            with ui.row().classes(f"w-full justify-between py-1 border-b border-[#2A2A2A] font-bold text-[10px] {text_muted}"):
                                ui.label("LEVEL FILL PRICE · QTY")
                                ui.label("LEVEL TRADED VALUE")
                            for idx, (px, qty) in enumerate(fill.fills, 1):
                                with ui.row().classes("w-full justify-between py-1 border-b border-[#1E1E1E]"):
                                    ui.label(f"L{idx}: {qty:,} shares @ ₹{px:,.2f}").classes(text_muted)
                                    ui.label(inr(px * qty)).classes(f"font-bold {text_main}")
                    elif lt:
                        ui.label(lt["message"]).classes(f"text-xs {'text-emerald-400' if lt['ok'] else 'text-rose-400'}")
                    else:
                        ui.label("No orders placed in this session yet.").classes(f"text-xs {text_muted}")

                with ui.card().classes(f"p-5 rounded-2xl border shadow-sm {card_bg}"):
                    section_header("Open Orders Queue", "Pending Limit and Stop-Loss orders")
                    open_orders = pf.open_orders()
                    if open_orders:
                        with ui.column().classes("w-full gap-2 max-h-48 overflow-y-auto"):
                            for o in open_orders:
                                with ui.row().classes("w-full justify-between items-center p-2 rounded-lg bg-[#111111] border border-[#222222]"):
                                    with ui.column().classes("gap-0"):
                                        exp_tag = " · Expires EOD" if o.segment == "INTRADAY" else ""
                                        ui.label(f"#{o.id} {o.side} {o.qty} {o.symbol} ({o.otype} · {o.segment}{exp_tag})").classes(f"font-bold text-xs {text_main}")
                                        ui.label(f"Price/Trig: ₹{(o.price or o.trigger or 0):,.2f} · Filled: {o.filled}/{o.qty} · Status: {o.status}").classes(f"text-[10px] {text_muted}")

                                    def cancel_o(oid=o.id):
                                        sim.cancel_order(oid)
                                        state.autosave_if_needed()
                                        ui.notify(f"Order #{oid} cancelled", type="info")
                                        refresh_container()

                                    ui.button("Cancel", on_click=cancel_o, icon="cancel").props("dense outline size=xs color=rose")
                    else:
                        ui.label("No open orders waiting in the market.").classes(f"text-xs {text_muted}")


        def on_day():
            nonlocal book, tick
            book = sim.books[sym]
            tick = book.current_tick
            balances()
            update_estimate()
            depth()
            depth_plot.update_figure(depth_ladder_chart(book, state.is_dark))
            orders()

        return on_day
