"""
engine.py - Historical Market Replay Simulator.

Intraday Session & Expiry Policy (Daily OHLC Replay Limitation Documented):
- Each replay step `self.i` represents one full trading session date `self.today`. Because the
  underlying dataset provides daily OHLCV bars (without intraday minute/tick timestamps),
  the simulator does NOT fabricate intraday clock progression.
- Pending INTRADAY orders (LIMIT and SL) are strictly valid ONLY for the session date in which
  they were placed. When `end_intraday_session()` runs (automatically invoked inside `tick()`
  before advancing to the next trading day, or explicitly called at day-end):
    * All open INTRADAY orders transition idempotently to status `"EXPIRED"`, cancelling any
      unfilled remainder (`cancelled_qty`), recording `expired_date` & `note`, preserving any
      completed partial fills, and releasing all BUY cash & INTRADAY SELL inventory reservations.
    * Pending DELIVERY orders remain open and carry forward normally.
- Already-executed INTRADAY positions: controlled by explicit configurable `auto_square_off_intraday`
  (default `False`, preserving explicit control without fabricating arbitrary 15:15 IST bar prices).
  When `auto_square_off_intraday=True` (or `square_off_intraday()` is called), open INTRADAY
  inventory closes through the current day's closing synthetic book after expiring pending
  intraday orders (never converting INTRADAY into DELIVERY silently).
"""

import json
import tempfile
import math
import os

import numpy as np
import pandas as pd

from models import Portfolio, Order, charges, VALID_SEGMENTS
from orderbook import OrderBook, FillResult

PARTICIPATION = 0.02
VALID_SIDES = ("BUY", "SELL")
VALID_OTYPES = ("MARKET", "LIMIT", "SL")


def default_start_index(dates, train_end):
    after = np.where(dates > pd.Timestamp(train_end))[0]
    if len(after) and after[0] < len(dates) - 30:
        return int(after[0])
    return int(len(dates) * 0.75)


def _is_finite_number(val):
    if isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _validate_whole_qty(qty):
    if isinstance(qty, bool):
        return None
    if isinstance(qty, (int, np.integer)):
        q = int(qty)
        return q if q > 0 else None
    if isinstance(qty, (float, np.floating)):
        f = float(qty)
        if not math.isfinite(f) or f <= 0 or not f.is_integer():
            return None
        return int(f)
    return None


class Simulator:
    def __init__(self, stocks, benchmark=None, start_index=None, cash=1_000_000.0,
                 liquidity=0.05, auto_square_off_intraday=False):
        self.market_key = None
        self.market_cutoff = None
        self.symbols = list(stocks)
        dates = None
        for df in stocks.values():
            dates = df.index if dates is None else dates.intersection(df.index)
        self.dates = dates.sort_values()
        if len(self.dates) < 50:
            raise ValueError("The stocks share fewer than 50 trading days - check the CSV files.")

        self.arr = {}
        for sym, df in stocks.items():
            d = df.reindex(self.dates)
            self.arr[sym] = {"O": d["Open"].values, "H": d["High"].values, "L": d["Low"].values,
                             "C": d["Close"].values, "V": d["Volume"].values,
                             "ADV": d["Volume"].rolling(20, min_periods=1).mean().values}
        self.close_df = pd.DataFrame({s: self.arr[s]["C"] for s in self.symbols},
                                     index=self.dates)

        self.bench = None
        if benchmark is not None and len(benchmark):
            self.bench = benchmark["Close"].reindex(self.dates, method="ffill").values

        self.start_index = int(start_index if start_index is not None else len(self.dates) // 2)
        self.start_index = max(0, min(self.start_index, len(self.dates) - 2))
        self.watchlist = list(self.symbols)
        self.auto_square_off_intraday = bool(auto_square_off_intraday)
        self.reset(cash, liquidity)

    def set_watchlist(self, symbols):
        """Update tracked symbols cleanly (validates universe, removes duplicates, rejects empty)."""
        cleaned = []
        for s in symbols or []:
            sym = str(s)
            if sym in self.books and sym not in cleaned:
                cleaned.append(sym)
        if not cleaned:
            raise ValueError("Watchlist must contain at least one valid stock.")
        self.watchlist = cleaned
        return list(self.watchlist)

    def add_to_watchlist(self, sym):
        """Add one valid loaded symbol to watchlist without duplicates."""
        sym = str(sym)
        if sym not in self.books:
            raise ValueError(f"Unsupported stock '{sym}'. Available universe: {', '.join(self.symbols)}.")
        if sym in self.watchlist:
            return False
        self.watchlist.append(sym)
        return True

    def remove_from_watchlist(self, sym):
        """Remove symbol from watchlist while preventing an empty watchlist."""
        sym = str(sym)
        if sym not in self.watchlist:
            return False
        if len(self.watchlist) <= 1:
            raise ValueError("Watchlist cannot be empty (at least one stock must remain).")
        self.watchlist.remove(sym)
        return True

    # ---------- (re)starting ----------
    def reset(self, cash=None, liquidity=None, start_index=None):
        if cash is not None:
            self.start_cash = float(cash)
        if liquidity is not None:
            self.liquidity = float(liquidity)
        if start_index is not None:
            self.start_index = max(0, min(int(start_index), len(self.dates) - 2))
        self.i = self.start_index
        self.portfolio = Portfolio(self.start_cash)
        self.alerts = []
        self.event_log = []
        self.new_events = []
        self.history = []
        self.books = {s: OrderBook(s, self.liquidity) for s in self.symbols}
        self._daily_vol_cap = {}
        self._daily_vol_used = {}
        self._daily_vol_reserved_exit = {}
        self._intraday_session_closed_index = None
        self._start_day()
        self.record_value()

    # ---------- clock & shared daily participation budget ----------
    @property
    def today(self):
        return self.dates[self.i]

    @property
    def at_end(self):
        return self.i >= len(self.dates) - 1

    def daily_participation_cap(self, sym):
        return int(self._daily_vol_cap.get(sym, 0))

    def remaining_daily_budget(self, sym):
        """Unconsumed physical participation allowance, including protected exit capacity."""
        cap = self._daily_vol_cap.get(sym, 0)
        used = self._daily_vol_used.get(sym, 0)
        return max(0, cap - used)

    def remaining_unreserved_daily_budget(self, sym):
        """Capacity available to executions other than reserved INTRADAY exits."""
        return max(0, self.remaining_daily_budget(sym) - self._daily_vol_reserved_exit.get(sym, 0))

    def _execution_budget(self, sym, side, segment="DELIVERY"):
        """Return the executable quantity allowed for this order without stealing exit capacity.

        INTRADAY BUYs reserve one share of future SELL capacity for every share opened, so a
        round trip consumes at most the shared daily participation cap. INTRADAY SELLs may use
        their protected exit reserve. DELIVERY orders and other non-exit executions may use only
        the unreserved portion of the cap.
        """
        remaining = self.remaining_daily_budget(sym)
        reserved_exit = self._daily_vol_reserved_exit.get(sym, 0)
        seg = str(segment).upper()
        if side == "SELL" and seg == "INTRADAY":
            return remaining
        free = max(0, remaining - reserved_exit)
        if side == "BUY" and seg == "INTRADAY":
            return free // 2
        return free

    def _consume_daily_budget(self, sym, qty, side=None, segment="DELIVERY"):
        qty = int(max(0, qty))
        if qty <= 0:
            return
        self._daily_vol_used[sym] = self._daily_vol_used.get(sym, 0) + qty
        seg = str(segment).upper()
        if seg == "INTRADAY":
            reserved = self._daily_vol_reserved_exit.get(sym, 0)
            if side == "BUY":
                self._daily_vol_reserved_exit[sym] = reserved + qty
            elif side == "SELL":
                self._daily_vol_reserved_exit[sym] = max(0, reserved - qty)

    def _init_daily_budgets(self):
        for s in self.symbols:
            v = float(self.arr[s]["V"][self.i])
            liq = self.books[s].liquidity
            if not math.isfinite(v) or v <= 0 or liq <= 0:
                cap = 0
            else:
                cap = int(PARTICIPATION * v * liq)
            self._daily_vol_cap[s] = max(0, cap)
            self._daily_vol_used[s] = 0
            # Protect participation capacity for closing any INTRADAY inventory already
            # carried into this session. A position larger than today's cap can only be
            # partially closed; the remainder stays explicitly open for a later session.
            held_intraday = self.portfolio.quantity(s, segment="INTRADAY")
            self._daily_vol_reserved_exit[s] = min(max(0, held_intraday), max(0, cap))

    def _start_day(self):
        cur_date = self.today.date()
        for s in self.symbols:
            a = self.arr[s]
            self.books[s].set_day(a["C"][self.i], a["ADV"][self.i], date=cur_date)
        self._init_daily_budgets()

    def end_intraday_session(self):
        """
        Idempotently close the current intraday session:
        1. Expire every open INTRADAY pending order (LIMIT and SL), cancelling unfilled shares,
           releasing BUY cash & INTRADAY SELL reservations, preserving partial fills.
        2. Optionally auto-square-off open INTRADAY positions if `auto_square_off_intraday=True`.
        Returns expired order IDs, square-off results, and any intraday quantity left open.
        """
        session_date = str(self.today.date())
        if self._intraday_session_closed_index == self.i:
            return {"expired_orders": [], "squared_off": [], "unclosed_positions": self._open_intraday_quantities()}

        # Mark before running close operations so repeated calls are idempotent. The internal
        # square-off path is explicitly allowed to submit its closing MARKET orders.
        self._intraday_session_closed_index = self.i
        expired = []
        for o in list(self.portfolio.open_orders(segment="INTRADAY")):
            unfilled = o.remaining
            o.status = "EXPIRED"
            o.expired_date = session_date
            o.reserved_cash = 0.0
            o.note = (
                f"Expired at {session_date} intraday session end: "
                f"{o.filled} filled, {unfilled} unfilled cancelled."
            )
            self._event(
                f"Intraday order #{o.id} ({o.side} {o.symbol} {o.otype}) expired at {session_date} "
                f"session close ({unfilled} unfilled shares cancelled)."
            )
            expired.append(o.id)

        squared_off = []
        if self.auto_square_off_intraday:
            squared_off = self.square_off_intraday()

        unclosed = self._open_intraday_quantities()
        if unclosed:
            summary = ", ".join(f"{sym}: {qty}" for sym, qty in sorted(unclosed.items()))
            self._event(f"Intraday session ended with positions still open ({summary}); no full square-off was recorded.")

        return {"expired_orders": expired, "squared_off": squared_off, "unclosed_positions": unclosed}

    def _open_intraday_quantities(self):
        return {sym: self.portfolio.quantity(sym, segment="INTRADAY")
                for sym in self.symbols
                if self.portfolio.quantity(sym, segment="INTRADAY") > 0}

    def square_off_intraday(self):
        """
        Explicitly close all open INTRADAY holdings at current session prices/participation budget
        using INTRADAY SELL orders (never borrows or touches DELIVERY holdings).
        Note: First expires any open INTRADAY pending orders so SELL locks do not block closure.
        """
        session_date = str(self.today.date())
        for o in list(self.portfolio.open_orders(segment="INTRADAY")):
            unfilled = o.remaining
            o.status = "EXPIRED"
            o.expired_date = session_date
            o.reserved_cash = 0.0
            o.note = f"Cancelled during intraday square-off on {session_date} ({unfilled} unfilled)."
            self._event(f"Intraday order #{o.id} cancelled prior to EOD square-off.")

        results = []
        for sym in list(self.portfolio.holdings):
            qty = self.portfolio.available_quantity(sym, segment="INTRADAY")
            if qty > 0:
                res = self.place_order(sym, "SELL", qty, "MARKET", segment="INTRADAY",
                                       _allow_closed_session=True)
                if res.get("order") is not None:
                    res["order"].note = (res["order"].note + " [Intraday Square-Off]").strip()
                remaining = self.portfolio.quantity(sym, segment="INTRADAY")
                if remaining > 0:
                    self._event(
                        f"Intraday square-off incomplete for {sym}: {qty - remaining} closed, "
                        f"{remaining} shares remain open because available execution capacity/depth was insufficient."
                    )
                results.append(res)
        return results

    def tick(self):
        """
        Close the current intraday session (including the final historical session when an
        advance is attempted), then advance to the next trading day when one exists.
        """
        if self.at_end:
            self.end_intraday_session()
            return False
        self.end_intraday_session()
        self.i += 1
        self._start_day()
        self._process_pending()
        self._check_alerts()
        self.record_value()
        return True

    def tick_many(self, n):
        done = 0
        for _ in range(int(n)):
            if not self.tick():
                break
            done += 1
        return done

    def jump_to(self, date):
        target = int(self.dates.searchsorted(pd.Timestamp(date)))
        target = min(target, len(self.dates) - 1)
        if target <= self.i:
            return False
        while self.i < target:
            self.tick()
        return True

    def jump_to_date(self, date, confirm_reset=False):
        """
        Safely jump replay clock to `date` using actual dates in `self.dates`.
        - Rejects dates outside `[self.dates[0], self.dates[-1]]`.
        - Forward jumps execute intermediate `tick()` calls so limits, SLs, expiry, and alerts run cleanly.
        - Backward jumps require `confirm_reset=True` rather than silently discarding simulated state.
        """
        ts = pd.Timestamp(date).normalize()
        min_d, max_d = self.dates[0], self.dates[-1]
        if ts < min_d or ts > max_d:
            return {
                "ok": False,
                "action": "rejected",
                "message": f"Date {ts.date()} is outside loaded dataset range ({min_d.date()} to {max_d.date()}).",
                "target_date": None,
            }
        target = min(int(self.dates.searchsorted(ts)), len(self.dates) - 1)
        resolved = str(self.dates[target].date())
        if target == self.i:
            return {
                "ok": True,
                "action": "unchanged",
                "message": f"Replay is already at {resolved}.",
                "target_date": resolved,
            }
        if target < self.i:
            if not confirm_reset:
                return {
                    "ok": False,
                    "action": "needs_confirm",
                    "message": (
                        f"Jumping backward from {self.today.date()} to {resolved} resets your "
                        f"simulated account and clears subsequent replay history."
                    ),
                    "target_date": resolved,
                }
            self.reset(start_index=min(target, len(self.dates) - 2))
            if target == len(self.dates) - 1:
                self.tick()
            return {
                "ok": True,
                "action": "reset_jumped",
                "message": f"Account reset cleanly to {self.today.date()}.",
                "target_date": str(self.today.date()),
            }
        while self.i < target:
            if not self.tick():
                break
        return {
            "ok": True,
            "action": "advanced",
            "message": f"Replayed forward to {self.today.date()}.",
            "target_date": str(self.today.date()),
        }

    # ---------- prices ----------
    def ltp(self, sym):
        return self.books[sym].ltp

    def prices(self):
        return {s: self.books[s].ltp for s in self.symbols}

    def prev_close(self, sym):
        c = self.arr[sym]["C"]
        return float(c[self.i - 1]) if self.i > 0 else float(c[self.i])

    def change_pct(self, sym):
        pc = self.prev_close(sym)
        return (self.ltp(sym) / pc - 1) * 100 if pc else 0.0

    def history_frame(self, sym):
        a = self.arr[sym]
        n = self.i + 1
        return pd.DataFrame({"Open": a["O"][:n], "High": a["H"][:n], "Low": a["L"][:n],
                             "Close": a["C"][:n], "Volume": a["V"][:n]}, index=self.dates[:n])

    def market_table(self):
        rows = []
        for s in self.symbols:
            a = self.arr[s]
            rows.append({"Stock": s, "LTP": round(self.ltp(s), 2),
                         "Change": round(self.ltp(s) - self.prev_close(s), 2),
                         "Change %": round(self.change_pct(s), 2),
                         "Day high": round(float(a["H"][self.i]), 2),
                         "Day low": round(float(a["L"][self.i]), 2),
                         "Volume": int(a["V"][self.i]),
                         "Avg volume (20d)": int(a["ADV"][self.i])})
        return pd.DataFrame(rows)

    # ---------- events ----------
    def _event(self, text):
        line = f"{self.today.date()}: {text}"
        self.event_log.append(line)
        self.new_events.append(text)

    def consume_notifications(self):
        """Return pending unread notification messages once and clear the queue."""
        events = list(self.new_events)
        self.new_events = []
        return events

    # ---------- history / risk ----------
    def total_value(self):
        return self.portfolio.total_value(self.prices())

    def record_value(self):
        bench_value = None
        if self.bench is not None:
            b0 = self.bench[self.start_index]
            bi = self.bench[self.i]
            if np.isfinite(b0) and b0 > 0 and np.isfinite(bi):
                bench_value = float(self.start_cash * bi / b0)
        self.history.append({"date": str(self.today.date()), "value": float(self.total_value()),
                             "benchmark": bench_value})

    def history_df(self):
        df = pd.DataFrame(self.history)
        if len(df):
            df["date"] = pd.to_datetime(df["date"])
        return df

    def risk_stats(self):
        df = self.history_df()
        out = {"total_return_pct": (df["value"].iloc[-1] / self.start_cash - 1) * 100}
        if len(df) > 2:
            r = df["value"].pct_change().dropna()
            out["volatility_pct"] = float(r.std() * np.sqrt(252) * 100)
            peak = df["value"].cummax()
            out["max_drawdown_pct"] = float(((df["value"] / peak) - 1).min() * 100)
        else:
            out["volatility_pct"] = 0.0
            out["max_drawdown_pct"] = 0.0
        return out

    # ---------- alerts ----------
    def add_alert(self, sym, direction, price):
        """
        Create a one-shot price-crossing alert.
        Daily OHLC bar rule: ABOVE alerts require threshold > current LTP and trigger on subsequent
        sessions when prior close < threshold and session High >= threshold; BELOW alerts require
        threshold < current LTP and trigger when prior close > threshold and session Low <= threshold.
        """
        if sym not in self.books:
            raise ValueError(f"Unknown stock symbol '{sym}'.")
        if direction not in ("above", "below"):
            raise ValueError("Alert direction must be 'above' or 'below'.")
        if not _is_finite_number(price) or float(price) <= 0:
            raise ValueError("Alert price must be positive and finite.")
        thresh = float(price)
        cur_ltp = self.ltp(sym)
        if direction == "above" and thresh <= cur_ltp:
            raise ValueError(
                f"ABOVE alert threshold (Rs {thresh:,.2f}) must be above current price (Rs {cur_ltp:,.2f})."
            )
        if direction == "below" and thresh >= cur_ltp:
            raise ValueError(
                f"BELOW alert threshold (Rs {thresh:,.2f}) must be below current price (Rs {cur_ltp:,.2f})."
            )
        self.alerts.append({
            "symbol": sym,
            "direction": direction,
            "price": thresh,
            "triggered": False,
            "triggered_date": None,
            "created_date": str(self.today.date()),
            "created_ltp": cur_ltp,
        })

    def remove_alert(self, index):
        if 0 <= index < len(self.alerts):
            self.alerts.pop(index)

    def _check_alerts(self):
        if self.i <= 0:
            return
        for a in self.alerts:
            if a["triggered"]:
                continue
            sym = a["symbol"]
            arr = self.arr[sym]
            prev_c = float(arr["C"][self.i - 1])
            day_h = float(arr["H"][self.i])
            day_l = float(arr["L"][self.i])
            day_c = float(arr["C"][self.i])
            thresh = float(a["price"])

            crossed_above = (a["direction"] == "above" and prev_c < thresh and day_h >= thresh)
            crossed_below = (a["direction"] == "below" and prev_c > thresh and day_l <= thresh)
            if crossed_above or crossed_below:
                a["triggered"] = True
                a["triggered_date"] = str(self.today.date())
                touch_px = day_h if crossed_above else day_l
                bound_lbl = "High" if crossed_above else "Low"
                self._event(
                    f"ALERT: {sym} crossed {a['direction']} Rs {thresh:,.2f} "
                    f"({bound_lbl} Rs {touch_px:,.2f}, Close Rs {day_c:,.2f}, Prev Close Rs {prev_c:,.2f})"
                )

    # ---------- estimating and placing orders ----------
    def estimate(self, sym, side, qty, otype="MARKET", limit=None, segment="DELIVERY"):
        q = int(qty)
        seg = str(segment).upper()
        if seg not in VALID_SEGMENTS:
            seg = "DELIVERY"
        book = self.books[sym]
        budget = self._execution_budget(sym, side, seg)
        if budget <= 0 or q <= 0:
            empty = FillResult(side, max(0, q), [], book.ltp, book.best_bid(), book.best_ask())
            return empty, 0.0
        allowed = min(q, budget)
        est = book.estimate(side, allowed, limit=limit if otype == "LIMIT" else None)
        res = FillResult(side, q, est.fills, est.ref_price, est.best_bid, est.best_ask,
                         est.mid_price, est.spread)
        fee = charges(side, res.notional, segment=seg, trade_date=self.today.date())["total"] if res.filled else 0.0
        return res, fee

    def _cash_needed(self, sym, qty, otype, price, segment="DELIVERY"):
        tdate = self.today.date()
        seg = str(segment).upper()
        if otype == "LIMIT":
            value = float(price) * int(qty)
            return value + charges("BUY", value, segment=seg, trade_date=tdate)["total"]
        allowed = min(int(qty), self._execution_budget(sym, "BUY", seg))
        if allowed <= 0:
            return 0.0
        res = self.books[sym].estimate("BUY", allowed)
        if res.filled == 0:
            return 0.0
        return res.notional + charges("BUY", res.notional, segment=seg, trade_date=tdate)["total"]

    def place_order(self, sym, side, qty, otype="MARKET", price=None, trigger=None, segment="DELIVERY",
                    _allow_closed_session=False):
        def reject(msg):
            return {"ok": False, "message": msg, "order": None, "fill": None}

        if sym not in self.books:
            return reject("Unknown stock symbol.")
        if self._intraday_session_closed_index == self.i and not _allow_closed_session:
            return reject("The current historical trading session has already been closed.")
        if side not in VALID_SIDES:
            return reject(f"Invalid side '{side}'. Must be BUY or SELL.")
        if otype not in VALID_OTYPES:
            return reject(f"Invalid order type '{otype}'. Must be MARKET, LIMIT, or SL.")
        if segment is None or isinstance(segment, bool) or str(segment).upper() not in VALID_SEGMENTS:
            return reject(f"Invalid segment '{segment}'. Supported: DELIVERY, INTRADAY.")
        seg = str(segment).upper()

        clean_qty = _validate_whole_qty(qty)
        if clean_qty is None:
            return reject("Quantity must be a positive whole number of shares.")
        qty = clean_qty

        book = self.books[sym]
        ltp = book.ltp
        tick = book.current_tick
        pf = self.portfolio

        if otype == "LIMIT":
            if not _is_finite_number(price) or float(price) <= 0:
                return reject("Limit price must be a positive finite number.")
            price = float(price)
            if not book.is_valid_price(price):
                return reject(f"Limit price Rs {price:.2f} must align with tick size Rs {tick:.2f}.")

        if otype == "SL":
            if side != "SELL":
                return reject("Stop-loss orders are sell-only (they protect shares you own).")
            if not _is_finite_number(trigger) or float(trigger) <= 0:
                return reject("Trigger price must be a positive finite number.")
            trigger = float(trigger)
            if not book.is_valid_price(trigger):
                return reject(f"Trigger price Rs {trigger:.2f} must align with tick size Rs {tick:.2f}.")
            if trigger >= ltp:
                return reject(f"Trigger must be below current LTP (Rs {ltp:.2f}).")

        if side == "SELL":
            avail_seg = pf.available_quantity(sym, segment=seg)
            other_seg = "INTRADAY" if seg == "DELIVERY" else "DELIVERY"
            held_other = pf.quantity(sym, segment=other_seg)
            if avail_seg < qty:
                hint = (f" ({held_other} {other_seg} shares held separately cannot be sold as {seg}.)"
                        if held_other > 0 else "")
                return reject(f"Insufficient {seg} shares: {avail_seg} {sym} available in {seg}{hint}")
        else:
            avail_cash = pf.available_cash()
            need = self._cash_needed(sym, qty, otype, price, segment=seg)
            if avail_cash + 1e-9 < need:
                return reject(f"Not enough available cash: need Rs {need:,.2f}, "
                              f"available Rs {avail_cash:,.2f} "
                              f"(total Rs {pf.cash:,.2f}, reserved Rs {pf.reserved_cash():,.2f}).")

        order = Order(pf.new_order_id(), sym, side, otype, qty, self.today.date(),
                      price, trigger, segment=seg)
        if side == "BUY" and otype == "LIMIT":
            order.reserved_cash = need
        pf.orders.append(order)

        tx_before = len(pf.transactions)
        fill = None
        if otype == "MARKET":
            fill = self._execute_on_book(order)
            if order.status != "REJECTED":
                if order.filled == 0:
                    order.status = "CANCELLED"
                    order.note = "Immediate-or-cancel: cancelled (no available liquidity or daily participation budget exhausted)."
                    self._event(f"Market order #{order.id} ({seg}) cancelled (no executable depth/budget).")
                    return {"ok": False, "message": order.note, "order": order, "fill": fill, "charges": 0.0}
                if order.remaining > 0:
                    cancelled = order.remaining
                    order.status = "PARTIAL_CANCELLED"
                    order.note = f"Immediate-or-cancel: {order.filled} filled, {cancelled} unfilled remainder cancelled."
                    self._event(f"Market order #{order.id} ({seg}): {order.filled} filled, {cancelled} cancelled (IOC).")
        elif otype == "LIMIT":
            marketable = (side == "BUY" and price >= book.best_ask()) or \
                         (side == "SELL" and price <= book.best_bid())
            if marketable:
                fill = self._execute_on_book(order, limit=price)

        fill_charges = round(sum(float(tx.get("charges", 0.0)) for tx in pf.transactions[tx_before:]), 2)
        if order.status == "REJECTED":
            order.reserved_cash = 0.0
            return {"ok": False, "message": order.note, "order": order, "fill": fill, "charges": 0.0}
        return {"ok": True, "message": self._summary(order, fill), "order": order, "fill": fill, "charges": fill_charges}

    def _summary(self, order, fill):
        if fill is not None and fill.filled:
            text = (f"{order.side} {fill.filled} {order.symbol} [{order.segment}] executed at an average of "
                    f"Rs {fill.avg_price:,.2f}")
            if order.status == "PARTIAL_CANCELLED":
                text += f" ({order.cancelled_qty} unfilled shares cancelled)"
            elif order.remaining:
                text += f" ({order.remaining} shares pending{' · expires EOD' if order.segment == 'INTRADAY' else ''})"
            return text + "."
        if order.otype == "SL":
            exp = " (intraday session only)" if order.segment == "INTRADAY" else ""
            return f"Stop-loss placed [{order.segment}]: sells {order.qty} {order.symbol} if price falls to Rs {order.trigger:.2f}{exp}."
        if order.otype == "LIMIT":
            exp = " (expires EOD if unfilled)" if order.segment == "INTRADAY" else ""
            return f"Limit order placed [{order.segment}]: {order.side} {order.qty} {order.symbol} at Rs {order.price:.2f}{exp}."
        return "Market order cancelled: no liquidity available."

    def _execute_on_book(self, order, limit=None):
        book = self.books[order.symbol]
        req_rem = order.remaining
        allowed = min(req_rem, self._execution_budget(order.symbol, order.side, order.segment))
        if allowed <= 0:
            return FillResult(order.side, req_rem, [], book.ltp, book.best_bid(), book.best_ask())

        est_raw = book.estimate(order.side, allowed, limit=limit)
        est = FillResult(order.side, req_rem, est_raw.fills, est_raw.ref_price,
                         est_raw.best_bid, est_raw.best_ask, est_raw.mid_price, est_raw.spread)
        if est.filled == 0:
            return est

        tdate = self.today.date()
        if order.side == "BUY":
            inc_fee = charges("BUY", est.notional,
                              prev_value=order.value_filled,
                              prev_brokerage=order.brokerage_charged,
                              segment=order.segment,
                              trade_date=tdate)["total"]
            usable_cash = self.portfolio.available_cash() + order.reserved_cash
            if usable_cash + 1e-9 < est.notional + inc_fee:
                order.status = "REJECTED"
                order.reserved_cash = 0.0
                order.note = "Rejected: insufficient available cash for execution."
                self._event(f"Order #{order.id} rejected (insufficient available cash).")
                return est
        else:
            avail_seg = self.portfolio.quantity(order.symbol, segment=order.segment) - (
                self.portfolio.locked_quantity(order.symbol, segment=order.segment) - req_rem)
            if avail_seg < est.filled:
                order.status = "REJECTED"
                order.note = f"Rejected: insufficient {order.segment} shares available."
                self._event(f"Order #{order.id} rejected (insufficient {order.segment} shares).")
                return est

        raw_res = book.execute(order.side, allowed, limit=limit)
        res = FillResult(order.side, req_rem, raw_res.fills, raw_res.ref_price,
                         raw_res.best_bid, raw_res.best_ask, raw_res.mid_price, raw_res.spread)
        if res.filled > 0:
            self._consume_daily_budget(order.symbol, res.filled, order.side, order.segment)
            self.portfolio.apply_fill(order, res.fills, tdate, res.slippage_total)
        return res

    def cancel_order(self, order_id):
        for o in self.portfolio.orders:
            if o.id == int(order_id) and o.is_open:
                o.status = "CANCELLED"
                o.reserved_cash = 0.0
                return True
        return False

    # ---------- pending orders ----------
    def _fill_resting(self, order, price, qty):
        qty = min(int(qty), self._execution_budget(order.symbol, order.side, order.segment))
        if qty <= 0:
            return
        tdate = self.today.date()
        if order.side == "BUY":
            usable_cash = self.portfolio.available_cash() + order.reserved_cash
            while qty > 0:
                val = price * qty
                inc_fee = charges("BUY", val,
                                  prev_value=order.value_filled,
                                  prev_brokerage=order.brokerage_charged,
                                  segment=order.segment,
                                  trade_date=tdate)["total"]
                if val + inc_fee <= usable_cash + 1e-9:
                    break
                qty -= 1
            if qty <= 0:
                order.status = "REJECTED"
                order.reserved_cash = 0.0
                order.note = "Rejected: insufficient available cash when limit price was reached."
                self._event(f"Order #{order.id} rejected (insufficient cash).")
                return
        else:
            max_sell = self.portfolio.quantity(order.symbol, segment=order.segment) - (
                self.portfolio.locked_quantity(order.symbol, segment=order.segment) - order.remaining)
            qty = min(qty, max(0, max_sell))
            if qty <= 0:
                order.status = "REJECTED"
                order.note = f"Rejected: {order.segment} shares no longer available to sell."
                self._event(f"Order #{order.id} rejected (insufficient {order.segment} shares).")
                return

        self._consume_daily_budget(order.symbol, qty, order.side, order.segment)
        self.portfolio.apply_fill(order, [(price, qty)], tdate, 0.0)
        self._event(f"Limit order #{order.id} [{order.segment}]: {order.side} {qty} {order.symbol} at Rs {price:.2f}")

    def _process_pending(self):
        pf = self.portfolio
        cur_date_str = str(self.today.date())
        pending = sorted(pf.open_orders(), key=lambda ord_obj: ord_obj.id)
        for order in pending:
            # Defense-in-depth: expired/stale INTRADAY orders from earlier days cannot fill
            if order.segment == "INTRADAY" and order.date < cur_date_str:
                unfilled = order.remaining
                order.status = "EXPIRED"
                order.expired_date = order.expired_date or order.date
                order.reserved_cash = 0.0
                order.note = f"Expired: intraday order from {order.date} ineligible on {cur_date_str} ({unfilled} cancelled)."
                continue

            sym = order.symbol
            a = self.arr[sym]
            o, h, l = float(a["O"][self.i]), float(a["H"][self.i]), float(a["L"][self.i])
            v = float(a["V"][self.i])
            book = self.books[sym]

            if order.otype == "MARKET":
                order.status = "PARTIAL_CANCELLED" if order.filled > 0 else "CANCELLED"
                order.reserved_cash = 0.0
                continue

            if order.otype == "LIMIT":
                rem_budget = self._execution_budget(sym, order.side, order.segment)
                if v <= 0 or not math.isfinite(v) or rem_budget <= 0:
                    continue
                if order.side == "BUY" and l <= order.price:
                    px = min(order.price, o)
                elif order.side == "SELL" and h >= order.price:
                    px = max(order.price, o)
                else:
                    continue
                self._fill_resting(order, px, min(order.remaining, rem_budget))

            elif order.otype == "SL":
                if not order.triggered:
                    if l <= order.trigger:
                        order.triggered = True
                        rem_budget = self._execution_budget(sym, order.side, order.segment)
                        if v <= 0 or not math.isfinite(v) or rem_budget <= 0:
                            order.status = "CANCELLED"
                            order.note = "Stop-loss triggered with zero available volume/participation allowance."
                            self._event(f"Stop-loss #{order.id} triggered with zero budget (cancelled).")
                            continue
                        anchor = min(order.trigger, o)
                        tmp = OrderBook(sym, book.liquidity, tick=book.fixed_tick)
                        tmp.set_day(anchor, a["ADV"][self.i], date=self.today.date())
                        max_sell = min(order.remaining, pf.quantity(sym, segment=order.segment), rem_budget)
                        res = tmp.execute("SELL", max_sell)
                        if res.filled:
                            self._consume_daily_budget(sym, res.filled, order.side, order.segment)
                            pf.apply_fill(order, res.fills, self.today.date(), res.slippage_total)
                        if order.remaining > 0:
                            order.status = "PARTIAL_CANCELLED" if order.filled > 0 else "CANCELLED"
                            order.note = "Stop-loss triggered (unfilled remainder cancelled)."
                        else:
                            order.note = "Stop-loss triggered"
                        self._event(f"Stop-loss #{order.id} [{order.segment}] triggered: sold {res.filled} {sym} "
                                    f"at an average of Rs {res.avg_price:.2f}")
                else:
                    order.status = "PARTIAL_CANCELLED" if order.filled > 0 else "CANCELLED"

    # ---------- saving / loading ----------
    def save(self, path):
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        state = {"market_key": self.market_key, "market_cutoff": self.market_cutoff,
                 "version": 4, "date": str(self.today.date()), "liquidity": self.liquidity,
                 "start_index": self.start_index, "start_cash": self.start_cash,
                 "auto_square_off_intraday": self.auto_square_off_intraday,
                 "watchlist": list(self.watchlist),
                 "portfolio": self.portfolio.to_dict(), "alerts": self.alerts,
                 "history": self.history, "event_log": self.event_log[-200:],
                 "daily_vol_used": self._daily_vol_used,
                 "daily_vol_reserved_exit": self._daily_vol_reserved_exit,
                 "intraday_session_closed": self._intraday_session_closed_index == self.i}
        tmp = tempfile.NamedTemporaryFile(mode="w", dir=parent or ".", delete=False)
        try:
            with tmp:
                json.dump(state, tmp, indent=1)
            os.replace(tmp.name, path)
        finally:
            if os.path.exists(tmp.name):
                os.unlink(tmp.name)

    def load(self, path):
        with open(path) as f:
            s = json.load(f)
        if not isinstance(s, dict) or "portfolio" not in s or "date" not in s:
            raise ValueError("Invalid saved session payload.")
        liq = float(s["liquidity"])
        scash = float(s["start_cash"])
        sidx = min(int(s["start_index"]), len(self.dates) - 2)
        new_i = int(min(self.dates.searchsorted(pd.Timestamp(s["date"])), len(self.dates) - 1))
        new_pf = Portfolio.from_dict(s["portfolio"])
        cur_date_str = str(self.dates[new_i].date())
        for o in new_pf.orders:
            if o.otype == "MARKET" and o.is_open:
                o.status = "PARTIAL_CANCELLED" if o.filled > 0 else "CANCELLED"
                o.reserved_cash = 0.0
            elif o.segment == "INTRADAY" and o.is_open and o.date < cur_date_str:
                o.status = "EXPIRED"
                o.expired_date = o.expired_date or o.date
                o.reserved_cash = 0.0
        new_alerts = list(s["alerts"])
        new_hist = list(s["history"])
        new_log = list(s.get("event_log", []))
        saved_used = s.get("daily_vol_used", {})

        self.liquidity = liq
        self.start_cash = scash
        self.start_index = sidx
        self.auto_square_off_intraday = bool(s.get("auto_square_off_intraday", False))
        raw_wl = s.get("watchlist")
        if isinstance(raw_wl, list):
            clean_wl = []
            for sym in raw_wl:
                if sym in self.symbols and sym not in clean_wl:
                    clean_wl.append(sym)
            self.watchlist = clean_wl or list(self.symbols)
        else:
            self.watchlist = list(self.symbols)
        self.i = new_i
        self.portfolio = new_pf
        self.books = {sym: OrderBook(sym, self.liquidity) for sym in self.symbols}
        self._start_day()
        for sym in self.symbols:
            if sym in saved_used:
                self._daily_vol_used[sym] = min(
                    self._daily_vol_cap.get(sym, 0),
                    max(0, int(saved_used[sym]))
                )
        saved_exit_reserve = s.get("daily_vol_reserved_exit")
        for sym in self.symbols:
            if isinstance(saved_exit_reserve, dict) and sym in saved_exit_reserve:
                reserve = max(0, int(saved_exit_reserve[sym]))
            else:
                # Best-effort migration for pre-reservation saves: protect as much existing
                # intraday inventory as the unconsumed daily budget can support.
                reserve = min(
                    self.portfolio.quantity(sym, segment="INTRADAY"),
                    max(0, self._daily_vol_cap.get(sym, 0) - self._daily_vol_used.get(sym, 0)),
                )
            max_reserve = max(0, self._daily_vol_cap.get(sym, 0) - self._daily_vol_used.get(sym, 0))
            self._daily_vol_reserved_exit[sym] = min(reserve, max_reserve)
        self._intraday_session_closed_index = self.i if s.get("intraday_session_closed", False) else None
        self.alerts = new_alerts
        self.history = new_hist
        self.event_log = new_log
        self.new_events = []
