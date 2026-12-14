"""
models.py - Portfolio accounting, segment-segregated positions (DELIVERY vs INTRADAY),
segment-specific reservations, cumulative brokerage caps, and NSE equity charges.
"""

from decimal import Decimal, ROUND_HALF_UP
import pandas as pd

# ---------- Brokerage (Configurable Simulator Assumption) ----------
BROKERAGE_FLAT = 20.0
BROKERAGE_PCT = 0.0003

# ---------- Statutory / Exchange Rates & Effective Dates ----------
STT_DELIVERY_PCT = 0.001         # 0.1% BUY and SELL
STT_INTRADAY_PCT = 0.00025       # 0.025% SELL only
STT_PCT = STT_DELIVERY_PCT

EXCHANGE_EFFECTIVE_DATE = pd.Timestamp("2026-03-01")
EXCHANGE_PCT = 306.99 / 1e7      # Rs 306.99 per crore effective 2026-03-01 (NSE/FA/73061)
IPFT_PCT = 0.01 / 1e7            # Rs 0.01 per crore effective 2026-03-01 (NSE/FA/73061)
PRE_2026_EXCHANGE_PCT = 297.0 / 1e7
PRE_2026_IPFT_PCT = 10.0 / 1e7

SEBI_PCT = 10.0 / 1e7            # Rs 10 per crore (0.0001%)

STAMP_EFFECTIVE_DATE = pd.Timestamp("2020-07-01")
STAMP_DELIVERY_PCT = 0.00015     # 0.015% BUY only effective >= 2020-07-01
STAMP_INTRADAY_PCT = 0.00003     # 0.003% BUY only effective >= 2020-07-01
STAMP_PCT = STAMP_DELIVERY_PCT
GST_PCT = 0.18                   # 18% GST on brokerage, exchange tx, IPFT & SEBI fees

VALID_SEGMENTS = ("DELIVERY", "INTRADAY")

ROUNDING_CONVENTION = (
    "Per-fill HALF_UP rounding to paise (Rs 0.01) across all charge components including STT. "
    "Differs from end-of-day broker contract notes where statutory STT under Rule 4 (STT Rules, 2004) "
    "is aggregated per scrip and rounded to the nearest rupee."
)

CHARGE_ASSUMPTIONS = {
    "brokerage": "Simulator assumption: min(Rs 20, 0.03% of order turnover), capped cumulatively per order.",
    "exchange_and_ipft_post_2026_03_01": "Published NSE Circular FA/73061: Exchange Rs 306.99/cr + IPFT Rs 0.01/cr.",
    "exchange_and_ipft_pre_2026_03_01": "Oct 2024 NSE true-to-label reference: Exchange Rs 297/cr + IPFT Rs 10/cr.",
    "stamp_duty_post_2020_07_01": "Centralized Indian Stamp Act rates (effective 2020-07-01): Delivery 0.015% BUY, Intraday 0.003% BUY.",
    "stamp_duty_pre_2020_07_01": "Pre-July 2020 stamp duty varied by state tariff/exemptions; omitted (Rs 0.00) unless overridden.",
    "stt": "Published rate: Delivery 0.1% Buy & Sell; Intraday 0.025% Sell only.",
    "sebi": "Published rate: Rs 10 per crore (0.0001%).",
    "gst": "Published 18% GST on (Brokerage + Exchange Tx + IPFT + SEBI Fee).",
    "rounding": ROUNDING_CONVENTION,
}


def round_paise(amount):
    """Consistent HALF_UP rounding to Indian paise (2 decimal places)."""
    return float(Decimal(f"{float(amount):.10f}").quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def effective_exchange_rates(trade_date=None):
    if trade_date is None or pd.Timestamp(trade_date) >= EXCHANGE_EFFECTIVE_DATE:
        return EXCHANGE_PCT, IPFT_PCT
    return PRE_2026_EXCHANGE_PCT, PRE_2026_IPFT_PCT


def effective_stamp_rate(side, segment="DELIVERY", trade_date=None, override_rate=None):
    if side != "BUY":
        return 0.0
    if override_rate is not None:
        return float(override_rate)
    if trade_date is not None and pd.Timestamp(trade_date) < STAMP_EFFECTIVE_DATE:
        return 0.0
    return STAMP_DELIVERY_PCT if str(segment).upper() == "DELIVERY" else STAMP_INTRADAY_PCT


def charges(side, value, prev_value=0.0, prev_brokerage=0.0, segment="DELIVERY",
            trade_date=None, brokerage_flat=None, brokerage_pct=None, stt_pct=None,
            exchange_pct=None, ipft_pct=None, sebi_pct=None, stamp_pct=None, gst_pct=None):
    """Calculate itemized Indian equity charges (rounded per fill to paise)."""
    if side not in ("BUY", "SELL"):
        raise ValueError(f"Unsupported trade side '{side}'.")
    seg = str(segment).upper()
    if seg not in VALID_SEGMENTS:
        raise ValueError(f"Unsupported trading segment '{segment}'. Supported: {VALID_SEGMENTS}.")

    val = float(value)
    if val <= 0:
        return {"brokerage": 0.0, "stt": 0.0, "exchange": 0.0, "ipft": 0.0,
                "sebi": 0.0, "gst": 0.0, "stamp": 0.0, "total": 0.0, "segment": seg}

    b_flat = BROKERAGE_FLAT if brokerage_flat is None else float(brokerage_flat)
    b_pct = BROKERAGE_PCT if brokerage_pct is None else float(brokerage_pct)
    eff_ex, eff_ipft = effective_exchange_rates(trade_date)
    e_pct = eff_ex if exchange_pct is None else float(exchange_pct)
    ip_pct = eff_ipft if ipft_pct is None else float(ipft_pct)
    sb_pct = SEBI_PCT if sebi_pct is None else float(sebi_pct)
    g_pct = GST_PCT if gst_pct is None else float(gst_pct)

    if stt_pct is not None:
        stt_rate = float(stt_pct)
    elif seg == "DELIVERY":
        stt_rate = STT_DELIVERY_PCT
    else:
        stt_rate = STT_INTRADAY_PCT if side == "SELL" else 0.0

    stamp_rate = effective_stamp_rate(side, segment=seg, trade_date=trade_date, override_rate=stamp_pct)

    cum_brokerage = round_paise(min(b_flat, (float(prev_value) + val) * b_pct))
    brokerage = round_paise(max(0.0, cum_brokerage - float(prev_brokerage)))
    stt = round_paise(val * stt_rate)
    exchange = round_paise(val * e_pct)
    ipft = round_paise(val * ip_pct)
    sebi = round_paise(val * sb_pct)
    stamp = round_paise(val * stamp_rate)
    gst = round_paise((brokerage + exchange + ipft + sebi) * g_pct)
    total = round_paise(brokerage + stt + exchange + ipft + sebi + gst + stamp)

    return {"brokerage": brokerage, "stt": stt, "exchange": exchange, "ipft": ipft,
            "sebi": sebi, "gst": gst, "stamp": stamp, "total": total, "segment": seg}


class Order:
    """Order entity with immutable segment and lifecycle tracking (OPEN, PARTIAL, EXECUTED, PARTIAL_CANCELLED, EXPIRED, CANCELLED, REJECTED)."""

    def __init__(self, order_id, symbol, side, otype, qty, date, price=None, trigger=None,
                 segment="DELIVERY"):
        seg = str(segment).upper()
        if seg not in VALID_SEGMENTS:
            raise ValueError(f"Invalid segment '{segment}'.")
        self.id = order_id
        self.symbol = symbol
        self.side = side
        self.otype = otype
        self.segment = seg
        self.qty = int(qty)
        self.filled = 0
        self.price = price
        self.trigger = trigger
        self.triggered = False
        self.status = "OPEN"
        self.date = str(date)
        self.expired_date = None
        self.value_filled = 0.0
        self.brokerage_charged = 0.0
        self.charges_charged = 0.0
        self.reserved_cash = 0.0
        self.note = ""

    @property
    def remaining(self):
        return self.qty - self.filled

    @property
    def cancelled_qty(self):
        return self.remaining if self.status in ("CANCELLED", "PARTIAL_CANCELLED", "EXPIRED") else 0

    @property
    def avg_price(self):
        return self.value_filled / self.filled if self.filled else 0.0

    @property
    def is_open(self):
        return self.status in ("OPEN", "PARTIAL")

    def to_dict(self):
        return {"id": self.id, "symbol": self.symbol, "side": self.side, "otype": self.otype,
                "segment": self.segment, "qty": self.qty, "filled": self.filled,
                "price": self.price, "trigger": self.trigger, "triggered": self.triggered,
                "status": self.status, "date": self.date, "expired_date": self.expired_date,
                "value_filled": self.value_filled, "brokerage_charged": self.brokerage_charged,
                "charges_charged": self.charges_charged, "reserved_cash": self.reserved_cash,
                "note": self.note}

    @classmethod
    def from_dict(cls, d):
        o = cls(d["id"], d["symbol"], d["side"], d["otype"], d["qty"], d["date"],
                d.get("price"), d.get("trigger"), segment=d.get("segment", "DELIVERY"))
        o.filled = int(d["filled"])
        o.triggered = bool(d.get("triggered", False))
        o.status = d["status"]
        o.expired_date = d.get("expired_date")
        o.value_filled = float(d.get("value_filled", 0.0))
        o.brokerage_charged = float(d.get("brokerage_charged", 0.0))
        o.charges_charged = float(d.get("charges_charged", 0.0))
        o.reserved_cash = float(d.get("reserved_cash", 0.0))
        o.note = d.get("note", "")
        return o


class Position:
    """
    Equity holding maintaining strict segregation between DELIVERY and INTRADAY cost bases
    and share quantities. `qty` and `avg_price` expose derived totals for aggregate valuation.
    """

    def __init__(self, qty=0, avg_price=0.0, delivery_qty=None, delivery_avg_price=None,
                 intraday_qty=0, intraday_avg_price=None):
        i_qty = int(intraday_qty)
        if delivery_qty is None:
            d_qty = max(0, int(qty) - i_qty)
        else:
            d_qty = int(delivery_qty)

        self.delivery_qty = d_qty
        self.delivery_avg_price = (
            float(delivery_avg_price) if delivery_avg_price is not None
            else (float(avg_price) if d_qty > 0 else 0.0)
        )
        self.intraday_qty = i_qty
        self.intraday_avg_price = (
            float(intraday_avg_price) if intraday_avg_price is not None
            else (float(avg_price) if i_qty > 0 else 0.0)
        )

    @property
    def qty(self):
        return self.delivery_qty + self.intraday_qty

    @property
    def avg_price(self):
        tot = self.qty
        if tot <= 0:
            return 0.0
        return (self.delivery_qty * self.delivery_avg_price +
                self.intraday_qty * self.intraday_avg_price) / tot

    def seg_qty(self, segment):
        return self.delivery_qty if str(segment).upper() == "DELIVERY" else self.intraday_qty

    def seg_avg_price(self, segment):
        return self.delivery_avg_price if str(segment).upper() == "DELIVERY" else self.intraday_avg_price


class Portfolio:
    """Cash, BUY reservations, segment-segregated SELL locks & holdings, and full ledger."""

    def __init__(self, cash):
        self.starting_cash = float(cash)
        self.cash = float(cash)
        self.holdings = {}
        self.orders = []
        self.transactions = []
        self.realized_pnl = 0.0
        self.delivery_realized_pnl = 0.0
        self.intraday_realized_pnl = 0.0
        self.total_charges = 0.0
        self.total_slippage = 0.0
        self._next_id = 1

    def new_order_id(self):
        oid = self._next_id
        self._next_id += 1
        return oid

    # ---------- cash & segment-segregated quantities ----------
    def reserved_cash(self):
        return float(sum(max(0.0, o.reserved_cash) for o in self.orders
                         if o.is_open and o.side == "BUY"))

    def available_cash(self):
        return max(0.0, self.cash - self.reserved_cash())

    def quantity(self, symbol, segment=None):
        pos = self.holdings.get(symbol)
        if not pos:
            return 0
        if segment is None:
            return pos.qty
        seg = str(segment).upper()
        if seg not in VALID_SEGMENTS:
            raise ValueError(f"Unsupported segment '{segment}'.")
        return pos.seg_qty(seg)

    def locked_quantity(self, symbol, segment=None):
        if segment is None:
            return sum(o.remaining for o in self.orders
                       if o.is_open and o.side == "SELL" and o.symbol == symbol)
        seg = str(segment).upper()
        if seg not in VALID_SEGMENTS:
            raise ValueError(f"Unsupported segment '{segment}'.")
        return sum(o.remaining for o in self.orders
                   if o.is_open and o.side == "SELL" and o.symbol == symbol and o.segment == seg)

    def available_quantity(self, symbol, segment=None):
        """
        Return shares available to sell strictly within the requested segment (no cross-segment
        borrowing). If segment is None, returns the sum of unencumbered shares per segment.
        """
        if segment is None:
            return (self.available_quantity(symbol, "DELIVERY") +
                    self.available_quantity(symbol, "INTRADAY"))
        seg = str(segment).upper()
        if seg not in VALID_SEGMENTS:
            raise ValueError(f"Unsupported segment '{segment}'.")
        return max(0, self.quantity(symbol, segment=seg) - self.locked_quantity(symbol, segment=seg))

    def open_orders(self, segment=None):
        if segment is None:
            return [o for o in self.orders if o.is_open]
        seg = str(segment).upper()
        return [o for o in self.orders if o.is_open and o.segment == seg]

    def estimate_limit_reserve(self, order_or_qty, price, prev_value=0.0, prev_brokerage=0.0,
                               segment="DELIVERY", trade_date=None):
        if isinstance(order_or_qty, Order):
            rem_val = max(0, order_or_qty.remaining) * float(order_or_qty.price or 0.0)
            if rem_val <= 0:
                return 0.0
            fee = charges("BUY", rem_val,
                          prev_value=order_or_qty.value_filled,
                          prev_brokerage=order_or_qty.brokerage_charged,
                          segment=order_or_qty.segment,
                          trade_date=trade_date or order_or_qty.date)["total"]
            return round_paise(rem_val + fee)
        rem_val = max(0, int(order_or_qty)) * float(price)
        if rem_val <= 0:
            return 0.0
        fee = charges("BUY", rem_val, prev_value=prev_value, prev_brokerage=prev_brokerage,
                      segment=segment, trade_date=trade_date)["total"]
        return round_paise(rem_val + fee)

    def reconstruct_reservations(self):
        for o in self.orders:
            if o.side == "BUY" and o.otype == "LIMIT" and o.is_open:
                if o.reserved_cash <= 0 and o.price is not None:
                    o.reserved_cash = self.estimate_limit_reserve(o, o.price, trade_date=o.date)
            elif not o.is_open:
                o.reserved_cash = 0.0

    # ---------- recording a fill ----------
    def apply_fill(self, order, fills, date, slippage_total=0.0):
        """
        Apply fill strictly to `order.segment` inventory, updating that segment's separate
        average cost basis and segment realized P&L without ever crossing segments.
        """
        qty = sum(int(q) for _, q in fills)
        value = sum(float(p) * int(q) for p, q in fills)
        if qty <= 0:
            return 0.0

        seg = order.segment
        if seg not in VALID_SEGMENTS:
            raise ValueError(f"Unsupported order segment '{seg}'.")

        chg = charges(order.side, value,
                      prev_value=order.value_filled,
                      prev_brokerage=order.brokerage_charged,
                      segment=seg,
                      trade_date=date)
        fee = chg["total"]

        if order.side == "BUY":
            self.cash -= value + fee
            pos = self.holdings.get(order.symbol) or Position()
            if seg == "DELIVERY":
                cost = pos.delivery_avg_price * pos.delivery_qty + value
                pos.delivery_qty += qty
                pos.delivery_avg_price = cost / pos.delivery_qty
            else:
                cost = pos.intraday_avg_price * pos.intraday_qty + value
                pos.intraday_qty += qty
                pos.intraday_avg_price = cost / pos.intraday_qty
            self.holdings[order.symbol] = pos
        else:
            pos = self.holdings.get(order.symbol)
            held_seg = pos.seg_qty(seg) if pos else 0
            if pos is None or held_seg < qty:
                raise ValueError(
                    f"Insufficient {seg} holdings for SELL fill on {order.symbol}: "
                    f"need {qty}, hold {held_seg} {seg}."
                )
            self.cash += value - fee
            avg_cost = pos.seg_avg_price(seg)
            pnl_delta = (value / qty - avg_cost) * qty
            if seg == "DELIVERY":
                pos.delivery_qty -= qty
                if pos.delivery_qty == 0:
                    pos.delivery_avg_price = 0.0
                self.delivery_realized_pnl += pnl_delta
            else:
                pos.intraday_qty -= qty
                if pos.intraday_qty == 0:
                    pos.intraday_avg_price = 0.0
                self.intraday_realized_pnl += pnl_delta
            self.realized_pnl += pnl_delta
            if pos.qty == 0:
                del self.holdings[order.symbol]

        order.filled += qty
        order.value_filled += value
        order.brokerage_charged = round_paise(order.brokerage_charged + chg["brokerage"])
        order.charges_charged = round_paise(order.charges_charged + fee)
        order.status = "EXECUTED" if order.remaining == 0 else "PARTIAL"
        if order.side == "BUY":
            if order.is_open and order.otype == "LIMIT" and order.price is not None:
                order.reserved_cash = self.estimate_limit_reserve(order, order.price, trade_date=date)
            else:
                order.reserved_cash = 0.0

        self.total_charges = round_paise(self.total_charges + fee)
        self.total_slippage += float(slippage_total)
        self.transactions.append({
            "date": str(date), "order_id": order.id, "symbol": order.symbol,
            "side": order.side, "segment": seg, "qty": qty,
            "price": round(value / qty, 4), "value": round_paise(value),
            "brokerage": chg["brokerage"], "exchange": chg["exchange"],
            "ipft": chg["ipft"], "sebi": chg["sebi"], "stt": chg["stt"],
            "stamp": chg["stamp"], "gst": chg["gst"], "charges": fee,
            "slippage": round_paise(slippage_total),
        })
        return fee

    # ---------- valuation & segment-separated P&L ----------
    def holdings_value(self, prices, segment=None):
        if segment is None:
            return sum(pos.qty * prices[sym] for sym, pos in self.holdings.items())
        seg = str(segment).upper()
        return sum(pos.seg_qty(seg) * prices[sym] for sym, pos in self.holdings.items())

    def total_value(self, prices):
        return self.cash + self.holdings_value(prices)

    def unrealized_pnl(self, prices, segment=None):
        """Calculate unrealized P&L strictly from each segment's own average cost basis."""
        if segment is None:
            return self.unrealized_pnl(prices, "DELIVERY") + self.unrealized_pnl(prices, "INTRADAY")
        seg = str(segment).upper()
        return sum(
            (prices[sym] - pos.seg_avg_price(seg)) * pos.seg_qty(seg)
            for sym, pos in self.holdings.items()
            if pos.seg_qty(seg) > 0
        )

    def net_realized_pnl(self):
        return self.realized_pnl - self.total_charges

    def net_total_pnl(self, prices):
        return self.total_value(prices) - self.starting_cash

    def pnl_summary(self, prices):
        hv = self.holdings_value(prices)
        unr_d = self.unrealized_pnl(prices, "DELIVERY")
        unr_i = self.unrealized_pnl(prices, "INTRADAY")
        unr = unr_d + unr_i
        tot = self.cash + hv
        return {
            "total_cash": self.cash,
            "reserved_cash": self.reserved_cash(),
            "available_cash": self.available_cash(),
            "holdings_value": hv,
            "total_value": tot,
            "gross_realized_pnl": self.realized_pnl,
            "delivery_realized_pnl": self.delivery_realized_pnl,
            "intraday_realized_pnl": self.intraday_realized_pnl,
            "unrealized_pnl": unr,
            "delivery_unrealized_pnl": unr_d,
            "intraday_unrealized_pnl": unr_i,
            "total_charges": self.total_charges,
            "net_realized_pnl": self.net_realized_pnl(),
            "net_total_pnl": tot - self.starting_cash,
            "total_slippage": self.total_slippage,
        }

    def holdings_rows(self, prices):
        """Aggregate per-stock rows (preserved for charts like allocation_donut)."""
        rows = []
        for sym, pos in self.holdings.items():
            ltp = prices[sym]
            invested = (pos.delivery_qty * pos.delivery_avg_price +
                        pos.intraday_qty * pos.intraday_avg_price)
            current = pos.qty * ltp
            rows.append({"Stock": sym, "Qty": pos.qty, "Avg price": round(pos.avg_price, 2),
                         "LTP": round(ltp, 2), "Invested": round(invested, 2),
                         "Current value": round(current, 2),
                         "P&L": round(current - invested, 2),
                         "P&L %": round((current / invested - 1) * 100, 2) if invested else 0.0})
        return rows

    def segment_holdings_rows(self, prices):
        """
        Separate per-(Stock, Segment) rows so DELIVERY and INTRADAY positions, reserved
        quantities, average acquisition costs, and P&L are never blended in the UI.
        """
        rows = []
        for sym, pos in self.holdings.items():
            ltp = prices[sym]
            for seg in VALID_SEGMENTS:
                sqty = pos.seg_qty(seg)
                if sqty <= 0:
                    continue
                savg = pos.seg_avg_price(seg)
                sinv = sqty * savg
                scurr = sqty * ltp
                locked = self.locked_quantity(sym, segment=seg)
                avail = max(0, sqty - locked)
                rows.append({
                    "Stock": sym,
                    "Segment": seg,
                    "Qty": sqty,
                    "Available": avail,
                    "Reserved": locked,
                    "Avg price": round(savg, 2),
                    "LTP": round(ltp, 2),
                    "Invested": round(sinv, 2),
                    "Current value": round(scurr, 2),
                    "P&L": round(scurr - sinv, 2),
                    "P&L %": round((scurr / sinv - 1) * 100, 2) if sinv else 0.0,
                })
        return rows

    # ---------- saving ----------
    def to_dict(self):
        return {"starting_cash": self.starting_cash, "cash": self.cash,
                "holdings": {s: {"qty": p.qty, "avg_price": p.avg_price,
                                 "delivery_qty": p.delivery_qty, "delivery_avg_price": p.delivery_avg_price,
                                 "intraday_qty": p.intraday_qty, "intraday_avg_price": p.intraday_avg_price}
                             for s, p in self.holdings.items()},
                "orders": [o.to_dict() for o in self.orders],
                "transactions": self.transactions,
                "realized_pnl": self.realized_pnl,
                "delivery_realized_pnl": self.delivery_realized_pnl,
                "intraday_realized_pnl": self.intraday_realized_pnl,
                "total_charges": self.total_charges,
                "total_slippage": self.total_slippage, "next_id": self._next_id}

    @classmethod
    def from_dict(cls, d):
        p = cls(d["starting_cash"])
        p.cash = float(d["cash"])
        p.holdings = {
            s: Position(
                v.get("qty", 0),
                v.get("avg_price", 0.0),
                delivery_qty=v.get("delivery_qty"),
                delivery_avg_price=v.get("delivery_avg_price"),
                intraday_qty=v.get("intraday_qty", 0),
                intraday_avg_price=v.get("intraday_avg_price"),
            )
            for s, v in d["holdings"].items()
        }
        p.orders = [Order.from_dict(o) for o in d["orders"]]
        p.transactions = list(d["transactions"])
        p.realized_pnl = float(d["realized_pnl"])
        p.delivery_realized_pnl = float(d.get("delivery_realized_pnl", p.realized_pnl))
        p.intraday_realized_pnl = float(d.get("intraday_realized_pnl", 0.0))
        p.total_charges = float(d["total_charges"])
        p.total_slippage = float(d["total_slippage"])
        max_oid = max((o.id for o in p.orders), default=0)
        p._next_id = max(int(d.get("next_id", max_oid + 1)), max_oid + 1)
        p.reconstruct_reservations()
        return p
