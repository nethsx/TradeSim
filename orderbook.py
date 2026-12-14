"""
orderbook.py - NOVELTY 1: Synthetic liquidity, slippage and price impact.

Most simple simulators fill every order at one price. Real markets have limit order books
with discrete price levels and limited depth. Large orders walk the book, consume top-of-book
liquidity, incur spread cost + market impact (implementation shortfall), and shift the
simulated reference price and quotes immediately while depleted levels recover gradually
across trading days via REFILL.

Tick-size rules follow NSE Capital Market circulars (NSE/CMTR/62403 effective 10 Jun 2024
and NSE/CMTR/67133 effective 15 Apr 2025) as a historical approximation on adjusted prices,
with optional per-security overrides via SECURITY_TICK_MAP or OrderBook(..., tick=...).

Note: Order book depth is synthetic (derived from 20-day ADV, not real exchange L2 data).
"""

from decimal import Decimal, ROUND_HALF_UP
import math
import numpy as np
import pandas as pd

TICK = 0.05              # default fallback tick size (pre-Jun 2024 NSE CM standard)
N_LEVELS = 20            # price levels maintained on each side
DEPTH_FRACTION = 0.002   # share of average daily volume sitting at best quote
DEPTH_GROWTH = 0.15      # linear depth increase per level away from touch
STEP_BPS = 2.0           # minimum level spacing in basis points
HALF_SPREAD_BPS = 1.0    # minimum half-spread around reference in basis points
REFILL = 0.5             # fraction of depleted depth and impact that decays per trading day

LIQUIDITY_MODES = {
    "Realistic (large-cap like)": 1.0,
    "Thin": 0.05,
    "Illiquid (stress test)": 0.01,
}

# Optional explicit security-level tick overrides, e.g. {"RELIANCE": 0.10}
SECURITY_TICK_MAP = {}

# Official NSE equity CM tick-size effective regime dates:
# - Pre 2024-06-10: uniform Rs 0.05
# - 2024-06-10 to 2025-04-14 (Circular CMTR/62403): < Rs 250 -> Rs 0.01, >= Rs 250 -> Rs 0.05
# - From 2025-04-15 (Circular CMTR/67133): 6 price slabs (0.01, 0.05, 0.10, 0.50, 1.00, 5.00)
_CUTOFF_2024 = pd.Timestamp("2024-06-10")
_CUTOFF_2025 = pd.Timestamp("2025-04-15")


def tick_size(price, date=None, symbol=None, custom_ticks=None):
    """
    Determine applicable NSE tick size (Rs) using price slabs and historical regime date.

    Approximation note: Official NSE reviews set monthly tick sizes from unadjusted previous-
    month closing prices. Because bundled datasets use split/dividend-adjusted closes without
    a historical exchange security master, slab lookup from `price` is an explicit approximation
    unless a security-level tick is configured in `custom_ticks` or `SECURITY_TICK_MAP`.
    """
    mapping = custom_ticks if custom_ticks is not None else SECURITY_TICK_MAP
    if symbol and symbol in mapping:
        return float(mapping[symbol])

    if price is None or not math.isfinite(float(price)) or float(price) <= 0:
        return TICK
    p = float(price)

    if date is not None:
        ts = pd.Timestamp(date)
        if ts < _CUTOFF_2024:
            return 0.05
        if ts < _CUTOFF_2025:
            return 0.01 if p < 250.0 else 0.05

    if p < 250.0:
        return 0.01
    if p <= 1000.0:
        return 0.05
    if p <= 5000.0:
        return 0.10
    if p <= 10000.0:
        return 0.50
    if p <= 20000.0:
        return 1.00
    return 5.00


def round_tick(price, tick=None, date=None, symbol=None):
    """Decimal-safe rounding of `price` to the nearest valid tick multiple."""
    t = float(tick) if tick is not None else tick_size(price, date=date, symbol=symbol)
    if t <= 0:
        raise ValueError("Tick size must be positive.")
    d_price = Decimal(f"{float(price):.10f}")
    d_tick = Decimal(f"{t:.10f}")
    steps = (d_price / d_tick).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    return float(steps * d_tick)


def is_valid_tick(price, tick=None, date=None, symbol=None, tol=1e-6):
    """Return True iff `price` is positive, finite, and aligned to an integer multiple of `tick`."""
    if price is None:
        return False
    try:
        p = float(price)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(p) or p <= 0:
        return False
    t = float(tick) if tick is not None else tick_size(p, date=date, symbol=symbol)
    snapped = round_tick(p, tick=t)
    return abs(p - snapped) <= tol


class FillResult:
    """Execution report and implementation shortfall decomposition for one book walk."""

    def __init__(self, side, requested, fills, ref_price,
                 best_bid=None, best_ask=None, mid_price=None, spread=None):
        self.side = side
        self.requested = int(requested)
        self.fills = [(float(p), int(q)) for p, q in fills]
        self.ref_price = float(ref_price)
        self.best_bid = float(best_bid) if best_bid is not None else None
        self.best_ask = float(best_ask) if best_ask is not None else None
        if mid_price is not None:
            self.mid_price = float(mid_price)
        elif self.best_bid is not None and self.best_ask is not None:
            self.mid_price = 0.5 * (self.best_bid + self.best_ask)
        else:
            self.mid_price = self.ref_price
        if spread is not None:
            self.spread = float(spread)
        elif self.best_bid is not None and self.best_ask is not None:
            self.spread = max(0.0, self.best_ask - self.best_bid)
        else:
            self.spread = 0.0

    @property
    def filled(self):
        return sum(q for _, q in self.fills)

    @property
    def remaining(self):
        return self.requested - self.filled

    @property
    def notional(self):
        return sum(p * q for p, q in self.fills)

    @property
    def avg_price(self):
        return self.notional / self.filled if self.filled else 0.0

    @property
    def slippage_per_share(self):
        """
        Total implementation shortfall per share relative to `ref_price` (ex-charges).
        Positive indicates adverse execution cost for both BUY and SELL.
        """
        if not self.filled:
            return 0.0
        diff = self.avg_price - self.ref_price
        return diff if self.side == "BUY" else -diff

    @property
    def slippage_total(self):
        return self.slippage_per_share * self.filled

    @property
    def implementation_shortfall(self):
        return self.slippage_total

    @property
    def spread_cost_per_share(self):
        if not self.filled:
            return 0.0
        if self.side == "BUY":
            top = self.best_ask if self.best_ask is not None else self.fills[0][0]
            return top - self.ref_price
        top = self.best_bid if self.best_bid is not None else self.fills[0][0]
        return self.ref_price - top

    @property
    def spread_cost_total(self):
        return self.spread_cost_per_share * self.filled

    @property
    def market_impact_per_share(self):
        if not self.filled:
            return 0.0
        if self.side == "BUY":
            top = self.best_ask if self.best_ask is not None else self.fills[0][0]
            return self.avg_price - top
        top = self.best_bid if self.best_bid is not None else self.fills[0][0]
        return top - self.avg_price

    @property
    def market_impact_total(self):
        return self.market_impact_per_share * self.filled

    @property
    def slippage_bps(self):
        """Adverse implementation shortfall vs `ref_price` in basis points (positive = cost)."""
        return self.slippage_per_share / self.ref_price * 1e4 if (self.filled and self.ref_price) else 0.0

    @property
    def slippage_pct(self):
        """
        Percentage slippage derived consistently from basis points (`slippage_bps / 100`).
        Sign convention: positive indicates adverse execution shortfall relative to `ref_price`
        for both BUY (filled above ref) and SELL (filled below ref).
        """
        return self.slippage_bps / 100.0

    def decomposition(self):
        """Structured execution-cost decomposition (distinct from brokerage & taxes)."""
        return {
            "ref_price": self.ref_price,
            "best_bid": self.best_bid,
            "best_ask": self.best_ask,
            "mid_price": self.mid_price,
            "spread": self.spread,
            "filled": self.filled,
            "avg_price": self.avg_price,
            "spread_cost_total": self.spread_cost_total,
            "market_impact_total": self.market_impact_total,
            "implementation_shortfall": self.implementation_shortfall,
            "slippage_bps": self.slippage_bps,
            "slippage_pct": self.slippage_pct,
        }


class OrderBook:
    """Synthetic 20-level order book for a single stock."""

    def __init__(self, symbol, liquidity=1.0, tick=None,
                 n_levels=N_LEVELS, depth_fraction=DEPTH_FRACTION,
                 depth_growth=DEPTH_GROWTH, step_bps=STEP_BPS,
                 half_spread_bps=HALF_SPREAD_BPS, refill=REFILL):
        self.symbol = symbol
        self.liquidity = float(liquidity)
        self.fixed_tick = float(tick) if tick is not None else None
        self.n_levels = int(n_levels)
        self.depth_fraction = float(depth_fraction)
        self.depth_growth = float(depth_growth)
        self.step_bps = float(step_bps)
        self.half_spread_bps = float(half_spread_bps)
        self.refill = float(refill)

        self.base = None
        self.avg_volume = 0.0
        self.current_date = None
        self.current_tick = self.fixed_tick if self.fixed_tick is not None else TICK
        self.impact = 0.0
        self.taken_ask = np.zeros(self.n_levels)
        self.taken_bid = np.zeros(self.n_levels)
        self.ask_px = np.zeros(self.n_levels)
        self.bid_px = np.zeros(self.n_levels)
        self.fresh_qty = np.zeros(self.n_levels, dtype=int)
        self._bid_valid = np.ones(self.n_levels, dtype=bool)

    def tick_size(self, price=None):
        p = self.ltp if price is None else price
        if self.fixed_tick is not None:
            return self.fixed_tick
        return tick_size(p, date=self.current_date, symbol=self.symbol)

    def is_valid_price(self, price):
        return is_valid_tick(price, tick=self.current_tick)

    # ---------- building the book ----------
    def set_day(self, base_price, avg_volume, date=None):
        """Start a trading day: partially refill prior depletion/impact and build quotes."""
        bp = float(base_price)
        if not math.isfinite(bp) or bp <= 0:
            raise ValueError(f"Invalid base_price for {self.symbol}: {base_price}")
        av = float(avg_volume)
        if not math.isfinite(av) or av < 0:
            av = 0.0

        self.taken_ask *= (1.0 - self.refill)
        self.taken_bid *= (1.0 - self.refill)
        self.impact *= (1.0 - self.refill)
        self.base = bp
        self.avg_volume = av
        self.current_date = date
        self.current_tick = (self.fixed_tick if self.fixed_tick is not None
                             else tick_size(self.base, date=date, symbol=self.symbol))
        self._build()

    def _center_price(self):
        if self.base is None:
            return 0.0
        return max(self.current_tick, self.base + self.impact)

    def _generate_depth(self):
        """Generate daily depth profile once per day (never called intraday on trade fills)."""
        i = np.arange(self.n_levels)
        if self.avg_volume <= 0 or self.liquidity <= 0 or not math.isfinite(self.avg_volume):
            self.fresh_qty = np.zeros(self.n_levels, dtype=int)
        else:
            best_qty = self.avg_volume * self.depth_fraction * self.liquidity
            self.fresh_qty = np.maximum(0, np.round(best_qty * (1.0 + self.depth_growth * i))).astype(int)

    def _build_quotes(self):
        """
        Recalculate bid and ask price ladders around current simulated reference (base + impact).
        Preserves `fresh_qty`, `taken_ask`, and `taken_bid` so consumed liquidity is NOT recreated.
        """
        t = self.current_tick
        center = self._center_price()
        half = max(t, round_tick(center * self.half_spread_bps / 1e4, tick=t))
        step = max(t, round_tick(center * self.step_bps / 1e4, tick=t))

        best_a = round_tick(center + half, tick=t)
        if best_a <= center:
            best_a = round_tick(best_a + t, tick=t)

        best_b = round_tick(center - half, tick=t)
        if best_b >= center:
            best_b = round_tick(best_b - t, tick=t)

        i = np.arange(self.n_levels)
        self.ask_px = np.array([round_tick(best_a + k * step, tick=t) for k in i], dtype=float)
        raw_bids = [round_tick(best_b - k * step, tick=t) for k in i]
        self.bid_px = np.array([max(t, b) for b in raw_bids], dtype=float)

        valid = np.ones(self.n_levels, dtype=bool)
        for k in range(self.n_levels):
            if raw_bids[k] < t or (k > 0 and self.bid_px[k] >= self.bid_px[k - 1]):
                valid[k] = False
        self._bid_valid = valid

    def _build(self):
        """Full daily rebuild of depth and quotes."""
        self._generate_depth()
        self._build_quotes()

    def _levels(self, side):
        """Return (prices, available_quantities) currently resting on the opposite book side."""
        if side == "BUY":
            px, taken = self.ask_px, self.taken_ask
            qty = np.floor(self.fresh_qty * (1.0 - taken) + 1e-9).astype(int)
        elif side == "SELL":
            px, taken = self.bid_px, self.taken_bid
            qty = np.floor(self.fresh_qty * (1.0 - taken) + 1e-9).astype(int)
            qty = np.where(self._bid_valid, qty, 0)
        else:
            raise ValueError(f"Unsupported side '{side}'. Expected 'BUY' or 'SELL'.")
        return px, np.maximum(0, qty)

    # ---------- prices ----------
    @property
    def ltp(self):
        """Last simulated reference/traded price = real day close + residual trade impact."""
        if self.base is None:
            return 0.0
        return round(max(self.current_tick, self.base + self.impact), 2)

    def best_ask(self):
        px, qty = self._levels("BUY")
        live = np.where(qty > 0)[0]
        return float(px[live[0]]) if len(live) else float(px[-1])

    def best_bid(self):
        px, qty = self._levels("SELL")
        live = np.where(qty > 0)[0]
        return float(px[live[0]]) if len(live) else float(px[-1])

    def visible_quantity(self, side):
        return int(self._levels(side)[1].sum())

    def depth(self, n=5):
        """Top `n` market depth levels: [(bid_qty, bid_price, ask_price, ask_qty), ...]."""
        bpx, bq = self._levels("SELL")
        apx, aq = self._levels("BUY")
        limit = min(int(n), self.n_levels)
        return [(int(bq[k]), float(bpx[k]), float(apx[k]), int(aq[k])) for k in range(limit)]

    # ---------- trading ----------
    def walk(self, side, qty, limit=None, consume=False):
        """
        Walk an order through resting levels.
        consume=False estimates without mutating book state.
        consume=True consumes liquidity, updates impact, and recalculates bid/ask quotes
        around the updated reference price WITHOUT recreating consumed liquidity.
        """
        if side not in ("BUY", "SELL"):
            raise ValueError(f"Unsupported side '{side}'. Expected 'BUY' or 'SELL'.")
        req = int(qty)
        ref = self.ltp
        b_bid = self.best_bid()
        b_ask = self.best_ask()
        mid = 0.5 * (b_bid + b_ask)
        spread = max(0.0, b_ask - b_bid)

        if req <= 0 or self.base is None:
            return FillResult(side, max(0, req), [], ref, b_bid, b_ask, mid, spread)

        px, avail = self._levels(side)
        remaining = req
        fills = []
        for k in range(self.n_levels):
            if remaining <= 0:
                break
            price, a = float(px[k]), int(avail[k])
            if a <= 0:
                continue
            if limit is not None and ((side == "BUY" and price > limit) or
                                      (side == "SELL" and price < limit)):
                break
            take = min(remaining, a)
            if take <= 0:
                continue
            fills.append((price, take))
            remaining -= take
            if consume and self.fresh_qty[k] > 0:
                taken = self.taken_ask if side == "BUY" else self.taken_bid
                taken[k] = min(1.0, taken[k] + take / self.fresh_qty[k])

        result = FillResult(side, req, fills, ref, b_bid, b_ask, mid, spread)
        if consume and fills:
            # Update reference price to marginal fill and re-anchor remaining quotes immediately
            self.impact = fills[-1][0] - self.base
            self._build_quotes()
        return result

    def estimate(self, side, qty, limit=None):
        return self.walk(side, qty, limit=limit, consume=False)

    def execute(self, side, qty, limit=None):
        return self.walk(side, qty, limit=limit, consume=True)


# ---------- comparison helpers ----------
def typical_app_fill(side, qty, ltp):
    """Illustrative single-price execution baseline (zero spread, zero market impact)."""
    return FillResult(side, qty, [(ltp, qty)], ltp, best_bid=ltp, best_ask=ltp, mid_price=ltp, spread=0.0)


def slippage_curve(book, side, quantities):
    """Estimated slippage curve across order sizes: [(qty, filled, slippage_bps, avg_price)]."""
    rows = []
    for q in quantities:
        r = book.estimate(side, int(q))
        rows.append((int(q), r.filled, r.slippage_bps, r.avg_price))
    return rows
