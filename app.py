"""
app.py - the dashboard. Run it with:   streamlit run app.py

Everything here is plain Python (Streamlit draws the web page for us; style.py holds the
look). This file only shows things and passes button clicks to the Simulator in engine.py.

Pages
  Overview           start page: key numbers, the two novelties, how to use it
  Market             watchlist, live chart, indicators, alerts
  Trade              order ticket, market depth, slippage estimate (novelty 1)
  Portfolio          holdings, funds, history, risk stats
  Risk forecast      Monte Carlo fan chart (novelty 2)
  Forecast vs actual forecast checked against real history (novelty 2)
  Comparison         this dashboard vs existing apps
"""

import os
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import data
import indicators
import montecarlo as mc
from engine import Simulator, default_start_index
from models import charges
from orderbook import LIQUIDITY_MODES, slippage_curve, typical_app_fill
from style import CSS, INK, MUTE, LIME, EMBER, VOLT, ALERT, UP

st.set_page_config(page_title="TradeSim | Liquidity-aware trading simulator", page_icon="📈",
                   layout="wide")

SAVE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved", "portfolio.json")
GREEN, RED, BLUE, GREY = UP, ALERT, VOLT, "#9aa0a6"
PAGES = ["Overview", "Market", "Trade", "Portfolio", "Risk forecast", "Forecast vs actual", "Comparison"]
DEFAULT_MODE = "Illiquid (stress test)"
SPEEDS = {"Slow (2 s per day)": 2.0, "Normal (1 s)": 1.0, "Fast (0.5 s)": 0.5, "Very fast (0.2 s)": 0.2}


# ---------- small helpers ----------
def indian(x, decimals=2):
    """1234567.5 -> '12,34,567.50' (Indian digit grouping: lakh, crore)."""
    neg = x < 0
    whole, _, frac = f"{abs(x):.{decimals}f}".partition(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        whole = ",".join(parts + [tail])
    return ("-" if neg else "") + whole + ("." + frac if decimals else "")


def inr(x, decimals=2):
    return f"-₹{indian(abs(x), decimals)}" if x < 0 else f"₹{indian(x, decimals)}"


def html(*parts, sidebar=False):
    """Show a piece of HTML. Parts are joined without line breaks (Markdown would mis-read them)."""
    (st.sidebar if sidebar else st).markdown("".join(parts), unsafe_allow_html=True)


def stats(items):
    """A row of big numbers: items = [(label, value, small_text_or_None), ...]."""
    out = '<div class="statrow">'
    for label, value, sub in items:
        out += (f'<div class="stat"><div class="l">{label}</div><div class="v">{value}</div>'
                + (f'<div class="s">{sub}</div>' if sub else "") + "</div>")
    return out + "</div>"


def card(name):
    """A white rounded card. Use as:  with card('name'): ..."""
    return st.container(key=f"card_{name}")


def pill(value, text=None):
    cls = "up" if value > 0 else ("down" if value < 0 else "flat")
    return f'<span class="pill {cls}">{text if text is not None else f"{value:+.2f}%"}</span>'


def style_fig(fig):
    fig.update_layout(font=dict(family="Manrope, Inter, system-ui, sans-serif", size=12, color=INK),
                      hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#64748B", font=dict(color=INK)),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(gridcolor="#EEEEEA", zerolinecolor="#EEEEEA", linecolor="#E5E5E5", automargin=True)
    fig.update_yaxes(gridcolor="#EEEEEA", zerolinecolor="#EEEEEA", automargin=True)
    return fig


def show_chart(fig, key=None):
    fig = style_fig(fig)
    try:
        st.plotly_chart(fig, width="stretch", key=key, theme=None, config={"displayModeBar": False})
    except TypeError:                                   # older Streamlit versions
        st.plotly_chart(fig, use_container_width=True, key=key, theme=None, config={"displayModeBar": False})


def show_table(df, styled=None):
    obj = styled if styled is not None else df
    try:
        st.dataframe(obj, width="stretch", hide_index=True)
    except TypeError:
        st.dataframe(obj, use_container_width=True, hide_index=True)


def btn(container, label, **kw):
    """Full-width button (the width argument has a different name in older Streamlit)."""
    try:
        return container.button(label, width="stretch", **kw)
    except TypeError:
        return container.button(label, use_container_width=True, **kw)


def colour(v):
    if isinstance(v, (int, float)):
        return f"color: {GREEN}" if v > 0 else (f"color: {RED}" if v < 0 else "")
    return ""


def style_pnl(df, cols):
    styler = df.style
    apply = styler.map if hasattr(styler, "map") else styler.applymap
    return apply(colour, subset=cols)


def goto(page):
    """Button callback: switch page (callbacks may change a widget's value safely)."""
    st.session_state.page = page


def topbar(sim):
    mode = next((k.split(" (")[0] for k, v in LIQUIDITY_MODES.items() if v == sim.liquidity), "Custom")
    day = sim.i - sim.start_index
    html('<div class="topbar"><div>',
         f'<div class="top-date">{sim.today.strftime("%A, %d %B %Y")}</div>',
         '<div class="top-title">Market replay desk</div></div>',
         '<div class="chips">',
         f'<span class="chip"><i class="dot"></i>Replay day {day}</span>',
         f'<span class="chip">Liquidity: {mode}</span>',
         f'<span class="chip">Value {inr(sim.total_value())}</span></div></div>')


def hero(eyebrow, title, small=False):
    html(f'<div class="eyebrow">{eyebrow}</div><div class="hero{" small" if small else ""}">{title}</div>')


# ---------- data and session ----------
@st.cache_data(show_spinner="Loading data ...")
def load_data():
    stocks = data.load_all()
    try:
        bench = data.load_benchmark()
    except FileNotFoundError:
        bench = None
    return stocks, bench


def get_sim():
    if "sim" not in st.session_state:
        try:
            stocks, bench = load_data()
        except FileNotFoundError as e:
            st.error(f"{e}")
            st.info("Run `python data.py` once (needs internet) to download the real stock data, "
                    "then start the dashboard again.")
            st.stop()
        sim = Simulator(stocks, bench, cash=5_000_000.0, liquidity=LIQUIDITY_MODES[DEFAULT_MODE])
        sim.reset(start_index=default_start_index(sim.dates, data.TRAIN_END))
        st.session_state.sim = sim
        st.session_state.playing = False
        st.session_state.last_trade = None
    return st.session_state.sim


# ---------- charts ----------
def price_chart(sim, sym, kind, span, extras):
    df = sim.history_frame(sym)
    close = df["Close"]
    overlays = {}
    if "SMA 20" in extras:
        overlays["SMA 20"] = indicators.sma(close, 20)
    if "SMA 50" in extras:
        overlays["SMA 50"] = indicators.sma(close, 50)
    if "EMA 20" in extras:
        overlays["EMA 20"] = indicators.ema(close, 20)
    rsi_series = indicators.rsi(close) if "RSI (14)" in extras else None

    n = {"1M": 21, "6M": 126, "1Y": 252, "All": len(df)}[span]
    view = df.tail(n)
    show_vol, show_rsi = "Volume" in extras, rsi_series is not None
    heights = [0.6] + ([0.2] if show_vol else []) + ([0.2] if show_rsi else [])
    heights = [h / sum(heights) for h in heights]
    fig = make_subplots(rows=len(heights), cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=heights)

    if kind == "Candles":
        fig.add_trace(go.Candlestick(x=view.index, open=view["Open"], high=view["High"],
                                     low=view["Low"], close=view["Close"], name=sym,
                                     increasing_line_color=GREEN, decreasing_line_color=RED), 1, 1)
    else:
        fig.add_trace(go.Scatter(x=view.index, y=view["Close"], mode="lines", name=sym,
                                 line=dict(color=BLUE, width=2)), 1, 1)
    for name, s in overlays.items():
        fig.add_trace(go.Scatter(x=view.index, y=s.reindex(view.index), mode="lines", name=name,
                                 line=dict(width=1.5)), 1, 1)
    fig.add_hline(y=sim.ltp(sym), line_dash="dot", line_color=GREY, row=1, col=1,
                  annotation_text=f"LTP {sim.ltp(sym):,.2f}")

    row = 2
    if show_vol:
        up = view["Close"] >= view["Open"]
        fig.add_trace(go.Bar(x=view.index, y=view["Volume"], name="Volume",
                             marker_color=[GREEN if u else RED for u in up]), row, 1)
        row += 1
    if show_rsi:
        fig.add_trace(go.Scatter(x=view.index, y=rsi_series.reindex(view.index), name="RSI (14)",
                                 line=dict(color="#ffb300")), row, 1)
        fig.add_hline(y=70, line_dash="dash", line_color=RED, row=row, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color=GREEN, row=row, col=1)
        fig.update_yaxes(range=[0, 100], row=row, col=1)

    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_layout(height=520 + 110 * (len(heights) - 1), margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_rangeslider_visible=False, hovermode="x unified",
                      legend=dict(orientation="h", y=1.04))
    return fig


def fan_chart(x, b, current=None, actual=None, samples=None, y_title="Portfolio value (₹)"):
    """Fan of possible outcomes: 5-95 % band, 25-75 % band, median, optional real line."""
    fig = go.Figure()
    if samples is not None:
        for s in samples:
            fig.add_trace(go.Scatter(x=x, y=s, mode="lines", showlegend=False, hoverinfo="skip",
                                     line=dict(width=0.6, color="rgba(150,150,150,0.25)")))
    fig.add_trace(go.Scatter(x=x, y=b[5], mode="lines", line=dict(width=0), showlegend=False,
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=b[95], mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(77,163,255,0.18)", name="90% of futures"))
    if 25 in b:
        fig.add_trace(go.Scatter(x=x, y=b[25], mode="lines", line=dict(width=0), showlegend=False,
                                 hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=b[75], mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor="rgba(77,163,255,0.35)", name="50% of futures"))
    fig.add_trace(go.Scatter(x=x, y=b[50], mode="lines", name="Median",
                             line=dict(color=BLUE, width=2)))
    if actual is not None:
        fig.add_trace(go.Scatter(x=x, y=actual, mode="lines", name="Actual (real data)",
                                 line=dict(color=INK, width=2.5)))
    if current is not None:
        fig.add_hline(y=current, line_dash="dot", line_color=GREY,
                      annotation_text="Today's value")
    fig.update_layout(height=480, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
                      yaxis_title=y_title, legend=dict(orientation="h", y=1.06))
    return fig


# ---------- sidebar ----------
def sidebar(sim):
    html('<div class="brand"><div class="logo">↗</div><div><div class="name">TradeSim</div>',
         '<div class="sub">LIQUIDITY-AWARE TRADING</div></div></div>', sidebar=True)
    page = st.sidebar.radio("Go to", PAGES, key="page", label_visibility="collapsed")

    date_box = st.sidebar.container()          # filled in after the buttons below have been handled
    playing = st.session_state.playing
    c1, c2 = st.sidebar.columns(2)
    if btn(c1, "Pause" if playing else "Play", key="play", type="primary"):
        st.session_state.playing = not playing
        st.rerun()
    if btn(c2, "Next day", key="next1"):
        sim.tick()
    c3, c4 = st.sidebar.columns(2)
    if btn(c3, "+5 days", key="next5"):
        sim.tick_many(5)
    if btn(c4, "+20 days", key="next20"):
        sim.tick_many(20)
    st.session_state.speed = st.sidebar.select_slider("Play speed", options=list(SPEEDS),
                                                      value="Normal (1 s)")

    jd = st.sidebar.date_input(
        "Jump to date",
        value=sim.dates[min(sim.i + 20, len(sim.dates) - 1)].date(),
        min_value=sim.dates[0].date(),
        max_value=sim.dates[-1].date(),
        disabled=sim.at_end,
        key="jump_date",
    )
    if st.sidebar.button("Go to date", key="jump_go", disabled=sim.at_end):
        sim.jump_to(jd)

    with st.sidebar.expander("Account and saving"):
        cash = st.number_input("Starting cash (₹)", min_value=10_000.0, value=float(sim.start_cash),
                               step=100_000.0, key="cfg_cash")
        current_mode = next((k for k, v in LIQUIDITY_MODES.items() if v == sim.liquidity), DEFAULT_MODE)
        mode = st.selectbox("Market liquidity", list(LIQUIDITY_MODES),
                            index=list(LIQUIDITY_MODES).index(current_mode), key="cfg_liq",
                            help="Scales how many shares sit in the order book. 'Thin' and "
                                 "'Illiquid' make slippage easy to see with smaller orders.")
        start = st.date_input("Start date", value=sim.dates[sim.start_index].date(),
                              min_value=sim.dates[0].date(), max_value=sim.dates[-30].date(),
                              key="cfg_start")

        def _reset_cb():
            c_val = st.session_state.get("cfg_cash", float(sim.start_cash))
            m_val = st.session_state.get("cfg_liq", current_mode)
            s_val = st.session_state.get("cfg_start", sim.dates[sim.start_index].date())
            sim.reset(cash=c_val, liquidity=LIQUIDITY_MODES[m_val],
                      start_index=int(sim.dates.searchsorted(pd.Timestamp(s_val))))
            st.session_state.playing = False
            st.session_state.last_trade = None

        st.button("Reset account", key="reset", on_click=_reset_cb)
        s1, s2 = st.columns(2)
        if btn(s1, "Save", key="save"):
            sim.save(SAVE_PATH)
            st.success("Saved.")
        if btn(s2, "Load", key="load"):
            if os.path.exists(SAVE_PATH):
                sim.load(SAVE_PATH)
                st.session_state.playing = False
                st.rerun()
            else:
                st.warning("No saved portfolio yet.")

    total_days = len(sim.dates) - 1 - sim.start_index
    with date_box:
        html('<div class="side-card"><div class="lbl">Replay date</div>',
             f'<div class="big">{sim.today.strftime("%d %b %Y")}</div>',
             f'<div class="row"><span>{sim.today.strftime("%A")}</span>',
             f'<span>Day {sim.i - sim.start_index} of {total_days}</span></div></div>')
        st.progress(min(1.0, max(0.0, (sim.i - sim.start_index) / max(1, total_days))))

    total = sim.total_value()
    change = (total / sim.start_cash - 1) * 100
    html('<div class="side-card"><div class="lbl">Your portfolio</div>',
         f'<div class="big">{inr(total)}</div>',
         f'<div class="row"><span>Overall</span><span>{pill(change)}</span></div>',
         f'<div class="row"><span>Cash</span><span><b>{inr(sim.portfolio.cash)}</b></span></div></div>',
         sidebar=True)
    return page


# ---------- page: overview ----------
def page_overview(sim):
    topbar(sim)
    hero("Liquidity-aware trading simulator", "Trade the past.<br>Measure the risk.")
    st.markdown('<p class="muted" style="max-width:720px">Real NSE price history replayed day by day. '
                'Orders run through an order book, so big trades cost more per share and move the '
                'price. A Monte Carlo forecast shows how risky your portfolio is, and it is checked '
                'against what really happened.</p>', unsafe_allow_html=True)
    pf = sim.portfolio
    total = sim.total_value()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total value", inr(total, 0), f"{(total / sim.start_cash - 1) * 100:+.2f}%")
    k2.metric("Cash available", inr(pf.cash, 0))
    k3.metric("Slippage cost so far", inr(pf.total_slippage))
    k4.metric("Open orders", len(pf.open_orders()))

    left, right = st.columns([1.7, 1])
    with left:
        with card("ov_chart"):
            html('<div class="eyebrow" style="margin-top:0">Performance</div>',
                 '<div class="sec-title">Portfolio value vs Nifty 50</div>')
            h = sim.history_df()
            if len(h) < 3:
                st.markdown('<p class="muted" style="padding:70px 0;text-align:center">Press <b>Play</b> or '
                            '<b>Next day</b> in the sidebar. The chart fills in as the replay moves.</p>',
                            unsafe_allow_html=True)
            else:
                has_bench = h["benchmark"].notna().any()
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=h["date"], y=h["value"], name="Your portfolio",
                                         line=dict(color=INK, width=2.5), fill="tozeroy",
                                         fillcolor="rgba(198,245,80,0.25)"))
                if has_bench:
                    fig.add_trace(go.Scatter(x=h["date"], y=h["benchmark"], name="Nifty 50 (same start)",
                                             line=dict(color=GREY, width=1.5, dash="dot")))
                lo = float(min(h["value"].min(), h["benchmark"].min() if has_bench else 1e18))
                hi = float(max(h["value"].max(), h["benchmark"].max() if has_bench else 0))
                pad = max((hi - lo) * 0.15, hi * 0.002)
                fig.update_yaxes(range=[lo - pad, hi + pad])
                fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
                                  legend=dict(orientation="h", y=1.12))
                show_chart(fig, key="ov_value")
    with right:
        with card("ov_snap"):
            html('<div class="eyebrow" style="margin-top:0">Market snapshot</div>',
                 '<div class="sec-title">Today on the desk</div>')
            rows = ""
            for r in sim.market_table().to_dict("records"):
                rows += (f'<div class="snap"><span class="s">{r["Stock"]}</span><span>'
                         f'<span class="p">{inr(r["LTP"])}</span>{pill(r["Change %"])}</span></div>')
            html(rows)

    n1, n2 = st.columns(2)
    with n1:
        with card("nov1"):
            html('<div class="novelty"><div class="num">1</div><h3>Liquidity-aware execution</h3>',
                 '<p>A big order uses up the cheapest sellers first and then pays more for the rest. '
                 'You see the expected slippage <b>before</b> you confirm and a full fill report after.</p>',
                 '<p>Your own trade also moves the price, and the order book refills over the next days.</p></div>')
            st.button("Open the order ticket", key="go_trade", on_click=goto, args=("Trade",))
    with n2:
        with card("nov2"):
            html('<div class="novelty"><div class="num">2</div><h3>Monte Carlo risk, tested on real data</h3>',
                 '<p>1000 possible futures of your portfolio, built from each stock\'s real return, '
                 'volatility and correlation. Not a prediction: a range, with the chance of loss.</p>',
                 '<p>A second page checks the forecast against what really happened.</p></div>')
            c_a, c_b = st.columns(2)
            c_a.button("Risk forecast", key="go_risk", on_click=goto, args=("Risk forecast",))
            c_b.button("Forecast vs actual", key="go_bt", on_click=goto, args=("Forecast vs actual",))

    with card("ov_steps"):
        html('<div class="eyebrow" style="margin-top:0">Quick start</div>',
             '<div class="sec-title">How to use it</div>',
             '<div class="step"><div class="n">1</div><div><b>Press Play or Next day</b>',
             '<span>The real market replays one trading day at a time.</span></div></div>',
             '<div class="step"><div class="n">2</div><div><b>Place a large order on the Trade page</b>',
             '<span>Read the estimate first, then check the fill report and the price impact.</span></div></div>',
             '<div class="step"><div class="n">3</div><div><b>Check the risk</b>',
             '<span>Risk forecast shows the fan of futures. Forecast vs actual shows how well the model did.</span></div></div>')


# ---------- page: market ----------
def watchlist_html(rows):
    body = ""
    for r in rows:
        body += (f'<tr><td><span class="sym">{r["Stock"]}</span></td>'
                 f'<td class="num ltp">{inr(r["LTP"])}</td>'
                 f'<td class="num">{pill(r["Change %"])}</td>'
                 f'<td class="num">{indian(r["Day low"])} – {indian(r["Day high"])}</td>'
                 f'<td class="num">{r["Volume"]:,}</td><td class="num">{r["Avg volume (20d)"]:,}</td></tr>')
    return ('<table class="wl"><thead><tr><th>Stock</th><th class="num">Last price</th>'
            '<th class="num">Change</th><th class="num">Day range</th><th class="num">Volume</th>'
            '<th class="num">Avg volume (20d)</th></tr></thead><tbody>' + body + "</tbody></table>")


def page_market(sim):
    topbar(sim)
    hero("Market · NSE replay", "Market", small=True)
    sim.watchlist = st.multiselect("Watchlist (add or remove stocks)", sim.symbols,
                                   default=[s for s in sim.watchlist if s in sim.symbols],
                                   key="watchlist") or sim.watchlist[:1]
    table = sim.market_table()
    wl = table[table["Stock"].isin(sim.watchlist)]
    with card("watch"):
        html(watchlist_html(wl.to_dict("records")))
        ranked = table.sort_values("Change %", ascending=False)
        top, bot = ranked.iloc[0], ranked.iloc[-1]
        html(f'<div style="margin-top:14px;display:flex;gap:10px;flex-wrap:wrap">'
             f'<span class="muted">Top gainer</span> {pill(top["Change %"], top["Stock"] + " " + format(top["Change %"], "+.2f") + "%")}'
             f'<span class="muted" style="margin-left:12px">Top loser</span> '
             f'{pill(bot["Change %"], bot["Stock"] + " " + format(bot["Change %"], "+.2f") + "%")}</div>')

    with card("chart"):
        c1, c2, c3 = st.columns([1.2, 1, 1.3])
        sym = c1.selectbox("Stock", sim.watchlist, key="chart_sym")
        kind = c2.radio("Style", ["Candles", "Line"], horizontal=True, key="chart_kind")
        span = c3.radio("Range", ["1M", "6M", "1Y", "All"], index=1, horizontal=True, key="chart_span")
        extras = st.multiselect("Indicators", ["SMA 20", "SMA 50", "EMA 20", "Volume", "RSI (14)"],
                                default=["SMA 20", "Volume"], key="chart_extras")
        a = sim.arr[sym]
        html(stats([(f"{sym} last price", inr(sim.ltp(sym)), pill(sim.change_pct(sym))),
                    ("Day high", inr(float(a["H"][sim.i])), None),
                    ("Day low", inr(float(a["L"][sim.i])), None),
                    ("Volume", f"{int(a['V'][sim.i]):,}", None)]))
        show_chart(price_chart(sim, sym, kind, span, extras), key="price_chart")

    with st.expander("Price alerts"):
        a1, a2, a3, a4 = st.columns([1.2, 1, 1, 0.8])
        asym = a1.selectbox("Stock", sim.symbols, key="alert_sym")
        adir = a2.selectbox("Alert when price is", ["above", "below"], key="alert_dir")
        aprice = a3.number_input("Price (₹)", min_value=0.05, value=float(round(sim.ltp(asym), 2)),
                                 step=0.05, key=f"alert_price_{asym}")
        a4.write("")
        if a4.button("Add alert", key="alert_add"):
            sim.add_alert(asym, adir, aprice)
        for k, al in enumerate(sim.alerts):
            r1, r2 = st.columns([4, 1])
            r1.write(f"{'Triggered' if al['triggered'] else 'Waiting'}  ·  {al['symbol']} "
                     f"{al['direction']} {inr(al['price'])}")
            if r2.button("Remove", key=f"alert_rm_{k}"):
                sim.remove_alert(k)
                st.rerun()


# ---------- page: trade ----------
def depth_chart(book, n=8):
    """Order-book ladder: sellers (asks) in red on top, buyers (bids) in green below."""
    d = book.depth(n)
    asks = [(r[2], r[3]) for r in d][::-1]          # highest ask at the top
    bids = [(r[1], r[0]) for r in d]
    labels = [f"{p:,.2f}" for p, _ in asks + bids]
    qty = [q for _, q in asks + bids]
    colors = [ALERT] * len(asks) + [UP] * len(bids)
    fig = go.Figure(go.Bar(x=qty, y=labels, orientation="h", marker_color=colors, opacity=0.85,
                           text=[f"{q:,}" for q in qty], textposition="outside", cliponaxis=False,
                           hovertemplate="₹%{y}<br>%{x:,} shares<extra></extra>"))
    fig.update_yaxes(type="category", autorange="reversed")
    fig.update_xaxes(showgrid=False, showticklabels=False, range=[0, max(qty) * 1.25])
    fig.update_layout(height=360, margin=dict(l=10, r=40, t=10, b=10), showlegend=False, bargap=0.25)
    return fig


def page_trade(sim):
    topbar(sim)
    hero("Order ticket · novelty 1", "Trade", small=True)
    left, right = st.columns([1, 1])

    with left:
        with card("ticket"):
            sym = st.selectbox("Stock", sim.symbols, key="trade_sym")
            book = sim.books[sym]
            side = st.radio("Side", ["BUY", "SELL"], horizontal=True, key="trade_side")
            types = ["Market", "Limit"] + (["Stop-loss"] if side == "SELL" else [])
            otype_label = st.radio("Order type", types, horizontal=True, key="trade_type")
            otype = {"Market": "MARKET", "Limit": "LIMIT", "Stop-loss": "SL"}[otype_label]
            qty = st.number_input("Quantity", min_value=1, value=10, step=1, key="trade_qty")
            price = trigger = None
            if otype == "LIMIT":
                price = st.number_input("Limit price (₹)", min_value=0.05, value=float(book.ltp),
                                        step=0.05, format="%.2f", key=f"trade_limit_{sym}")
            if otype == "SL":
                trigger = st.number_input("Trigger price (₹)", min_value=0.05,
                                          value=float(round(book.ltp * 0.95, 2)), step=0.05,
                                          format="%.2f", key=f"trade_trigger_{sym}")
            held = sim.portfolio.quantity(sym)
            mode_name = next((k for k, v in LIQUIDITY_MODES.items() if v == sim.liquidity), "custom")
            tip = max(1, int(min(0.5 * book.visible_quantity("BUY"), 0.8 * sim.portfolio.cash / book.ltp)))
            st.markdown(f'<p class="muted">You hold <b>{held}</b> shares of {sym} · cash '
                        f'<b>{inr(sim.portfolio.cash)}</b> · liquidity: {mode_name}.<br>'
                        f'Tip: try about <b>{tip:,}</b> shares to see the order book get used up.</p>',
                        unsafe_allow_html=True)
            est_box = st.container()
            clicked = st.button(f"{side} {int(qty)} {sym}", type="primary", key="trade_go",
                                width="stretch") if _supports_width() else \
                st.button(f"{side} {int(qty)} {sym}", type="primary", key="trade_go")

            if clicked:
                before = sim.ltp(sym)
                result = sim.place_order(sym, side, int(qty), otype, price, trigger)
                st.session_state.last_trade = {"result": result, "symbol": sym, "side": side,
                                               "before": before, "after": sim.ltp(sym)}
                st.rerun()

            with est_box:                                   # ESTIMATE BEFORE YOU CONFIRM
                html('<div class="eyebrow">Estimate before you confirm</div>')
                lim = price if otype == "LIMIT" else None
                res, fee = sim.estimate(sym, side, int(qty), otype, lim)
                if otype == "SL":
                    st.info(f"Waits until {sym} falls to {inr(trigger)}, then sells at market "
                            f"(slippage applies at that point).")
                elif res.filled == 0:
                    st.info("Nothing can execute right now at this price. The order would wait in the "
                            "book until the price reaches your limit.")
                else:
                    total = res.notional + fee if side == "BUY" else res.notional - fee
                    html(stats([("Average price", inr(res.avg_price), None),
                                ("Slippage / share", f"₹{res.slippage_per_share:,.2f}",
                                 f"{res.slippage_bps:.1f} bps"),
                                ("Total slippage", inr(res.slippage_total), None)]))
                    st.markdown(f'<p class="muted">Charges {inr(fee)} · '
                                f'{"total cost" if side == "BUY" else "you receive"} '
                                f'<b>{inr(total)}</b></p>', unsafe_allow_html=True)
                    if res.remaining:
                        st.warning(f"Only {res.filled} of {int(qty)} shares are available right now. "
                                   f"The rest would wait for the order book to refill.")

    with right:
        with card("depth"):
            html('<div class="eyebrow" style="margin-top:0">Market depth</div>',
                 f'<div class="sec-title">{sym} · last price {inr(book.ltp)}</div>')
            show_chart(depth_chart(book), key="depth")
            st.markdown(f'<p class="muted">Red: shares offered for sale at each price. Green: shares '
                        f'wanted by buyers. Visible in the book: {book.visible_quantity("BUY"):,} '
                        f'to buy from, {book.visible_quantity("SELL"):,} to sell into (20 levels).</p>',
                        unsafe_allow_html=True)

    last = st.session_state.get("last_trade")
    if last:
        res = last["result"]
        with card("fill"):
            html('<div class="eyebrow" style="margin-top:0">Fill report</div>',
                 '<div class="sec-title">Last order</div>')
            if not res["ok"]:
                st.error(res["message"])
            else:
                st.success(res["message"])
                fill = res["fill"]
                if fill is not None and fill.filled:
                    html(stats([("Filled", f"{fill.filled} / {fill.requested}", None),
                                ("Average price", inr(fill.avg_price), f"shown price {inr(fill.ref_price)}"),
                                ("Slippage", inr(fill.slippage_total), f"{fill.slippage_bps:.1f} bps"),
                                ("Price impact", f"{last['after'] - last['before']:+,.2f}",
                                 f"{inr(last['before'])} → {inr(last['after'])}")]))
                    rows = [{"Price": p, "Quantity": q, "Value": p * q} for p, q in fill.fills]
                    show_table(pd.DataFrame(rows).style.format(
                        {"Price": "{:,.2f}", "Quantity": "{:,}", "Value": "{:,.2f}"}))
                    st.markdown(f'<p class="muted">Charges {inr(charges(last["side"], fill.notional)["total"])}. '
                                'A basic simulator would have filled everything at the shown price.</p>',
                                unsafe_allow_html=True)

    with card("open"):
        html('<div class="eyebrow" style="margin-top:0">Waiting in the market</div>',
             '<div class="sec-title">Open orders</div>')
        open_orders = sim.portfolio.open_orders()
        if not open_orders:
            st.markdown('<p class="muted">No open orders.</p>', unsafe_allow_html=True)
        else:
            df = pd.DataFrame([{"ID": o.id, "Stock": o.symbol, "Side": o.side, "Type": o.otype,
                                "Qty": o.qty, "Filled": o.filled, "Limit": o.price,
                                "Trigger": o.trigger, "Status": o.status} for o in open_orders])
            show_table(df)
            def _cancel_order_cb():
                oid = st.session_state.get("cancel_id")
                if oid is not None:
                    sim.cancel_order(oid)

            c1, c2 = st.columns([2, 1])
            c1.selectbox("Cancel order", [o.id for o in open_orders], key="cancel_id")
            c2.write("")
            c2.button("Cancel", key="cancel_go", on_click=_cancel_order_cb)


def _supports_width():
    """True when st.button accepts width='stretch' (newer Streamlit)."""
    import inspect
    return "width" in inspect.signature(st.button).parameters


# ---------- page: portfolio ----------
def page_portfolio(sim):
    topbar(sim)
    hero("Holdings · funds · risk", "Portfolio", small=True)
    pf, prices = sim.portfolio, sim.prices()
    rows = pf.holdings_rows(prices)
    invested = sum(r["Invested"] for r in rows)
    hv = pf.holdings_value(prices)
    total = pf.cash + hv

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total value", inr(total, 0), f"{(total / sim.start_cash - 1) * 100:+.2f}% overall")
    m2.metric("Cash", inr(pf.cash, 0))
    m3.metric("Invested", inr(invested, 0))
    m4.metric("Unrealised P&L", inr(hv - invested, 0))
    m5, m6, m7, m8 = st.columns(4)
    m5.metric("Realised P&L", inr(pf.realized_pnl))
    m6.metric("Charges paid", inr(pf.total_charges))
    m7.metric("Slippage cost so far", inr(pf.total_slippage),
              help="Extra paid (or less received) because of order-book depth. A basic simulator shows ₹0.")
    risk = sim.risk_stats()
    m8.metric("Volatility (annual)", f"{risk['volatility_pct']:.1f}%",
              f"max drawdown {risk['max_drawdown_pct']:.1f}%", delta_color="off")

    with card("holdings"):
        html('<div class="eyebrow" style="margin-top:0">What you own</div><div class="sec-title">Holdings</div>')
        if rows:
            df = pd.DataFrame(rows)
            show_table(df, style_pnl(df, ["P&L", "P&L %"]).format(
                {"Avg price": "{:,.2f}", "LTP": "{:,.2f}", "Invested": "{:,.2f}",
                 "Current value": "{:,.2f}", "P&L": "{:+,.2f}", "P&L %": "{:+.2f}"}))
        else:
            st.markdown('<p class="muted">You do not hold any shares yet. Go to the Trade page to buy some.</p>',
                        unsafe_allow_html=True)

    c1, c2 = st.columns([1, 2])
    with c1:
        with card("alloc"):
            html('<div class="eyebrow" style="margin-top:0">Spread</div><div class="sec-title">Allocation</div>')
            labels = [r["Stock"] for r in rows] + ["Cash"]
            values = [r["Current value"] for r in rows] + [pf.cash]
            fig = go.Figure(go.Pie(labels=labels, values=values, hole=0.6, sort=False,
                                   marker=dict(colors=[INK, LIME, VOLT, EMBER, "#bbb", "#ddd"][:len(labels)])))
            fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0),
                              legend=dict(orientation="h", y=-0.05))
            show_chart(fig, key="alloc")
    with c2:
        with card("value"):
            html('<div class="eyebrow" style="margin-top:0">Performance</div>',
                 '<div class="sec-title">Portfolio value vs Nifty 50</div>')
            h = sim.history_df()
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=h["date"], y=h["value"], name="Your portfolio",
                                     line=dict(color=INK, width=2.5)))
            if h["benchmark"].notna().any():
                fig.add_trace(go.Scatter(x=h["date"], y=h["benchmark"], name="Nifty 50 (same start)",
                                         line=dict(color=GREY, width=1.5, dash="dot")))
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
                              legend=dict(orientation="h", y=1.12))
            show_chart(fig, key="value_line")

    with card("history"):
        tab1, tab2, tab3 = st.tabs(["Orders", "Trades", "Events"])
        with tab1:
            if pf.orders:
                odf = pd.DataFrame([o.to_dict() for o in pf.orders])[
                    ["id", "date", "symbol", "side", "otype", "qty", "filled", "price", "trigger",
                     "status", "note"]]
                show_table(odf.iloc[::-1])
            else:
                st.caption("No orders yet.")
        with tab2:
            if pf.transactions:
                tdf = pd.DataFrame(pf.transactions)
                show_table(tdf.iloc[::-1])
                st.download_button("Export transactions (CSV)", tdf.to_csv(index=False).encode(),
                                   file_name="transactions.csv", mime="text/csv", key="export_csv")
            else:
                st.caption("No trades yet.")
        with tab3:
            for line in reversed(sim.event_log[-50:]):
                st.write(line)
            if not sim.event_log:
                st.caption("Fills, stop-loss triggers and alerts will appear here.")


# ---------- page: Monte Carlo risk forecast ----------
def page_risk(sim):
    topbar(sim)
    hero("Monte Carlo · novelty 2", "Risk forecast", small=True)
    st.markdown('<p class="muted" style="max-width:760px">Not a prediction. It simulates thousands of '
                'possible futures using each stock\'s real average return, volatility and correlation, '
                'and shows the range they cover.</p>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    horizon = c1.selectbox("Forecast horizon", [30, 60, 90], key="mc_h",
                           format_func=lambda d: f"{d} trading days")
    n_paths = c2.selectbox("Simulated futures", [500, 1000, 2000], index=1, key="mc_n")
    window = c3.selectbox("Learn from the last", ["1 year", "3 years", "All history"], index=1, key="mc_w")
    correlated = c4.toggle("Correlated stocks", value=True, key="mc_corr",
                           help="Uses the real correlation between the stocks (Cholesky decomposition).")

    pf, prices = sim.portfolio, sim.prices()
    if pf.holdings:
        syms = list(pf.holdings)
        qty = np.array([pf.holdings[s].qty for s in syms], dtype=float)
        cash = pf.cash
    else:
        st.info("You do not hold shares yet, so this shows an example: equal money in every stock.")
        syms = list(sim.symbols)
        qty = np.array([(sim.start_cash / len(syms)) / prices[s] for s in syms])
        cash = 0.0
    current = float((qty * np.array([prices[s] for s in syms])).sum() + cash)

    hist = sim.close_df[syms].iloc[:sim.i + 1]            # only the past: no look-ahead
    n = {"1 year": 252, "3 years": 756, "All history": len(hist)}[window]
    hist = hist.tail(n)
    if len(hist) < 60:
        st.warning("Not enough history before this date to calibrate the model (need 60 days).")
        return
    cal = mc.calibrate(hist)
    s0 = np.array([prices[s] for s in syms])
    paths = mc.simulate_paths(s0, cal["mu"], cal["cov"], horizon, n_paths, correlated, seed=42)
    values = mc.portfolio_paths(paths, qty, cash)
    b = mc.bands(values)
    summ = mc.risk_summary(values, current)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Chance of loss", f"{summ['prob_loss'] * 100:.0f}%", "ends below today", delta_color="off")
    k2.metric("Median outcome", inr(summ["median"], 0), f"{(summ['median'] / current - 1) * 100:+.1f}%")
    k3.metric("Bad case (worst 5%)", inr(summ["p5"], 0), f"{(summ['p5'] / current - 1) * 100:+.1f}%")
    k4.metric("Good case (best 5%)", inr(summ["p95"], 0), f"{(summ['p95'] / current - 1) * 100:+.1f}%")

    with card("fan"):
        html('<div class="eyebrow" style="margin-top:0">Possible futures</div>',
             f'<div class="sec-title">Portfolio value over the next {horizon} trading days</div>')
        st.markdown(f'<p>There is a 90% chance your portfolio ends between <b>{inr(summ["p5"])}</b> and '
                    f'<b>{inr(summ["p95"])}</b>, and a <b>{summ["prob_loss"] * 100:.0f}%</b> chance it ends '
                    f'below today\'s {inr(current)}.</p>', unsafe_allow_html=True)
        x = pd.bdate_range(sim.today, periods=horizon + 1)
        pick = np.random.default_rng(0).choice(n_paths, size=25, replace=False)
        show_chart(fan_chart(x, b, current=current, samples=values[pick]), key="fan")
        st.markdown(f'<p class="muted">Average loss in the worst 5% of futures: {inr(summ["cvar_loss"])} '
                    f'(expected shortfall). Calibrated on {len(hist)} trading days of real history.</p>',
                    unsafe_allow_html=True)

    with st.expander("Model inputs measured from real history"):
        info = pd.DataFrame({"Stock": syms,
                             "Avg yearly return %": (np.exp(cal["ann_return"]) - 1) * 100,
                             "Yearly volatility %": cal["ann_vol"] * 100})
        show_table(info.style.format({"Avg yearly return %": "{:.1f}", "Yearly volatility %": "{:.1f}"}))
        if len(syms) > 1:
            fig = go.Figure(go.Heatmap(z=cal["corr"], x=syms, y=syms, zmin=-1, zmax=1,
                                       colorscale="RdBu", text=np.round(cal["corr"], 2),
                                       texttemplate="%{text}"))
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10),
                              title="Correlation of daily returns")
            show_chart(fig, key="corr")


# ---------- page: forecast vs actual ----------
def page_backtest(sim):
    topbar(sim)
    hero("Validation · novelty 2", "Forecast vs actual", small=True)
    st.markdown('<p class="muted" style="max-width:780px">The model learns only from data up to a '
                '"train until" date. It forecasts the period after that, and the REAL prices are drawn on '
                'top to see how it did. This page uses the full history and is independent of the replay '
                'clock.</p>', unsafe_allow_html=True)
    close = sim.close_df
    default_end = pd.Timestamp(data.TRAIN_END)
    if len(close[close.index > default_end]) < 60:
        default_end = close.index[int(len(close) * 0.7)]
    c1, c2, c3, c4 = st.columns(4)
    train_end = c1.date_input("Train until", value=default_end.date(), min_value=close.index[80].date(),
                              max_value=close.index[-30].date(), key="bt_end")
    horizon = c2.selectbox("Test period", [60, 120, 250, 500], index=2, key="bt_h",
                           format_func=lambda d: f"{d} trading days")
    n_paths = c3.selectbox("Simulated futures", [500, 1000, 2000], index=1, key="bt_n")
    correlated = c4.toggle("Correlated stocks", value=True, key="bt_corr")

    try:
        bt = mc.run_backtest(close, pd.Timestamp(train_end), horizon, n_paths, correlated, seed=42)
    except ValueError as e:
        st.warning(str(e))
        return

    cal = bt["calibration"]
    rows = []
    for i, name in enumerate(close.columns):
        r = bt["per_stock"][name]
        rows.append({"Stock": name, "Return %/yr": f"{(np.exp(cal['ann_return'][i]) - 1) * 100:.1f}",
                     "Volatility %/yr": f"{cal['ann_vol'][i] * 100:.1f}",
                     "Days in range %": f"{r['coverage'] * 100:.1f}",
                     "Ended in range": "Yes" if r["final_inside"] else "No",
                     "End error %": f"{r['final_error_pct']:+.1f}", "Avg error %": f"{r['mape']:.1f}"})
    p = bt["portfolio"]
    rows.append({"Stock": "Equal-weight portfolio", "Return %/yr": "-", "Volatility %/yr": "-",
                 "Days in range %": f"{p['coverage'] * 100:.1f}",
                 "Ended in range": "Yes" if p["final_inside"] else "No",
                 "End error %": f"{p['final_error_pct']:+.1f}", "Avg error %": f"{p['mape']:.1f}"})
    df = pd.DataFrame(rows)
    avg_cov = np.mean([bt["per_stock"][s]["coverage"] for s in close.columns]) * 100

    k1, k2, k3 = st.columns(3)
    k1.metric("Days reality stayed in range", f"{avg_cov:.0f}%", "ideal is about 90%", delta_color="off")
    k2.metric("Trained on", f"{bt['n_train']} days", f"{bt['train_start'].date()} → {bt['train_end'].date()}",
              delta_color="off")
    k3.metric("Tested on", f"{bt['n_test']} days", f"{bt['test_start'].date()} → {bt['test_end'].date()}",
              delta_color="off")

    with card("bt_table"):
        html('<div class="eyebrow" style="margin-top:0">Scorecard</div><div class="sec-title">How the forecast did</div>')
        show_table(df)
        st.markdown('<p class="muted"><b>Days in range</b>: how often the real price stayed inside the '
                    'forecast 90% range (ideal: about 90%). <b>End error</b>: median forecast vs real price on '
                    'the last day. Sudden shocks (a crash, a news event) are not in the model, which is why '
                    'reality sometimes leaves the range.</p>', unsafe_allow_html=True)

    with card("bt_chart"):
        choice = st.selectbox("Show chart for", list(close.columns) + ["Equal-weight portfolio"], key="bt_pick")
        r = p if choice == "Equal-weight portfolio" else bt["per_stock"][choice]
        b = {5: r["p5"], 50: r["p50"], 95: r["p95"]}
        unit = "Portfolio value (₹)" if choice == "Equal-weight portfolio" else f"{choice} price (₹)"
        show_chart(fan_chart(r["dates"], b, actual=r["actual"], y_title=unit), key="bt_chart")
        st.markdown(f'<p class="muted">Real prices stayed inside the range on {r["coverage"] * 100:.0f}% of days · '
                    f'median forecast was {r["final_error_pct"]:+.1f}% away from the real price at the end.</p>',
                    unsafe_allow_html=True)


# ---------- page: comparison ----------
def page_compare(sim):
    topbar(sim)
    hero("This dashboard vs existing apps", "Comparison", small=True)

    c1, c2, c3 = st.columns(3)
    sym = c1.selectbox("Stock", sim.symbols, key="cmp_sym")
    side = c2.radio("Side", ["BUY", "SELL"], horizontal=True, key="cmp_side")
    book = sim.books[sym]
    visible = book.visible_quantity("SELL" if side == "SELL" else "BUY")
    qty = c3.number_input("Quantity", min_value=1, value=max(1, int(visible * 0.5)), step=1,
                          key=f"cmp_qty_{sym}")
    app = typical_app_fill(side, int(qty), book.ltp)
    ours = book.estimate(side, int(qty))

    a, b = st.columns(2)
    with a:
        with card("cmp_typical"):
            html('<div class="eyebrow" style="margin-top:0">Typical simulator or basic app</div>',
                 '<div class="sec-title">Everything at one price</div>',
                 stats([("Average price", inr(app.avg_price), None), ("Slippage", inr(0.0), None)]))
            st.markdown('<p class="muted">The whole order fills at the one displayed price, however large it is.</p>',
                        unsafe_allow_html=True)
    with b:
        with card("cmp_ours"):
            html('<div class="eyebrow" style="margin-top:0">This dashboard (order book)</div>',
                 '<div class="sec-title">Filled level by level</div>',
                 stats([("Average price", inr(ours.avg_price) if ours.filled else "-",
                         f"{inr(ours.avg_price - app.avg_price)} per share vs shown price" if ours.filled else None),
                        ("Slippage", inr(ours.slippage_total), f"{ours.slippage_bps:.1f} bps")]))
            st.markdown(f'<p class="muted">Filled {ours.filled} of {int(qty)} shares across '
                        f'{len(ours.fills)} price levels.</p>', unsafe_allow_html=True)
    if ours.fills:
        with st.expander("See the fill, level by level"):
            show_table(pd.DataFrame([{"Price": p, "Quantity": q} for p, q in ours.fills]).style.format(
                {"Price": "{:,.2f}", "Quantity": "{:,}"}))

    with card("cmp_curve"):
        html('<div class="eyebrow" style="margin-top:0">Cost of size</div>',
             '<div class="sec-title">How slippage grows with order size</div>')
        sizes = np.unique(np.round(np.geomspace(1, max(2, visible * 1.5), 30)).astype(int))
        curve = slippage_curve(book, side, sizes)
        cx = [q * book.ltp for q, _, _, _ in curve]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=cx, y=[c[2] for c in curve], mode="lines+markers", name="This dashboard",
                                 line=dict(color=INK, width=2.5), marker=dict(color=LIME, size=7,
                                                                              line=dict(color=INK, width=1))))
        fig.add_trace(go.Scatter(x=cx, y=[0] * len(cx), mode="lines", name="Typical simulator",
                                 line=dict(color=GREY, dash="dash")))
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10),
                          xaxis_title="Order value (₹, log scale)", yaxis_title="Slippage (basis points)",
                          xaxis_type="log", hovermode="x unified", legend=dict(orientation="h", y=1.12))
        show_chart(fig, key="slip_curve")
        st.markdown('<p class="muted">1 basis point = 0.01%. Small orders barely move the price; large orders '
                    'cost much more per share. In a deep large-cap book, retail-size orders show little '
                    'slippage; it matters for large orders and thinly traded stocks (use the Thin or '
                    'Illiquid setting to see it).</p>', unsafe_allow_html=True)

# ---------- main ----------
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
sim = get_sim()
page = sidebar(sim)
if st.session_state.pop("reached_data_end_notice", False):
    st.warning("Reached the end of the data. The final historical session has been closed.")

for ev in sim.new_events:
    st.toast(ev)
sim.new_events = []

{"Overview": page_overview, "Market": page_market, "Trade": page_trade, "Portfolio": page_portfolio,
 "Risk forecast": page_risk, "Forecast vs actual": page_backtest, "Comparison": page_compare}[page](sim)

# auto-play: advance one day, wait, redraw
if st.session_state.playing:
    if sim.at_end:
        # Invoke the simulator once at the final index so it expires remaining INTRADAY
        # orders and applies the configured end-of-session square-off policy. Rerun so the
        # just-closed portfolio state is rendered, then show the end notice on that rerun.
        sim.tick()
        st.session_state.playing = False
        st.session_state["reached_data_end_notice"] = True
        st.rerun()
    else:
        time.sleep(SPEEDS[st.session_state.get("speed", "Normal (1 s)")])
        sim.tick()
        st.rerun()
