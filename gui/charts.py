"""
gui/charts.py - Plotly chart builders styled for Sleek True Black and White with Green accents.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import indicators
from gui.theme import DARK_MUTED, DARK_TEXT, GREEN, LIGHT_CARD, LIGHT_MUTED, LIGHT_TEXT, RED
from orderbook import slippage_curve


def apply_theme_layout(fig, is_dark=True):
    font_color = DARK_TEXT if is_dark else LIGHT_TEXT
    grid_color = "rgba(255, 255, 255, 0.07)" if is_dark else "rgba(0, 0, 0, 0.07)"
    bg_color = "rgba(0,0,0,0)"

    fig.update_layout(
        font=dict(family="Plus Jakarta Sans, sans-serif", size=12, color=font_color),
        hoverlabel=dict(
            bgcolor="#202631" if is_dark else LIGHT_CARD,
            bordercolor="#64748B",
            font=dict(color=font_color, size=12),
        ),
        legend_font_color=font_color,
        modebar=dict(
            bgcolor=bg_color,
            color=DARK_MUTED if is_dark else LIGHT_MUTED,
            activecolor=font_color,
        ),
        paper_bgcolor=bg_color,
        plot_bgcolor=bg_color,
        margin=dict(l=10, r=10, t=25, b=10),
    )
    fig.update_xaxes(
        gridcolor=grid_color,
        zerolinecolor=grid_color,
        linecolor=grid_color,
        tickfont=dict(color=font_color, size=11),
        automargin=True
    )
    fig.update_yaxes(
        gridcolor=grid_color,
        zerolinecolor=grid_color,
        linecolor=grid_color,
        tickfont=dict(color=font_color, size=11),
        automargin=True
    )
    return fig

def candlestick_chart(sim, sym, kind="Candles", span="6M", extras=None, is_dark=True):
    if extras is None:
        extras = ["Volume", "SMA 20"]

    df = sim.history_frame(sym)
    if df.empty:
        return apply_theme_layout(go.Figure(), is_dark)

    close = df["Close"]
    overlays = {}
    if "SMA 20" in extras:
        overlays["SMA 20"] = indicators.sma(close, 20)
    if "SMA 50" in extras:
        overlays["SMA 50"] = indicators.sma(close, 50)
    if "EMA 20" in extras:
        overlays["EMA 20"] = indicators.ema(close, 20)

    rsi_series = indicators.rsi(close) if "RSI (14)" in extras else None
    show_vol = "Volume" in extras
    show_rsi = rsi_series is not None

    span_map = {"1M": 21, "3M": 63, "6M": 126, "1Y": 252, "All": len(df)}
    n = span_map.get(span, 126)
    view = df.tail(n)

    heights = [0.65] + ([0.18] if show_vol else []) + ([0.17] if show_rsi else [])
    heights = [h / sum(heights) for h in heights]
    fig = make_subplots(rows=len(heights), cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=heights)

    # Main Price Trace (ensure x is string for JSON serialization)
    x_dates = [str(d.date()) if hasattr(d, "date") else str(d) for d in view.index]

    if kind == "Candles":
        fig.add_trace(go.Candlestick(
            x=x_dates, open=view["Open"], high=view["High"], low=view["Low"], close=view["Close"],
            name=sym, increasing_line_color=GREEN, decreasing_line_color=RED,
            increasing_fillcolor=GREEN, decreasing_fillcolor=RED,
        ), row=1, col=1)
    else:
        fig.add_trace(go.Scatter(
            x=x_dates, y=view["Close"], mode="lines", name=sym,
            line=dict(color=DARK_TEXT if is_dark else LIGHT_TEXT, width=2)
        ), row=1, col=1)

    colors = ["#F59E0B", "#06B6D4", "#A855F7"]
    for idx, (name, s) in enumerate(overlays.items()):
        fig.add_trace(go.Scatter(
            x=x_dates, y=s.reindex(view.index), mode="lines", name=name,
            line=dict(width=1.5, color=colors[idx % len(colors)])
        ), row=1, col=1)

    # LTP reference line
    ltp_val = sim.ltp(sym)
    fig.add_hline(
        y=ltp_val, line_dash="dash", line_color="#A1A1AA", row=1, col=1,
        annotation_text=f"LTP ₹{ltp_val:,.2f}", annotation_position="top right",
        annotation_font_color=DARK_TEXT if is_dark else LIGHT_TEXT,
    )

    curr_row = 2
    if show_vol:
        up = view["Close"] >= view["Open"]
        fig.add_trace(go.Bar(
            x=x_dates, y=view["Volume"], name="Volume",
            marker_color=[GREEN if u else RED for u in up], opacity=0.85
        ), row=curr_row, col=1)
        curr_row += 1

    if show_rsi:
        fig.add_trace(go.Scatter(
            x=x_dates, y=rsi_series.reindex(view.index), name="RSI (14)",
            line=dict(color="#F59E0B", width=1.5)
        ), row=curr_row, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color=RED, opacity=0.7, row=curr_row, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color=GREEN, opacity=0.7, row=curr_row, col=1)
        fig.update_yaxes(range=[0, 100], row=curr_row, col=1)

    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_layout(
        height=480,
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        legend=dict(orientation="h", y=1.05, x=0, bgcolor="rgba(0,0,0,0)")
    )
    return apply_theme_layout(fig, is_dark)

def depth_ladder_chart(book, is_dark=True):
    """Cumulative Market Depth stair-step chart."""
    bpx, bq = book._levels("SELL")  # Bids
    apx, aq = book._levels("BUY")   # Asks

    cum_bq = np.cumsum(bq)
    cum_aq = np.cumsum(aq)

    fig = go.Figure()
    # Bids (Green)
    fig.add_trace(go.Scatter(
        x=bpx, y=cum_bq, mode="lines", name="Bids (Buy Demand)",
        line=dict(color=GREEN, width=2, shape="hv"),
        fill="tozeroy", fillcolor="rgba(16, 185, 129, 0.2)"
    ))
    # Asks (Red)
    fig.add_trace(go.Scatter(
        x=apx, y=cum_aq, mode="lines", name="Asks (Sell Supply)",
        line=dict(color=RED, width=2, shape="hv"),
        fill="tozeroy", fillcolor="rgba(239, 68, 68, 0.2)"
    ))

    fig.update_layout(
        height=280,
        xaxis_title="Price (₹)",
        yaxis_title="Cumulative Depth (Shares)",
        hovermode="x unified",
        legend=dict(orientation="h", y=1.1, x=0)
    )
    return apply_theme_layout(fig, is_dark)

def portfolio_performance_chart(sim, is_dark=True):
    h = sim.history_df()
    fig = go.Figure()
    if len(h) < 2:
        fig.add_annotation(
            text="Advance the replay clock (Next Day or Play) to view performance",
            font=dict(color=DARK_MUTED if is_dark else LIGHT_MUTED, size=13), showarrow=False
        )
        return apply_theme_layout(fig, is_dark)

    has_bench = h["benchmark"].notna().any()
    x_dates = [str(d.date()) if hasattr(d, "date") else str(d) for d in h["date"]]

    # Clean portfolio line in crisp Green
    fig.add_trace(go.Scatter(
        x=x_dates, y=h["value"], name="Your Portfolio",
        line=dict(color=GREEN, width=2.5)
    ))
    if has_bench:
        fig.add_trace(go.Scatter(
            x=x_dates, y=h["benchmark"], name="Nifty 50 Benchmark",
            line=dict(color=DARK_TEXT if is_dark else LIGHT_TEXT, width=1.5, dash="dash")
        ))

    # CRITICAL FIX: Dynamically bound y-axis so fluctuations are clearly visible
    lo = float(min(h["value"].min(), h["benchmark"].min() if has_bench else 1e18))
    hi = float(max(h["value"].max(), h["benchmark"].max() if has_bench else 0))
    span = max(1.0, hi - lo)
    pad = max(span * 0.15, hi * 0.003)
    fig.update_yaxes(range=[lo - pad, hi + pad])

    fig.update_layout(
        height=320,
        hovermode="x unified",
        legend=dict(orientation="h", y=1.12, x=0)
    )
    return apply_theme_layout(fig, is_dark)

def allocation_donut(sim, is_dark=True):
    pf, prices = sim.portfolio, sim.prices()
    rows = pf.holdings_rows(prices)
    labels = [r["Stock"] for r in rows] + ["Cash"]
    values = [r["Current value"] for r in rows] + [pf.cash]
    colors = [GREEN, "#CBD5E1", "#38BDF8", "#F59E0B", "#C4B5FD", "#94A3B8"]

    fig = go.Figure(data=[go.Pie(
        labels=labels, values=values, hole=0.6,
        marker=dict(colors=colors[:len(labels)], line=dict(color="#0C0C0C" if is_dark else LIGHT_CARD, width=2)),
        textinfo="label+percent", textposition="inside", insidetextfont=dict(color=LIGHT_TEXT)
    )])
    fig.update_layout(
        height=300,
        margin=dict(l=10, r=10, t=10, b=10),
        legend=dict(orientation="h", y=-0.1, x=0)
    )
    return apply_theme_layout(fig, is_dark)

def fan_chart(x, b, current=None, actual=None, samples=None, y_title="Portfolio value (₹)", is_dark=True):
    fig = go.Figure()
    x_dates = [str(d.date()) if hasattr(d, "date") else str(d) for d in x]

    if samples is not None:
        for s in samples:
            fig.add_trace(go.Scatter(
                x=x_dates, y=s, mode="lines", showlegend=False, hoverinfo="skip",
                line=dict(width=0.6, color="rgba(255, 255, 255, 0.18)" if is_dark else "rgba(15, 23, 42, 0.20)")
            ))

    # 5-95% outer band
    fig.add_trace(go.Scatter(x=x_dates, y=b[5], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=x_dates, y=b[95], mode="lines", line=dict(width=0), fill="tonexty",
        fillcolor="rgba(16, 185, 129, 0.12)", name="90% Confidence Interval"
    ))

    # 25-75% inner band
    if 25 in b and 75 in b:
        fig.add_trace(go.Scatter(x=x_dates, y=b[25], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            x=x_dates, y=b[75], mode="lines", line=dict(width=0), fill="tonexty",
            fillcolor="rgba(16, 185, 129, 0.22)", name="50% Interquartile Range"
        ))

    # Median path
    if 50 in b:
        fig.add_trace(go.Scatter(
            x=x_dates, y=b[50], mode="lines", name="Median Forecast",
            line=dict(color=DARK_TEXT if is_dark else LIGHT_TEXT, width=2.5)
        ))

    # Current reference line
    if current is not None:
        fig.add_hline(
            y=current, line_dash="dot", line_color="#A1A1AA",
            annotation_text=f"Today ₹{current:,.0f}", annotation_font_color=DARK_TEXT if is_dark else LIGHT_TEXT,
        )

    # Real historical actual line (for Forecast vs Actual)
    if actual is not None:
        fig.add_trace(go.Scatter(
            x=x_dates, y=actual, mode="lines+markers", name="Actual Reality",
            line=dict(color="#F59E0B", width=2.5),
            marker=dict(size=4, color="#F59E0B")
        ))

    fig.update_layout(
        height=380,
        yaxis_title=y_title,
        hovermode="x unified",
        legend=dict(orientation="h", y=1.08, x=0)
    )
    return apply_theme_layout(fig, is_dark)

def stock_prediction_chart(history, forecast, is_dark=True, price_type="Close"):
    fig = go.Figure()
    fig.add_scatter(x=history.index.strftime("%Y-%m-%d").tolist(), y=history.tolist(), mode="lines",
                    name=f"Historical {price_type.lower()}", line=dict(color="#5595dd"))
    dates = forecast["dates"].strftime("%Y-%m-%d").tolist()
    low, median, high = forecast["open_curves" if price_type == "Open" else "curves"]
    for name, values, fill in [("Lower 5%", low, None), ("Upper 95%", high, "tonexty")]:
        fig.add_scatter(x=dates, y=values.tolist(), name=name, mode="lines",
                        line=dict(color=GREEN, width=1), fill=fill, fillcolor="rgba(16,185,129,0.18)")
    fig.add_scatter(x=dates, y=median.tolist(), name="Projected median", mode="lines",
                    line=dict(color=GREEN, width=2, dash="dash"))
    fig.add_vline(x=dates[0], line_dash="dot", line_color="#888888", line_width=1)
    fig.update_traces(hovertemplate="₹%{y:,.2f}")
    fig.update_layout(height=400, hovermode="x unified", yaxis_title=f"Adjusted {price_type.lower()} (₹)",
                      legend=dict(orientation="h", y=-0.18))
    return apply_theme_layout(fig, is_dark)


def correlation_heatmap(syms, corr, is_dark=True):
    fig = go.Figure(data=go.Heatmap(
        z=corr, x=syms, y=syms, zmin=-1, zmax=1,
        colorscale=[(0, "#7DD3FC"), (0.5, "#E2E8F0"), (1, "#FDA4AF")],
        text=np.round(corr, 2), texttemplate="%{text}", textfont=dict(color=LIGHT_TEXT),
        colorbar=dict(title="Corr")
    ))
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10))
    return apply_theme_layout(fig, is_dark)

def slippage_curve_chart(book, side, quantities, is_dark=True):
    curve = slippage_curve(book, side, quantities)
    cx = [q * book.ltp for q, _, _, _ in curve]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=cx, y=[c[2] for c in curve], mode="lines+markers", name="TradeSim (Order Book)",
        line=dict(color=GREEN, width=2.5), marker=dict(color=GREEN, size=6)
    ))
    fig.add_trace(go.Scatter(
        x=cx, y=[0] * len(cx), mode="lines", name="Typical Simulators (Zero Slippage)",
        line=dict(color=DARK_TEXT if is_dark else LIGHT_TEXT, dash="dash", width=1.5)
    ))
    fig.update_layout(
        height=340,
        xaxis_title="Order Value (₹, log scale)",
        yaxis_title="Slippage (Basis Points)",
        xaxis_type="log",
        hovermode="x unified",
        legend=dict(orientation="h", y=1.12, x=0)
    )
    return apply_theme_layout(fig, is_dark)
