"""Public, read-only walkthrough using the bundled market data."""

from html import escape
import json
from pathlib import Path

from nicegui import ui

import montecarlo
from gui.state import get_shared_market_data, inr


def render(signed_in=False):
    ui.dark_mode(True)
    assets = Path(__file__).resolve().parent.parent
    ui.add_head_html("<style>" + (assets / "tour.css").read_text(encoding="utf-8") + "</style>")
    stocks, _ = get_shared_market_data()
    samples = {}
    for symbol, frame in stocks.items():
        bars = frame.tail(56)
        samples[symbol] = {
            "dates": bars.index.strftime("%d %b %Y").tolist(),
            "values": bars[["Open", "High", "Low", "Close", "Volume"]].values.tolist(),
        }
    symbol = "TCS" if "TCS" in stocks else next(iter(stocks))
    close = stocks[symbol]["Close"]
    target = close.index[close.index.weekday < 5][-1]
    training = close.loc[close.index < target].iloc[:-19]
    forecast = montecarlo.forecast_daily_close(training, target, include_curve=True)
    calibration = montecarlo.calibrate(training.to_frame())
    paths = montecarlo.simulate_paths([float(training.iloc[-1])], calibration["mu"], calibration["cov"],
                                      forecast["horizon"], n_paths=36, seed=42, correlated=False)
    trade_symbol = next(iter(stocks))
    trade = stocks[trade_symbol]["Close"].tail(21)
    demo = {
        "stocks": samples,
        "symbol": symbol,
        "history": training.tail(30).tolist(),
        "bands": forecast["curves"].tolist(),
        "paths": paths[:, :, 0].round(2).tolist(),
        "actual": float(close.loc[target]),
        "trade_change": float(trade.iloc[-1] - trade.iloc[0]),
    }
    links = ('<a class="tour-action" href="/dashboard">Open dashboard ↗</a>' if signed_in else
             '<a href="/sign-in">Sign in</a><a class="tour-action" href="/sign-up">Sign up ↗</a>')
    tabs = "".join(f'<button data-symbol="{escape(key)}">{escape(key)}</button>' for key in stocks)
    ui.html(f"""
    <div class="tour" id="top" data-demo="{escape(json.dumps(demo))}">
      <header><nav>
        <a class="tour-brand" href="#top"><i class="material-icons">candlestick_chart</i>TradeSim</a>
        <div class="tour-links"><a href="#replay">Replay</a><a href="#practice">Trading</a><a href="#forecast">Forecasts</a></div>
        <div class="tour-actions">{links}</div>
      </nav></header>
      <main>
        <div class="market-stage relative isolate">
          <canvas data-market aria-label="{escape(symbol)} historical price movement"></canvas>
          <div class="tour-intro">
            <div class="tour-kicker">NSE market simulator</div>
            <h1><span>Replay the</span><span><em>market.</em></span></h1>
            <p>Step inside a past trading day. Place a virtual order, follow your portfolio and forecast the next move.</p>
            <div class="tour-actions"><a class="tour-action" href="#replay">Start the tour ↓</a>
              <a href="{'/dashboard' if signed_in else '/sign-in'}">{'Open dashboard' if signed_in else 'Sign in'} ↗</a></div>
          </div>
          <div class="market-readout"><span data-market-date></span><b data-market-close></b></div>
          <div class="stage-controls">
            <a href="#replay"><i class="material-icons">south</i> Scroll to explore</a>
            <button data-motion aria-label="Pause animation" class="material-icons">pause</button>
          </div>
        </div>
        <div class="replay-track" id="replay">
        <section class="replay-scene">
          <div class="tour-copy">
            <div class="tour-kicker">Market replay</div>
            <h2>Trading days<br><em>at your pace.</em></h2>
            <p>Scroll through the candles or drag the timeline. Switch stocks to compare the same period across the NSE.</p>
            <div class="session-counter"><b data-session></b> <span>sessions replayed</span></div>
          </div>
          <div class="tour-screen">
            <div class="tour-tabs">{tabs}</div>
            <div class="tour-line"><strong data-quote></strong><span data-change></span></div>
            <canvas data-bars aria-label="Historical candlesticks and volume"></canvas>
            <div class="tour-line scrub">
              <button data-play aria-label="Play replay" class="material-icons">play_arrow</button>
              <input type="range" min="10" aria-label="Replay date" data-replay>
              <span data-date></span>
            </div>
          </div>
        </section>
        </div>
        <section class="tour-step" id="practice">
          <div class="tour-copy">
            <div class="tour-kicker">Paper trading</div>
            <h2>How much would<br>you put <em>at risk?</em></h2>
            <p>Move the share slider to see how position size changes a gain or loss. In the dashboard, try market, limit and stop orders against a simulated order book.</p>
            <p>Track cash, holdings and trading costs, then compare your portfolio with the NIFTY 50.</p>
          </div>
          <div class="tour-screen">
            <div class="tour-line"><b>{escape(trade_symbol)} · Sample trade</b><span>Virtual funds</span></div>
            <div class="tour-line trade-size"><strong data-quantity></strong><span>shares</span></div>
            <input data-size aria-label="Number of shares" type="range" min="1" max="100" value="25">
            <div class="order-depth" aria-hidden="true"></div>
            <div class="tour-line trade-row"><span>Buy · {trade.index[0]:%d %b %Y}</span><b>{inr(trade.iloc[0])}</b></div>
            <div class="tour-line trade-row"><span>Sell · {trade.index[-1]:%d %b %Y}</span><b>{inr(trade.iloc[-1])}</b></div>
            <div class="tour-line trade-row"><span>Return before costs</span><strong data-return></strong></div>
          </div>
        </section>
        <section class="tour-step" id="forecast">
          <div class="tour-copy">
            <div class="tour-kicker">Monte Carlo forecasts</div>
            <h2>One estimate.<br><em>Many outcomes.</em></h2>
            <p>Using only closes through {training.index[-1]:%d %b %Y}, TradeSim simulated 10,000 possible prices for {escape(symbol)}. The shaded band shows the middle 90% at each step.</p>
            <p>Reveal the closing price, then try another date in the dashboard. Save your estimates and compare forecasts with historical results.</p>
          </div>
          <div class="tour-screen">
            <div class="tour-line"><b>{escape(symbol)} · Projected close</b><span>{target:%d %b %Y}</span></div>
            <strong>{inr(forecast['median'])}</strong>
            <div>90% range &nbsp; {inr(forecast['low'])} – {inr(forecast['high'])}</div>
            <canvas data-fan aria-label="Historical prices and simulated 90 percent range"></canvas>
            <button data-reveal>Reveal actual close</button>
            <output hidden>Actual close &nbsp; {inr(close.loc[target])}</output>
          </div>
        </section>
        <footer class="tour-step">
          <div class="orbit" aria-hidden="true"></div>
          <h2>Start your own <em>replay.</em></h2>
          <p>Your portfolio, watchlist and saved predictions stay with your local account.</p>
          <div class="tour-actions">{links}</div>
        </footer>
      </main>
    </div>
    """, sanitize=False).classes("w-full")
    script = (assets / "tour.js").read_text(encoding="utf-8")
    ui.context.client.on_connect(lambda: ui.run_javascript(script))
