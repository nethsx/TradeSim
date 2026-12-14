"""
Opens the dashboard without a browser (Streamlit's AppTest) and clicks through it.
Run from the stock_sim folder:   python tests/test_app.py
Uses small SYNTHETIC CSV files in a temporary folder, only so this check works offline.
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_engine import gbm_stock                    # noqa: E402

folder = tempfile.mkdtemp()
for k, name in enumerate(["RELIANCE", "TCS", "INFY", "ADANIENT", "NIFTY50"]):
    df = gbm_stock(10 + k, n=1700, s0=1000 + 300 * k, sigma=0.012 + 0.003 * k, start="2019-01-01")
    df.index.name = "Date"
    df.to_csv(os.path.join(folder, f"{name}.csv"))
os.environ["STOCK_SIM_DATA"] = folder

from streamlit.testing.v1 import AppTest             # noqa: E402

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
PAGES = ["Overview", "Market", "Trade", "Portfolio", "Risk forecast", "Forecast vs actual", "Comparison"]


def check(at, label):
    errs = [e.value for e in at.exception]
    assert not errs, f"{label}: {errs}"
    print(f"  ok   {label}")


def go(at, page):
    at.sidebar.radio(key="page").set_value(page).run()
    check(at, f"page {page}")


at = AppTest.from_file(APP, default_timeout=120).run()
check(at, "first load")
sim = at.session_state["sim"]
print(f"       replay starts {sim.today.date()}  ({len(sim.dates)} days of data)")

for p in PAGES:
    go(at, p)

# --- trading flow on the Trade page ---
go(at, "Trade")
at.number_input(key="trade_qty").set_value(400).run()
check(at, "estimate shown")
at.button(key="trade_go").click().run()
check(at, "market buy")
sim = at.session_state["sim"]
assert sim.portfolio.holdings, "buy did not create a holding"
lt = at.session_state["last_trade"]
assert lt["result"]["ok"] and lt["result"]["fill"].filled > 0
print(f"       bought {lt['result']['fill'].filled} @ avg {lt['result']['fill'].avg_price:.2f}, "
      f"slippage Rs {lt['result']['fill'].slippage_total:.2f}, price {lt['before']:.2f} -> {lt['after']:.2f}")

# limit order, then cancel it
at.radio(key="trade_type").set_value("Limit").run()
check(at, "limit form")
at.number_input(key="trade_qty").set_value(5).run()
sym = at.selectbox(key="trade_sym").value
at.number_input(key=f"trade_limit_{sym}").set_value(round(sim.ltp(sym) * 0.5, 2)).run()
at.button(key="trade_go").click().run()
check(at, "limit order placed")
assert at.session_state["sim"].portfolio.open_orders()
at.button(key="cancel_go").click().run()
check(at, "order cancelled")
assert not at.session_state["sim"].portfolio.open_orders()

# stop-loss
at.radio(key="trade_side").set_value("SELL").run()
at.radio(key="trade_type").set_value("Stop-loss").run()
check(at, "stop-loss form")
at.button(key="trade_go").click().run()
check(at, "stop-loss placed")

# a rejected order shows an error, not a crash
at.radio(key="trade_type").set_value("Market").run()
at.number_input(key="trade_qty").set_value(10_000_000).run()
at.button(key="trade_go").click().run()
check(at, "rejected order handled")
assert not at.session_state["last_trade"]["result"]["ok"]

# --- clock controls ---
d0 = at.session_state["sim"].today
at.sidebar.button(key="next1").click().run(); check(at, "next day")
at.sidebar.button(key="next5").click().run(); check(at, "+5 days")
at.sidebar.button(key="next20").click().run(); check(at, "+20 days")
assert at.session_state["sim"].today > d0

for p in PAGES:
    go(at, p)                                         # every page again with a live portfolio

# --- auto-play: runs until the end of the data and stops ---
s = at.session_state["sim"]
s.i = len(s.dates) - 3
at.session_state["playing"] = True
at.session_state["speed"] = "Very fast (0.2 s)"
at.run()
check(at, "auto-play to the end")
assert not at.session_state["playing"] and s.at_end

# --- save / load / reset ---
at.sidebar.button(key="reset").click().run()
check(at, "reset")
assert not at.session_state["sim"].portfolio.holdings
print("\nALL APP CHECKS PASSED")
