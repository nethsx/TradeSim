"""Read-only account directory and saved activity for the local owner."""

import json
import sqlite3

from nicegui import app, ui

import data
import montecarlo as mc
from gui import accounts, history
from gui.components import stat_card
from gui.state import get_shared_market_data, inr, state, validate_session_id
from models import Portfolio


def _require_owner():
    identity = app.storage.user.get("tradesim_account")
    if not accounts.is_owner(identity) or identity[1] != state.profile_id:
        raise PermissionError("Admin access required.")


def directory():
    _require_owner()
    with accounts._database() as db:
        return db.execute("""
            SELECT a.username, count(f.id)
            FROM accounts a LEFT JOIN forecasts f ON f.profile = a.profile
            GROUP BY a.username ORDER BY a.username COLLATE NOCASE
        """).fetchall()


def user_records(username):
    _require_owner()
    with accounts._database() as db:
        row = db.execute("SELECT profile FROM accounts WHERE username=?", (username,)).fetchone()
    if not row:
        raise ValueError("Unknown account.")
    profile = validate_session_id(row[0])
    predictions = accounts.saved_forecasts(profile)
    path = accounts._portfolio_path(profile)
    if not path.is_file():
        return predictions, None, "This account has no saved portfolio yet."
    try:
        snapshot = json.loads(path.read_text(encoding="utf-8"))
        portfolio = Portfolio.from_dict(snapshot["portfolio"])
        date = snapshot["date"]
        key = snapshot.get("market_key")
        stocks = data.load_all(history.folder_for(path.parent, key)) if key else get_shared_market_data()[0]
        prices = {name: float(stocks[name].at[date, "Close"]) for name in portfolio.holdings}
        holdings = portfolio.segment_holdings_rows(prices)
        return predictions, (date, portfolio, portfolio.total_value(prices), holdings), None
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError):
        return predictions, None, "The saved portfolio or its replay prices could not be loaded."


def _table(title, rows):
    ui.label(f"{title} · {len(rows)}").classes("text-lg font-bold")
    if not rows:
        return
    fields = list(rows[0])
    columns = [{"name": key, "label": key, "field": key, "align": "left"} for key in fields]
    ui.table(columns=columns, rows=[dict(row, row_id=i) for i, row in enumerate(rows)],
             row_key="row_id", pagination=8).props("flat dense").classes("w-full bg-transparent")


def _show_portfolio(snapshot):
    date, portfolio, total, holdings = snapshot
    ui.label(f"Saved portfolio · Closing prices on {date}").classes("text-lg font-bold")
    with ui.grid().classes("w-full grid-cols-1 md:grid-cols-3 gap-3"):
        stat_card("Portfolio value", inr(total), sub=f"Started with {inr(portfolio.starting_cash)}")
        stat_card("Cash available", inr(portfolio.available_cash()), sub=f"Reserved {inr(portfolio.reserved_cash())}")
        stat_card("Net P&L", inr(total - portfolio.starting_cash), sub=f"Charges {inr(portfolio.total_charges)}")
    _table("Holdings", [{
        "Stock": r["Stock"], "Segment": r["Segment"], "Shares": r["Qty"],
        "Average": inr(r["Avg price"]), "Close": inr(r["LTP"]),
        "Value": inr(r["Current value"]), "P&L": inr(r["P&L"]),
    } for r in holdings])
    with ui.expansion("Orders and transactions", icon="receipt_long").classes("w-full"):
        _table("Orders", [{
            "Date": order.date, "Stock": order.symbol, "Side": order.side, "Type": order.otype,
            "Segment": order.segment, "Quantity": order.qty, "Filled": order.filled, "Status": order.status,
        } for order in reversed(portfolio.orders)])
        _table("Transactions", [{
            "Date": tx["date"], "Stock": tx["symbol"], "Side": tx["side"], "Shares": tx["qty"],
            "Price": inr(tx["price"]), "Charges": inr(tx.get("charges", 0)),
        } for tx in reversed(portfolio.transactions)])


def prediction_record(row):
    record = {"Stock": row["symbol"], "Target": row["target"],
              "History": f"{row['start']} – {row['end']}", "Last close": inr(row["last_close"])}
    for label, prefix in (("Open", "open_"), ("Close", "")):
        price = row[prefix + "median"]
        record[label] = inr(price) if price is not None else "—"
        record[label + " 90% range"] = (
            f"{inr(row[prefix+'low'])} – {inr(row[prefix+'high'])}" if price is not None else "—")
        record["Actual " + label.lower()] = "—"
        record[label + " error"] = "—"
    if row["verified_at"]:
        actual = {"open": row["actual_open"], "close": row["actual_close"]}
        for metric in mc.verification_metrics(row, actual):
            record["Actual " + metric["label"].lower()] = inr(metric["actual"])
            record[metric["label"] + " error"] = f"{metric['error']:.2f}%"
    record["Saved (UTC)"] = row["saved_at"]
    record["Verified (UTC)"] = row["verified_at"] or "—"
    return record


def render(refresh_container):
    try:
        users = directory()
    except (PermissionError, OSError, sqlite3.Error):
        ui.label("Admin dashboard unavailable for this session.")
        return
    with ui.row().classes("w-full justify-between items-center"):
        ui.label("Admin dashboard").classes("desk-title")
        ui.button("Refresh", icon="refresh", on_click=lambda: refresh_container()).props("flat no-caps")
    with ui.grid().classes("w-full grid-cols-2 gap-3"):
        stat_card("Registered users", str(len(users)), icon="group")
        stat_card("Saved predictions", str(sum(count for _, count in users)), icon="bookmarks")
    options = {name: f"{name}  ·  {count} saved" for name, count in users}
    selected = getattr(state, "admin_selected", None)
    picker = ui.select(options, label="Find a registered user", with_input=True,
                       value=selected if selected in options else None).props("outlined").classes("w-full")
    details = ui.column().classes("w-full min-w-0")

    def show_user():
        details.clear()
        if not picker.value:
            return
        with details:
            try:
                predictions, snapshot, issue = user_records(picker.value)
            except (PermissionError, OSError, sqlite3.Error, ValueError):
                ui.label("Account details unavailable.")
                return
            state.admin_selected = picker.value
            with ui.card().classes("w-full p-5 border"):
                ui.label(picker.value).classes("text-xl font-bold")
                if issue:
                    ui.label(issue)
                else:
                    _show_portfolio(snapshot)
            with ui.card().classes("w-full p-5 border"):
                _table("Saved predictions", [prediction_record(row) for row in predictions])

    picker.on_value_change(show_user)
    show_user()
