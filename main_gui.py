"""
main_gui.py - Main Application Entrypoint for the TradeSim NiceGUI Frontend.

Run with:
    python main_gui.py
The terminal prints the dashboard URL. Local launches prefer port 8080.
"""

import os
import secrets
import json
import sqlite3
from pathlib import Path
from nicegui import app, run, ui
from nicegui.native import find_open_port

from data import parse_date_strict
from gui import accounts
from gui.theme import CUSTOM_CSS
from gui.state import (
    ReplayTimerController,
    get_session_state,
    get_shared_market_data,
    inr,
    release_session_state,
)
from orderbook import LIQUIDITY_MODES

from gui.views import admin, overview, market, trade, portfolio, risk_forecast, forecast_vs_actual, comparison, landing

ui.add_head_html(f"<style>{CUSTOM_CSS}</style>", shared=True)
assets = Path(__file__).resolve().parent / "gui"
ui.add_head_html("<style>" + (assets / "dashboard.css").read_text(encoding="utf-8") + "</style>", shared=True)
ui.add_head_html("<script>" + (assets / "scene.js").read_text(encoding="utf-8") + "</script>", shared=True)
ui.add_head_html("<script>" + (assets / "dashboard.js").read_text(encoding="utf-8") + "</script>", shared=True)

SPEEDS = {
    "Slow (2s)": 2.0,
    "Normal (1s)": 1.0,
    "Fast (0.5s)": 0.5,
    "Turbomode (0.2s)": 0.2,
}

PAGES = [
    ("Overview", "dashboard"),
    ("Market", "candlestick_chart"),
    ("Trade", "shopping_cart"),
    ("Portfolio", "account_balance_wallet"),
    ("Risk forecast", "insights"),
    ("Stock prediction", "query_stats"),
    ("Forecast vs actual", "fact_check"),
    ("Comparison", "compare_arrows"),
]


# Browser session -> open dashboards, so signing out clears all tabs in that session.
_open_dashboards = {}


def close_browser_dashboards(browser_id):
    for dashboard, cleanup in _open_dashboards.pop(browser_id, {}).values():
        cleanup()
        with dashboard:
            dashboard.layout.clear()
            ui.navigate.to("/")


@ui.page("/sign-in", title="Sign in · TradeSim")
def sign_in():
    show_login()


@ui.page("/sign-up", title="Sign up · TradeSim")
def sign_up():
    show_login(create=True)


@ui.page("/tour", title="Explore TradeSim")
def tour():
    landing.render(bool(app.storage.user.get("tradesim_account")))


@ui.page("/owner-setup", title="Admin setup · TradeSim")
def owner_setup():
    show_login(create=True, owner_setup=True)


def show_login(create=False, owner_setup=False):
    storage = app.storage.user
    browser_id = ui.context.client.request.session["id"]
    ui.dark_mode(True)
    with ui.element("main").classes("tradesim-login"):
        with ui.column().classes("login-preview"):
            with ui.row().classes("items-center gap-3"):
                ui.icon("candlestick_chart").classes("brand-mark")
                ui.label("TradeSim").classes("brand-name")
            ui.label("Practice trading.").classes("login-title")
            ui.label("Replay the market.").classes("login-title accent")
            ui.label("Explore NSE history, place simulated orders and test price forecasts.").classes("login-copy")
            stocks, _ = get_shared_market_data()
            ticker = next(iter(stocks))
            series = stocks[ticker]["Close"].tail(100)
            with ui.element("figure").classes("login-plot"):
                ui.label(f"{ticker}  /  {series.index[0]:%d %b %Y} – {series.index[-1]:%d %b %Y}").classes("plot-caption")
                ui.element("canvas").props("aria-hidden=true").classes("price-wave").props(
                    'data-prices="' + ",".join(str(float(v)) for v in series) + '"')
        with ui.card().classes("login-panel w-full p-7 gap-4 rounded-2xl"):
            ui.label("Create admin account" if owner_setup else "Your trading desk").classes("text-2xl font-bold")
            mode = ui.toggle(["Sign in", "Create account"], value="Create account" if create else "Sign in").props("no-caps")
            mode.set_visibility(not owner_setup)
            username = ui.input("Username").props("outlined autocomplete=username maxlength=32").classes("w-full")
            password = ui.input("Password", password=True, password_toggle_button=True).props(
                "outlined autocomplete=current-password maxlength=128"
            ).classes("w-full")
            claim = ui.input("One-time setup code" if owner_setup else "Portfolio claim code (optional)", password=True).props(
                "outlined autocomplete=off"
            ).classes("w-full")
            claim_note = ui.label("Choose a new username and a password of at least 10 characters." if owner_setup else
                                  "Enter a one-time code to bring an existing local portfolio into this account.").classes(
                "text-xs text-neutral-400"
            )
            feedback = ui.label("").props("role=status").classes("text-sm text-rose-400")

            def update_mode():
                creating = owner_setup or mode.value == "Create account"
                claim.set_visibility(creating)
                claim_note.set_visibility(creating)
                password.props(f"autocomplete={'new-password' if creating else 'current-password'}")
                submit.set_text("Create admin account" if owner_setup else mode.value)
                feedback.set_text("")

            busy = False

            async def submit_credentials():
                nonlocal busy
                if busy:
                    return
                busy = True
                for control in (mode, username, password, claim, submit):
                    control.disable()
                feedback.set_text("")
                try:
                    if owner_setup:
                        account = await run.io_bound(accounts.register, username.value or "", password.value or "",
                                                     owner_code=(claim.value or "").strip())
                    elif mode.value == "Create account":
                        account = await run.io_bound(accounts.register, username.value or "", password.value or "",
                                                     (claim.value or "").strip())
                    else:
                        account = await run.io_bound(accounts.authenticate, username.value or "", password.value or "")
                    if not account:
                        feedback.set_text("Username or password is incorrect.")
                        return
                    previous_account = storage.get("tradesim_account")
                    storage["tradesim_account"] = list(account)
                    storage.pop("profile_id", None)
                    if previous_account and previous_account != list(account):
                        close_browser_dashboards(browser_id)
                    ui.navigate.to("/dashboard")
                except ValueError as exc:
                    feedback.set_text(str(exc))
                except (OSError, sqlite3.Error):
                    feedback.set_text("Account storage is unavailable. Try again.")
                finally:
                    busy = False
                    for control in (mode, username, password, claim, submit):
                        control.enable()

            submit = ui.button("Sign in", on_click=submit_credentials, icon="arrow_forward", color=None).props("unelevated no-caps").classes(
                "w-full bg-emerald-500 text-black font-bold"
            )
            mode.on_value_change(update_mode)
            ui.link("← Back to tour", "/tour").classes("text-sm")
            for field in (username, password, claim):
                field.on("keydown.enter", submit_credentials)
            update_mode()


@ui.page("/", title="TradeSim · Interactive market replay")
def index():
    tour()


@ui.page("/dashboard", title="TradeSim | Liquidity-Aware Stock Simulator")
def dashboard():
    storage = app.storage.user
    account = storage.get("tradesim_account")
    if not account:
        landing.render()
        return

    username, profile_id = account
    client = ui.context.client
    browser_id = client.request.session["id"]
    client_id = f"client_{client.id}"
    sess = get_session_state(client_id, profile_id=profile_id, autosave=True)
    owner = False

    # Restore previously saved state for this SAME profile automatically on clean reconnect
    if not sess.has_unsaved_activity() and os.path.exists(sess._session_save_path()):
        if sess.load_state():
            ui.notify(f"Restored saved profile '{sess.profile_id}'", type="info")

    try:
        sess.is_dark = accounts.dark_preference(profile_id)
        owner = accounts.is_owner(account)
    except (sqlite3.Error, OSError):
        ui.notify("Could not load your theme.", type="warning")
    dark = ui.dark_mode(value=sess.is_dark)

    def toggle_theme():
        sess.is_dark = not sess.is_dark
        dark.value = sess.is_dark
        try:
            accounts.save_theme(profile_id, sess.is_dark)
        except (sqlite3.Error, OSError):
            ui.notify("Theme changed for this session only.", type="warning")
        refresh_all()

    def flush_notifications():
        """Emit newly triggered alerts and simulator events as one-shot UI notifications."""
        for ev in sess.sim.consume_notifications():
            if ev.startswith("ALERT:"):
                ui.notify(ev, type="warning", close_button=True, timeout=6000)
            elif "expired" in ev.lower() or "rejected" in ev.lower() or "incomplete" in ev.lower():
                ui.notify(ev, type="warning")
            else:
                ui.notify(ev, type="info")

    # ------------------ BACKWARD JUMP CONFIRMATION DIALOG ------------------
    pending_jump = {"date": None}
    with ui.dialog() as jump_confirm_dialog, ui.card().classes(
        "p-6 w-96 rounded-2xl " + ("bg-[#0E0E0E] text-white border border-[#222222]" if sess.is_dark else "bg-white text-gray-900")
    ):
        ui.label("Confirm Backward Date Jump").classes("text-base font-bold text-white")
        jump_confirm_msg = ui.label("").classes("text-xs text-neutral-300 leading-relaxed mt-1")
        with ui.row().classes("w-full justify-end gap-2 mt-4"):
            ui.button("Cancel", on_click=jump_confirm_dialog.close).props("flat")

            def confirm_backward_jump():
                target = pending_jump["date"]
                jump_confirm_dialog.close()
                if not target:
                    return
                res = sess.jump_to_date(target, confirm_reset=True)
                ui.notify(res["message"], type="positive" if res["ok"] else "negative")
                refresh_all()

            ui.button("Reset & Jump Back", on_click=confirm_backward_jump, color="rose")

    def close_workspace():
        if sess._timer_ctrl is not None:
            sess._timer_ctrl.pause()
        release_session_state(client_id)

    def sign_out():
        storage.pop("tradesim_account", None)
        close_browser_dashboards(browser_id)

    def on_client_delete():
        close_workspace()
        dashboards = _open_dashboards.get(browser_id, {})
        dashboards.pop(client_id, None)
        if not dashboards:
            _open_dashboards.pop(browser_id, None)

    _open_dashboards.setdefault(browser_id, {})[client_id] = (client, close_workspace)
    client.on_delete(on_client_delete)

    # ------------------ TOP NAVIGATION / CLOCK BAR ------------------
    header_bg = "bg-black/95 border-b border-[#1F1F1F] text-white" if sess.is_dark else "bg-white/95 border-b border-gray-200 text-gray-900"
    with ui.header().classes(f"w-full px-4 py-2.5 flex flex-wrap gap-2 justify-between items-center z-50 {header_bg}"):

        with ui.row().classes("items-center gap-3"):
            ui.icon("candlestick_chart").classes("brand-mark")
            with ui.column().classes("gap-0"):
                with ui.row().classes("items-center gap-2"):
                    ui.label("TradeSim").classes("brand-name")
                ui.label("NSE REPLAY").classes("desk-caption")

        sim = sess.sim
        total_days = len(sim.dates) - 1 - sim.start_index
        curr_day = sim.i - sim.start_index
        min_date_str = str(sim.dates[0].date())
        max_date_str = str(sim.dates[-1].date())

        with ui.row().classes("clock-controls items-center gap-3 flex-wrap"):
            with ui.card().classes("px-3 py-1 rounded-lg border flex flex-row items-center gap-2.5 "
                                  + ("bg-[#0E0E0E] border-[#222222]" if sess.is_dark else "bg-gray-100 border-gray-200")):
                ui.icon("event").classes("text-white text-xs")
                with ui.column().classes("gap-0"):
                    date_lbl = ui.label(sim.today.strftime("%d %b %Y (%a)")).classes("font-mono font-bold text-xs text-white")
                    day_lbl = ui.label(f"Day {curr_day} of {total_days} · ends {max_date_str}").classes("text-[9px] text-neutral-400")

            with ui.button_group().props("unelevated"):
                def on_tick_1():
                    sess.tick_day(1)
                    sess.autosave_if_needed()
                    refresh_all(replay_tick=True)

                def on_tick_5():
                    sess.tick_day(5)
                    sess.autosave_if_needed()
                    refresh_all(replay_tick=True)

                def on_tick_20():
                    sess.tick_day(20)
                    sess.autosave_if_needed()
                    refresh_all(replay_tick=True)

                play_btn = ui.button(icon="pause" if sess.is_playing else "play_arrow", color="emerald").props("size=sm")

                ui.button("Next Day", on_click=on_tick_1).props("color=grey-9 size=sm")
                ui.button("+5d", on_click=on_tick_5).props("color=grey-10 size=sm")
                ui.button("+20d", on_click=on_tick_20).props("color=grey-10 size=sm")

            # Compact Jump to Date Picker (with calendar menu & dataset bounds)
            with ui.row().classes("items-center gap-1"):
                jump_in = ui.input(value=str(sim.today.date())).props("dense outlined").classes("w-28 text-xs font-mono")
                with jump_in.add_slot("append"):
                    ui.icon("calendar_month").classes("cursor-pointer text-xs text-neutral-400").on(
                        "click", lambda: date_menu.open()
                    )
                with ui.menu() as date_menu:
                    ui.date(value=str(sim.today.date()), on_change=lambda e: (jump_in.set_value(e.value), date_menu.close()))
                jump_in.tooltip("Jump to a session within your replay history")

                def on_jump_click():
                    raw = str(jump_in.value or "").strip()
                    try:
                        parse_date_strict(raw, label="Jump Date")
                    except ValueError as exc:
                        ui.notify(str(exc), type="negative")
                        return
                    res = sess.jump_to_date(raw, confirm_reset=False)
                    if res["action"] == "needs_confirm":
                        pending_jump["date"] = res["target_date"]
                        jump_confirm_msg.set_text(
                            f"{res['message']} Range: {min_date_str} to {max_date_str}."
                        )
                        jump_confirm_dialog.open()
                        return
                    ui.notify(res["message"], type="positive" if res["ok"] else "warning")
                    if res["ok"]:
                        refresh_all(replay_tick=res["action"] == "advanced")

                ui.button("Jump", on_click=on_jump_click).props("outline size=sm color=emerald")

            def set_speed(e):
                label = e.value
                sess.speed_label = label
                new_speed = SPEEDS.get(label, 1.0)
                sess.play_speed = new_speed
                if sess._timer_ctrl is not None:
                    sess._timer_ctrl.set_speed(new_speed)

            speed_sel = ui.select(list(SPEEDS.keys()), value=sess.speed_label, on_change=set_speed).props("dense outlined").classes("w-32 text-xs")

        with ui.row().classes("items-center gap-1.5"):
            ui.button(icon="light_mode" if sess.is_dark else "dark_mode", on_click=toggle_theme).props("flat round dense").tooltip("Switch theme")

            with ui.dialog() as reset_dialog, ui.card().classes("p-6 w-96 rounded-2xl " + ("bg-[#0E0E0E] text-white border border-[#222222]" if sess.is_dark else "bg-white text-gray-900")):
                ui.label("Reset Simulation Account").classes("text-base font-bold text-white")
                cash_in = ui.number("Starting Cash (₹)", value=5_000_000, step=100_000).props("dense outlined")
                mode_in = ui.select(list(LIQUIDITY_MODES.keys()), value=sess.liquidity_label).props("dense outlined")

                with ui.row().classes("w-full justify-end gap-2 mt-4"):
                    ui.button("Cancel", on_click=reset_dialog.close).props("flat")

                    def do_reset():
                        sess.reset_account(cash=float(cash_in.value), liquidity_mode=mode_in.value)
                        reset_dialog.close()
                        ui.notify("Account reset to fresh session", type="positive")
                        refresh_all()

                    ui.button("Reset", on_click=do_reset, color="rose")

            ui.button(icon="restart_alt", on_click=reset_dialog.open).props("flat round dense size=sm").tooltip("Reset account")

            def on_save():
                saved_dest = sess.save_state()
                ui.notify(f"Profile '{sess.profile_id}' saved ({os.path.basename(saved_dest)})", type="positive")

            def on_load():
                if sess.load_state():
                    ui.notify(f"Loaded portfolio for profile '{sess.profile_id}'", type="positive")
                    refresh_all()
                else:
                    ui.notify(sess.last_load_error or "No saved portfolio found for this profile", type="warning")

            ui.label(username).classes("text-xs font-medium truncate max-w-32")
            ui.button(icon="explore", on_click=lambda: ui.navigate.to("/tour")).props("flat round dense").tooltip("Dashboard tour")
            ui.button(icon="logout", on_click=sign_out).props('flat round dense size=sm aria-label="Sign out"').tooltip("Sign out")
            ui.button(icon="save", on_click=on_save).props("flat round dense size=sm").tooltip("Save profile")
            ui.button(icon="folder_open", on_click=on_load).props("flat round dense size=sm").tooltip("Load profile")

    # ------------------ MAIN WORKSPACE (SIDEBAR + CONTENT) ------------------
    with ui.row().classes("tradesim-workspace w-full flex-nowrap items-stretch p-0 m-0"):
        sidebar_bg = "bg-[#050505] border-r border-[#1C1C1C]" if sess.is_dark else "bg-white border-r border-gray-200"
        sidebar_container = ui.column().classes(f"tradesim-sidebar w-60 min-h-[calc(100vh-56px)] p-3 justify-between flex-shrink-0 {sidebar_bg}")

        def set_page(target):
            if sess.current_page == target:
                return
            sess.current_page = target
            update_navigation()
            render_current_page()

        with sidebar_container:
            with ui.column().classes("tradesim-nav w-full gap-1"):
                navigation = {}
                pages = PAGES + ([("Admin dashboard", "admin_panel_settings")] if owner else [])
                for page, icon in pages:
                    if page in ("Overview", "Risk forecast"):
                        ui.label("Workspace" if page == "Overview" else "Analysis").classes("nav-caption")
                    navigation[page] = ui.button(page, icon=icon, color=None, on_click=lambda target=page: set_page(target)).props(
                        "flat no-caps align=left").classes("tradesim-nav-button w-full justify-start font-semibold")
            mini_card_box = ui.column().classes("w-full mt-auto")

        def update_navigation():
            for page, button in navigation.items():
                if page == sess.current_page:
                    button.classes(add="tradesim-nav-active").props("aria-current=page")
                else:
                    button.classes(remove="tradesim-nav-active").props(remove="aria-current")

        def render_sidebar():
            update_navigation()
            mini_card_box.clear()
            with mini_card_box:
                with ui.card().classes("w-full p-3.5 rounded-xl border "
                                      + ("bg-[#0C0C0C] border-[#1F1F1F]" if sess.is_dark else "bg-slate-100 border-slate-200")):
                    ui.label("PORTFOLIO VALUATION").classes("text-[9px] font-bold text-neutral-400 tracking-wider")
                    tot = sess.sim.total_value()
                    pnl = (tot / sess.sim.start_cash - 1) * 100
                    ui.label(inr(tot, 0)).classes("font-mono font-bold text-base text-white mt-0.5")
                    with ui.row().classes("w-full justify-between items-center text-xs mt-1"):
                        ui.label("Return:").classes("text-neutral-400")
                        ui.label(f"{pnl:+.2f}%").classes("font-bold text-emerald-400" if pnl >= 0 else "font-bold text-rose-400")
                    with ui.row().classes("w-full justify-between items-center text-xs"):
                        ui.label("Cash:").classes("text-neutral-400")
                        ui.label(inr(sess.sim.portfolio.cash, 0)).classes("font-mono font-semibold text-white")

        with ui.column().classes("tradesim-content flex-1 min-w-0 max-w-7xl mx-auto w-full"):
            with ui.element("section").classes("desk-scene") as scene:
                with ui.column().classes("scene-copy gap-1"):
                    scene_date = ui.label().classes("desk-caption")
                    scene_title = ui.label().classes("desk-title")
                    with ui.row().classes("items-center gap-3"):
                        ui.label().props("data-market-date")
                        ui.label().props("data-market-close")
                with ui.element("div").classes("market-stage"):
                    ui.element("canvas").props("data-market aria-hidden=true")
                ui.element("button").classes("scene-motion material-icons").props('data-motion aria-label="Pause animation"')._text = "pause"
                scene_progress = ui.element("div").classes("scene-progress")
            content_container = ui.column().classes("w-full min-w-0")

        def update_scene():
            s = sess.sim
            sym = sess.overview_symbol if sess.current_page == "Overview" else sess.selected_symbol
            if sym not in s.symbols:
                sym = sess.selected_symbol
            bars = s.history_frame(sym).tail(21)
            scene.props["data-demo"] = json.dumps({"symbol": sym, "stocks": {sym: {
                "dates": bars.index.strftime("%d %b %Y").tolist(),
                "values": bars[["Open", "High", "Low", "Close"]].values.tolist(),
            }}})
            scene_date.set_text(f"NSE replay   /   {s.today:%a, %d %b %Y}")
            scene.props["data-page"] = sess.current_page
            scene_title.set_text("Market overview" if sess.current_page == "Overview" else sess.current_page)
            scene_progress.style(f"width:{100 * (s.i-s.start_index) / max(1,len(s.dates)-1-s.start_index):.2f}%")

        replay_update = None

        def render_current_page():
            nonlocal replay_update
            update_scene()
            content_container.clear()
            with content_container:
                view_map = {
                    "Overview": overview.render,
                    "Market": market.render,
                    "Trade": trade.render,
                    "Portfolio": portfolio.render,
                    "Risk forecast": risk_forecast.render,
                    "Stock prediction": risk_forecast.render_stock_prediction,
                    "Forecast vs actual": forecast_vs_actual.render,
                    "Comparison": comparison.render,
                }
                if owner:
                    view_map["Admin dashboard"] = admin.render
                renderer = view_map.get(sess.current_page, overview.render)
                with ui.column().classes("desk-view w-full" + ("" if sess.is_playing else " enter-view")):
                    if sess.current_page == "Overview":
                        replay_update = renderer(refresh_all, update_scene)
                    else:
                        replay_update = renderer(refresh_all)

        def update_header():
            s = sess.sim
            tot_d = len(s.dates) - 1 - s.start_index
            cur_d = s.i - s.start_index
            date_lbl.set_text(s.today.strftime("%d %b %Y (%a)"))
            nonlocal min_date_str, max_date_str
            min_date_str, max_date_str = str(s.dates[0].date()), str(s.dates[-1].date())
            day_lbl.set_text(f"Day {cur_d} of {tot_d} · ends {max_date_str}")
            jump_in.set_value(str(s.today.date()))
            play_btn.props(f"icon={'pause' if sess.is_playing else 'play_arrow'}")

        def refresh_all(*, replay_tick=False):
            flush_notifications()
            update_header()
            render_sidebar()
            if replay_tick:
                update_scene()
                if replay_update:
                    replay_update()
            else:
                render_current_page()

        render_sidebar()
        render_current_page()

    # ------------------ DYNAMIC REPLAY TIMER CONTROLLER ------------------
    def clock_step():
        if not sess.is_playing:
            if sess._timer_ctrl is not None:
                sess._timer_ctrl.pause()
            return
        if sess.sim.at_end:
            sess.tick_day(1)
            sess.autosave_if_needed()
            sess.is_playing = False
            sess._timer_ctrl.pause()
            ui.notify("Reached the end of available historical market data.", type="warning")
            refresh_all(replay_tick=True)
        else:
            sess.tick_day(1)
            sess.autosave_if_needed()
            refresh_all(replay_tick=True)

    timer_ctrl = ReplayTimerController(on_step=clock_step, timer_factory=ui.timer)
    sess._timer_ctrl = timer_ctrl

    def toggle_play():
        sess.is_playing = not sess.is_playing
        if sess.is_playing:
            timer_ctrl.start(sess.play_speed)
            ui.notify(f"Replay started ({sess.speed_label})", type="info")
        else:
            timer_ctrl.pause()
        play_btn.props(f"icon={'pause' if sess.is_playing else 'play_arrow'}")

    play_btn.on("click", toggle_play)

    if sess.is_playing:
        timer_ctrl.start(sess.play_speed)

def _resolve_storage_secret():
    """
    Resolve storage signing secret without hardcoding a shared static token in source:
    1. Prefer explicit `TRADESIM_STORAGE_SECRET` environment variable.
    2. Otherwise load or generate a stable per-install secret stored outside the project
       directory (`~/.tradesim/storage_secret.key`) so it never ships inside release ZIPs.
    """
    env_secret = os.environ.get("TRADESIM_STORAGE_SECRET", "").strip()
    if env_secret:
        return env_secret

    secret_dir = os.path.join(os.path.expanduser("~"), ".tradesim")
    secret_path = os.path.join(secret_dir, "storage_secret.key")
    try:
        if os.path.exists(secret_path):
            with open(secret_path, "r", encoding="utf-8") as f:
                val = f.read().strip()
            if len(val) >= 32:
                return val
        os.makedirs(secret_dir, exist_ok=True)
        generated = secrets.token_urlsafe(48)
        with open(secret_path, "w", encoding="utf-8") as f:
            f.write(generated)
        try:
            os.chmod(secret_path, 0o600)
        except OSError:
            pass
        return generated
    except OSError:
        return secrets.token_urlsafe(48)


if __name__ in {"__main__", "__mp_main__"}:
    host = os.environ.get("TRADESIM_HOST", "127.0.0.1")
    port = find_open_port(start_port=8080) if host in ("127.0.0.1", "localhost") else 8080
    browser_host = "127.0.0.1" if host == "0.0.0.0" else host
    if ":" in browser_host:
        browser_host = f"[{browser_host}]"
    print(f"TradeSim dashboard: http://{browser_host}:{port}", flush=True)
    ui.run(
        title="TradeSim | Liquidity-Aware Stock Simulator",
        host=host,
        port=port,
        show=False,
        reload=False,
        storage_secret=_resolve_storage_secret(),
    )
