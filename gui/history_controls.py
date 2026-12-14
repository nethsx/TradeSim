"""One acquisition action for Overview, Market and Stock prediction."""
from nicegui import run, ui

import data
from gui import history
from gui.state import get_session_state


def history_action(end, refresh, before_apply=None):
    session = get_session_state()
    with ui.dialog() as confirm, ui.card().classes("w-full max-w-md p-6"):
        ui.label("Start an earlier replay?").classes("text-xl font-bold")
        warning = ui.label()
        with ui.row():
            ui.button("Cancel", on_click=lambda: confirm.submit(False)).props("flat")
            ui.button("Back up and restart", on_click=lambda: confirm.submit(True))

    async def download():
        cutoff = end.value
        try:
            data.yahoo_history_end(cutoff)
        except ValueError as exc:
            ui.notify(str(exc), type="warning")
            return
        if session.fetching:
            ui.notify("A market download is already running.", type="info")
            return
        session.fetching = True
        button.disable()
        end.disable()
        status.set_text("Downloading four stocks and NIFTY 50…")
        try:
            snapshot = await run.io_bound(history.acquire, session.save_dir, cutoff)
            if button.is_deleted or snapshot is None:
                return
            if not session.apply_market(cutoff, snapshot):
                warning.set_text(f"The selected history excludes your replay day {session.sim.today:%d %b %Y}. "
                                 "Restarting backs up the current portfolio and clears positions and orders.")
                if not await confirm or button.is_deleted:
                    return
                session.apply_market(cutoff, snapshot, restart=True)
            if before_apply:
                before_apply()
            ui.notify(f"Simulation updated through {session.sim.dates[-1]:%d %b %Y}.", type="positive")
            refresh()
        except (ValueError, OSError, RuntimeError) as exc:
            if not button.is_deleted:
                ui.notify(str(exc) if isinstance(exc, ValueError) else "Unable to load market history.", type="warning")
        finally:
            session.fetching = False
            if not button.is_deleted:
                status.set_text("")
                button.enable()
                end.enable()

    button = ui.button("Apply to simulation", icon="cloud_download", color=None,
                       on_click=download).props("unelevated no-caps").classes("primary-action")
    status = ui.label().classes("text-xs")


def history_bar(refresh):
    """Show both the requested calendar cutoff and the last usable replay session."""
    sim = get_session_state().sim
    limit = data.history_limit().isoformat()
    last = sim.dates[-1].date().isoformat()
    with ui.row().classes("w-full items-center justify-between gap-3"):
        with ui.column().classes("gap-1"):
            ui.label("Yahoo Finance history").classes("text-base font-bold")
            ui.label(f"Last trading day {last} · Latest allowed end {limit}").classes("text-xs")
        with ui.row().classes("items-center gap-2"):
            end = ui.input("Data end date", value=sim.market_cutoff or min(last, limit)).props(
                f"type=date dense outlined min={data.START_DATE} max={limit}")
            history_action(end, refresh)
