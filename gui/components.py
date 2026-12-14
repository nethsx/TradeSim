"""
gui/components.py - Reusable sleek black and white financial widgets.
"""

from nicegui import ui
from gui.state import state, inr, indian_format

def stat_card(label: str, value: str, sub: str = None, trend: float = None, icon: str = None):
    """Sleek black metric card with crisp white text and selective green/red trend."""
    card_bg = "bg-[#0A0A0A] border-[#1F1F1F]" if state.is_dark else "bg-white border-gray-200"
    text_main = "text-white" if state.is_dark else "text-gray-900"
    text_muted = "text-neutral-400" if state.is_dark else "text-gray-500"

    with ui.card().classes(f"desk-metric p-4 rounded-xl border shadow-sm flex flex-col justify-between {card_bg}"):
        with ui.row().classes("w-full justify-between items-center no-wrap"):
            ui.label(label.upper()).classes(f"text-[10px] font-bold tracking-wider {text_muted}")
            if icon:
                ui.icon(icon).classes(f"text-base {text_muted}")

        with ui.row().classes("w-full items-baseline gap-2 mt-1 no-wrap"):
            ui.label(value).classes(f"text-2xl font-bold font-mono tracking-tight {text_main}")
            if trend is not None:
                color = "text-emerald-400 bg-emerald-500/10 border border-emerald-500/30" if trend >= 0 else "text-rose-400 bg-rose-500/10 border border-rose-500/30"
                sign = "+" if trend > 0 else ""
                ui.label(f"{sign}{trend:.2f}%").classes(f"text-[11px] font-semibold px-2 py-0.5 rounded {color}")

        if sub:
            ui.label(sub).classes(f"text-xs mt-1 {text_muted}")

def section_header(title: str, subtitle: str = None):
    """Clean section header with crisp white title and subtle subtitle."""
    text_main = "text-white" if state.is_dark else "text-gray-900"
    text_muted = "text-neutral-400" if state.is_dark else "text-gray-500"
    with ui.column().classes("gap-0 mb-2"):
        ui.label(title).classes(f"text-lg font-bold tracking-tight {text_main}")
        if subtitle:
            ui.label(subtitle).classes(f"text-xs {text_muted}")


def live_region(draw):
    """Redraw only the changing readouts, keeping adjacent inputs and charts mounted."""
    slot = ui.element("div").style("display: contents")

    def refresh():
        slot.clear()
        with slot:
            draw()

    refresh()
    return refresh
