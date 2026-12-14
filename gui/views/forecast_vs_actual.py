"""
gui/views/forecast_vs_actual.py - Causal Out-of-Sample & Walk-Forward Validation (Novelty 2)
with Canonical Project Benchmark (2023-12-31) vs Custom Experiment Separation.
"""

from nicegui import ui
import numpy as np
import pandas as pd

import data as data_mod
from gui.state import state
from gui.components import stat_card, section_header
from gui.charts import fan_chart
import montecarlo as mc


def compute_backtest_view(close, train_end_str, horizon, n_paths, correlated, method="gbm"):
    """Run causal out-of-sample backtest strictly from explicit view controls."""
    return mc.run_backtest(
        close,
        pd.Timestamp(train_end_str),
        int(horizon),
        int(n_paths),
        bool(correlated),
        seed=42,
        method=method,
    )


def render(refresh_container):
    sim = state.sim
    close = sim.close_df
    card_bg = "bg-[#0A0A0A] border-[#1F1F1F]" if state.is_dark else "bg-white border-gray-200"
    text_main = "text-white" if state.is_dark else "text-gray-900"
    text_muted = "text-neutral-400" if state.is_dark else "text-gray-500"

    bp = state.backtest_params
    canonical_cutoff = data_mod.TRAIN_END

    with ui.column().classes("w-full gap-4"):
        with ui.card().classes(f"w-full p-4 rounded-2xl border shadow-sm {card_bg}"):
            with ui.row().classes("w-full items-center justify-between flex-wrap gap-3"):
                with ui.row().classes("items-center gap-3 flex-wrap"):
                    ui.label("Split Mode:").classes(f"text-xs font-bold {text_muted}")
                    split_toggle = ui.toggle(
                        {"canonical": f"Canonical ({canonical_cutoff})", "custom": "Custom Experiment"},
                        value=bp.get("split_mode", "canonical"),
                    ).props("dense no-caps rounded toggle-color=white toggle-text-color=black color=grey-10 text-color=white")

                    ui.label("Cutoff:").classes(f"text-xs font-bold {text_muted}")
                    train_input = ui.input(
                        value=canonical_cutoff if bp.get("split_mode", "canonical") == "canonical" else bp.get("custom_train_end", canonical_cutoff)
                    ).props("dense outlined").classes("w-32")
                    if bp.get("split_mode", "canonical") == "canonical":
                        train_input.disable()

                    ui.label("Horizon:").classes(f"text-xs font-bold {text_muted}")
                    h_sel = ui.select([60, 120, 250, 500], value=bp["horizon"]).props("dense outlined").classes("w-24")

                    ui.label("Paths:").classes(f"text-xs font-bold {text_muted}")
                    n_sel = ui.select([500, 1000, 2000], value=bp["n_paths"]).props("dense outlined").classes("w-24")

                    ui.label("Model:").classes(f"text-xs font-bold {text_muted}")
                    m_sel = ui.select({"gbm": "Standard GBM", "predictive_t": "Predictive-t GBM"}, value=bp.get("method", "gbm")).props("dense outlined").classes("w-40")

                corr_toggle = ui.switch("Correlated Shocks", value=bp["correlated"]).props("color=emerald dense")

        results_container = ui.column().classes("w-full gap-4")

        def recalculate():
            mode = split_toggle.value
            bp["split_mode"] = mode
            if mode == "canonical":
                bp["train_end"] = canonical_cutoff
                train_input.value = canonical_cutoff
                train_input.disable()
            else:
                train_input.enable()
                custom_val = str(train_input.value).strip()
                bp["custom_train_end"] = custom_val
                bp["train_end"] = custom_val

            bp["horizon"] = int(h_sel.value)
            bp["n_paths"] = int(n_sel.value)
            bp["correlated"] = bool(corr_toggle.value)
            bp["method"] = m_sel.value

            results_container.clear()
            with results_container:
                try:
                    data_mod.parse_date_strict(bp["train_end"], label="Train Cutoff")
                    bt = compute_backtest_view(
                        close, bp["train_end"], bp["horizon"], bp["n_paths"], bp["correlated"], bp["method"]
                    )
                except Exception as e:
                    ui.label(f"Backtest validation error for cutoff '{bp['train_end']}': {e}").classes("text-rose-400 p-4 font-semibold")
                    return

                avg_cov = np.mean([bt["per_stock"][s]["coverage"] for s in close.columns]) * 100
                p_res = bt["portfolio"]
                is_canonical = (mode == "canonical")
                split_tag = f"CANONICAL BENCHMARK (Fixed Cutoff: {canonical_cutoff})" if is_canonical else f"CUSTOM EXPERIMENT (Cutoff: {bp['train_end']})"

                with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                    ui.badge(split_tag, color="emerald" if is_canonical else "amber").props("dense")
                    ui.badge(
                        f"Horizon Req: {bp['horizon']}d ({bt['n_test']}d tested) | Paths: {bt['n_paths']:,} | "
                        f"Model: {bt['method']} | Correlated: {'Yes' if bp['correlated'] else 'No'}",
                        color=None,
                    ).props("outline").classes("tradesim-muted-badge")

                with ui.grid().classes("w-full grid-cols-1 md:grid-cols-4 gap-3.5"):
                    stat_card("Actual Empirical Coverage", f"{avg_cov:.1f}%", sub=f"Portfolio: {p_res['coverage'] * 100:.1f}%", icon="verified")
                    stat_card("Intended Nominal Target", "90.0%", sub="Pointwise 5th-95th band", icon="track_changes")
                    stat_card("Trained On (Causal)", f"{bt['n_train']} Days", sub=f"{bt['train_start'].strftime('%d %b %Y')} → {bt['train_end'].strftime('%d %b %Y')}", icon="model_training")
                    stat_card("Tested Out-of-Sample", f"{bt['n_test']} Days", sub=f"{bt['test_start'].strftime('%d %b %Y')} → {bt['test_end'].strftime('%d %b %Y')}", icon="rule")

                with ui.card().classes(f"w-full p-3.5 rounded-xl border {card_bg}"):
                    ui.label(
                        "Honest Coverage Note: Nominal 90% forecast intervals assume stationary historical drift/volatility. "
                        "A 90% theoretical cone is NOT a guarantee that out-of-sample empirical hit rates equal 90% — on historical NSE data, "
                        "regime shifts and tail moves yield ~70–83% empirical coverage. Switch to Predictive-t GBM to incorporate drift estimation "
                        "uncertainty and Student-t fat tails without artificially widening bands or peeking at test data."
                    ).classes(f"text-xs leading-relaxed {text_muted}")

                with ui.card().classes(f"w-full p-5 rounded-2xl border shadow-sm {card_bg}"):
                    section_header("Reality Scorecard", "Out-of-sample marginal 90% coverage, interval width, MAE, RMSE, MAPE, Winkler Score, and 5% VaR breach")
                    with ui.column().classes("w-full overflow-x-auto"):
                        with ui.element("table").classes("w-full text-left font-mono text-xs trading-table"):
                            with ui.element("thead"):
                                with ui.element("tr").classes(f"border-b border-[#222222] {text_muted}"):
                                    ui.element("th").classes("p-2")._text = "ASSET / BASKET"
                                    ui.element("th").classes("p-2 text-right")._text = "EMP COV (vs 90%)"
                                    ui.element("th").classes("p-2 text-right")._text = "AVG WIDTH %"
                                    ui.element("th").classes("p-2 text-right")._text = "MAE"
                                    ui.element("th").classes("p-2 text-right")._text = "RMSE"
                                    ui.element("th").classes("p-2 text-right")._text = "MAPE"
                                    ui.element("th").classes("p-2 text-right")._text = "WINKLER"
                                    ui.element("th").classes("p-2 text-right")._text = "VAR BREACH (5%)"
                                    ui.element("th").classes("p-2 text-right")._text = "FINAL IN CONE?"

                            with ui.element("tbody"):
                                for name in close.columns:
                                    r = bt["per_stock"][name]
                                    in_cone = "YES" if r["final_inside"] else "NO"
                                    cone_color = "text-emerald-400 font-bold" if r["final_inside"] else "text-rose-400 font-bold"
                                    rw = f"{r['mean_rel_interval_width_pct']:.1f}%" if r["mean_rel_interval_width_pct"] is not None else "-"
                                    mp = f"{r['mape']:.1f}%" if r["mape"] is not None else "-"
                                    with ui.element("tr").classes(f"border-b border-[#1A1A1A] {text_main}"):
                                        ui.element("td").classes("p-2 font-bold")._text = name
                                        ui.element("td").classes("p-2 text-right font-bold text-white")._text = f"{r['coverage'] * 100:.1f}%"
                                        ui.element("td").classes("p-2 text-right")._text = rw
                                        ui.element("td").classes("p-2 text-right")._text = f"₹{r['mae']:,.1f}"
                                        ui.element("td").classes("p-2 text-right")._text = f"₹{r['rmse']:,.1f}"
                                        ui.element("td").classes("p-2 text-right")._text = mp
                                        ui.element("td").classes("p-2 text-right")._text = f"{r['interval_score']:,.0f}"
                                        ui.element("td").classes("p-2 text-right")._text = f"{r['var_exception_rate'] * 100:.1f}%"
                                        ui.element("td").classes(f"p-2 text-right {cone_color}")._text = in_cone

                                prw = f"{p_res['mean_rel_interval_width_pct']:.1f}%" if p_res["mean_rel_interval_width_pct"] is not None else "-"
                                pmp = f"{p_res['mape']:.1f}%" if p_res["mape"] is not None else "-"
                                with ui.element("tr").classes(f"border-t-2 border-[#333333] {text_main} font-bold"):
                                    ui.element("td").classes("p-2")._text = "Equal-Weight Portfolio"
                                    ui.element("td").classes("p-2 text-right text-emerald-400")._text = f"{p_res['coverage'] * 100:.1f}%"
                                    ui.element("td").classes("p-2 text-right")._text = prw
                                    ui.element("td").classes("p-2 text-right")._text = f"₹{p_res['mae']:,.0f}"
                                    ui.element("td").classes("p-2 text-right")._text = f"₹{p_res['rmse']:,.0f}"
                                    ui.element("td").classes("p-2 text-right")._text = pmp
                                    ui.element("td").classes("p-2 text-right")._text = f"{p_res['interval_score']:,.0f}"
                                    ui.element("td").classes("p-2 text-right")._text = f"{p_res['var_exception_rate'] * 100:.1f}%"
                                    ui.element("td").classes("p-2 text-right text-emerald-400")._text = "YES" if p_res["final_inside"] else "NO"

                with ui.card().classes(f"w-full p-5 rounded-2xl border shadow-sm {card_bg}"):
                    with ui.row().classes("w-full justify-between items-center mb-1 flex-wrap gap-2"):
                        section_header("Reality vs Forecast Overlay", "Golden line depicts realized historical path after training cutoff")
                        options = ["Equal-weight portfolio"] + list(close.columns)
                        sel_val = bp["selected_stock"] if bp["selected_stock"] in options else options[0]
                        target_stock = ui.select(options, value=sel_val).props("dense outlined").classes("w-56")

                    chart_holder = ui.column().classes("w-full")

                    def draw_overlay(e=None):
                        bp["selected_stock"] = target_stock.value
                        chart_holder.clear()
                        with chart_holder:
                            sel = target_stock.value
                            res = p_res if sel == "Equal-weight portfolio" else bt["per_stock"][sel]
                            b_bands = {5: res["p5"], 50: res["p50"], 95: res["p95"]}
                            unit = "Portfolio Value (₹)" if sel == "Equal-weight portfolio" else f"{sel} Price (₹)"
                            fig = fan_chart(res["dates"], b_bands, actual=res["actual"], y_title=unit, is_dark=state.is_dark)
                            ui.plotly(fig).classes("w-full h-96")

                    target_stock.on_value_change(draw_overlay)
                    draw_overlay()

        split_toggle.on_value_change(lambda _: recalculate())
        train_input.on_value_change(lambda _: recalculate())
        h_sel.on_value_change(lambda _: recalculate())
        n_sel.on_value_change(lambda _: recalculate())
        m_sel.on_value_change(lambda _: recalculate())
        corr_toggle.on_value_change(lambda _: recalculate())

        recalculate()
