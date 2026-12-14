"""
gui/state.py - Per-client session isolation, session-specific portfolio persistence,
shared immutable dataset cache, and replay timer management.
"""

from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
import re
import threading
import pandas as pd

import data
from gui import history
import tempfile
from engine import Simulator, default_start_index
from orderbook import LIQUIDITY_MODES

SAVE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "saved")
SAVE_PATH = os.path.join(SAVE_DIR, "portfolio.json")

_VALID_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

_DATA_LOCK = threading.Lock()
_SHARED_STOCKS = None
_SHARED_BENCHMARK = None
_SHARED_DATA_SUMMARY = None
_SHARED_QUALITY_REPORT = None
_DATA_VERSION = 0

_SESSION_LOCK = threading.Lock()
_CLIENT_SESSIONS = {}
_ACTIVE_SESSION_VAR: ContextVar = ContextVar("tradesim_active_session", default=None)


def validate_session_id(session_id):
    """
    Validate session identifier strictly to prevent path traversal or empty filenames.
    Allowed characters: alphanumeric, underscore, hyphen (1..64 chars).
    """
    if not isinstance(session_id, str) or not session_id:
        raise ValueError("Invalid session_id: must be a non-empty string.")
    if ".." in session_id or "/" in session_id or "\\" in session_id or "\x00" in session_id:
        raise ValueError(f"Invalid session_id '{session_id}': path characters are forbidden.")
    if not _VALID_SESSION_RE.fullmatch(session_id):
        raise ValueError(
            f"Invalid session_id '{session_id}': allowed characters are [A-Za-z0-9_-], length 1..64."
        )
    return session_id


def get_shared_market_data():
    """Load historical CSV datasets once and share shallow read-only copies across sessions."""
    global _SHARED_STOCKS, _SHARED_BENCHMARK, _SHARED_DATA_SUMMARY, _SHARED_QUALITY_REPORT, _DATA_VERSION
    with _DATA_LOCK:
        if _SHARED_STOCKS is None:
            _SHARED_STOCKS = data.load_all()
            try:
                _SHARED_BENCHMARK = data.load_benchmark()
            except Exception:
                _SHARED_BENCHMARK = None
            _SHARED_DATA_SUMMARY = data.dataset_summary()
            _SHARED_QUALITY_REPORT = data.dataset_quality_report()
            _DATA_VERSION = max(1, _DATA_VERSION)
        stocks_copy = {sym: df.copy(deep=False) for sym, df in _SHARED_STOCKS.items()}
        bench_copy = _SHARED_BENCHMARK.copy(deep=False) if _SHARED_BENCHMARK is not None else None
        return stocks_copy, bench_copy


def reload_shared_market_data():
    """Safely reload on-disk CSV datasets into the shared cache and advance cache version."""
    global _SHARED_STOCKS, _SHARED_BENCHMARK, _SHARED_DATA_SUMMARY, _SHARED_QUALITY_REPORT, _DATA_VERSION
    new_stocks = data.load_all()
    try:
        new_bench = data.load_benchmark()
    except Exception:
        new_bench = None
    new_summary = data.dataset_summary()
    new_quality = data.dataset_quality_report()
    with _DATA_LOCK:
        _SHARED_STOCKS = new_stocks
        _SHARED_BENCHMARK = new_bench
        _SHARED_DATA_SUMMARY = new_summary
        _SHARED_QUALITY_REPORT = new_quality
        _DATA_VERSION += 1
        return _DATA_VERSION


def get_cached_data_summary():
    """Return actual loaded dataset metadata (first/latest dates, row counts, bundled vs fresh)."""
    global _SHARED_DATA_SUMMARY
    with _DATA_LOCK:
        if _SHARED_DATA_SUMMARY is None:
            _SHARED_DATA_SUMMARY = data.dataset_summary()
        out = dict(_SHARED_DATA_SUMMARY)
        out["data_version"] = _DATA_VERSION
        return out


def get_cached_quality_report():
    """Return cached per-symbol data quality & validation diagnostics."""
    global _SHARED_QUALITY_REPORT
    with _DATA_LOCK:
        if _SHARED_QUALITY_REPORT is None:
            _SHARED_QUALITY_REPORT = data.dataset_quality_report()
        return [dict(row) for row in _SHARED_QUALITY_REPORT]


def refresh_market_data_from_yahoo(progress_cb=None, data_folder=None):
    """
    Download historical NSE datasets via `data.download_all`, revalidate OHLCV, update provenance,
    and reload the shared dataset cache when using the active data folder.
    """
    end = data.yahoo_history_end(data.history_limit().isoformat())
    saved, failed = data.download_all(start_date=data.START_DATE, end_date=end,
                                      data_folder=data_folder, progress_cb=progress_cb)
    summary = data.dataset_summary(data_folder=data_folder)
    if saved and data_folder is None:
        reload_shared_market_data()
        summary = get_cached_data_summary()
    return {
        "saved": saved,
        "failed": failed,
        "summary": summary,
        "symbol_results": summary.get("symbol_results", {}),
    }


def indian_format(x, decimals=2):
    if pd.isna(x):
        return "-"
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
    if pd.isna(x):
        return "-"
    formatted = indian_format(abs(x), decimals)
    return f"-₹{formatted}" if x < 0 else f"₹{formatted}"


class ReplayTimerController:
    """Single-timer playback controller with safe pause, resume, and live speed updates."""

    def __init__(self, on_step, timer_factory=None):
        self._on_step = on_step
        self._timer_factory = timer_factory
        self._timer = None
        self.interval = 1.0
        self.active = False

    def _cancel_timer(self):
        if self._timer is not None:
            try:
                self._timer.cancel()
            except Exception:
                pass
            self._timer = None

    def start(self, interval=None):
        if interval is not None:
            self.interval = float(interval)
        self._cancel_timer()
        self.active = True
        if self._timer_factory is not None:
            self._timer = self._timer_factory(self.interval, self._handle_tick)

    def pause(self):
        self.active = False
        self._cancel_timer()

    def set_speed(self, interval):
        self.interval = float(interval)
        if self.active:
            self.start(self.interval)

    def _handle_tick(self):
        if not self.active:
            return
        self._on_step()

    def has_active_timer(self):
        return self._timer is not None and self.active


class AppState:
    """Isolated per-session simulator, persistent profile storage, UI parameters, and autosave."""

    def __init__(self, session_id="default", save_dir=None, profile_id=None, autosave=False):
        self.session_id = validate_session_id(session_id)
        self.profile_id = validate_session_id(profile_id or self.session_id)
        self.save_dir = os.path.abspath(save_dir or SAVE_DIR)
        self.autosave_enabled = bool(autosave)
        self.sim: Simulator = None
        self.is_dark: bool = True
        self.current_page: str = "Overview"
        self.selected_symbol: str = "RELIANCE"
        self.overview_symbol = None
        self.overview_span = "3M"
        self.prediction_inputs = {}
        self.fetching = False
        self.market_frames = None
        self.is_playing: bool = False
        self.play_speed: float = 1.0
        self.speed_label: str = "Normal (1s)"
        self.last_trade_result = None
        self.last_load_error = None
        self.liquidity_label = "Realistic (large-cap like)"
        self.data_version = 1
        self.listeners = []
        self._timer_ctrl = None
        self._init_simulator()

        default_cutoff = pd.Timestamp(data.TRAIN_END)
        close = self.sim.close_df
        if len(close[close.index > default_cutoff]) < 60:
            default_cutoff = close.index[int(len(close) * 0.7)]

        self.risk_params = {
            "horizon": 60,
            "n_paths": 1000,
            "window": "3 years",
            "correlated": True,
            "method": "gbm",
        }
        self.backtest_params = {
            "split_mode": "canonical",
            "train_end": data.TRAIN_END,
            "custom_train_end": str(default_cutoff.date()),
            "horizon": 250,
            "n_paths": 1000,
            "correlated": True,
            "selected_stock": "Equal-weight portfolio",
            "method": "gbm",
        }
        self.trade_ticket = {
            "side": "BUY",
            "otype": "MARKET",
            "segment": "DELIVERY",
            "qty": 50,
            "limit": None,
            "trigger": None,
            "symbol": self.selected_symbol,
        }
        self.market_chart_prefs = {
            "kind": "Candles",
            "span": "6M",
            "extras": ["Volume", "SMA 20"],
        }
        vis_default = max(1, int(self.sim.books[self.selected_symbol].visible_quantity("BUY") * 0.5)) if self.sim.symbols else 100
        self.comparison_params = {
            "symbol": self.selected_symbol,
            "side": "BUY",
            "qty": vis_default,
        }

    def subscribe(self, callback):
        self.listeners.append(callback)

    def notify(self):
        for cb in self.listeners:
            try:
                cb()
            except Exception:
                pass

    def _init_simulator(self):
        stocks, bench = get_shared_market_data()
        liq = LIQUIDITY_MODES.get(self.liquidity_label, 1.0)
        self.sim = Simulator(stocks, bench, cash=5_000_000.0, liquidity=liq)
        start_idx = default_start_index(self.sim.dates, data.TRAIN_END)
        self.sim.reset(start_index=start_idx)
        self.data_version = get_cached_data_summary().get("data_version", 1)
        if self.sim.symbols:
            self.selected_symbol = self.sim.symbols[0]

    def market_folder(self):
        return history.folder_for(self.save_dir, self.sim.market_key) if self.sim.market_key else None

    def market_summary(self):
        folder = self.market_folder()
        if not folder:
            return get_cached_data_summary()
        summary = data.dataset_summary(folder)
        summary["latest_date"] = str(self.sim.dates[-1].date())
        return summary

    def apply_market(self, cutoff, snapshot, restart=False):
        """Replace only the price universe. Keep the current portfolio on the same session."""
        data.yahoo_history_end(cutoff)
        key, stocks, bench = snapshot
        old = self.sim
        candidate = Simulator(stocks, bench, cash=old.start_cash, liquidity=old.liquidity)
        if candidate.dates[-1].date().isoformat() > cutoff:
            raise ValueError("Market data extends past the selected date.")
        if old.today not in candidate.dates and not restart:
            return False
        os.makedirs(self.save_dir, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.save_dir) as temp:
            prior = os.path.join(temp, "prior.json")
            old.save(prior)
            if restart:
                candidate.reset(start_index=default_start_index(candidate.dates, data.TRAIN_END))
                candidate.set_watchlist(old.watchlist)
                os.replace(prior, self._session_save_path() + ".before-restart")
            else:
                candidate.load(prior)
                candidate.start_index = int(candidate.dates.searchsorted(old.dates[old.start_index]))
            candidate.market_key = key
            candidate.market_cutoff = cutoff
            if self.autosave_enabled:
                candidate.save(self._session_save_path())
        self.sim = candidate
        self.market_frames = stocks
        self.prediction_inputs["end"] = cutoff
        if restart:
            self.last_trade_result = None
            self.trade_ticket.update(limit=None, trigger=None)
        self.notify()
        return True

    def has_stale_data(self):
        return self.data_version < get_cached_data_summary().get("data_version", 1)

    def reload_simulator_with_fresh_data(self, cash=None, liquidity_mode=None):
        """Reconstruct the simulator on refreshed market CSVs while preserving profile settings."""
        if cash is None:
            cash = self.sim.start_cash
        if liquidity_mode is None:
            liquidity_mode = self.liquidity_label
        prev_wl = list(self.sim.watchlist)
        self.liquidity_label = liquidity_mode
        stocks, bench = get_shared_market_data()
        liq = LIQUIDITY_MODES.get(self.liquidity_label, 1.0)
        self.sim = Simulator(stocks, bench, cash=float(cash), liquidity=liq)
        start_idx = default_start_index(self.sim.dates, data.TRAIN_END)
        self.sim.reset(start_index=start_idx)
        kept = [s for s in prev_wl if s in self.sim.symbols]
        if kept:
            self.sim.set_watchlist(kept)
        self.data_version = get_cached_data_summary().get("data_version", 1)
        if self.selected_symbol not in self.sim.watchlist:
            self.selected_symbol = self.sim.watchlist[0]
        self.last_trade_result = None
        self.is_playing = False
        if self._timer_ctrl is not None:
            self._timer_ctrl.pause()
        self.trade_ticket["symbol"] = self.selected_symbol
        self.trade_ticket["limit"] = None
        self.trade_ticket["trigger"] = None
        self.autosave_if_needed()
        self.notify()

    def set_profile(self, profile_id):
        """Switch active persistence profile without silent cross-profile data loading."""
        self.profile_id = validate_session_id(profile_id)
        return self.profile_id

    def has_unsaved_activity(self):
        return (
            len(self.sim.portfolio.orders) > 0
            or len(self.sim.alerts) > 0
            or self.sim.i != self.sim.start_index
            or self.sim.watchlist != list(self.sim.symbols)
        )

    def autosave_if_needed(self):
        """Persist mutations, including a return to the default watchlist or zero alerts."""
        if self.autosave_enabled and (self.has_unsaved_activity() or os.path.exists(self._session_save_path())):
            return self.save_state()
        return None

    def set_watchlist(self, symbols):
        updated = self.sim.set_watchlist(symbols)
        if self.selected_symbol not in updated:
            self.selected_symbol = updated[0]
            self.trade_ticket["symbol"] = self.selected_symbol
            self.trade_ticket["limit"] = None
            self.trade_ticket["trigger"] = None
        self.autosave_if_needed()
        self.notify()
        return updated

    def add_watchlist_symbol(self, sym):
        added = self.sim.add_to_watchlist(sym)
        if added:
            self.autosave_if_needed()
            self.notify()
        return added

    def remove_watchlist_symbol(self, sym):
        removed = self.sim.remove_from_watchlist(sym)
        if removed:
            if self.selected_symbol not in self.sim.watchlist:
                self.selected_symbol = self.sim.watchlist[0]
                self.trade_ticket["symbol"] = self.selected_symbol
                self.trade_ticket["limit"] = None
                self.trade_ticket["trigger"] = None
            self.autosave_if_needed()
            self.notify()
        return removed

    def jump_to_date(self, date_val, confirm_reset=False):
        res = self.sim.jump_to_date(date_val, confirm_reset=confirm_reset)
        if res.get("ok") and res.get("action") in ("advanced", "reset_jumped"):
            if res["action"] == "reset_jumped":
                self.last_trade_result = None
                self.is_playing = False
                if self._timer_ctrl is not None:
                    self._timer_ctrl.pause()
                self.trade_ticket["limit"] = None
                self.trade_ticket["trigger"] = None
            self.autosave_if_needed()
            self.notify()
        return res

    def reset_account(self, cash=5_000_000.0, liquidity_mode="Realistic (large-cap like)", start_date=None):
        self.liquidity_label = liquidity_mode
        liq = LIQUIDITY_MODES.get(liquidity_mode, 1.0)
        start_idx = None
        if start_date is not None:
            ts = pd.Timestamp(start_date)
            start_idx = int(self.sim.dates.searchsorted(ts))
        self.sim.reset(cash=cash, liquidity=liq, start_index=start_idx)
        self.last_trade_result = None
        self.is_playing = False
        if self._timer_ctrl is not None:
            self._timer_ctrl.pause()
        self.trade_ticket["limit"] = None
        self.trade_ticket["trigger"] = None
        if self.autosave_enabled:
            self.save_state()
        self.notify()

    def tick_day(self, n=1):
        if n == 1:
            res = self.sim.tick()
        else:
            res = self.sim.tick_many(n)
        self.notify()
        return res

    def _session_save_path(self):
        """
        Compute safe, profile-isolated persistence path inside `self.save_dir`.
        Default profile preserves `portfolio.json` for single-user backward compatibility;
        all named/browser profiles use `portfolio_<profile_id>.json` with containment check.
        """
        pid = validate_session_id(self.profile_id)
        base_dir = os.path.abspath(self.save_dir)
        fname = "portfolio.json" if pid == "default" else f"portfolio_{pid}.json"
        candidate = os.path.abspath(os.path.join(base_dir, fname))
        if os.path.commonpath([base_dir, candidate]) != base_dir:
            raise ValueError("Resolved save path escaped save directory.")
        return candidate

    def save_state(self, path=None):
        """Persist this profile's simulator state (including watchlist, orders, reservations, alerts)."""
        dest = os.path.abspath(path) if path is not None else self._session_save_path()
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        self.sim.save(dest)
        return dest

    def load_state(self, path=None):
        """
        Load this profile's persisted state (or explicit custom path) gracefully.
        Returns False on missing or corrupted files without leaving partial/corrupted state.
        """
        self.last_load_error = None
        src = os.path.abspath(path) if path is not None else self._session_save_path()
        if not os.path.exists(src):
            self.last_load_error = f"No saved portfolio found for profile '{self.profile_id}' ({os.path.basename(src)})."
            return False
        try:
            with open(src, encoding="utf-8") as stream:
                saved = json.load(stream)
            if not isinstance(saved, dict):
                raise ValueError("Invalid portfolio.")
            key = saved.get("market_key")
            if key:
                folder = history.folder_for(self.save_dir, key)
                frames, benchmark = data.load_all(folder), data.load_benchmark(folder)
            else:
                frames, benchmark = get_shared_market_data()
            candidate = Simulator(frames, benchmark)
            candidate.load(src)
            candidate.market_key = key
            candidate.market_cutoff = saved.get("market_cutoff")
            self.sim = candidate
            self.market_frames = frames if key else None
            if key:
                self.prediction_inputs["end"] = candidate.market_cutoff
        except (OSError, json.JSONDecodeError, KeyError, ValueError, TypeError) as exc:
            self.last_load_error = f"Failed to load saved portfolio ({type(exc).__name__}): {exc}"
            return False

        self.liquidity_label = next(
            (lbl for lbl, val in LIQUIDITY_MODES.items() if abs(val - self.sim.liquidity) < 1e-9),
            self.liquidity_label,
        )
        if self.selected_symbol not in self.sim.watchlist:
            self.selected_symbol = self.sim.watchlist[0]
        self.is_playing = False
        if self._timer_ctrl is not None:
            self._timer_ctrl.pause()
        self.trade_ticket["symbol"] = self.selected_symbol
        self.trade_ticket["limit"] = None
        self.trade_ticket["trigger"] = None
        self.notify()
        return True


def _detect_nicegui_client_id():
    try:
        from nicegui import ui
        client = getattr(ui.context, "client", None)
        if client is not None and getattr(client, "id", None) is not None:
            return f"client_{client.id}"
    except Exception:
        pass
    return None


def get_session_state(session_id=None, profile_id=None, autosave=False):
    """Retrieve or create the isolated AppState for the specified or active session."""
    if session_id is None:
        bound = _ACTIVE_SESSION_VAR.get()
        if bound is not None:
            return bound
        session_id = _detect_nicegui_client_id() or "default"

    sid = validate_session_id(session_id)
    with _SESSION_LOCK:
        if sid not in _CLIENT_SESSIONS:
            _CLIENT_SESSIONS[sid] = AppState(
                session_id=sid,
                profile_id=profile_id or sid,
                autosave=autosave,
            )
        elif profile_id is not None and _CLIENT_SESSIONS[sid].profile_id != profile_id:
            _CLIENT_SESSIONS[sid].set_profile(profile_id)
        return _CLIENT_SESSIONS[sid]


def release_session_state(session_id):
    with _SESSION_LOCK:
        st = _CLIENT_SESSIONS.pop(session_id, None)
        if st is not None and st._timer_ctrl is not None:
            st._timer_ctrl.pause()


def clear_all_sessions():
    with _SESSION_LOCK:
        for st in _CLIENT_SESSIONS.values():
            if st._timer_ctrl is not None:
                st._timer_ctrl.pause()
        _CLIENT_SESSIONS.clear()


@contextmanager
def use_session(session_id):
    """Bind an isolated AppState explicitly for tests or async contexts."""
    st = get_session_state(session_id)
    token = _ACTIVE_SESSION_VAR.set(st)
    try:
        yield st
    finally:
        _ACTIVE_SESSION_VAR.reset(token)


class _SessionStateProxy:
    """Transparent proxy delegating attribute access to the active client's AppState."""

    def __getattr__(self, name):
        return getattr(get_session_state(), name)

    def __setattr__(self, name, value):
        setattr(get_session_state(), name, value)


state = _SessionStateProxy()
