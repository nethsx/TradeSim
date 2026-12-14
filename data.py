"""
data.py - Download, validate, clean, and load historical NSE data via Yahoo Finance.

Completed-Session End-Date Policy:
- Yahoo Finance treats `end` as an exclusive calendar boundary.
- NSE regular market session closes at 15:30 IST; daily settlements stabilize by 16:00 IST.
- `latest_completed_session_date(now)` rolls backward across weekends (Sat/Sun) and any
  intraday/pre-close session (< 16:00 IST) to the latest completed Monday-Friday date.
- `default_end_date()` returns `latest_completed_session_date() + 1 day` (exclusive bound).
- Fallback note: No brittle full-year NSE holiday calendar is fabricated; if a recent weekday
  was an exchange holiday, Yahoo returns data up to the preceding open session, and
  `latest_data_date()` reports the actual last valid bar present in the dataset.
"""

from datetime import datetime
import json
import os
import re
import time
import numpy as np
import pandas as pd

_STRICT_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

STOCKS = {
    "RELIANCE": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "INFY": "INFY.NS",
    "ADANIENT": "ADANIENT.NS",
}
BENCHMARK = {"NIFTY50": "^NSEI"}

MARKET_SETTLE_HOUR_IST = 16
MARKET_SETTLE_MINUTE_IST = 0


def latest_completed_session_date(now=None):
    """
    Determine the latest calendar weekday (Mon-Fri) expected to have completed NSE close data
    in IST (`Asia/Kolkata`). Does NOT assume the current open/holiday day has settled.
    """
    if now is None:
        now_ist = pd.Timestamp.now(tz="Asia/Kolkata")
    else:
        now_ist = pd.Timestamp(now)
        if now_ist.tzinfo is None:
            now_ist = now_ist.tz_localize("Asia/Kolkata")
        else:
            now_ist = now_ist.tz_convert("Asia/Kolkata")

    today = now_ist.tz_localize(None).normalize()
    settled_today = (
        now_ist.weekday() < 5
        and (now_ist.hour, now_ist.minute) >= (MARKET_SETTLE_HOUR_IST, MARKET_SETTLE_MINUTE_IST)
    )
    candidate = today if settled_today else today - pd.Timedelta(days=1)
    while candidate.weekday() >= 5:  # skip Sunday (6) and Saturday (5)
        candidate -= pd.Timedelta(days=1)
    return candidate


def parse_date_strict(date_str, label="date"):
    """
    Parse date string strictly in YYYY-MM-DD calendar format (no slashes, ambiguous D/M order,
    time components, keywords, or timezone offsets permitted).
    """
    if not isinstance(date_str, str) or not date_str.strip():
        raise ValueError(f"Invalid {label}: expected non-empty YYYY-MM-DD date string.")
    raw = date_str.strip()
    if not _STRICT_DATE_RE.fullmatch(raw):
        raise ValueError(
            f"Invalid {label} '{date_str}': expected strict YYYY-MM-DD format "
            f"(slashes, time components, timezone offsets, and ambiguous formats are rejected)."
        )
    try:
        dt = datetime.strptime(raw, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"Invalid {label} '{date_str}': {exc}") from exc
    return pd.Timestamp(dt).normalize()


def default_end_date(now=None, use_env=True):
    """
    Return the exclusive Yahoo Finance `end` date string (YYYY-MM-DD) capped to the latest
    completed NSE session (`latest_completed_session_date(now) + 1 day`).

    When `STOCK_SIM_END_DATE` is set (and `use_env=True`), validates syntax and enforces that
    the override never exceeds the permitted completed-session upper bound.
    """
    max_session = latest_completed_session_date(now=now)
    max_exclusive = max_session + pd.Timedelta(days=1)

    if use_env:
        env_end = os.environ.get("STOCK_SIM_END_DATE")
        if env_end:
            parsed = parse_date_strict(env_end, label="STOCK_SIM_END_DATE")
            if parsed > max_exclusive:
                raise ValueError(
                    f"STOCK_SIM_END_DATE='{env_end}' exceeds latest completed-session exclusive "
                    f"bound '{max_exclusive.strftime('%Y-%m-%d')}'. Future market data cannot be requested."
                )
            return parsed.strftime("%Y-%m-%d")

    return max_exclusive.strftime("%Y-%m-%d")


START_DATE = os.environ.get("STOCK_SIM_START_DATE", "2019-01-01")


def get_configured_end_date(now=None):
    """Safe runtime resolver for configured download end date (with env override validation)."""
    return default_end_date(now=now, use_env=True)


try:
    END_DATE = default_end_date(use_env=True)
except ValueError:
    # Keep import safe if external caller sets bad STOCK_SIM_END_DATE temporarily to test validation
    END_DATE = default_end_date(use_env=False)

TRAIN_END = "2023-12-31"

DATA_FOLDER = os.environ.get("STOCK_SIM_DATA",
                             os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
ADJUSTMENT_CONVENTION = "auto_adjust=True (split & dividend adjusted continuous price series)"


def flatten_yfinance_columns(df):
    """Handle single-index or MultiIndex columns returned by modern yfinance versions."""
    if df is None or not isinstance(df, pd.DataFrame):
        return df
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        lvl0 = [str(c) for c in out.columns.get_level_values(0)]
        if all(col in lvl0 for col in COLUMNS):
            out.columns = out.columns.get_level_values(0)
        else:
            out.columns = out.columns.get_level_values(-1)
    return out


# ---------- validation & cleaning ----------
def clean_detailed(df, name="stock", is_index=False):
    """
    Validate and clean OHLCV rows without look-ahead imputation or synthetic price repair.
    Returns (cleaned_df, report_lines, stats_dict).
    """
    report = []
    stats = {
        "name": name,
        "is_index": bool(is_index),
        "original_rows": 0,
        "final_rows": 0,
        "dropped_rows": 0,
        "repaired_rows": 0,
        "policy": "Invalid/missing rows are dropped; 0 replacement prices are fabricated or interpolated.",
        "invalid_dates_removed": 0,
        "duplicates_removed": 0,
        "non_finite_removed": 0,
        "bad_price_removed": 0,
        "invalid_volume_removed": 0,
        "invalid_ohlc_removed": 0,
        "zero_volume_rows": 0,
        "unusual_gaps_count": 0,
        "unusual_gaps": [],
        "unusual_moves_count": 0,
        "unusual_moves": [],
        "start_date": None,
        "end_date": None,
    }
    if df is None:
        return pd.DataFrame(columns=COLUMNS), [f"{name}: input dataset is None"], stats

    df = flatten_yfinance_columns(df)
    missing_cols = [c for c in COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"{name}: missing required columns {missing_cols}")

    rows_before = len(df)
    stats["original_rows"] = rows_before
    df = df[COLUMNS].copy()

    idx = pd.to_datetime(df.index, errors="coerce")
    bad_dates = int(idx.isna().sum())
    if bad_dates:
        valid_mask = ~idx.isna()
        df = df.loc[valid_mask].copy()
        idx = idx[valid_mask]
        stats["invalid_dates_removed"] = bad_dates
        report.append(f"removed {bad_dates} rows with invalid dates")

    if len(idx) and idx.tz is not None:
        idx = idx.tz_convert("Asia/Kolkata").tz_localize(None)
    df.index = idx.normalize()
    df.index.name = "Date"

    df = df.sort_index()
    dups = int(df.index.duplicated().sum())
    if dups:
        df = df[~df.index.duplicated(keep="first")]
        stats["duplicates_removed"] = dups
        report.append(f"removed {dups} duplicate dates")

    for col in COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    ohlc = df[["Open", "High", "Low", "Close"]]
    non_finite_px = int((~np.isfinite(ohlc.to_numpy(dtype=float))).any(axis=1).sum())
    if non_finite_px:
        df = df[np.isfinite(ohlc.to_numpy(dtype=float)).all(axis=1)]
        stats["non_finite_removed"] = non_finite_px
        report.append(f"removed {non_finite_px} rows with missing or non-finite prices")

    bad_price = int((df[["Open", "High", "Low", "Close"]] <= 0).any(axis=1).sum())
    if bad_price:
        df = df[(df[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
        stats["bad_price_removed"] = bad_price
        report.append(f"removed {bad_price} rows with zero or negative prices")

    vol_arr = df["Volume"].to_numpy(dtype=float)
    bad_vol_mask = (~np.isfinite(vol_arr)) | (vol_arr < 0)
    bad_vol = int(bad_vol_mask.sum())
    if bad_vol:
        df = df.loc[~bad_vol_mask]
        stats["invalid_volume_removed"] = bad_vol
        report.append(f"removed {bad_vol} rows with invalid or negative volume")

    ohlc_bad_mask = (
        (df["Low"] > df["High"])
        | (df["Open"] < df["Low"]) | (df["Open"] > df["High"])
        | (df["Close"] < df["Low"]) | (df["Close"] > df["High"])
    )
    bad_candle = int(ohlc_bad_mask.sum())
    if bad_candle:
        df = df.loc[~ohlc_bad_mask]
        stats["invalid_ohlc_removed"] = bad_candle
        report.append(f"removed {bad_candle} rows with inconsistent OHLC bounds")

    stats["final_rows"] = len(df)
    stats["dropped_rows"] = max(0, rows_before - len(df))

    if df.empty:
        report.insert(0, f"{name}: {rows_before} rows input -> 0 rows left after cleaning")
        return df, report, stats

    stats["start_date"] = str(df.index[0].date())
    stats["end_date"] = str(df.index[-1].date())

    zero_vol = int((df["Volume"] == 0).sum())
    stats["zero_volume_rows"] = zero_vol
    if zero_vol and not is_index:
        report.append(f"WARNING: {zero_vol} days have zero volume (kept; book exposes 0 liquidity)")
    elif zero_vol and is_index:
        report.append(f"note: {zero_vol} zero-volume days (normal for an index)")

    gaps = df.index.to_series().diff().dt.days
    long_gaps = gaps[gaps > 7]
    for dt, days in long_gaps.items():
        stats["unusual_gaps"].append({"date": str(dt.date()), "days": int(days)})
        report.append(f"WARNING: gap of {int(days)} days before {dt.date()}")
    stats["unusual_gaps_count"] = len(long_gaps)

    moves = df["Close"].pct_change().abs()
    big = moves[moves > 0.20]
    for dt, m in big.items():
        stats["unusual_moves"].append({"date": str(dt.date()), "pct_change": float(m * 100.0)})
        report.append(f"WARNING: {m:.0%} move on {dt.date()} - verify corporate action or news")
    stats["unusual_moves_count"] = len(big)

    report.insert(0, f"{name}: {rows_before} rows input -> {len(df)} rows after cleaning "
                     f"({df.index[0].date()} to {df.index[-1].date()})")
    return df, report, stats


def clean(df, name="stock", is_index=False):
    """Validate and clean OHLCV rows without look-ahead imputation or backward fill."""
    cleaned, report, _ = clean_detailed(df, name=name, is_index=is_index)
    return cleaned, report


# ---------- download ----------
def history_limit(now=None):
    """Latest inclusive acquisition date, using the calendar in India."""
    stamp = pd.Timestamp.now(tz="Asia/Kolkata") if now is None else pd.Timestamp(now)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("Asia/Kolkata")
    return stamp.date() - pd.Timedelta(days=6)


def yahoo_history_end(through, now=None):
    """Validate the inclusive UI cutoff and convert to Yahoo's exclusive end."""
    chosen = parse_date_strict(through, "History through").date()
    limit = history_limit(now)
    if not parse_date_strict(START_DATE).date() <= chosen <= limit:
        raise ValueError(f"Choose a history end between {START_DATE} and {limit}.")
    return (chosen + pd.Timedelta(days=1)).isoformat()


def prediction_history(symbol, through):
    """Fetch a bounded training set without replacing the shared replay files."""
    exclusive = yahoo_history_end(through)
    raw = download_one(STOCKS[symbol], start_date=START_DATE, end_date=exclusive)
    if raw is None or raw.empty:
        raise ValueError("Yahoo Finance returned no data. Your local history is unchanged.")
    frame, _ = clean(raw, symbol)
    frame = frame.loc[START_DATE:through]
    if frame.empty:
        raise ValueError("No valid trading sessions in this period.")
    return frame


def download_one(ticker, tries=3, start_date=None, end_date=None):
    """Download one ticker from Yahoo Finance enforcing strict completed-session bounds."""
    import yfinance as yf

    s_ts = parse_date_strict(start_date or START_DATE, label="start_date")
    max_excl = parse_date_strict(default_end_date(use_env=False), label="max_end_date")
    if end_date is not None:
        e_ts = parse_date_strict(end_date, label="end_date")
        if e_ts > max_excl:
            raise ValueError(
                f"Requested end_date='{end_date}' exceeds completed-session exclusive bound "
                f"'{max_excl.strftime('%Y-%m-%d')}'. Future market data cannot be requested."
            )
    else:
        e_ts = parse_date_strict(get_configured_end_date(), label="STOCK_SIM_END_DATE")

    if s_ts >= e_ts:
        raise ValueError(f"start_date ({s_ts.date()}) must precede end_date ({e_ts.date()}).")

    s_date = s_ts.strftime("%Y-%m-%d")
    e_date = e_ts.strftime("%Y-%m-%d")

    for attempt in range(1, tries + 1):
        try:
            raw = yf.Ticker(ticker).history(start=s_date, end=e_date, auto_adjust=True)
            if raw is not None and not raw.empty:
                return flatten_yfinance_columns(raw)
            print(f"  attempt {attempt}/{tries}: no data returned for {ticker} ({s_date} -> {e_date})")
        except Exception as e:
            print(f"  attempt {attempt}/{tries} failed for {ticker}: {type(e).__name__}: {e}")
        time.sleep(2 * attempt)
    return None


def verification_prices(symbol, target):
    """Read exactly one settled NSE session without modifying replay or training data."""
    day = parse_date_strict(target, "Prediction date")
    if day.weekday() >= 5 or day > latest_completed_session_date():
        raise ValueError("Verification is available after the trading day ends at 4 PM IST.")
    raw = download_one(STOCKS[symbol], tries=1, start_date=target,
                       end_date=(day + pd.Timedelta(days=1)).date().isoformat())
    if raw is not None and not raw.empty:
        frame, _ = clean(raw, symbol)
        if day in frame.index:
            return {"open": float(frame.at[day, "Open"]), "close": float(frame.at[day, "Close"])}
    raise ValueError("No Yahoo Finance prices for this date. It may be a holiday or data may be delayed.")


def _save_csv_safe(df, dest_path):
    if df is None or df.empty:
        raise ValueError("Refusing to write an empty dataset to CSV.")
    tmp_path = dest_path + ".tmp"
    df.to_csv(tmp_path)
    os.replace(tmp_path, dest_path)


def _meta_path(data_folder):
    return os.path.join(data_folder, "_dataset_meta.json")


def download_all(start_date=None, end_date=None, data_folder=None, progress_cb=None, sleep_sec=1.0):
    """
    Download every stock + benchmark, revalidate/clean OHLCV, save atomically, and record provenance.
    Preserves existing valid CSVs if a symbol download fails or cleans to empty.
    """
    target_dir = data_folder or DATA_FOLDER
    os.makedirs(target_dir, exist_ok=True)
    everything = {**STOCKS, **BENCHMARK}
    failed = []
    saved = []
    symbol_results = {}
    quality_reports = {}
    total_syms = len(everything)

    for idx, (name, ticker) in enumerate(everything.items(), 1):
        if progress_cb:
            progress_cb({"stage": "downloading", "symbol": name, "ticker": ticker, "step": idx, "total": total_syms})
        print(f"Downloading {name} ({ticker}) ...")
        raw = download_one(ticker, start_date=start_date, end_date=end_date)
        if raw is None or raw.empty:
            msg = "No data returned or download failed; existing valid CSV preserved."
            print(f"  !! FAILED downloading {name} - preserving existing valid CSV")
            failed.append(name)
            symbol_results[name] = {"ok": False, "ticker": ticker, "message": msg}
            if progress_cb:
                progress_cb({"stage": "symbol_done", "symbol": name, "ok": False, "message": msg, "step": idx, "total": total_syms})
            continue
        try:
            df, report, qstats = clean_detailed(raw, name, is_index=name in BENCHMARK)
        except Exception as e:
            msg = f"Validation error ({e}); existing valid CSV preserved."
            print(f"  !! FAILED cleaning {name}: {e}")
            failed.append(name)
            symbol_results[name] = {"ok": False, "ticker": ticker, "message": msg}
            if progress_cb:
                progress_cb({"stage": "symbol_done", "symbol": name, "ok": False, "message": msg, "step": idx, "total": total_syms})
            continue
        for line in report:
            print("  " + line)
        if df.empty:
            msg = "Cleaned dataset is empty; existing valid CSV preserved."
            print(f"  !! {name} produced empty cleaned output; existing CSV NOT overwritten")
            failed.append(name)
            symbol_results[name] = {"ok": False, "ticker": ticker, "message": msg}
            if progress_cb:
                progress_cb({"stage": "symbol_done", "symbol": name, "ok": False, "message": msg, "step": idx, "total": total_syms})
            continue
        _save_csv_safe(df, os.path.join(target_dir, f"{name}.csv"))
        saved.append(name)
        quality_reports[name] = qstats
        symbol_results[name] = {
            "ok": True,
            "ticker": ticker,
            "rows": int(len(df)),
            "start": str(df.index.min().date()),
            "end": str(df.index.max().date()),
            "message": f"Updated {len(df):,} rows ({df.index.min().date()} → {df.index.max().date()})",
        }
        if progress_cb:
            progress_cb({"stage": "symbol_done", "symbol": name, "ok": True, "message": symbol_results[name]["message"], "step": idx, "total": total_syms})
        if sleep_sec > 0 and idx < total_syms:
            time.sleep(float(sleep_sec))

    if saved:
        meta = {
            "source": "Fresh Yahoo Finance download",
            "downloaded_at_ist": pd.Timestamp.now(tz="Asia/Kolkata").strftime("%Y-%m-%d %H:%M IST"),
            "saved_symbols": saved,
            "failed_symbols": failed,
            "symbol_results": symbol_results,
            "quality_stats": quality_reports,
        }
        tmp_meta = _meta_path(target_dir) + ".tmp"
        with open(tmp_meta, "w") as f:
            json.dump(meta, f, indent=1)
        os.replace(tmp_meta, _meta_path(target_dir))

    print("\nSaved:", saved)
    if failed:
        print("FAILED:", failed, "- run 'python data.py' again later; stale/existing CSVs were preserved")
    return saved, failed


# ---------- loading & inspection ----------
def latest_data_date(df):
    return str(df.index.max().date()) if len(df) else None


def load_stock(name, data_folder=None):
    folder = data_folder or DATA_FOLDER
    path = os.path.join(folder, f"{name}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found - run 'python data.py' first")
    df = pd.read_csv(path, index_col="Date", parse_dates=True)
    if df.empty:
        raise ValueError(f"{path} is empty.")
    missing_cols = [c for c in COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"{path} is missing required columns {missing_cols}")
    return df


def load_all(data_folder=None):
    return {name: load_stock(name, data_folder=data_folder) for name in STOCKS}


def load_benchmark(data_folder=None):
    return load_stock("NIFTY50", data_folder=data_folder)


def _read_dataset_meta(data_folder=None):
    folder = data_folder or DATA_FOLDER
    meta_file = _meta_path(folder)
    if os.path.exists(meta_file):
        try:
            with open(meta_file) as f:
                data_obj = json.load(f)
            if isinstance(data_obj, dict):
                return data_obj
        except Exception:
            pass
    return {}


def dataset_quality_report(data_folder=None):
    """
    Build per-symbol data quality & validation metrics across all equities and NIFTY50.
    Uses saved download cleaning telemetry when available and audits current on-disk CSVs.
    Distinguishes dropped rows from repaired rows (`repaired_rows` is strictly 0).
    """
    folder = data_folder or DATA_FOLDER
    meta = _read_dataset_meta(folder)
    saved_q = meta.get("quality_stats", {}) if isinstance(meta.get("quality_stats"), dict) else {}
    rows = []
    for name in list(STOCKS) + list(BENCHMARK):
        is_idx = name in BENCHMARK
        try:
            df_disk = load_stock(name, data_folder=folder)
            _, _, disk_stats = clean_detailed(df_disk, name=name, is_index=is_idx)
        except Exception as exc:
            rows.append({"name": name, "error": str(exc), "original_rows": 0, "final_rows": 0, "repaired_rows": 0})
            continue

        prior = saved_q.get(name)
        merged = dict(disk_stats)
        if isinstance(prior, dict) and prior.get("end_date") == disk_stats.get("end_date"):
            for k in (
                "original_rows",
                "dropped_rows",
                "invalid_dates_removed",
                "duplicates_removed",
                "non_finite_removed",
                "bad_price_removed",
                "invalid_volume_removed",
                "invalid_ohlc_removed",
            ):
                if k in prior:
                    merged[k] = prior[k]
        rows.append(merged)
    return rows


def dataset_summary(data_folder=None):
    """Return actual loaded date spans, row counts, benchmark observation, and origin."""
    folder = data_folder or DATA_FOLDER
    source_label = "Bundled historical CSV"
    meta = _read_dataset_meta(folder)
    downloaded_at = meta.get("downloaded_at_ist")
    if meta.get("source"):
        source_label = meta["source"]

    symbols_info = {}
    eq_starts, eq_ends, eq_counts = [], [], []
    bench_end = None
    bench_rows = 0
    for name in list(STOCKS) + list(BENCHMARK):
        try:
            df = load_stock(name, data_folder=folder)
            s_d = str(df.index.min().date())
            e_d = latest_data_date(df)
            symbols_info[name] = {"rows": len(df), "start": s_d, "end": e_d}
            if name in BENCHMARK:
                bench_end = e_d
                bench_rows = len(df)
            else:
                eq_starts.append(s_d)
                eq_ends.append(e_d)
                eq_counts.append(len(df))
        except Exception as e:
            symbols_info[name] = {"error": str(e)}

    all_starts = eq_starts or ([symbols_info["NIFTY50"]["start"]] if "start" in symbols_info.get("NIFTY50", {}) else [])
    all_ends = eq_ends or ([bench_end] if bench_end else [])
    return {
        "source": source_label,
        "is_bundled": source_label == "Bundled historical CSV",
        "downloaded_at_ist": downloaded_at,
        "first_date": min(all_starts) if all_starts else None,
        "latest_date": max(all_ends) if all_ends else None,
        "latest_benchmark_date": bench_end,
        "equity_rows": eq_counts[0] if eq_counts else 0,
        "benchmark_rows": bench_rows,
        "symbols": symbols_info,
        "symbol_results": meta.get("symbol_results", {}),
    }


def train_test_split(df):
    return df[df.index <= TRAIN_END], df[df.index > TRAIN_END]


if __name__ == "__main__":
    download_all()
    print("\nDone. CSV files are in:", DATA_FOLDER)
