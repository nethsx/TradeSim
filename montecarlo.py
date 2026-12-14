"""
montecarlo.py - NOVELTY 2: Multi-asset Geometric Brownian Motion (GBM) risk forecast
and multi-horizon walk-forward historical validation.

Supported calibration/simulation modes:
- "gbm" (baseline): plug-in historical mean log-return `mu`, sample covariance `cov`,
  Gaussian innovations via Cholesky decomposition.
- "predictive_t": integrates Bayesian drift parameter uncertainty
      mu_path ~ N(mu, cov / n_days)
  and Student-t innovations with excess-kurtosis-implied degrees of freedom:
  * When `correlated=True`: shared multivariate Student-t copula across assets at each
    step (preserves linear covariance AND shared systemic tail/volatility co-movement).
  * When `correlated=False`: strictly independent per-asset Student-t chi-square scales
    with asset-specific marginal degrees of freedom (ensuring zero linear AND zero
    cross-asset absolute-return volatility dependence).
"""

import numpy as np
import pandas as pd

TRADING_DAYS = 252

MODEL_LIMITATIONS = [
    "Assumes stationary drift/volatility calibrated strictly from historical windows.",
    "Standard GBM Gaussian shocks underestimate extreme tail crashes and fat tails.",
    "Assumes constant linear cross-asset correlation structure across the horizon.",
    "Does not model time-varying volatility clustering (GARCH effects) or sudden regime switches.",
    "Uses business weekdays for forward axes rather than an official NSE holiday calendar.",
    "Simulates scenario uncertainty under statistical assumptions, not deterministic future prices.",
]


def _validate_close_df(close):
    if not isinstance(close, pd.DataFrame):
        close = pd.DataFrame(close)
    if close.empty or close.shape[1] == 0:
        raise ValueError("Closing price DataFrame must have at least one asset column and rows.")
    vals = close.to_numpy(dtype=float)
    if not np.all(np.isfinite(vals)):
        raise ValueError("Closing prices contain missing or non-finite values.")
    if np.any(vals <= 0):
        raise ValueError("Closing prices must all be strictly positive.")
    if len(close) < 2:
        raise ValueError("Need at least 2 closing price rows to compute log returns.")
    return close


def calibrate(close):
    """
    Calibrate daily log-return drift, covariance, volatility, correlation, and kurtosis
    strictly from the supplied historical closing prices.
    """
    close = _validate_close_df(close)
    returns = np.log(close).diff().dropna()
    if len(returns) < 1:
        raise ValueError("Insufficient observations after computing log returns.")

    mu = returns.mean().to_numpy(dtype=float)
    if len(returns) == 1:
        n = close.shape[1]
        cov = np.zeros((n, n), dtype=float)
        corr = np.eye(n, dtype=float)
        kurt = np.zeros(n, dtype=float)
    else:
        cov = returns.cov().to_numpy(dtype=float)
        cov = 0.5 * (cov + cov.T)
        corr_raw = returns.corr().to_numpy(dtype=float)
        corr = np.nan_to_num(corr_raw, nan=0.0)
        np.fill_diagonal(corr, 1.0)
        kurt = np.nan_to_num(returns.kurt().to_numpy(dtype=float), nan=0.0)

    vol = np.sqrt(np.maximum(0.0, np.diag(cov)))
    return {
        "names": list(close.columns),
        "mu": mu,
        "cov": cov,
        "n_days": len(returns),
        "ann_return": mu * TRADING_DAYS,
        "ann_vol": vol * np.sqrt(TRADING_DAYS),
        "corr": corr,
        "excess_kurtosis": kurt,
    }


def _noise_matrix(cov, correlated):
    cov = np.asarray(cov, dtype=float)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError("Covariance matrix must be square 2D.")
    if not np.all(np.isfinite(cov)):
        raise ValueError("Covariance matrix contains non-finite values.")
    if not correlated:
        return np.diag(np.sqrt(np.maximum(0.0, np.diag(cov))))

    sym_cov = 0.5 * (cov + cov.T)
    jitter = 1e-12 * np.eye(len(sym_cov))
    try:
        return np.linalg.cholesky(sym_cov + jitter)
    except np.linalg.LinAlgError:
        w, v = np.linalg.eigh(sym_cov)
        return v @ np.diag(np.sqrt(np.clip(w, 0.0, None)))


def _kurtosis_to_df(ek):
    ek_clipped = np.clip(np.asarray(ek, dtype=float), 0.2, 10.0)
    return np.maximum(5.0, 4.0 + 6.0 / ek_clipped)


def simulate_paths(s0, mu, cov, horizon, n_paths=1000, correlated=True, seed=None,
                   method="gbm", n_days=None, excess_kurtosis=None):
    """
    Simulate future price paths of shape (n_paths, horizon + 1, n_stocks).

    method:
      - "gbm": Standard GBM with constant plug-in drift and Gaussian shocks.
      - "predictive_t": Bayesian drift uncertainty (mu ~ N(mu_hat, cov / n_days)) plus
        unit-variance Student-t shocks:
          * correlated=True: multivariate t-copula (shared tail scaling factor).
          * correlated=False: independent marginal Student-t draws per asset.
    """
    s0 = np.asarray(s0, dtype=float)
    if s0.ndim != 1 or len(s0) == 0:
        raise ValueError("Initial prices s0 must be a non-empty 1D array.")
    if not np.all(np.isfinite(s0)) or np.any(s0 <= 0):
        raise ValueError("All initial prices s0 must be finite and strictly positive.")

    n_assets = len(s0)
    mu = np.asarray(mu, dtype=float)
    cov = np.asarray(cov, dtype=float)
    if mu.shape != (n_assets,) or not np.all(np.isfinite(mu)):
        raise ValueError("Invalid drift vector mu.")
    if cov.shape != (n_assets, n_assets):
        raise ValueError("Invalid covariance matrix shape.")

    horizon = int(horizon)
    n_paths = int(n_paths)
    if horizon < 1 or n_paths < 1:
        raise ValueError("horizon and n_paths must both be >= 1.")

    rng = np.random.default_rng(seed)
    a = _noise_matrix(cov, correlated)
    z = rng.standard_normal((n_paths, horizon, n_assets))

    if method == "predictive_t":
        n_obs = max(30, int(n_days) if n_days is not None else 252)
        mu_noise = rng.standard_normal((n_paths, 1, n_assets)) @ (a / np.sqrt(n_obs)).T
        mu_paths = mu + mu_noise

        if correlated:
            ek = 2.0 if excess_kurtosis is None else float(np.median(excess_kurtosis))
            df_t = float(_kurtosis_to_df(ek))
            chi = rng.chisquare(df_t, size=(n_paths, horizon, 1))
            t_scale = np.sqrt((df_t - 2.0) / chi)
            log_ret = mu_paths + (z * t_scale) @ a.T
        else:
            if excess_kurtosis is None:
                df_vec = np.full(n_assets, 7.0)
            else:
                arr = np.asarray(excess_kurtosis, dtype=float).ravel()
                if len(arr) == 1:
                    df_vec = np.full(n_assets, float(_kurtosis_to_df(arr[0])))
                else:
                    df_vec = _kurtosis_to_df(arr[:n_assets])
            # Draw completely independent per-asset chi-square scaling variables
            t_cols = []
            for j in range(n_assets):
                chi_j = rng.chisquare(float(df_vec[j]), size=(n_paths, horizon))
                t_cols.append(z[:, :, j] * np.sqrt((df_vec[j] - 2.0) / chi_j))
            ind_t = np.stack(t_cols, axis=2)
            log_ret = mu_paths + ind_t @ a.T
    else:
        log_ret = mu + z @ a.T

    prices = s0 * np.exp(np.cumsum(log_ret, axis=1))
    start = np.broadcast_to(s0, (n_paths, 1, n_assets))
    return np.concatenate([start, prices], axis=1)


def portfolio_paths(paths, quantities, cash=0.0):
    q = np.asarray(quantities, dtype=float)
    return (paths * q).sum(axis=2) + float(cash)


def forecast_daily_close(close, target_date, n_paths=10000, seed=42, include_curve=False):
    """Estimate an adjusted close using all earlier prices and the weekday GBM clock."""
    target = pd.Timestamp(target_date).date()
    if target.weekday() >= 5:
        raise ValueError("Choose a weekday as the prediction date.")
    history = close.loc[close.index.date < target].sort_index()
    if len(history) < 3:
        raise ValueError("At least three earlier daily closes are needed to estimate volatility.")
    if history.index.has_duplicates:
        raise ValueError("Price history contains duplicate dates.")
    cal = calibrate(history.to_frame())
    last_date = history.index[-1].date()
    dates = pd.bdate_range(pd.Timestamp(last_date) + pd.Timedelta(days=1), target)
    horizon = len(dates)
    steps = np.arange(horizon + 1) if include_curve else np.array([horizon])
    # Under GBM the log-return quantile at step t is mu*t + sigma*sqrt(t)*z.
    draws = np.random.default_rng(seed).standard_normal(n_paths)
    z = np.percentile(draws, [5, 50, 95])[:, None]
    curves = history.iloc[-1] * np.exp(cal["mu"][0] * steps + z * np.sqrt(cal["cov"][0, 0] * steps))
    low, median, high = curves[:, -1]
    result = dict(last_date=last_date, last_close=history.iloc[-1], observations=len(history),
                  horizon=horizon, low=low, median=median, high=high)
    if include_curve:
        result["dates"] = dates.insert(0, pd.Timestamp(last_date))
        result["curves"] = curves
    return result


def forecast_open_close(bars, target_date, n_paths=10000, seed=42):
    """Paired overnight and intraday log returns with independent trading days."""
    target = pd.Timestamp(target_date).date()
    history = bars.loc[bars.index.date < target, ["Open", "Close"]].sort_index()
    result = forecast_daily_close(history["Close"], target, n_paths, seed, include_curve=True)
    prices = history.to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Forecasts require positive opening and closing prices.")
    overnight = np.log(prices[1:, 0] / prices[:-1, 1])
    intraday = np.log(prices[1:, 1] / prices[1:, 0])
    daily = overnight + intraday
    # At the kth open we have k-1 complete sessions and one overnight move.
    # The full-day variance includes the covariance of the two returns.
    prior = np.arange(result["horizon"])
    mean = daily.mean() * prior + overnight.mean()
    variance = daily.var(ddof=1) * prior + overnight.var(ddof=1)
    z = np.percentile(np.random.default_rng(seed).standard_normal(n_paths), [5, 50, 95])
    opens = result["last_close"] * np.exp(mean + z[:, None] * np.sqrt(variance))
    result["open_curves"] = np.column_stack((np.full(3, result["last_close"]), opens))
    result["open_low"], result["open_median"], result["open_high"] = opens[:, -1]
    return result


def verification_metrics(estimate, actual):
    """Absolute percentage error relative to each actual adjusted price."""
    rows = []
    for label, prefix, price in (("Open", "open_", actual["open"]), ("Close", "", actual["close"])):
        if not np.isfinite(price) or price <= 0:
            raise ValueError("Actual prices are unavailable for this date.")
        projected = estimate[prefix + "median"]
        if projected is None:
            continue
        rows.append(dict(label=label, predicted=projected, actual=price,
                         error=100 * abs(projected - price) / price,
                         baseline=100 * abs(estimate["last_close"] - price) / price,
                         inside=estimate[prefix + "low"] <= price <= estimate[prefix + "high"]))
    return rows


def backtest_daily_close(close, sessions=60, n_paths=2000):
    """Score recent one-session forecasts, fitting each from earlier closes only."""
    history = close.sort_index()
    if len(history) < sessions + 3:
        raise ValueError("Not enough closing prices for the daily accuracy check.")
    forecasts = []
    actual = []
    previous = []
    covered = []
    for date, price in history.iloc[-sessions:].items():
        estimate = forecast_daily_close(history, date, n_paths=n_paths)
        forecasts.append(estimate["median"])
        actual.append(float(price))
        previous.append(float(estimate["last_close"]))
        covered.append(estimate["low"] <= price <= estimate["high"])
    actual = np.asarray(actual)
    forecasts = np.asarray(forecasts)
    previous = np.asarray(previous)
    errors = np.abs(forecasts / actual - 1.0)
    return {
        "sessions": sessions,
        "mae": float(np.mean(np.abs(forecasts - actual))),
        "mape": float(np.mean(errors) * 100),
        "within_2_pct": float(np.mean(errors <= 0.02) * 100),
        "coverage": float(np.mean(covered) * 100),
        "previous_close_mape": float(np.mean(np.abs(previous / actual - 1.0)) * 100),
    }


def bands(values, percentiles=(5, 25, 50, 75, 95)):
    return {p: np.percentile(values, p, axis=0) for p in percentiles}


def empirical_expected_shortfall_value(final_values, alpha=0.05):
    """
    Acerbi & Tasche (2002) probability-weighted empirical Expected Shortfall of portfolio values
    over the bottom `alpha` (default 5%) tail probability mass.

    Handles tied values at the quantile boundary accurately:
      For sorted values s[0] <= ... <= s[N-1] and m = alpha * N:
      - If m <= 1.0: tail mean equals s[0].
      - Else with k = floor(m) and frac = m - k:
            E[V in bottom alpha] = (sum(s[:k]) + frac * s[k]) / m
    """
    arr = np.asarray(final_values, dtype=float)
    if arr.size == 0:
        raise ValueError("Simulated final values cannot be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Simulated final values contain non-finite entries.")
    if not (0.0 < float(alpha) <= 1.0):
        raise ValueError("Tail probability alpha must satisfy 0 < alpha <= 1.")

    s = np.sort(arr)
    n = len(s)
    m = float(alpha) * n
    if m <= 1.0:
        return float(s[0])
    k = int(np.floor(m))
    frac = m - k
    if k >= n:
        return float(np.mean(s))
    tail_sum = float(np.sum(s[:k])) + frac * float(s[k])
    return float(tail_sum / m)


def risk_summary(values, current_value):
    """
    Horizon-end distribution and loss thresholds.

    Explicit distinction:
    - p5_value / median_value / p95_value / expected_value: terminal portfolio VALUES (Rs)
    - var_5_loss (alias `worst_case_loss`): max(0, current_value - p5_value)
    - cvar_5_loss (alias `cvar_loss`): max(0, current_value - E_emp[V_T in bottom 5% mass])
    """
    v0 = float(current_value)
    if not np.isfinite(v0):
        raise ValueError("current_value must be finite.")
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("values must be a non-empty 2D array of shape (n_paths, T).")
    final = arr[:, -1]
    if not np.all(np.isfinite(final)):
        raise ValueError("Simulated terminal values contain non-finite entries.")

    p5 = float(np.percentile(final, 5))
    p95 = float(np.percentile(final, 95))
    median = float(np.median(final))
    expected = float(final.mean())

    es_val = empirical_expected_shortfall_value(final, alpha=0.05)
    var_5_loss = max(0.0, v0 - p5)
    cvar_5_loss = max(0.0, v0 - es_val)

    return {
        "prob_loss": float(np.mean(final < v0)),
        "median": median,
        "median_value": median,
        "p5": p5,
        "p5_value": p5,
        "p95": p95,
        "p95_value": p95,
        "expected": expected,
        "expected_value": expected,
        "expected_shortfall_value": es_val,
        "worst_case_loss": var_5_loss,
        "var_5_loss": var_5_loss,
        "cvar_loss": cvar_5_loss,
        "cvar_5_loss": cvar_5_loss,
        "var_5_pct": (var_5_loss / v0 * 100.0) if v0 > 0 else 0.0,
        "cvar_5_pct": (cvar_5_loss / v0 * 100.0) if v0 > 0 else 0.0,
        "loss_convention": "Shortfall below initial portfolio value V: max(0, V - P5) and max(0, V - ES_5%(V_T)).",
    }


# ---------- forecast vs actual & evaluation scoring ----------
def compare_with_actual(actual, paths):
    """Evaluate [p5, p95] intervals and p50 median forecast against actual observations."""
    h = len(actual)
    b = bands(paths[:, 1:h + 1], percentiles=(5, 50, 95))
    act = np.asarray(actual, dtype=float)
    lower, median, upper = b[5], b[50], b[95]
    inside = (act >= lower) & (act <= upper)
    err = median - act
    width = upper - lower

    alpha = 0.10
    winkler = (
        width
        + (2.0 / alpha) * np.maximum(0.0, lower - act)
        + (2.0 / alpha) * np.maximum(0.0, act - upper)
    )

    pos_mask = np.all(act > 0)
    if pos_mask:
        abs_pct = np.abs(median / act - 1.0) * 100.0
        mape = float(np.mean(abs_pct))
        median_ape = float(np.median(abs_pct))
        rel_width = float(np.mean(width / act) * 100.0)
        final_err_pct = float((median[-1] / act[-1] - 1.0) * 100.0)
    else:
        mape = None
        median_ape = None
        rel_width = None
        final_err_pct = None

    return {
        "dates": list(actual.index),
        "actual": act,
        "p5": lower,
        "p50": median,
        "p95": upper,
        "coverage": float(inside.mean()),
        "marginal_coverage": float(inside.mean()),
        "simultaneous_inside": bool(inside.all()),
        "final_inside": bool(inside[-1]),
        "mean_interval_width": float(np.mean(width)),
        "mean_rel_interval_width_pct": rel_width,
        "final_error_pct": final_err_pct,
        "median_error": float(np.median(err)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mape": mape,
        "median_ape": median_ape,
        "interval_score": float(np.mean(winkler)),
        "var_exception_rate": float(np.mean(act < lower)),
    }


def run_backtest(close, train_end, horizon=250, n_paths=1000, correlated=True, seed=42,
                 allocation=1_000_000.0, method="gbm"):
    """Strict causal out-of-sample backtest calibrating strictly on observations <= train_end."""
    close = _validate_close_df(close.dropna())
    cutoff = pd.Timestamp(train_end)
    train = close[close.index <= cutoff]
    test = close[close.index > cutoff].iloc[:horizon]
    if len(train) < 60:
        raise ValueError("Not enough training data (need at least 60 trading days).")
    if len(test) < 20:
        raise ValueError("Not enough data after the 'train until' date to test against "
                         "(need at least 20 trading days). Choose an earlier date.")

    cal = calibrate(train)
    s0 = train.iloc[-1].to_numpy(dtype=float)
    paths = simulate_paths(s0, cal["mu"], cal["cov"], len(test), n_paths, correlated, seed,
                           method=method, n_days=cal["n_days"],
                           excess_kurtosis=cal["excess_kurtosis"])

    per_stock = {}
    for i, name in enumerate(close.columns):
        per_stock[name] = compare_with_actual(test[name], paths[:, :, i])

    units = (allocation / len(s0)) / s0
    port_paths = portfolio_paths(paths, units)
    port_actual = pd.Series((test.to_numpy(dtype=float) * units).sum(axis=1), index=test.index)
    portfolio = compare_with_actual(port_actual, port_paths)

    return {
        "per_stock": per_stock,
        "portfolio": portfolio,
        "calibration": cal,
        "method": method,
        "train_start": train.index[0],
        "train_end": train.index[-1],
        "test_start": test.index[0],
        "test_end": test.index[-1],
        "n_train": len(train),
        "n_test": len(test),
        "n_paths": n_paths,
    }


def run_walk_forward(close, cutoffs=None, horizon=250, n_paths=1000, correlated=True,
                     seed=42, allocation=1_000_000.0, method="gbm"):
    """Expanding-window walk-forward validation across chronological forecast origins."""
    close = _validate_close_df(close.dropna())
    if cutoffs is None:
        candidate = ["2022-12-31", "2023-12-31", "2024-12-31", "2025-12-31"]
    else:
        candidate = list(cutoffs)

    valid_cutoffs = []
    for c in candidate:
        ts = pd.Timestamp(c)
        if int((close.index <= ts).sum()) >= 60 and int((close.index > ts).sum()) >= 20:
            valid_cutoffs.append(ts)

    if not valid_cutoffs and cutoffs is None and len(close) >= 120:
        for frac in (0.5, 0.7):
            idx = int(len(close) * frac)
            if idx >= 60 and (len(close) - idx) >= 20:
                valid_cutoffs.append(close.index[idx])

    if not valid_cutoffs:
        raise ValueError("Insufficient observations for walk-forward validation windows.")

    windows = []
    for k, cutoff in enumerate(valid_cutoffs):
        bt = run_backtest(close, cutoff, horizon=horizon, n_paths=n_paths,
                          correlated=correlated, seed=None if seed is None else int(seed) + k,
                          allocation=allocation, method=method)
        windows.append(bt)

    def _mean_opt(vals):
        clean = [v for v in vals if v is not None]
        return float(np.mean(clean)) if clean else None

    per_stock_summary = {}
    for sym in close.columns:
        per_stock_summary[sym] = {
            "mean_coverage": float(np.mean([w["per_stock"][sym]["coverage"] for w in windows])),
            "simultaneous_rate": float(np.mean([w["per_stock"][sym]["simultaneous_inside"] for w in windows])),
            "mean_rel_width_pct": _mean_opt([w["per_stock"][sym]["mean_rel_interval_width_pct"] for w in windows]),
            "mean_mae": float(np.mean([w["per_stock"][sym]["mae"] for w in windows])),
            "mean_rmse": float(np.mean([w["per_stock"][sym]["rmse"] for w in windows])),
            "mean_mape": _mean_opt([w["per_stock"][sym]["mape"] for w in windows]),
            "mean_median_ape": _mean_opt([w["per_stock"][sym]["median_ape"] for w in windows]),
            "mean_interval_score": float(np.mean([w["per_stock"][sym]["interval_score"] for w in windows])),
            "mean_var_exception_rate": float(np.mean([w["per_stock"][sym]["var_exception_rate"] for w in windows])),
        }

    summary = {
        "method": method,
        "horizon": int(horizon),
        "n_windows": len(windows),
        "mean_stock_coverage": float(np.mean([s["mean_coverage"] for s in per_stock_summary.values()])),
        "mean_portfolio_coverage": float(np.mean([w["portfolio"]["coverage"] for w in windows])),
        "simultaneous_portfolio_coverage_rate": float(np.mean([w["portfolio"]["simultaneous_inside"] for w in windows])),
        "mean_portfolio_rel_width_pct": _mean_opt([w["portfolio"]["mean_rel_interval_width_pct"] for w in windows]),
        "mean_portfolio_mae": float(np.mean([w["portfolio"]["mae"] for w in windows])),
        "mean_portfolio_rmse": float(np.mean([w["portfolio"]["rmse"] for w in windows])),
        "mean_portfolio_mape": _mean_opt([w["portfolio"]["mape"] for w in windows]),
        "mean_portfolio_median_ape": _mean_opt([w["portfolio"]["median_ape"] for w in windows]),
        "mean_portfolio_interval_score": float(np.mean([w["portfolio"]["interval_score"] for w in windows])),
        "mean_portfolio_var_exception_rate": float(np.mean([w["portfolio"]["var_exception_rate"] for w in windows])),
        "mean_portfolio_median_error": float(np.mean([w["portfolio"]["median_error"] for w in windows])),
        "mean_portfolio_final_error_pct": _mean_opt([w["portfolio"]["final_error_pct"] for w in windows]),
        "per_stock_summary": per_stock_summary,
    }

    return {"windows": windows, "summary": summary, "limitations": MODEL_LIMITATIONS}


def compare_models_walk_forward(close, horizons=(60, 120, 250), cutoffs=None,
                                n_paths=1000, correlated=True, seed=42):
    """Side-by-side comparison of baseline GBM vs Predictive Student-t GBM across horizons."""
    rows = []
    for h in horizons:
        for m in ("gbm", "predictive_t"):
            wf = run_walk_forward(close, cutoffs=cutoffs, horizon=h, n_paths=n_paths,
                                  correlated=correlated, seed=seed, method=m)
            rows.append(wf["summary"])
    return rows
