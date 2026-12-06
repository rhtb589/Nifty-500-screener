"""Statistical arbitrage (pairs trading) scan backing the Quant page section.

Implements the four-step workflow from the reference notebook on the daily
histories in stock_data/:

  1. Candidate pairs — stocks in the same sector (Nifty 500 universe fallback)
     screened on formation-period return correlation, then Engle-Granger
     cointegration of log prices.
  2. Relationship   — OLS hedge ratio: log(P_A) = alpha + beta * log(P_B),
     spread = log(P_A) - alpha - beta * log(P_B).
  3. Signals        — standardized spread rules:
                        enter  beyond ±entry_z   (default ±2.0)
                        exit   inside  ±exit_z    (default ±0.5)
                        stop   beyond ±stop_z     (default ±4.0)
  4. Backtest       — out-of-sample (last 30% of the common history, never used
     for pair selection or hedge-ratio fitting) returns, Sharpe, drawdown and
     transaction costs, equal-weighted across the top pairs.

Cointegration tests dominate the runtime, so results are cached in memory per
ticker + parameter set for a few minutes.
"""

import itertools
import os
import time

import numpy as np
import pandas as pd

from .base import STOCK_DATA_DIR, _load_all, resolve_ticker
from .db import is_db_configured, list_price_tickers, load_close_matrix
from .quant import _json_safe  # shared NaN -> null sanitizer for jsonify

try:  # statsmodels/scipy are optional so the rest of the app still boots
    from statsmodels.api import OLS, add_constant
    from statsmodels.tsa.stattools import coint
    _STATS_OK = True
    _STATS_ERROR = ""
except Exception as exc:  # pragma: no cover - environment dependent
    _STATS_OK = False
    _STATS_ERROR = str(exc)

DEFAULT_PARAMS = {
    "entry_z": 2.0,      # open a position beyond this many spread std devs
    "exit_z": 0.5,       # close when the spread reverts inside this band
    "stop_z": 4.0,       # hard stop when the spread keeps diverging
    "cost_bps": 10.0,    # cost per unit of turnover (bps)
    "top_pairs": 10,     # pairs carried into the backtest (lowest p-value first)
    "min_corr": 0.50,    # formation-period return correlation filter
    "max_coint_p": 0.05, # Engle-Granger significance threshold
    "horizon": 10,       # AR(1) forecast horizon, in trading days
}

MIN_OBSERVATIONS = 120   # bars a single stock needs before it can be screened
MIN_COMMON_DAYS = 150    # common trading days required after aligning prices
MIN_TEST_DAYS = 30       # test period must be at least this long
MAX_STOCKS = 80          # universe cap, as in the reference notebook
FORMATION_SPLIT = 0.70   # 70% formation / 30% out-of-sample test

_CACHE: dict = {}
_CACHE_TTL_SECONDS = 900
_CACHE_MAX = 32


# ---------- parameters ----------

def parse_stat_arb_params(args) -> dict:
    """Validate request parameters against DEFAULT_PARAMS.

    Non-numeric values raise ValueError (route returns 400); out-of-range
    numbers are clamped into a usable band instead of failing the scan.
    """
    params = dict(DEFAULT_PARAMS)
    casts = {"entry_z": float, "exit_z": float, "stop_z": float,
             "cost_bps": float, "top_pairs": int, "min_corr": float,
             "max_coint_p": float, "horizon": int}
    for key, cast in casts.items():
        raw = args.get(key) if hasattr(args, "get") else None
        if raw is None or raw == "":
            continue
        try:
            params[key] = cast(raw)
        except (TypeError, ValueError):
            raise ValueError(f"Invalid value for '{key}': {raw!r}")

    params["entry_z"] = float(np.clip(params["entry_z"], 0.5, 6.0))
    params["exit_z"] = float(np.clip(params["exit_z"], 0.0, params["entry_z"]))
    params["stop_z"] = float(np.clip(params["stop_z"], params["entry_z"], 10.0))
    params["cost_bps"] = float(np.clip(params["cost_bps"], 0.0, 200.0))
    params["top_pairs"] = int(np.clip(params["top_pairs"], 1, 25))
    params["min_corr"] = float(np.clip(params["min_corr"], 0.0, 1.0))
    params["max_coint_p"] = float(np.clip(params["max_coint_p"], 0.001, 0.25))
    params["horizon"] = int(np.clip(params["horizon"], 1, 25))
    return params


def _cache_get(key):
    entry = _CACHE.get(key)
    if not entry:
        return None
    stamp, payload = entry
    if time.time() - stamp > _CACHE_TTL_SECONDS:
        _CACHE.pop(key, None)
        return None
    return payload


def _cache_put(key, payload):
    if len(_CACHE) >= _CACHE_MAX:
        _CACHE.clear()
    _CACHE[key] = (time.time(), payload)


# ---------- data ----------

def _candidate_tickers(key: str, df: pd.DataFrame) -> tuple[list, str]:
    """Tickers to screen: the selected stock's sector peers when there are
    enough of them, otherwise the wider Nifty 500 universe (capped)."""
    sector = str(df.loc[key].get("sector") or "")
    sector_pool, universe_pool = [], []
    available = set(list_price_tickers()) if is_db_configured() else None
    for tk in df.index.astype(str):
        if available is not None:
            if tk not in available:
                continue
        elif not os.path.exists(os.path.join(STOCK_DATA_DIR, f"{tk}.csv")):
            continue
        universe_pool.append(tk)
        if sector and str(df.loc[tk].get("sector") or "") == sector:
            sector_pool.append(tk)

    if len(sector_pool) >= 6:
        pool, scope = sector_pool, (sector or "selected sector")
    else:
        # Too few peers in the sector: widen the scan rather than fail.
        pool, scope = universe_pool, "Nifty 500"

    pool = sorted(set(pool))
    ordered = ([key] if key in pool else []) + [t for t in pool if t != key]
    return ordered[:MAX_STOCKS], scope


def _price_matrix(tickers: list) -> pd.DataFrame:
    """Wide close-price matrix (index = trading date) for `tickers`.

    Stocks with fewer than MIN_OBSERVATIONS valid closes are dropped before
    the common-date alignment so one short history cannot truncate everyone.
    """
    if is_db_configured():
        return load_close_matrix(tickers, min_observations=MIN_OBSERVATIONS)

    frames = {}
    for tk in tickers:
        path = os.path.join(STOCK_DATA_DIR, f"{tk}.csv")
        try:
            series = pd.read_csv(path, index_col=0, parse_dates=True)["Close"]
        except Exception:
            continue
        series = pd.to_numeric(series, errors="coerce").dropna()
        series = series[series > 0]
        if len(series) >= MIN_OBSERVATIONS:
            frames[tk] = series
    if not frames:
        return pd.DataFrame()
    return pd.DataFrame(frames).sort_index()


# ---------- steps 1-2: screening & hedge ratio ----------

def _coint_test(train: pd.DataFrame, a: str, b: str):
    """Engle-Granger on formation log prices + return correlation.

    Returns the pair metadata dict used everywhere downstream, or None when
    the test cannot be computed.
    """
    pair = train[[a, b]].dropna()
    if len(pair) < MIN_OBSERVATIONS:
        return None
    corr = float(pair.pct_change(fill_method=None).iloc[1:].corr().iloc[0, 1])
    try:
        statistic, pvalue, _crit = coint(
            np.log(pair[a]), np.log(pair[b]), trend="c", autolag="aic")
    except (ValueError, np.linalg.LinAlgError):
        return None
    if not np.isfinite(pvalue):
        return None
    return {
        "stock_a": a, "stock_b": b,
        "correlation": corr,
        "coint_stat": float(statistic),
        "pvalue": float(pvalue),
    }


def _screen_pairs(train: pd.DataFrame, min_corr: float, max_p: float) -> list[dict]:
    """Correlation filter, then Engle-Granger on formation-period log prices."""
    returns = train.pct_change(fill_method=None).iloc[1:]
    correlation = returns.corr()
    pairs = []
    for a, b in itertools.combinations(list(train.columns), 2):
        corr = correlation.loc[a, b]
        if not np.isfinite(corr) or corr < min_corr:
            continue
        meta = _coint_test(train, a, b)
        if meta is not None and meta["pvalue"] < max_p:
            pairs.append(meta)
    pairs.sort(key=lambda x: x["pvalue"])
    return pairs


def _fit_pair(train: pd.DataFrame, a: str, b: str):
    """OLS hedge ratio on formation prices: log(A) = alpha + beta * log(B)."""
    pair = train[[a, b]].dropna()
    if len(pair) < MIN_OBSERVATIONS:
        return None
    fit = OLS(np.log(pair[a]), add_constant(np.log(pair[b]))).fit()
    alpha = float(fit.params.iloc[0])
    beta = float(fit.params.iloc[1])
    spread = np.log(pair[a]) - alpha - beta * np.log(pair[b])
    mean = float(spread.mean())
    std = float(spread.std(ddof=1))
    if not np.isfinite(std) or std <= 0:
        return None
    return {"alpha": alpha, "beta": beta, "spread_mean": mean, "spread_std": std}


# ---------- steps 3-4: signals & backtest ----------

def _simulate(z: np.ndarray, entry_z: float, exit_z: float, stop_z: float):
    """State machine from the reference notebook, tagging each state change.

    Returns (states, events) where events are
    (index, kind, position_before, position_after) and kind is one of
    enter_long / enter_short / exit / stop / flat.
    """
    state = 0
    states, events = [], []
    for i, value in enumerate(z):
        if not np.isfinite(value):
            if state != 0:
                events.append((i, "flat", state, 0))
            state = 0
        elif state == 0:
            if value <= -entry_z:
                state = 1
                events.append((i, "enter_long", 0, 1))
            elif value >= entry_z:
                state = -1
                events.append((i, "enter_short", 0, -1))
        elif abs(value) <= exit_z or abs(value) >= stop_z:
            events.append((i, "stop" if abs(value) >= stop_z else "exit", state, 0))
            state = 0
        states.append(state)
    return np.asarray(states, dtype=int), events


def _metrics(returns: pd.Series, equity: pd.Series) -> dict:
    """Annualized return/vol, Sharpe, max drawdown, hit rate (rf = 0)."""
    r = returns.dropna()
    if len(r) < 2 or equity.iloc[-1] <= 0:
        return {}
    vol = float(r.std(ddof=1) * np.sqrt(252))
    sharpe = (float(np.sqrt(252) * r.mean() / r.std(ddof=1))
              if r.std(ddof=1) > 0 else np.nan)
    return {
        "total_return": float(equity.iloc[-1] - 1),
        "ann_return": float(equity.iloc[-1] ** (252 / len(r)) - 1),
        "ann_vol": vol,
        "sharpe": sharpe,
        "max_drawdown": float((equity / equity.cummax() - 1).min()),
        "positive_days": float((r > 0).mean()),
        "trading_days": int(len(r)),
    }


_SIDE = {1: "Long spread", -1: "Short spread"}


def _backtest_pair(pair: dict, train: pd.DataFrame, test: pd.DataFrame, p: dict):
    """Out-of-sample backtest with formation-period parameters held fixed."""
    a, b = pair["stock_a"], pair["stock_b"]
    fitted = _fit_pair(train, a, b)
    if fitted is None:
        return None

    holdout = test[[a, b]].dropna()
    if len(holdout) < MIN_TEST_DAYS:
        return None

    spread = np.log(holdout[a]) - fitted["alpha"] - fitted["beta"] * np.log(holdout[b])
    z = ((spread - fitted["spread_mean"]) / fitted["spread_std"]).to_numpy()
    states, events = _simulate(z, p["entry_z"], p["exit_z"], p["stop_z"])
    signal = pd.Series(states, index=holdout.index)

    # Trade only after the close that produced the signal.
    position = signal.shift(1).fillna(0)
    returns = holdout.pct_change(fill_method=None)

    # Simplified beta-neutral spread return, normalized by 1 + |beta|.
    spread_return = (returns[a] - fitted["beta"] * returns[b]) / (1 + abs(fitted["beta"]))
    gross = position * spread_return

    turnover = position.diff().abs()
    if len(turnover):
        turnover.iloc[0] = abs(position.iloc[0])
    costs = turnover * p["cost_bps"] / 10000
    net = (gross - costs).fillna(0)

    equity = (1 + net).cumprod()

    # Trades: pair each entry event with the state change that closed it.
    trades = []
    open_trade = None
    for idx, kind, before, after in events:
        if kind in ("enter_long", "enter_short"):
            open_trade = {
                "side": _SIDE.get(after, "Flat"),
                "entry_i": idx,
                "entry_z": float(z[idx]),
                "entry_date": holdout.index[idx],
                "reason": None,
            }
        elif open_trade is not None:
            open_trade["exit_i"] = idx
            open_trade["exit_z"] = float(z[idx])
            open_trade["exit_date"] = holdout.index[idx]
            open_trade["reason"] = {"exit": "Reverted to mean",
                                    "stop": "Stop loss",
                                    "flat": "Data gap"}.get(kind, kind)
            trades.append(open_trade)
            open_trade = None

    for t in trades:
        lo = t["entry_i"] + 1
        hi = min(t["exit_i"] + 1, len(net))  # include the exit-day cost
        window = net.iloc[lo:hi] if hi > lo else net.iloc[lo:lo]
        t["days"] = int(t["exit_i"] - t["entry_i"])
        t["return"] = float((1 + window).prod() - 1) if len(window) else 0.0

    last_position = int(position.iloc[-1]) if len(position) else 0
    last_signal = int(signal.iloc[-1]) if len(signal) else 0

    return {
        "pair": pair,
        "fit": fitted,
        "dates": [d.strftime("%Y-%m-%d") for d in holdout.index],
        "z": [float(v) for v in z],
        "spread": [float(v) for v in spread.to_numpy()],
        "position": [int(v) for v in position.to_numpy()],
        "net_return": net,
        "metrics": _metrics(net, equity),
        "trades": trades,
        "last_z": float(z[-1]) if len(z) else np.nan,
        "last_signal": last_signal,
        "last_position": last_position,
    }


def _signal_label(position: int) -> tuple[str, str]:
    """(signal, action) words for a position state — mirrors the UI rules table."""
    if position == 1:
        return "Long spread", "Buy A and short B in hedge-ratio proportion"
    if position == -1:
        return "Short spread", "Short A and buy B in hedge-ratio proportion"
    return "Flat", "No position — wait for the next entry band"


# ---------- AR(1) spread forecast ----------

FORECAST_HISTORY = 60   # formation z-scores shown before the forecast path


def _forecast_zone(z: float, p: dict) -> str:
    """Where a forecast z would sit relative to the trading bands."""
    az = abs(z)
    if az >= p["entry_z"]:
        return "entry zone"
    if az <= p["exit_z"]:
        return "flat zone"
    return "in between"


def _forecast_spread(train: pd.DataFrame, prices: pd.DataFrame,
                     a: str, b: str, fit: dict, p: dict):
    """AR(1) forecast of the spread z-score for the pair (see the reference
    notebook the Lab UI mirrors):

      z[t] = intercept + phi * z[t-1]   fitted on formation-period z-scores,
      anchored at the latest bar's z (formation parameters stay frozen),
      recursed `horizon` steps ahead, with the mean-reversion half-life
      -ln2/ln(phi) reported only when 0 < phi < 1 (a genuinely stationary,
      persistent AR(1)).

    Returns a display-ready dict, or None when the fit is degenerate.
    """
    horizon = int(p["horizon"])

    z_train = ((np.log(train[a]) - fit["alpha"]
                - fit["beta"] * np.log(train[b])
                - fit["spread_mean"]) / fit["spread_std"]).dropna()
    if len(z_train) < 20:
        return None

    lagged = z_train.iloc[:-1].to_numpy()
    nxt = z_train.iloc[1:].to_numpy()
    if not (np.isfinite(lagged).all() and np.isfinite(nxt).all()):
        return None

    X_ar = np.column_stack([np.ones(len(lagged)), lagged])
    intercept, phi = np.linalg.lstsq(X_ar, nxt, rcond=None)[0]
    intercept, phi = float(intercept), float(phi)
    if not np.isfinite(intercept) or not np.isfinite(phi):
        return None

    # Current z from the latest common bar, frozen formation parameters.
    full = prices[[a, b]].dropna()
    last = full.iloc[-1]
    current_spread = np.log(last[a]) - fit["alpha"] - fit["beta"] * np.log(last[b])
    current_z = float((current_spread - fit["spread_mean"]) / fit["spread_std"])

    # Recursive walk: z_{t+1} = c + phi * z_t.
    path = []
    z_value = current_z
    for _ in range(horizon):
        z_value = intercept + phi * z_value
        path.append(float(z_value))

    stationary = bool(0 < phi < 1)
    half_life = float(-np.log(2) / np.log(phi)) if stationary else None

    hist = z_train.tail(FORECAST_HISTORY)
    return {
        "a": a, "b": b,
        "alpha": fit["alpha"], "beta": fit["beta"],
        "current_z": current_z,
        "current_date": str(full.index[-1].date()),
        "ar1_intercept": intercept,
        "ar1_phi": phi,
        "stationary": stationary,
        "half_life": half_life,
        "horizon": horizon,
        "history_dates": [d.strftime("%Y-%m-%d") for d in hist.index],
        "history_z": [float(v) for v in hist.to_numpy()],
        "path": path,
        "rows": [{"day": i + 1, "z": v, "zone": _forecast_zone(v, p)}
                 for i, v in enumerate(path)],
        "expected_signal": _signal_label_from_z(path[-1] if path else current_z, p),
    }


def _signal_label_from_z(z: float, p: dict) -> str:
    """The position the AR(1) path implies once it reaches its horizon value."""
    az = abs(z)
    if az >= p["entry_z"]:
        return "Long spread" if z <= -p["entry_z"] else "Short spread"
    return "Flat — inside the exit band"


# ---------- payload ----------

def _assemble_payload(key, df, scope, mode, prices, train, test,
                      screened, results, p) -> dict:
    """Common payload shape for both the auto-scan and the picked-pair modes.

    `screened` are the candidate pairs (pair mode passes its single, manually
    selected pair regardless of significance), `results` the backtested ones.
    """
    # Equal-weight across the available pair strategies, cash is not a loss.
    panel = pd.concat([r["net_return"].rename(f"{r['pair']['stock_a']}__{r['pair']['stock_b']}")
                       for r in results], axis=1)
    portfolio = panel.mean(axis=1, skipna=True).fillna(0)
    equity = (1 + portfolio).cumprod()

    def _rank_key(result):
        s = result["metrics"].get("sharpe")
        return s if s is not None and np.isfinite(s) else -9e9

    best = max(results, key=_rank_key)
    best_signal, best_action = _signal_label(best["last_signal"])

    # AR(1) forecast of the leading pair's spread (see _forecast_spread);
    # a degenerate fit must never take the whole payload down.
    try:
        forecast = _forecast_spread(
            train, prices, best["pair"]["stock_a"], best["pair"]["stock_b"],
            best["fit"], p)
    except Exception:
        forecast = None

    pairs_out = []
    for i, r in enumerate(results):
        m = r["metrics"]
        signal, action = _signal_label(r["last_signal"])
        pairs_out.append({
            "rank": i + 1,
            "stock_a": r["pair"]["stock_a"],
            "stock_b": r["pair"]["stock_b"],
            "correlation": r["pair"]["correlation"],
            "pvalue": r["pair"]["pvalue"],
            "coint_stat": r["pair"]["coint_stat"],
            "cointegrated": (r["pair"]["pvalue"] is not None
                             and r["pair"]["pvalue"] < p["max_coint_p"]),
            "alpha": r["fit"]["alpha"],
            "beta": r["fit"]["beta"],
            "spread_std": r["fit"]["spread_std"],
            "last_z": r["last_z"],
            "signal": signal,
            "signal_pos": r["last_signal"],
            "action": action,
            "total_return": m.get("total_return"),
            "ann_return": m.get("ann_return"),
            "ann_vol": m.get("ann_vol"),
            "sharpe": m.get("sharpe"),
            "max_drawdown": m.get("max_drawdown"),
            "trades": len(r["trades"]),
            "win_rate": (float(np.mean([t["return"] > 0 for t in r["trades"]]))
                         if r["trades"] else None),
            "is_best": r is best,
        })

    trade_log = [{
        "rank": i + 1,
        "side": t["side"],
        "entry_date": t["entry_date"].strftime("%Y-%m-%d"),
        "entry_z": t["entry_z"],
        "exit_date": t["exit_date"].strftime("%Y-%m-%d"),
        "exit_z": t["exit_z"],
        "days": t["days"],
        "return": t["return"],
        "reason": t["reason"],
    } for i, t in enumerate(best["trades"])]

    portfolio_metrics = _metrics(portfolio, equity)
    total_trades = sum(len(r["trades"]) for r in results)
    wins = sum(1 for r in results for t in r["trades"] if t["return"] > 0)

    window_line = (f"{len(prices)} common trading days — formation "
                   f"{train.index.min().date()} to {train.index.max().date()}, test "
                   f"{test.index.min().date()} to {test.index.max().date()}.")
    rules_line = (f"out of sample with entry ±{p['entry_z']:.1f}σ, exit ±{p['exit_z']:.1f}σ, "
                  f"stop ±{p['stop_z']:.1f}σ and {p['cost_bps']:.0f} bps of costs.")

    if mode == "pair":
        top = screened[0] if screened else None
        summary = [f"Manually selected pair {best['pair']['stock_a']} / "
                   f"{best['pair']['stock_b']} ({scope}) over {window_line}"]
        if top and top.get("pvalue") is not None:
            verdict = ("passes" if top["pvalue"] < p["max_coint_p"] else "fails")
            summary.append(
                f"Engle-Granger p = {top['pvalue']:.3f} — the pair {verdict} the "
                f"p < {p['max_coint_p']:.2f} cointegration threshold "
                f"(formation correlation {top['correlation']:.2f}); hedge ratio "
                f"β = {best['fit']['beta']:.2f}, α = {best['fit']['alpha']:.3f}.")
    else:
        summary = [f"Screened {len(prices.columns)} stocks ({scope}) over {window_line}"]
        summary.append(
            f"{len(screened)} pairs cleared the filters (correlation ≥ {p['min_corr']:.2f}, "
            f"Engle-Granger p < {p['max_coint_p']:.2f}); {len(results)} were backtested "
            f"{rules_line}")
        if screened:
            top = screened[0]
            summary.append(
                f"Most cointegrated pair: {top['stock_a']} / {top['stock_b']} "
                f"(p = {top['pvalue']:.3f}, formation correlation {top['correlation']:.2f}).")

    if total_trades:
        label = "across the tested pairs" if mode != "pair" else "in the test window"
        summary.append(
            f"{total_trades} trades {label}, {wins} profitable "
            f"({wins / total_trades * 100:.0f}% win rate).")
    if portfolio_metrics:
        label = "Equal-weight portfolio" if mode != "pair" else "Pair backtest"
        summary.append(
            f"{label} (test period): total return "
            f"{portfolio_metrics['total_return'] * 100:+.1f}%, Sharpe "
            f"{portfolio_metrics['sharpe']:.2f}, max drawdown "
            f"{portfolio_metrics['max_drawdown'] * 100:.1f}%, positive on "
            f"{portfolio_metrics['positive_days'] * 100:.0f}% of days.")
    summary.append(
        f"{best['pair']['stock_a']} / {best['pair']['stock_b']} currently sits at "
        f"z = {best['last_z']:.2f} → {best_signal.lower()}.")
    if forecast:
        if forecast["stationary"]:
            summary.append(
                f"AR(1) spread forecast: φ = {forecast['ar1_phi']:.2f} implies a "
                f"half-life of ≈ {forecast['half_life']:.1f} trading days; from "
                f"z = {forecast['current_z']:.2f} the path decays toward "
                f"z ≈ {forecast['path'][-1]:.2f} over {forecast['horizon']} days "
                f"({forecast['expected_signal'].lower()} at the horizon).")
        else:
            summary.append(
                f"AR(1) spread forecast: φ = {forecast['ar1_phi']:.2f} sits outside "
                "(0, 1), so the spread shows no stable mean reversion and the "
                "forecast path should not be read as a reversion signal.")
    summary.append(
        "Backtest caveats: hedge ratios are fixed from the formation window, "
        "costs are a flat turnover charge, and short availability, slippage and "
        "corporate actions are not modelled — treat this as research, not advice.")

    payload = {
        "mode": mode,
        "ticker": key,
        "name": str(df.loc[key].get("shortName") or key),
        "sector": str(df.loc[key].get("sector") or ""),
        "scope": scope,
        "params": p,
        "universe": {
            "stocks_scanned": int(prices.shape[1]),
            "stocks_with_history": int(prices.shape[1]),
            "common_days": int(len(prices)),
            "formation_days": int(len(train)),
            "test_days": int(len(test)),
            "formation_range": [str(train.index.min().date()), str(train.index.max().date())],
            "test_range": [str(test.index.min().date()), str(test.index.max().date())],
            "candidates_found": len(screened),
            "pairs_backtested": len(results),
        },
        "pairs": pairs_out,
        "portfolio": portfolio_metrics,
        "portfolio_chart": {
            "dates": [d.strftime("%Y-%m-%d") for d in equity.index],
            "equity": [float(v) for v in equity.to_numpy()],
            "drawdown": [float(v) * 100 for v in (equity / equity.cummax() - 1).to_numpy()],
        },
        "best_pair": {
            "stock_a": best["pair"]["stock_a"],
            "stock_b": best["pair"]["stock_b"],
            "alpha": best["fit"]["alpha"],
            "beta": best["fit"]["beta"],
            "spread_mean": best["fit"]["spread_mean"],
            "spread_std": best["fit"]["spread_std"],
            "dates": best["dates"],
            "z": best["z"],
            "spread": best["spread"],
            "position": best["position"],
            "last_z": best["last_z"],
            "signal": best_signal,
            "action": best_action,
            "metrics": best["metrics"],
        },
        "trade_log": trade_log,
        "forecast": forecast,
        "summary": summary,
        "generated_at": time.strftime("%Y-%m-%d %H:%M"),
        "note": ("Pairs are selected and hedge ratios fitted on the formation "
                 "window only; every return shown is out of sample."),
    }
    return _json_safe(payload)


def _require_statsmodels():
    if not _STATS_OK:
        raise RuntimeError(
            "statsmodels/scipy are required for the stat-arb engine "
            f"({_STATS_ERROR or 'not installed'}) — pip install statsmodels scipy.")


def _merged_params(params: dict) -> dict:
    p = dict(DEFAULT_PARAMS)
    p.update({k: v for k, v in (params or {}).items() if k in DEFAULT_PARAMS})
    return p


def _train_test_split(prices: pd.DataFrame):
    """70/30 formation/test split with clear errors on short histories."""
    if prices.shape[1] < 2 or len(prices) < MIN_COMMON_DAYS:
        raise ValueError(
            "Insufficient common history — need at least "
            f"{MIN_COMMON_DAYS} shared trading days across the selected stocks.")
    split = int(len(prices) * FORMATION_SPLIT)
    if len(prices) - split < MIN_TEST_DAYS:
        raise ValueError(
            "Insufficient out-of-sample history — check the date coverage of "
            "the stock_data files.")
    return prices.iloc[:split], prices.iloc[split:]


def build_pair_payload(stock_a: str, stock_b: str, params: dict = None) -> dict:
    """Backtest one user-selected pair end to end (coint test, hedge ratio,
    z-score rules, out-of-sample returns).

    Unlike the scan, the pair is traded regardless of the p-value — the
    payload flags whether it passes the cointegration threshold so the page
    can warn about a possibly spurious relationship.
    """
    _require_statsmodels()
    p = _merged_params(params)

    df = _load_all()
    key_a = resolve_ticker(str(stock_a).upper().strip())
    key_b = resolve_ticker(str(stock_b).upper().strip())
    for raw, key in ((stock_a, key_a), (stock_b, key_b)):
        if key not in df.index:
            raise ValueError(f"Ticker '{raw}' not found in Nifty 500 data.")
    if key_a == key_b:
        raise ValueError("Pick two different stocks for the pair.")

    cache_key = ("pair", key_a, key_b, tuple(sorted(p.items())))
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    prices = _price_matrix([key_a, key_b]).dropna(axis=0, how="any")
    train, test = _train_test_split(prices)

    meta = _coint_test(train, key_a, key_b)
    if meta is None:
        raise ValueError(
            f"Not enough overlapping history to test {key_a} / {key_b} for "
            "cointegration.")

    backtest = _backtest_pair(meta, train, test, p)
    if backtest is None:
        raise ValueError(
            f"Could not backtest {key_a} / {key_b} — the hedge ratio is "
            "unstable or the test window is too short.")

    sector = str(df.loc[key_a].get("sector") or "")
    same_sector = str(df.loc[key_b].get("sector") or "") == sector
    scope = sector if sector and same_sector else "cross-sector pair"

    payload = _assemble_payload(
        key_a, df, scope, "pair", prices, train, test, [meta], [backtest], p)
    _cache_put(cache_key, payload)
    return payload


def build_stat_arb_payload(ticker: str, params: dict = None) -> dict:
    """Auto-discover cointegrated pairs around one ticker's sector.

    Raises ValueError when the ticker or the available history is unusable.
    """
    _require_statsmodels()
    p = _merged_params(params)

    df = _load_all()
    key = resolve_ticker(str(ticker).upper().strip())
    if key not in df.index:
        raise ValueError(f"Ticker '{ticker}' not found in Nifty 500 data.")

    cache_key = ("scan", key, tuple(sorted(p.items())))
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    candidates, scope = _candidate_tickers(key, df)
    prices = _price_matrix(candidates).dropna(axis=0, how="any")
    train, test = _train_test_split(prices)

    pairs = _screen_pairs(train, p["min_corr"], p["max_coint_p"])
    results = []
    for pair in pairs[:p["top_pairs"]]:
        backtest = _backtest_pair(pair, train, test, p)
        if backtest is not None:
            results.append(backtest)

    if not results:
        raise ValueError(
            "No cointegrated pairs passed the filters for this universe. Try a "
            "lower correlation threshold or a wider p-value cutoff, or pick a "
            "pair manually on the Stat-Arb Lab page.")

    payload = _assemble_payload(
        key, df, scope, "scan", prices, train, test, pairs, results, p)
    _cache_put(cache_key, payload)
    return payload
