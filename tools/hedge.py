"""Hedge analysis & sector-wise hedge compatibility engine for the Quant page.

Supports two complementary quantitative hedging perspectives:
1. Downside / Diversification Hedge (Long A + Long B): finds stocks (often
   across uncorrelated or defensive sectors) whose returns have low or negative
   correlation—especially on A's down days—minimizing portfolio variance and
   drawdown depth via Minimum-Variance Portfolio (MVP) weights.
2. Long/Short Beta-Neutral Hedge (Long A + Short beta*B): finds closely moving
   or cointegrated peers that maximize R^2 and residual volatility reduction via
   OLS hedge ratios.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .base import _load_all, resolve_ticker, safe_float
from .db import load_all_close_matrix
from .quant import _json_safe

try:
    from statsmodels.api import OLS, add_constant
    from statsmodels.tsa.stattools import coint
    _STATS_OK = True
except Exception:  # pragma: no cover
    _STATS_OK = False

TRADING_DAYS = 252
MIN_COMMON_DAYS = 60
MIN_MATRIX_OBS = 120
ROLLING_WINDOW = 60

_MATRIX_LOCK = threading.Lock()
_MATRIX_CACHE: Dict[str, Any] = {"stamp": 0.0, "closes": None}
_MATRIX_TTL_SECONDS = 900


def reset_hedge_cache() -> None:
    """Drop cached universe close matrix (called on /api/reload)."""
    with _MATRIX_LOCK:
        _MATRIX_CACHE["stamp"] = 0.0
        _MATRIX_CACHE["closes"] = None


def _get_universe_closes() -> pd.DataFrame:
    """Return cached trailing daily Close matrix for all PostgreSQL tickers."""
    with _MATRIX_LOCK:
        now = time.time()
        cached = _MATRIX_CACHE.get("closes")
        if cached is not None and (now - _MATRIX_CACHE["stamp"]) < _MATRIX_TTL_SECONDS:
            return cached
        closes = load_all_close_matrix(min_observations=MIN_MATRIX_OBS)
        _MATRIX_CACHE["closes"] = closes
        _MATRIX_CACHE["stamp"] = now
        return closes


def _series_metrics(rets: pd.Series, prices: Optional[pd.Series] = None) -> Dict[str, float]:
    """Compute annualized return, volatility, Sharpe, Sortino, max drawdown, 95% VaR/CVaR."""
    r = rets.dropna()
    n = len(r)
    if n < 20:
        return {
            "ann_return": np.nan,
            "ann_vol": np.nan,
            "sharpe": np.nan,
            "sortino": np.nan,
            "max_dd": np.nan,
            "var_95": np.nan,
            "cvar_95": np.nan,
        }

    mean_ann = float(r.mean() * TRADING_DAYS)
    ann_vol = float(r.std(ddof=1) * np.sqrt(TRADING_DAYS))
    sharpe = (mean_ann / ann_vol) if ann_vol > 0 else np.nan

    down = r[r < 0]
    down_vol = float(down.std(ddof=1) * np.sqrt(TRADING_DAYS)) if len(down) >= 5 else np.nan
    sortino = (mean_ann / down_vol) if np.isfinite(down_vol) and down_vol > 0 else np.nan

    if prices is not None and len(prices) >= 2:
        wealth = prices / prices.iloc[0]
    else:
        wealth = (1.0 + r).cumprod()
    dd_series = wealth / wealth.cummax() - 1.0
    max_dd = float(dd_series.min()) if len(dd_series) else np.nan

    var_95 = float(np.percentile(r.to_numpy(), 5))
    tail = r[r <= var_95]
    cvar_95 = float(tail.mean()) if len(tail) else var_95

    return {
        "ann_return": mean_ann,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_dd": max_dd,
        "var_95": var_95,
        "cvar_95": cvar_95,
    }


def _mvp_weights(var_a: float, var_b: float, cov_ab: float) -> tuple[float, float]:
    """Long-only Minimum-Variance Portfolio weights (w_a, w_b) summing to 1."""
    denom = var_a + var_b - 2.0 * cov_ab
    if denom <= 1e-16:
        return 0.5, 0.5
    w_b = float(np.clip((var_a - cov_ab) / denom, 0.0, 1.0))
    return 1.0 - w_b, w_b


def _compute_pair_scores(
    corr: float,
    corr_60d: float,
    down_corr: float,
    beta_ret: float,
    eq_vol_red_pct: float,
    ls_vol_red_pct: float,
) -> tuple[float, float]:
    """Compute (diversification_score, pair_hedge_score) each on 0..100."""
    # Diversification hedge favors low/negative overall & down-day correlation + 50/50 risk reduction
    c_term = np.clip((1.0 - corr) / 2.0, 0.0, 1.0)
    d_term = np.clip((1.0 - (down_corr if np.isfinite(down_corr) else corr)) / 2.0, 0.0, 1.0)
    eq_term = np.clip(eq_vol_red_pct / 35.0, 0.0, 1.0)
    div_score = 100.0 * (0.40 * c_term + 0.35 * d_term + 0.25 * eq_term)

    # Long/short pair hedge favors strong positive correlation, consistency, sensible beta, high L/S vol drop
    if corr <= 0.05 or beta_ret <= 0.05:
        pair_score = 0.0
    else:
        pos_c = np.clip(corr, 0.0, 1.0)
        ls_term = np.clip(ls_vol_red_pct / 50.0, 0.0, 1.0)
        stab = 1.0 - np.clip(abs(corr - (corr_60d if np.isfinite(corr_60d) else corr)), 0.0, 1.0)
        beta_pen = 1.0 if 0.2 <= beta_ret <= 2.5 else 0.75
        pair_score = 100.0 * beta_pen * (0.45 * pos_c + 0.35 * ls_term + 0.20 * stab)

    return round(float(div_score), 1), round(float(pair_score), 1)


def find_sector_compatible_hedges(
    ticker: str,
    sector: str = "ALL",
    mode: str = "all",
    limit: int = 80,
) -> Dict[str, Any]:
    """Scan all Nifty 500 stocks and rank sector-wise hedge compatibility vs ``ticker``."""
    df = _load_all()
    key = resolve_ticker(str(ticker).upper().strip())
    if key not in df.index:
        raise ValueError(f"Ticker '{ticker}' not found in Nifty 500 data.")

    closes = _get_universe_closes()
    if closes.empty or key not in closes.columns:
        raise ValueError(f"Insufficient PostgreSQL price history for '{key}'.")

    rets = closes.pct_change(fill_method=None)
    ra_full = rets[key].dropna()
    if len(ra_full) < MIN_COMMON_DAYS:
        raise ValueError(f"Need at least {MIN_COMMON_DAYS} return observations for '{key}'.")

    common_dates = ra_full.index
    sub_rets = rets.loc[common_dates]
    valid_counts = sub_rets.notna().sum(axis=0)
    peer_tickers = [t for t in valid_counts[valid_counts >= MIN_COMMON_DAYS].index if t != key and t in df.index]

    # Vectorized metrics where dates align; exact pairwise slicing for precision
    target_sector = str(df.loc[key].get("sector") or "Unknown")
    target_name = str(df.loc[key].get("shortName") or df.loc[key].get("longName") or key)
    ra_arr = ra_full.to_numpy(dtype=float)
    std_a_full = float(np.std(ra_arr, ddof=1))
    ann_vol_a = std_a_full * np.sqrt(TRADING_DAYS)

    all_rows: List[Dict[str, Any]] = []
    mode_norm = (mode or "all").strip().lower()
    if mode_norm not in ("all", "diversification", "pair"):
        mode_norm = "all"

    for peer in peer_tickers:
        pair = sub_rets[[key, peer]].dropna()
        n_obs = len(pair)
        if n_obs < MIN_COMMON_DAYS:
            continue

        a = pair[key].to_numpy(dtype=float)
        b = pair[peer].to_numpy(dtype=float)

        std_a = float(np.std(a, ddof=1))
        std_b = float(np.std(b, ddof=1))
        if std_a <= 1e-12 or std_b <= 1e-12:
            continue

        cov_ab = float(np.cov(a, b, ddof=1)[0, 1])
        var_a = std_a * std_a
        var_b = std_b * std_b
        corr = float(cov_ab / (std_a * std_b))
        beta_ret = float(cov_ab / var_b)

        # Recent 60D correlation
        if n_obs >= 60:
            a60, b60 = a[-60:], b[-60:]
            s60a, s60b = float(np.std(a60, ddof=1)), float(np.std(b60, ddof=1))
            corr_60d = float(np.cov(a60, b60, ddof=1)[0, 1] / (s60a * s60b)) if (s60a > 1e-12 and s60b > 1e-12) else corr
        else:
            corr_60d = corr

        # Downside stress correlation (only days where A drops)
        down_mask = a < 0.0
        if int(np.sum(down_mask)) >= 15:
            ad, bd = a[down_mask], b[down_mask]
            sd_a, sd_b = float(np.std(ad, ddof=1)), float(np.std(bd, ddof=1))
            down_corr = float(np.cov(ad, bd, ddof=1)[0, 1] / (sd_a * sd_b)) if (sd_a > 1e-12 and sd_b > 1e-12) else corr
        else:
            down_corr = corr

        # Minimum-variance & equal-weight long-only blend risk reduction vs holding 100% A
        w_a, w_b = _mvp_weights(var_a, var_b, cov_ab)
        mvp_var = (w_a ** 2) * var_a + (w_b ** 2) * var_b + 2.0 * w_a * w_b * cov_ab
        mvp_vol = float(np.sqrt(max(mvp_var, 0.0)))
        mvp_vol_red_pct = (1.0 - mvp_vol / std_a) * 100.0
        eq_var = 0.25 * (var_a + var_b + 2.0 * cov_ab)
        eq_vol = float(np.sqrt(max(eq_var, 0.0)))
        eq_vol_red_pct = (1.0 - eq_vol / std_a) * 100.0

        # Long/short beta-hedged residual risk reduction: r_A - beta * r_B
        ls_rets = a - beta_ret * b
        ls_vol = float(np.std(ls_rets, ddof=1))
        ls_vol_red_pct = (1.0 - ls_vol / std_a) * 100.0 if beta_ret > 0 else 0.0

        div_score, pair_score = _compute_pair_scores(
            corr=corr,
            corr_60d=corr_60d,
            down_corr=down_corr,
            beta_ret=beta_ret,
            eq_vol_red_pct=eq_vol_red_pct,
            ls_vol_red_pct=ls_vol_red_pct,
        )

        if mode_norm == "diversification":
            score = div_score
            best_type = "Diversification"
        elif mode_norm == "pair":
            score = pair_score
            best_type = "L/S Beta Hedge"
        else:
            if div_score >= pair_score:
                score = div_score
                best_type = "Diversification"
            else:
                score = pair_score
                best_type = "L/S Beta Hedge"

        meta = df.loc[peer]
        sec = str(meta.get("sector") or "Unknown")
        ann_ret_b = float(np.mean(b) * TRADING_DAYS)
        ann_vol_b = std_b * np.sqrt(TRADING_DAYS)

        all_rows.append({
            "ticker": peer,
            "name": str(meta.get("shortName") or meta.get("longName") or peer),
            "sector": sec,
            "industry": str(meta.get("industry") or ""),
            "same_sector": sec == target_sector,
            "price": safe_float(closes[peer].dropna().iloc[-1]) if peer in closes.columns else safe_float(meta.get("currentPrice")),
            "compatibility_score": score,
            "diversification_score": div_score,
            "pair_hedge_score": pair_score,
            "best_hedge_type": best_type,
            "corr": round(corr, 3),
            "corr_60d": round(corr_60d, 3),
            "downside_corr": round(down_corr, 3),
            "beta": round(beta_ret, 3),
            "r_squared": round((corr ** 2) * 100.0, 1),
            "mvp_weight_a": round(w_a * 100.0, 1),
            "mvp_weight_b": round(w_b * 100.0, 1),
            "mvp_vol_reduction_pct": round(mvp_vol_red_pct, 1),
            "ls_vol_reduction_pct": round(max(0.0, ls_vol_red_pct), 1),
            "ann_return_pct": round(ann_ret_b * 100.0, 1),
            "ann_vol_pct": round(ann_vol_b * 100.0, 1),
            "common_days": int(n_obs),
        })

    # Sector-wise summary across ALL sectors
    by_sector: Dict[str, List[Dict[str, Any]]] = {}
    for item in all_rows:
        by_sector.setdefault(item["sector"], []).append(item)

    sector_summary: List[Dict[str, Any]] = []
    for sec_name, sec_items in by_sector.items():
        sec_items.sort(key=lambda x: x["compatibility_score"], reverse=True)
        top = sec_items[0]
        corrs = [x["corr"] for x in sec_items]
        scores = [x["compatibility_score"] for x in sec_items]
        sector_summary.append({
            "sector": sec_name,
            "is_same_sector": sec_name == target_sector,
            "stock_count": len(sec_items),
            "avg_corr": round(float(np.mean(corrs)), 3),
            "avg_score": round(float(np.mean(scores)), 1),
            "best_score": top["compatibility_score"],
            "best_ticker": top["ticker"],
            "best_name": top["name"],
            "best_type": top["best_hedge_type"],
            "best_corr": top["corr"],
            "best_downside_corr": top["downside_corr"],
            "best_beta": top["beta"],
            "best_mvp_vol_red_pct": top["mvp_vol_reduction_pct"],
            "best_ls_vol_red_pct": top["ls_vol_reduction_pct"],
            "top_tickers": [
                {
                    "ticker": x["ticker"],
                    "name": x["name"],
                    "score": x["compatibility_score"],
                    "corr": x["corr"],
                    "best_type": x["best_hedge_type"],
                }
                for x in sec_items[:3]
            ],
        })

    sector_summary.sort(key=lambda s: s["best_score"], reverse=True)

    sec_filter = (sector or "ALL").strip()
    if sec_filter and sec_filter.upper() != "ALL":
        filtered = [x for x in all_rows if x["sector"].lower() == sec_filter.lower()]
    else:
        filtered = list(all_rows)

    filtered.sort(key=lambda x: x["compatibility_score"], reverse=True)

    # Full ticker index (sorted alphabetically) for selector dropdowns
    ticker_options = [
        {
            "ticker": r["ticker"],
            "name": r["name"],
            "sector": r["sector"],
        }
        for r in sorted(all_rows, key=lambda x: x["ticker"])
    ]

    return _json_safe({
        "ticker": key,
        "name": target_name,
        "sector": target_sector,
        "ann_vol_pct": round(ann_vol_a * 100.0, 1),
        "mode": mode_norm,
        "sector_filter": sec_filter or "ALL",
        "universe_evaluated": len(all_rows),
        "sectors": [s["sector"] for s in sector_summary],
        "sector_summary": sector_summary,
        "candidates": filtered[: max(1, min(int(limit), 200))],
        "ticker_options": ticker_options,
    })


def analyze_hedge_pair(ticker_a: str, ticker_b: Optional[str] = None) -> Dict[str, Any]:
    """Perform comprehensive head-to-head hedge analysis between Quant stock A and stock B."""
    df = _load_all()
    key_a = resolve_ticker(str(ticker_a).upper().strip())
    if key_a not in df.index:
        raise ValueError(f"Ticker '{ticker_a}' not found in Nifty 500 data.")

    if not ticker_b or not str(ticker_b).strip():
        scan = find_sector_compatible_hedges(key_a, sector="ALL", mode="all", limit=5)
        if not scan["candidates"]:
            raise ValueError(f"No compatible hedge candidates found for '{key_a}'.")
        key_b = scan["candidates"][0]["ticker"]
    else:
        key_b = resolve_ticker(str(ticker_b).upper().strip())
        if key_b not in df.index:
            raise ValueError(f"Comparison ticker '{ticker_b}' not found in Nifty 500 data.")

    if key_a == key_b:
        raise ValueError("Select a different comparison stock to run hedge analysis.")

    closes = _get_universe_closes()
    if key_a not in closes.columns or key_b not in closes.columns:
        raise ValueError(f"Missing sufficient PostgreSQL price history for {key_a} or {key_b}.")

    pair_px = closes[[key_a, key_b]].dropna(how="any")
    if len(pair_px) < MIN_COMMON_DAYS + 1:
        raise ValueError(f"Need at least {MIN_COMMON_DAYS} overlapping trading days between {key_a} and {key_b}.")

    rets = pair_px.pct_change(fill_method=None).dropna()
    ra = rets[key_a]
    rb = rets[key_b]
    a = ra.to_numpy(dtype=float)
    b = rb.to_numpy(dtype=float)

    std_a = float(np.std(a, ddof=1))
    std_b = float(np.std(b, ddof=1))
    cov_ab = float(np.cov(a, b, ddof=1)[0, 1])
    var_a = std_a * std_a
    var_b = std_b * std_b

    corr_full = float(cov_ab / (std_a * std_b)) if (std_a > 0 and std_b > 0) else 0.0
    corr_60d = float(ra.iloc[-60:].corr(rb.iloc[-60:])) if len(ra) >= 60 else corr_full
    corr_20d = float(ra.iloc[-20:].corr(rb.iloc[-20:])) if len(ra) >= 20 else corr_full

    down_mask = a < 0.0
    up_mask = a > 0.0
    down_corr = float(np.corrcoef(a[down_mask], b[down_mask])[0, 1]) if int(np.sum(down_mask)) >= 15 and np.std(b[down_mask]) > 1e-12 else np.nan
    up_corr = float(np.corrcoef(a[up_mask], b[up_mask])[0, 1]) if int(np.sum(up_mask)) >= 15 and np.std(b[up_mask]) > 1e-12 else np.nan

    # Return OLS: r_A = alpha + beta * r_B
    beta_ret = float(cov_ab / var_b) if var_b > 1e-12 else 0.0
    alpha_ret_daily = float(np.mean(a) - beta_ret * np.mean(b))
    alpha_ret_ann = alpha_ret_daily * TRADING_DAYS
    r_squared = (corr_full ** 2) * 100.0

    # Log-price cointegration & Z-score
    log_a = np.log(pair_px[key_a].to_numpy(dtype=float))
    log_b = np.log(pair_px[key_b].to_numpy(dtype=float))
    log_alpha = log_beta = coint_stat = coint_pvalue = current_z = half_life = np.nan
    spread_z_series = pd.Series(np.nan, index=pair_px.index)

    if _STATS_OK and len(pair_px) >= 80:
        try:
            fit = OLS(log_a, add_constant(log_b)).fit()
            log_alpha = float(fit.params[0])
            log_beta = float(fit.params[1])
            spread = pd.Series(log_a - log_alpha - log_beta * log_b, index=pair_px.index)
            sp_mean = float(spread.mean())
            sp_std = float(spread.std(ddof=1))
            if sp_std > 1e-12:
                spread_z_series = (spread - sp_mean) / sp_std
                current_z = float(spread_z_series.iloc[-1])

            coint_stat, coint_pvalue, _ = coint(log_a, log_b, trend="c", autolag="aic")
            coint_stat = float(coint_stat)
            coint_pvalue = float(coint_pvalue)

            # AR(1) half-life
            ds = spread.diff().dropna()
            lag = spread.shift(1).dropna().loc[ds.index]
            if len(lag) >= 30 and float(lag.std()) > 1e-12:
                ar_fit = OLS(ds.to_numpy(), add_constant(lag.to_numpy())).fit()
                phi = float(ar_fit.params[1])
                if phi < 0:
                    half_life = float(-np.log(2.0) / phi)
        except Exception:
            pass

    # Hedged portfolios
    w_a, w_b = _mvp_weights(var_a, var_b, cov_ab)
    r_mvp = w_a * ra + w_b * rb
    r_eq = 0.5 * ra + 0.5 * rb

    # Beta-neutral Long A + Short beta*B (normalized by 1 + |beta| gross capital or 1x A notional)
    # Using unlevered capital normalization (1 + |beta|) keeps return & vol scale realistic;
    # we also report exact 1:beta unscaled spread vol reduction vs standalone A.
    hedge_ratio_abs = abs(beta_ret)
    r_ls_raw = ra - beta_ret * rb
    capital_scale = 1.0 + hedge_ratio_abs if hedge_ratio_abs > 0 else 1.0
    r_ls_capital = r_ls_raw / capital_scale

    m_a = _series_metrics(ra, pair_px[key_a].loc[ra.index])
    m_b = _series_metrics(rb, pair_px[key_b].loc[rb.index])
    m_mvp = _series_metrics(r_mvp)
    m_eq = _series_metrics(r_eq)
    m_ls_raw = _series_metrics(r_ls_raw)
    m_ls_cap = _series_metrics(r_ls_capital)

    mvp_vol_red = (1.0 - m_mvp["ann_vol"] / m_a["ann_vol"]) * 100.0 if m_a["ann_vol"] > 0 else 0.0
    eq_vol_red = (1.0 - m_eq["ann_vol"] / m_a["ann_vol"]) * 100.0 if m_a["ann_vol"] > 0 else 0.0
    ls_vol_red = (1.0 - m_ls_raw["ann_vol"] / m_a["ann_vol"]) * 100.0 if (m_a["ann_vol"] > 0 and beta_ret > 0) else 0.0
    mvp_dd_red = ((abs(m_a["max_dd"]) - abs(m_mvp["max_dd"])) / abs(m_a["max_dd"]) * 100.0) if (np.isfinite(m_a["max_dd"]) and abs(m_a["max_dd"]) > 1e-9) else 0.0

    div_score, pair_score = _compute_pair_scores(
        corr=corr_full,
        corr_60d=corr_60d,
        down_corr=down_corr,
        beta_ret=beta_ret,
        eq_vol_red_pct=eq_vol_red,
        ls_vol_red_pct=ls_vol_red,
    )

    # Recommendation & sizing for Rs 1,00,000 base exposure in Stock A
    price_a = float(pair_px[key_a].iloc[-1])
    price_b = float(pair_px[key_b].iloc[-1])
    base_notional = 100000.0
    shares_a_base = base_notional / price_a if price_a > 0 else 0.0
    short_notional_b = base_notional * beta_ret
    shares_b_ls = abs(short_notional_b) / price_b if price_b > 0 else 0.0

    mvp_notional_a = base_notional * w_a
    mvp_notional_b = base_notional * w_b
    mvp_shares_a = mvp_notional_a / price_a if price_a > 0 else 0.0
    mvp_shares_b = mvp_notional_b / price_b if price_b > 0 else 0.0

    meta_a = df.loc[key_a]
    meta_b = df.loc[key_b]
    sec_a = str(meta_a.get("sector") or "")
    sec_b = str(meta_b.get("sector") or "")
    name_a = str(meta_a.get("shortName") or meta_a.get("longName") or key_a)
    name_b = str(meta_b.get("shortName") or meta_b.get("longName") or key_b)

    if np.isfinite(coint_pvalue) and coint_pvalue < 0.05 and corr_full >= 0.45:
        verdict = "Strong Cointegrated Pair Hedge (Long/Short)"
        verdict_tone = "good"
        verdict_detail = (
            f"{key_a} and {key_b} pass Engle-Granger cointegration (p = {coint_pvalue:.4f}, "
            f"corr = {corr_full:+.2f}). Shorting {beta_ret:.2f}x notional of {key_b} against {key_a} "
            f"reduces standalone volatility by {ls_vol_red:.1f}%."
        )
    elif pair_score >= div_score and corr_full >= 0.45:
        verdict = "Beta-Neutral Pair Hedge (Long/Short)"
        verdict_tone = "good" if ls_vol_red >= 15 else "warn"
        verdict_detail = (
            f"Positive co-movement (corr = {corr_full:+.2f}, R^2 = {r_squared:.1f}%). "
            f"Hedging {key_a} with short {beta_ret:.2f}x {key_b} offsets {ls_vol_red:.1f}% of daily return volatility"
            + (f", though cointegration p = {coint_pvalue:.3f} (> 0.05)." if np.isfinite(coint_pvalue) else ".")
        )
    elif div_score >= 55 or mvp_vol_red >= 20:
        verdict = "Strong Diversification / Downside Hedge (Long + Long)"
        verdict_tone = "good"
        verdict_detail = (
            f"Low/offsetting correlation (corr = {corr_full:+.2f}"
            + (f", down-day corr = {down_corr:+.2f}" if np.isfinite(down_corr) else "")
            + f"). Holding {w_a*100:.0f}% {key_a} + {w_b*100:.0f}% {key_b} cuts portfolio volatility by {mvp_vol_red:.1f}% "
            f"and improves max drawdown by {mvp_dd_red:.1f}%."
        )
    else:
        verdict = "Moderate Diversification Hedge" if mvp_vol_red >= 10 else "Weak Hedge Compatibility"
        verdict_tone = "flat" if mvp_vol_red >= 10 else "warn"
        verdict_detail = (
            f"Correlation is {corr_full:+.2f} with {mvp_vol_red:.1f}% minimum-variance vol reduction "
            f"and {max(0.0, ls_vol_red):.1f}% L/S residual risk reduction."
        )

    # Chart curves aligned on rets.index
    idx = rets.index
    eq_a = 100.0 * (1.0 + ra).cumprod()
    eq_b = 100.0 * (1.0 + rb).cumprod()
    eq_mvp = 100.0 * (1.0 + r_mvp).cumprod()
    eq_ls = 100.0 * (1.0 + r_ls_raw).cumprod()

    dd_a = (eq_a / eq_a.cummax() - 1.0) * 100.0
    dd_b = (eq_b / eq_b.cummax() - 1.0) * 100.0
    dd_mvp = (eq_mvp / eq_mvp.cummax() - 1.0) * 100.0
    dd_ls = (eq_ls / eq_ls.cummax() - 1.0) * 100.0

    roll_corr = ra.rolling(ROLLING_WINDOW).corr(rb)
    z_aligned = spread_z_series.reindex(idx)

    dates_str = [d.strftime("%Y-%m-%d") for d in idx]

    def _fmt_metrics(label: str, sub: str, m: Dict[str, float]) -> Dict[str, Any]:
        return {
            "label": label,
            "sub": sub,
            "ann_return_pct": round(m["ann_return"] * 100.0, 2) if np.isfinite(m["ann_return"]) else None,
            "ann_vol_pct": round(m["ann_vol"] * 100.0, 2) if np.isfinite(m["ann_vol"]) else None,
            "sharpe": round(m["sharpe"], 2) if np.isfinite(m["sharpe"]) else None,
            "sortino": round(m["sortino"], 2) if np.isfinite(m["sortino"]) else None,
            "max_dd_pct": round(m["max_dd"] * 100.0, 2) if np.isfinite(m["max_dd"]) else None,
            "var_95_pct": round(m["var_95"] * 100.0, 2) if np.isfinite(m["var_95"]) else None,
        }

    return _json_safe({
        "stock_a": {
            "ticker": key_a,
            "name": name_a,
            "sector": sec_a,
            "industry": str(meta_a.get("industry") or ""),
            "price": round(price_a, 2),
            **m_a,
        },
        "stock_b": {
            "ticker": key_b,
            "name": name_b,
            "sector": sec_b,
            "industry": str(meta_b.get("industry") or ""),
            "price": round(price_b, 2),
            **m_b,
        },
        "same_sector": sec_a == sec_b and bool(sec_a),
        "common_days": int(len(rets)),
        "date_range": [dates_str[0], dates_str[-1]],
        "metrics": {
            "corr_full": round(corr_full, 3),
            "corr_60d": round(corr_60d, 3),
            "corr_20d": round(corr_20d, 3),
            "downside_corr": round(down_corr, 3) if np.isfinite(down_corr) else None,
            "upside_corr": round(up_corr, 3) if np.isfinite(up_corr) else None,
            "beta_ret": round(beta_ret, 3),
            "alpha_ret_ann_pct": round(alpha_ret_ann * 100.0, 2),
            "r_squared_pct": round(r_squared, 1),
            "log_beta": round(log_beta, 3) if np.isfinite(log_beta) else None,
            "coint_stat": round(coint_stat, 3) if np.isfinite(coint_stat) else None,
            "coint_pvalue": round(coint_pvalue, 4) if np.isfinite(coint_pvalue) else None,
            "is_cointegrated": bool(np.isfinite(coint_pvalue) and coint_pvalue < 0.05),
            "current_zscore": round(current_z, 2) if np.isfinite(current_z) else None,
            "half_life_days": round(half_life, 1) if np.isfinite(half_life) and half_life > 0 else None,
            "mvp_weight_a_pct": round(w_a * 100.0, 1),
            "mvp_weight_b_pct": round(w_b * 100.0, 1),
            "mvp_vol_reduction_pct": round(mvp_vol_red, 1),
            "mvp_dd_reduction_pct": round(mvp_dd_red, 1),
            "ls_vol_reduction_pct": round(ls_vol_red, 1),
            "diversification_score": div_score,
            "pair_hedge_score": pair_score,
        },
        "sizing": {
            "base_notional": base_notional,
            "ls_shares_a": round(shares_a_base, 2),
            "ls_shares_b": round(shares_b_ls, 2),
            "ls_notional_b": round(short_notional_b, 0),
            "ls_direction_b": "SHORT" if beta_ret >= 0 else "LONG",
            "mvp_notional_a": round(mvp_notional_a, 0),
            "mvp_notional_b": round(mvp_notional_b, 0),
            "mvp_shares_a": round(mvp_shares_a, 2),
            "mvp_shares_b": round(mvp_shares_b, 2),
        },
        "verdict": {
            "title": verdict,
            "tone": verdict_tone,
            "detail": verdict_detail,
        },
        "comparison_table": [
            _fmt_metrics(f"Standalone {key_a}", sec_a, m_a),
            _fmt_metrics(f"Standalone {key_b}", sec_b, m_b),
            _fmt_metrics(f"Min-Variance Blend ({w_a*100:.0f}%/{w_b*100:.0f}%)", "Long + Long Diversification", m_mvp),
            _fmt_metrics(f"Equal-Weight Blend (50%/50%)", "Long + Long Baseline", m_eq),
            _fmt_metrics(f"Beta-Neutral Spread ({key_a} - {beta_ret:.2f}*{key_b})", "Long/Short Hedge (1x A)", m_ls_raw),
            _fmt_metrics("Beta-Neutral (Capital Scaled)", f"Scaled by 1 + |beta| = {capital_scale:.2f}x", m_ls_cap),
        ],
        "charts": {
            "dates": dates_str,
            "norm_a": [round(float(v), 2) for v in eq_a.to_numpy()],
            "norm_b": [round(float(v), 2) for v in eq_b.to_numpy()],
            "norm_mvp": [round(float(v), 2) for v in eq_mvp.to_numpy()],
            "norm_ls": [round(float(v), 2) for v in eq_ls.to_numpy()],
            "dd_a": [round(float(v), 2) for v in dd_a.to_numpy()],
            "dd_b": [round(float(v), 2) for v in dd_b.to_numpy()],
            "dd_mvp": [round(float(v), 2) for v in dd_mvp.to_numpy()],
            "dd_ls": [round(float(v), 2) for v in dd_ls.to_numpy()],
            "rolling_corr_60d": [safe_float(v) for v in roll_corr.to_numpy()],
            "spread_zscore": [safe_float(v) for v in z_aligned.to_numpy()],
        },
    })
