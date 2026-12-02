"""Market Pulse, Visual Screener, and Multi-Stock Comparison helpers.

Powers the landing dashboard (/api/market/pulse), interactive visual screener
(/api/screener), and side-by-side stock comparison (/api/compare), reusing the
cached enriched snapshot and multi-factor scoring from tools.base / composite.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .base import (
    _load_all,
    _read_history_tail,
    format_inr,
    get_enriched_universe,
    get_row,
    get_stock_snapshot,
    resolve_ticker,
    safe_float,
)
from .composite import compute_universe_scores

_screener_frame_cache: pd.DataFrame | None = None

PRESETS = [
    {
        "id": "all",
        "label": "All Nifty 500",
        "description": "Full Nifty 500 universe with fundamentals, technicals & factor grades",
    },
    {
        "id": "top_composite",
        "label": "Factor Leaders (A / A+)",
        "description": "Composite score >= 70 across Value, Quality, Growth, Momentum & Volume",
    },
    {
        "id": "garp",
        "label": "GARP Compounders",
        "description": "0 < PEG <= 1.2, Earnings Growth > 12%, Revenue Growth > 8%",
    },
    {
        "id": "quality",
        "label": "High Quality",
        "description": "ROE > 15%, Net Profit Margin > 10%, ROA > 7%",
    },
    {
        "id": "stage2",
        "label": "Stage 2 Uptrend",
        "description": "Close > EMA 20 > SMA 50 > SMA 200 with positive 20-bar slope",
    },
    {
        "id": "breakout",
        "label": "Breakout Watch",
        "description": "Close >= 20-day Donchian High and Bollinger %B > 1.0",
    },
    {
        "id": "accumulation",
        "label": "Volume Accumulation",
        "description": "RVOL >= 1.8x, CMF(20) > 0.08, and Close > VWAP",
    },
    {
        "id": "oversold",
        "label": "Oversold Quality",
        "description": "RSI(14) < 35 with ROE > 12% — potential pullback entries",
    },
    {
        "id": "conviction",
        "label": "Analyst Conviction Buys",
        "description": "Rating <= 2.2, >= 3 analysts, and >= 15% consensus target upside",
    },
    {
        "id": "dividend",
        "label": "Safe Dividend",
        "description": "Dividend Yield > 1%, 0 < Payout <= 65%, and positive Free Cash Flow",
    },
    {
        "id": "solvent",
        "label": "Fortress Balance Sheet",
        "description": "Current Ratio >= 1.5, D/E < 0.5x, Operating CF > 0, Net Cash > 0",
    },
]


def reset_market_cache() -> None:
    """Drop the derived screener DataFrame cache (called on /api/reload)."""
    global _screener_frame_cache
    _screener_frame_cache = None


def _num_col(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce")
    return pd.Series(np.nan, index=df.index)


def _get_screener_frame() -> pd.DataFrame:
    """Build and cache a normalized, flat DataFrame for fast filtering & sorting."""
    global _screener_frame_cache
    if _screener_frame_cache is not None:
        return _screener_frame_cache

    raw = get_enriched_universe().copy()
    if "Ticker" not in raw.columns:
        raw["Ticker"] = raw.index.astype(str)
    raw = raw.drop_duplicates(subset=["Ticker"]).copy()

    scores = compute_universe_scores()
    # scores is indexed by Ticker
    raw = raw.set_index("Ticker", drop=False)
    for col in ["composite_score", "composite_grade", "Value", "Quality", "Growth", "Momentum", "Volume"]:
        if col in scores.columns:
            raw[col] = scores[col].reindex(raw.index)

    close = _num_col(raw, "Close")
    cur_price = _num_col(raw, "currentPrice")
    price = close.where(close.notna(), cur_price)

    ret_1d = _num_col(raw, "RETURN_1D") * 100.0
    rm_chg = _num_col(raw, "regularMarketChangePercent")
    day_chg_pct = ret_1d.where(ret_1d.notna(), rm_chg)

    pe = _num_col(raw, "trailingPE")
    eps = _num_col(raw, "trailingEps")
    pe = pe.where(pe.notna(), (price / eps).where((eps > 0) & price.notna()))

    roe_pct = _num_col(raw, "returnOnEquity") * 100.0
    roa_pct = _num_col(raw, "returnOnAssets") * 100.0
    pm_pct = _num_col(raw, "profitMargins") * 100.0
    eg = _num_col(raw, "earningsGrowth")
    rg = _num_col(raw, "revenueGrowth")
    eg_pct = eg * 100.0
    rg_pct = rg * 100.0

    peg = (pe / eg_pct).where((pe > 0) & (eg > 0))
    mcap = _num_col(raw, "marketCap")
    mcap_cr = mcap / 1e7
    div_yield = _num_col(raw, "dividendYield")
    payout = _num_col(raw, "payoutRatio")
    fcf = _num_col(raw, "freeCashflow")
    ocf = _num_col(raw, "operatingCashflow")
    total_debt = _num_col(raw, "totalDebt")
    total_cash = _num_col(raw, "totalCash")
    de_ratio = _num_col(raw, "debtToEquity") / 100.0
    cur_ratio = _num_col(raw, "currentRatio")

    rsi = _num_col(raw, "RSI_14")
    ema20 = _num_col(raw, "EMA_20")
    sma50 = _num_col(raw, "SMA_50")
    sma200 = _num_col(raw, "SMA_200")
    slope20 = _num_col(raw, "SLOPE_20")
    dcu20 = _num_col(raw, "DCU_20_20")
    bbp = _num_col(raw, "BBP_20_2.0_2.0")
    rvol10 = _num_col(raw, "RVOL_10")
    cmf20 = _num_col(raw, "CMF_20")
    vwap = _num_col(raw, "VWAP")
    ret60_pct = _num_col(raw, "RETURN_60D") * 100.0
    ret252_pct = _num_col(raw, "RETURN_252D") * 100.0
    pos_52w = _num_col(raw, "price_position_52w")

    target_mean = _num_col(raw, "targetMeanPrice")
    rec_mean = _num_col(raw, "recommendationMean")
    n_analysts = _num_col(raw, "numberOfAnalystOpinions").fillna(0)
    upside_pct = ((target_mean - cur_price) / cur_price * 100.0).where((cur_price > 0) & target_mean.notna())

    frame = pd.DataFrame({
        "ticker": raw["Ticker"].astype(str),
        "name": raw["shortName"].fillna(raw["Ticker"]).astype(str).str.strip(),
        "sector": raw["sector"].fillna("Other").astype(str).str.strip(),
        "industry": raw["industry"].fillna("").astype(str).str.strip(),
        "as_of": raw["As_of"].fillna("").astype(str).str.strip() if "As_of" in raw.columns else "",
        "price": price,
        "day_change_pct": day_chg_pct,
        "market_cap": mcap,
        "market_cap_cr": mcap_cr,
        "pe": pe,
        "pb": _num_col(raw, "priceToBook"),
        "peg": peg,
        "roe": roe_pct,
        "roa": roa_pct,
        "profit_margin": pm_pct,
        "earnings_growth": eg_pct,
        "revenue_growth": rg_pct,
        "dividend_yield": div_yield,
        "debt_to_equity": de_ratio,
        "current_ratio": cur_ratio,
        "rsi": rsi,
        "pos_52w": pos_52w,
        "ret_60d": ret60_pct,
        "ret_1y": ret252_pct,
        "upside_pct": upside_pct,
        "rec_mean": rec_mean,
        "n_analysts": n_analysts,
        "composite_score": _num_col(raw, "composite_score"),
        "composite_grade": raw["composite_grade"].fillna("N/A").astype(str),
        "val_pct": _num_col(raw, "Value") * 100.0,
        "qual_pct": _num_col(raw, "Quality") * 100.0,
        "gro_pct": _num_col(raw, "Growth") * 100.0,
        "mom_pct": _num_col(raw, "Momentum") * 100.0,
        "vol_pct": _num_col(raw, "Volume") * 100.0,
        # Precomputed preset boolean flags
        "is_top_composite": _num_col(raw, "composite_score") >= 70.0,
        "is_garp": (peg > 0) & (peg <= 1.2) & (eg > 0.12) & (rg > 0.08),
        "is_quality": (roe_pct > 15.0) & (pm_pct > 10.0) & (roa_pct > 7.0),
        "is_stage2": (price > ema20) & (ema20 > sma50) & (sma50 > sma200) & (slope20 > 0),
        "is_breakout": (price >= dcu20) & (bbp > 1.0),
        "is_accumulation": (rvol10 >= 1.8) & (cmf20 > 0.08) & (price > vwap),
        "is_oversold": (rsi < 35.0) & (roe_pct > 12.0),
        "is_conviction": (rec_mean <= 2.2) & (n_analysts >= 3) & (upside_pct >= 15.0),
        "is_dividend": (div_yield > 1.0) & (payout > 0) & (payout <= 0.65) & (fcf > 0),
        "is_solvent": (cur_ratio >= 1.5) & (de_ratio < 0.5) & (ocf > 0) & (total_cash > total_debt),
    })
    frame.loc[frame["sector"] == "", "sector"] = "Other"
    frame.loc[frame["sector"].str.lower() == "nan", "sector"] = "Other"

    _screener_frame_cache = frame
    return _screener_frame_cache


_PRESET_FLAG = {
    "top_composite": "is_top_composite",
    "garp": "is_garp",
    "quality": "is_quality",
    "stage2": "is_stage2",
    "breakout": "is_breakout",
    "accumulation": "is_accumulation",
    "oversold": "is_oversold",
    "conviction": "is_conviction",
    "dividend": "is_dividend",
    "solvent": "is_solvent",
}


def _clean_float(v: Any, dp: int | None = None) -> float | None:
    f = safe_float(v)
    if not np.isfinite(f):
        return None
    return round(f, dp) if dp is not None else float(f)


def _row_to_dict(r: pd.Series) -> dict[str, Any]:
    mcap = safe_float(r.get("market_cap"))
    return {
        "ticker": r["ticker"],
        "name": r["name"],
        "sector": r["sector"],
        "industry": r["industry"],
        "price": _clean_float(r["price"], 2),
        "day_change_pct": _clean_float(r["day_change_pct"], 2),
        "market_cap": _clean_float(mcap),
        "market_cap_cr": _clean_float(r["market_cap_cr"], 0),
        "market_cap_fmt": format_inr(mcap),
        "pe": _clean_float(r["pe"], 2),
        "pb": _clean_float(r["pb"], 2),
        "peg": _clean_float(r["peg"], 2),
        "roe": _clean_float(r["roe"], 1),
        "profit_margin": _clean_float(r["profit_margin"], 1),
        "earnings_growth": _clean_float(r["earnings_growth"], 1),
        "revenue_growth": _clean_float(r["revenue_growth"], 1),
        "dividend_yield": _clean_float(r["dividend_yield"], 2),
        "debt_to_equity": _clean_float(r["debt_to_equity"], 2),
        "rsi": _clean_float(r["rsi"], 1),
        "pos_52w": _clean_float(r["pos_52w"], 1),
        "ret_60d": _clean_float(r["ret_60d"], 1),
        "ret_1y": _clean_float(r["ret_1y"], 1),
        "upside_pct": _clean_float(r["upside_pct"], 1),
        "composite_score": _clean_float(r["composite_score"], 1),
        "composite_grade": r["composite_grade"],
        "is_stage2": bool(r["is_stage2"]),
        "is_garp": bool(r["is_garp"]),
        "is_quality": bool(r["is_quality"]),
    }


def get_market_pulse() -> dict[str, Any]:
    """Return universe-wide breadth, sector performance, leaders, and preset counts."""
    df = _get_screener_frame()
    chg = df["day_change_pct"].dropna()
    advances = int((chg > 0).sum())
    declines = int((chg < 0).sum())
    unchanged = int((chg == 0).sum())

    pe_pos = df["pe"][df["pe"] > 0]
    median_pe = _clean_float(pe_pos.median(), 1) if len(pe_pos) else None
    median_roe = _clean_float(df["roe"].median(), 1) if df["roe"].notna().any() else None
    median_rsi = _clean_float(df["rsi"].median(), 1) if df["rsi"].notna().any() else None
    stage2_count = int(df["is_stage2"].sum())

    as_of_vals = [v for v in df["as_of"].unique() if v and v.lower() != "nan"]
    as_of = max(as_of_vals) if as_of_vals else ""

    # Sector aggregation
    sectors = []
    for sec, grp in df.groupby("sector"):
        if not sec or sec == "Other":
            continue
        sec_chg = grp["day_change_pct"].dropna()
        sec_pe = grp["pe"][grp["pe"] > 0]
        sectors.append({
            "sector": sec,
            "count": int(len(grp)),
            "advances": int((sec_chg > 0).sum()),
            "declines": int((sec_chg < 0).sum()),
            "avg_change_pct": _clean_float(sec_chg.mean(), 2) if len(sec_chg) else None,
            "median_pe": _clean_float(sec_pe.median(), 1) if len(sec_pe) else None,
            "median_roe": _clean_float(grp["roe"].median(), 1) if grp["roe"].notna().any() else None,
            "avg_composite": _clean_float(grp["composite_score"].mean(), 1) if grp["composite_score"].notna().any() else None,
        })
    sectors.sort(key=lambda s: (s["avg_change_pct"] is None, -(s["avg_change_pct"] or 0)))

    # Leaderboards
    gainers = [
        _row_to_dict(r)
        for _, r in df.dropna(subset=["day_change_pct"]).nlargest(6, "day_change_pct").iterrows()
    ]
    losers = [
        _row_to_dict(r)
        for _, r in df.dropna(subset=["day_change_pct"]).nsmallest(6, "day_change_pct").iterrows()
    ]
    top_scored = [
        _row_to_dict(r)
        for _, r in df.dropna(subset=["composite_score"]).nlargest(6, "composite_score").iterrows()
    ]

    presets_with_counts = []
    for p in PRESETS:
        flag = _PRESET_FLAG.get(p["id"])
        cnt = int(len(df)) if not flag else int(df[flag].sum())
        presets_with_counts.append({**p, "count": cnt})

    return {
        "as_of": as_of,
        "overview": {
            "total_stocks": int(len(df)),
            "advances": advances,
            "declines": declines,
            "unchanged": unchanged,
            "median_pe": median_pe,
            "median_roe": median_roe,
            "median_rsi": median_rsi,
            "stage2_count": stage2_count,
        },
        "sectors": sectors,
        "gainers": gainers,
        "losers": losers,
        "top_scored": top_scored,
        "presets": presets_with_counts,
    }


def _parse_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


_SORT_COLS = {
    "ticker", "name", "sector", "price", "day_change_pct", "market_cap",
    "pe", "pb", "roe", "profit_margin", "earnings_growth", "revenue_growth",
    "dividend_yield", "debt_to_equity", "rsi", "pos_52w", "ret_60d", "ret_1y",
    "upside_pct", "composite_score",
}


def visual_screen(params: dict[str, Any]) -> dict[str, Any]:
    """Filter, sort, and serialize Nifty 500 stocks for the visual screener UI."""
    df = _get_screener_frame()
    mask = pd.Series(True, index=df.index)

    preset = str(params.get("preset") or "all").strip()
    if preset in _PRESET_FLAG:
        mask &= df[_PRESET_FLAG[preset]].fillna(False)

    q = str(params.get("q") or "").strip().lower()
    if q:
        mask &= (
            df["ticker"].str.lower().str.contains(q, regex=False)
            | df["name"].str.lower().str.contains(q, regex=False)
            | df["industry"].str.lower().str.contains(q, regex=False)
        )

    sector = str(params.get("sector") or "").strip()
    if sector and sector.lower() != "all":
        mask &= df["sector"] == sector

    numeric_bounds = [
        ("pe_min", "pe", ">="),
        ("pe_max", "pe", "<="),
        ("roe_min", "roe", ">="),
        ("mcap_min", "market_cap_cr", ">="),
        ("mcap_max", "market_cap_cr", "<="),
        ("div_min", "dividend_yield", ">="),
        ("rsi_min", "rsi", ">="),
        ("rsi_max", "rsi", "<="),
        ("score_min", "composite_score", ">="),
        ("upside_min", "upside_pct", ">="),
        ("pos52_min", "pos_52w", ">="),
    ]
    for param_key, col_name, op in numeric_bounds:
        val = _parse_float(params.get(param_key))
        if val is None:
            continue
        if op == ">=":
            mask &= df[col_name] >= val
        else:
            mask &= df[col_name] <= val

    filtered = df[mask]
    total_matches = int(len(filtered))

    sort_by = str(params.get("sort_by") or "composite_score").strip()
    if sort_by not in _SORT_COLS:
        sort_by = "composite_score"
    sort_dir = str(params.get("sort_dir") or "desc").strip().lower()
    ascending = sort_dir == "asc"

    if sort_by in ("ticker", "name", "sector"):
        sorted_df = filtered.sort_values(sort_by, ascending=ascending, kind="mergesort")
    else:
        sorted_df = filtered.sort_values(
            sort_by, ascending=ascending, na_position="last", kind="mergesort"
        )

    limit_raw = params.get("limit")
    limit = 500
    if limit_raw not in (None, ""):
        try:
            limit = max(1, min(500, int(limit_raw)))
        except (TypeError, ValueError):
            limit = 500

    rows = [_row_to_dict(r) for _, r in sorted_df.head(limit).iterrows()]
    return {
        "total_matches": total_matches,
        "returned": len(rows),
        "preset": preset,
        "sort_by": sort_by,
        "sort_dir": "asc" if ascending else "desc",
        "results": rows,
    }


def compare_stocks(tickers: list[str]) -> dict[str, Any]:
    """Build a side-by-side comparison payload for 2-4 Nifty 500 stocks."""
    df = _get_screener_frame().set_index("ticker", drop=False)
    all_df = _load_all()

    resolved: list[str] = []
    for raw_t in tickers:
        t = str(raw_t or "").strip()
        if not t:
            continue
        key = resolve_ticker(t.upper())
        if key not in df.index:
            key = resolve_ticker(t)
        if key not in df.index:
            raise ValueError(f"Ticker '{raw_t}' not found in Nifty 500 data.")
        if key not in resolved:
            resolved.append(key)

    if len(resolved) < 2:
        raise ValueError("Please select at least 2 distinct tickers to compare.")
    resolved = resolved[:4]

    stocks = []
    for key in resolved:
        r = df.loc[key]
        if isinstance(r, pd.DataFrame):
            r = r.iloc[0]
        full_row = get_row(key) if key in all_df.index else pd.Series(dtype=object)
        snap = get_stock_snapshot(key) or {}
        hist = _read_history_tail(key)

        price_val = safe_float(snap.get("Close")) if "Close" in snap else safe_float(r["price"])
        chg_val = (safe_float(snap.get("RETURN_1D")) * 100.0) if "RETURN_1D" in snap else safe_float(r["day_change_pct"])
        rsi_val = safe_float(snap.get("RSI_14")) if "RSI_14" in snap else safe_float(r["rsi"])
        ret60_val = (safe_float(snap.get("RETURN_60D")) * 100.0) if "RETURN_60D" in snap else safe_float(r["ret_60d"])
        ret1y_val = (safe_float(snap.get("RETURN_252D")) * 100.0) if "RETURN_252D" in snap else safe_float(r["ret_1y"])
        pos52_val = safe_float(r["pos_52w"])
        if hist is not None and "High" in hist.columns and "Low" in hist.columns and np.isfinite(price_val):
            hi = safe_float(pd.to_numeric(hist["High"], errors="coerce").max())
            lo = safe_float(pd.to_numeric(hist["Low"], errors="coerce").min())
            if np.isfinite(hi) and np.isfinite(lo) and hi > lo:
                pos52_val = (price_val - lo) / (hi - lo) * 100.0

        stocks.append({
            "ticker": key,
            "name": r["name"],
            "sector": r["sector"],
            "industry": r["industry"],
            "composite_score": _clean_float(r["composite_score"], 1),
            "composite_grade": r["composite_grade"],
            "factors": {
                "Value": _clean_float(r["val_pct"], 1),
                "Quality": _clean_float(r["qual_pct"], 1),
                "Growth": _clean_float(r["gro_pct"], 1),
                "Momentum": _clean_float(r["mom_pct"], 1),
                "Volume": _clean_float(r["vol_pct"], 1),
            },
            "metrics": {
                "price": _clean_float(price_val, 2),
                "day_change_pct": _clean_float(chg_val, 2),
                "market_cap_fmt": format_inr(safe_float(r["market_cap"])),
                "pe": _clean_float(r["pe"], 2),
                "forward_pe": _clean_float(full_row.get("forwardPE"), 2),
                "pb": _clean_float(r["pb"], 2),
                "ev_ebitda": _clean_float(full_row.get("enterpriseToEbitda"), 2),
                "roe": _clean_float(r["roe"], 1),
                "roa": _clean_float(r["roa"], 1),
                "profit_margin": _clean_float(r["profit_margin"], 1),
                "operating_margin": _clean_float(safe_float(full_row.get("operatingMargins")) * 100.0, 1),
                "revenue_growth": _clean_float(r["revenue_growth"], 1),
                "earnings_growth": _clean_float(r["earnings_growth"], 1),
                "debt_to_equity": _clean_float(r["debt_to_equity"], 2),
                "current_ratio": _clean_float(r["current_ratio"], 2),
                "fcf_fmt": format_inr(safe_float(full_row.get("freeCashflow"))),
                "dividend_yield": _clean_float(r["dividend_yield"], 2),
                "rsi": _clean_float(rsi_val, 1),
                "pos_52w": _clean_float(pos52_val, 1),
                "ret_60d": _clean_float(ret60_val, 1),
                "ret_1y": _clean_float(ret1y_val, 1),
                "upside_pct": _clean_float(r["upside_pct"], 1),
                "beta": _clean_float(full_row.get("beta"), 2),
            },
        })

    return {"stocks": stocks}
