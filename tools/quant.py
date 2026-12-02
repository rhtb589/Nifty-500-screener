"""Quantitative analysis payload for the standalone Quant page (/quant/<ticker>).

One JSON payload blends three sources, which the browser renders with Plotly:
  * cross-sectional factor percentiles — shared with composite_analysis so the
    Quant page and the "Multi-Factor Composite Score" tab never disagree,
  * the latest technical bar from stock_data/*.csv (RSI, MACD, bands, money flow),
  * ~1 year of price history turned into risk statistics (volatility, drawdown,
    Sharpe/Sortino) and multi-window returns with Nifty 500 percentiles.
"""

import numpy as np
import pandas as pd

from .base import (
    _load_all, _read_history_tail, _read_stock_history, append_as_of,
    get_indicator_names, get_row, get_stock_snapshot,
    metric_row, percentile_rank, resolve_ticker, safe_float,
)
from .composite import FACTOR_WEIGHTS, compute_factors

TRADING_DAYS = 252

# Universe percentile table.
# (label, snapshot column, metric_row format, multiply by 100 first, higher is better)
# Columns flagged "multiply by 100" are stored as fractions (ROE 0.19 == 19%),
# while dividendYield / debtToEquity already sit in percent units in the CSVs.
_CROSS_SECTION = [
    ("Trailing P/E", "trailingPE", "ratio", False, False),
    ("Price / Book", "priceToBook", "ratio", False, False),
    ("Return on Equity", "returnOnEquity", "pct", True, True),
    ("Net Profit Margin", "profitMargins", "pct", True, True),
    ("Revenue Growth", "revenueGrowth", "pct", True, True),
    ("60-Day Return", "RETURN_60D", "pct", True, True),
    ("20-Day Volatility", "HIST_VOL_20", "pct", True, False),
    ("Dividend Yield", "dividendYield", "pct", False, True),
    ("Debt / Equity", "debtToEquity", "pct", False, False),
]

# (display label, bars back, snapshot column used for the universe percentile)
_RETURN_WINDOWS = [
    ("1W", 5, "RETURN_5D"),
    ("1M", 20, "RETURN_20D"),
    ("3M", 60, "RETURN_60D"),
    ("6M", 120, "RETURN_120D"),
    ("1Y", 252, "RETURN_252D"),
]


# ---------- formatting helpers (server sends ready-to-show strings) ----------

def _pct(v, dp=1):
    """Plain percentage: 21.4% / --"""
    v = safe_float(v)
    return "--" if not np.isfinite(v) else f"{v:.{dp}f}%"


def _spct(v, dp=1):
    """Signed percentage: +3.2% / -8.7% / --"""
    v = safe_float(v)
    return "--" if not np.isfinite(v) else f"{v:+.{dp}f}%"


def _num(v, dp=2):
    v = safe_float(v)
    return "--" if not np.isfinite(v) else f"{v:.{dp}f}"


def _money(v):
    return metric_row("", safe_float(v), "price")["value"]


def _row(label, value, tone="", note=""):
    return {"label": label, "value": value, "tone": tone or "flat", "note": note}


def _kpi(label, value, fmt="", note="", tone="flat"):
    item = metric_row(label, value, fmt)
    item.update(note=note, tone=tone)
    return item


def _json_safe(obj):
    """Recursively turn numpy scalars into JSON-native types and non-finite
    floats into null, so the browser gets valid JSON (JS has no NaN)."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, pd.Series, np.ndarray)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, (pd.Timestamp,)):
        return obj.strftime("%Y-%m-%d")
    return obj


def _tone_band(v, bands):
    """Map a value to a tone through [(threshold, tone), ...] checked in order
    with `v >= threshold`, falling back to 'flat'."""
    v = safe_float(v)
    if not np.isfinite(v):
        return "flat"
    for threshold, tone in bands:
        if v >= threshold:
            return tone
    return "flat"


def _osci_tone(v, over, under, mid_high=None):
    """Oscillator tone: warn outside the bands, optional good mid-range."""
    v = safe_float(v)
    if not np.isfinite(v):
        return "flat"
    if v >= over or v <= under:
        return "warn"
    if mid_high is not None and v >= mid_high:
        return "good"
    return "flat"


# ---------- payload ----------

def build_quant_payload(ticker: str) -> dict:
    """Build the Quantitative Analysis payload for one ticker.

    Raises ValueError when the ticker is unknown to the dataset (the route
    turns that into a 404 / redirect to the screener).
    """
    df = _load_all()
    key = resolve_ticker(str(ticker).upper().strip())
    if key not in df.index:
        raise ValueError(f"Ticker '{ticker}' not found in Nifty 500 data.")

    row = get_row(key)
    snap = get_stock_snapshot(key) or {}

    def col(name):
        """Per-stock indicator CSV (stock_data/{ticker}.csv) first;
        fall back to the universe row for fundamental/non-OHLCV columns."""
        if name in snap:
            return safe_float(snap.get(name))
        return safe_float(row.get(name))

    # ---- price history -> risk statistics & charts ----
    full_hist = _read_stock_history(key)
    hist = full_hist if full_hist is not None else _read_history_tail(key, TRADING_DAYS + 1)
    close = pd.Series(dtype=float)
    if hist is not None and "Close" in hist.columns:
        close = pd.to_numeric(hist["Close"], errors="coerce").dropna()

    price = float(close.iloc[-1]) if len(close) else col("currentPrice")
    as_of = ""
    if len(close):
        try:
            as_of = pd.to_datetime(close.index[-1]).strftime("%Y-%m-%d")
        except (TypeError, ValueError):
            as_of = ""

    day_chg = day_chg_pct = np.nan
    if len(close) >= 2:
        prev = float(close.iloc[-2])
        day_chg = price - prev
        day_chg_pct = (day_chg / prev * 100) if prev else np.nan
    if not np.isfinite(day_chg_pct):
        day_chg = col("regularMarketChange")
        day_chg_pct = col("fulldayChangePercent")

    ann_vol = sharpe = sortino = max_dd = np.nan
    dd_series = pd.Series(dtype=float)
    if len(close) >= 21:
        ret = close.pct_change().dropna()
        wret = ret.iloc[-(TRADING_DAYS - 1):]
        if len(wret) >= 20:
            ann_vol = float(wret.std() * np.sqrt(TRADING_DAYS))
            mean_ann = float(wret.mean() * TRADING_DAYS)
            if ann_vol > 0:
                sharpe = mean_ann / ann_vol
                down = wret[wret < 0].std() * np.sqrt(TRADING_DAYS)
                if np.isfinite(down) and down > 0:
                    sortino = mean_ann / down
        window = close.iloc[-TRADING_DAYS:]
        if len(window) >= 2:
            dd_series = window / window.cummax() - 1
            max_dd = float(dd_series.min())

    hi_52 = safe_float(pd.to_numeric(hist["High"], errors="coerce").max()) if (
        hist is not None and "High" in hist.columns) else np.nan
    lo_52 = safe_float(pd.to_numeric(hist["Low"], errors="coerce").min()) if (
        hist is not None and "Low" in hist.columns) else np.nan
    if not np.isfinite(hi_52):
        hi_52 = col("fiftyTwoWeekHigh")
    if not np.isfinite(lo_52):
        lo_52 = col("fiftyTwoWeekLow")

    # ---- cross-sectional factors (shared with the composite analysis tab) ----
    factor_result = compute_factors(key)
    factors = factor_result["factors"]
    score = factor_result["composite"]
    grade = factor_result["grade"]

    # ---- technicals ----
    sma20, sma50, sma200 = col("SMA_20"), col("SMA_50"), col("SMA_200")
    vs50 = ((price - sma50) / sma50 * 100) if np.isfinite(price) and sma50 > 0 else np.nan
    vs200 = ((price - sma200) / sma200 * 100) if np.isfinite(price) and sma200 > 0 else np.nan
    spread = ((sma50 - sma200) / sma200 * 100) if sma200 > 0 and np.isfinite(sma50) else np.nan
    range_52 = hi_52 - lo_52 if np.isfinite(hi_52) and np.isfinite(lo_52) else np.nan
    pos_52 = ((price - lo_52) / range_52 * 100) if (
        np.isfinite(price) and np.isfinite(range_52) and range_52 > 0) else np.nan
    dist_hi = ((price - hi_52) / hi_52 * 100) if np.isfinite(price) and hi_52 > 0 else np.nan

    if np.isfinite(spread):
        regime = "Bullish" if spread > 0 else "Bearish"
        regime_tone = "good" if spread > 0 else "bad"
    else:
        regime, regime_tone = "N/A", "flat"

    rsi = col("RSI_14")
    macd, macd_sig, macd_hist = col("MACD_12_26_9"), col("MACDs_12_26_9"), col("MACDh_12_26_9")
    macd_hist_alt = macd - macd_sig if np.isfinite(macd) and np.isfinite(macd_sig) else np.nan
    if not np.isfinite(macd_hist):
        macd_hist = macd_hist_alt

    hist_vol = col("HIST_VOL_20")
    atr = col("ATR_14")
    atr_pct = (atr / price * 100) if np.isfinite(atr) and price > 0 else np.nan
    bb_pct_b = col("BBP_20_2.0_2.0")
    bb_width = col("BBB_20_2.0_2.0")
    zscore = col("ZSCORE_20")
    ulcer = col("UI_14")

    rvol = col("RVOL_10")
    cmf = col("CMF_20")
    mfi = col("MFI_14")
    adosc = col("ADOSC_3_10")
    vol = col("Volume")
    avg_vol = col("averageVolume")
    if (not np.isfinite(vol) or not np.isfinite(avg_vol)) and hist is not None and "Volume" in hist.columns:
        vol_series = pd.to_numeric(hist["Volume"], errors="coerce").dropna()
        if len(vol_series) >= 21:
            if not np.isfinite(vol):
                vol = float(vol_series.iloc[-1])
            if not np.isfinite(avg_vol):
                avg_vol = float(vol_series.iloc[-21:-1].mean())
    vol_ratio = (vol / avg_vol) if np.isfinite(vol) and np.isfinite(avg_vol) and avg_vol > 0 else np.nan

    obv_trend, obv_tone = "N/A", "flat"
    if hist is not None and "OBV" in hist.columns and len(hist) >= 21:
        obv = pd.to_numeric(hist["OBV"], errors="coerce").dropna()
        if len(obv) >= 21:
            delta = float(obv.iloc[-1] - obv.iloc[-21])
            obv_trend = "Rising" if delta >= 0 else "Falling"
            obv_tone = "good" if delta >= 0 else "bad"

    # ---- multi-window returns with universe percentiles ----
    returns = {"labels": [], "values": [], "percentiles": []}
    ret_val, ret_pctl = {}, {}
    for label, n, cname in _RETURN_WINDOWS:
        val = np.nan
        if len(close) > n:
            base = float(close.iloc[-1 - n])
        elif len(close) >= 2 and (n - (len(close) - 1)) <= 20:
            # Short history files (holidays, suspensions) still cover ~1 year of
            # trading days — measure from the earliest available bar.
            base = float(close.iloc[0])
        else:
            base = np.nan
        if np.isfinite(base) and base:
            val = (price / base - 1) * 100
        if not np.isfinite(val):
            v = col(cname)
            val = v * 100 if np.isfinite(v) else np.nan
        uni = pd.to_numeric(df[cname], errors="coerce") if cname in df.columns else None
        p = percentile_rank(val / 100, uni) if (uni is not None and np.isfinite(val)) else np.nan
        p = p * 100 if np.isfinite(p) else np.nan
        ret_val[label] = val
        ret_pctl[label] = p
        returns["labels"].append(label)
        returns["values"].append(val)
        returns["percentiles"].append(p)

    # ---- KPI cards ----
    score_tone = "good" if np.isfinite(score) and score >= 70 else \
        "bad" if np.isfinite(score) and score < 50 else "flat"
    ret_1y = ret_val.get("1Y", np.nan)
    ret_1y_p = ret_pctl.get("1Y", np.nan)
    kpis = [
        _kpi("Composite Score", f"{score:.0f} / 100" if np.isfinite(score) else "--",
             note=f"Grade {grade}", tone=score_tone),
        _kpi("Last Price", price, "price",
             note=f"{_spct(day_chg_pct)} 1D" if np.isfinite(day_chg_pct) else (as_of or ""),
             tone="good" if np.isfinite(day_chg_pct) and day_chg_pct >= 0 else
             "bad" if np.isfinite(day_chg_pct) else "flat"),
        _kpi("1-Year Return", ret_1y, "pct",
             note=f"{ret_1y_p:.0f}th percentile" if np.isfinite(ret_1y_p) else "vs Nifty 500",
             tone="good" if np.isfinite(ret_1y_p) and ret_1y_p >= 50 else
             "bad" if np.isfinite(ret_1y_p) else
             ("good" if np.isfinite(ret_1y) and ret_1y >= 0 else "bad" if np.isfinite(ret_1y) else "flat")),
        _kpi("Volatility (1Y Ann.)", ann_vol * 100, "pct", note="annualized, daily returns",
             tone=_tone_band(ann_vol * 100, [(40, "bad"), (25, "warn"), (0, "good")])),
        _kpi("Max Drawdown (1Y)", max_dd * 100, "pct", note="peak to trough",
             tone=_tone_band(max_dd * 100, [(0, "good"), (-20, "warn"), (-100, "bad")])),
        _kpi("Sharpe (1Y)", sharpe, "", note="rf = 0%",
             tone=_tone_band(sharpe, [(1, "good"), (0.5, "warn"), (-100, "bad")])),
        _kpi("Sortino (1Y)", sortino, "", note="downside risk only",
             tone=_tone_band(sortino, [(1, "good"), (0.5, "warn"), (-100, "bad")])),
    ]

    # ---- indicator groups ----
    trend_rows = [
        _row("Price vs 50-DMA", _spct(vs50),
             "good" if np.isfinite(vs50) and vs50 >= 0 else "bad" if np.isfinite(vs50) else "flat",
             f"50-DMA {_money(sma50)}"),
        _row("Price vs 200-DMA", _spct(vs200),
             "good" if np.isfinite(vs200) and vs200 >= 0 else "bad" if np.isfinite(vs200) else "flat",
             f"200-DMA {_money(sma200)}"),
        _row("50 vs 200 DMA Spread", _spct(spread),
             "good" if np.isfinite(spread) and spread > 0 else "bad" if np.isfinite(spread) else "flat",
             "golden cross" if np.isfinite(spread) and spread > 0 else "death cross"),
        _row("Trend Regime", regime, regime_tone,
             "50-DMA above 200-DMA" if regime == "Bullish" else
             "50-DMA below 200-DMA" if regime == "Bearish" else ""),
        _row("20-DMA", _money(sma20), "flat", "short-term trend"),
        _row("Position in 52W Range", _pct(pos_52),
             _tone_band(pos_52, [(70, "good"), (30, "flat"), (-1, "warn")]),
             f"52W {_money(lo_52)} – {_money(hi_52)}"),
        _row("Distance from 52W High", _spct(dist_hi),
             "good" if np.isfinite(dist_hi) and dist_hi >= 0 else "bad" if np.isfinite(dist_hi) else "flat",
             ""),
    ]

    momentum_rows = [
        _row("RSI (14)", _num(rsi), _osci_tone(rsi, 70, 30, mid_high=55),
             "overbought" if np.isfinite(rsi) and rsi >= 70 else
             "oversold" if np.isfinite(rsi) and rsi <= 30 else "neutral zone"),
        _row("MACD (12, 26, 9)", _num(macd),
             "good" if np.isfinite(macd) and np.isfinite(macd_sig) and macd > macd_sig
             else "bad" if np.isfinite(macd) and np.isfinite(macd_sig) else "flat",
             f"signal {_num(macd_sig)}"),
        _row("MACD Histogram", _num(macd_hist),
             "good" if np.isfinite(macd_hist) and macd_hist >= 0 else "bad" if np.isfinite(macd_hist) else "flat",
             "momentum expanding" if np.isfinite(macd_hist) and macd_hist >= 0 else "momentum fading"),
        _row("Stochastic %K (14, 3, 3)", _num(col("STOCHk_14_3_3")),
             _osci_tone(col("STOCHk_14_3_3"), 80, 20, mid_high=50), ""),
        _row("CCI (20)", _num(col("CCI_20")),
             _tone_band(col("CCI_20"), [(100, "good"), (0, "flat"), (-1e9, "bad")]), ""),
        _row("Rate of Change (20D)", _pct(col("ROC_20")),
             "good" if np.isfinite(col("ROC_20")) and col("ROC_20") >= 0 else
             "bad" if np.isfinite(col("ROC_20")) else "flat", ""),
        _row("60-Day Return", _pct(col("RETURN_60D") * 100 if np.isfinite(col("RETURN_60D")) else np.nan),
             "good" if np.isfinite(col("RETURN_60D")) and col("RETURN_60D") >= 0 else
             "bad" if np.isfinite(col("RETURN_60D")) else "flat", ""),
    ]

    risk_rows = [
        _row("Historical Volatility (20D)", _pct(hist_vol * 100),
             _tone_band(hist_vol * 100, [(40, "bad"), (25, "warn"), (0, "good")]),
             "annualized"),
        _row("ATR (14)", _money(atr), "flat",
             f"{_pct(atr_pct)} of price" if np.isfinite(atr_pct) else ""),
        _row("Bollinger %B (20, 2σ)", _num(bb_pct_b),
             "warn" if np.isfinite(bb_pct_b) and (bb_pct_b >= 1 or bb_pct_b <= 0) else "flat",
             "outside the bands" if np.isfinite(bb_pct_b) and (bb_pct_b >= 1 or bb_pct_b <= 0)
             else "inside the bands"),
        _row("Bollinger Band Width", _pct(bb_width * 100),
             "warn" if np.isfinite(bb_width) and bb_width < 0.04 else "flat",
             "squeeze — volatility usually expands next"
             if np.isfinite(bb_width) and bb_width < 0.04 else "expansion in progress"),
        _row("Z-Score (20D)", _num(zscore),
             "warn" if np.isfinite(zscore) and abs(zscore) >= 2 else "good" if np.isfinite(zscore) and zscore >= 0 else "flat",
             "2σ from the 20-day mean" if np.isfinite(zscore) and abs(zscore) >= 2 else ""),
        _row("Ulcer Index (14)", _num(ulcer),
             _tone_band(ulcer, [(10, "bad"), (5, "warn"), (0, "good")]),
             "depth/duration of drawdowns"),
        _row("Max Drawdown (1Y)", _pct(max_dd * 100),
             _tone_band(max_dd * 100, [(0, "good"), (-20, "warn"), (-100, "bad")]),
             "peak to trough"),
        _row("Sharpe / Sortino (1Y)", f"{_num(sharpe)} / {_num(sortino)}",
             _tone_band(sharpe, [(1, "good"), (0.5, "warn"), (-100, "bad")]),
             "rf = 0%"),
    ]

    flow_rows = [
        _row("Relative Volume (10D)", _num(rvol),
             _tone_band(rvol, [(1.3, "good"), (0.7, "flat"), (-1e9, "warn")]),
             "vs 10-day average"),
        _row("Volume vs Average", _num(vol_ratio),
             _tone_band(vol_ratio, [(1.3, "good"), (0.7, "flat"), (-1e9, "warn")]),
             f"vol {vol:,.0f}" if np.isfinite(vol) else ""),
        _row("Chaikin Money Flow (20)", _num(cmf),
             _tone_band(cmf, [(0.05, "good"), (-0.05, "flat"), (-1e9, "bad")]), ""),
        _row("Money Flow Index (14)", _num(mfi), _osci_tone(mfi, 80, 20, mid_high=55),
             "volume-weighted RSI"),
        _row("Acc/Dist Oscillator (3, 10)", _num(adosc),
             "good" if np.isfinite(adosc) and adosc >= 0 else "bad" if np.isfinite(adosc) else "flat", ""),
        _row("On-Balance Volume Trend", obv_trend, obv_tone, "20-day direction"),
    ]

    indicators = [
        {"key": "trend", "title": "Trend & Regime", "rows": trend_rows},
        {"key": "momentum", "title": "Momentum", "rows": momentum_rows},
        {"key": "risk", "title": "Volatility & Risk", "rows": risk_rows},
        {"key": "flow", "title": "Volume & Flow", "rows": flow_rows},
    ]

    # ---- cross-section vs the Nifty 500 ----
    peers = []
    for label, cname, fmt, scale, higher_better in _CROSS_SECTION:
        raw = col(cname)
        display = metric_row(label, raw * 100 if (np.isfinite(raw) and scale) else raw, fmt)["value"]
        uni = pd.to_numeric(df[cname], errors="coerce") if cname in df.columns else None
        p = percentile_rank(raw, uni) if (uni is not None and np.isfinite(raw)) else np.nan
        p = p * 100 if np.isfinite(p) else np.nan
        tone = "flat"
        if np.isfinite(p):
            favourable = p if higher_better else 100 - p
            tone = "good" if favourable >= 60 else "bad" if favourable <= 40 else "flat"
        peers.append({"label": label, "value": display, "pctl": p, "tone": tone})

    # ---- charts ----
    chart = {"dates": [], "close": [], "sma50": [], "sma200": []}
    if hist is not None and len(close):
        tail = hist
        dates = []
        for ts in tail.index:
            try:
                dates.append(pd.to_datetime(ts).strftime("%Y-%m-%d"))
            except (TypeError, ValueError):
                dates.append(str(ts))
        chart = {
            "dates": dates,
            "close": [safe_float(v) for v in pd.to_numeric(tail["Close"], errors="coerce")],
            "sma50": [safe_float(v) for v in pd.to_numeric(tail["SMA_50"], errors="coerce")]
            if "SMA_50" in tail.columns else [np.nan] * len(tail),
            "sma200": [safe_float(v) for v in pd.to_numeric(tail["SMA_200"], errors="coerce")]
            if "SMA_200" in tail.columns else [np.nan] * len(tail),
        }

    drawdown = {"dates": [], "values": []}
    for ts, v in dd_series.items():
        try:
            drawdown["dates"].append(pd.to_datetime(ts).strftime("%Y-%m-%d"))
        except (TypeError, ValueError):
            drawdown["dates"].append(str(ts))
        drawdown["values"].append(safe_float(v) * 100)

    # ---- summary ----
    summary = []
    if np.isfinite(score):
        summary.append(f"Multi-factor composite score {score:.0f}/100 — Grade {grade} "
                       f"(Value {int(FACTOR_WEIGHTS['Value'] * 100)}%, Quality "
                       f"{int(FACTOR_WEIGHTS['Quality'] * 100)}%, Growth "
                       f"{int(FACTOR_WEIGHTS['Growth'] * 100)}%, Momentum "
                       f"{int(FACTOR_WEIGHTS['Momentum'] * 100)}%, Volume "
                       f"{int(FACTOR_WEIGHTS['Volume'] * 100)}%).")
        available = {k: v for k, v in factors.items() if np.isfinite(v)}
        if available:
            best = max(available.items(), key=lambda x: x[1])
            worst = min(available.items(), key=lambda x: x[1])
            summary.append(f"Strongest factor: {best[0]} ({best[1] * 100:.0f}th percentile) — "
                           f"weakest: {worst[0]} ({worst[1] * 100:.0f}th percentile).")
    if np.isfinite(vs200):
        summary.append(f"Price trades {_spct(vs200)} versus its 200-DMA; the 50/200 DMA spread is "
                       f"{_spct(spread)} ({regime.lower()} regime).")
    if np.isfinite(rsi):
        rsi_note = "overbought" if rsi >= 70 else "oversold" if rsi <= 30 else "neutral"
        summary.append(f"RSI(14) at {_num(rsi)} — {rsi_note} momentum.")
    if np.isfinite(ann_vol):
        summary.append(f"1-year annualized volatility {_pct(ann_vol * 100)} with a "
                       f"{_pct(max_dd * 100)} max drawdown; Sharpe {_num(sharpe)} "
                       f"and Sortino {_num(sortino)} (rf = 0%).")
    if np.isfinite(ret_1y):
        summary.append(
            f"One-year return {_pct(ret_1y)} ranks in the {ret_1y_p:.0f}th percentile of the Nifty 500."
            if np.isfinite(ret_1y_p) else
            f"One-year return {_pct(ret_1y)} (no 1-year cross-section available for a percentile).")
    if np.isfinite(score) and score >= 70:
        summary.append("Top-30% multi-factor profile — quantitatively attractive on current inputs.")
    elif np.isfinite(score) and score < 50:
        summary.append("Bottom-half composite score — multiple factors below the universe median.")
    if as_of:
        row = row.copy()
        row["As_of"] = as_of
    summary = append_as_of(summary, row, fields=["trailingPE", "returnOnEquity", "RETURN_60D"])

    payload = {
        "ticker": key,
        "name": str(row.get("shortName") or row.get("longName") or key),
        "sector": str(row.get("sector") or ""),
        "industry": str(row.get("industry") or ""),
        "as_of": as_of,
        "price": price,
        "kpis": kpis,
        "factors": {
            "labels": ["Value", "Quality", "Growth", "Momentum", "Volume"],
            "values": [factors[k] * 100 if np.isfinite(factors[k]) else None
                       for k in ("Value", "Quality", "Growth", "Momentum", "Volume")],
            "weights": [FACTOR_WEIGHTS[k] * 100
                        for k in ("Value", "Quality", "Growth", "Momentum", "Volume")],
            "score": score,
            "grade": grade,
        },
        "indicators": indicators,
        "indicator_names": get_indicator_names(key),
        "returns": returns,
        "peers": peers,
        "charts": {"price": chart, "drawdown": drawdown},
        "summary": summary,
        "note": ("Percentiles rank this stock against the Nifty 500 universe. "
                 "Sharpe and Sortino use a 0% risk-free rate. Volatility and drawdown "
                 "are computed from the last trading year of daily closes."),
    }
    return _json_safe(payload)
