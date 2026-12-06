"""Technical Analysis & Bullish Scrip Recommendation Engine (NSE / Nifty 500).

Combines:
1. Curated high-conviction MarketCausal recommendations (with multi-indicator
   basis, tactical swing setups, and news catalyst synergy), enriched with live
   PostgreSQL stock_snapshot/stock_prices data (or optional yfinance refresh).
2. Dynamic Nifty 500 bullish screening directly over the PostgreSQL universe
   (Stage-2 EMA/SMA alignment + RSI momentum + MACD + RVOL + Composite factor
   grade), cross-referenced against active news catalysts.
"""

from datetime import datetime, timedelta, timezone
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from tools.base import get_enriched_universe, safe_float
from tools.composite import compute_universe_scores

from .models import TechnicalBasisItem, TechnicalScrip, TechnicalTradeSetup

IST = timezone(timedelta(hours=5, minutes=30))

SCRIP_TECHNICAL_DATABASE: List[Dict[str, Any]] = [
    {
        "ticker": "BHARTIARTL",
        "nse_symbol": "BHARTIARTL.NS",
        "name": "Bharti Airtel Limited",
        "sector": "Telecommunications",
        "exchange": "NSE",
        "current_price": 2075.70,
        "price_change_pct": 2.45,
        "technical_score": 9.4,
        "bullish_conviction": "Very Strong Bullish Breakout",
        "chart_pattern": "All-Time High Cup & Handle Multi-Month Breakout",
        "primary_basis_summary": "Clean breakout to highs with sustained volume expansion and bullish moving average alignment (Price > 20 EMA > 50 SMA > 200 SMA).",
        "basis_criteria": [
            {
                "indicator": "Moving Average Alignment (EMA & SMA)",
                "status": "Golden Trend Alignment (Price > 20 EMA > 50 SMA > 200 SMA)",
                "detail": "Price maintains strong separation above 20-day EMA and 50-day SMA with upward-sloping moving averages.",
                "verdict": "STRONG_BULLISH",
            },
            {
                "indicator": "Relative Strength Index (RSI 14)",
                "status": "RSI in Momentum Expansion Zone",
                "detail": "14-day RSI holds in the institutional sweet spot (55-72) with runway before extreme exhaustion.",
                "verdict": "STRONG_BULLISH",
            },
            {
                "indicator": "MACD (12, 26, 9)",
                "status": "Bullish Centerline Crossover with Positive Histogram",
                "detail": "MACD line sits decisively above Signal line above the zero baseline, confirming accelerating momentum.",
                "verdict": "STRONG_BULLISH",
            },
            {
                "indicator": "Institutional Volume Confirmation",
                "status": "Above-Average Delivery Volume Surge",
                "detail": "Breakout sessions exhibit elevated relative volume confirming institutional accumulation.",
                "verdict": "STRONG_BULLISH",
            },
            {
                "indicator": "Price Action & Pattern Structure",
                "status": "Breakout Above Ascending Horizontal Resistance",
                "detail": "Dow Theory structure confirms a continuous series of Higher Highs and Higher Lows.",
                "verdict": "STRONG_BULLISH",
            },
        ],
        "trade_setup": {
            "entry_zone": "₹2,050 - ₹2,075",
            "target_1": "₹2,180",
            "target_2": "₹2,290",
            "stop_loss": "₹1,990",
            "risk_reward": "1 : 2.5",
        },
        "news_catalyst_synergy": "Synergizes with industry mobile tariff hikes of 15-20% directly driving ARPU expansion.",
    },
    {
        "ticker": "RELIANCE",
        "nse_symbol": "RELIANCE.NS",
        "name": "Reliance Industries Limited",
        "sector": "Conglomerate & Energy",
        "exchange": "NSE",
        "current_price": 1381.60,
        "price_change_pct": 1.85,
        "technical_score": 8.9,
        "bullish_conviction": "Strong Bullish Reversal",
        "chart_pattern": "Double Bottom Accumulation with Volume Spike",
        "primary_basis_summary": "Reversal confirmed off multi-month demand zone. Daily price has reclaimed both 20-day EMA and 50-day SMA on institutional volume.",
        "basis_criteria": [
            {
                "indicator": "Moving Average Reclaim (20 EMA & 50 SMA)",
                "status": "Dual Moving Average Crossover Reclaim",
                "detail": "Price surged past both the 20-day EMA and 50-day SMA with positive moving average curl.",
                "verdict": "STRONG_BULLISH",
            },
            {
                "indicator": "Relative Strength Index (RSI 14)",
                "status": "RSI Bullish Divergence Resolution",
                "detail": "RSI broke out from a declining trendline into positive momentum without overbought exhaustion.",
                "verdict": "BULLISH",
            },
            {
                "indicator": "MACD (12, 26, 9)",
                "status": "Fresh Bullish Crossover",
                "detail": "MACD line crossed above Signal line representing a classic daily trend reversal trigger.",
                "verdict": "BULLISH",
            },
            {
                "indicator": "Institutional Delivery Volume",
                "status": "Elevated Accumulation Ratio",
                "detail": "Cash delivery turnover confirms sustained institutional buying above baseline averages.",
                "verdict": "BULLISH",
            },
            {
                "indicator": "Key Support / Resistance Levels",
                "status": "Decisive Neckline Breakout",
                "detail": "Confirmed breakout from a multi-week base; prior resistance flips into structural support.",
                "verdict": "STRONG_BULLISH",
            },
        ],
        "trade_setup": {
            "entry_zone": "₹1,365 - ₹1,385",
            "target_1": "₹1,440",
            "target_2": "₹1,510",
            "stop_loss": "₹1,335",
            "risk_reward": "1 : 2.8",
        },
        "news_catalyst_synergy": "Fundamental tailwind from Jio telecom tariff hikes and value-unlocking corporate catalysts.",
    },
    {
        "ticker": "HDFCBANK",
        "nse_symbol": "HDFCBANK.NS",
        "name": "HDFC Bank Limited",
        "sector": "Banking & Financials",
        "exchange": "NSE",
        "current_price": 1785.40,
        "price_change_pct": 1.62,
        "technical_score": 8.7,
        "bullish_conviction": "Strong Bullish Continuation",
        "chart_pattern": "Ascending Triangle Breakout on Nifty Bank Leadership",
        "primary_basis_summary": "Ascending triangle pattern breakout with institutional FII net delivery buying sustaining multi-session leadership.",
        "basis_criteria": [
            {
                "indicator": "Moving Average Trajectory",
                "status": "Price Holding Comfortably Above Key Averages",
                "detail": "Trading above 20 EMA, 50 SMA, and 200 SMA with positive medium-term slope.",
                "verdict": "STRONG_BULLISH",
            },
            {
                "indicator": "Relative Strength Index (RSI 14)",
                "status": "Healthy Bullish RSI Range",
                "detail": "RSI trending smoothly in the institutional bull zone, grinding higher steadily.",
                "verdict": "BULLISH",
            },
            {
                "indicator": "MACD & Bollinger Bands",
                "status": "Upper Bollinger Band Walk & Positive MACD",
                "detail": "Candlesticks expanding along upper band with widening volatility envelope.",
                "verdict": "BULLISH",
            },
            {
                "indicator": "Volume Profile & Delivery Action",
                "status": "Above-Average Institutional Delivery",
                "detail": "Delivery volume highlights institutional re-allocation into private banking leaders.",
                "verdict": "BULLISH",
            },
            {
                "indicator": "Structural Price Action",
                "status": "Ascending Triangle Upper Trendline Breakout",
                "detail": "Series of higher lows compressing against horizontal resistance resolved upward.",
                "verdict": "STRONG_BULLISH",
            },
        ],
        "trade_setup": {
            "entry_zone": "₹1,765 - ₹1,785",
            "target_1": "₹1,850",
            "target_2": "₹1,920",
            "stop_loss": "₹1,725",
            "risk_reward": "1 : 2.3",
        },
        "news_catalyst_synergy": "Supported by RBI neutral stance easing bank deposit mobilization pressure and stabilizing NIMs.",
    },
    {
        "ticker": "LT",
        "nse_symbol": "LT.NS",
        "name": "Larsen & Toubro Limited",
        "sector": "Infrastructure & Capital Goods",
        "exchange": "NSE",
        "current_price": 3640.20,
        "price_change_pct": 2.15,
        "technical_score": 9.1,
        "bullish_conviction": "Strong Bullish Momentum",
        "chart_pattern": "Flag & Pole Bullish Continuation",
        "primary_basis_summary": "Breakout from a high-tight consolidation flag pattern on substantial volume with capital goods relative strength.",
        "basis_criteria": [
            {
                "indicator": "Moving Average Alignment",
                "status": "Perfect Bullish Stack (Price > 20 > 50 > 200)",
                "detail": "Price sits above rising 20 EMA, 50 SMA, and 200 SMA institutional cushion.",
                "verdict": "STRONG_BULLISH",
            },
            {
                "indicator": "Relative Strength Index (RSI 14)",
                "status": "Strong Bullish RSI Momentum",
                "detail": "Confirming buyer control with positive momentum across daily and weekly timeframes.",
                "verdict": "STRONG_BULLISH",
            },
            {
                "indicator": "MACD (12, 26, 9)",
                "status": "Expanding Positive Histogram above Baseline",
                "detail": "MACD line pulling away from Signal line with consecutive green histogram bars.",
                "verdict": "STRONG_BULLISH",
            },
            {
                "indicator": "Volume Spread Analysis",
                "status": "Volume Expansion on Breakout",
                "detail": "Wide-spread bullish candle accompanied by above-average volume confirms sponsorship.",
                "verdict": "STRONG_BULLISH",
            },
            {
                "indicator": "Sectoral Relative Strength",
                "status": "Outperforming Nifty 50",
                "detail": "Persistent relative outperformance against broader market benchmarks.",
                "verdict": "STRONG_BULLISH",
            },
        ],
        "trade_setup": {
            "entry_zone": "₹3,590 - ₹3,640",
            "target_1": "₹3,820",
            "target_2": "₹3,950",
            "stop_loss": "₹3,480",
            "risk_reward": "1 : 2.6",
        },
        "news_catalyst_synergy": "Direct fundamental confluence with Rs 75,000 crore Union Cabinet high-speed rail and green transmission capex sanction.",
    },
    {
        "ticker": "TCS",
        "nse_symbol": "TCS.NS",
        "name": "Tata Consultancy Services",
        "sector": "Information Technology",
        "exchange": "NSE",
        "current_price": 4210.80,
        "price_change_pct": 1.45,
        "technical_score": 8.3,
        "bullish_conviction": "Moderate to Strong Bullish",
        "chart_pattern": "Inverse Head and Shoulders Right Shoulder Breakout",
        "primary_basis_summary": "Reclaiming 20-day EMA and 50-day SMA following completion of a multi-week base pattern with positive MACD divergence.",
        "basis_criteria": [
            {
                "indicator": "Moving Average Status",
                "status": "Price Reclaims 20 EMA and Tests 50 SMA",
                "detail": "Closing above 20 EMA with short-term moving average slope turning positive.",
                "verdict": "BULLISH",
            },
            {
                "indicator": "Relative Strength Index (RSI 14)",
                "status": "Crossing Bullish Median Threshold",
                "detail": "RSI crossed decisively above the 50 median line, establishing fresh upward momentum.",
                "verdict": "BULLISH",
            },
            {
                "indicator": "MACD Indicator",
                "status": "Bullish Crossover near Zero Line",
                "detail": "MACD crossed above Signal line confirming cyclical turnaround in IT momentum.",
                "verdict": "BULLISH",
            },
            {
                "indicator": "Volume Accumulation",
                "status": "Higher Volume on Up-Days vs Down-Days",
                "detail": "Up-session volume outpaces pullback sessions, indicating active domestic fund accumulation.",
                "verdict": "BULLISH",
            },
            {
                "indicator": "Chart Pattern Recognition",
                "status": "Inverse Head & Shoulders Neckline Retest",
                "detail": "Multi-week base completed with sustained reclaim above key neckline.",
                "verdict": "BULLISH",
            },
        ],
        "trade_setup": {
            "entry_zone": "₹4,175 - ₹4,215",
            "target_1": "₹4,380",
            "target_2": "₹4,520",
            "stop_loss": "₹4,070",
            "risk_reward": "1 : 2.2",
        },
        "news_catalyst_synergy": "Backed by revival in US BFSI enterprise IT deal closures and USD/INR translation gains.",
    },
    {
        "ticker": "SBIN",
        "nse_symbol": "SBIN.NS",
        "name": "State Bank of India",
        "sector": "Public Sector Banking",
        "exchange": "NSE",
        "current_price": 845.50,
        "price_change_pct": 1.75,
        "technical_score": 8.5,
        "bullish_conviction": "Strong Bullish Trend",
        "chart_pattern": "Rising Channel Upper Boundary Push",
        "primary_basis_summary": "Trading within a disciplined upward trending channel with consistent support at the 20-day EMA and strong PSU banking breadth.",
        "basis_criteria": [
            {
                "indicator": "Moving Average Alignment",
                "status": "Price > 20 EMA > 50 SMA > 200 SMA",
                "detail": "Riding above 20 EMA and 50 SMA with long-term 200 SMA providing an entrenched bull floor.",
                "verdict": "STRONG_BULLISH",
            },
            {
                "indicator": "Relative Strength Index (RSI 14)",
                "status": "Strong Upward Momentum",
                "detail": "RSI sits in the active bullish impulse quadrant showing steady accumulation.",
                "verdict": "BULLISH",
            },
            {
                "indicator": "MACD Crossover",
                "status": "Positive Histogram Expansion above Baseline",
                "detail": "MACD line holds comfortably above Signal line with expanding positive histogram.",
                "verdict": "BULLISH",
            },
            {
                "indicator": "Volume Profile",
                "status": "Rising Delivery Volume",
                "detail": "Sustained institutional DII participation supporting higher lows.",
                "verdict": "BULLISH",
            },
            {
                "indicator": "Trend Channel Geometry",
                "status": "Rebound from Channel Median Toward Upper Boundary",
                "detail": "Clean bounce off ascending channel median line.",
                "verdict": "BULLISH",
            },
        ],
        "trade_setup": {
            "entry_zone": "₹835 - ₹848",
            "target_1": "₹885",
            "target_2": "₹925",
            "stop_loss": "₹815",
            "risk_reward": "1 : 2.4",
        },
        "news_catalyst_synergy": "Synergy with RBI neutral stance shift and sustained corporate & retail credit expansion.",
    },
]

_yf_cache: Dict[str, Dict[str, Any]] = {}
_yf_cache_time: float = 0.0
CACHE_TTL_SECONDS: float = 60.0


def clear_quotes_cache():
    global _yf_cache_time
    _yf_cache_time = 0.0


def _fetch_yfinance_live_quotes(tickers: List[str]) -> Dict[str, Dict[str, Any]]:
    """Fetch live NSE quotes from Yahoo Finance when explicitly requested."""
    global _yf_cache, _yf_cache_time
    if _yf_cache and (time.time() - _yf_cache_time < CACHE_TTL_SECONDS):
        return _yf_cache

    results: Dict[str, Dict[str, Any]] = {}
    yf_symbol_map = {f"{t}.NS": t for t in tickers}
    symbols = list(yf_symbol_map.keys())
    try:
        import yfinance as yf

        data = yf.download(symbols, period="3mo", group_by="ticker", progress=False)
        for sym, t in yf_symbol_map.items():
            try:
                df = data[sym] if sym in data else (data if len(symbols) == 1 else None)
                if df is None or df.empty:
                    continue
                close = df["Close"].dropna()
                volume = df["Volume"].dropna() if "Volume" in df else None
                if len(close) < 2:
                    continue
                latest_price = round(float(close.iloc[-1]), 2)
                prev_close = round(float(close.iloc[-2]), 2)
                chg_pct = round(((latest_price - prev_close) / prev_close) * 100, 2)
                ema20 = round(float(close.ewm(span=20, adjust=False).mean().iloc[-1]), 2)
                sma50 = (
                    round(float(close.rolling(50).mean().iloc[-1]), 2)
                    if len(close) >= 50
                    else round(float(close.mean()), 2)
                )
                delta = close.diff()
                gain = delta.clip(lower=0)
                loss = -delta.clip(upper=0)
                avg_gain = gain.rolling(window=14).mean().iloc[-1]
                avg_loss = loss.rolling(window=14).mean().iloc[-1]
                rsi = (
                    round(float(100 - (100 / (1 + (avg_gain / avg_loss)))), 1)
                    if avg_loss and avg_loss != 0
                    else 65.0
                )
                vol_surge = 1.5
                if volume is not None and len(volume) >= 5:
                    vol_20d = (
                        float(volume.rolling(20).mean().iloc[-1])
                        if len(volume) >= 20
                        else float(volume.mean())
                    )
                    last_vol = float(volume.iloc[-1])
                    if vol_20d > 0:
                        vol_surge = round(last_vol / vol_20d, 1)

                results[t] = {
                    "price": latest_price,
                    "change_pct": chg_pct,
                    "ema20": ema20,
                    "sma50": sma50,
                    "rsi14": rsi,
                    "volume_surge": vol_surge,
                }
            except Exception:
                continue
        if results:
            _yf_cache = results
            _yf_cache_time = time.time()
    except Exception:
        pass
    return _yf_cache or results


def _db_universe_lookup() -> tuple[dict[str, dict[str, Any]], pd.DataFrame | None]:
    """Build quick lookup of Nifty 500 metrics + composite scores from PostgreSQL."""
    try:
        uni = get_enriched_universe()
        if uni is None or uni.empty:
            return {}, None
        scores = compute_universe_scores()
        merged = (uni.set_index("Ticker") if "Ticker" in uni.columns else uni).copy()
        if scores is not None and not scores.empty:
            extra = {}
            if "composite_score" in scores.columns:
                extra["composite_score"] = scores["composite_score"]
            elif "composite" in scores.columns:
                extra["composite_score"] = scores["composite"]
            if "composite_grade" in scores.columns:
                extra["composite_grade"] = scores["composite_grade"]
            elif "grade" in scores.columns:
                extra["composite_grade"] = scores["grade"]
            if extra:
                merged = pd.concat([merged, pd.DataFrame(extra, index=scores.index)], axis=1)

        lookup: dict[str, dict[str, Any]] = {}
        for sym, row in merged.iterrows():
            s = str(sym)
            short = s[:-3] if s.endswith(".NS") else s
            price = safe_float(row.get("Close"))
            if not np.isfinite(price):
                price = safe_float(row.get("currentPrice"))
            ret1d = safe_float(row.get("RETURN_1D"))
            chg_pct = round(ret1d * 100, 2) if np.isfinite(ret1d) else safe_float(row.get("fulldayChangePercent"))
            ema20 = safe_float(row.get("EMA_20"))
            sma50 = safe_float(row.get("SMA_50"))
            if not np.isfinite(sma50):
                sma50 = safe_float(row.get("fiftyDayAverage"))
            sma200 = safe_float(row.get("SMA_200"))
            if not np.isfinite(sma200):
                sma200 = safe_float(row.get("twoHundredDayAverage"))
            lookup[short] = {
                "nse_symbol": s,
                "name": str(row.get("shortName") or s),
                "sector": str(row.get("sector") or ""),
                "price": round(float(price), 2) if np.isfinite(price) else None,
                "change_pct": round(float(chg_pct), 2) if np.isfinite(chg_pct) else 0.0,
                "ema20": ema20,
                "sma50": sma50,
                "sma200": sma200,
                "rsi14": safe_float(row.get("RSI_14")),
                "macd": safe_float(row.get("MACD_12_26_9")),
                "macds": safe_float(row.get("MACDs_12_26_9")),
                "macdh": safe_float(row.get("MACDh_12_26_9")),
                "rvol": safe_float(row.get("RVOL_10")),
                "atr": safe_float(row.get("ATR_14")),
                "ret20": safe_float(row.get("RETURN_20D")),
                "ret60": safe_float(row.get("RETURN_60D")),
                "composite_score": safe_float(row.get("composite_score")),
                "composite_grade": str(row.get("composite_grade") or ""),
                "as_of": str(row.get("As_of") or ""),
            }
        return lookup, merged
    except Exception:
        return {}, None


def _news_synergy_map(events: list[dict[str, Any]] | None) -> dict[str, str]:
    """Map ticker -> latest matching causal news headline/mechanism."""
    synergy: dict[str, str] = {}
    if not events:
        return synergy
    for evt in events:
        title = evt.get("title") or ""
        for comp in evt.get("affected_companies") or []:
            tk = str(comp.get("ticker") or "").upper()
            if tk and tk not in synergy:
                synergy[tk] = f"{title} — {comp.get('transmission_mechanism', '')}"
    return synergy


def _build_trade_setup(price: float, atr: float) -> TechnicalTradeSetup:
    risk = max(price * 0.03, atr * 1.5 if np.isfinite(atr) and atr > 0 else price * 0.035)
    stop = round(max(1.0, price - risk), 1)
    t1 = round(price + risk * 1.8, 1)
    t2 = round(price + risk * 2.8, 1)
    lo = round(price * 0.99, 1)
    hi = round(price * 1.01, 1)
    return TechnicalTradeSetup(
        entry_zone=f"₹{lo:,.1f} - ₹{hi:,.1f}",
        target_1=f"₹{t1:,.1f} (+{((t1 - price) / price * 100):.1f}%)",
        target_2=f"₹{t2:,.1f} (+{((t2 - price) / price * 100):.1f}%)",
        stop_loss=f"₹{stop:,.1f} (-{((price - stop) / price * 100):.1f}%)",
        risk_reward="1 : 2.5",
    )


def _dynamic_nifty500_recommendations(
    merged: pd.DataFrame | None,
    excluded_short: set[str],
    synergy_map: dict[str, str],
    limit: int = 8,
) -> List[TechnicalScrip]:
    """Screen PostgreSQL Nifty 500 universe for live Stage-2 bullish setups."""
    if merged is None or merged.empty:
        return []

    current_time_str = datetime.now(IST).strftime("%d %b, %I:%M %p IST")
    candidates = []

    for sym, row in merged.iterrows():
        s = str(sym)
        short = s[:-3] if s.endswith(".NS") else s
        if short in excluded_short:
            continue

        close = safe_float(row.get("Close"))
        if not np.isfinite(close):
            close = safe_float(row.get("currentPrice"))
        ema20 = safe_float(row.get("EMA_20"))
        sma50 = safe_float(row.get("SMA_50"))
        if not np.isfinite(sma50):
            sma50 = safe_float(row.get("fiftyDayAverage"))
        sma200 = safe_float(row.get("SMA_200"))
        if not np.isfinite(sma200):
            sma200 = safe_float(row.get("twoHundredDayAverage"))
        rsi = safe_float(row.get("RSI_14"))
        macdh = safe_float(row.get("MACDh_12_26_9"))
        macd = safe_float(row.get("MACD_12_26_9"))
        macds = safe_float(row.get("MACDs_12_26_9"))
        rvol = safe_float(row.get("RVOL_10"))
        cmf = safe_float(row.get("CMF_20"))
        comp = safe_float(row.get("composite_score"))
        ret1d = safe_float(row.get("RETURN_1D"))
        ret20 = safe_float(row.get("RETURN_20D"))
        atr = safe_float(row.get("ATR_14"))
        bbp = safe_float(row.get("BBP_20_2.0_2.0"))

        if not all(np.isfinite(x) for x in (close, ema20, sma50, sma200, rsi)):
            continue
        if not (close > ema20 > sma50 > sma200):
            continue
        if not (54.0 <= rsi <= 74.0):
            continue
        if np.isfinite(macdh) and macdh <= 0:
            continue

        score = 7.4
        if np.isfinite(rvol) and rvol >= 1.3:
            score += 0.5
        if np.isfinite(cmf) and cmf > 0.05:
            score += 0.4
        if np.isfinite(comp) and comp >= 65:
            score += 0.6
        if np.isfinite(bbp) and bbp >= 0.85:
            score += 0.3
        if short in synergy_map:
            score += 0.3
        score = round(min(9.6, score), 1)

        chg_pct = round(ret1d * 100, 2) if np.isfinite(ret1d) else 0.0
        comp_val = round(float(comp), 1) if np.isfinite(comp) else None
        grade = str(row.get("composite_grade") or "") or None
        as_of = str(row.get("As_of") or "")
        pattern = (
            "Bollinger Upper Breakout"
            if (np.isfinite(bbp) and bbp > 1.0)
            else "Stage-2 Golden Moving Average Alignment"
        )
        conviction = (
            "Very Strong Bullish"
            if score >= 8.8
            else "Strong Bullish" if score >= 8.2 else "Moderate Bullish"
        )

        basis = [
            TechnicalBasisItem(
                indicator="Moving Average Stack (20 EMA / 50 / 200 SMA)",
                status=f"Price (₹{close:,.2f}) > 20 EMA (₹{ema20:,.2f}) > 50 SMA (₹{sma50:,.2f}) > 200 SMA (₹{sma200:,.2f})",
                detail="Confirmed Stage-2 institutional uptrend with short, medium, and long-term moving averages stacked cleanly upward.",
                verdict="STRONG_BULLISH",
            ),
            TechnicalBasisItem(
                indicator="Relative Strength Index (RSI 14)",
                status=f"RSI at {rsi:.1f} — Bullish Momentum Zone",
                detail=f"14-day RSI at {rsi:.1f} confirms sustained buyer impulse with room before extreme overbought exhaustion.",
                verdict="STRONG_BULLISH" if rsi >= 60 else "BULLISH",
            ),
            TechnicalBasisItem(
                indicator="MACD (12, 26, 9)",
                status=f"Positive Histogram ({macdh:+.2f})" if np.isfinite(macdh) else "Bullish Trend Bias",
                detail=(
                    f"MACD ({macd:.2f}) holds above Signal ({macds:.2f}) with expanding positive histogram."
                    if np.isfinite(macd) and np.isfinite(macds)
                    else "MACD maintains positive directional momentum."
                ),
                verdict="BULLISH",
            ),
            TechnicalBasisItem(
                indicator="Volume & Money Flow (RVOL / CMF)",
                status=(
                    f"RVOL {rvol:.2f}x • CMF {cmf:+.2f}"
                    if np.isfinite(rvol) and np.isfinite(cmf)
                    else "Positive Accumulation Flow"
                ),
                detail="Relative volume and Chaikin Money Flow confirm active institutional accumulation.",
                verdict="STRONG_BULLISH" if (np.isfinite(rvol) and rvol >= 1.4) else "BULLISH",
            ),
            TechnicalBasisItem(
                indicator="Multi-Factor Quant Score",
                status=(
                    f"Composite {comp_val:.0f}/100 (Grade {grade})"
                    if comp_val is not None
                    else "Cross-Sectional Momentum Leader"
                ),
                detail=(
                    f"20-day return {(ret20 * 100):+.1f}% backed by Nifty 500 multi-factor ranking."
                    if np.isfinite(ret20)
                    else "Strong cross-sectional rank across Nifty 500 peers."
                ),
                verdict="STRONG_BULLISH" if (comp_val and comp_val >= 70) else "BULLISH",
            ),
        ]

        candidates.append(
            TechnicalScrip(
                ticker=short,
                nse_symbol=s,
                name=str(row.get("shortName") or short),
                sector=str(row.get("sector") or "Indian Equities"),
                exchange="NSE",
                current_price=round(float(close), 2),
                price_change_pct=chg_pct,
                technical_score=score,
                composite_score=comp_val,
                composite_grade=grade,
                bullish_conviction=conviction,
                chart_pattern=pattern,
                primary_basis_summary=(
                    f"Screened dynamically from PostgreSQL Nifty 500 universe: Stage-2 uptrend above 20/50/200 MAs, "
                    f"RSI(14) at {rsi:.1f}, positive MACD histogram, and multi-factor score "
                    f"{f'{comp_val:.0f}/100' if comp_val is not None else 'aligned'}."
                ),
                basis_criteria=basis,
                trade_setup=_build_trade_setup(close, atr),
                news_catalyst_synergy=synergy_map.get(short),
                recommendation_source="Nifty 500 PostgreSQL Scanner",
                data_source=f"PostgreSQL (As of {as_of})" if as_of else "PostgreSQL (Nifty 500)",
                last_updated=f"{as_of or current_time_str} • PostgreSQL",
            )
        )

    candidates.sort(key=lambda s: (s.technical_score, s.composite_score or 0.0), reverse=True)
    return candidates[:limit]


def get_all_bullish_scrips(
    min_score: float = 6.5,
    use_live_quotes: bool = False,
    events: list[dict[str, Any]] | None = None,
) -> List[TechnicalScrip]:
    """Return curated MarketCausal + live PostgreSQL Nifty 500 bullish recommendations."""
    current_time_str = datetime.now(IST).strftime("%d %b, %I:%M %p IST")
    curated_tickers = [item["ticker"] for item in SCRIP_TECHNICAL_DATABASE]

    db_lookup, merged_uni = _db_universe_lookup()
    live_quotes = _fetch_yfinance_live_quotes(curated_tickers) if use_live_quotes else {}
    synergy_map = _news_synergy_map(events)

    results: List[TechnicalScrip] = []

    for item in SCRIP_TECHNICAL_DATABASE:
        if item["technical_score"] < min_score:
            continue
        ticker = item["ticker"]
        db_row = db_lookup.get(ticker)
        live = live_quotes.get(ticker)

        if live:
            price = live["price"]
            change_pct = live["change_pct"]
            data_source = "Yahoo Finance (NSE Live)"
            ema20, sma50, rsi14, vol_surge = (
                live["ema20"],
                live["sma50"],
                live["rsi14"],
                live["volume_surge"],
            )
            atr = db_row["atr"] if db_row else np.nan
            last_updated = f"{current_time_str} • Yahoo Finance Live"
        elif db_row and db_row.get("price"):
            price = db_row["price"]
            change_pct = db_row["change_pct"]
            ema20 = db_row["ema20"]
            sma50 = db_row["sma50"]
            rsi14 = db_row["rsi14"]
            vol_surge = db_row["rvol"]
            atr = db_row["atr"]
            as_of = db_row.get("as_of") or current_time_str
            data_source = f"PostgreSQL (As of {as_of})"
            last_updated = f"{as_of} • PostgreSQL"
        else:
            price = item["current_price"]
            change_pct = item["price_change_pct"]
            ema20 = sma50 = rsi14 = vol_surge = atr = np.nan
            data_source = "Baseline Reference"
            last_updated = f"{current_time_str} • Baseline"

        basis_criteria: List[TechnicalBasisItem] = []
        for b in item["basis_criteria"]:
            b_copy = dict(b)
            if np.isfinite(ema20) and np.isfinite(sma50) and "Moving Average" in b_copy["indicator"]:
                b_copy["status"] = f"Price (₹{price:,.2f}) vs 20 EMA (₹{ema20:,.2f}) & 50 SMA (₹{sma50:,.2f})"
                b_copy["detail"] = f"Latest NSE price (₹{price:,.2f}) tracked against 20-day EMA (₹{ema20:,.2f}) and 50-day SMA (₹{sma50:,.2f})."
            elif np.isfinite(rsi14) and "RSI" in b_copy["indicator"]:
                b_copy["status"] = f"RSI at {rsi14:.1f} — Momentum Zone"
                b_copy["detail"] = f"14-day Relative Strength Index on daily bars stands at {rsi14:.1f}."
            elif np.isfinite(vol_surge) and "Volume" in b_copy["indicator"]:
                b_copy["status"] = f"Relative Volume {vol_surge:.2f}x"
            basis_criteria.append(TechnicalBasisItem(**b_copy))

        trade_obj = (
            _build_trade_setup(price, atr)
            if (live or (db_row and db_row.get("price")))
            else TechnicalTradeSetup(**item["trade_setup"])
        )

        comp_score = (
            round(float(db_row["composite_score"]), 1)
            if (db_row and np.isfinite(db_row.get("composite_score", np.nan)))
            else None
        )
        comp_grade = db_row.get("composite_grade") if db_row else None

        results.append(
            TechnicalScrip(
                ticker=ticker,
                nse_symbol=item["nse_symbol"],
                name=item["name"],
                sector=item["sector"],
                exchange=item.get("exchange", "NSE"),
                current_price=price,
                price_change_pct=change_pct,
                technical_score=item["technical_score"],
                composite_score=comp_score,
                composite_grade=comp_grade or None,
                bullish_conviction=item["bullish_conviction"],
                chart_pattern=item["chart_pattern"],
                primary_basis_summary=item["primary_basis_summary"],
                basis_criteria=basis_criteria,
                trade_setup=trade_obj,
                news_catalyst_synergy=synergy_map.get(ticker) or item.get("news_catalyst_synergy"),
                recommendation_source="MarketCausal Curated + PostgreSQL",
                data_source=data_source,
                last_updated=last_updated,
            )
        )

    dynamic_picks = _dynamic_nifty500_recommendations(
        merged_uni, set(curated_tickers), synergy_map, limit=8
    )
    results.extend(sc for sc in dynamic_picks if sc.technical_score >= min_score)
    results.sort(key=lambda s: s.technical_score, reverse=True)
    return results


def get_scrip_technical_detail(
    ticker: str, events: list[dict[str, Any]] | None = None
) -> Optional[TechnicalScrip]:
    t = ticker.upper().strip().replace(".NS", "")
    for sc in get_all_bullish_scrips(min_score=0.0, events=events):
        if sc.ticker == t:
            return sc
    return None
