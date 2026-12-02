import numpy as np
import pandas as pd
import plotly.graph_objects as go
from langchain_core.tools import tool
from .base import (
    get_row, safe_float, fig_to_html, metric_row, make_result,
    append_as_of, resolve_ticker, get_stock_snapshot,
    _load_all, get_universe_tech, percentile_rank_series,
)


def _blend(parts: list) -> pd.Series:
    """Weighted mean of percentile-rank Series skipping NaN, weights renormalized."""
    idx = parts[0][1].index
    total = pd.Series(0.0, index=idx)
    wsum = pd.Series(0.0, index=idx)
    for w, s in parts:
        s = pd.to_numeric(s, errors="coerce")
        m = s.notna()
        total[m] += w * s[m]
        wsum[m] += w
    return (total / wsum).where(wsum > 0)


# Weights of the blended composite score. Shared with the Quant page
# (tools/quant.py) so the sidebar analysis and that dashboard always agree.
FACTOR_WEIGHTS = {
    "Value": 0.25,
    "Quality": 0.25,
    "Growth": 0.20,
    "Momentum": 0.20,
    "Volume": 0.10,
}


def grade_for(score: float) -> str:
    """Letter grade for a 0-100 composite score."""
    if not np.isfinite(score):
        return "N/A"
    for cutoff, grade in ((80, "A+"), (70, "A"), (60, "B+"), (50, "B"),
                          (40, "C+"), (30, "C")):
        if score >= cutoff:
            return grade
    return "D"


def _universe_factor_frame() -> pd.DataFrame:
    """Compute cross-sectional factor percentiles and composite score for all tickers."""
    df = _load_all()
    pe = pd.to_numeric(df["trailingPE"], errors="coerce")
    inv_pe = (1 / pe).where(pe.abs() > 0)
    r_value = percentile_rank_series(inv_pe)

    roe = pd.to_numeric(df["returnOnEquity"], errors="coerce")
    pm = pd.to_numeric(df["profitMargins"], errors="coerce")
    r_quality = _blend([(0.5, percentile_rank_series(roe)),
                        (0.5, percentile_rank_series(pm))])

    eg = pd.to_numeric(df["earningsGrowth"], errors="coerce")
    rg = pd.to_numeric(df["revenueGrowth"], errors="coerce")
    r_growth = _blend([(0.6, percentile_rank_series(eg)),
                       (0.4, percentile_rank_series(rg))])

    try:
        uni = get_universe_tech().reindex(df.index)
        r_momentum = percentile_rank_series(pd.to_numeric(uni["RETURN_60D"], errors="coerce"))
        r_volume = percentile_rank_series(pd.to_numeric(uni["CMF_20"], errors="coerce"))
    except Exception:
        r_momentum = pd.Series(np.nan, index=df.index)
        r_volume = pd.Series(np.nan, index=df.index)

    composite = _blend([
        (FACTOR_WEIGHTS["Value"], r_value),
        (FACTOR_WEIGHTS["Quality"], r_quality),
        (FACTOR_WEIGHTS["Growth"], r_growth),
        (FACTOR_WEIGHTS["Momentum"], r_momentum),
        (FACTOR_WEIGHTS["Volume"], r_volume),
    ]) * 100

    return pd.DataFrame({
        "composite_score": composite,
        "Value": r_value,
        "Quality": r_quality,
        "Growth": r_growth,
        "Momentum": r_momentum,
        "Volume": r_volume,
    }, index=df.index)


def compute_universe_scores() -> pd.DataFrame:
    """Return composite_score, composite_grade, and factor percentiles per ticker."""
    frame = _universe_factor_frame()
    frame["composite_grade"] = [grade_for(safe_float(v)) for v in frame["composite_score"]]
    return frame


def compute_factors(ticker: str) -> dict:
    """Cross-sectional factor percentiles + blended composite score for a ticker.

    Pure data (no tool formatting) so composite_analysis and build_quant_payload
    can both render it. Returns {"ticker", "composite", "grade", "factors"} where
    factors holds 0..1 percentile ranks (NaN when the input is missing) and
    composite is a 0..100 score.
    """
    frame = _universe_factor_frame()
    ticker = resolve_ticker(ticker.upper().strip())
    if ticker not in frame.index:
        raise ValueError(f"Ticker '{ticker}' not found in Nifty 500 data.")

    row = frame.loc[ticker]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    score = safe_float(row.get("composite_score", np.nan))
    factors = {
        "Value": safe_float(row.get("Value", np.nan)),
        "Quality": safe_float(row.get("Quality", np.nan)),
        "Growth": safe_float(row.get("Growth", np.nan)),
        "Momentum": safe_float(row.get("Momentum", np.nan)),
        "Volume": safe_float(row.get("Volume", np.nan)),
    }
    return {"ticker": ticker, "composite": score, "grade": grade_for(score),
            "factors": factors}


@tool
def composite_analysis(ticker: str) -> dict:
    """Multi-Factor Composite Score — cross-sectional percentile ranks across all 500 stocks.
    Score = (0.25*Value + 0.25*Quality + 0.20*Growth + 0.20*Momentum + 0.10*Volume) * 100,
    where Value = rank(1/trailingPE), Quality = 0.5*rank(ROE)+0.5*rank(profitMargins),
    Growth = 0.6*rank(earningsGrowth)+0.4*rank(revenueGrowth), Momentum = rank(RETURN_60D),
    Volume = rank(CMF_20); rank = #{x_j <= x_i} / N in [0,1]."""
    result = compute_factors(ticker)
    ticker = result["ticker"]
    score = result["composite"]
    grade = result["grade"]
    factors = result["factors"]
    # Display metrics only — the factor ranks above come from the full universe.
    row = get_row(ticker)
    rv = factors["Value"]
    rq = factors["Quality"]
    rgk = factors["Growth"]
    rm = factors["Momentum"]
    rvv = factors["Volume"]

    def _pct(v):
        return v * 100 if np.isfinite(v) else np.nan

    pe_val = safe_float(row.get("trailingPE"))
    roe_val = safe_float(row.get("returnOnEquity"))
    snap = get_stock_snapshot(ticker) or {}
    ret60_val = safe_float(snap.get("RETURN_60D")) if "RETURN_60D" in snap else safe_float(row.get("RETURN_60D"))
    w52 = safe_float(row.get("52WeekChange"))

    metrics = [
        metric_row("Composite Score", score),
        metric_row("Grade", grade),
        metric_row("Value Percentile (1/PE)", _pct(rv), "pct"),
        metric_row("Quality Percentile", _pct(rq), "pct"),
        metric_row("Growth Percentile", _pct(rgk), "pct"),
        metric_row("Momentum Percentile (60D)", _pct(rm), "pct"),
        metric_row("Volume Percentile (CMF)", _pct(rvv), "pct"),
        metric_row("Trailing P/E", pe_val, "ratio"),
        metric_row("ROE", roe_val * 100 if np.isfinite(roe_val) else np.nan, "pct"),
        metric_row("60D Return", ret60_val * 100 if np.isfinite(ret60_val) else np.nan, "pct"),
        metric_row("52W Change", w52 * 100 if np.isfinite(w52) else np.nan, "pct"),
    ]

    cats = ["Value", "Quality", "Growth", "Momentum", "Volume"]
    vals = [_pct(v) if np.isfinite(v) else 0 for v in [rv, rq, rgk, rm, rvv]]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=vals + [vals[0]], theta=cats + [cats[0]], fill="toself",
        fillcolor="rgba(122,92,255,0.15)", line=dict(color="#7a5cff"), name=ticker,
    ))
    fig.update_layout(
        title=f"{ticker} — Factor Percentiles vs Nifty 500 ({grade})",
        polar=dict(bgcolor="#0e0e16",
                   radialaxis=dict(range=[0, 100], gridcolor="#1e1e2e"),
                   angularaxis=dict(gridcolor="#1e1e2e")),
        showlegend=False,
    )

    summary = [f"Composite Score: {score:.0f}/100 — Grade {grade}" if np.isfinite(score)
               else "Composite score unavailable for this ticker."]
    available = {k: v for k, v in factors.items() if np.isfinite(v)}
    if available:
        strongest = max(available.items(), key=lambda x: x[1])
        weakest = min(available.items(), key=lambda x: x[1])
        summary.append(f"Strongest factor: {strongest[0]} ({strongest[1] * 100:.0f}th percentile).")
        summary.append(f"Weakest factor: {weakest[0]} ({weakest[1] * 100:.0f}th percentile).")
    missing = [k for k, v in factors.items() if not np.isfinite(v)]
    if missing:
        summary.append("Missing inputs (weights redistributed): " + ", ".join(missing) + ".")
    if np.isfinite(score):
        if score >= 70:
            summary.append("Top-30% multi-factor profile — strong investment candidate.")
        elif score >= 50:
            summary.append("Middle-of-pack profile — mixed signals across factors.")
        else:
            summary.append("Bottom-half composite score — multiple factors below average.")

    return make_result(
        metrics, fig_to_html(fig),
        append_as_of(summary, row, fields=["trailingPE", "returnOnEquity"]),
    )
