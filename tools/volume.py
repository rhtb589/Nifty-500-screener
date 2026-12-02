import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
from langchain_core.tools import tool
from .base import (
    get_row, safe_float, fig_to_html, metric_row, make_result, append_as_of,
    get_stock_snapshot, get_universe_tech, percentile_rank, _read_stock_history,
    resolve_ticker, check_row, verdict_from_checks, to_date_list, to_num_list,
)


@tool
def volume_analysis(ticker: str) -> dict:
    """Volume Anomaly & Accumulation (hybrid — own history + universe cross-section).
    RVOL_10 = Volume / mean(Volume, last 10 bars); CMF_20 = Chaikin Money Flow.
    P_CMF = percentile rank of this stock's CMF_20 across all 500 stocks.
    Institutional Accumulation = (RVOL_10 >= 1.8) and (CMF_20 > 0.08)
        and (Close > VWAP) and (P_CMF >= 0.70)."""
    row = get_row(ticker)
    snap = get_stock_snapshot(ticker) or {}

    csv_price = safe_float(row.get("currentPrice"))
    close = safe_float(snap.get("Close"), csv_price)
    vwap = safe_float(snap.get("VWAP"))
    rvol10 = safe_float(snap.get("RVOL_10"))
    cmf = safe_float(snap.get("CMF_20"))
    mfi = safe_float(snap.get("MFI_14"))

    universe_cmf = None
    p_cmf = np.nan
    try:
        universe_cmf = get_universe_tech()["CMF_20"]
        p_cmf = percentile_rank(cmf, universe_cmf)
    except Exception:
        pass

    close_above_vwap = None
    if np.isfinite(close) and np.isfinite(vwap):
        close_above_vwap = close > vwap

    c_rvol = None if not np.isfinite(rvol10) else (rvol10 >= 1.8)
    c_cmf = None if not np.isfinite(cmf) else (cmf > 0.08)
    c_vwap = close_above_vwap
    c_p = None if not np.isfinite(p_cmf) else (p_cmf >= 0.70)
    verdict = verdict_from_checks(
        [c_rvol, c_cmf, c_vwap, c_p],
        pass_text="INSTITUTIONAL ACCUMULATION",
        fail_text="NO ACCUMULATION SIGNAL",
    )

    n_universe = int(universe_cmf.dropna().shape[0]) if universe_cmf is not None else 0

    metrics = [
        metric_row("Close", close, "price"),
        metric_row("VWAP", vwap, "price"),
        metric_row("RVOL (10-day)", rvol10),
        metric_row("CMF (20)", cmf),
        metric_row("MFI (14)", mfi),
        metric_row("CMF Percentile (Nifty 500)", p_cmf * 100 if np.isfinite(p_cmf) else np.nan, "pct"),
        metric_row("Universe Size", n_universe),
        check_row("Check: RVOL_10 >= 1.8", c_rvol),
        check_row("Check: CMF_20 > 0.08", c_cmf),
        check_row("Check: Close > VWAP", c_vwap),
        check_row("Check: CMF Pct >= 70%", c_p),
        metric_row("Accumulation Flag", verdict),
    ]

    key = resolve_ticker(ticker)
    hist = _read_stock_history(key)
    if hist is not None and len(hist) >= 2 and "Close" in hist.columns:
        dates = to_date_list(hist.index)
        fig = make_subplots(
            rows=3, cols=1, shared_xaxes=True,
            row_heights=[0.4, 0.3, 0.3], vertical_spacing=0.08,
            subplot_titles=(
                f"{key} — Close vs VWAP",
                "Relative Volume (RVOL 10D)",
                "Chaikin Money Flow (CMF 20)",
            ),
        )
        fig.add_trace(go.Scatter(
            x=dates, y=to_num_list(hist["Close"]),
            mode="lines", name="Close", line=dict(color="#e4e6ef", width=1.6),
        ), row=1, col=1)
        if "VWAP" in hist.columns:
            vw = to_num_list(hist["VWAP"])
            if any(v is not None for v in vw):
                fig.add_trace(go.Scatter(
                    x=dates, y=vw, mode="lines", name="VWAP",
                    line=dict(color="#00d2ff", width=1.3),
                ), row=1, col=1)
        if "RVOL_10" in hist.columns:
            rv = to_num_list(hist["RVOL_10"])
            if any(v is not None for v in rv):
                rv_colors = ["#6bcb77" if (v is not None and v >= 1.8) else "#7a5cff" for v in rv]
                fig.add_trace(go.Bar(
                    x=dates, y=rv, name="RVOL (10D)", marker_color=rv_colors, opacity=0.85,
                ), row=2, col=1)
                fig.add_hline(y=1.8, line_dash="dash", line_color="#6bcb77", line_width=0.9, row=2, col=1)
                fig.add_hline(y=1.0, line_dash="dot", line_color="#555", line_width=0.7, row=2, col=1)
        if "CMF_20" in hist.columns:
            cm = to_num_list(hist["CMF_20"])
            if any(v is not None for v in cm):
                fig.add_trace(go.Scatter(
                    x=dates, y=cm, mode="lines", name="CMF (20)",
                    line=dict(color="#ffd93d", width=1.5),
                ), row=3, col=1)
                fig.add_hline(y=0.08, line_dash="dash", line_color="#6bcb77", line_width=0.9, row=3, col=1)
                fig.add_hline(y=0.0, line_color="#555", line_width=0.7, row=3, col=1)

        fig.update_layout(
            template="plotly_dark", paper_bgcolor="#12121a", plot_bgcolor="#0e0e16",
            font=dict(color="#e0e0e0", family="Segoe UI, system-ui, sans-serif"),
            height=540, margin=dict(l=50, r=20, t=44, b=30),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        fig.update_xaxes(gridcolor="#1a1a28")
        fig.update_yaxes(gridcolor="#1a1a28", autorange=True)
        fig.update_yaxes(title_text="Price (\u20B9)", row=1, col=1)
        fig.update_yaxes(title_text="RVOL", row=2, col=1)
        fig.update_yaxes(title_text="CMF", row=3, col=1)
        chart_html = pio.to_html(fig, full_html=False, include_plotlyjs=False)
    else:
        labels = ["RVOL >= 1.8", "CMF > 0.08", "Close > VWAP", "CMF Pct >= 70%"]
        checks = [c_rvol, c_cmf, c_vwap, c_p]
        actuals = [
            f"{rvol10:.2f}x" if np.isfinite(rvol10) else "N/A",
            f"{cmf:+.3f}" if np.isfinite(cmf) else "N/A",
            (f"{close:,.0f} vs {vwap:,.0f}" if np.isfinite(close) and np.isfinite(vwap) else "N/A"),
            (f"{p_cmf * 100:.0f}%" if np.isfinite(p_cmf) else "N/A"),
        ]
        values = [1.0 if c is True else 0.0 if c is False else np.nan for c in checks]
        colors = ["#6bcb77" if c is True else "#ff6b6b" if c is False else "#7a5cff" for c in checks]

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=labels, y=[v if np.isfinite(v) else None for v in values],
            marker_color=colors,
            text=[f"{a} — {'PASS' if c is True else 'FAIL' if c is False else 'N-A'}"
                  for a, c in zip(actuals, checks)],
            textposition="outside",
        ))
        fig.update_layout(
            title=f"{ticker} — Accumulation Conditions (1 = met)",
            yaxis=dict(range=[0, 1.35], showticklabels=False),
            showlegend=False,
        )
        chart_html = fig_to_html(fig)

    summary = [f"Verdict: {verdict}"]
    if np.isfinite(rvol10):
        if rvol10 >= 1.8:
            summary.append(f"RVOL of {rvol10:.2f}x >= 1.8 — volume surge above the 10-day norm.")
        else:
            summary.append(f"RVOL of {rvol10:.2f}x < 1.8 — no significant volume expansion.")
    else:
        summary.append("RVOL_10 unavailable — no 10-day volume history for this ticker.")
    if np.isfinite(cmf):
        summary.append(
            f"CMF_20 of {cmf:+.3f} {'>' if cmf > 0.08 else '<='} 0.08 — "
            f"{'buying pressure' if cmf > 0.08 else 'money flow not constructive'}."
        )
    if np.isfinite(p_cmf):
        summary.append(f"CMF ranks in the {p_cmf * 100:.0f}th percentile of the Nifty 500 universe.")
    if np.isfinite(close) and np.isfinite(vwap):
        summary.append(
            f"Close {'above' if close > vwap else 'below'} VWAP — "
            f"{'buyers in control intraday' if close > vwap else 'weakness vs volume-weighted average price'}."
        )
    if np.isfinite(mfi):
        if mfi > 50:
            summary.append(f"MFI of {mfi:.1f} — positive money flow momentum.")
        elif mfi < 30:
            summary.append(f"MFI of {mfi:.1f} — oversold money flow, potential reversal watch.")
        else:
            summary.append(f"MFI of {mfi:.1f} — neutral money flow.")

    return make_result(metrics, chart_html, append_as_of(summary, row, fields=[]))
