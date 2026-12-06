import os
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

from .db import (
    is_db_configured,
    load_all_latest_stock_prices,
    load_fundamentals_df,
    load_latest_stock_price_row,
    load_snapshot_df,
    load_stock_prices_df,
    save_snapshot_df,
)
from .financials import (
    statement_metrics, derived_labels,
    reset_caches as _reset_financial_caches,
)

CSV_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "nifty_500_data.csv")
STOCK_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "stock_data")
SNAPSHOT_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "latest_snapshot.csv")

_fund_data = None
_all_data = None
_history_cache: dict = {}
_universe_tech = None
_shortname_map: dict | None = None


def reset_caches():
    """Drop every in-memory CSV cache.

    Called by POST /api/reload after scheduler.py rewrites the data files,
    so the long-running app serves the fresh fundamentals/technicals
    without a process restart.
    """
    global _fund_data, _all_data, _universe_tech, _shortname_map, _enriched_universe
    _fund_data = None
    _all_data = None
    _universe_tech = None
    _shortname_map = None
    _enriched_universe = None
    _history_cache.clear()
    _overview_hist_cache.clear()
    _full_hist_cache.clear()
    _reset_financial_caches()


def _load_fundamentals():
    """Raw fundamentals from PostgreSQL (or nifty_500_data.csv fallback).

    Source of truth for build_snapshot(); also the last-resort fallback for
    _load_all() when the scanning snapshot cannot be read or built.
    """
    global _fund_data
    if _fund_data is None:
        if is_db_configured():
            df = load_fundamentals_df()
            if (df is None or df.empty) and os.environ.get("PG_AUTO_SEED", "1") == "1":
                from migrate_to_postgres import ensure_seeded
                ensure_seeded()
                df = load_fundamentals_df()
            if df is not None and not df.empty:
                _fund_data = df
                return _fund_data
        _fund_data = pd.read_csv(CSV_PATH, index_col=0)
    return _fund_data


def _load_all():
    """Scanning/analysis universe from latest_snapshot.csv, indexed by Ticker.

    The snapshot carries fundamentals + latest technicals + derived columns,
    so every analysis tool reading through this helper (get_row, peer
    universes, cross-sectional ranks) sees the new CSV data.
    """
    global _all_data
    if _all_data is None:
        try:
            uni = get_enriched_universe()
            _all_data = uni.set_index("Ticker") if "Ticker" in uni.columns else uni.copy()
        except Exception:
            _all_data = _load_fundamentals()
    return _all_data


def resolve_ticker(ticker: str) -> str:
    """Map a shortName (what the dropdown/LLM sends) or a symbol to the
    canonical ticker key used by the CSV index and stock_data filenames.

    "ABB INDIA LIMITED" -> "ABB.NS"; "abb.ns"/"ABB.NS" pass through.
    Unknown inputs are returned unchanged (callers decide how to fail).
    """
    global _shortname_map
    name = str(ticker).strip()
    if not name:
        return name
    if _shortname_map is None:
        df = _load_all()
        try:
            _shortname_map = {
                str(s).lower(): str(i) for s, i in zip(df["shortName"], df.index)
            }
        except Exception:
            _shortname_map = {}
    hit = _shortname_map.get(name.lower())
    if hit:
        return hit
    df = _load_all()
    if name in df.index:
        return name
    upper = name.upper()
    return upper if upper in df.index else name


def get_ticker_list():
    df = _load_all()
    if "shortName" not in df.columns:
        return []
    names = (
        df["shortName"].dropna().astype(str).str.strip()
    )
    return sorted(n for n in names if n and n.lower() != "nan")


def get_ticker_options() -> list[dict]:
    """Search options for the UI ticker dropdown.

    Returns {"symbol", "name"} sorted by display name, so the frontend can
    match either a symbol (TCS.NS) or a company name (TATA CONSULTANCY...).
    """
    df = _load_all()
    if "shortName" in df.columns:
        names = df["shortName"].fillna("").astype(str).str.strip()
    else:
        names = pd.Series("", index=df.index, dtype=object)
    options = []
    for symbol, name in zip(df.index.astype(str), names):
        display = name if name and name.lower() != "nan" else symbol
        options.append({"symbol": symbol, "name": display})
    options.sort(key=lambda o: (o["name"].lower(), o["symbol"]))
    return options


def _is_missing(val) -> bool:
    """True when a snapshot cell holds no usable number (NaN / None / '')."""
    if val is None:
        return True
    if isinstance(val, str) and not val.strip():
        return True
    return not np.isfinite(safe_float(val))


def apply_statement_fallback(row: pd.Series, ticker: str) -> pd.Series:
    """Fill NaN fundamental fields from the ticker's statements under data/.

    Snapshot values always win — only empty cells are filled. Filled keys are
    recorded in row.attrs["_derived"] so append_as_of() can disclose them.
    """
    row = row.copy()
    price = safe_float(row.get("currentPrice"))
    if not np.isfinite(price):
        price = safe_float(row.get("regularMarketPrice"))
    market_cap = safe_float(row.get("marketCap"))
    ev = safe_float(row.get("enterpriseValue"))

    # P/E is derivable from the TTM EPS the snapshot already carries
    # (trailingPE is blank for a few tickers while trailingEps is present).
    if _is_missing(row.get("trailingPE")) and np.isfinite(price):
        eps = safe_float(row.get("trailingEps"))
        if np.isfinite(eps) and eps > 0:
            row["trailingPE"] = price / eps

    values, filled = statement_metrics(
        ticker, price=price, market_cap=market_cap, enterprise_value=ev,
    )
    if not filled:
        return row

    newly = []
    for key, val in values.items():
        if _is_missing(row.get(key)):
            row[key] = val
            newly.append(key)
    if newly:
        row.attrs["_derived"] = newly
    return row


def get_row(ticker: str) -> pd.Series:
    df = _load_all()
    key = resolve_ticker(ticker)
    if key not in df.index:
        raise ValueError(f"Ticker '{ticker}' not found in Nifty 500 data.")
    row = df.loc[key]
    # Duplicate index entries make .loc return a DataFrame, which breaks every
    # downstream `row.get(...) or ...` truthiness check.
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    return apply_statement_fallback(row.copy(), key)


def safe_float(val, default=np.nan):
    try:
        v = float(val)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


# Comprehensive list of all technical indicators available in stock_data/*.csv
TECH_SNAPSHOT_COLS = [
    # Price & Volume
    "Open", "High", "Low", "Close", "Volume", "VWAP",
    # Moving Averages
    "SMA_20", "SMA_50", "SMA_100", "SMA_200",
    "EMA_20", "EMA_50", "EMA_100", "EMA_200",
    "WMA_20", "WMA_50",
    "DEMA_20", "DEMA_50",
    "TEMA_20", "TEMA_50",
    "HMA_20", "HMA_50",
    "KAMA_10",
    "VWMA_20", "VWMA_50",
    "MIDPOINT_2", "MIDPOINT_14",
    "MIDPRICE_14",
    # Momentum Oscillators
    "RSI_14",
    "MACD_12_26_9", "MACDh_12_26_9", "MACDs_12_26_9",
    "STOCHk_14_3_3", "STOCHd_14_3_3", "STOCHh_14_3_3",
    "STOCHRSIk_14_14_3_3", "STOCHRSId_14_14_3_3",
    "WILLR_14",
    "ROC_10", "ROC_20",
    "MOM_10",
    "CCI_20",
    "fisher", "fisher_trigger",
    "TRIX_18_9", "TRIXs_18_9",
    # Volatility & Bands
    "ATR_14", "TR",
    "BBL_20_2.0_2.0", "BBM_20_2.0_2.0", "BBU_20_2.0_2.0", "BBB_20_2.0_2.0", "BBP_20_2.0_2.0",
    "KCLe_20_2", "KCBe_20_2", "KCUe_20_2",
    "DCL_20_20", "DCM_20_20", "DCU_20_20",
    "UI_14",
    "HIST_VOL_20",
    # Volume Indicators
    "OBV", "MFI_14", "CMF_20", "ADOSC_3_10",
    "VWAP", "PVT", "NVI", "PVO_12_26_9", "PVOh_12_26_9", "PVOs_12_26_9", "RVOL_10",
    # Statistical
    "ZSCORE_20", "STDEV_20", "VARIANCE_20", "MEDIAN_20", "QUANTILE_20",
    "SKEW_20", "KURT_20", "CORRELATION_20", "COVARIANCE_20",
    "LINREG_20", "SLOPE_20", "ENTROPY_10", "MAD_30",
    # Returns
    "RETURN_1D", "RETURN_5D", "RETURN_20D", "RETURN_60D", "RETURN_120D", "RETURN_252D",
    "LOG_RETURN", "QOQ_RETURN", "QOQ_VOLUME_GROWTH", "QOQ_VOLATILITY", "QOQ_HL_RANGE",
    # Channels (duplicated above for backwards compatibility)
    "KCLe_20_2", "KCBe_20_2", "KCUe_20_2",
    "DCL_20_20", "DCM_20_20", "DCU_20_20",
    # Volume/Flow (duplicated above for backwards compatibility)
    "RVOL_10", "CMF_20", "MFI_14", "VWAP",
    # Bands (duplicated above for backwards compatibility)
    "BBU_20_2.0_2.0", "BBL_20_2.0_2.0", "BBP_20_2.0_2.0",
]

# Technical columns retired from compute_indicators.py — no longer produced
# by the indicator pass, but still present (stale) in nifty_500_data.csv from
# an earlier merge. build_snapshot must keep dropping them at merge time,
# otherwise they leak back into latest_snapshot.csv with old values.
RETIRED_TECH_COLS = [
    "ZLMA_20", "ZLMA_50", "MCGD_14", "ALMA_10",
    "AO_5_34", "UO_7_14_28",
    "FISHERT_9_1", "FISHERTs_9_1",
    "COPPOCK_10_14_11", "BULLP_13", "BEARP_13",
    "RVGI_14_4", "RVGIs_14_4",
    "ACCBL_20", "ACCBM_20", "ACCBU_20",
    "AD", "EFI_13",
    "SQZ_20_2_20_1.5", "SQZ_ON", "SQZ_OFF", "SQZ_NO",
    "SQZPRO_20_2_20_2.0_1.5_1.0", "SQZPRO_ON_WIDE", "SQZPRO_ON_NORMAL",
    "SQZPRO_ON_NARROW", "SQZPRO_OFF", "SQZPRO_NO",
]


def _read_tail_row(path: str, wanted: set | None = None) -> dict | None:
    """Read only the header and last data line of a CSV (fast; no pandas parse)."""
    try:
        with open(path, "rb") as f:
            header_line = f.readline().decode("utf-8", "replace")
            if not header_line:
                return None
            f.seek(0, 2)
            end = f.tell()
            f.seek(max(0, end - 131072))
            chunk = f.read().decode("utf-8", "replace")
    except OSError:
        return None
    cols = header_line.rstrip("\r\n").split(",")
    lines = [l for l in chunk.split("\n") if l.strip()]
    if not lines:
        return None
    vals = lines[-1].rstrip("\r").split(",")
    if len(vals) != len(cols):
        return None
    if wanted is None:
        return {c: v for c, v in zip(cols, vals) if c}
    return {c: v for c, v in zip(cols, vals) if c in wanted}


def _snapshot_tech_row(ticker: str) -> dict | None:
    """Technical columns for `ticker` read from the scanning snapshot row.

    Fallback for get_stock_snapshot() when the per-stock history file is
    unavailable (e.g. shortName input after resolve, or a missing CSV).
    """
    try:
        uni = get_enriched_universe()
    except Exception:
        return None
    if "Ticker" not in uni.columns:
        return None
    match = uni[uni["Ticker"].astype(str) == ticker]
    if match.empty:
        return None
    row = match.iloc[0]
    return {c: safe_float(row.get(c)) for c in TECH_SNAPSHOT_COLS if c in uni.columns}


def get_stock_snapshot(ticker: str, cols: list = None) -> dict | None:
    """Last bar of stock price/indicator history for technical columns (cached).

    Accepts a shortName or a .NS symbol. Reads from PostgreSQL stock_prices
    when configured (or stock_data/*.csv), falling back to the snapshot row
    only when per-stock history is unavailable.
    """
    ticker = resolve_ticker(ticker).upper().strip()
    if ticker not in _history_cache:
        raw = None
        if is_db_configured():
            raw = load_latest_stock_price_row(ticker)
        else:
            path = os.path.join(STOCK_DATA_DIR, f"{ticker}.csv")
            raw = _read_tail_row(path, None) if os.path.exists(path) else None
        if raw:
            parsed = {}
            for c, v in raw.items():
                if c == "Date":
                    continue
                parsed[c] = safe_float(v)
            _history_cache[ticker] = parsed
        else:
            _history_cache[ticker] = _snapshot_tech_row(ticker)
    snap = _history_cache[ticker]
    if snap is None:
        return None
    if cols:
        return {c: snap.get(c, np.nan) for c in cols}
    return dict(snap)


def get_universe_tech() -> pd.DataFrame:
    """Last-row CMF_20 / RETURN_60D for the whole universe, indexed by ticker (cached).

    Prefers the cached enriched snapshot and falls back to PostgreSQL
    stock_prices (or per-file tail reads) if the snapshot lacks these columns.
    """
    global _universe_tech
    if _universe_tech is None:
        wanted = ["CMF_20", "RETURN_60D"]
        df = None
        try:
            uni = get_enriched_universe()
            if "Ticker" in uni.columns and all(c in uni.columns for c in wanted):
                df = (
                    uni.set_index("Ticker")[wanted]
                    .apply(pd.to_numeric, errors="coerce")
                )
        except Exception:
            df = None
        if df is None:
            rows = {}
            if is_db_configured():
                latest_all = load_all_latest_stock_prices()
                for tk, raw in latest_all.items():
                    rows[tk] = {c: safe_float(raw.get(c)) for c in wanted}
            else:
                try:
                    names = sorted(n for n in os.listdir(STOCK_DATA_DIR) if n.endswith(".csv"))
                except OSError:
                    names = []
                for name in names:
                    raw = _read_tail_row(os.path.join(STOCK_DATA_DIR, name), set(wanted))
                    if not raw:
                        continue
                    rows[name[:-4]] = {c: safe_float(raw.get(c)) for c in wanted}
            df = pd.DataFrame.from_dict(rows, orient="index")
        _universe_tech = df
    return _universe_tech


def percentile_rank(value, series) -> float:
    """Empirical percentile rank of value within series: #{x_j <= x} / N (0..1)."""
    v = safe_float(value)
    s = pd.to_numeric(pd.Series(list(series)), errors="coerce").dropna()
    if not np.isfinite(v) or s.empty:
        return np.nan
    return float((s <= v).sum() / len(s))


def percentile_rank_series(series) -> pd.Series:
    """Percentile rank of every value in series (0..1); NaN stays NaN."""
    s = pd.to_numeric(series, errors="coerce")
    return s.rank(pct=True)


def append_as_of(summary: list, row, fields=None) -> list:
    """Append 'Data as of <date>' to an analysis summary when the row carries
    an As_of value from latest_snapshot.csv. Returns the summary unchanged
    otherwise. Accepts a pandas Series or any mapping with .get().

    Also discloses metrics that were derived from the statements in data/
    because the snapshot left them empty (see apply_statement_fallback).
    `fields` narrows the note to the row keys the caller actually displays;
    None lists every derived key on the row."""
    try:
        v = row.get("As_of")
    except AttributeError:
        v = None
    s = "" if v is None else str(v).strip()
    if s and s.lower() not in ("nan", "nat", "none"):
        summary.append(f"Data as of {s}")
    derived = list(getattr(row, "attrs", {}).get("_derived") or [])
    if fields is not None:
        wanted = set(fields)
        derived = [k for k in derived if k in wanted]
    if derived:
        labels = derived_labels(derived)
        summary.append(
            "Derived from statements in data/ (missing in snapshot): "
            + ", ".join(labels) + "."
        )
    return summary


def check_row(label: str, ok) -> dict:
    """Metric row rendering a condition as PASS / FAIL / N-A."""
    state = "PASS" if ok is True else "FAIL" if ok is False else "N-A"
    return {"label": label, "value": state}


def verdict_from_checks(checks: list, pass_text: str, fail_text: str,
                        n_a_text: str = "Insufficient data") -> str:
    """Combine boolean/None checks: any False -> fail, else any None -> N-A, else pass."""
    if any(c is False for c in checks):
        return fail_text
    if any(c is None for c in checks):
        return n_a_text
    if all(c is True for c in checks):
        return pass_text
    return n_a_text


def fig_to_html(fig) -> str:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#12121a",
        plot_bgcolor="#0e0e16",
        font=dict(color="#e0e0e0", family="Segoe UI, system-ui, sans-serif"),
        margin=dict(l=40, r=20, t=50, b=40),
        height=350,
    )
    return pio.to_html(fig, full_html=False, include_plotlyjs=False)


def format_inr(value: float) -> str:
    """Format an INR amount using Indian numbering (L Cr / Cr / L)."""
    if not np.isfinite(value):
        return "--"
    sign = "-" if value < 0 else ""
    a = abs(value)
    if a >= 1e12:
        return f"{sign}\u20B9{a / 1e12:.2f}L Cr"
    if a >= 1e7:
        return f"{sign}\u20B9{a / 1e7:,.2f} Cr"
    if a >= 1e5:
        return f"{sign}\u20B9{a / 1e5:.2f} L"
    return f"{sign}\u20B9{a:,.2f}"


def metric_row(label: str, value, fmt: str = "") -> dict:
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if fmt == "pct":
            display = f"{value:.2f}%" if np.isfinite(value) else "--"
        elif fmt == "inr":
            display = format_inr(value)
        elif fmt == "price":
            display = f"\u20B9{value:,.2f}" if np.isfinite(value) else "--"
        elif fmt == "ratio":
            display = f"{value:.2f}x" if np.isfinite(value) else "--"
        else:
            display = f"{value:.2f}" if np.isfinite(value) else "--"
    else:
        display = str(value) if value else "--"
    return {"label": label, "value": display}


def make_result(metrics: list[dict], chart_html: str = "", summary: list[str] = None):
    return {
        "metrics": metrics,
        "chart": chart_html,
        "summary": summary or [],
    }


_overview_hist_cache: dict = {}
_full_hist_cache: dict = {}


def _read_stock_history(ticker: str) -> pd.DataFrame | None:
    """Full indicator & OHLCV history from PostgreSQL (or stock_data CSV)."""
    ticker = resolve_ticker(ticker).upper().strip()
    if ticker not in _full_hist_cache:
        df = None
        if is_db_configured():
            try:
                loaded = load_stock_prices_df(ticker)
                if loaded is not None and len(loaded) >= 2:
                    df = loaded.sort_index()
            except Exception:
                df = None
        else:
            path = os.path.join(STOCK_DATA_DIR, f"{ticker}.csv")
            if os.path.exists(path):
                try:
                    loaded = pd.read_csv(path, index_col=0, parse_dates=True)
                    if len(loaded) >= 2:
                        df = loaded.sort_index()
                except (OSError, ValueError):
                    df = None
        _full_hist_cache[ticker] = df
    return _full_hist_cache[ticker]


def get_indicator_names(ticker: str) -> list[str]:
    """Return every numeric indicator column available in stock_data/{ticker}.csv."""
    hist = _read_stock_history(ticker)
    if hist is None or hist.empty:
        return []
    exclude = {"Dividends", "Stock Splits"}
    cols = []
    for c in hist.columns:
        if c in exclude:
            continue
        s = pd.to_numeric(hist[c], errors="coerce")
        if s.notna().any():
            cols.append(str(c))
    return cols


def get_indicator_series(ticker: str, cols: list[str] | None = None) -> dict:
    """Return full time-series arrays from stock_data/{ticker}.csv for given columns."""
    key = resolve_ticker(ticker).upper().strip()
    hist = _read_stock_history(key)
    if hist is None or hist.empty:
        raise ValueError(f"No historical dataset found in stock_data for '{ticker}'.")

    available = get_indicator_names(key)
    if not cols:
        cols = ["RSI_14"] if "RSI_14" in available else available[:1]
    selected = [c for c in cols if c in hist.columns]
    if not selected:
        raise ValueError(f"Indicator(s) {cols} not found in stock_data for '{key}'.")

    dates = []
    for ts in hist.index:
        try:
            dates.append(pd.to_datetime(ts).strftime("%Y-%m-%d"))
        except (TypeError, ValueError):
            dates.append(str(ts))

    series = {}
    for c in selected:
        vals = pd.to_numeric(hist[c], errors="coerce")
        series[c] = [round(float(v), 4) if np.isfinite(safe_float(v)) else None for v in vals]

    return {
        "ticker": key,
        "dates": dates,
        "available": available,
        "series": series,
    }


def _read_history_tail(ticker: str, rows: int = 253) -> pd.DataFrame | None:
    """Last `rows` bars of stock price/indicator history (cached).

    Accepts a shortName or a .NS symbol (resolved to the canonical key).
    """
    ticker = resolve_ticker(ticker).upper().strip()
    if ticker not in _overview_hist_cache:
        df = None
        if is_db_configured():
            try:
                loaded = load_stock_prices_df(ticker, tail_rows=rows)
                if loaded is not None and len(loaded) >= 2:
                    df = loaded
            except Exception:
                df = None
        else:
            path = os.path.join(STOCK_DATA_DIR, f"{ticker}.csv")
            if os.path.exists(path):
                try:
                    loaded = pd.read_csv(path, index_col=0, parse_dates=True)
                    if len(loaded) >= 2:
                        df = loaded.tail(rows)
                except (OSError, ValueError):
                    df = None
        _overview_hist_cache[ticker] = df
    return _overview_hist_cache[ticker]


def get_stock_overview(ticker: str) -> dict:
    row = get_row(ticker)
    hist = _read_history_tail(ticker)

    price = prev_close = day_change = day_change_pct = np.nan
    hi_52w = lo_52w = np.nan
    as_of = ""

    if hist is not None:
        close = pd.to_numeric(hist["Close"], errors="coerce").dropna()
        if len(close) >= 2:
            price = float(close.iloc[-1])
            prev_close = float(close.iloc[-2])
            day_change = price - prev_close
            day_change_pct = (day_change / prev_close * 100) if prev_close != 0 else np.nan
        if "High" in hist.columns:
            hi_52w = safe_float(pd.to_numeric(hist["High"], errors="coerce").max())
        if "Low" in hist.columns:
            lo_52w = safe_float(pd.to_numeric(hist["Low"], errors="coerce").min())
        try:
            as_of = pd.to_datetime(hist.index[-1]).strftime("%Y-%m-%d")
        except (ValueError, TypeError):
            as_of = ""

    # Fundamentals-CSV fallback when per-stock history is unavailable
    if not np.isfinite(price):
        price = safe_float(row.get("currentPrice"))
        prev_close = safe_float(row.get("previousClose"))
        day_change = safe_float(row.get("regularMarketChange"))
        day_change_pct = safe_float(row.get("fulldayChangePercent"))
        if not np.isfinite(day_change) and np.isfinite(price) and np.isfinite(prev_close):
            day_change = price - prev_close
            day_change_pct = (day_change / prev_close * 100) if prev_close != 0 else np.nan
    if not np.isfinite(lo_52w):
        lo_52w = safe_float(row.get("fiftyTwoWeekLow"))
    if not np.isfinite(hi_52w):
        hi_52w = safe_float(row.get("fiftyTwoWeekHigh"))

    metrics = []
    if as_of:
        metrics.append(metric_row("As of", as_of))
    metrics.extend([
        metric_row("Current Price", price, "price"),
        metric_row("Day Change", day_change, "price"),
        metric_row("Day Change %", day_change_pct, "pct"),
        metric_row("Market Cap", safe_float(row.get("marketCap")), "inr"),
        metric_row("Trailing P/E", safe_float(row.get("trailingPE")), "ratio"),
        metric_row("Forward P/E", safe_float(row.get("forwardPE")), "ratio"),
        metric_row("EPS (TTM)", safe_float(row.get("trailingEps")), "price"),
        metric_row("Price/Book", safe_float(row.get("priceToBook")), "ratio"),
        metric_row("52W Low", lo_52w, "price"),
        metric_row("52W High", hi_52w, "price"),
        metric_row("Dividend Yield", safe_float(row.get("dividendYield")), "pct"),
        metric_row("Beta", safe_float(row.get("beta")), ""),
    ])

    snap = get_stock_snapshot(ticker) or {}
    rsi_14 = safe_float(snap.get("RSI_14"))
    macd_val = safe_float(snap.get("MACD_12_26_9"))
    sma_20 = safe_float(snap.get("SMA_20"))
    sma_50 = safe_float(snap.get("SMA_50"))
    sma_200 = safe_float(snap.get("SMA_200"))
    atr_14 = safe_float(snap.get("ATR_14"))
    bbp = safe_float(snap.get("BBP_20_2.0_2.0"))
    rvol_10 = safe_float(snap.get("RVOL_10"))
    cmf_20 = safe_float(snap.get("CMF_20"))
    ret_60d = safe_float(snap.get("RETURN_60D"))
    hist_vol = safe_float(snap.get("HIST_VOL_20"))

    tech_metrics = [
        metric_row("RSI (14)", rsi_14),
        metric_row("MACD (12,26,9)", macd_val),
        metric_row("SMA 20", sma_20, "price"),
        metric_row("SMA 50", sma_50, "price"),
        metric_row("SMA 200", sma_200, "price"),
        metric_row("ATR (14)", atr_14, "price"),
        metric_row("Bollinger %B", bbp),
        metric_row("RVOL (10D)", rvol_10, "ratio"),
        metric_row("CMF (20)", cmf_20),
        metric_row("60D Return", ret_60d * 100 if np.isfinite(ret_60d) else np.nan, "pct"),
        metric_row("20D Volatility", hist_vol * 100 if np.isfinite(hist_vol) else np.nan, "pct"),
    ]

    return {
        "ticker": ticker,
        "name": str(row.get("shortName", "") or row.get("longName", "") or ticker),
        "sector": str(row.get("sector", "") or ""),
        "industry": str(row.get("industry", "") or ""),
        "as_of": as_of,
        "price": round(float(price), 2) if np.isfinite(price) else None,
        "day_change_pct": round(float(day_change_pct), 2) if np.isfinite(day_change_pct) else None,
        "low_52w": round(float(lo_52w), 2) if np.isfinite(lo_52w) else None,
        "high_52w": round(float(hi_52w), 2) if np.isfinite(hi_52w) else None,
        "metrics": metrics,
        "tech_metrics": tech_metrics,
    }


def to_date_list(idx) -> list[str]:
    """Convert a DatetimeIndex/Index to plain ISO date strings (avoids Plotly bdata)."""
    out = []
    for ts in idx:
        try:
            out.append(pd.to_datetime(ts).strftime("%Y-%m-%d"))
        except (TypeError, ValueError):
            out.append(str(ts))
    return out


def to_num_list(values) -> list[float | None]:
    """Convert a Series/array to plain Python floats/None (avoids Plotly bdata)."""
    s = pd.to_numeric(pd.Series(values), errors="coerce")
    return [float(v) if np.isfinite(v) else None for v in s]


def get_stock_chart(ticker: str) -> str:
    """Build price candlestick + RSI + MACD chart from stock price history."""
    df = _read_stock_history(ticker)
    if df is None or len(df) < 20:
        return ""
    df = df.copy()

    # Ensure numeric
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Close"]).sort_index()

    dates = to_date_list(df.index)
    close = to_num_list(df["Close"])
    high = to_num_list(df["High"])
    low = to_num_list(df["Low"])
    opn = to_num_list(df["Open"])

    # Create subplots: 2 rows, 2 columns
    # Row 1: Candlestick (spans both columns)
    # Row 2: RSI (left) + MACD (right)
    fig = make_subplots(
        rows=2, cols=2,
        row_heights=[0.7, 0.3],
        column_widths=[0.5, 0.5],
        subplot_titles=("Price", "RSI (14)", "MACD (12, 26, 9)"),
        vertical_spacing=0.06,
        horizontal_spacing=0.06,
        specs=[[{"colspan": 2}, None],
               [{}, {}]],
    )

    # --- Candlestick ---
    fig.add_trace(go.Candlestick(
        x=dates, open=opn, high=high, low=low, close=close,
        increasing_line_color="#26a69a", decreasing_line_color="#ef5350",
        increasing_fillcolor="#26a69a", decreasing_fillcolor="#ef5350",
        name="Price", showlegend=False,
    ), row=1, col=1)

    # --- SMA overlays ---
    if "SMA_20" in df.columns:
        fig.add_trace(go.Scatter(
            x=dates, y=to_num_list(df["SMA_20"]), mode="lines",
            line=dict(color="#ffd93d", width=1.2), name="SMA 20",
        ), row=1, col=1)
    if "SMA_50" in df.columns:
        fig.add_trace(go.Scatter(
            x=dates, y=to_num_list(df["SMA_50"]), mode="lines",
            line=dict(color="#00d2ff", width=1.2), name="SMA 50",
        ), row=1, col=1)

    # --- RSI ---
    if "RSI_14" in df.columns:
        rsi = to_num_list(df["RSI_14"])
        fig.add_trace(go.Scatter(
            x=dates, y=rsi, mode="lines",
            line=dict(color="#e0e0e0", width=1.2), name="RSI",
            showlegend=False,
        ), row=2, col=1)
        # Overbought / Oversold lines
        fig.add_hline(y=70, line_dash="dash", line_color="#ef5350",
                      line_width=0.8, opacity=0.6, row=2, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="#26a69a",
                      line_width=0.8, opacity=0.6, row=2, col=1)
        fig.add_hrect(y0=30, y1=70, fillcolor="#ffffff", opacity=0.03,
                      line_width=0, row=2, col=1)

    # --- MACD ---
    if "MACD_12_26_9" in df.columns and "MACDs_12_26_9" in df.columns:
        macd_s = pd.to_numeric(df["MACD_12_26_9"], errors="coerce")
        signal_s = pd.to_numeric(df["MACDs_12_26_9"], errors="coerce")
        hist_s = pd.to_numeric(df["MACDh_12_26_9"], errors="coerce") if "MACDh_12_26_9" in df.columns else (macd_s - signal_s)
        histogram = to_num_list(hist_s)
        macd_line = to_num_list(macd_s)
        signal_line = to_num_list(signal_s)

        # Histogram bars
        hist_colors = ["#26a69a" if (v is not None and v >= 0) else "#ef5350" for v in histogram]
        fig.add_trace(go.Bar(
            x=dates, y=histogram, marker_color=hist_colors,
            name="MACD Hist", showlegend=False, opacity=0.6,
        ), row=2, col=2)

        fig.add_trace(go.Scatter(
            x=dates, y=macd_line, mode="lines",
            line=dict(color="#00d2ff", width=1.2), name="MACD",
            showlegend=False,
        ), row=2, col=2)
        fig.add_trace(go.Scatter(
            x=dates, y=signal_line, mode="lines",
            line=dict(color="#ff9800", width=1.2), name="Signal",
            showlegend=False,
        ), row=2, col=2)
        fig.add_hline(y=0, line_color="#555555", line_width=0.5, row=2, col=2)

    # --- Layout ---
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#12121a",
        plot_bgcolor="#0e0e16",
        font=dict(color="#e0e0e0", family="Segoe UI, system-ui, sans-serif"),
        height=520,
        margin=dict(l=50, r=20, t=40, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=10)),
        xaxis_rangeslider_visible=False,
    )

    # Style subplot axes
    for i in range(1, 3):
        for j in range(1, 3):
            fig.update_xaxes(gridcolor="#1a1a28", row=i, col=j)
            fig.update_yaxes(gridcolor="#1a1a28", row=i, col=j)

    fig.update_yaxes(title_text="Price (\u20B9)", row=1, col=1)
    fig.update_yaxes(title_text="RSI", range=[0, 100], row=2, col=1)
    fig.update_yaxes(title_text="MACD", row=2, col=2)

    return pio.to_html(fig, full_html=False, include_plotlyjs=False)


_enriched_universe = None


def build_snapshot(write_path: str = SNAPSHOT_PATH) -> pd.DataFrame:
    """
    Build the enriched universe used for scanning and persist it to PostgreSQL
    (and CSV when PostgreSQL is not configured).

    One row per ticker:
      - fundamentals from stock_fundamentals (376 columns)
      - latest technical indicators from stock_prices (last bar)
      - derived columns (_compute_derived_enriched)
      - As_of: latest bar date for that ticker

    Caches the DataFrame in memory and returns it.
    """
    global _enriched_universe

    # 1. Load raw fundamentals (NOT _load_all — that reads this function's
    #    own output via get_enriched_universe).
    df_fund = _load_fundamentals().copy()
    df_fund.index.name = "Ticker"
    df_fund = df_fund.reset_index()

    # Technical column names also exist in nifty_500_data.csv (empty or stale
    # ~Sep 11 snapshot). Drop them so the merge has no _x/_y suffixes and the
    # fresh stock_data values win. Retired indicators are dropped too: they
    # are no longer produced, so only the stale copies would survive.
    tech_names = set(TECH_SNAPSHOT_COLS) | set(RETIRED_TECH_COLS)
    df_fund = df_fund[[c for c in df_fund.columns if c not in tech_names]]

    # 2. Extract latest technical indicators from PostgreSQL or stock_data CSVs
    wanted_cols = set(TECH_SNAPSHOT_COLS) | {"Date"}
    tech_rows = {}
    as_of_rows = {}

    if is_db_configured():
        latest_all = load_all_latest_stock_prices()
        for ticker, raw in latest_all.items():
            date_str = str(raw.get("Date") or "")
            as_of_rows[ticker] = date_str.split(" ")[0]
            tech_rows[ticker] = {c: safe_float(raw.get(c)) for c in (wanted_cols - {"Date"})}
    else:
        try:
            names = sorted(n for n in os.listdir(STOCK_DATA_DIR) if n.endswith(".csv"))
        except OSError:
            names = []

        for name in names:
            ticker = name[:-4]  # remove .csv
            raw = _read_tail_row(os.path.join(STOCK_DATA_DIR, name), wanted_cols)
            if not raw:
                continue
            date_str = str(raw.get("Date") or "")
            as_of_rows[ticker] = date_str.split(" ")[0]
            tech_rows[ticker] = {c: safe_float(raw.get(c)) for c in (wanted_cols - {"Date"})}

    if not tech_rows:
        merged = df_fund
    else:
        df_tech = pd.DataFrame.from_dict(tech_rows, orient="index")
        df_tech.index.name = "Ticker"
        df_tech = df_tech.reset_index()

        # 3. Merge fundamentals + technicals on Ticker (outer join keeps all tickers)
        merged = pd.merge(df_fund, df_tech, on="Ticker", how="outer")

    # 4. Latest bar date per ticker
    merged["As_of"] = merged["Ticker"].map(as_of_rows).fillna("")

    # 5. Recompute derived columns that depend on technicals
    merged = _compute_derived_enriched(merged)

    if is_db_configured():
        save_snapshot_df(merged)
    elif write_path:
        merged.to_csv(write_path, index=False)

    _enriched_universe = merged
    return merged


def get_enriched_universe() -> pd.DataFrame:
    """
    Return the scanning universe from PostgreSQL stock_snapshot (or
    latest_snapshot.csv fallback).

    The snapshot holds one row per ticker: fundamentals + latest technical
    indicators + derived columns + As_of date. If missing or empty it is
    auto-seeded / rebuilt automatically.
    """
    global _enriched_universe
    if _enriched_universe is not None:
        return _enriched_universe

    if is_db_configured():
        df = load_snapshot_df()
        if (df is None or df.empty) and os.environ.get("PG_AUTO_SEED", "1") == "1":
            from migrate_to_postgres import ensure_seeded
            ensure_seeded()
            df = load_snapshot_df()
        if df is not None and len(df):
            _enriched_universe = df
            return _enriched_universe
        return build_snapshot()

    if os.path.exists(SNAPSHOT_PATH) and os.path.getsize(SNAPSHOT_PATH) > 0:
        try:
            df = pd.read_csv(SNAPSHOT_PATH)
        except (OSError, ValueError, pd.errors.ParserError):
            df = None
        if df is not None and len(df):
            _enriched_universe = df
            return _enriched_universe

    # Auto-rebuild if missing (or unreadable/empty)
    return build_snapshot()


def _compute_derived_enriched(df: pd.DataFrame) -> pd.DataFrame:
    """Compute derived columns on the enriched universe DataFrame."""
    df = df.copy()

    def _num(name: str) -> pd.Series:
        # Always returns a Series — df.get() would yield None for a missing
        # column, and pd.to_numeric(None) is a scalar NaN (no .notna()).
        if name in df.columns:
            return pd.to_numeric(df[name], errors="coerce")
        return pd.Series(np.nan, index=df.index)

    price = _num("currentPrice")
    high52 = _num("fiftyTwoWeekHigh")
    low52 = _num("fiftyTwoWeekLow")
    sma50 = _num("SMA_50")
    if not sma50.notna().any():
        sma50 = _num("fiftyDayAverage")
    sma200 = _num("SMA_200")
    if not sma200.notna().any():
        sma200 = _num("twoHundredDayAverage")
    vol = _num("Volume")
    avg_vol = _num("averageVolume")
    fwd_pe = _num("forwardPE")
    earnings_g = _num("earningsGrowth")

    range_52 = high52 - low52
    df["price_position_52w"] = ((price - low52) / range_52 * 100).where(range_52 > 0)

    df["dist_from_50dma"] = ((price - sma50) / sma50 * 100).where(sma50 > 0)
    df["dist_from_200dma"] = ((price - sma200) / sma200 * 100).where(sma200 > 0)

    df["volume_ratio"] = (vol / avg_vol).where(avg_vol > 0)

    df["forward_peg"] = (fwd_pe / (earnings_g * 100)).where((earnings_g > 0) & fwd_pe.notna())

    # Technical-derived columns
    bb_upper = _num("BBU_20_2.0_2.0")
    bb_lower = _num("BBL_20_2.0_2.0")
    bb_mid = _num("BBM_20_2.0_2.0")
    df["bb_width"] = ((bb_upper - bb_lower) / bb_mid * 100).where(bb_mid > 0)

    donchian_upper = _num("DCU_20_20")
    donchian_lower = _num("DCL_20_20")
    donchian_mid = _num("DCM_20_20")
    df["donchian_width"] = ((donchian_upper - donchian_lower) / donchian_mid * 100).where(donchian_mid > 0)

    kc_upper = _num("KCUe_20_2")
    kc_lower = _num("KCBe_20_2")
    kc_mid = _num("KCLe_20_2")
    df["kc_width"] = ((kc_upper - kc_lower) / kc_mid * 100).where(kc_mid > 0)

    return df
