"""PostgreSQL storage backend for Nifty 500 Screener & MarketCausal News.

All stock datasets (fundamentals, daily OHLCV + technical indicators,
enriched scanning snapshot, annual/quarterly financial statements) and
MarketCausal news events/scheduler state live in PostgreSQL.

Connection is configured via ``DATABASE_URL`` (or ``PGHOST``/``PGUSER``/
``PGPASSWORD``/``PGDATABASE``/``PGPORT``). When ``DATABASE_URL`` is set,
all tools and pipeline scripts read and write PostgreSQL directly.
"""

from __future__ import annotations

import json
import math
import os
import threading
from datetime import datetime, timezone
from typing import Any

import dotenv
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

dotenv.load_dotenv()

_ENGINE: Engine | None = None
_ENGINE_URL: str | None = None
_SCHEMA_READY = False
_LOCK = threading.Lock()

BASE_PRICE_COLS = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "Dividends",
    "Stock Splits",
]

DDL_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS stock_fundamentals (
        ticker TEXT PRIMARY KEY,
        short_name TEXT,
        sector TEXT,
        industry TEXT,
        current_price DOUBLE PRECISION,
        market_cap DOUBLE PRECISION,
        trailing_pe DOUBLE PRECISION,
        data JSONB NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS stock_snapshot (
        ticker TEXT PRIMARY KEY,
        short_name TEXT,
        sector TEXT,
        industry TEXT,
        as_of TEXT,
        current_price DOUBLE PRECISION,
        market_cap DOUBLE PRECISION,
        data JSONB NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS stock_prices (
        ticker TEXT NOT NULL,
        trade_date TIMESTAMPTZ NOT NULL,
        open DOUBLE PRECISION,
        high DOUBLE PRECISION,
        low DOUBLE PRECISION,
        close DOUBLE PRECISION,
        volume DOUBLE PRECISION,
        dividends DOUBLE PRECISION,
        stock_splits DOUBLE PRECISION,
        indicators JSONB NOT NULL DEFAULT '{}'::jsonb,
        PRIMARY KEY (ticker, trade_date)
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_stock_prices_ticker_date_desc
        ON stock_prices (ticker, trade_date DESC);
    """,
    """
    CREATE TABLE IF NOT EXISTS stock_financial_statements (
        ticker TEXT NOT NULL,
        kind TEXT NOT NULL,
        periods JSONB NOT NULL,
        line_items JSONB NOT NULL,
        max_period DATE,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        PRIMARY KEY (ticker, kind)
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_stock_statements_kind
        ON stock_financial_statements (kind);
    """,
    """
    CREATE TABLE IF NOT EXISTS news_events (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        summary TEXT NOT NULL,
        source_name TEXT NOT NULL,
        source_url TEXT NOT NULL,
        published_at TEXT NOT NULL,
        published_ts TIMESTAMPTZ,
        category TEXT NOT NULL,
        market_region TEXT NOT NULL DEFAULT 'INDIA',
        overall_sentiment TEXT NOT NULL,
        market_impact_score INTEGER NOT NULL,
        payload JSONB NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_news_events_pub_ts
        ON news_events (published_ts DESC NULLS LAST);
    """,
    """
    CREATE TABLE IF NOT EXISTS news_scheduler_state (
        id INTEGER PRIMARY KEY,
        mode TEXT NOT NULL DEFAULT 'daily_8am',
        interval_minutes INTEGER NOT NULL DEFAULT 30,
        last_refresh_iso TIMESTAMPTZ,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """,
)


def _normalize_url(url: str) -> str:
    url = url.strip()
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://"):]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://"):]
    return url


def get_database_url() -> str | None:
    """Resolve PostgreSQL SQLAlchemy URL from environment or .env."""
    url = os.environ.get("DATABASE_URL")
    if url and url.strip():
        return _normalize_url(url)

    host = os.environ.get("PGHOST") or os.environ.get("POSTGRES_HOST")
    db = os.environ.get("PGDATABASE") or os.environ.get("POSTGRES_DB")
    user = os.environ.get("PGUSER") or os.environ.get("POSTGRES_USER") or "postgres"
    password = os.environ.get("PGPASSWORD") or os.environ.get("POSTGRES_PASSWORD")
    port = os.environ.get("PGPORT") or os.environ.get("POSTGRES_PORT") or "5432"

    if host and db:
        auth = f"{user}:{password}" if password else user
        return f"postgresql+psycopg://{auth}@{host}:{port}/{db}"
    return None


def is_db_configured() -> bool:
    return get_database_url() is not None


def get_engine() -> Engine:
    """Return a singleton SQLAlchemy Engine for PostgreSQL."""
    global _ENGINE, _ENGINE_URL
    url = get_database_url()
    if not url:
        raise RuntimeError(
            "PostgreSQL is not configured. Set DATABASE_URL in .env or environment."
        )
    with _LOCK:
        if _ENGINE is None or _ENGINE_URL != url:
            if _ENGINE is not None:
                _ENGINE.dispose()
            _ENGINE = create_engine(
                url,
                pool_pre_ping=True,
                pool_size=5,
                max_overflow=10,
                future=True,
            )
            _ENGINE_URL = url
    return _ENGINE


def reset_engine() -> None:
    """Dispose cached engine (useful after env/test overrides)."""
    global _ENGINE, _ENGINE_URL, _SCHEMA_READY
    with _LOCK:
        if _ENGINE is not None:
            _ENGINE.dispose()
        _ENGINE = None
        _ENGINE_URL = None
        _SCHEMA_READY = False


def init_schema(force: bool = False) -> None:
    """Create all PostgreSQL tables and indexes if they do not exist."""
    global _SCHEMA_READY
    if _SCHEMA_READY and not force:
        return
    engine = get_engine()
    with _LOCK:
        if _SCHEMA_READY and not force:
            return
        with engine.begin() as conn:
            for stmt in DDL_STATEMENTS:
                conn.execute(text(stmt))
        _SCHEMA_READY = True


def _clean_scalar(val: Any) -> Any:
    """Convert numpy/pandas scalars and non-finite floats to JSON-safe Python values."""
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, (pd.Timestamp, datetime)):
        if pd.isna(val):
            return None
        return val.isoformat()
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(val, str):
        return val
    return str(val)


def _float_or_none(val: Any) -> float | None:
    v = _clean_scalar(val)
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _row_to_json(row: pd.Series | dict) -> str:
    items = row.items() if hasattr(row, "items") else row.items()
    cleaned = {str(k): _clean_scalar(v) for k, v in items}
    return json.dumps(cleaned, allow_nan=False)


def table_counts() -> dict[str, int]:
    """Return row counts for all core tables."""
    init_schema()
    engine = get_engine()
    tables = (
        "stock_fundamentals",
        "stock_snapshot",
        "stock_prices",
        "stock_financial_statements",
        "news_events",
    )
    out: dict[str, int] = {}
    with engine.connect() as conn:
        for t in tables:
            out[t] = int(conn.execute(text(f"SELECT COUNT(*) FROM {t}")).scalar() or 0)
    return out


# ---------------------------------------------------------------------------
# Stock fundamentals (nifty_500_data)
# ---------------------------------------------------------------------------
def load_fundamentals_df() -> pd.DataFrame | None:
    """Load stock_fundamentals into a DataFrame indexed by Ticker."""
    init_schema()
    engine = get_engine()
    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT ticker, data FROM stock_fundamentals ORDER BY ticker")
        ).fetchall()
    if not rows:
        return None
    records = []
    tickers = []
    for ticker, payload in rows:
        tickers.append(ticker)
        records.append(payload if isinstance(payload, dict) else json.loads(payload))
    df = pd.DataFrame(records, index=tickers)
    df.index.name = "Ticker"
    return df


def save_fundamentals_df(df: pd.DataFrame) -> int:
    """Upsert all rows from a fundamentals DataFrame (indexed by Ticker)."""
    init_schema()
    if df is None or df.empty:
        return 0
    work = df.copy()
    if work.index.name != "Ticker" and "Ticker" in work.columns:
        work = work.set_index("Ticker")
    records = []
    for ticker, row in work.iterrows():
        t = str(ticker).strip()
        if not t:
            continue
        records.append({
            "ticker": t,
            "short_name": _clean_scalar(row.get("shortName")),
            "sector": _clean_scalar(row.get("sector")),
            "industry": _clean_scalar(row.get("industry")),
            "current_price": _float_or_none(row.get("currentPrice")),
            "market_cap": _float_or_none(row.get("marketCap")),
            "trailing_pe": _float_or_none(row.get("trailingPE")),
            "data": _row_to_json(row),
        })

    sql = text("""
        INSERT INTO stock_fundamentals
            (ticker, short_name, sector, industry, current_price, market_cap, trailing_pe, data, updated_at)
        VALUES
            (:ticker, :short_name, :sector, :industry, :current_price, :market_cap, :trailing_pe, CAST(:data AS jsonb), NOW())
        ON CONFLICT (ticker) DO UPDATE SET
            short_name = EXCLUDED.short_name,
            sector = EXCLUDED.sector,
            industry = EXCLUDED.industry,
            current_price = EXCLUDED.current_price,
            market_cap = EXCLUDED.market_cap,
            trailing_pe = EXCLUDED.trailing_pe,
            data = EXCLUDED.data,
            updated_at = NOW();
    """)
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(sql, records)
    return len(records)


def get_ticker_list_db() -> list[str]:
    """Sorted list of canonical tickers stored in stock_fundamentals."""
    init_schema()
    engine = get_engine()
    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT ticker FROM stock_fundamentals ORDER BY ticker")
        ).fetchall()
    return [r[0] for r in rows]


# ---------------------------------------------------------------------------
# Enriched snapshot (latest_snapshot)
# ---------------------------------------------------------------------------
def load_snapshot_df() -> pd.DataFrame | None:
    """Load stock_snapshot into a DataFrame with a 'Ticker' column."""
    init_schema()
    engine = get_engine()
    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT ticker, data FROM stock_snapshot ORDER BY ticker")
        ).fetchall()
    if not rows:
        return None
    records = []
    for ticker, payload in rows:
        d = dict(payload if isinstance(payload, dict) else json.loads(payload))
        d.setdefault("Ticker", ticker)
        records.append(d)
    return pd.DataFrame(records)


def save_snapshot_df(df: pd.DataFrame) -> int:
    """Replace/upsert stock_snapshot from the enriched universe DataFrame."""
    init_schema()
    if df is None or df.empty:
        return 0
    work = df.copy()
    if "Ticker" not in work.columns:
        work = work.reset_index()
    records = []
    for _, row in work.iterrows():
        t = str(row.get("Ticker") or "").strip()
        if not t:
            continue
        records.append({
            "ticker": t,
            "short_name": _clean_scalar(row.get("shortName")),
            "sector": _clean_scalar(row.get("sector")),
            "industry": _clean_scalar(row.get("industry")),
            "as_of": str(_clean_scalar(row.get("As_of")) or ""),
            "current_price": _float_or_none(row.get("currentPrice")),
            "market_cap": _float_or_none(row.get("marketCap")),
            "data": _row_to_json(row),
        })

    sql = text("""
        INSERT INTO stock_snapshot
            (ticker, short_name, sector, industry, as_of, current_price, market_cap, data, updated_at)
        VALUES
            (:ticker, :short_name, :sector, :industry, :as_of, :current_price, :market_cap, CAST(:data AS jsonb), NOW())
        ON CONFLICT (ticker) DO UPDATE SET
            short_name = EXCLUDED.short_name,
            sector = EXCLUDED.sector,
            industry = EXCLUDED.industry,
            as_of = EXCLUDED.as_of,
            current_price = EXCLUDED.current_price,
            market_cap = EXCLUDED.market_cap,
            data = EXCLUDED.data,
            updated_at = NOW();
    """)
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(sql, records)
    return len(records)


# ---------------------------------------------------------------------------
# Daily OHLCV + Technical Indicators (stock_data)
# ---------------------------------------------------------------------------
def _rows_to_price_df(rows: list[Any]) -> pd.DataFrame | None:
    if not rows:
        return None
    dates = []
    base_records = []
    ind_records = []
    for r in rows:
        trade_date, opn, high, low, close, vol, div, spl, ind = r
        dates.append(trade_date)
        base_records.append({
            "Open": opn,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": vol,
            "Dividends": div,
            "Stock Splits": spl,
        })
        ind_records.append(ind if isinstance(ind, dict) else (json.loads(ind) if ind else {}))

    idx = pd.to_datetime(dates, utc=True).tz_convert("Asia/Kolkata")
    idx.name = "Date"
    base_df = pd.DataFrame(base_records, index=idx)
    ind_df = pd.DataFrame(ind_records, index=idx)
    if not ind_df.empty:
        ind_df = ind_df.drop(columns=[c for c in BASE_PRICE_COLS if c in ind_df.columns], errors="ignore")
        df = pd.concat([base_df, ind_df], axis=1)
    else:
        df = base_df
    return df.sort_index()


def load_stock_prices_df(ticker: str, tail_rows: int | None = None) -> pd.DataFrame | None:
    """Load daily OHLCV + technical indicator history for one ticker."""
    init_schema()
    engine = get_engine()
    t = str(ticker).upper().strip()
    if tail_rows is not None and tail_rows > 0:
        sql = text("""
            SELECT trade_date, open, high, low, close, volume, dividends, stock_splits, indicators
            FROM (
                SELECT trade_date, open, high, low, close, volume, dividends, stock_splits, indicators
                FROM stock_prices
                WHERE ticker = :ticker
                ORDER BY trade_date DESC
                LIMIT :limit
            ) sub
            ORDER BY trade_date ASC
        """)
        params = {"ticker": t, "limit": int(tail_rows)}
    else:
        sql = text("""
            SELECT trade_date, open, high, low, close, volume, dividends, stock_splits, indicators
            FROM stock_prices
            WHERE ticker = :ticker
            ORDER BY trade_date ASC
        """)
        params = {"ticker": t}

    with engine.connect() as conn:
        rows = conn.execute(sql, params).fetchall()
    return _rows_to_price_df(rows)


def load_latest_stock_price_row(ticker: str) -> dict[str, Any] | None:
    """Fetch only the most recent bar for a ticker as a flat column dictionary."""
    init_schema()
    engine = get_engine()
    t = str(ticker).upper().strip()
    sql = text("""
        SELECT trade_date, open, high, low, close, volume, dividends, stock_splits, indicators
        FROM stock_prices
        WHERE ticker = :ticker
        ORDER BY trade_date DESC
        LIMIT 1
    """)
    with engine.connect() as conn:
        row = conn.execute(sql, {"ticker": t}).fetchone()
    if not row:
        return None
    trade_date, opn, high, low, close, vol, div, spl, ind = row
    ts_local = pd.to_datetime(trade_date, utc=True).tz_convert("Asia/Kolkata")
    out: dict[str, Any] = {
        "Date": str(ts_local),
        "Open": opn,
        "High": high,
        "Low": low,
        "Close": close,
        "Volume": vol,
        "Dividends": div,
        "Stock Splits": spl,
    }
    if isinstance(ind, str):
        ind = json.loads(ind)
    if isinstance(ind, dict):
        for k, v in ind.items():
            if k not in out:
                out[k] = v
    return out


def load_all_latest_stock_prices() -> dict[str, dict[str, Any]]:
    """Fetch the newest bar per ticker in one PostgreSQL DISTINCT ON query."""
    init_schema()
    engine = get_engine()
    sql = text("""
        SELECT DISTINCT ON (ticker)
            ticker, trade_date, open, high, low, close, volume, dividends, stock_splits, indicators
        FROM stock_prices
        ORDER BY ticker, trade_date DESC
    """)
    with engine.connect() as conn:
        rows = conn.execute(sql).fetchall()

    out: dict[str, dict[str, Any]] = {}
    for ticker, trade_date, opn, high, low, close, vol, div, spl, ind in rows:
        ts_local = pd.to_datetime(trade_date, utc=True).tz_convert("Asia/Kolkata")
        rec: dict[str, Any] = {
            "Date": ts_local.strftime("%Y-%m-%d"),
            "Open": opn,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": vol,
            "Dividends": div,
            "Stock Splits": spl,
        }
        if isinstance(ind, str):
            ind = json.loads(ind)
        if isinstance(ind, dict):
            for k, v in ind.items():
                if k not in rec:
                    rec[k] = v
        out[ticker] = rec
    return out


def load_close_matrix(tickers: list[str], min_observations: int = 120) -> pd.DataFrame:
    """Load wide Close price matrix (index = date, columns = tickers) in one query."""
    init_schema()
    if not tickers:
        return pd.DataFrame()
    clean = [str(t).upper().strip() for t in tickers if str(t).strip()]
    engine = get_engine()
    sql = text("""
        SELECT ticker, trade_date, close
        FROM stock_prices
        WHERE ticker = ANY(:tickers) AND close IS NOT NULL AND close > 0
        ORDER BY trade_date ASC
    """)
    with engine.connect() as conn:
        rows = conn.execute(sql, {"tickers": clean}).fetchall()
    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows, columns=["ticker", "trade_date", "close"])
    df["trade_date"] = pd.to_datetime(df["trade_date"], utc=True).dt.tz_convert("Asia/Kolkata").dt.normalize()
    wide = df.pivot_table(index="trade_date", columns="ticker", values="close", aggfunc="last")
    valid_cols = [c for c in wide.columns if wide[c].dropna().shape[0] >= min_observations]
    if not valid_cols:
        return pd.DataFrame()
    return wide[valid_cols].sort_index()


def load_all_close_matrix(min_observations: int = 120) -> pd.DataFrame:
    """Load wide Close price matrix across all stocks in PostgreSQL in one scan."""
    init_schema()
    engine = get_engine()
    sql = text("""
        SELECT ticker, (trade_date AT TIME ZONE 'Asia/Kolkata')::date AS dt, close
        FROM stock_prices
        WHERE close IS NOT NULL AND close > 0
    """)
    with engine.connect() as conn:
        rows = conn.execute(sql).fetchall()
    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows, columns=["ticker", "dt", "close"])
    df["dt"] = pd.to_datetime(df["dt"])
    wide = df.pivot_table(index="dt", columns="ticker", values="close", aggfunc="last")
    counts = wide.notna().sum(axis=0)
    valid_cols = counts[counts >= min_observations].index.tolist()
    if not valid_cols:
        return pd.DataFrame()
    return wide[valid_cols].sort_index()


def list_price_tickers() -> list[str]:
    """Return sorted list of tickers that have price history in stock_prices."""
    init_schema()
    engine = get_engine()
    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT DISTINCT ticker FROM stock_prices ORDER BY ticker")
        ).fetchall()
    return [r[0] for r in rows]


def save_stock_prices_df(ticker: str, df: pd.DataFrame) -> int:
    """Atomically replace one ticker's daily price & indicator rows in stock_prices."""
    init_schema()
    if df is None or df.empty:
        return 0
    t = str(ticker).upper().strip()
    work = df.copy()
    if not isinstance(work.index, pd.DatetimeIndex):
        work.index = pd.to_datetime(work.index, errors="coerce")
    work = work[~work.index.isna()]
    work = work[~work.index.duplicated(keep="last")].sort_index()
    if work.empty:
        return 0

    if work.index.tz is None:
        idx_utc = work.index.tz_localize("Asia/Kolkata").tz_convert("UTC")
    else:
        idx_utc = work.index.tz_convert("UTC")

    ind_cols = [c for c in work.columns if c not in BASE_PRICE_COLS]
    records = []
    for ts, (_, row) in zip(idx_utc, work.iterrows()):
        ind_dict = {}
        for c in ind_cols:
            v = _clean_scalar(row.get(c))
            if v is not None:
                ind_dict[str(c)] = v
        records.append({
            "ticker": t,
            "trade_date": ts.to_pydatetime(),
            "open": _float_or_none(row.get("Open")),
            "high": _float_or_none(row.get("High")),
            "low": _float_or_none(row.get("Low")),
            "close": _float_or_none(row.get("Close")),
            "volume": _float_or_none(row.get("Volume")),
            "dividends": _float_or_none(row.get("Dividends")),
            "stock_splits": _float_or_none(row.get("Stock Splits")),
            "indicators": json.dumps(ind_dict, allow_nan=False),
        })

    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM stock_prices WHERE ticker = :ticker"), {"ticker": t})
        conn.execute(
            text("""
                INSERT INTO stock_prices
                    (ticker, trade_date, open, high, low, close, volume, dividends, stock_splits, indicators)
                VALUES
                    (:ticker, :trade_date, :open, :high, :low, :close, :volume, :dividends, :stock_splits, CAST(:indicators AS jsonb))
            """),
            records,
        )
    return len(records)


# ---------------------------------------------------------------------------
# Financial statements (data/{kind}/{ticker}.csv)
# ---------------------------------------------------------------------------
def load_statement_df(ticker: str, kind: str) -> pd.DataFrame | None:
    """Load one ticker's financial statement as DataFrame (line items x periods)."""
    init_schema()
    engine = get_engine()
    sql = text("""
        SELECT periods, line_items
        FROM stock_financial_statements
        WHERE ticker = :ticker AND kind = :kind
    """)
    with engine.connect() as conn:
        row = conn.execute(sql, {"ticker": str(ticker).upper().strip(), "kind": kind}).fetchone()
    if not row:
        return None
    periods, line_items = row
    if isinstance(periods, str):
        periods = json.loads(periods)
    if isinstance(line_items, str):
        line_items = json.loads(line_items)
    if not periods or not line_items:
        return None

    idx = [entry["item"] for entry in line_items]
    data_rows = []
    for entry in line_items:
        vals = entry.get("values") or {}
        data_rows.append([vals.get(p) for p in periods])
    df = pd.DataFrame(data_rows, index=idx, columns=periods)
    return df.apply(pd.to_numeric, errors="coerce")


def statement_max_period(ticker: str, kind: str) -> pd.Timestamp | None:
    """Return latest stored reporting period for (ticker, kind), or None."""
    init_schema()
    engine = get_engine()
    sql = text("""
        SELECT max_period FROM stock_financial_statements
        WHERE ticker = :ticker AND kind = :kind
    """)
    with engine.connect() as conn:
        val = conn.execute(sql, {"ticker": str(ticker).upper().strip(), "kind": kind}).scalar()
    if val is None:
        return None
    return pd.Timestamp(val)


def save_statement_df(ticker: str, kind: str, df: pd.DataFrame) -> None:
    """Upsert a financial statement DataFrame (line items x YYYY-MM-DD periods)."""
    init_schema()
    if df is None or df.empty:
        return
    t = str(ticker).upper().strip()
    periods = [str(c) for c in df.columns]
    parsed_periods = pd.to_datetime(periods, errors="coerce").dropna()
    max_p = parsed_periods.max().date() if len(parsed_periods) else None

    line_items = []
    for item_name, row in df.iterrows():
        vals = {p: _float_or_none(row.get(p)) for p in periods}
        line_items.append({"item": str(item_name), "values": vals})

    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(
            text("""
                INSERT INTO stock_financial_statements
                    (ticker, kind, periods, line_items, max_period, updated_at)
                VALUES
                    (:ticker, :kind, CAST(:periods AS jsonb), CAST(:line_items AS jsonb), :max_period, NOW())
                ON CONFLICT (ticker, kind) DO UPDATE SET
                    periods = EXCLUDED.periods,
                    line_items = EXCLUDED.line_items,
                    max_period = EXCLUDED.max_period,
                    updated_at = NOW();
            """),
            {
                "ticker": t,
                "kind": kind,
                "periods": json.dumps(periods),
                "line_items": json.dumps(line_items, allow_nan=False),
                "max_period": max_p,
            },
        )


# ---------------------------------------------------------------------------
# News Events & Scheduler State (MarketCausal AI)
# ---------------------------------------------------------------------------
def _parse_ts_safe(val: str | None) -> datetime | None:
    if not val:
        return None
    try:
        from tools.news.date_utils import parse_news_datetime
        return parse_news_datetime(val)
    except Exception:
        return None


def load_all_news_events() -> list[dict[str, Any]]:
    """Load all persisted news event payloads ordered newest first."""
    init_schema()
    engine = get_engine()
    with engine.connect() as conn:
        rows = conn.execute(
            text("""
                SELECT payload FROM news_events
                ORDER BY published_ts DESC NULLS LAST, created_at DESC
            """)
        ).fetchall()
    out = []
    for (payload,) in rows:
        out.append(payload if isinstance(payload, dict) else json.loads(payload))
    return out


def get_news_event_by_id(event_id: str) -> dict[str, Any] | None:
    init_schema()
    engine = get_engine()
    with engine.connect() as conn:
        payload = conn.execute(
            text("SELECT payload FROM news_events WHERE id = :id"),
            {"id": event_id},
        ).scalar()
    if payload is None:
        return None
    return payload if isinstance(payload, dict) else json.loads(payload)


def upsert_news_events(events: list[dict[str, Any]]) -> int:
    """Insert or update a batch of MarketEvent dicts."""
    init_schema()
    if not events:
        return 0
    records = []
    for evt in events:
        pub_at = str(evt.get("published_at") or "")
        pub_ts = _parse_ts_safe(pub_at) or datetime.now(timezone.utc)
        records.append({
            "id": str(evt["id"]),
            "title": str(evt.get("title") or ""),
            "summary": str(evt.get("summary") or ""),
            "source_name": str(evt.get("source_name") or ""),
            "source_url": str(evt.get("source_url") or "#"),
            "published_at": pub_at,
            "published_ts": pub_ts,
            "category": str(evt.get("category") or "General"),
            "market_region": str(evt.get("market_region") or "INDIA"),
            "overall_sentiment": str(evt.get("overall_sentiment") or "VOLATILE"),
            "market_impact_score": int(evt.get("market_impact_score") or 5),
            "payload": json.dumps(evt, allow_nan=False),
        })

    sql = text("""
        INSERT INTO news_events
            (id, title, summary, source_name, source_url, published_at, published_ts,
             category, market_region, overall_sentiment, market_impact_score, payload)
        VALUES
            (:id, :title, :summary, :source_name, :source_url, :published_at, :published_ts,
             :category, :market_region, :overall_sentiment, :market_impact_score, CAST(:payload AS jsonb))
        ON CONFLICT (id) DO UPDATE SET
            title = EXCLUDED.title,
            summary = EXCLUDED.summary,
            source_name = EXCLUDED.source_name,
            source_url = EXCLUDED.source_url,
            published_at = EXCLUDED.published_at,
            published_ts = EXCLUDED.published_ts,
            category = EXCLUDED.category,
            market_region = EXCLUDED.market_region,
            overall_sentiment = EXCLUDED.overall_sentiment,
            market_impact_score = EXCLUDED.market_impact_score,
            payload = EXCLUDED.payload;
    """)
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(sql, records)
    return len(records)


def load_news_scheduler_state() -> dict[str, Any] | None:
    init_schema()
    engine = get_engine()
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT mode, interval_minutes, last_refresh_iso FROM news_scheduler_state WHERE id = 1")
        ).fetchone()
    if not row:
        return None
    return {
        "mode": row[0],
        "interval_minutes": row[1],
        "last_refresh_iso": row[2].isoformat() if row[2] else None,
    }


def save_news_scheduler_state(
    mode: str, interval_minutes: int, last_refresh_iso: str | None = None
) -> None:
    init_schema()
    engine = get_engine()
    last_dt = None
    if last_refresh_iso:
        try:
            last_dt = datetime.fromisoformat(last_refresh_iso)
        except Exception:
            last_dt = None
    with engine.begin() as conn:
        conn.execute(
            text("""
                INSERT INTO news_scheduler_state (id, mode, interval_minutes, last_refresh_iso, updated_at)
                VALUES (1, :mode, :interval_minutes, :last_refresh_iso, NOW())
                ON CONFLICT (id) DO UPDATE SET
                    mode = EXCLUDED.mode,
                    interval_minutes = EXCLUDED.interval_minutes,
                    last_refresh_iso = COALESCE(EXCLUDED.last_refresh_iso, news_scheduler_state.last_refresh_iso),
                    updated_at = NOW();
            """),
            {
                "mode": mode,
                "interval_minutes": int(interval_minutes),
                "last_refresh_iso": last_dt,
            },
        )
