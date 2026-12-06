"""Migrate all Nifty 500 stock datasets from CSV files into PostgreSQL.

Imports:
  1. nifty_500_data.csv              -> stock_fundamentals
  2. stock_data/*.csv                -> stock_prices (OHLCV + technical indicators)
  3. latest_snapshot.csv             -> stock_snapshot
  4. data/<kind>/*.csv               -> stock_financial_statements

Usage:
  python migrate_to_postgres.py            # full import/upsert
  python migrate_to_postgres.py --if-empty # only seed tables that have 0 rows
  python migrate_to_postgres.py --verify   # print table counts after import
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import pandas as pd

from tools.db import (
    init_schema,
    is_db_configured,
    save_fundamentals_df,
    save_snapshot_df,
    save_statement_df,
    save_stock_prices_df,
    table_counts,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "nifty_500_data.csv")
SNAPSHOT_PATH = os.path.join(BASE_DIR, "latest_snapshot.csv")
STOCK_DATA_DIR = os.path.join(BASE_DIR, "stock_data")
DATA_DIR = os.path.join(BASE_DIR, "data")

STATEMENT_KINDS = (
    "balance_sheet",
    "income_statement",
    "cashflow",
    "quarterly_results/balance_sheet",
    "quarterly_results/income_statement",
    "quarterly_results/cashflow",
)


def _is_valid_csv(filename: str) -> bool:
    return filename.endswith(".csv") and not filename.startswith(".~")


def migrate_fundamentals() -> int:
    if not os.path.isfile(CSV_PATH):
        print(f"  [skip] {CSV_PATH} not found")
        return 0
    df = pd.read_csv(CSV_PATH, index_col=0)
    df.index.name = "Ticker"
    count = save_fundamentals_df(df)
    print(f"  stock_fundamentals: upserted {count} tickers")
    return count


def migrate_snapshot() -> int:
    if not os.path.isfile(SNAPSHOT_PATH):
        print(f"  [skip] {SNAPSHOT_PATH} not found")
        return 0
    df = pd.read_csv(SNAPSHOT_PATH)
    count = save_snapshot_df(df)
    print(f"  stock_snapshot: upserted {count} tickers")
    return count


def migrate_prices() -> int:
    if not os.path.isdir(STOCK_DATA_DIR):
        print(f"  [skip] {STOCK_DATA_DIR} not found")
        return 0
    files = sorted(
        f for f in os.listdir(STOCK_DATA_DIR) if _is_valid_csv(f)
    )
    total_rows = 0
    total_files = len(files)
    for i, fname in enumerate(files, 1):
        ticker = fname[:-4]
        path = os.path.join(STOCK_DATA_DIR, fname)
        try:
            df = pd.read_csv(path, index_col=0, parse_dates=True)
            if not df.empty:
                total_rows += save_stock_prices_df(ticker, df)
        except Exception as exc:
            print(f"  [warn] failed price import for {ticker}: {exc}")
        if i % 100 == 0 or i == total_files:
            print(f"  stock_prices: {i}/{total_files} tickers ({total_rows} bars)")
    return total_rows


def migrate_statements() -> int:
    if not os.path.isdir(DATA_DIR):
        print(f"  [skip] {DATA_DIR} not found")
        return 0
    imported = 0
    for kind in STATEMENT_KINDS:
        folder = os.path.join(DATA_DIR, kind)
        if not os.path.isdir(folder):
            continue
        files = sorted(f for f in os.listdir(folder) if _is_valid_csv(f))
        kind_count = 0
        for fname in files:
            ticker = fname[:-4]
            path = os.path.join(folder, fname)
            try:
                df = pd.read_csv(path, index_col=0)
                if df.empty:
                    continue
                df = df[~df.index.duplicated(keep="first")]
                dated = []
                for col in df.columns:
                    try:
                        ts = pd.Timestamp(str(col))
                    except (ValueError, TypeError):
                        continue
                    dated.append((ts, col))
                if not dated:
                    continue
                dated.sort(key=lambda p: p[0], reverse=True)
                df = df[[c for _, c in dated]]
                df.columns = [ts.strftime("%Y-%m-%d") for ts, _ in dated]
                df = df.apply(pd.to_numeric, errors="coerce")
                save_statement_df(ticker, kind, df)
                kind_count += 1
                imported += 1
            except Exception as exc:
                print(f"  [warn] failed {kind}/{ticker}: {exc}")
        print(f"  stock_financial_statements [{kind}]: {kind_count} tickers")
    return imported


def ensure_seeded() -> dict[str, int]:
    """Seed any empty PostgreSQL stock tables from CSVs if present on disk."""
    init_schema()
    counts = table_counts()
    if counts["stock_fundamentals"] == 0:
        migrate_fundamentals()
    if counts["stock_prices"] == 0:
        migrate_prices()
    if counts["stock_snapshot"] == 0:
        migrate_snapshot()
    if counts["stock_financial_statements"] == 0:
        migrate_statements()
    return table_counts()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--if-empty",
        action="store_true",
        help="only import tables that currently have 0 rows",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="print PostgreSQL row counts after migration",
    )
    args = parser.parse_args()

    if not is_db_configured():
        print("ERROR: DATABASE_URL (or PGHOST/PGDATABASE) is not set.", file=sys.stderr)
        return 1

    t0 = time.monotonic()
    init_schema()

    if args.if_empty:
        print("Checking PostgreSQL tables (if-empty mode)...")
        counts = ensure_seeded()
    else:
        print("Migrating all Nifty 500 stock datasets to PostgreSQL...")
        migrate_fundamentals()
        migrate_prices()
        migrate_snapshot()
        migrate_statements()
        counts = table_counts()

    elapsed = time.monotonic() - t0
    print(f"PostgreSQL migration finished in {elapsed:.1f}s.")
    if args.verify or True:
        print("Table counts:")
        for tbl, cnt in counts.items():
            print(f"  {tbl}: {cnt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
