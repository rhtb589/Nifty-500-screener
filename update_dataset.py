"""
One-shot dataset refresh, driven by the system timestamp.

Every run of `python update_dataset.py` performs the whole pipeline:

  1. stock_data/*.csv      -> OHLCV updated till TODAY, the date reported by
                               the system clock (datetime.now()). Nothing
                               after that date is ever fetched.
  2. technicals            -> compute_indicators.py runs and regenerates
                               every indicator column from the fresh bars.
  3. nifty_500_data.csv    -> the newest indicator row of every stock is
                               merged in (existing columns are refreshed,
                               missing ones are appended).
  4. latest_snapshot.csv   -> rebuilt so the screener serves the fresh
                               fundamentals + technicals.

Steps 1-2 always run; a step's per-ticker failures are reported but do not
stop the remaining steps.
"""

from __future__ import annotations

import glob
import os
import time
from datetime import datetime, timedelta

import pandas as pd

import compute_indicators
from download_data import download_stock, get_ticker_list
from tools.base import SNAPSHOT_PATH, build_snapshot
from tools.db import (
    is_db_configured,
    list_price_tickers,
    load_fundamentals_df,
    load_stock_prices_df,
    save_fundamentals_df,
    save_stock_prices_df,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "nifty_500_data.csv")
STOCK_DATA_DIR = os.path.join(BASE_DIR, "stock_data")


def system_cutoff():
    """(today, exclusive end) taken from the system timestamp.

    yfinance treats `end` as exclusive, so tomorrow's date is what includes
    every bar up to and including today's session.
    """
    today = datetime.now().date()
    return today, today + timedelta(days=1)


def refresh_stock_data(end):
    """Pull the latest OHLCV for every ticker, capped at `end` (system date)."""
    os.makedirs(STOCK_DATA_DIR, exist_ok=True)
    tickers = get_ticker_list()
    total = len(tickers)

    print(f"Updating stock data till {end - timedelta(days=1)} (system timestamp)")
    print(f"Output directory: {STOCK_DATA_DIR}\n")

    success = 0
    failed = []
    added_total = 0

    for i, ticker in enumerate(tickers, 1):
        try:
            df, note = download_stock(ticker, end=end)
            if df is not None and len(df) > 0:
                if is_db_configured():
                    save_stock_prices_df(ticker, df)
                else:
                    df.to_csv(os.path.join(STOCK_DATA_DIR, f"{ticker}.csv"))
                success += 1
                if "new bar(s)" in note:
                    added_total += int(note.rsplit("+", 1)[1].split(" ")[0])
                print(f"[{i}/{total}] {ticker}: {note} ({len(df)} rows)")
            else:
                failed.append(ticker)
                print(f"[{i}/{total}] No data for {ticker}")
        except Exception as e:
            failed.append(ticker)
            print(f"[{i}/{total}] Error updating {ticker}: {e}")

        # Small delay to avoid rate limiting
        if i % 50 == 0:
            time.sleep(1)

    print(f"\nStock data updated: {success}/{total} stocks, {added_total} new bar(s)")
    if failed:
        print(f"Failed ({len(failed)}): {', '.join(failed[:20])}")
    print()
    return success, failed


def _latest_row(df, today):
    """Newest row of `df` whose bar date is on or before `today` (system date)."""
    if not isinstance(df.index, pd.DatetimeIndex):
        df = df.copy()
        df.index = pd.to_datetime(df.index)
    # Normalise to midnight (and drop tz) so the comparison is by calendar day
    # regardless of how the bar was stamped in the file.
    dates = df.index.tz_localize(None).normalize() if df.index.tz is not None else df.index.normalize()
    eligible = df[dates <= pd.Timestamp(today)]
    if eligible.empty:
        return None
    return eligible.iloc[-1].to_dict()


def merge_into_dataset(today):
    """Merge each stock's newest indicator row (<= today) into the dataset."""
    use_db = is_db_configured()
    if use_db:
        print("Loading stock_fundamentals from PostgreSQL...")
        original_df = load_fundamentals_df()
        if original_df is None or original_df.empty:
            original_df = pd.read_csv(CSV_PATH, index_col=0)
    else:
        print("Loading original nifty_500_data.csv...")
        original_df = pd.read_csv(CSV_PATH, index_col=0)
    original_cols = set(original_df.columns)
    print(f"Original dataset: {len(original_df)} stocks, {len(original_df.columns)} columns\n")

    if use_db:
        tickers = list_price_tickers()
        total = len(tickers)
        if total == 0:
            print("No price data found in PostgreSQL stock_prices. Nothing to merge.")
            return
        print(f"Reading latest values (till {today}) from PostgreSQL for {total} stocks...\n")
        indicator_rows = []
        success = 0
        failed = []
        for i, ticker in enumerate(tickers, 1):
            try:
                df = load_stock_prices_df(ticker)
                if df is not None and len(df) > 0:
                    latest = _latest_row(df, today)
                    if latest is None:
                        failed.append(ticker)
                        continue
                    latest["Ticker"] = ticker
                    indicator_rows.append(latest)
                    success += 1
                    if i % 100 == 0:
                        print(f"  Read {i}/{total} stocks...")
                else:
                    failed.append(ticker)
            except Exception as e:
                failed.append(ticker)
                print(f"  Error reading {ticker}: {e}")
    else:
        csv_files = sorted(glob.glob(os.path.join(STOCK_DATA_DIR, "*.csv")))
        total = len(csv_files)

        if total == 0:
            print("No CSV files found in stock_data/. Nothing to merge.")
            return

        print(f"Reading latest values (till {today}) from {total} stock files...\n")

        indicator_rows = []
        success = 0
        failed = []

        for i, filepath in enumerate(csv_files, 1):
            ticker = os.path.basename(filepath).replace(".csv", "")
            try:
                df = pd.read_csv(filepath, index_col=0, parse_dates=True)
                if len(df) > 0:
                    # Take the newest bar on or before the system date
                    latest = _latest_row(df, today)
                    if latest is None:
                        failed.append(ticker)
                        continue
                    latest["Ticker"] = ticker
                    indicator_rows.append(latest)
                    success += 1
                    if i % 100 == 0:
                        print(f"  Read {i}/{total} files...")
                else:
                    failed.append(ticker)
            except Exception as e:
                failed.append(ticker)
                print(f"  Error reading {ticker}: {e}")

    print(f"Successfully read {success}/{total} files\n")

    # Create indicators DataFrame
    if not indicator_rows:
        print("No indicator data to merge.")
        return

    indicators_df = pd.DataFrame(indicator_rows)
    indicators_df = indicators_df.set_index("Ticker")

    # Every stock column is written back: new ones are appended, columns a
    # previous run already created are refreshed with today's values.
    new_cols = [c for c in indicators_df.columns if c not in original_cols]
    refreshed_cols = [c for c in indicators_df.columns if c in original_cols]
    print(f"Columns refreshed: {len(refreshed_cols)}, new columns: {len(new_cols)}")

    print("Merging with original dataset...")
    for col in indicators_df.columns:
        original_df[col] = indicators_df[col]

    # Save updated dataset
    print("Saving updated dataset...")
    if use_db:
        save_fundamentals_df(original_df)
    else:
        original_df.to_csv(CSV_PATH)

    print("\n" + "=" * 50)
    print("Dataset merge complete!")
    print(f"  Stocks: {len(original_df)}")
    print(
        f"  Total columns: {len(original_df.columns)} "
        f"(was {len(original_cols)}, +{len(original_df.columns) - len(original_cols)} new)"
    )
    if failed:
        print(f"  Skipped ({len(failed)}): {', '.join(failed[:20])}")
    print()


def rebuild_snapshot():
    """Rebuild stock_snapshot (or latest_snapshot.csv) from fresh fundamentals + technicals."""
    print("Rebuilding snapshot...")
    df = build_snapshot()
    as_of_vals = df["As_of"].astype(str) if "As_of" in df.columns else []
    as_of = sorted({a for a in as_of_vals if a})
    if is_db_configured():
        print("Snapshot written to PostgreSQL table: stock_snapshot")
    else:
        size_mb = os.path.getsize(SNAPSHOT_PATH) / (1024 * 1024)
        print(f"Snapshot written: {SNAPSHOT_PATH}")
        print(f"  Size: {size_mb:.2f} MB")
    print(f"  Rows: {len(df)}")
    print(f"  Columns: {len(df.columns)}")
    print(f"  As_of range: {as_of[0] if as_of else 'n/a'} .. {as_of[-1] if as_of else 'n/a'}")
    print()


def main():
    today, end = system_cutoff()
    print("=" * 50)
    print(f"System timestamp: {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"Updating data till {today}")
    print("=" * 50 + "\n")

    # 1. OHLCV up to the system date (indicator columns are dropped here)
    refresh_stock_data(end)

    # 2. Recompute every technical indicator from the fresh bars
    print("=" * 50)
    print("Refreshing technicals: running compute_indicators...\n")
    compute_indicators.main()

    # 3. Merge the newest row of every stock into nifty_500_data.csv
    print("=" * 50)
    merge_into_dataset(today)

    # 4. Rebuild the scanning snapshot from the refreshed data
    print("=" * 50)
    rebuild_snapshot()

    print("=" * 50)
    print(f"Update complete! Data is current till {today}")
    print("=" * 50)


if __name__ == "__main__":
    main()
