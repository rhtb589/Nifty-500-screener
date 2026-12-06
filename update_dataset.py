"""
One-shot dataset refresh in PostgreSQL, driven by the system timestamp.

Every run of `python update_dataset.py` performs the whole pipeline:

  1. stock_prices        -> OHLCV updated till TODAY in PostgreSQL
  2. technicals          -> compute_indicators.py regenerates indicators
  3. stock_fundamentals  -> newest indicator row merged into PostgreSQL
  4. stock_snapshot      -> rebuilt in PostgreSQL
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta

import pandas as pd

import compute_indicators
from download_data import download_stock, get_ticker_list
from tools.base import build_snapshot
from tools.db import (
    list_price_tickers,
    load_fundamentals_df,
    load_stock_prices_df,
    save_fundamentals_df,
    save_stock_prices_df,
)


def system_cutoff():
    today = datetime.now().date()
    return today, today + timedelta(days=1)


def refresh_stock_data(end):
    """Pull the latest OHLCV for every ticker, capped at `end`, into PostgreSQL."""
    tickers = get_ticker_list()
    total = len(tickers)

    print(f"Updating stock_prices in PostgreSQL till {end - timedelta(days=1)}\n")

    success = 0
    failed = []
    added_total = 0

    for i, ticker in enumerate(tickers, 1):
        try:
            df, note = download_stock(ticker, end=end)
            if df is not None and len(df) > 0:
                save_stock_prices_df(ticker, df)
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
    """Merge each stock's newest indicator row (<= today) into PostgreSQL."""
    print("Loading stock_fundamentals from PostgreSQL...")
    original_df = load_fundamentals_df()
    if original_df is None or original_df.empty:
        raise RuntimeError("PostgreSQL table 'stock_fundamentals' is empty.")
    original_cols = set(original_df.columns)
    print(f"Original dataset: {len(original_df)} stocks, {len(original_df.columns)} columns\n")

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

    print(f"Successfully read {success}/{total} stocks\n")

    if not indicator_rows:
        print("No indicator data to merge.")
        return

    indicators_df = pd.DataFrame(indicator_rows).set_index("Ticker")

    new_cols = [c for c in indicators_df.columns if c not in original_cols]
    refreshed_cols = [c for c in indicators_df.columns if c in original_cols]
    print(f"Columns refreshed: {len(refreshed_cols)}, new columns: {len(new_cols)}")

    print("Merging with stock_fundamentals...")
    for col in indicators_df.columns:
        original_df[col] = indicators_df[col]

    print("Saving updated dataset to PostgreSQL...")
    save_fundamentals_df(original_df)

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
    """Rebuild stock_snapshot in PostgreSQL from fresh fundamentals + technicals."""
    print("Rebuilding snapshot...")
    df = build_snapshot()
    as_of_vals = df["As_of"].astype(str) if "As_of" in df.columns else []
    as_of = sorted({a for a in as_of_vals if a})
    print("Snapshot written to PostgreSQL table: stock_snapshot")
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
