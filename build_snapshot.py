"""
Build stock_snapshot in PostgreSQL — the scanning source for the screener.

Merges fundamentals (stock_fundamentals) with the latest bar of every ticker in
stock_prices (technical indicators + As_of date) and derived columns.

Run manually:
    python build_snapshot.py
"""

from tools.base import build_snapshot


def main():
    df = build_snapshot()
    as_of_vals = df["As_of"].astype(str) if "As_of" in df.columns else []
    as_of = sorted({a for a in as_of_vals if a})
    print("Snapshot written to PostgreSQL table: stock_snapshot")
    print(f"  Rows: {len(df)}")
    print(f"  Columns: {len(df.columns)}")
    print(f"  As_of range: {as_of[0] if as_of else 'n/a'} .. {as_of[-1] if as_of else 'n/a'}")


if __name__ == "__main__":
    main()
