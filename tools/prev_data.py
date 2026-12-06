from pathlib import Path
from typing import Any, Dict, Union
import pandas as pd
from langchain_core.tools import tool

from .db import is_db_configured, load_latest_stock_price_row

# Resolve directory once at module level
CURRENT_DIR = Path(__file__).resolve().parent
STOCK_DATA_DIR = CURRENT_DIR.parent / "stock_data"


def _fetch_prev_data(ticker: str) -> Union[Dict[str, Any], str]:
    """Helper function to load the previous day's row with native Python types."""
    ticker = ticker.strip().upper()

    if is_db_configured():
        raw = load_latest_stock_price_row(ticker)
        if raw is None and not ticker.endswith(".NS"):
            raw = load_latest_stock_price_row(f"{ticker}.NS")
        if raw is None:
            return f"Error: Data for ticker '{ticker}' does not exist in PostgreSQL stock_prices."
        result: Dict[str, Any] = {}
        for col, val in raw.items():
            if pd.isna(val):
                result[str(col)] = None
            elif hasattr(val, "item"):
                result[str(col)] = val.item()
            else:
                result[str(col)] = val
        return result

    # CSV fallback when PostgreSQL is not configured
    file_path = STOCK_DATA_DIR / f"{ticker}.csv"
    if not file_path.exists():
        file_path = STOCK_DATA_DIR / f"{ticker}.NS.csv"

    # Guard: file existence
    if not file_path.exists():
        return f"Error: Data file for ticker '{ticker}' does not exist in {STOCK_DATA_DIR}."

    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        return f"Error reading file for '{ticker}': {str(e)}"

    # Guard: empty data
    if df.empty:
        return f"Error: No data available in file for ticker '{ticker}'."

    # Extract the last row (most recent / previous trading day)
    last_row = df.iloc[-1]

    # Convert pandas/numpy types to native Python (str, float, int) for JSON serialization
    result: Dict[str, Any] = {}
    for col, val in last_row.items():
        if pd.isna(val):
            result[str(col)] = None
        elif isinstance(val, (pd.Timestamp, pd.Period)):
            result[str(col)] = str(val)
        elif hasattr(val, "item"):  # converts np.int64, np.float64, etc.
            result[str(col)] = val.item()
        else:
            result[str(col)] = val

    return result


@tool
def get_prev_data(ticker: str) -> Union[Dict[str, Any], str]:
    """
    Get the previous day's stock price and technical data for a given ticker symbol.

    Args:
        ticker (str): The stock ticker symbol (e.g., 'YESBANK' or 'YESBANK.NS').

    Returns:
        dict: A dictionary containing the previous day's columns (Open, High, Low, Close, Volume, etc.).
    """
    return _fetch_prev_data(ticker)