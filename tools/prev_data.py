from typing import Any, Dict, Union
import pandas as pd
from langchain_core.tools import tool

from .db import load_latest_stock_price_row


def _fetch_prev_data(ticker: str) -> Union[Dict[str, Any], str]:
    """Load the previous trading day's row from PostgreSQL stock_prices."""
    ticker = ticker.strip().upper()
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