from tools import (
    valuation_analysis, growth_analysis, profitability_analysis,
    solvency_analysis, dividend_analysis, trend_analysis, breakout_analysis,
    volume_analysis, sentiment_analysis, composite_analysis, ANALYSIS_MAP,
)
from tools.screener import nifty500_screener_tool
from tools.prev_data import get_prev_data
from tools.cashflow_statement import get_cashflow_statement
from tools.balance_sheet_statement import get_balance_sheet
from tools.income_statement import get_income_statement
from tools.quant import build_quant_payload

items = [
    ("valuation", valuation_analysis), ("growth", growth_analysis),
    ("profitability", profitability_analysis), ("solvency", solvency_analysis),
    ("dividend", dividend_analysis), ("trend", trend_analysis),
    ("breakout", breakout_analysis), ("volume", volume_analysis),
    ("sentiment", sentiment_analysis), ("composite", composite_analysis),
    ("screener", nifty500_screener_tool), ("prev_data", get_prev_data),
    ("cashflow", get_cashflow_statement), ("balance", get_balance_sheet),
    ("income", get_income_statement), ("quant_payload", build_quant_payload),
]
for n, o in items:
    nm = getattr(o, "name", None)
    print(f"{n:16s} {type(o).__name__:16s} name={nm!r} invoke={hasattr(o, 'invoke')}")

print()
print("ANALYSIS_MAP ids:", sorted(ANALYSIS_MAP))
print("ANALYSIS_MAP[11] name:", ANALYSIS_MAP[11][1].name)
print("screener args:", list(nifty500_screener_tool.args))
print("statement tool args (cashflow):", getattr(get_cashflow_statement, "args", None))
print("prev_data args:", getattr(get_prev_data, "args", None))
