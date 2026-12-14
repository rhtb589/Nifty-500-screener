import html
import os
import re
import dotenv
from flask import Flask, render_template, jsonify, request, redirect
from tools import (
    ANALYSIS_MAP, ANALYSIS_LIST,
    valuation_analysis, growth_analysis, profitability_analysis,
    solvency_analysis, dividend_analysis, trend_analysis,
    breakout_analysis, volume_analysis, sentiment_analysis,
    composite_analysis
)
from tools.composite import compute_factors
from tools.market import (
    compare_stocks, get_market_pulse, reset_market_cache, visual_screen,
)
from tools.screener import nifty500_screener_tool
from tools.prev_data import get_prev_data
from tools.base import (
    format_inr, get_indicator_names, get_indicator_series,
    get_ticker_options, get_stock_overview, get_stock_chart,
    get_row, safe_float, reset_caches, resolve_ticker,
)
from tools.cashflow_statement import build_cashflow_payload , get_cashflow_statement
from tools.balance_sheet_statement import build_balance_sheet_payload , get_balance_sheet
from tools.income_statement import build_income_statement_payload , get_income_statement
from tools.quant import build_quant_payload
from tools.hedge import (
    analyze_hedge_pair, find_sector_compatible_hedges, reset_hedge_cache,
)
from tools.stat_arb import (
    build_pair_payload, build_stat_arb_payload, parse_stat_arb_params,
)
from tools.news import (
    analyze_custom_headline,
    get_all_recommendations,
    get_events_filtered,
    get_news_dashboard_stats,
    get_news_event,
    get_recommendation_detail,
    get_scheduler_status,
    get_sources_list,
    initialize_news_service,
    refresh_news_feeds,
    update_scheduler_config,
)
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage

app = Flask(__name__)
dotenv.load_dotenv()

_llm = None


def _get_llm():
    """Lazily initialize the Gemini chat model so missing keys don't block the app."""
    global _llm
    if _llm is None:
        from langchain_google_genai import ChatGoogleGenerativeAI
        api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError(
                "Ask AI requires GOOGLE_API_KEY (or GEMINI_API_KEY) to be set in .env. "
                "All Screener, Quant, Financial Statement, and Stat-Arb features work without it."
            )
        _llm = ChatGoogleGenerativeAI(
            model=os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            temperature=0.2,
        )
    return _llm

# ---------------------------------------------------------------------------
# Central tool registry — the single source of truth for everything Ask AI may
# call. `bind_tools`, the dispatch loop, the unknown-tool reply and the prompt
# guide are all derived from this one list, so a tool added here is reachable
# from the chat automatically.
# ---------------------------------------------------------------------------
ANALYSIS_TOOLS = [
    valuation_analysis, growth_analysis, profitability_analysis,
    solvency_analysis, dividend_analysis, trend_analysis,
    breakout_analysis, volume_analysis, sentiment_analysis,
    composite_analysis,
]
STATEMENT_TOOLS = [get_cashflow_statement, get_balance_sheet, get_income_statement]
OTHER_TOOLS = [nifty500_screener_tool, get_prev_data]

CHAT_TOOLS = ANALYSIS_TOOLS + OTHER_TOOLS + STATEMENT_TOOLS
TOOL_REGISTRY = {t.name: t for t in CHAT_TOOLS}
assert len(TOOL_REGISTRY) == len(CHAT_TOOLS), "duplicate tool name in TOOL_REGISTRY"

MAX_TOOL_ITERATIONS = 5


def _tool_reply(tool_messages: list, tc: dict, content: str):
    """Append an AIMessage(tool_calls=[tc]) + ToolMessage pair so the model
    always receives a result for every tool call — including failures and
    unknown tools. Missing that pair makes the next invoke fail."""
    tool_messages.append(AIMessage(content="", tool_calls=[tc]))
    tool_messages.append(ToolMessage(
        content=content,
        tool_call_id=tc.get("id", ""),
    ))


def _content_text(content) -> str:
    """Normalize an AIMessage content (str, or list of content blocks) to str."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text", block)))
            else:
                parts.append(str(block))
        return "\n".join(p for p in parts if p)
    return str(content)


def _history_text(content: str) -> str:
    """Compact screener HTML tables in earlier turns into plain-text rows so the
    conversation history stays small enough to keep the full chat in context."""
    if not content or "screener-table-wrap" not in content:
        return content
    head, _, rest = content.partition('<div class="screener-table-wrap">')
    rows = re.findall(r"<tr.*?</tr>", rest, flags=re.S)
    lines = []
    for r in rows[:25]:
        cells = [
            re.sub(r"<.*?>", "", c).strip()
            for c in re.findall(r"<t[hd].*?</t[hd]>", r, flags=re.S)
        ]
        if cells:
            lines.append(" | ".join(cells))
    omitted = len(rows) - len(lines)
    tail = f"\n[... {omitted} more matching stocks omitted ...]" if omitted > 0 else ""
    return head + "\n".join(lines) + tail


# ---------------------------------------------------------------------------
# Tool result rendering — every tool payload is turned into plain text the LLM
# can read, whatever shape it happens to have.
# ---------------------------------------------------------------------------
def _num(v) -> str:
    """Human-readable number: money-scale values get thousands separators,
    ratios keep their decimals, NaN/inf become '--'."""
    if v is None:
        return "--"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        if v != v or v in (float("inf"), float("-inf")):
            return "--"
        if abs(v) >= 1_000_000:
            return f"{v:,.0f}"
        return f"{v:,.2f}".rstrip("0").rstrip(".")
    if isinstance(v, int):
        return f"{v:,}" if abs(v) >= 1_000_000 else str(v)
    return str(v)


def _format_statement(name: str, payload: dict) -> str:
    """Render a financial-statement payload (kpis + sections + summary) as text."""
    label = {
        "get_cashflow_statement": "Cash Flow Statement",
        "get_balance_sheet": "Balance Sheet",
        "get_income_statement": "Income Statement",
    }.get(name, name)
    ticker = str(payload.get("ticker") or "")
    company = str(payload.get("name") or ticker)

    periods = [
        str(p.get("label") or p.get("date") or "")
        for p in (payload.get("periods") or [])
        if isinstance(p, dict)
    ]
    lines = [f"{label} \u2014 {company} ({ticker})"]
    if periods:
        lines.append("Periods (oldest \u2192 newest): " + " | ".join(periods))

    kpis = [k for k in (payload.get("kpis") or []) if isinstance(k, dict)]
    if kpis:
        lines.append("")
        lines.append("Key figures:")
        for k in kpis:
            bits = [str(k.get("label") or k.get("key") or "")]
            if k.get("latest") is not None:
                bits.append(f"latest {_num(k['latest'])}")
            if k.get("prior") is not None:
                bits.append(f"prior {_num(k['prior'])}")
            if k.get("yoy_pct") is not None:
                bits.append(f"YoY {k['yoy_pct']:+.1f}%")
            lines.append("  - " + ", ".join(bits))

    summary = payload.get("summary") or []
    if summary:
        lines.append("")
        lines.append("Insights:")
        lines.extend(f"- {s}" for s in summary)

    sections = [s for s in (payload.get("sections") or []) if isinstance(s, dict)]
    if sections:
        lines.append("")
        lines.append("Full statement (money values in INR):")
        for i, sec in enumerate(sections, 1):
            lines.append(f"{i}. {sec.get('title') or sec.get('key') or ''}")
            for row in sec.get("rows") or []:
                if not isinstance(row, dict):
                    continue
                values = row.get("values") or []
                rendered = " | ".join("--" if v is None else _num(v) for v in values)
                indent = "   " if row.get("indent") else "  "
                lines.append(f"{indent}{row.get('label')}: {rendered}")
    return "\n".join(lines)


def _format_row(payload: dict) -> str:
    """Render a flat column dictionary (get_prev_data) as text."""
    lines = [f"{k}: {_num(v)}" for k, v in payload.items() if v is not None]
    if not lines:
        return "No data available for that ticker."
    return (
        "Most recent completed trading-day data (column: value):\n"
        + "\n".join(lines)
    )


def _format_tool_result(name: str, result) -> str:
    """Turn any non-screener tool result into text for the model.

    Handles the three payload shapes in the codebase:
      * analysis tools  -> {"metrics": [...], "chart": ..., "summary": [...]}
      * statement tools -> {"kpis": [...], "sections": [...], "summary": [...]}
      * get_prev_data   -> a flat {column: value} dict, or an error string.
    """
    if isinstance(result, str):
        return result
    if not isinstance(result, dict):
        return str(result)
    if "sections" in result or "kpis" in result:
        return _format_statement(name, result)

    metrics = result.get("metrics") or []
    summary = result.get("summary") or []
    if metrics or summary:
        metrics_text = ", ".join(
            f"{m.get('label')}: {m.get('value')}"
            for m in metrics
            if isinstance(m, dict) and m.get("value") not in (None, "--")
        )
        summary_text = "\n".join(str(s) for s in summary)
        return f"Metrics: {metrics_text}\nSummary:\n{summary_text}"

    return _format_row(result)


def _screener_table_html(tool_result: dict) -> str:
    """Build the HTML table the chat view renders for screener results."""
    results = tool_result.get("results") or []
    DISPLAY_CHAT_COLS = [
        "Ticker", "shortName", "currentPrice", "trailingPE",
        "returnOnEquity", "profitMargins", "dividendYield",
        "marketCap", "fiftyDayAverage", "52WeekChange",
    ]
    # Always show the indicators the scan filtered/sorted on
    query_cols = tool_result.get("query_columns", []) or []
    headers = []
    for h in DISPLAY_CHAT_COLS + list(query_cols):
        if h in results[0] and h not in headers:
            headers.append(h)
    display_results = results

    # Units verified against the CSVs:
    #   percent-as-is columns already hold e.g. 1.64 for 1.64%
    #   ratio columns hold 0.19 for 19% and must be x100
    _PCT_AS_IS = {
        "dividendYield", "regularMarketChangePercent",
        "fulldayChangePercent", "debtToEquity",
        "price_position_52w", "dist_from_50dma",
        "dist_from_200dma", "bb_width", "donchian_width",
        "kc_width",
    }
    _PCT_RATIO = {
        "profitMargins", "revenueGrowth", "earningsGrowth",
        "returnOnEquity", "returnOnAssets", "payoutRatio",
        "52WeekChange",
    }
    _MONEY_COLS = {
        "previousClose", "regularMarketChange", "regularMarketOpen",
        "regularMarketPreviousClose", "fiftyTwoWeekLow",
        "fiftyTwoWeekHigh", "trailingEps", "forwardEps", "eps",
        "VWAP", "Open", "High", "Low", "Close",
        "SMA_20", "SMA_50", "SMA_100", "SMA_200",
        "EMA_20", "EMA_50", "EMA_100", "EMA_200",
    }

    def _fmt_val(v, h):
        if v is None:
            return "--"
        if isinstance(v, str):
            return v
        if isinstance(v, bool):
            return str(v)
        # numpy scalars (int64/float64) and pandas NA all land here
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return str(v)
        if fv != fv or fv in (float("inf"), float("-inf")):
            return "--"
        if h in _PCT_AS_IS:
            return f"{fv:.2f}%"
        if (h in _PCT_RATIO or h.startswith(("RETURN_", "QOQ_"))
                or "margin" in h.lower() or "growth" in h.lower()):
            return f"{fv*100:.2f}%"
        if ("cap" in h.lower() or h.endswith("Price")
                or h.endswith("Average") or h in _MONEY_COLS):
            return format_inr(fv)
        if fv.is_integer() and abs(fv) < 1e15:
            return f"{fv:,.0f}"
        return f"{fv:.2f}"

    header_html = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    rows_html = ""
    for idx, r in enumerate(display_results, 1):
        row_cls = "screener-row-even" if idx % 2 == 0 else "screener-row-odd"
        cell_parts = []
        for h in headers:
            val_str = html.escape(str(_fmt_val(r.get(h), h)))
            if h == "Ticker":
                cell_parts.append(
                    f'<td><a href="#" class="screener-ticker-link" data-ticker="{val_str}">{val_str}</a></td>'
                )
            else:
                cell_parts.append(f"<td>{val_str}</td>")
        rows_html += f'<tr class="{row_cls}"><td class="screener-idx">{idx}</td>{"".join(cell_parts)}</tr>'

    return (
        '<div class="screener-table-wrap"><table class="screener-table">'
        f'<thead><tr><th>#</th>{header_html}</tr></thead>'
        f'<tbody>{rows_html}</tbody></table></div>'
    )


def _format_screener_result(tool_result: dict):
    """Return (text for the model, html table for the UI) for a screener run."""
    total = int(tool_result.get("total_matches") or 0)
    results = tool_result.get("results") or []
    if not results:
        return (
            "No stocks matched the given criteria. Tell the user that, and "
            "suggest relaxing one or two of the filters.",
            None,
        )
    table = _screener_table_html(tool_result)
    text = (
        f"Found {total} stocks matching your criteria. The result table is "
        "attached below and is shown to the user automatically — do NOT copy, "
        "rebuild or paraphrase that HTML table into your reply.\n\n"
        f"{table}\n\n"
        "Reply with text ONLY: a short 3-6 line summary of the most notable "
        "matches (tickers, what stands out, caveats) plus the total number of "
        "matches. Do not restate every row — the table already shows them."
    )
    return text, table


# Matches any copy of the screener table a model may echo back: fenced in a
# code block, wrapped in the container div, or emitted as a bare table.
_SCREENER_BLOCK_RE = re.compile(
    r"[ \t]*```[a-zA-Z]*[ \t]*\r?\n?"
    r"<div class=\"screener-table-wrap\">.*?</div>\s*```"
    r"|<div class=\"screener-table-wrap\">.*?</div>"
    r"|<table class=\"screener-table\">.*?</table>",
    flags=re.S,
)


def _strip_screener_tables(text: str) -> str:
    """Remove every copy of the screener table from a model reply.

    The table is attached separately by ask_ai, so exactly one rendering
    reaches the UI no matter how often the model repeats it.
    """
    if not text or "screener-table" not in text:
        return text
    text = _SCREENER_BLOCK_RE.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _execute_tool_call(tc: dict, default_ticker: str | None):
    """Run one tool call from the model.

    Returns (text_for_the_model, screener_table_html_or_None). Every failure is
    converted into feedback text instead of an exception so the loop always
    completes and the model can recover or explain the problem to the user.
    """
    name = tc.get("name") or ""
    args = tc.get("args") or {}
    if not isinstance(args, dict):
        args = {}

    tool = TOOL_REGISTRY.get(name)
    if tool is None:
        known = ", ".join(sorted(TOOL_REGISTRY))
        return (
            f"Unknown tool '{name}'. Available tools: {known}. "
            "Call one of those instead.",
            None,
        )

    print(f"[chat] tool {name}")

    if name == "screen_nifty500":
        try:
            result = tool.invoke(args)
        except Exception as e:
            return (
                f"Screener error: {e}. Fix the pandas query and call the tool "
                "again, or explain the problem to the user.",
                None,
            )
        if not isinstance(result, dict):
            return (f"Screener returned an unexpected result: {result}", None)
        return _format_screener_result(result)

    tool_ticker = str(args.get("ticker") or default_ticker or "TCS.NS").strip()
    if not tool_ticker:
        tool_ticker = "TCS.NS"
    try:
        result = tool.invoke({"ticker": tool_ticker})
    except Exception as e:
        return (
            f"Tool '{name}' failed for '{tool_ticker}': {e}. Try a different "
            "ticker from the dataset, or tell the user that data is unavailable.",
            None,
        )
    return (_format_tool_result(name, result), None)


# ---------------------------------------------------------------------------
# Prompt guides
# ---------------------------------------------------------------------------
TICKER_GUIDANCE = """If the user asks about a stock by name, resolve it to the ticker with the closest
symbol, or the stock with a similar name in the shortName column of the dataset.
Always use the short name while addressing the stock in your response, and use the
full name in the summary of the analysis."""

_ANALYSIS_TOOL_DOCS = [
    ("valuation_analysis", "Relative valuation & multiples"),
    ("growth_analysis", "GARP & PEG modeling"),
    ("profitability_analysis", "Profitability & DuPont decomposition"),
    ("solvency_analysis", "Solvency, liquidity & distress screening"),
    ("dividend_analysis", "Dividend sustainability & cash yield"),
    ("trend_analysis", "Trend regime & moving average alignment"),
    ("breakout_analysis", "Support, resistance & breakout proximity"),
    ("volume_analysis", "Volume anomaly & accumulation signals"),
    ("sentiment_analysis", "Analyst consensus & price targets"),
    ("composite_analysis", "Multi-factor composite quant score"),
]

_STATEMENT_TOOL_DOCS = [
    ("get_cashflow_statement", "Cash flow statement"),
    ("get_balance_sheet", "Balance sheet"),
    ("get_income_statement", "Income statement"),
]

_SCREENER_GUIDE = """11. screen_nifty500 — Executes pandas filter code against 500 Indian stocks.
    Takes a 'query' parameter: Python pandas code that filters the DataFrame 'df'.
    ALL matching stocks are returned automatically — do NOT use .head() unless user asks for a specific number.

    ALIASES (also accepted): price/close → currentPrice, pe/trailing_pe → trailingPE,
    pb/price_to_book → priceToBook, market_cap → marketCap, roe → returnOnEquity,
    profit_margin → profitMargins, dividend_yield → dividendYield

    CRITICAL SYNTAX RULES:
    1. Always use parentheses around EACH comparison when combining with & or |:
       CORRECT: df = df[(df['trailingPE'] < 20) & (df['dividendYield'] > 0.02)]
       WRONG:   df = df[df['trailingPE'] < 20 & df['dividendYield'] > 0.02]
    2. For "less than" use < operator, for "greater than" use > operator
    3. For "less than or equal" use <=, for "greater than or equal" use >=

    EXAMPLES OF CORRECT QUERIES:
    - "stocks with price less than 50":
      df = df[df['currentPrice'] < 50]
    - "stocks with PE ratio less than 20":
      df = df[df['trailingPE'] < 20]
    - "stocks with dividend yield greater than 3%":
      df = df[df['dividendYield'] > 0.03]
    - "stocks with market cap greater than 1 trillion":
      df = df[df['marketCap'] > 1e12]
    - "stocks with ROE greater than 15% and profit margin greater than 10%":
      df = df[(df['returnOnEquity'] > 0.15) & (df['profitMargins'] > 0.10)]
    - "stocks with ROE greater than 15% or profit margin greater than 10%":
      df = df[(df['returnOnEquity'] > 0.15) | (df['profitMargins'] > 0.10)]
    - "sort by price ascending":
      df = df.sort_values('currentPrice')
    - "top 10 stocks by market cap":
      df = df.sort_values('marketCap', ascending=False).head(10)

    - if there are queries with multiple filtering then merge the queries instead of chaining them
    - if a question about previous day and current day is asked first scan for current day and then
      scan for previous day and then compare the two results and give the answer"""


def _build_tool_guide() -> str:
    """Compose the tool section of the system prompt straight from the
    registry, so the model's list of tools can never drift from the code."""
    parts = [
        f"You have access to {len(TOOL_REGISTRY)} tools:",
        "",
        "Single-stock analysis tools (take a ticker string, return metrics + summary):",
    ]
    parts += [f"{i}. {n} \u2014 {d}" for i, (n, d) in enumerate(_ANALYSIS_TOOL_DOCS, 1)]
    parts += ["", "Stock screener tool:", _SCREENER_GUIDE, "",
              "Financial statement tools (take a ticker string, return the full statement):"]
    parts += [f"{i}. {n} \u2014 {d}" for i, (n, d) in enumerate(_STATEMENT_TOOL_DOCS, 12)]
    parts += [
        f"{12 + len(_STATEMENT_TOOL_DOCS)}. get_prev_data \u2014 Most recent completed "
        "trading-day price, volume and technical indicators for one ticker "
        "(returns the raw column dictionary).",
        "",
        "When a user asks about metrics, valuations, trends, or any financial data for a "
        "specific stock, use the analysis tools or the statement tools.",
        "When a user asks to find, filter, or screen stocks matching criteria, use "
        "screen_nifty500.",
        "When a user asks about the previous trading day for a stock, use get_prev_data.",
        "Always provide clear, concise, and actionable insights. Use Indian Rupee (₹) "
        "formatting when discussing prices.",
        "",
        "RESPONSE FORMAT for screener results:",
        "- The screener table is attached to your reply automatically and shown to "
        "the user on its own. Never copy, rebuild or paraphrase the HTML table "
        "into your message.",
        "- Your reply must be text ONLY: a short summary highlighting the top 5-10 "
        "most notable picks with brief reasoning, plus the total number of matches.",
        "- Do NOT list every row in plain text — the table already shows them.",
        "",
        "IMPORTANT TOOL RULES:",
        "- After calling ANY tool and receiving results, present those results directly to "
        "the user. DO NOT call the same tool again.",
        "- Each tool returns complete data. One call is enough.",
        "- After receiving tool results, write your final response to the user summarizing "
        "the findings.",
    ]
    return "\n".join(parts)


TOOL_GUIDE = _build_tool_guide()

# Fail fast at import time if the prompt and the registry ever disagree.
assert sorted(
    [n for n, _ in _ANALYSIS_TOOL_DOCS]
    + ["screen_nifty500"]
    + [n for n, _ in _STATEMENT_TOOL_DOCS]
    + ["get_prev_data"]
) == sorted(TOOL_REGISTRY), "TOOL_GUIDE is out of sync with TOOL_REGISTRY"

CONVERSATION_GUIDE = """CONVERSATION RULES:
- This is an ongoing, multi-turn conversation. Every message below is part of the
  running conversation — read it before answering, and never treat a question in isolation.
- Answer the user's LATEST question, using the earlier turns to resolve references such as
  "this stock", "it", "this", "what would you suggest", "should I buy", "compare them", or
  "how about the other one".
- If the figures or analysis needed to answer are already present in the conversation
  history or in the analysis findings above, answer directly from them — do NOT call the
  same tool again just to re-fetch data you already have.
- Recommendations, suggestions, and opinions are welcome: base them on the data discussed
  in this conversation and clearly state the reasoning and any risks.
- Every turn MUST end with a final, plain-language answer written for the user. Never end a
  turn on a tool call, and never return an empty response.
- If something is genuinely missing (for example, no stock has been mentioned yet), ask one
  short clarifying question instead of failing silently."""


# ---------------------------------------------------------------------------
# Server-side chat history.
#
# The conversation lives in process memory only, so it is wiped the moment the
# server restarts: a restarted session always begins with an empty chat. The
# browser keeps no copy of its own — it renders whatever history the server
# returns for the session id.
# ---------------------------------------------------------------------------
SESSIONS: dict[str, list] = {}
SESSION_HISTORY_LIMIT = 100   # messages kept per session (50 turns)
SESSION_REPLAY_WINDOW = 30    # messages replayed into the prompt
MAX_SESSIONS = 500            # bound on distinct sessions held in memory


def _session_key(raw) -> str:
    key = str(raw or "default").strip() or "default"
    return key[:128]


def _remember(session_id: str, role: str, content: str) -> None:
    history = SESSIONS.setdefault(session_id, [])
    history.append({"role": role, "content": content})
    if len(history) > SESSION_HISTORY_LIMIT:
        del history[:-SESSION_HISTORY_LIMIT]
    # Keep memory bounded: drop the least recently used session.
    while len(SESSIONS) > MAX_SESSIONS:
        SESSIONS.pop(next(iter(SESSIONS)))


# ---------------------------------------------------------------------------
# Ask AI — the chat entry point. The user's message is an explicit input
# (`query`); everything else is optional context. History is read from and
# written back to SESSIONS under `session_id`.
# ---------------------------------------------------------------------------
def ask_ai(
    query: str,
    ticker: str | None = None,
    analysis_id=None,
    session_id: str = "default",
) -> dict:
    """Answer one chat turn and persist it.

    Returns {"reply": str, "history": [{role, content}, ...]} where history is
    the full conversation for `session_id` (empty right after a restart).
    """
    query = str(query or "").strip()
    if not query:
        raise ValueError("No query provided")

    overview = None
    if ticker:
        try:
            overview = get_stock_overview(ticker)
        except Exception:
            overview = None

    analysis_name = ""
    analysis_summary = ""
    if analysis_id and analysis_id in ANALYSIS_MAP and ticker:
        analysis_name = ANALYSIS_MAP[analysis_id][0]
        try:
            result = ANALYSIS_MAP[analysis_id][1].invoke(ticker)
            summary_lines = result.get("summary", [])
            analysis_summary = "\n".join(f"- {s}" for s in summary_lines) if summary_lines else "No summary available."
        except Exception:
            analysis_summary = "Analysis data unavailable."

    if overview:
        if analysis_name:
            analysis_block = (
                f"Current analysis: {analysis_name}\n"
                f"Analysis findings:\n{analysis_summary or 'No summary available.'}"
            )
        else:
            analysis_block = (
                "No specific analysis tab is open \u2014 use the tools to fetch whatever "
                "data the user asks about."
            )
        system_prompt = f"""You are a financial analysis assistant for the Indian stock market.
You are currently analyzing **{ticker}** \u2014 {overview['name']}.
Sector: {overview['sector']} | Industry: {overview['industry']}

Key stock metrics:
{chr(10).join(f"- {m['label']}: {m['value']}" for m in overview['metrics'])}

{analysis_block}

{TICKER_GUIDANCE}

{TOOL_GUIDE}

{CONVERSATION_GUIDE}"""
    else:
        system_prompt = f"""You are a financial analysis assistant for the Indian stock market.
You answer questions about Indian stocks, financial markets, financial statements and
investment analysis \u2014 whether or not a stock is selected in the UI.

{TICKER_GUIDANCE}

{TOOL_GUIDE}

{CONVERSATION_GUIDE}"""

    history = SESSIONS.setdefault(session_id, [])

    langchain_messages = [SystemMessage(content=system_prompt)]
    # Replay the conversation so follow-up questions keep their context.
    # Older turns are trimmed, but a turn is never split (we always start on a
    # user message) and older turns stay in SESSIONS for later turns.
    for msg in history[-SESSION_REPLAY_WINDOW:]:
        role = msg.get("role", "user")
        content = _history_text(msg.get("content", ""))
        if not content:
            continue
        if role == "user":
            langchain_messages.append(HumanMessage(content=content))
        elif role == "assistant":
            langchain_messages.append(AIMessage(content=content))
    while len(langchain_messages) > 1 and isinstance(langchain_messages[1], AIMessage):
        langchain_messages.pop(1)
    langchain_messages.append(HumanMessage(content=query))

    llm_instance = _get_llm()
    bound_llm = llm_instance.bind_tools(CHAT_TOOLS)
    response = bound_llm.invoke(langchain_messages)

    screener_tables: list[str] = []
    iteration = 0
    tool_messages = []
    while response.tool_calls and iteration < MAX_TOOL_ITERATIONS:
        iteration += 1
        for tc in response.tool_calls:
            text, table = _execute_tool_call(tc, ticker)
            if table and table not in screener_tables:
                screener_tables.append(table)
            _tool_reply(tool_messages, tc, text)
        langchain_messages.extend(tool_messages)
        tool_messages = []
        response = bound_llm.invoke(langchain_messages)

    reply = _content_text(getattr(response, "content", "")).strip()
    if not reply or getattr(response, "tool_calls", None):
        # The model either returned nothing, or stopped on an unanswered tool
        # call. Nudge it once — this time without tools bound — so it must
        # answer from the conversation history instead of failing silently.
        nudge = list(tool_messages)
        for tc in getattr(response, "tool_calls", None) or []:
            _tool_reply(
                nudge, tc,
                "No new data is available for that call. Use the results "
                "already present in this conversation and answer the "
                "user's question directly.",
            )
        nudge.append(HumanMessage(
            content=(
                "Give your final answer to my last question now, using the "
                "analysis, figures and earlier answers already discussed in "
                "this conversation. Do not call any more tools."
            )
        ))
        try:
            reply = _content_text(
                llm_instance.invoke(langchain_messages + nudge).content
            ).strip()
        except Exception:
            reply = ""
    if not reply:
        reply = ("I could not produce a response for that. Please rephrase "
                 "your question, or name the stock you would like me to look at.")

    # Exactly one table per screener result: drop any copy the model echoed
    # into its reply, then attach our own rendering once.
    if screener_tables:
        reply = _strip_screener_tables(reply)
        if not reply:
            reply = "Here are the stocks that matched your criteria:"
        reply = (reply.rstrip() + "\n\n" + "\n\n".join(screener_tables)).strip()

    _remember(session_id, "user", query)
    _remember(session_id, "assistant", reply)
    return {"reply": reply, "history": list(history)}


@app.route("/")
def index():
    return render_template("index.html", analyses=ANALYSIS_LIST)


@app.route("/api/tickers")
def api_tickers():
    return jsonify(get_ticker_options())


@app.route("/api/stock/<ticker>")
def api_stock(ticker):
    try:
        data = get_stock_overview(ticker)
        key = data["ticker"]
        try:
            data["chart"] = get_stock_chart(key)
        except Exception:
            data["chart"] = ""
        try:
            fac = compute_factors(key)
            score = fac.get("composite")
            data["composite"] = {
                "score": round(float(score), 1) if score == score else None,
                "grade": fac.get("grade", "N/A"),
            }
        except Exception:
            data["composite"] = {"score": None, "grade": "N/A"}
        try:
            data["indicator_names"] = get_indicator_names(key)
        except Exception:
            data["indicator_names"] = []
        return jsonify(data)
    except ValueError as e:
        return jsonify({"error": str(e)}), 404
    except Exception as e:
        return jsonify({"error": f"Failed to load stock data: {str(e)}"}), 500


@app.route("/api/indicator_series/<ticker>")
def api_indicator_series(ticker):
    """Full time-series values from stock_data/{ticker}.csv for requested indicator(s)."""
    raw_cols = (request.args.get("cols") or request.args.get("col") or "").strip()
    cols = [c.strip() for c in raw_cols.split(",") if c.strip()] if raw_cols else None
    try:
        return jsonify(get_indicator_series(ticker, cols))
    except ValueError as e:
        return jsonify({"error": str(e)}), 404
    except Exception as e:
        return jsonify({"error": f"Failed to load indicator series: {str(e)}"}), 500


@app.route("/api/market/pulse")
def api_market_pulse():
    """Market breadth, sector breakdown, leaders, and screener preset counts."""
    try:
        return jsonify(get_market_pulse())
    except Exception as e:
        return jsonify({"error": f"Failed to load market pulse: {str(e)}"}), 500


@app.route("/api/screener", methods=["GET", "POST"])
def api_screener():
    """Visual screener endpoint supporting presets, filters, and sorting."""
    params = request.get_json(silent=True) if request.method == "POST" else request.args.to_dict()
    if not isinstance(params, dict):
        params = {}
    try:
        return jsonify(visual_screen(params))
    except Exception as e:
        return jsonify({"error": f"Screener failed: {str(e)}"}), 500


@app.route("/api/compare")
def api_compare():
    """Side-by-side multi-stock comparison for 2-4 tickers."""
    raw = (request.args.get("tickers") or "").strip()
    tickers = [t.strip() for t in raw.split(",") if t.strip()]
    try:
        return jsonify(compare_stocks(tickers))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"Comparison failed: {str(e)}"}), 500


@app.route("/cashflow/<ticker>")
def cashflow_page(ticker):
    """Standalone Cash Flow Statement dashboard (dark theme, Plotly)."""
    try:
        key = resolve_ticker(ticker)
        get_row(key)
    except (ValueError, KeyError):
        return redirect("/")
    return render_template("cashflow.html", ticker=key)


@app.route("/api/cashflow/<ticker>")
def api_cashflow(ticker):
    try:
        return jsonify(build_cashflow_payload(ticker))
    except ValueError as e:
        return jsonify({"error": str(e)}), 404
    except Exception as e:
        return jsonify({"error": f"Failed to load cash flow statement: {str(e)}"}), 500


@app.route("/balance_sheet/<ticker>")
def balance_sheet_page(ticker):
    """Standalone Balance Sheet dashboard (dark theme, Plotly)."""
    try:
        key = resolve_ticker(ticker)
        get_row(key)
    except (ValueError, KeyError):
        return redirect("/")
    return render_template("balance_sheet.html", ticker=key)


@app.route("/api/balance_sheet/<ticker>")
def api_balance_sheet(ticker):
    try:
        return jsonify(build_balance_sheet_payload(ticker))
    except ValueError as e:
        return jsonify({"error": str(e)}), 404
    except Exception as e:
        return jsonify({"error": f"Failed to load balance sheet: {str(e)}"}), 500


@app.route("/income_statement/<ticker>")
def income_statement_page(ticker):
    """Standalone Income Statement dashboard (dark theme, Plotly)."""
    try:
        key = resolve_ticker(ticker)
        get_row(key)
    except (ValueError, KeyError):
        return redirect("/")
    return render_template("income_statement.html", ticker=key)


@app.route("/api/income_statement/<ticker>")
def api_income_statement(ticker):
    try:
        return jsonify(build_income_statement_payload(ticker))
    except ValueError as e:
        return jsonify({"error": str(e)}), 404
    except Exception as e:
        return jsonify({"error": f"Failed to load income statement: {str(e)}"}), 500


@app.route("/quant/<ticker>")
def quant_page(ticker):
    """Standalone Quantitative Analysis dashboard (dark theme, Plotly)."""
    try:
        key = resolve_ticker(ticker)
        get_row(key)
    except (ValueError, KeyError):
        return redirect("/")
    return render_template("quant.html", ticker=key)


@app.route("/api/quant/<ticker>")
def api_quant(ticker):
    try:
        return jsonify(build_quant_payload(ticker))
    except ValueError as e:
        return jsonify({"error": str(e)}), 404
    except Exception as e:
        return jsonify({"error": f"Failed to load quantitative analysis: {str(e)}"}), 500


@app.route("/api/quant/<ticker>/hedge/candidates")
def api_quant_hedge_candidates(ticker):
    """Sector-wise hedge compatibility scan for one Quant stock vs the Nifty 500."""
    sector = request.args.get("sector", "ALL")
    mode = request.args.get("mode", "all")
    try:
        limit = int(request.args.get("limit", "80"))
    except ValueError:
        limit = 80
    try:
        return jsonify(find_sector_compatible_hedges(ticker, sector=sector, mode=mode, limit=limit))
    except ValueError as e:
        return jsonify({"error": str(e)}), 404
    except Exception as e:
        return jsonify({"error": f"Failed to scan hedge candidates: {str(e)}"}), 500


@app.route("/api/quant/<ticker>/hedge/compare")
def api_quant_hedge_compare(ticker):
    """Head-to-head hedge analysis of Quant stock A against comparison stock B."""
    vs_ticker = request.args.get("vs")
    try:
        return jsonify(analyze_hedge_pair(ticker, vs_ticker))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"Failed to compute hedge comparison: {str(e)}"}), 500


@app.route("/stat_arb")
@app.route("/stat_arb/<ticker>")
def stat_arb_page(ticker=None):
    """Standalone Statistical Arbitrage Lab: pick two stocks (or auto-scan a
    sector) and backtest the pairs strategy on them."""
    key = None
    if ticker:
        try:
            key = resolve_ticker(ticker)
            get_row(key)
        except (ValueError, KeyError):
            key = None
    return render_template("stat_arb.html", ticker=key)


@app.route("/api/stat_arb/pair")
def api_stat_arb_pair():
    """Cointegration test, hedge ratio and out-of-sample backtest for one
    user-selected pair (stock_a + stock_b)."""
    try:
        params = parse_stat_arb_params(request.args)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    stock_a = (request.args.get("stock_a") or "").strip()
    stock_b = (request.args.get("stock_b") or "").strip()
    if not stock_a or not stock_b:
        return jsonify({"error": "Both 'stock_a' and 'stock_b' are required."}), 400
    try:
        return jsonify(build_pair_payload(stock_a, stock_b, params))
    except ValueError as e:
        return jsonify({"error": str(e)}), 404
    except Exception as e:
        return jsonify({"error": f"Stat-arb backtest failed: {str(e)}"}), 500


@app.route("/api/stat_arb/scan")
def api_stat_arb_scan():
    """Auto-discover cointegrated pairs around one ticker's sector."""
    try:
        params = parse_stat_arb_params(request.args)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    ticker = (request.args.get("ticker") or "").strip()
    if not ticker:
        return jsonify({"error": "A 'ticker' is required for the scan."}), 400
    try:
        return jsonify(build_stat_arb_payload(ticker, params))
    except ValueError as e:
        return jsonify({"error": str(e)}), 404
    except Exception as e:
        return jsonify({"error": f"Stat-arb scan failed: {str(e)}"}), 500


# ---------------------------------------------------------------------------
# Financial News, Causal Radar & Bullish Recommendations (/news)
# ---------------------------------------------------------------------------
@app.route("/news")
def news_page():
    """Dedicated MarketCausal AI News & Bullish Stock Recommendations page."""
    initialize_news_service()
    return render_template("news.html")


@app.route("/api/news/events")
def api_news_events():
    min_impact = request.args.get("min_impact")
    try:
        min_imp_int = int(min_impact) if min_impact else None
    except ValueError:
        min_imp_int = None
    return jsonify(get_events_filtered(
        search=request.args.get("search"),
        ticker=request.args.get("ticker"),
        root_cause_cat=request.args.get("root_cause_cat"),
        sentiment=request.args.get("sentiment"),
        min_impact=min_imp_int,
        source=request.args.get("source"),
        sector=request.args.get("sector"),
        region=request.args.get("region", "INDIA"),
        time_window=request.args.get("time_window", "current_and_past_week"),
    ))


@app.route("/api/news/events/<event_id>")
def api_news_event_detail(event_id):
    evt = get_news_event(event_id)
    if not evt:
        return jsonify({"error": "Market event not found"}), 404
    return jsonify(evt)


@app.route("/api/news/refresh", methods=["POST"])
def api_news_refresh():
    return jsonify(refresh_news_feeds())


@app.route("/api/news/schedule/status")
def api_news_schedule_status():
    return jsonify(get_scheduler_status())


@app.route("/api/news/schedule/configure", methods=["POST"])
def api_news_schedule_configure():
    data = request.get_json(silent=True) or {}
    mode = str(data.get("mode") or "daily_8am").strip()
    try:
        interval_minutes = int(data.get("interval_minutes") or 30)
    except (TypeError, ValueError):
        interval_minutes = 30
    return jsonify(update_scheduler_config(mode, interval_minutes))


@app.route("/api/news/analyze-custom", methods=["POST"])
def api_news_analyze_custom():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text") or "")
    title = data.get("title")
    source = data.get("source")
    try:
        return jsonify(analyze_custom_headline(text, title=title, source=source))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"Custom headline analysis failed: {str(e)}"}), 500


@app.route("/api/news/stats")
def api_news_stats():
    return jsonify(get_news_dashboard_stats(
        time_window=request.args.get("time_window", "current_and_past_week"),
        region=request.args.get("region", "INDIA"),
    ))


@app.route("/api/news/sources")
def api_news_sources():
    return jsonify(get_sources_list())


@app.route("/api/news/recommendations")
@app.route("/api/technical/bullish")
def api_news_recommendations():
    try:
        min_score = float(request.args.get("min_score", "6.5"))
    except ValueError:
        min_score = 6.5
    sector = request.args.get("sector")
    refresh = str(request.args.get("refresh", "false")).lower() in ("1", "true", "yes")
    return jsonify(get_all_recommendations(min_score=min_score, sector=sector, refresh=refresh))


@app.route("/api/news/recommendations/<ticker>")
@app.route("/api/technical/scrip/<ticker>")
def api_news_recommendation_detail(ticker):
    detail = get_recommendation_detail(ticker)
    if not detail:
        return jsonify({"error": f"Recommendation for ticker '{ticker}' not found"}), 404
    return jsonify(detail)


@app.route("/api/reload", methods=["POST"])
def api_reload():
    """Drop in-memory caches so data refreshed in PostgreSQL by the daily
    pipeline (scheduler.py) is served immediately, without restarting the app.

    Optionally protected: set RELOAD_TOKEN in the environment and send it as
    the X-Reload-Token header.
    """
    expected = os.environ.get("RELOAD_TOKEN")
    if expected and request.headers.get("X-Reload-Token") != expected:
        return jsonify({"error": "invalid token"}), 403
    reset_caches()
    reset_market_cache()
    reset_hedge_cache()
    return jsonify({"status": "ok", "detail": "postgresql caches reset"})


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    data = request.get_json()
    ticker = data.get("ticker", "").upper().strip()
    analysis_id = data.get("analysis_id")

    if not ticker:
        return jsonify({"error": "No ticker provided"}), 400
    if analysis_id not in ANALYSIS_MAP:
        return jsonify({"error": f"Invalid analysis ID: {analysis_id}"}), 400

    name, tool_fn = ANALYSIS_MAP[analysis_id]
    try:
        result = tool_fn.invoke(ticker)
        return jsonify({"ticker": ticker, "analysis": name, **result})
    except ValueError as e:
        return jsonify({"error": str(e)}), 404
    except Exception as e:
        return jsonify({"error": f"Analysis failed: {str(e)}"}), 500


@app.route("/api/chat", methods=["POST"])
def api_chat():
    """One Ask AI turn.

    Expects {"query": str, "ticker": str?, "analysis_id": int?, "session_id": str}
    and answers with {"reply": str, "history": [...]} — the history is the
    server-side conversation for that session id, which starts empty after a
    restart.
    """
    data = request.get_json(silent=True) or {}
    query = str(data.get("query") or "").strip()

    if not query:
        # Back-compat: older clients posted the whole transcript instead.
        for msg in reversed(data.get("messages") or []):
            if (isinstance(msg, dict) and msg.get("role") == "user"
                    and str(msg.get("content") or "").strip()):
                query = str(msg["content"]).strip()
                break
    if not query:
        return jsonify({"error": "No query provided"}), 400

    ticker = str(data.get("ticker") or "").upper().strip() or None
    analysis_id = data.get("analysis_id")
    session_id = _session_key(data.get("session_id"))

    try:
        return jsonify(ask_ai(
            query,
            ticker=ticker,
            analysis_id=analysis_id,
            session_id=session_id,
        ))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"Chat failed: {str(e)}"}), 500


@app.route("/api/chat/history")
def api_chat_history():
    """Server-side conversation for one session id (empty after a restart)."""
    session_id = _session_key(request.args.get("session_id"))
    return jsonify({"history": list(SESSIONS.get(session_id, []))})


if __name__ == "__main__":
    app.run(
        host=os.environ.get("FLASK_HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "5000")),
        debug=os.environ.get("FLASK_DEBUG", "1") == "1",
    )
