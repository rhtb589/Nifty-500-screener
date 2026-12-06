"""Causal and Market Impact Engine for Indian and Global Financial Markets.

Analyzes headlines and news texts to:
1. Identify the fundamental Root Cause driving the market movement.
2. Link news to specific affected companies across Indian (NSE/BSE) and Global markets.
3. Determine causal transmission mechanisms, sentiment direction, and severity.
4. Model first-order (direct) vs second-order (ripple) supply chain and competitor effects.
5. Classify geographical market region (INDIA, GLOBAL, CROSS_MARKET).
"""

import re
from typing import Any, Dict, List, Optional, Tuple

from .models import (
    AffectedCompany,
    DetailedReport,
    MarketEvent,
    MarketRegion,
    RootCauseAnalysis,
    RootCauseCategory,
    SentimentDirection,
)

COMPANY_KNOWLEDGE_BASE: Dict[str, Dict[str, Any]] = {
    # ==================== INDIAN COMPANIES (NSE / BSE) ====================
    "RELIANCE": {
        "name": "Reliance Industries Limited",
        "ticker": "RELIANCE",
        "nse_symbol": "RELIANCE.NS",
        "sector": "Energy & Diversified Conglomerate",
        "industry": "Oil-to-Chemicals, Telecom (Jio) & Retail",
        "country": "IN",
        "exchange": "NSE / BSE",
        "aliases": ["reliance", "ril", "mukesh ambani", "jio", "reliance retail", "reliance jio", "motilal on reliance"],
        "suppliers": ["ONGC", "LT"],
        "customers": [],
        "competitors": ["BHARTIARTL", "TCS", "ADANIENT", "BPCL", "IOC"],
    },
    "TCS": {
        "name": "Tata Consultancy Services",
        "ticker": "TCS",
        "nse_symbol": "TCS.NS",
        "sector": "Information Technology",
        "industry": "IT Services & Consulting",
        "country": "IN",
        "exchange": "NSE / BSE",
        "aliases": ["tcs", "tata consultancy", "k krithivasan", "tata sons it"],
        "suppliers": [],
        "customers": [],
        "competitors": ["INFY", "WIPRO", "HCLTECH"],
    },
    "INFY": {
        "name": "Infosys Limited",
        "ticker": "INFY",
        "nse_symbol": "INFY.NS",
        "sector": "Information Technology",
        "industry": "Digital IT Services & Cloud Consulting",
        "country": "IN",
        "exchange": "NSE / BSE",
        "aliases": ["infosys", "infy", "salil parekh", "narayana murthy"],
        "suppliers": [],
        "customers": [],
        "competitors": ["TCS", "WIPRO", "HCLTECH"],
    },
    "HDFCBANK": {
        "name": "HDFC Bank Limited",
        "ticker": "HDFCBANK",
        "nse_symbol": "HDFCBANK.NS",
        "sector": "Financials",
        "industry": "Private Sector Banking",
        "country": "IN",
        "exchange": "NSE / BSE",
        "aliases": ["hdfc bank", "hdfc", "sashidhar jagdishan", "hdfc ltd merger", "housing development finance"],
        "suppliers": [],
        "customers": [],
        "competitors": ["ICICIBANK", "SBIN", "KOTAKBANK", "AXISBANK"],
    },
    "ICICIBANK": {
        "name": "ICICI Bank Limited",
        "ticker": "ICICIBANK",
        "nse_symbol": "ICICIBANK.NS",
        "sector": "Financials",
        "industry": "Commercial Banking",
        "country": "IN",
        "exchange": "NSE / BSE",
        "aliases": ["icici", "icici bank", "sandeep bakhshi"],
        "suppliers": [],
        "customers": [],
        "competitors": ["HDFCBANK", "SBIN", "AXISBANK"],
    },
    "SBIN": {
        "name": "State Bank of India",
        "ticker": "SBIN",
        "nse_symbol": "SBIN.NS",
        "sector": "Financials",
        "industry": "Public Sector Banking",
        "country": "IN",
        "exchange": "NSE / BSE",
        "aliases": ["sbi", "sbin", "state bank of india", "dinesh khara", "psu bank index"],
        "suppliers": [],
        "customers": [],
        "competitors": ["HDFCBANK", "ICICIBANK", "PNB", "BANKBARODA"],
    },
    "BHARTIARTL": {
        "name": "Bharti Airtel Limited",
        "ticker": "BHARTIARTL",
        "nse_symbol": "BHARTIARTL.NS",
        "sector": "Communication Services",
        "industry": "Telecommunications & 5G Infrastructure",
        "country": "IN",
        "exchange": "NSE / BSE",
        "aliases": ["airtel", "bharti airtel", "sunil mittal", "telecom tariff hike", "airtel africa"],
        "suppliers": ["INDUSTOWER"],
        "customers": [],
        "competitors": ["RELIANCE", "IDEA"],
    },
    "LT": {
        "name": "Larsen & Toubro Limited",
        "ticker": "LT",
        "nse_symbol": "LT.NS",
        "sector": "Industrials",
        "industry": "Engineering, Procurement & Construction (EPC)",
        "country": "IN",
        "exchange": "NSE / BSE",
        "aliases": ["larsen & toubro", "l&t", "lt", "s n subrahmanyan", "infrastructure order book"],
        "suppliers": ["TATASTEEL"],
        "customers": ["RELIANCE", "NTPC"],
        "competitors": ["BHEL", "SIEMENS"],
    },
    "TATAMOTORS": {
        "name": "Tata Motors Limited",
        "ticker": "TATAMOTORS",
        "nse_symbol": "TMPV.NS",
        "sector": "Consumer Discretionary",
        "industry": "Automotive, EVs & JLR",
        "country": "IN",
        "exchange": "NSE / BSE",
        "aliases": ["tata motors", "tatamotors", "jlr", "jaguar land rover", "tata ev", "nexon ev"],
        "suppliers": ["TATATECH"],
        "customers": [],
        "competitors": ["MARUTI", "M&M", "HYUNDAI"],
    },
    "MARUTI": {
        "name": "Maruti Suzuki India Limited",
        "ticker": "MARUTI",
        "nse_symbol": "MARUTI.NS",
        "sector": "Consumer Discretionary",
        "industry": "Passenger Vehicles & Hybrid Cars",
        "country": "IN",
        "exchange": "NSE / BSE",
        "aliases": ["maruti", "maruti suzuki", "rc bhargava", "passenger car sales"],
        "suppliers": [],
        "customers": [],
        "competitors": ["TATAMOTORS", "M&M", "HYUNDAI"],
    },
    "ITC": {
        "name": "ITC Limited",
        "ticker": "ITC",
        "nse_symbol": "ITC.NS",
        "sector": "Consumer Staples",
        "industry": "FMCG, Cigarettes, Hotels & Agri-Business",
        "country": "IN",
        "exchange": "NSE / BSE",
        "aliases": ["itc", "itc limited", "sanjiv puri", "itc hotels demerger"],
        "suppliers": [],
        "customers": [],
        "competitors": ["HINDUNILVR", "NESTLEIND", "DABUR"],
    },
    "HINDUNILVR": {
        "name": "Hindustan Unilever Limited",
        "ticker": "HINDUNILVR",
        "nse_symbol": "HINDUNILVR.NS",
        "sector": "Consumer Staples",
        "industry": "Household Products & FMCG",
        "country": "IN",
        "exchange": "NSE / BSE",
        "aliases": ["hul", "hindustan unilever", "rohit jawa", "rural demand fmcg", "unilever india"],
        "suppliers": [],
        "customers": [],
        "competitors": ["ITC", "NESTLEIND", "GODREJCP"],
    },
    "ADANIENT": {
        "name": "Adani Enterprises Limited",
        "ticker": "ADANIENT",
        "nse_symbol": "ADANIENT.NS",
        "sector": "Industrials & Infrastructure",
        "industry": "Mining, Green Hydrogen, Airports & Energy",
        "country": "IN",
        "exchange": "NSE / BSE",
        "aliases": ["adani", "adani enterprises", "gautam adani", "adani group", "adani green", "adani ports"],
        "suppliers": [],
        "customers": [],
        "competitors": ["RELIANCE", "LT", "TATASTEEL"],
    },
    "ONGC": {
        "name": "Oil and Natural Gas Corporation",
        "ticker": "ONGC",
        "nse_symbol": "ONGC.NS",
        "sector": "Energy",
        "industry": "Upstream Oil & Gas Exploration",
        "country": "IN",
        "exchange": "NSE / BSE",
        "aliases": ["ongc", "oil and natural gas", "arun kumar singh", "crude realization india", "windfall tax on crude"],
        "suppliers": [],
        "customers": ["IOC", "BPCL", "HINDPETRO"],
        "competitors": ["RELIANCE", "OIL"],
    },
    "BPCL": {
        "name": "Bharat Petroleum Corporation",
        "ticker": "BPCL",
        "nse_symbol": "BPCL.NS",
        "sector": "Energy",
        "industry": "Downstream Oil Refining & Marketing",
        "country": "IN",
        "exchange": "NSE / BSE",
        "aliases": ["bpcl", "bharat petroleum", "omc petrol diesel", "refining margin india"],
        "suppliers": ["ONGC"],
        "customers": [],
        "competitors": ["IOC", "HINDPETRO", "RELIANCE"],
    },
    "SUNPHARMA": {
        "name": "Sun Pharmaceutical Industries",
        "ticker": "SUNPHARMA",
        "nse_symbol": "SUNPHARMA.NS",
        "sector": "Healthcare",
        "industry": "Specialty & Generic Pharmaceuticals",
        "country": "IN",
        "exchange": "NSE / BSE",
        "aliases": ["sun pharma", "sunpharma", "dilip shanghvi", "usfda alert"],
        "suppliers": [],
        "customers": [],
        "competitors": ["DRREDDY", "CIPLA", "LUPIN"],
    },
    "BAJFINANCE": {
        "name": "Bajaj Finance Limited",
        "ticker": "BAJFINANCE",
        "nse_symbol": "BAJFINANCE.NS",
        "sector": "Financials",
        "industry": "Non-Banking Financial Company (NBFC)",
        "country": "IN",
        "exchange": "NSE / BSE",
        "aliases": ["bajaj finance", "bajaj finserv", "sanjiv bajaj", "unsecured consumer loans rbi"],
        "suppliers": [],
        "customers": [],
        "competitors": ["HDFCBANK", "JIOFIN", "CHOLAFIN"],
    },
    "WIPRO": {
        "name": "Wipro Limited",
        "ticker": "WIPRO",
        "nse_symbol": "WIPRO.NS",
        "sector": "Information Technology",
        "industry": "IT Services & Consulting",
        "country": "IN",
        "exchange": "NSE / BSE",
        "aliases": ["wipro", "azim premji"],
        "suppliers": [],
        "customers": [],
        "competitors": ["TCS", "INFY", "HCLTECH"],
    },
    "HCLTECH": {
        "name": "HCL Technologies Limited",
        "ticker": "HCLTECH",
        "nse_symbol": "HCLTECH.NS",
        "sector": "Information Technology",
        "industry": "IT Services & Engineering",
        "country": "IN",
        "exchange": "NSE / BSE",
        "aliases": ["hcl tech", "hcltech", "hcl technologies"],
        "suppliers": [],
        "customers": [],
        "competitors": ["TCS", "INFY", "WIPRO"],
    },
    "TATASTEEL": {
        "name": "Tata Steel Limited",
        "ticker": "TATASTEEL",
        "nse_symbol": "TATASTEEL.NS",
        "sector": "Materials",
        "industry": "Steel & Metals",
        "country": "IN",
        "exchange": "NSE / BSE",
        "aliases": ["tata steel", "tatasteel", "steel prices india"],
        "suppliers": [],
        "customers": ["LT"],
        "competitors": ["JSWSTEEL", "SAIL"],
    },
    "AXISBANK": {
        "name": "Axis Bank Limited",
        "ticker": "AXISBANK",
        "nse_symbol": "AXISBANK.NS",
        "sector": "Financials",
        "industry": "Private Sector Banking",
        "country": "IN",
        "exchange": "NSE / BSE",
        "aliases": ["axis bank", "axisbank"],
        "suppliers": [],
        "customers": [],
        "competitors": ["HDFCBANK", "ICICIBANK", "KOTAKBANK"],
    },
    "KOTAKBANK": {
        "name": "Kotak Mahindra Bank Limited",
        "ticker": "KOTAKBANK",
        "nse_symbol": "KOTAKBANK.NS",
        "sector": "Financials",
        "industry": "Private Sector Banking",
        "country": "IN",
        "exchange": "NSE / BSE",
        "aliases": ["kotak", "kotak bank", "kotak mahindra"],
        "suppliers": [],
        "customers": [],
        "competitors": ["HDFCBANK", "ICICIBANK", "AXISBANK"],
    },
    "NTPC": {
        "name": "NTPC Limited",
        "ticker": "NTPC",
        "nse_symbol": "NTPC.NS",
        "sector": "Utilities",
        "industry": "Power Generation & Renewables",
        "country": "IN",
        "exchange": "NSE / BSE",
        "aliases": ["ntpc", "power grid", "thermal power india"],
        "suppliers": ["LT"],
        "customers": [],
        "competitors": ["POWERGRID", "TATAPOWER"],
    },
    # ==================== GLOBAL COMPANIES (US / INTERNATIONAL) ====================
    "NVDA": {
        "name": "NVIDIA Corporation",
        "ticker": "NVDA",
        "nse_symbol": None,
        "sector": "Information Technology",
        "industry": "Semiconductors & AI Hardware",
        "country": "US",
        "exchange": "NASDAQ",
        "aliases": ["nvidia", "nvda", "jensen huang", "blackwell", "h100", "b200", "geforce", "cuda"],
        "suppliers": ["TSM"],
        "customers": ["MSFT", "GOOGL", "META", "AMZN", "TSLA"],
        "competitors": ["AMD", "INTC"],
    },
    "AAPL": {
        "name": "Apple Inc.",
        "ticker": "AAPL",
        "nse_symbol": None,
        "sector": "Information Technology",
        "industry": "Consumer Electronics",
        "country": "US",
        "exchange": "NASDAQ",
        "aliases": ["apple", "aapl", "tim cook", "iphone", "ipad", "macbook", "app store"],
        "suppliers": ["TSM", "CRWD"],
        "customers": ["AMZN"],
        "competitors": ["GOOGL", "MSFT"],
    },
    "MSFT": {
        "name": "Microsoft Corporation",
        "ticker": "MSFT",
        "nse_symbol": None,
        "sector": "Information Technology",
        "industry": "Software & Cloud Infrastructure",
        "country": "US",
        "exchange": "NASDAQ",
        "aliases": ["microsoft", "msft", "satya nadella", "azure", "windows", "copilot", "openai"],
        "suppliers": ["NVDA"],
        "customers": [],
        "competitors": ["GOOGL", "AMZN", "AAPL"],
    },
    "GOOGL": {
        "name": "Alphabet Inc.",
        "ticker": "GOOGL",
        "nse_symbol": None,
        "sector": "Communication Services",
        "industry": "Internet Content & Search",
        "country": "US",
        "exchange": "NASDAQ",
        "aliases": ["alphabet", "google", "googl", "goog", "sundar pichai", "youtube", "android", "gemini"],
        "suppliers": ["NVDA", "TSM"],
        "customers": [],
        "competitors": ["MSFT", "META", "AMZN"],
    },
    "AMZN": {
        "name": "Amazon.com Inc.",
        "ticker": "AMZN",
        "nse_symbol": None,
        "sector": "Consumer Discretionary",
        "industry": "E-Commerce & Cloud Computing",
        "country": "US",
        "exchange": "NASDAQ",
        "aliases": ["amazon", "amzn", "andy jassy", "aws", "amazon prime"],
        "suppliers": ["NVDA"],
        "customers": [],
        "competitors": ["MSFT"],
    },
    "TSLA": {
        "name": "Tesla Inc.",
        "ticker": "TSLA",
        "nse_symbol": None,
        "sector": "Consumer Discretionary",
        "industry": "Automotive & Clean Energy",
        "country": "US",
        "exchange": "NASDAQ",
        "aliases": ["tesla", "tsla", "elon musk", "cybertruck", "model 3", "model y", "robotaxi", "fsd"],
        "suppliers": ["NVDA"],
        "customers": [],
        "competitors": ["TATAMOTORS"],
    },
    "META": {
        "name": "Meta Platforms Inc.",
        "ticker": "META",
        "nse_symbol": None,
        "sector": "Communication Services",
        "industry": "Social Media & Advertising",
        "country": "US",
        "exchange": "NASDAQ",
        "aliases": ["meta", "meta platforms", "facebook", "instagram", "mark zuckerberg", "whatsapp", "llama"],
        "suppliers": ["NVDA"],
        "customers": [],
        "competitors": ["GOOGL"],
    },
    "TSM": {
        "name": "Taiwan Semiconductor Manufacturing",
        "ticker": "TSM",
        "nse_symbol": None,
        "sector": "Information Technology",
        "industry": "Semiconductor Foundry",
        "country": "Global",
        "exchange": "NYSE / TWSE",
        "aliases": ["tsmc", "tsm", "taiwan semiconductor", "foundry fab"],
        "suppliers": [],
        "customers": ["AAPL", "NVDA"],
        "competitors": [],
    },
    "JPM": {
        "name": "JPMorgan Chase & Co.",
        "ticker": "JPM",
        "nse_symbol": None,
        "sector": "Financials",
        "industry": "Diversified Banking",
        "country": "US",
        "exchange": "NYSE",
        "aliases": ["jpmorgan", "jpm", "jp morgan", "jamie dimon", "chase bank"],
        "suppliers": [],
        "customers": [],
        "competitors": ["HDFCBANK"],
    },
    "XOM": {
        "name": "ExxonMobil Corporation",
        "ticker": "XOM",
        "nse_symbol": None,
        "sector": "Energy",
        "industry": "Integrated Oil & Gas",
        "country": "US",
        "exchange": "NYSE",
        "aliases": ["exxon", "exxonmobil", "xom", "darren woods", "crude oil", "permian"],
        "suppliers": [],
        "customers": ["DAL"],
        "competitors": ["ONGC", "BPCL"],
    },
    "DAL": {
        "name": "Delta Air Lines",
        "ticker": "DAL",
        "nse_symbol": None,
        "sector": "Industrials",
        "industry": "Airlines",
        "country": "US",
        "exchange": "NYSE",
        "aliases": ["delta", "dal", "delta air lines", "jet fuel price"],
        "suppliers": ["XOM"],
        "customers": [],
        "competitors": [],
    },
    "CRWD": {
        "name": "CrowdStrike Holdings",
        "ticker": "CRWD",
        "nse_symbol": None,
        "sector": "Information Technology",
        "industry": "Cybersecurity",
        "country": "US",
        "exchange": "NASDAQ",
        "aliases": ["crowdstrike", "crwd", "falcon sensor", "outage", "cyberattack"],
        "suppliers": [],
        "customers": ["MSFT"],
        "competitors": [],
    },
}

ROOT_CAUSE_PATTERNS = [
    {
        "category": RootCauseCategory.MONETARY_POLICY,
        "keywords": [
            "interest rate", "rate cut", "rate hike", "fed", "federal reserve", "jerome powell",
            "fomc", "basis points", "monetary policy", "rbi", "reserve bank of india", "repo rate",
            "shaktikanta das", "sanjay malhotra", "mpc meeting", "reverse repo",
            "liquidity adjustment facility", "treasury yield", "g-sec yield", "yield curve",
            "central bank", "ecb",
        ],
        "driver_template": "Central Bank Policy Shifts: {matched_term}",
        "mechanism": "Shifts in benchmark policy rates (Fed Funds / RBI Repo) alter capital cost, discount rates for equity DCF models, and Net Interest Margins (NIM) for commercial banks.",
        "precedent": "RBI MPC rate cycle pivots and US Fed monetary transitions.",
    },
    {
        "category": RootCauseCategory.MACRO_INFLATION,
        "keywords": [
            "cpi", "ppi", "inflation", "consumer price index", "food inflation", "monsoon",
            "kharif", "rabi", "vegetable prices", "jobs report", "nonfarm payrolls", "unemployment rate",
            "gdp growth", "recession", "stagflation", "retail sales", "pce index",
            "fii flow", "dii inflow", "rupee depreciation", "usd/inr", "rupee",
        ],
        "driver_template": "Macroeconomic & Inflation Trend: {matched_term}",
        "mechanism": "Headline CPI fluctuations alter consumer disposable income and trigger Foreign Institutional Investor (FII) rebalancing between emerging markets and US Treasuries.",
        "precedent": "Indian CPI prints and USD/INR swings shifting FII/DII equity allocations.",
    },
    {
        "category": RootCauseCategory.EARNINGS_GUIDANCE,
        "keywords": [
            "earnings beat", "earnings miss", "revenue beat", "revenue miss", "guidance cut",
            "forecast lowered", "guidance raised", "profit warning", "quarterly results",
            "margin compression", "ebitda", "eps", "pat jumped", "net profit rose",
            "q1 results", "q2 results", "q3 results", "q4 results",
        ],
        "driver_template": "Corporate Financial Results: {matched_term}",
        "mechanism": "Reported earnings reset analyst DCF models and consensus target prices based on EBITDA margin trajectories and forward management commentary.",
        "precedent": "Infosys quarterly guidance adjustments triggering broad Indian IT equity re-ratings.",
    },
    {
        "category": RootCauseCategory.REGULATORY_ANTITRUST,
        "keywords": [
            "antitrust", "doj", "ftc", "sebi", "sebi circular", "rbi mandate",
            "f&o restrictions", "derivatives curb", "unsecured lending risk weights", "monopoly",
            "lawsuit", "sec charge", "fine", "probe", "investigation", "subpoena", "break up", "sanction",
        ],
        "driver_template": "Regulatory & Legal Directive: {matched_term}",
        "mechanism": "Enforcement actions by regulators (SEBI, RBI, DOJ, FTC) impose compliance costs, constrain speculative leverage, or alter industry pricing power.",
        "precedent": "SEBI derivative framework tightening hiking contract sizes to curb retail F&O speculation.",
    },
    {
        "category": RootCauseCategory.COMMODITY_ENERGY,
        "keywords": [
            "opec", "crude oil", "brent", "wti", "oil prices", "barrel", "natural gas",
            "refinery", "windfall tax", "gold price", "silver surge", "copper prices",
            "fuel inflation", "petrol price", "diesel price", "energy shock",
        ],
        "driver_template": "Commodity & Energy Price Shock: {matched_term}",
        "mechanism": "Because India imports >85% of crude requirements, Brent price surges widen current account deficits, weaken INR, and compress marketing margins for Indian OMCs (IOC, BPCL).",
        "precedent": "Crude spikes pressuring the Indian Rupee and OMC refining profitability.",
    },
    {
        "category": RootCauseCategory.SUPPLY_CHAIN,
        "keywords": [
            "supply chain", "shortage", "chip delay", "fab stoppage", "port strike",
            "red sea", "suez canal", "freight rates", "logistics bottleneck", "factory fire", "earthquake",
        ],
        "driver_template": "Supply Chain & Logistics Disruption: {matched_term}",
        "mechanism": "Critical maritime choke point closures or hardware manufacturing delays restrict shipping throughput and inflate component transport freight rates.",
        "precedent": "Red Sea shipping disruption rerouting Indian exports around Cape of Good Hope with higher freight costs.",
    },
    {
        "category": RootCauseCategory.GEOPOLITICS_TRADE,
        "keywords": [
            "tariff", "tariffs", "trade war", "export control", "china trade", "taiwan strait",
            "middle east", "russia oil import", "discounted crude", "sanctions", "us trade deficit", "fii selling",
        ],
        "driver_template": "Geopolitics, Sanctions & Protectionist Trade: {matched_term}",
        "mechanism": "International tariffs and cross-border trade friction reallocate export volumes, alter supply chain sourcing, and trigger currency revaluation.",
        "precedent": "India sourcing discounted crude streams and global tariff reallocations.",
    },
    {
        "category": RootCauseCategory.TECH_DISRUPTION,
        "keywords": [
            "artificial intelligence", "generative ai", "breakthrough", "llm", "5g rollout",
            "telecom tariff", "data center power", "digital transformation", "cloud migration", "gpu compute",
        ],
        "driver_template": "Technological Disruption & Telecom Cycle: {matched_term}",
        "mechanism": "Generative AI and 5G deployment shift enterprise spending budgets while opening monetization avenues via ARPU expansion (Jio, Airtel).",
        "precedent": "Indian telecom tariff hikes boosting ARPU across Jio and Bharti Airtel.",
    },
    {
        "category": RootCauseCategory.CORPORATE_GOVERNANCE,
        "keywords": [
            "merger", "demerger", "hindenburg", "whistleblower", "ceo stepped down",
            "promoter stake sale", "hostile takeover", "board approved", "capex announcement", "railways",
        ],
        "driver_template": "Corporate Governance & M&A Strategy: {matched_term}",
        "mechanism": "Corporate restructurings, promoter stake sales, or capex approvals directly alter risk premiums, equity multiples, and strategic focus.",
        "precedent": "HDFC Ltd and HDFC Bank landmark mega-merger creating world-scale private banking capacity.",
    },
]


def determine_market_region(text: str, source_name: str = "") -> MarketRegion:
    """Classifies event as INDIA, GLOBAL, or CROSS_MARKET based on entities and source."""
    lower = text.lower()
    source_lower = source_name.lower()

    indian_keywords = [
        "india", "indian", "rbi", "sebi", "nifty", "sensex", "rupee", "inr", "delhi", "mumbai",
        "reliance", "tcs", "infosys", "hdfc", "icici", "sbi", "sbin", "adani", "tata motors",
        "tatamotors", "maruti", "bharti airtel", "airtel", "jio", "bengaluru", "et markets",
        "livemint", "moneycontrol", "business standard", "ndtv profit", "dalal street", "f&o",
        "dii", "l&t", "larsen", "itc", "ongc", "bpcl", "ioc", "hindustan unilever", "hul",
        "sun pharma", "bajaj finance",
    ]
    global_keywords = [
        "wall street", "nasdaq", "s&p 500", "dow jones", "fed", "federal reserve", "powell",
        "treasury", "us dollar", "nvidia", "apple", "microsoft", "google", "tesla", "amazon",
        "opec", "brent", "china", "europe", "ecb", "ukraine", "middle east", "cnbc", "marketwatch",
    ]

    has_india = any(k in lower or k in source_lower for k in indian_keywords)
    has_global = any(k in lower or k in source_lower for k in global_keywords)

    if has_india and has_global:
        return MarketRegion.CROSS_MARKET
    if has_india:
        return MarketRegion.INDIA
    return MarketRegion.GLOBAL


def detect_root_cause(text: str) -> RootCauseAnalysis:
    """Analyze title and body text to identify the root cause driver and mechanism."""
    lower_text = text.lower()

    best_match = None
    best_term = ""
    max_score = 0

    for pattern in ROOT_CAUSE_PATTERNS:
        matches = [
            kw for kw in pattern["keywords"]
            if re.search(r"\b" + re.escape(kw) + r"\b", lower_text)
        ]
        if matches:
            score = len(matches) * 2 + (3 if any(kw in lower_text[:120] for kw in matches) else 0)
            if score > max_score:
                max_score = score
                best_match = pattern
                best_term = matches[0]

    if best_match:
        driver = best_match["driver_template"].format(matched_term=best_term.title())
        return RootCauseAnalysis(
            category=best_match["category"],
            headline_driver=driver,
            underlying_mechanism=best_match["mechanism"],
            confidence_score=min(0.98, 0.70 + (max_score * 0.05)),
            historical_precedent=best_match["precedent"],
        )

    return RootCauseAnalysis(
        category=RootCauseCategory.OTHER,
        headline_driver="General Market Dynamics & Capital Allocation Shift",
        underlying_mechanism="Asset prices adjusting to standard intraday liquidity rotation and portfolio balancing.",
        confidence_score=0.60,
        historical_precedent="Routine market price discovery periods.",
    )


def identify_affected_companies(
    text: str, root_cause: RootCauseAnalysis, region: MarketRegion
) -> Tuple[List[AffectedCompany], SentimentDirection, int, List[str]]:
    """Identify directly impacted companies and model second-order ripple effects."""
    lower_text = text.lower()
    primary_tickers: List[str] = []

    for ticker, info in COMPANY_KNOWLEDGE_BASE.items():
        found = bool(re.search(r"\b" + re.escape(ticker) + r"\b", text))
        if not found:
            for alias in info["aliases"]:
                if re.search(r"\b" + re.escape(alias) + r"\b", lower_text):
                    found = True
                    break
        if found:
            primary_tickers.append(ticker)

    if not primary_tickers:
        if region == MarketRegion.INDIA:
            if root_cause.category == RootCauseCategory.MONETARY_POLICY:
                primary_tickers = ["HDFCBANK", "SBIN", "RELIANCE"]
            elif root_cause.category == RootCauseCategory.COMMODITY_ENERGY:
                primary_tickers = ["ONGC", "BPCL", "RELIANCE"]
            elif root_cause.category == RootCauseCategory.TECH_DISRUPTION:
                primary_tickers = ["TCS", "INFY", "BHARTIARTL"]
            elif root_cause.category == RootCauseCategory.MACRO_INFLATION:
                primary_tickers = ["HINDUNILVR", "HDFCBANK", "ITC"]
            else:
                primary_tickers = ["RELIANCE", "HDFCBANK", "TCS"]
        elif region == MarketRegion.CROSS_MARKET:
            if root_cause.category == RootCauseCategory.COMMODITY_ENERGY:
                primary_tickers = ["ONGC", "BPCL", "XOM", "DAL"]
            elif root_cause.category == RootCauseCategory.MONETARY_POLICY:
                primary_tickers = ["HDFCBANK", "TCS", "JPM"]
            else:
                primary_tickers = ["TCS", "RELIANCE", "NVDA"]
        else:
            if root_cause.category == RootCauseCategory.MONETARY_POLICY:
                primary_tickers = ["JPM", "MSFT", "NVDA"]
            elif root_cause.category == RootCauseCategory.COMMODITY_ENERGY:
                primary_tickers = ["XOM", "DAL"]
            else:
                primary_tickers = ["NVDA", "MSFT", "AAPL"]

    primary_tickers = list(dict.fromkeys(primary_tickers))[:4]

    bull_words = [
        "surge", "jump", "rally", "beat", "record", "upgrade", "gain", "soar",
        "profit", "win", "bull", "approved", "breakthrough", "exceed", "rose",
        "climbed", "spurt",
    ]
    bear_words = [
        "plunge", "sink", "fall", "drop", "miss", "slump", "probe", "lawsuit",
        "fine", "cut", "warning", "strike", "shortage", "crash", "loss", "ban",
        "antitrust", "fined", "dip", "fell",
    ]

    bull_count = sum(1 for w in bull_words if re.search(r"\b" + w, lower_text))
    bear_count = sum(1 for w in bear_words if re.search(r"\b" + w, lower_text))

    if bull_count > bear_count:
        overall_sentiment = SentimentDirection.BULLISH
    elif bear_count > bull_count:
        overall_sentiment = SentimentDirection.BEARISH
    elif bull_count > 0 and bear_count > 0:
        overall_sentiment = SentimentDirection.VOLATILE
    else:
        overall_sentiment = (
            SentimentDirection.VOLATILE
            if root_cause.category
            in [RootCauseCategory.REGULATORY_ANTITRUST, RootCauseCategory.GEOPOLITICS_TRADE]
            else SentimentDirection.BULLISH
        )

    impact_severity = 5
    if any(
        w in lower_text
        for w in [
            "crisis", "historic", "plunge", "massive", "record", "ban",
            "break up", "monopoly", "curb", "emergency", "f&o restrictions",
        ]
    ):
        impact_severity = 8
    elif any(
        w in lower_text
        for w in ["surge", "slump", "investigation", "strike", "misses", "beats", "hike", "cut rates"]
    ):
        impact_severity = 7
    elif any(w in lower_text for w in ["modest", "slight", "edges", "fractional"]):
        impact_severity = 3

    affected_companies: List[AffectedCompany] = []
    affected_sectors = set()

    for ticker in primary_tickers:
        if any(c.ticker == ticker for c in affected_companies):
            continue
        company_info = COMPANY_KNOWLEDGE_BASE.get(ticker)
        if not company_info:
            continue

        affected_sectors.add(company_info["sector"])
        comp_sentiment = overall_sentiment

        if ticker in ["BPCL", "IOC"] and root_cause.category == RootCauseCategory.COMMODITY_ENERGY:
            comp_sentiment = (
                SentimentDirection.BEARISH
                if overall_sentiment == SentimentDirection.BULLISH
                else SentimentDirection.BULLISH
            )
            transmission = "Surging imported crude oil prices compress marketing and refining margins at Indian retail fuel stations."
        elif ticker == "ONGC" and root_cause.category == RootCauseCategory.COMMODITY_ENERGY:
            comp_sentiment = overall_sentiment
            transmission = "Higher realized crude price per barrel boosts upstream gross revenue and cash flows from offshore drilling."
        elif ticker in ["TCS", "INFY", "WIPRO", "HCLTECH"]:
            if "rupee" in lower_text or "usd/inr" in lower_text:
                transmission = "Depreciation of INR against USD provides positive currency realization tailwinds on overseas dollar-billed client contracts."
            else:
                transmission = "Global enterprise tech expenditure and BFSI client budgets determine quarterly order intake."
        elif ticker in ["HDFCBANK", "ICICIBANK", "SBIN", "AXISBANK", "KOTAKBANK"]:
            if root_cause.category == RootCauseCategory.MONETARY_POLICY:
                transmission = "RBI Repo rate trajectory dictates credit lending growth, deposit mobilization costs, and Net Interest Margins (NIM)."
            else:
                transmission = "Direct exposure to corporate capex cycle and macroeconomic credit demand across India."
        elif ticker == "DAL" and root_cause.category == RootCauseCategory.COMMODITY_ENERGY:
            comp_sentiment = (
                SentimentDirection.BEARISH
                if overall_sentiment == SentimentDirection.BULLISH
                else SentimentDirection.BULLISH
            )
            transmission = "Escalating jet fuel costs squeeze airline operating margins."
        elif ticker == "XOM" and root_cause.category == RootCauseCategory.COMMODITY_ENERGY:
            comp_sentiment = overall_sentiment
            transmission = "Directly benefits upstream realized barrel prices, boosting quarterly free cash flow."
        elif root_cause.category == RootCauseCategory.REGULATORY_ANTITRUST:
            comp_sentiment = SentimentDirection.BEARISH
            transmission = "Regulatory scrutiny threatens existing pricing power, increases recurring compliance overhead, or restricts market operations."
        elif root_cause.category == RootCauseCategory.EARNINGS_GUIDANCE:
            transmission = "Quarterly financial execution resets consensus institutional valuation models and target multiples."
        else:
            transmission = f"Direct corporate operational exposure to {root_cause.headline_driver.lower()} impacting forward revenue projections."

        affected_companies.append(
            AffectedCompany(
                ticker=ticker,
                nse_symbol=company_info.get("nse_symbol"),
                name=company_info["name"],
                sector=company_info["sector"],
                industry=company_info["industry"],
                country=company_info.get("country", "Global"),
                exchange=company_info.get("exchange", "NASDAQ/NYSE"),
                impact=comp_sentiment,
                impact_score=impact_severity,
                transmission_mechanism=transmission,
                is_primary=True,
                expected_catalyst="Next quarterly results and institutional analyst disclosures",
            )
        )

        if company_info.get("suppliers") and len(affected_companies) < 5:
            supplier_ticker = company_info["suppliers"][0]
            if not any(c.ticker == supplier_ticker for c in affected_companies):
                sup_info = COMPANY_KNOWLEDGE_BASE.get(supplier_ticker)
                if sup_info:
                    affected_sectors.add(sup_info["sector"])
                    affected_companies.append(
                        AffectedCompany(
                            ticker=supplier_ticker,
                            nse_symbol=sup_info.get("nse_symbol"),
                            name=sup_info["name"],
                            sector=sup_info["sector"],
                            industry=sup_info["industry"],
                            country=sup_info.get("country", "Global"),
                            exchange=sup_info.get("exchange", "NSE / BSE"),
                            impact=comp_sentiment,
                            impact_score=max(3, impact_severity - 2),
                            transmission_mechanism=f"Supply chain ripple: Key vendor to {company_info['name']}; volume shifts transmit through order backlog.",
                            is_primary=False,
                            expected_catalyst="Order book realization updates",
                        )
                    )

        if company_info.get("competitors") and len(affected_companies) < 6:
            competitor_ticker = company_info["competitors"][0]
            if not any(c.ticker == competitor_ticker for c in affected_companies):
                comp_rival = COMPANY_KNOWLEDGE_BASE.get(competitor_ticker)
                if comp_rival:
                    rival_sentiment = (
                        SentimentDirection.BULLISH
                        if comp_sentiment == SentimentDirection.BEARISH
                        else SentimentDirection.VOLATILE
                    )
                    affected_sectors.add(comp_rival["sector"])
                    affected_companies.append(
                        AffectedCompany(
                            ticker=competitor_ticker,
                            nse_symbol=comp_rival.get("nse_symbol"),
                            name=comp_rival["name"],
                            sector=comp_rival["sector"],
                            industry=comp_rival["industry"],
                            country=comp_rival.get("country", "Global"),
                            exchange=comp_rival.get("exchange", "NSE / BSE"),
                            impact=rival_sentiment,
                            impact_score=max(3, impact_severity - 3),
                            transmission_mechanism=f"Competitive dynamics: Market shifts around {company_info['name']} create opportunistic pricing or market share rotation for {comp_rival['name']}.",
                            is_primary=False,
                            expected_catalyst="Market share transition reports",
                        )
                    )

    return affected_companies, overall_sentiment, impact_severity, list(affected_sectors)


def generate_detailed_report(
    title: str,
    summary: str,
    root_cause: RootCauseAnalysis,
    companies: List[AffectedCompany],
    sectors: List[str],
    sentiment: SentimentDirection,
) -> DetailedReport:
    """Synthesize a 4-part analytical intelligence report for the event."""
    company_names = (
        ", ".join([f"{c.name} ({c.ticker})" for c in companies[:3]])
        if companies
        else "Indian equity benchmarks"
    )
    sector_str = ", ".join(sectors[:2]) if sectors else "Broader Indian Equities"

    clean_summary = summary.strip()
    if clean_summary.lower() == title.lower() or len(clean_summary) < 30:
        clean_summary = f"Major market-moving development reported across financial wires affecting {sector_str}."

    what_happened = (
        f"{clean_summary} "
        f"This development has triggered active portfolio repositioning across {company_names} on NSE/BSE and global venues."
    )
    root_cause_breakdown = (
        f"Fundamental Trigger: {root_cause.headline_driver}. "
        f"Causal Transmission: {root_cause.underlying_mechanism} "
        f"Historical Precedent: {root_cause.historical_precedent or 'Cyclical valuation recalibration across equity markets.'}"
    )
    market_reaction_rationale = (
        f"Market participants are factoring in a {sentiment.value.lower()} financial impact. "
        f"Domestic mutual funds (DIIs) and foreign institutional investors (FIIs) are re-evaluating forward EBITDA multiples and cash flow visibility. "
        f"Primary transmission vector: {companies[0].transmission_mechanism if companies else 'Sector-wide multiple repricing.'}"
    )
    top_ticker = companies[0].ticker if companies else "NIFTY50"
    key_catalysts_to_watch = (
        f"• Quarterly earnings trajectory, volume growth, and margin guidance for {top_ticker}.\n"
        f"• RBI monetary stance statements, system liquidity adjustments, and USD/INR exchange rate movement.\n"
        f"• Institutional FII / DII net equity cash flows and derivative Open Interest (OI) roll-overs."
    )

    return DetailedReport(
        what_happened=what_happened,
        root_cause_breakdown=root_cause_breakdown,
        market_reaction_rationale=market_reaction_rationale,
        key_catalysts_to_watch=key_catalysts_to_watch,
    )


def process_raw_article_into_event(raw: Dict[str, Any]) -> MarketEvent:
    """Turn a raw RSS/custom article dict into a structured MarketEvent."""
    full_text = f"{raw.get('title', '')}. {raw.get('summary', '')}"
    source_name = raw.get("source_name", "Free Financial Wire")
    raw_region = str(raw.get("region") or "").upper()
    detected_region = determine_market_region(full_text, source_name)
    if raw_region == "INDIA" and detected_region == MarketRegion.GLOBAL:
        region = MarketRegion.INDIA
    else:
        region = detected_region

    root_cause = detect_root_cause(full_text)
    affected_companies, sentiment, impact_score, sectors = identify_affected_companies(
        full_text, root_cause, region
    )

    top_tickers = ", ".join([c.ticker for c in affected_companies[:3]])
    market_effect = (
        f"{root_cause.headline_driver} exerts {sentiment.value.lower()} pressure across "
        f"{', '.join(sectors[:2]) if sectors else 'Indian equities'}. "
        f"Primary impact transmitted to {top_tickers} via "
        f"{affected_companies[0].transmission_mechanism if affected_companies else 'macro capital shifts'}."
    )

    detailed_report = generate_detailed_report(
        title=raw.get("title", ""),
        summary=raw.get("summary", ""),
        root_cause=root_cause,
        companies=affected_companies,
        sectors=sectors,
        sentiment=sentiment,
    )

    return MarketEvent(
        id=raw.get("id", f"evt_{abs(hash(full_text)) & 0xffffffff:x}"),
        title=raw.get("title", "Untitled Financial Event"),
        summary=raw.get("summary", ""),
        source_name=source_name,
        source_url=raw.get("source_url", "#"),
        published_at=raw.get("published_at", ""),
        category=raw.get("category", sectors[0] if sectors else "Macro"),
        market_region=region,
        root_cause=root_cause,
        detailed_report=detailed_report,
        affected_companies=affected_companies,
        market_effect_summary=market_effect,
        overall_sentiment=sentiment,
        market_impact_score=impact_score,
        affected_sectors=sectors,
        raw_snippet=raw.get("raw_snippet", ""),
    )
