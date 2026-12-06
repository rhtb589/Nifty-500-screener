"""Pydantic schemas for MarketCausal AI news events and technical recommendations."""

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class SentimentDirection(str, Enum):
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"
    VOLATILE = "VOLATILE"
    NEUTRAL = "NEUTRAL"


class MarketRegion(str, Enum):
    INDIA = "INDIA"
    GLOBAL = "GLOBAL"
    CROSS_MARKET = "CROSS_MARKET"


class RootCauseCategory(str, Enum):
    MONETARY_POLICY = "Monetary Policy & RBI Action"
    MACRO_INFLATION = "Inflation & Rupee / Macro Indicators"
    EARNINGS_GUIDANCE = "Corporate Earnings & Guidance"
    REGULATORY_ANTITRUST = "SEBI Directives & Regulatory Policy"
    SUPPLY_CHAIN = "Supply Chain & Logistics Disruption"
    GEOPOLITICS_TRADE = "Geopolitics, Sanctions & Trade Flow"
    TECH_DISRUPTION = "Technological Disruption & Telecom Cycle"
    COMMODITY_ENERGY = "Crude Oil & Commodity Price Shocks"
    CORPORATE_GOVERNANCE = "Corporate Governance & M&A Actions"
    BANKING_LIQUIDITY = "Banking System Liquidity & Credit"
    OTHER = "General Market Dynamics"


class AffectedCompany(BaseModel):
    ticker: str
    nse_symbol: Optional[str] = None
    name: str
    sector: str
    industry: Optional[str] = None
    country: str = Field(default="IN", description="IN (India)")
    exchange: Optional[str] = Field(default="NSE / BSE", description="NSE, BSE")
    impact: SentimentDirection
    impact_score: int = Field(ge=1, le=10)
    transmission_mechanism: str
    is_primary: bool = Field(default=True)
    expected_catalyst: Optional[str] = None


class RootCauseAnalysis(BaseModel):
    category: RootCauseCategory
    headline_driver: str
    underlying_mechanism: str
    confidence_score: float = Field(default=0.85, ge=0.0, le=1.0)
    historical_precedent: Optional[str] = None


class DetailedReport(BaseModel):
    what_happened: str
    root_cause_breakdown: str
    market_reaction_rationale: str
    key_catalysts_to_watch: str


class MarketEvent(BaseModel):
    id: str
    title: str
    summary: str
    source_name: str
    source_url: str
    published_at: str
    category: str
    market_region: MarketRegion = Field(default=MarketRegion.INDIA)
    root_cause: RootCauseAnalysis
    detailed_report: DetailedReport
    affected_companies: List[AffectedCompany]
    market_effect_summary: str
    overall_sentiment: SentimentDirection
    market_impact_score: int = Field(ge=1, le=10)
    affected_sectors: List[str]
    raw_snippet: Optional[str] = None


class TechnicalBasisItem(BaseModel):
    indicator: str
    status: str
    detail: str
    verdict: str = Field(default="BULLISH")


class TechnicalTradeSetup(BaseModel):
    entry_zone: str
    target_1: str
    target_2: str
    stop_loss: str
    risk_reward: str


class TechnicalScrip(BaseModel):
    ticker: str
    nse_symbol: str
    name: str
    sector: str
    exchange: str = "NSE"
    current_price: float
    price_change_pct: float
    technical_score: float = Field(ge=1.0, le=10.0)
    composite_score: Optional[float] = None
    composite_grade: Optional[str] = None
    bullish_conviction: str
    chart_pattern: str
    primary_basis_summary: str
    basis_criteria: List[TechnicalBasisItem]
    trade_setup: TechnicalTradeSetup
    news_catalyst_synergy: Optional[str] = None
    recommendation_source: str = Field(default="Curated + PostgreSQL Live")
    data_source: str = Field(default="PostgreSQL (Nifty 500)")
    last_updated: str
