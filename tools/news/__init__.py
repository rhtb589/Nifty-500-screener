"""MarketCausal AI financial news, causal impact, and bullish recommendations package."""

from .service import (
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

__all__ = [
    "analyze_custom_headline",
    "get_all_recommendations",
    "get_events_filtered",
    "get_news_dashboard_stats",
    "get_news_event",
    "get_recommendation_detail",
    "get_scheduler_status",
    "get_sources_list",
    "initialize_news_service",
    "refresh_news_feeds",
    "update_scheduler_config",
]
