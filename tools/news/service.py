"""Service layer for MarketCausal AI news & recommendations (PostgreSQL-backed)."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    _REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)
    import tools.news  # noqa: F401

    __package__ = "tools.news"

from tools.db import (
    get_news_event_by_id,
    load_all_news_events,
    upsert_news_events,
)

from .causal_engine import process_raw_article_into_event
from .date_utils import format_time_window_label, is_within_current_and_past_week, parse_news_datetime
from .models import MarketEvent, SentimentDirection
from .news_fetcher import fetch_all_feeds
from .scheduler import NewsScheduler
from .seed_data import build_curated_seed_events
from .sources import FREE_FINANCIAL_SOURCES
from .technical_engine import clear_quotes_cache, get_all_bullish_scrips, get_scrip_technical_detail

_SCHEDULER: Optional[NewsScheduler] = None
_INIT_LOCK = threading.Lock()
_INITIALIZED = False


def _event_to_dict(evt: MarketEvent) -> Dict[str, Any]:
    return evt.model_dump(mode="json")


def _load_events_map() -> Dict[str, Dict[str, Any]]:
    rows = load_all_news_events()
    if not rows:
        seeds = [_event_to_dict(e) for e in build_curated_seed_events()]
        upsert_news_events(seeds)
        rows = load_all_news_events()
    return {r["id"]: r for r in rows}


def _save_events(events: List[Dict[str, Any]]) -> None:
    if events:
        upsert_news_events(events)


def execute_feed_refresh() -> Dict[str, Any]:
    """Crawl configured RSS wires, compute causal intelligence, and persist to DB."""
    existing = _load_events_map()
    raw_articles = fetch_all_feeds()
    newly_added: List[Dict[str, Any]] = []

    for raw in raw_articles:
        article_id = raw.get("id")
        pub_date = raw.get("published_at")
        if not is_within_current_and_past_week(pub_date):
            continue
        if article_id and article_id not in existing:
            try:
                evt = _event_to_dict(process_raw_article_into_event(raw))
                newly_added.append(evt)
                existing[evt["id"]] = evt
            except Exception:
                continue

    _save_events(newly_added)
    return {
        "status": "success",
        "sources_polled": len(FREE_FINANCIAL_SOURCES),
        "new_events_ingested": len(newly_added),
        "total_events_in_index": len(existing),
    }


def initialize_news_service(start_scheduler: bool = True) -> None:
    """Ensure news events are loaded, refresh overdue feeds, and start scheduler once."""
    global _SCHEDULER, _INITIALIZED
    with _INIT_LOCK:
        if not _INITIALIZED:
            existing = _load_events_map()
            _SCHEDULER = NewsScheduler(refresh_callback=execute_feed_refresh)
            current_week_count = sum(
                1 for e in existing.values() if is_within_current_and_past_week(e.get("published_at"))
            )
            should_refresh = (
                start_scheduler
                and os.environ.get("DISABLE_BOOT_NEWS_REFRESH", "0") != "1"
                and (current_week_count == 0 or _SCHEDULER.is_refresh_due())
            )
            if should_refresh:
                if current_week_count == 0:
                    _SCHEDULER.trigger_immediate_refresh()
                else:
                    threading.Thread(
                        target=_SCHEDULER.trigger_immediate_refresh,
                        daemon=True,
                    ).start()
            if start_scheduler and os.environ.get("ENABLE_NEWS_SCHEDULER", "1") == "1":
                _SCHEDULER.start()
            _INITIALIZED = True


def _get_scheduler() -> NewsScheduler:
    if not _INITIALIZED or _SCHEDULER is None:
        initialize_news_service(start_scheduler=True)
    assert _SCHEDULER is not None
    return _SCHEDULER


def get_events_filtered(
    search: Optional[str] = None,
    ticker: Optional[str] = None,
    root_cause_cat: Optional[str] = None,
    sentiment: Optional[str] = None,
    min_impact: Optional[int] = None,
    source: Optional[str] = None,
    sector: Optional[str] = None,
    region: Optional[str] = "INDIA",
    time_window: Optional[str] = "current_and_past_week",
) -> Dict[str, Any]:
    initialize_news_service()
    results = list(_load_events_map().values())
    _epoch_min = datetime.min.replace(tzinfo=timezone.utc)
    results.sort(
        key=lambda x: parse_news_datetime(x.get("published_at")) or _epoch_min,
        reverse=True,
    )

    if time_window != "all":
        results = [e for e in results if is_within_current_and_past_week(e.get("published_at"))]

    target_region = region.upper().strip() if region else "INDIA"
    if target_region != "ALL":
        results = [
            e for e in results
            if e.get("market_region") == target_region
            or (
                target_region in ("INDIA", "GLOBAL")
                and e.get("market_region") == "CROSS_MARKET"
            )
        ]

    if search:
        s = search.lower().strip()
        results = [
            e for e in results
            if s in (e.get("title") or "").lower()
            or s in (e.get("summary") or "").lower()
            or s in ((e.get("root_cause") or {}).get("headline_driver") or "").lower()
            or any(
                s in (c.get("name") or "").lower() or s in (c.get("ticker") or "").lower()
                for c in (e.get("affected_companies") or [])
            )
        ]

    if ticker:
        t = ticker.upper().strip().replace(".NS", "")
        results = [
            e for e in results
            if any(
                (c.get("ticker") or "").upper() == t
                for c in (e.get("affected_companies") or [])
            )
        ]

    if root_cause_cat:
        rc = root_cause_cat.lower().strip()
        results = [
            e for e in results
            if rc in (((e.get("root_cause") or {}).get("category")) or "").lower()
        ]

    if sentiment:
        sent = sentiment.upper().strip()
        results = [e for e in results if e.get("overall_sentiment") == sent]

    if min_impact:
        results = [e for e in results if int(e.get("market_impact_score") or 0) >= int(min_impact)]

    if source:
        src = source.lower().strip()
        results = [e for e in results if src in (e.get("source_name") or "").lower()]

    if sector:
        sec = sector.lower().strip()
        results = [
            e for e in results
            if any(sec in s.lower() for s in (e.get("affected_sectors") or []))
        ]

    return {
        "total": len(results),
        "time_window": time_window or "current_and_past_week",
        "time_window_label": format_time_window_label(),
        "events": results,
    }


def get_news_event(event_id: str) -> Optional[Dict[str, Any]]:
    initialize_news_service()
    return get_news_event_by_id(event_id)


def refresh_news_feeds() -> Dict[str, Any]:
    return _get_scheduler().trigger_immediate_refresh()


def get_scheduler_status() -> Dict[str, Any]:
    return _get_scheduler().get_status()


def update_scheduler_config(mode: str, interval_minutes: int = 30) -> Dict[str, Any]:
    sched = _get_scheduler()
    sched.set_mode(mode, interval_minutes or 30)
    return {"status": "updated", "current_schedule": sched.get_status()}


def analyze_custom_headline(
    text: str, title: Optional[str] = None, source: Optional[str] = None
) -> Dict[str, Any]:
    initialize_news_service()
    clean_text = (text or "").strip()
    if len(clean_text) < 5:
        raise ValueError("Please provide a valid news headline or summary text.")

    digest = hashlib.sha1(clean_text.encode("utf-8", errors="ignore")).hexdigest()[:10]
    raw = {
        "id": f"custom_{digest}",
        "title": title if title else clean_text[:100] + ("..." if len(clean_text) > 100 else ""),
        "summary": clean_text,
        "source_name": source or "Custom Indian Market Analysis",
        "source_url": "#",
        "published_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "category": "Indian Equities",
        "region": "INDIA",
        "raw_snippet": clean_text[:300],
    }

    evt = _event_to_dict(process_raw_article_into_event(raw))
    _save_events([evt])
    return evt


def get_news_dashboard_stats(
    time_window: str = "current_and_past_week", region: str = "INDIA"
) -> Dict[str, Any]:
    events = get_events_filtered(region=region, time_window=time_window)["events"]
    total_events = len(events)

    high_impact_count = sum(1 for e in events if int(e.get("market_impact_score") or 0) >= 8)
    bullish_count = sum(1 for e in events if e.get("overall_sentiment") == SentimentDirection.BULLISH.value)
    bearish_count = sum(1 for e in events if e.get("overall_sentiment") == SentimentDirection.BEARISH.value)
    volatile_count = sum(1 for e in events if e.get("overall_sentiment") == SentimentDirection.VOLATILE.value)

    root_cause_counts: Dict[str, int] = {}
    for e in events:
        cat = ((e.get("root_cause") or {}).get("category")) or "Other"
        root_cause_counts[cat] = root_cause_counts.get(cat, 0) + 1

    company_stats: Dict[str, Dict[str, Any]] = {}
    for e in events:
        for c in e.get("affected_companies") or []:
            tk = c.get("ticker")
            if not tk:
                continue
            if tk not in company_stats:
                company_stats[tk] = {
                    "ticker": tk,
                    "nse_symbol": c.get("nse_symbol"),
                    "name": c.get("name"),
                    "sector": c.get("sector"),
                    "exchange": c.get("exchange") or "NSE / BSE",
                    "mentions": 0,
                    "bullish": 0,
                    "bearish": 0,
                    "volatile": 0,
                    "avg_impact": 0.0,
                    "impact_scores": [],
                }
            cs = company_stats[tk]
            cs["mentions"] += 1
            imp = c.get("impact")
            if imp == SentimentDirection.BULLISH.value:
                cs["bullish"] += 1
            elif imp == SentimentDirection.BEARISH.value:
                cs["bearish"] += 1
            else:
                cs["volatile"] += 1
            cs["impact_scores"].append(int(c.get("impact_score") or 5))

    for v in company_stats.values():
        scores = v.pop("impact_scores")
        v["avg_impact"] = round(sum(scores) / len(scores), 1) if scores else 0.0

    sorted_companies = sorted(company_stats.values(), key=lambda x: x["mentions"], reverse=True)

    sector_counts: Dict[str, int] = {}
    for e in events:
        for s in e.get("affected_sectors") or []:
            sector_counts[s] = sector_counts.get(s, 0) + 1

    india_events = sum(1 for e in events if e.get("market_region") == "INDIA")
    global_events = sum(1 for e in events if e.get("market_region") == "GLOBAL")
    cross_events = sum(1 for e in events if e.get("market_region") == "CROSS_MARKET")

    return {
        "total_events": total_events,
        "time_window_label": format_time_window_label(),
        "high_impact_count": high_impact_count,
        "sentiment_split": {
            "bullish": bullish_count,
            "bearish": bearish_count,
            "volatile": volatile_count,
        },
        "regional_split": {
            "india": india_events,
            "global": global_events,
            "cross": cross_events,
        },
        "root_causes": root_cause_counts,
        "top_companies": sorted_companies[:20],
        "sector_distribution": sector_counts,
        "free_sources_active": len(FREE_FINANCIAL_SOURCES),
    }


def get_all_recommendations(
    min_score: float = 6.5, sector: Optional[str] = None, refresh: bool = False
) -> Dict[str, Any]:
    initialize_news_service()
    if refresh:
        clear_quotes_cache()
    events = list(_load_events_map().values())
    scrips = get_all_bullish_scrips(
        min_score=min_score, use_live_quotes=refresh, events=events
    )
    if sector:
        s = sector.lower().strip()
        scrips = [sc for sc in scrips if s in sc.sector.lower()]
    return {
        "status": "success",
        "total": len(scrips),
        "data_source": "Yahoo Finance (NSE Live)" if refresh else "PostgreSQL (Nifty 500)",
        "scrips": [sc.model_dump(mode="json") for sc in scrips],
    }


def get_recommendation_detail(ticker: str) -> Optional[Dict[str, Any]]:
    initialize_news_service()
    events = list(_load_events_map().values())
    sc = get_scrip_technical_detail(ticker, events=events)
    return sc.model_dump(mode="json") if sc else None


def get_sources_list() -> List[Dict[str, str]]:
    return FREE_FINANCIAL_SOURCES


if __name__ == "__main__":
    _load_events_map()
    summary = NewsScheduler(refresh_callback=execute_feed_refresh).trigger_immediate_refresh()
    print(json.dumps(summary, indent=2))
