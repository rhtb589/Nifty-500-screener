"""Date & time horizon utilities for MarketCausal AI news filtering."""

import email.utils
from datetime import datetime, timedelta, timezone
from typing import Optional

IST = timezone(timedelta(hours=5, minutes=30))


def parse_news_datetime(date_str: Optional[str]) -> Optional[datetime]:
    """Parse ISO, RFC 2822, or common news timestamp into a UTC datetime."""
    if not date_str:
        return None

    clean_str = date_str.strip()
    if clean_str.lower() in ["just now", "today", "live"]:
        return datetime.now(timezone.utc)

    try:
        normalized = clean_str.replace("Z", "+00:00")
        dt = datetime.fromisoformat(normalized)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        pass

    try:
        dt = email.utils.parsedate_to_datetime(clean_str)
        if dt is not None:
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
    except Exception:
        pass

    custom_formats = [
        "%Y-%m-%d %H:%M:%S",
        "%d %b %Y %H:%M:%S",
        "%d %B %Y %H:%M:%S",
        "%Y-%m-%d",
        "%d-%m-%Y",
        "%d/%m/%Y",
    ]
    for fmt in custom_formats:
        try:
            dt = datetime.strptime(clean_str, fmt)
            return dt.replace(tzinfo=timezone.utc)
        except Exception:
            continue

    return None


def get_current_and_past_week_cutoff(
    reference_time: Optional[datetime] = None,
) -> datetime:
    """Start of the past calendar week (Monday 00:00:00 UTC)."""
    now = reference_time or datetime.now(timezone.utc)
    days_back = now.weekday() + 7
    return (now - timedelta(days=days_back)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )


def is_within_current_and_past_week(
    date_str: Optional[str], reference_time: Optional[datetime] = None
) -> bool:
    """Check if a publication date falls within the current or past week."""
    dt = parse_news_datetime(date_str)
    if not dt:
        return True
    cutoff = get_current_and_past_week_cutoff(reference_time)
    now = reference_time or datetime.now(timezone.utc)
    max_future = now + timedelta(days=1)
    return cutoff <= dt <= max_future


def format_time_window_label(reference_time: Optional[datetime] = None) -> str:
    """Human-readable date range string for the current and past week."""
    cutoff = get_current_and_past_week_cutoff(reference_time)
    end_of_current_week = cutoff + timedelta(days=13, hours=23, minutes=59)
    return f"{cutoff.strftime('%d %b')} - {end_of_current_week.strftime('%d %b %Y')}"
