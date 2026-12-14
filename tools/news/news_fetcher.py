"""Multi-source concurrent RSS/Atom financial news fetcher and parser."""

import concurrent.futures
import hashlib
import html
import re
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any, Dict, List

from .date_utils import is_within_current_and_past_week, parse_news_datetime
from .sources import FREE_FINANCIAL_SOURCES


def _normalize_published_iso(pub_date: str) -> str:
    """Normalize feed timestamps to UTC ISO-8601 for chronological sorting and UI formatting."""
    dt = parse_news_datetime(pub_date)
    if dt is not None:
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)


def _stable_id(source_id: str, key: str) -> str:
    digest = hashlib.sha1(key.encode("utf-8", errors="ignore")).hexdigest()[:10]
    return f"{source_id}_{digest}"


def clean_html(raw_html: str) -> str:
    """Strip HTML tags and unescape entities."""
    if not raw_html:
        return ""
    clean_text = re.sub(r"<[^>]+>", " ", raw_html)
    clean_text = html.unescape(clean_text)
    return re.sub(r"\s+", " ", clean_text).strip()


def parse_rss_xml(xml_content: bytes, source: Dict[str, str]) -> List[Dict[str, Any]]:
    """Parse RSS 2.0 / Atom feed XML into uniform event dicts."""
    items: List[Dict[str, Any]] = []
    try:
        root = ET.fromstring(xml_content)
    except Exception:
        return items

    channel = root.find("channel")
    if channel is not None:
        for item in channel.findall("item"):
            title = item.findtext("title") or ""
            link = item.findtext("link") or ""
            description = item.findtext("description") or ""
            pub_date = item.findtext("pubDate") or datetime.now(timezone.utc).isoformat()
            guid = item.findtext("guid") or link or title

            clean_desc = clean_html(description)
            clean_t = clean_html(title)

            if clean_t and is_within_current_and_past_week(pub_date):
                items.append({
                    "id": _stable_id(source["id"], guid or clean_t),
                    "title": clean_t,
                    "summary": clean_desc or clean_t,
                    "source_name": source["name"],
                    "source_url": link,
                    "published_at": _normalize_published_iso(pub_date),
                    "category": source.get("category", "General"),
                    "region": source.get("region", "GLOBAL"),
                    "raw_snippet": clean_desc[:350] if clean_desc else clean_t,
                })
        return items

    namespaces = {"atom": "http://www.w3.org/2005/Atom"}
    atom_entries = root.findall("atom:entry", namespaces) or root.findall("entry")
    for entry in atom_entries:
        title = (
            entry.findtext("atom:title", namespaces=namespaces)
            or entry.findtext("title")
            or ""
        )
        link_elem = entry.find("atom:link", namespaces=namespaces) or entry.find("link")
        link = link_elem.attrib.get("href", "") if link_elem is not None else ""
        summary = (
            entry.findtext("atom:summary", namespaces=namespaces)
            or entry.findtext("summary")
            or entry.findtext("atom:content", namespaces=namespaces)
            or ""
        )
        pub_date = (
            entry.findtext("atom:updated", namespaces=namespaces)
            or entry.findtext("updated")
            or datetime.now(timezone.utc).isoformat()
        )
        guid = (
            entry.findtext("atom:id", namespaces=namespaces)
            or entry.findtext("id")
            or link
            or title
        )

        clean_desc = clean_html(summary)
        clean_t = clean_html(title)

        if clean_t and is_within_current_and_past_week(pub_date):
            items.append({
                "id": _stable_id(source["id"], guid or clean_t),
                "title": clean_t,
                "summary": clean_desc or clean_t,
                "source_name": source["name"],
                "source_url": link,
                "published_at": _normalize_published_iso(pub_date),
                "category": source.get("category", "General"),
                "region": source.get("region", "GLOBAL"),
                "raw_snippet": clean_desc[:350] if clean_desc else clean_t,
            })

    return items


def fetch_single_feed(source: Dict[str, str], timeout: int = 7) -> List[Dict[str, Any]]:
    """Fetch and parse a single RSS/Atom feed with timeout."""
    req = urllib.request.Request(
        source["url"],
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/rss+xml, application/xml, text/xml, */*",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            if response.status == 200:
                return parse_rss_xml(response.read(), source)
    except Exception:
        return []
    return []


def fetch_all_feeds(max_workers: int = 6) -> List[Dict[str, Any]]:
    """Concurrently poll all configured free financial news channels."""
    all_articles: List[Dict[str, Any]] = []
    seen_titles = set()

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(fetch_single_feed, s): s for s in FREE_FINANCIAL_SOURCES}
        for future in concurrent.futures.as_completed(futures):
            try:
                for art in future.result():
                    norm = art["title"].lower().strip()
                    if norm not in seen_titles and len(norm) > 10:
                        seen_titles.add(norm)
                        all_articles.append(art)
            except Exception:
                continue

    return all_articles
