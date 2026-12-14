"""Automated News Refresh Scheduler for MarketCausal AI.

Supports daily updates at 8:00 AM IST (Pre-Market) and configurable interval timers,
persisting schedule state in PostgreSQL when configured.
"""

from datetime import datetime, timedelta, timezone
import threading
import time
from typing import Any, Callable, Dict, Optional

from tools.db import (
    load_news_scheduler_state,
    save_news_scheduler_state,
)

IST = timezone(timedelta(hours=5, minutes=30))


class NewsScheduler:
    def __init__(self, refresh_callback: Optional[Callable[[], Any]] = None):
        self.refresh_callback = refresh_callback
        self.mode = "daily_8am"
        self.interval_minutes = 30
        self.target_hour = 8
        self.target_minute = 0
        self.is_active = True
        self.last_refresh_time: Optional[datetime] = None
        self._load_persisted_state()
        self.next_refresh_time: datetime = self._calculate_next_refresh()
        self.is_running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._refresh_lock = threading.Lock()

    def _load_persisted_state(self) -> None:
        try:
            saved = load_news_scheduler_state()
            if saved:
                self.mode = saved.get("mode") or self.mode
                self.interval_minutes = int(saved.get("interval_minutes") or 30)
                last_iso = saved.get("last_refresh_iso")
                if last_iso:
                    self.last_refresh_time = datetime.fromisoformat(last_iso).astimezone(IST)
        except Exception:
            pass

    def _persist_state(self) -> None:
        try:
            last_iso = self.last_refresh_time.isoformat() if self.last_refresh_time else None
            save_news_scheduler_state(self.mode, self.interval_minutes, last_iso)
        except Exception:
            pass

    def _calculate_next_refresh(self) -> datetime:
        now = datetime.now(IST)
        if self.mode == "daily_8am":
            candidate = now.replace(
                hour=self.target_hour, minute=self.target_minute, second=0, microsecond=0
            )
            if candidate <= now:
                candidate = candidate + timedelta(days=1)
            return candidate
        if self.mode.startswith("interval_"):
            try:
                mins = int(self.mode.split("_")[1].replace("m", ""))
            except Exception:
                mins = self.interval_minutes
            base = self.last_refresh_time or now
            candidate = base + timedelta(minutes=mins)
            if candidate <= now:
                candidate = now + timedelta(minutes=mins)
            return candidate
        return now + timedelta(minutes=30)

    def set_mode(self, mode: str, interval_minutes: int = 30):
        with self._lock:
            self.mode = mode
            if mode.startswith("interval_"):
                try:
                    interval_minutes = int(mode.split("_")[1].replace("m", ""))
                except Exception:
                    pass
            self.interval_minutes = interval_minutes
            self.next_refresh_time = self._calculate_next_refresh()
        self._persist_state()

    def is_refresh_due(self) -> bool:
        """Return True if no refresh has occurred yet or the configured window is overdue."""
        with self._lock:
            if not self.is_active:
                return False
            if self.last_refresh_time is None:
                return True
            now = datetime.now(IST)
            if self.mode == "daily_8am":
                today_target = now.replace(
                    hour=self.target_hour, minute=self.target_minute, second=0, microsecond=0
                )
                if now >= today_target and self.last_refresh_time < today_target:
                    return True
                return (now - self.last_refresh_time) >= timedelta(hours=24)
            if self.mode.startswith("interval_"):
                try:
                    mins = int(self.mode.split("_")[1].replace("m", ""))
                except Exception:
                    mins = self.interval_minutes
                return now >= (self.last_refresh_time + timedelta(minutes=mins))
            return now >= (self.last_refresh_time + timedelta(minutes=30))

    def trigger_immediate_refresh(self) -> Dict[str, Any]:
        with self._refresh_lock:
            result: Dict[str, Any] = {}
            if self.refresh_callback:
                try:
                    result = self.refresh_callback()
                except Exception as e:
                    result = {"status": "error", "error": str(e)}

            with self._lock:
                self.last_refresh_time = datetime.now(IST)
                self.next_refresh_time = self._calculate_next_refresh()
            self._persist_state()
            return result

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            now = datetime.now(IST)
            remaining_seconds = max(0, int((self.next_refresh_time - now).total_seconds()))

            hours = remaining_seconds // 3600
            minutes = (remaining_seconds % 3600) // 60
            seconds = remaining_seconds % 60
            countdown_str = (
                f"{hours:02d}h {minutes:02d}m {seconds:02d}s"
                if hours > 0
                else f"{minutes:02d}m {seconds:02d}s"
            )

            mode_labels = {
                "daily_8am": "Daily at 8:00 AM IST (Pre-Market)",
                "interval_15m": "Every 15 Minutes (Market Hours)",
                "interval_30m": "Every 30 Minutes",
                "interval_60m": "Every 60 Minutes",
            }

            return {
                "is_active": self.is_active,
                "mode": self.mode,
                "mode_label": mode_labels.get(self.mode, self.mode),
                "last_refresh_iso": self.last_refresh_time.isoformat() if self.last_refresh_time else None,
                "last_refresh_formatted": (
                    self.last_refresh_time.strftime("%d %b, %I:%M %p IST")
                    if self.last_refresh_time
                    else "Never"
                ),
                "next_refresh_iso": self.next_refresh_time.isoformat(),
                "next_refresh_formatted": self.next_refresh_time.strftime("%d %b, %I:%M %p IST"),
                "remaining_seconds": remaining_seconds,
                "countdown_str": countdown_str,
                "target_time_display": (
                    "08:00 AM IST"
                    if self.mode == "daily_8am"
                    else f"Every {self.interval_minutes}m"
                ),
            }

    def _worker_loop(self):
        while self.is_running:
            try:
                now = datetime.now(IST)
                with self._lock:
                    should_trigger = self.is_active and (now >= self.next_refresh_time)
                if should_trigger:
                    self.trigger_immediate_refresh()
            except Exception:
                pass
            time.sleep(5)

    def start(self):
        if not self.is_running:
            self.is_running = True
            self._thread = threading.Thread(target=self._worker_loop, daemon=True)
            self._thread.start()

    def stop(self):
        self.is_running = False
