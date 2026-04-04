"""Cookie rotation policy for YouTube stream access."""

from __future__ import annotations

import logging
import os
import threading
import time

logger = logging.getLogger(__name__)


class CookieRotator:
    """Manages multiple YouTube cookies with rotation and health tracking."""

    def __init__(self, cookies_dir: str, cooldown_seconds: int = 3600):
        self.cookies_dir = cookies_dir
        self.cooldown = cooldown_seconds
        self.cookies: list[str] = []
        self.blocked_until: dict[str, float] = {}
        self._current_index = 0
        self._lock = threading.Lock()
        self._load_cookies()

    def _load_cookies(self) -> None:
        if not os.path.isdir(self.cookies_dir):
            logger.warning("[CookieRotator] Directory not found: %s", self.cookies_dir)
            return
        for file_name in sorted(os.listdir(self.cookies_dir)):
            if file_name.endswith(".txt"):
                self.cookies.append(os.path.join(self.cookies_dir, file_name))
        logger.info("[CookieRotator] Loaded %s cookie files", len(self.cookies))

    def get_next_cookie(self) -> str | None:
        if not self.cookies:
            return None
        now = time.monotonic()
        with self._lock:
            for _ in range(len(self.cookies)):
                cookie = self.cookies[self._current_index]
                self._current_index = (self._current_index + 1) % len(self.cookies)
                if (
                    cookie not in self.blocked_until
                    or now >= self.blocked_until[cookie]
                ):
                    return cookie
        return None

    def mark_blocked(self, cookie_path: str) -> None:
        with self._lock:
            self.blocked_until[cookie_path] = time.monotonic() + self.cooldown
            blocked_count = sum(
                1
                for cookie in self.cookies
                if cookie in self.blocked_until
                and time.monotonic() < self.blocked_until[cookie]
            )
            logger.warning(
                "[CookieRotator] Cookie blocked: %s, %s/%s cookies blocked",
                os.path.basename(cookie_path),
                blocked_count,
                len(self.cookies),
            )

    def get_status(self) -> dict:
        now = time.monotonic()
        with self._lock:
            blocked = [
                {
                    "file": os.path.basename(cookie),
                    "cooldown_remaining_seconds": int(self.blocked_until[cookie] - now),
                }
                for cookie in self.cookies
                if cookie in self.blocked_until and now < self.blocked_until[cookie]
            ]
            return {
                "total": len(self.cookies),
                "available": len(self.cookies) - len(blocked),
                "blocked": blocked,
            }
