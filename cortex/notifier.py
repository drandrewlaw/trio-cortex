"""Notification sender — Telegram, Slack, Email.

Channel-specific config (tokens, recipient addresses) is read from the
PG `notification_channels` table, set via the frontend Settings page.

Email is sent via Resend API (env var RESEND_API_KEY).
Sender address via RESEND_FROM (default: notifications@trio.dev).
"""

from __future__ import annotations

import html
import json
import logging
import os
import time

import httpx

logger = logging.getLogger("trio.notifier")

# ── Resend config (env vars, read lazily so dotenv can load first) ────────


def _resend_api_key() -> str:
    return os.environ.get("RESEND_API_KEY", "")


def _resend_from() -> str:
    return os.environ.get("RESEND_FROM", "Trio Alerts <notifications@trio.dev>")


# ── PG config cache (refreshed every 60s) ────────────────────────────────

_pg_config_cache: dict[str, dict] = {}
_pg_config_ts: float = 0
_PG_CACHE_TTL = 60  # seconds


def _load_pg_config(db) -> dict[str, dict]:
    """Load notification channel configs from PG via TrioDB (sync)."""
    global _pg_config_cache, _pg_config_ts

    if time.time() - _pg_config_ts < _PG_CACHE_TTL and _pg_config_cache:
        return _pg_config_cache

    try:
        cur = db._execute(
            "SELECT channel, config, enabled FROM notification_channels WHERE enabled = true"
        )
        rows = cur.fetchall()
        db._finish_read(cur)
        result = {}
        for r in rows:
            channel = r[0]
            config = r[1]
            if isinstance(config, str):
                config = json.loads(config)
            if config:
                result[channel] = config
        _pg_config_cache = result
        _pg_config_ts = time.time()
        logger.debug("Loaded %d notification channel configs from PG", len(result))
        return result
    except Exception as e:
        logger.debug("Could not load notification config from PG: %s", e)
        return _pg_config_cache


def _get_config(channel: str, db) -> dict:
    """Get config for a channel from PG."""
    pg_configs = _load_pg_config(db)
    return pg_configs.get(channel, {})


# ── Public API ───────────────────────────────────────────────────────────


def is_channel_configured(channel: str, db) -> bool:
    """Check if a notification channel has the required config."""
    channel = channel.lower()
    cfg = _get_config(channel, db)
    if channel == "telegram":
        return bool(cfg.get("bot_token") and cfg.get("chat_id"))
    if channel == "slack":
        return bool(cfg.get("webhook_url"))
    if channel == "email":
        return bool(_resend_api_key() and cfg.get("smtp_to"))
    return False


def send_telegram(message: str, image_bytes: bytes | None, db) -> bool:
    """Send a message (and optional image) via Telegram Bot API."""
    cfg = _get_config("telegram", db)
    bot_token = cfg.get("bot_token", "")
    chat_id = cfg.get("chat_id", "")
    if not bot_token or not chat_id:
        logger.warning("Telegram not configured (missing bot_token or chat_id)")
        return False
    try:
        base = f"https://api.telegram.org/bot{bot_token}"
        if image_bytes:
            resp = httpx.post(
                f"{base}/sendPhoto",
                data={
                    "chat_id": chat_id,
                    "caption": message[:1024],
                    "parse_mode": "HTML",
                },
                files={"photo": ("alert.jpg", image_bytes, "image/jpeg")},
                timeout=15,
            )
        else:
            resp = httpx.post(
                f"{base}/sendMessage",
                json={"chat_id": chat_id, "text": message[:4096], "parse_mode": "HTML"},
                timeout=15,
            )
        if resp.status_code == 200:
            logger.info("Telegram alert sent")
            return True
        logger.warning("Telegram API error: %d %s", resp.status_code, resp.text[:200])
        return False
    except Exception as e:
        logger.error("Telegram send failed: %s", e)
        return False


def send_slack(message: str, db) -> bool:
    """Send a message via Slack incoming webhook."""
    cfg = _get_config("slack", db)
    webhook_url = cfg.get("webhook_url", "")
    if not webhook_url:
        logger.warning("Slack not configured (missing webhook_url)")
        return False
    try:
        resp = httpx.post(
            webhook_url,
            json={"text": message},
            timeout=15,
        )
        if resp.status_code == 200:
            logger.info("Slack alert sent")
            return True
        logger.warning("Slack webhook error: %d %s", resp.status_code, resp.text[:200])
        return False
    except Exception as e:
        logger.error("Slack send failed: %s", e)
        return False


def send_email(subject: str, body: str, db) -> bool:
    """Send an email via Resend API.

    RESEND_API_KEY and RESEND_FROM from env vars; recipient from PG.
    """
    cfg = _get_config("email", db)
    to_addr = cfg.get("smtp_to", "")
    api_key = _resend_api_key()
    if not api_key:
        logger.warning("Email not configured (missing RESEND_API_KEY env var)")
        return False
    if not to_addr:
        logger.warning("Email not configured (no recipient set in Settings)")
        return False
    try:
        resp = httpx.post(
            "https://api.resend.com/emails",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "from": _resend_from(),
                "to": [to_addr],
                "subject": subject,
                "text": body,
            },
            timeout=15,
        )
        if resp.status_code in (200, 201):
            logger.info("Email alert sent to %s via Resend", to_addr)
            return True
        logger.warning("Resend API error: %d %s", resp.status_code, resp.text[:200])
        return False
    except Exception as e:
        logger.error("Email send failed: %s", e)
        return False


def send_notification(
    channel: str,
    rule_name: str,
    event_desc: str,
    camera_name: str,
    image_bytes: bytes | None,
    db,
) -> bool:
    """Send a notification via the specified channel.

    Args:
        db: TrioDB instance for reading PG config.

    Returns True if sent successfully.
    """
    channel = channel.lower()
    title = f"\U0001f6a8 Alert: {rule_name}"
    # Escape HTML entities for Telegram's HTML parse_mode
    safe_desc = html.escape(event_desc[:500])
    safe_camera = html.escape(camera_name) if camera_name else ""
    body = f"<b>{html.escape(title)}</b>\n\n{safe_desc}"
    if camera_name:
        body += f"\n\n\U0001f4f7 Camera: {safe_camera}"

    if channel == "telegram":
        return send_telegram(body, image_bytes, db)
    elif channel == "slack":
        plain = f"*{title}*\n{event_desc[:500]}"
        if camera_name:
            plain += f"\n\U0001f4f7 Camera: {camera_name}"
        return send_slack(plain, db)
    elif channel == "email":
        return send_email(
            subject=f"Trio Alert: {rule_name}",
            body=f"{event_desc}\n\nCamera: {camera_name}"
            if camera_name
            else event_desc,
            db=db,
        )
    else:
        logger.warning("Unknown notification channel: %s", channel)
        return False
