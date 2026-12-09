"""Thread-safe Telegram alert notifier using pure stdlib — zero new dependencies."""

import logging
import threading
import time
import urllib.parse
import urllib.request

logger = logging.getLogger("retail_vision.notifier")

_SENT_CACHE: dict[str, float] = {}
_CACHE_LOCK = threading.Lock()


def send_telegram_alert_async(
    bot_token: str,
    chat_id: str,
    text: str,
    dedupe_key: str = "",
    cooldown_sec: float = 300.0,
) -> bool:
    """Send a Telegram message in a daemon thread, with dedupe cooldown."""
    if not bot_token or not chat_id or not text:
        return False

    with _CACHE_LOCK:
        if dedupe_key:
            last_sent = _SENT_CACHE.get(dedupe_key, -1e9)
            if time.time() - last_sent < cooldown_sec:
                return False
            _SENT_CACHE[dedupe_key] = time.time()

    def _post() -> None:
        try:
            data = urllib.parse.urlencode(
                {"chat_id": chat_id, "text": text}, encoding="utf-8"
            ).encode("utf-8")
            req = urllib.request.Request(
                f"https://api.telegram.org/bot{bot_token}/sendMessage",
                data=data,
                method="POST",
            )
            urllib.request.urlopen(req, timeout=5.0)
        except (OSError, ValueError):
            logger.warning("Telegram alert failed")

    threading.Thread(target=_post, daemon=True).start()
    return True


def reset_notifier_cache() -> None:
    """Reset the sent cache for unit tests."""
    with _CACHE_LOCK:
        _SENT_CACHE.clear()
