"""
Diagnostics for the PS4 Camera backend.

The packaged app has no console (stdout goes to devnull), so plain print() calls were lost: firmware,
WinUSB and stream errors never reached session.log. `ps4_log` keeps the console line for source runs and
also writes it to session.log; repeating messages from the 60 Hz stream loop pass a `key` to be throttled.
"""
from __future__ import annotations

from typing import Optional


def ps4_log(level: str, message: str, key: Optional[str] = None, interval_s: float = 5.0) -> None:
    """Prints `message` and writes it to session.log (at most once per `interval_s` when `key` is given)."""
    print(message)
    try:
        from sensor.session_logger import get_session_logger

        logger = get_session_logger()
        if key:
            logger.log_throttled(f"ps4:{key}", level, "PS4-CAMERA", message, interval_s=interval_s)
        else:
            logger.log_event(level, "PS4-CAMERA", message)
    except Exception:
        pass
