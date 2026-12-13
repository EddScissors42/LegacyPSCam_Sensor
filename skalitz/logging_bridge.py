"""
Skalitz Tracking Engine — Decoupled Logging Sink.

Allows Skalitz Engine modules to emit structured diagnostic logs without importing
`sensor.session_logger`. The host application (e.g., `sensor/tracking_session.py`)
injects its logger via `set_logger_sink(...)`; standalone / cross-platform callers
work cleanly with zero host dependencies.
"""
from __future__ import annotations

from typing import Any, Optional

_LOGGER_SINK: Optional[Any] = None


def set_logger_sink(logger: Optional[Any]) -> None:
    """Registers an external logger object exposing `log_event` and `log_throttled`."""
    global _LOGGER_SINK
    _LOGGER_SINK = logger


def get_logger_sink() -> Optional[Any]:
    return _LOGGER_SINK


def log_event(level: str, category: str, message: str) -> None:
    sink = _LOGGER_SINK
    if sink is None:
        return
    try:
        fn = getattr(sink, "log_event", None)
        if fn is not None:
            fn(level, category, message)
    except Exception:
        pass


def log_throttled(
    key: str,
    level: str,
    category: str,
    message: str,
    interval_s: float = 5.0,
) -> None:
    sink = _LOGGER_SINK
    if sink is None:
        return
    try:
        fn = getattr(sink, "log_throttled", None)
        if fn is not None:
            fn(key, level, category, message, interval_s=interval_s)
    except Exception:
        pass


__all__ = [
    "set_logger_sink",
    "get_logger_sink",
    "log_event",
    "log_throttled",
]
