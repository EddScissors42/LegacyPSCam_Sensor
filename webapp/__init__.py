"""
Legacy PSCam Sensor - new Phone WebApp (`WebApp Controller`, Legacy Lab).

Everything the new WebApp needs lives here, apart from the rest of the app:
  - `server.py`: HTTPS/WSS server (:8445), up to 6 phones, each bridged to `Legacy Lab.exe`.
  - `legacylab_bridge.py`: native client of Legacy Lab's own phone WebSocket protocol (no DLL).
  - `static/phone_webapp.html`: the page the phone opens (Hand Tracking + Camera Tracking).
  - `static/skalitz_js/`: Skalitz JS (Lite), the Skalitz Engine refining the camera pose on the phone.

It uses `sensor/` (TLS, LAN helpers, config, logs); `sensor/` never imports it.
"""
from __future__ import annotations

import sys
from pathlib import Path

if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
    STATIC_DIR = Path(sys._MEIPASS) / "webapp" / "static"
else:
    STATIC_DIR = Path(__file__).resolve().parent / "static"

PHONE_WEBAPP_HTML_PATH = STATIC_DIR / "phone_webapp.html"
SKALITZ_JS_DIR = STATIC_DIR / "skalitz_js"


def load_static(relpath: str, fallback: str = "") -> str:
    """Reads a text file from `webapp/static/` (source tree or PyInstaller bundle)."""
    try:
        return (STATIC_DIR / relpath).read_text(encoding="utf-8")
    except Exception:
        return fallback


_LAZY = {
    "PhoneWebAppServer": "webapp.server",
    "PhoneWebAppSlot": "webapp.server",
    "get_phone_webapp_server": "webapp.server",
    "skalitz_js_bundle": "webapp.server",
    "LegacyLabPhoneClient": "webapp.legacylab_bridge",
}


def __getattr__(name: str):
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(f"module 'webapp' has no attribute {name!r}")
    import importlib
    return getattr(importlib.import_module(mod), name)


__all__ = ["STATIC_DIR", "PHONE_WEBAPP_HTML_PATH", "SKALITZ_JS_DIR", "load_static", *_LAZY]
