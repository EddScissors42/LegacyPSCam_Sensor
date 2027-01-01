"""
Theme Palette, Typography, and Calibration Presets for Legacy PSCam Sensor UI.
Features:
- Crisp White & PlayStation Blue (#00439C) aesthetic.
- Bundled Custom Typography:
  * 'Kanit' for the brand title ("Legacy PSCam Sensor")
  * 'National Park' for headings, tabs, card titles, and interactive controls
  * 'Inter Tight' for body text, descriptions, status messages, and metadata
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
FONTS_DIR = BASE_DIR / "assets" / "fonts"

FONT_TITLE = "Kanit"
FONT_HEADING = "National Park"
FONT_BODY = "Inter Tight"

# --- Refined Apple-Inspired Crisp Light & PlayStation Blue Palette ---
PALETTE_LIGHT = {
    # Brand Accents — PlayStation Blue softened for Apple-like clarity
    "ps_blue": "#0052B4",          # Clean vibrant PlayStation/Apple blue
    "ps_blue_hover": "#004296",    # Refined hover state
    "ps_blue_active": "#003377",   # Pressed state
    "ps_blue_tint": "#EDF4FF",     # Airy soft blue tint
    "ps_blue_tint_hover": "#DCEBFF",
    "ps_blue_tint_pressed": "#C7E0FF",
    "ps_blue_border": "#BFDBFE",
    "spec_badge_border": "#D7E7FF",
    "blue_pastel": "#EAF2FA",      # Soft icy secondary surface
    "blue_pastel_hover": "#DCEAF8",# Gentle hover tint
    "blue_dark": "#1D3557",        # Deep slate navy for section headers

    # Surfaces & Backgrounds (macOS System Grouped Light)
    "bg_window": "#F5F5F7",        # Signature Apple light neutral canvas
    "bg_sidebar": "#FBFBFD",       # Clean airy sidebar surface
    "bg_card": "#FFFFFF",          # Pure white elevated cards
    "bg_card_subtle": "#FAFAFC",   # Subtle grouped inner block
    "bg_card_hover": "#FFFFFF",    # Elevated card hover surface
    "bg_input_focus": "#FFFFFF",   # Focused input fill
    "bg_popup": "#FFFFFF",         # Dropdown popup background
    "bg_sidebar_btn": "rgba(255, 255, 255, 0.80)",
    "bg_sidebar_btn_hover": "rgba(240, 244, 252, 0.92)",
    "border_subtle": "#E6E6EB",    # Ultra-clean 1px hairline borders
    "border_active": "#0052B4",    # Active focus border
    "input_bg": "#F5F5F7",         # Soft grouped control fill
    "input_border": "#D2D2D7",     # Apple-style hairline control border
    "btn_sec_hover": "#EAEAF0",
    "btn_sec_pressed": "#DFDFE6",
    "btn_cta_disabled_bg": "#D2D2D7",
    "btn_cta_disabled_fg": "#8E8E93",
    "tab_gray_act": "#FFFFFF",     # Crisp active floating tab surface
    "tab_gray_border": "#D2D2D7",  # Active hairline border
    "tab_gray_hover": "#EFEFF4",   # Soft hover pill
    "slider_groove": "#E5E5EA",
    "slider_handle": "#FFFFFF",
    "scrollbar_handle": "#D1D1D6",
    "scrollbar_hover": "#AEAEB2",
    "tooltip_bg": "#1D1D1F",
    "tooltip_fg": "#FFFFFF",
    "tooltip_border": "#3A3A3C",

    # Message boxes: always set together, so Windows dark mode cannot paint white text on a white window
    "msgbox_bg": "#FFFFFF",
    "msgbox_fg": "#000000",

    # Typography (Apple HIG Neutral Labels)
    "text_main": "#1D1D1F",        # Primary label ink
    "text_muted": "#6E6E73",       # Secondary label neutral gray
    "text_dim": "#8E8E93",         # Tertiary metadata gray
    "text_white": "#FFFFFF",       # Pure white
    "text_nav_sub_active": "#D8E8FF",

    # Status Pills
    "status_ok": "#16A34A",        # Clean Apple-style green
    "status_ok_bg": "#DCFCE7",     # Soft green tint
    "status_ok_border": "#BBF7D0",
    "status_warn": "#D97706",      # Warm amber
    "status_warn_bg": "#FFFBEB",   # Soft amber tint
    "status_warn_border": "#FDE68A",
    "status_err": "#DC2626",       # Clean red
    "status_err_bg": "#FEE2E2",    # Soft red tint
    "status_err_border": "#FECACA",
}

# --- PlayStation Dark Obsidian & Luminous Blue Palette ---
PALETTE_DARK = {
    # Brand Accents — Luminous PlayStation Blue on dark slate
    "ps_blue": "#1A73E8",
    "ps_blue_hover": "#3384EC",
    "ps_blue_active": "#145EC0",
    "ps_blue_tint": "#1A2B47",
    "ps_blue_tint_hover": "#213659",
    "ps_blue_tint_pressed": "#28426C",
    "ps_blue_border": "#2E4F82",
    "spec_badge_border": "#2B4670",
    "blue_pastel": "#1D2A3F",
    "blue_pastel_hover": "#253550",
    "blue_dark": "#8AB8FF",

    # Surfaces & Backgrounds (Obsidian Slate)
    "bg_window": "#12151C",
    "bg_sidebar": "#171B24",
    "bg_card": "#1C212C",
    "bg_card_subtle": "#181D27",
    "bg_card_hover": "#232A38",
    "bg_input_focus": "#222836",
    "bg_popup": "#1C212C",
    "bg_sidebar_btn": "rgba(34, 41, 56, 0.85)",
    "bg_sidebar_btn_hover": "rgba(46, 56, 76, 0.95)",
    "border_subtle": "#262E3E",
    "border_active": "#3B82F6",
    "input_bg": "#151922",
    "input_border": "#343E52",
    "btn_sec_hover": "#262E3E",
    "btn_sec_pressed": "#2E384B",
    "btn_cta_disabled_bg": "#252C3A",
    "btn_cta_disabled_fg": "#656F84",
    "tab_gray_act": "#232A38",
    "tab_gray_border": "#343E52",
    "tab_gray_hover": "#202634",
    "slider_groove": "#2B3345",
    "slider_handle": "#F2F4F8",
    "scrollbar_handle": "#374155",
    "scrollbar_hover": "#4B5872",
    "tooltip_bg": "#232A38",
    "tooltip_fg": "#F2F4F8",
    "tooltip_border": "#3A455C",

    "msgbox_bg": "#1C212C",
    "msgbox_fg": "#F1F5F9",

    # Typography
    "text_main": "#F2F4F8",
    "text_muted": "#9BA3B4",
    "text_dim": "#727B8E",
    "text_white": "#FFFFFF",
    "text_nav_sub_active": "#DCEBFF",

    # Status Pills
    "status_ok": "#4ADE80",
    "status_ok_bg": "#132E21",
    "status_ok_border": "#1F5238",
    "status_warn": "#FBBF24",
    "status_warn_bg": "#332611",
    "status_warn_border": "#59411A",
    "status_err": "#F87171",
    "status_err_bg": "#35171C",
    "status_err_border": "#5C262E",
}

# Active mutable palette dictionary (updated in-place via apply_theme_palette)
PALETTE = dict(PALETTE_LIGHT)
_CURRENT_DARK_MODE = False


def is_dark_mode() -> bool:
    """Returns True when the active UI theme palette is Dark Mode."""
    return bool(_CURRENT_DARK_MODE)


def apply_theme_palette(dark_mode: bool = False) -> bool:
    """Updates the shared PALETTE dictionary in-place for Light or Dark Mode."""
    global _CURRENT_DARK_MODE
    _CURRENT_DARK_MODE = bool(dark_mode)
    PALETTE.clear()
    PALETTE.update(PALETTE_DARK if _CURRENT_DARK_MODE else PALETTE_LIGHT)
    return _CURRENT_DARK_MODE

# Hardware-Tier Tracking Quality Presets (Balanced with Full AI is the default recommended preset)
CALIB_PRESETS = {
    "performance": {
        "id": "performance",
        "title": "Performance",
        "icon": "",
        "tag": "",
        "subtitle": "Fastest Speed • Lower CPU Load",
        "desc": "Best for older laptops or 2-player sessions. Turns on Eco Mode to keep tracking smooth and lightweight.",
        "pose_model": "full",
        "infer_quality_mode": "low",
        "segmentation_mode": "fast",
        "person_lock_enabled": True,
        "smoothing_alpha": 0.75,
        "detection_confidence": 0.50,
        "low_end_mode": True,
        "specs": "Eco Mode • Lite AI • 256p • Fast Silhouette",
    },
    "balanced": {
        "id": "balanced",
        "title": "Balanced",
        "icon": "",
        "tag": "RECOMMENDED",
        "subtitle": "High Accuracy • Smooth Speed",
        "desc": "Best mix of precise move detection and smooth framerate for most PCs.",
        "pose_model": "full",
        "infer_quality_mode": "auto",
        "segmentation_mode": "fast",
        "person_lock_enabled": True,
        "smoothing_alpha": 0.75,
        "detection_confidence": 0.50,
        "specs": "Full AI • Auto Scale • Fast Silhouette",
    },
    "high": {
        "id": "high",
        "title": "High",
        "icon": "",
        "tag": "",
        "subtitle": "Full Detail • Crisp Cutout",
        "desc": "Maximum skeletal detail and refined silhouette cutout for faster desktop PCs.",
        "pose_model": "full",
        "infer_quality_mode": "high",
        "segmentation_mode": "accurate",
        "person_lock_enabled": True,
        "smoothing_alpha": 0.75,
        "detection_confidence": 0.50,
        "specs": "Full AI • 640p • Accurate Cutout",
    },
    "custom": {
        "id": "custom",
        "title": "Custom",
        "icon": "",
        "tag": "",
        "subtitle": "Your Own Settings",
        "desc": "Selected automatically whenever you adjust any tracking option below.",
        "pose_model": None,
        "infer_quality_mode": None,
        "segmentation_mode": None,
        "person_lock_enabled": None,
        "smoothing_alpha": None,
        "detection_confidence": None,
        "specs": "Manual Settings Active",
    },
}


def load_custom_fonts_win32() -> None:
    """Registers bundled TTF fonts in Windows GDI process memory (no admin required)."""
    if os.name != "nt" or not FONTS_DIR.exists():
        return
    try:
        import ctypes
        for ttf_path in sorted(FONTS_DIR.glob("*.ttf")):
            ctypes.windll.gdi32.AddFontResourceExW(str(ttf_path.resolve()), 0x10, 0)
    except Exception:
        pass


def load_custom_fonts_qt() -> dict:
    """Registers bundled TTF fonts in Qt's QFontDatabase and returns resolved family names."""
    load_custom_fonts_win32()
    families = {
        "title": FONT_TITLE,
        "heading": FONT_HEADING,
        "body": FONT_BODY,
    }
    if not FONTS_DIR.exists():
        return families
    try:
        from PySide6.QtGui import QFontDatabase
        loaded = []
        for ttf_path in sorted(FONTS_DIR.glob("*.ttf")):
            fid = QFontDatabase.addApplicationFont(str(ttf_path.resolve()))
            if fid >= 0:
                loaded.extend(QFontDatabase.applicationFontFamilies(fid))
        for fam in loaded:
            low = fam.lower()
            if "kanit" in low:
                families["title"] = fam
            elif "national park" in low:
                families["heading"] = fam
            elif "inter tight" in low:
                families["body"] = fam
    except Exception:
        pass
    return families


def get_font_family() -> str:
    """Returns the primary body font family for the Qt 6 interface."""
    return load_custom_fonts_qt().get("body", FONT_BODY)


def is_festive_holiday_season(today=None) -> bool:
    """
    Returns True during the holiday season (Nov 30 through Jan 2, inclusive)
    using the local system date. Evaluated once during startup so the UI theme
    never changes unexpectedly mid-session.
    """
    import datetime
    d = today if today is not None else datetime.date.today()
    return (d.month == 11 and d.day >= 30) or d.month == 12 or (d.month == 1 and d.day <= 2)


def build_app_palette(dark_mode: bool = None):
    """Creates a unified Qt QPalette matching the active Light or Dark PALETTE."""
    from PySide6 import QtGui
    if dark_mode is not None:
        apply_theme_palette(bool(dark_mode))
    pal = QtGui.QPalette()
    pal.setColor(QtGui.QPalette.ColorRole.Window, QtGui.QColor(PALETTE["bg_window"]))
    pal.setColor(QtGui.QPalette.ColorRole.WindowText, QtGui.QColor(PALETTE["text_main"]))
    pal.setColor(QtGui.QPalette.ColorRole.Base, QtGui.QColor(PALETTE["bg_card"]))
    pal.setColor(QtGui.QPalette.ColorRole.AlternateBase, QtGui.QColor(PALETTE["input_bg"]))
    pal.setColor(QtGui.QPalette.ColorRole.ToolTipBase, QtGui.QColor(PALETTE["tooltip_bg"]))
    pal.setColor(QtGui.QPalette.ColorRole.ToolTipText, QtGui.QColor(PALETTE["tooltip_fg"]))
    pal.setColor(QtGui.QPalette.ColorRole.Text, QtGui.QColor(PALETTE["text_main"]))
    pal.setColor(QtGui.QPalette.ColorRole.Button, QtGui.QColor(PALETTE["bg_card"]))
    pal.setColor(QtGui.QPalette.ColorRole.ButtonText, QtGui.QColor(PALETTE["text_main"]))
    pal.setColor(QtGui.QPalette.ColorRole.BrightText, QtGui.QColor(PALETTE["ps_blue"]))
    pal.setColor(QtGui.QPalette.ColorRole.Highlight, QtGui.QColor(PALETTE["ps_blue"]))
    pal.setColor(QtGui.QPalette.ColorRole.HighlightedText, QtGui.QColor("#FFFFFF"))
    pal.setColor(QtGui.QPalette.ColorGroup.Disabled, QtGui.QPalette.ColorRole.Text, QtGui.QColor(PALETTE["text_dim"]))
    pal.setColor(QtGui.QPalette.ColorGroup.Disabled, QtGui.QPalette.ColorRole.ButtonText, QtGui.QColor(PALETTE["text_dim"]))
    pal.setColor(QtGui.QPalette.ColorGroup.Disabled, QtGui.QPalette.ColorRole.WindowText, QtGui.QColor(PALETTE["text_dim"]))
    return pal


def apply_app_palette(target, dark_mode: bool = None) -> None:
    """Applies the unified Light or Dark QPalette to a QApplication or QWidget."""
    pal = build_app_palette(dark_mode=dark_mode)
    target.setPalette(pal)


def build_light_palette():
    """Backwards-compatible wrapper building a QPalette from the active PALETTE."""
    return build_app_palette(dark_mode=None)


def apply_light_palette(target) -> None:
    """Backwards-compatible wrapper applying the active QPalette."""
    apply_app_palette(target, dark_mode=None)


def apply_windows_titlebar_theme(hwnd: int, dark_mode: bool) -> bool:
    """Applies Windows 10/11 native dark title bar via DwmSetWindowAttribute (safe no-op off-Windows/headless)."""
    if os.name != "nt" or not hwnd:
        return False
    try:
        import ctypes
        val = ctypes.c_int(1 if dark_mode else 0)
        dwmapi = ctypes.windll.dwmapi
        # DWMWA_USE_IMMERSIVE_DARK_MODE = 20 (Win11 / Win10 20H1+), fallback 19 (Win10 1903-1909)
        hr = dwmapi.DwmSetWindowAttribute(ctypes.c_void_p(int(hwnd)), 20, ctypes.byref(val), ctypes.sizeof(val))
        if hr != 0:
            hr = dwmapi.DwmSetWindowAttribute(ctypes.c_void_p(int(hwnd)), 19, ctypes.byref(val), ctypes.sizeof(val))
        return hr == 0
    except Exception:
        return False
