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
PALETTE = {
    # Brand Accents — PlayStation Blue softened for Apple-like clarity
    "ps_blue": "#0052B4",          # Clean vibrant PlayStation/Apple blue
    "ps_blue_hover": "#004296",    # Refined hover state
    "ps_blue_active": "#003377",   # Pressed state
    "ps_blue_tint": "#EDF4FF",     # Airy soft blue tint
    "blue_pastel": "#EAF2FA",      # Soft icy secondary surface
    "blue_pastel_hover": "#DCEAF8",# Gentle hover tint
    "blue_dark": "#1D3557",        # Deep slate navy for section headers

    # Surfaces & Backgrounds (macOS System Grouped Light)
    "bg_window": "#F5F5F7",        # Signature Apple light neutral canvas
    "bg_sidebar": "#FBFBFD",       # Clean airy sidebar surface
    "bg_card": "#FFFFFF",          # Pure white elevated cards
    "border_subtle": "#E6E6EB",    # Ultra-clean 1px hairline borders
    "border_active": "#0052B4",    # Active focus border
    "input_bg": "#F5F5F7",         # Soft grouped control fill
    "input_border": "#D2D2D7",     # Apple-style hairline control border
    "tab_gray_act": "#FFFFFF",     # Crisp active floating tab surface
    "tab_gray_border": "#D2D2D7",  # Active hairline border
    "tab_gray_hover": "#EFEFF4",   # Soft hover pill

    # Typography (Apple HIG Neutral Labels)
    "text_main": "#1D1D1F",        # Primary label ink
    "text_muted": "#6E6E73",       # Secondary label neutral gray
    "text_dim": "#8E8E93",         # Tertiary metadata gray
    "text_white": "#FFFFFF",       # Pure white

    # Status Pills
    "status_ok": "#16A34A",        # Clean Apple-style green
    "status_ok_bg": "#DCFCE7",     # Soft green tint
    "status_warn": "#D97706",      # Warm amber
    "status_warn_bg": "#FFFBEB",   # Soft amber tint
    "status_err": "#DC2626",       # Clean red
    "status_err_bg": "#FEE2E2",    # Soft red tint
}

# Hardware-Tier Tracking Quality Presets (Balanced with Full AI is the default recommended preset)
CALIB_PRESETS = {
    "performance": {
        "id": "performance",
        "title": "Performance",
        "icon": "",
        "tag": "LIGHTWEIGHT",
        "subtitle": "Fastest Speed • Lower CPU Load",
        "desc": "Best for older laptops or 2-player sessions. Keeps tracking smooth and lightweight.",
        "pose_model": "lite",
        "infer_quality_mode": "low",
        "segmentation_mode": "fast",
        "person_lock_enabled": True,
        "smoothing_alpha": 0.75,
        "detection_confidence": 0.50,
        "specs": "Fast Model • 320p • Fast Silhouette",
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
        "specs": "Detailed Model • Auto Scale • Fast Silhouette",
    },
    "high": {
        "id": "high",
        "title": "High",
        "icon": "",
        "tag": "MAX DETAIL",
        "subtitle": "Full Detail • Crisp Cutout",
        "desc": "Maximum skeletal detail and refined silhouette cutout for faster desktop PCs.",
        "pose_model": "full",
        "infer_quality_mode": "high",
        "segmentation_mode": "accurate",
        "person_lock_enabled": True,
        "smoothing_alpha": 0.75,
        "detection_confidence": 0.50,
        "specs": "Detailed Model • 640p • Accurate Cutout",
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


def build_light_palette():
    """Creates the unified Crisp-White & PlayStation Blue QPalette from PALETTE."""
    from PySide6 import QtGui
    pal = QtGui.QPalette()
    pal.setColor(QtGui.QPalette.ColorRole.Window, QtGui.QColor(PALETTE["bg_window"]))
    pal.setColor(QtGui.QPalette.ColorRole.WindowText, QtGui.QColor(PALETTE["text_main"]))
    pal.setColor(QtGui.QPalette.ColorRole.Base, QtGui.QColor(PALETTE["bg_card"]))
    pal.setColor(QtGui.QPalette.ColorRole.AlternateBase, QtGui.QColor(PALETTE["input_bg"]))
    pal.setColor(QtGui.QPalette.ColorRole.ToolTipBase, QtGui.QColor(PALETTE["text_main"]))
    pal.setColor(QtGui.QPalette.ColorRole.ToolTipText, QtGui.QColor("#FFFFFF"))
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


def apply_light_palette(target) -> None:
    """Applies the unified light palette to a QApplication or QWidget."""
    pal = build_light_palette()
    target.setPalette(pal)
