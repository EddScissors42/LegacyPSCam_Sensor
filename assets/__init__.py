"""
Legacy PSCam Sensor - Assets and Visual Media Package.
"""
import sys
from pathlib import Path

if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
    ROOT_DIR = Path(sys._MEIPASS)
    ASSETS_DIR = ROOT_DIR / "assets"
    MODELS_DIR = ROOT_DIR / "models"
else:
    ASSETS_DIR = Path(__file__).resolve().parent
    MODELS_DIR = ASSETS_DIR.parent / "models"

ICONS_DIR = ASSETS_DIR / "icons"
FONTS_DIR = ASSETS_DIR / "fonts"
WEBAPP_DIR = ASSETS_DIR / "webapp"
SFX_DIR = ASSETS_DIR / "sfx"

WEBAPP_MOBILE_HTML_PATH = WEBAPP_DIR / "mobile_webapp.html"
WEBAPP_PHONE_CONTROLLER_HTML_PATH = WEBAPP_DIR / "phone_controller.html"
WEBAPP_PHONE_WEBAPP_HTML_PATH = WEBAPP_DIR / "phone_webapp.html"
WEBAPP_EXPIRED_HTML_PATH = WEBAPP_DIR / "expired_session.html"
SFX_GOLD_MOVE_PATH = SFX_DIR / "gold_move.mp3"

ICON_APP_ICO_PATH = ICONS_DIR / "app_icon.ico" if (ICONS_DIR / "app_icon.ico").exists() else None
SPLASH_IMAGE_PATH = ICONS_DIR / "splash.png" if (ICONS_DIR / "splash.png").exists() else None
ICON_PSCAMERA_PATH = ICONS_DIR / "device_pscamera.png"
ICON_SETTINGS_PATH = ICONS_DIR / "tab_settings.svg"
ICON_TRACKING_PATH = ICONS_DIR / "tab_tracking.svg"
ICON_SLIDERS_PATH = ICON_TRACKING_PATH  # Compatibility alias
ICON_MODE_PERFORMANCE_PATH = ICONS_DIR / "mode_performance.svg"
ICON_MODE_BALANCED_PATH = ICONS_DIR / "mode_balanced.svg"
ICON_MODE_HIGH_PATH = ICONS_DIR / "mode_high.svg"
ICON_MODE_CUSTOM_PATH = ICONS_DIR / "mode_custom.svg"
ICON_MODE_COMPETITIVE_PATH = ICON_MODE_PERFORMANCE_PATH  # Legacy compatibility alias
ICON_LAB_PATH = ICONS_DIR / "tab_experimental.svg"
ICON_WEBCAM_PATH = ICONS_DIR / "device_webcam.svg"
ICON_ARROW_DOWN_PATH = ICONS_DIR / "ui_arrow_down.png" if (ICONS_DIR / "ui_arrow_down.png").exists() else ICONS_DIR / "ui_arrow_down.svg"
ICON_DUALSHOCK4_PATH = ICONS_DIR / "device_dualshock4.png"
ICON_DS4_GRIP_GUIDE_PATH = ICONS_DIR / "guide_ds4_grip.png"
ICON_CONTROLLER_PATH = ICONS_DIR / "tab_controller.svg"
ICON_PHONE_PATH = ICONS_DIR / "device_phone.svg"
ICON_PHONE_CONTROLLER_PATH = ICONS_DIR / "device_phone_controller.svg"
ICON_RELOAD_PATH = ICONS_DIR / "ui_reload.svg"
ICON_INFO_PATH = ICONS_DIR / "ui_information.png"
ICON_DOTS_PATH = ICONS_DIR / "dots.png"
ICON_USB_PATH = ICONS_DIR / "usb.png"

MODEL_POSE_FULL_PATH = MODELS_DIR / "pose_landmarker_full.task"
MODEL_POSE_PATHS = {
    "full": MODEL_POSE_FULL_PATH,
}
MODEL_POSE_PATH = MODEL_POSE_FULL_PATH

__all__ = [
    "ASSETS_DIR",
    "ICONS_DIR",
    "FONTS_DIR",
    "WEBAPP_DIR",
    "SFX_DIR",
    "WEBAPP_MOBILE_HTML_PATH",
    "WEBAPP_PHONE_CONTROLLER_HTML_PATH",
    "WEBAPP_PHONE_WEBAPP_HTML_PATH",
    "WEBAPP_EXPIRED_HTML_PATH",
    "SFX_GOLD_MOVE_PATH",
    "ICON_APP_ICO_PATH",
    "SPLASH_IMAGE_PATH",
    "ICON_PSCAMERA_PATH",
    "ICON_SETTINGS_PATH",
    "ICON_TRACKING_PATH",
    "ICON_SLIDERS_PATH",
    "ICON_MODE_PERFORMANCE_PATH",
    "ICON_MODE_BALANCED_PATH",
    "ICON_MODE_HIGH_PATH",
    "ICON_MODE_CUSTOM_PATH",
    "ICON_MODE_COMPETITIVE_PATH",
    "ICON_LAB_PATH",
    "ICON_WEBCAM_PATH",
    "ICON_ARROW_DOWN_PATH",
    "ICON_DUALSHOCK4_PATH",
    "ICON_DS4_GRIP_GUIDE_PATH",
    "ICON_CONTROLLER_PATH",
    "ICON_PHONE_PATH",
    "ICON_PHONE_CONTROLLER_PATH",
    "ICON_RELOAD_PATH",
    "ICON_INFO_PATH",
    "ICON_DOTS_PATH",
    "ICON_USB_PATH",
    "MODELS_DIR",
    "MODEL_POSE_PATH",
    "MODEL_POSE_FULL_PATH",
    "MODEL_POSE_PATHS",
]
