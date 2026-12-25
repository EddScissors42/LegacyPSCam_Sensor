"""
Legacy PSCam Sensor - User Interface Package.
Provides the modern PlayStation-themed Qt 6 interface (PySide6).
"""
import sys

from .theme import (
    PALETTE,
    PALETTE_LIGHT,
    PALETTE_DARK,
    CALIB_PRESETS,
    FONT_TITLE,
    FONT_HEADING,
    FONT_BODY,
    is_dark_mode,
    apply_theme_palette,
    get_font_family,
    load_custom_fonts_qt,
    load_custom_fonts_win32,
)
from .icons import (
    make_pill_image,
    load_pscam_file_icon,
    generate_icons,
    generate_icons_pil,
    generate_ds4_icons_pil,
    generate_tab_icons,
    generate_tab_icons_pil,
    generate_controller_tab_icon_pil,
    generate_mode_icons,
    generate_mode_icons_pil,
    generate_status_icons,
    generate_status_icons_pil,
)

# PySide6 modern Qt 6 GUI
try:
    from .gui_qt import LegacySensorQtGUI
    from .pages import UIPagesMixin, ExperimentalPage, SettingsPage
    from .widgets import (
        pil_to_qpixmap,
        SlidingStackedWidget,
        DeviceNavCard,
        CalibPresetCard,
    )
    HAS_QT = True
except ImportError:
    HAS_QT = False
    LegacySensorQtGUI = None
    UIPagesMixin = None
    ExperimentalPage = None
    SettingsPage = None
    pil_to_qpixmap = None
    SlidingStackedWidget = None
    DeviceNavCard = None
    CalibPresetCard = None

# Default GUI class alias
LegacySensorGUI = LegacySensorQtGUI


def _show_early_tray(app):
    """Shows the Background Mode tray icon as "Starting..." while the window is still being built.

    Building every page takes a few seconds on a slow PC; with Background Mode the window stays hidden,
    so without this nothing would show that the app opened. The window adopts this icon once it is ready.
    """
    try:
        from sensor.config_manager import ConfigManager
        if not bool(ConfigManager().config.get("background_mode_enabled", False)):
            return None
        from ui.tray import BackgroundTray
        if not BackgroundTray.is_available():
            return None
        tray = BackgroundTray(app.windowIcon(), None)
        tray.set_starting(True)
        tray.show()
        app.processEvents()
        return tray
    except Exception:
        return None


def launch_app(cli_overrides=None) -> int:
    """
    Launches the primary graphical interface using PySide6 (Qt 6).
    """
    if not HAS_QT:
        print("[ERROR] PySide6 is not installed. Please install requirements: pip install -r requirements.txt")
        return 1

    # Bind explicit Windows AppUserModelID before QApplication so the taskbar uses our custom icon & identity
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("LegacyPSCam")
        except Exception:
            pass

    # Background Mode with the webcam: take it before anything else loads, so Legacy Lab cannot get it first
    try:
        from sensor.config_manager import ConfigManager
        from ui.controllers.camera_controller import start_early_webcam_hold
        start_early_webcam_hold(ConfigManager().config)
    except Exception:
        pass

    from PySide6.QtWidgets import QApplication
    from PySide6 import QtGui
    from assets import ICON_APP_ICO_PATH, ICON_PSCAMERA_PATH
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("LegacyPSCam")
    app.setApplicationDisplayName("LegacyPSCam")
    app_icon_path = ICON_APP_ICO_PATH if (ICON_APP_ICO_PATH and ICON_APP_ICO_PATH.exists()) else ICON_PSCAMERA_PATH
    if app_icon_path and app_icon_path.exists():
        app.setWindowIcon(QtGui.QIcon(str(app_icon_path)))

    # Force a crisp-white & PlayStation light palette so OS dark mode never bleeds black into popup menus/comboboxes
    from ui.theme import apply_light_palette
    apply_light_palette(app)

    # Background Mode: the tray icon appears right away, before the (hidden) window is built
    early_tray = _show_early_tray(app)
    window = LegacySensorQtGUI(cli_overrides=cli_overrides, early_tray=early_tray)
    if not getattr(window, "starts_hidden", False):
        window.show()
    # Dismiss PyInstaller native boot splash screen as soon as the window (or the tray icon) is up
    try:
        import os as _os

        if "_PYI_SPLASH_IPC" not in _os.environ:
            raise ImportError("no boot splash in this build")  # macOS builds have none
        import pyi_splash  # type: ignore[import-not-found]
        if pyi_splash.is_alive():
            pyi_splash.close()
    except Exception:
        pass

    return app.exec()


__all__ = [
    "LegacySensorGUI",
    "LegacySensorQtGUI",
    "UIPagesMixin",
    "ExperimentalPage",
    "SettingsPage",
    "pil_to_qpixmap",
    "SlidingStackedWidget",
    "DeviceNavCard",
    "CalibPresetCard",
    "HAS_QT",
    "launch_app",
    "PALETTE",
    "PALETTE_LIGHT",
    "PALETTE_DARK",
    "is_dark_mode",
    "apply_theme_palette",
    "CALIB_PRESETS",
    "FONT_TITLE",
    "FONT_HEADING",
    "FONT_BODY",
    "get_font_family",
    "load_custom_fonts_qt",
    "load_custom_fonts_win32",
    "make_pill_image",
    "load_pscam_file_icon",
    "generate_icons",
    "generate_icons_pil",
    "generate_ds4_icons_pil",
    "generate_tab_icons",
    "generate_tab_icons_pil",
    "generate_controller_tab_icon_pil",
    "generate_mode_icons",
    "generate_mode_icons_pil",
    "generate_status_icons",
    "generate_status_icons_pil",
]
