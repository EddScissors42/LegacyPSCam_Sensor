"""
Legacy PSCam Sensor - User Interface Package.
Provides the modern PlayStation-themed Qt 6 interface (PySide6).
"""
import importlib
import importlib.util
import os
import sys
import threading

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
# Everything below loads on first use (PEP 562): `launch_app` opens the loading window before the menu, cv2 and
# the sensor layer are imported.
_LAZY_ICONS = {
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
}
_LAZY_QT = {
    "LegacySensorQtGUI": ("gui_qt", "LegacySensorQtGUI"),
    "LegacySensorGUI": ("gui_qt", "LegacySensorQtGUI"),    # default GUI class alias
    "UIPagesMixin": ("pages", "UIPagesMixin"),
    "ExperimentalPage": ("pages", "ExperimentalPage"),
    "SettingsPage": ("pages", "SettingsPage"),
    "pil_to_qpixmap": ("widgets", "pil_to_qpixmap"),
    "SlidingStackedWidget": ("widgets", "SlidingStackedWidget"),
    "DeviceNavCard": ("widgets", "DeviceNavCard"),
    "CalibPresetCard": ("widgets", "CalibPresetCard"),
}


def __getattr__(name: str):
    if name in _LAZY_ICONS:
        value = getattr(importlib.import_module(".icons", __name__), name)
    elif name == "HAS_QT":
        try:
            importlib.import_module(".gui_qt", __name__)
            value = True
        except ImportError:
            value = False
    elif name in _LAZY_QT:
        module, attr = _LAZY_QT[name]
        try:
            value = getattr(importlib.import_module(f".{module}", __name__), attr)
        except ImportError:
            value = None    # PySide6 is not installed
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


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


def _background_mode_enabled() -> bool:
    try:
        from sensor.config_manager import ConfigManager
        return bool(ConfigManager().config.get("background_mode_enabled", False))
    except Exception:
        return False


def _close_boot_splash() -> None:
    """Dismisses the PyInstaller boot splash (one-file .exe only) once the app shows something of its own."""
    try:
        if "_PYI_SPLASH_IPC" not in os.environ:
            return    # no boot splash in this build, or already dismissed
        from ui.loading_window import hide_boot_splash
        from version import WINDOW_TITLE
        hide_boot_splash(WINDOW_TITLE)
        import pyi_splash  # type: ignore[import-not-found]
        if pyi_splash.is_alive():
            pyi_splash.close()
    except Exception:
        pass


def _load_engine(app) -> None:
    """
    Imports cv2 and the sensor layer on a helper thread while the loading window keeps answering: it can be moved
    or closed, and Windows does not mark it "Not responding" on a slow PC. A failed import shows up again, with
    its error, when the menu imports the same module.
    """
    def _work():
        try:
            from sensor.session_logger import get_session_logger
            get_session_logger().log_system_environment()    # CPU, GPU and library versions (~1 s)
        except Exception:
            pass
        for module in ("sensor.camera_manager", "sensor.kinect_emulator", "sensor.tracking_session"):
            try:
                importlib.import_module(module)
            except Exception:
                pass

    worker = threading.Thread(target=_work, name="EngineLoader", daemon=True)
    worker.start()
    while worker.is_alive():
        app.processEvents()
        worker.join(0.01)


def launch_app(cli_overrides=None) -> int:
    """
    Launches the primary graphical interface using PySide6 (Qt 6).
    """
    if importlib.util.find_spec("PySide6") is None:
        print("[ERROR] PySide6 is not installed. Please install requirements: pip install -r requirements.txt")
        return 1

    # Bind explicit Windows AppUserModelID before QApplication so the taskbar uses our custom icon & identity
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("LegacyPSCam")
        except Exception:
            pass

    background_mode = _background_mode_enabled()
    if background_mode:
        # With the webcam: take it before anything else loads, so Legacy Lab cannot get it first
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

    # Background Mode: the tray icon appears right away, before the (hidden) window is built.
    # Otherwise the loading window does, and the menu fades in over it once it is ready.
    early_tray = _show_early_tray(app) if background_mode else None
    loading = None
    if early_tray is None:
        from ui.loading_window import LoadingWindow
        from version import WINDOW_TITLE
        loading = LoadingWindow(WINDOW_TITLE)
        loading.open()
        _close_boot_splash()

    _load_engine(app)
    if loading is not None and loading.cancelled:
        return 0    # closed while loading: leave before the menu, the game link and the camera search start
    from ui.gui_qt import LegacySensorQtGUI
    app.processEvents()
    if loading is not None and loading.cancelled:
        return 0
    window = LegacySensorQtGUI(cli_overrides=cli_overrides, early_tray=early_tray)
    app.processEvents()
    if loading is not None and loading.cancelled:
        # Closed while the menu was being built: quit, also with Background Mode on
        window._quit_requested = True
        window.close()
        return 0
    if getattr(window, "starts_hidden", False):
        if loading is not None:
            loading.dismiss()
    elif loading is not None:
        loading.reveal(window)
    else:
        window.show()
    _close_boot_splash()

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
