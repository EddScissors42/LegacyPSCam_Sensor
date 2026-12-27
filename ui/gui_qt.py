"""
Modern PlayStation-Themed Qt 6 User Interface for Legacy PSCam Sensor.
Features:
- Crisp White & PlayStation Blue (#0052B4) aesthetic.
- Custom Typography:
  * 'Kanit' for the brand title ("Legacy PSCam Sensor")
  * 'National Park' for headings, navigation tabs, card titles, and interactive controls
  * 'Inter Tight' for body text, status diagnostics, descriptions, and metadata
- High-resolution supersampled Pillow icons converted directly to QPixmap.
- Modular architecture: window shell and lifecycle live here, page trees live in
  `ui/pages/`, stylesheets in `ui/styles.py`, event/readout handlers in `ui/mixins/`,
  and hardware/session coordination in `ui/controllers/`.
"""
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# Python 3.15 lazy-import normalization for concurrent.futures
try:
    import concurrent.futures
    import concurrent.futures.thread
    import concurrent.futures.process
    concurrent.futures.ThreadPoolExecutor = concurrent.futures.thread.ThreadPoolExecutor
    concurrent.futures.ProcessPoolExecutor = concurrent.futures.process.ProcessPoolExecutor
except Exception:
    pass

from PySide6.QtCore import Qt, QTimer, QSize, QPointF, QUrl, Signal, Slot
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QComboBox, QFrame, QMessageBox
)
from PySide6.QtGui import QPixmap, QIcon, QPainter, QPainterPath, QPen, QColor, QDesktopServices

from ui.theme import (
    PALETTE, CALIB_PRESETS,
    FONT_TITLE, FONT_HEADING, FONT_BODY,
    load_custom_fonts_qt,
    is_festive_holiday_season,
    is_dark_mode,
    apply_theme_palette,
    build_app_palette,
    apply_windows_titlebar_theme,
)
from ui.widgets import (
    pil_to_qpixmap,
    SlidingStackedWidget,
    DeviceNavCard,
    WeatherBalloonCard,
    SettingBlock,
)
from ui.pages import UIPagesMixin, SettingsPage
from ui.play_space_wizard import PlaySpaceWizardPage
from ui.styles import build_main_stylesheet
from ui.mixins import (
    UIDeviceReadoutMixin,
    UICameraHandlersMixin,
    UIPhoneHandlersMixin,
    UIPhoneCtrlHandlersMixin,
    UIDS4HandlersMixin,
    UITrackingHandlersMixin,
)
from ui.icons import (
    generate_icons_pil,
    generate_ds4_icons_pil,
    generate_phone_cam_icons_pil,
    generate_phone_ctrl_icons_pil,
    generate_tab_icons_pil,
    generate_controller_tab_icon_pil,
    generate_phone_tab_icon_pil,
    generate_calibration_tab_icon_pil,
    generate_mode_icons_pil,
    generate_status_icons_pil,
    generate_reload_icon_pil,
    generate_kofi_icon_pil,
    generate_weather_icons_pil,
    generate_shenanigans_tab_icon_pil,
    tint_rgba_image_pil,
    get_dropdown_arrow_url,
)

KOFI_URL = "https://ko-fi.com/edd42"
from assets import (
    ICON_APP_ICO_PATH,
    ICON_PSCAMERA_PATH,
    ICON_ARROW_DOWN_PATH,
    ICON_INFO_PATH,
    ICON_DOTS_PATH,
)
from version import WINDOW_TITLE, VERSION_STRING
from sensor.config_manager import ConfigManager
from sensor.kinect_shared_memory import get_kinect_bridge
from .controllers import SensorAppController


class FestiveSidebarFrame(QFrame):
    """Sidebar container with a subtle, low-opacity holiday backdrop."""

    @staticmethod
    def _draw_snowflake(painter: QPainter, cx: float, cy: float, radius: float, color: QColor) -> None:
        pen = QPen(color, 1.15, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for i in range(6):
            angle = math.radians(i * 60.0 - 90.0)
            cos_a = math.cos(angle)
            sin_a = math.sin(angle)
            ex = cx + cos_a * radius
            ey = cy + sin_a * radius
            painter.drawLine(QPointF(cx, cy), QPointF(ex, ey))
            if radius >= 7.0:
                bx = cx + cos_a * (radius * 0.58)
                by = cy + sin_a * (radius * 0.58)
                twig = radius * 0.30
                for delta in (-40.0, 40.0):
                    a2 = angle + math.radians(delta)
                    painter.drawLine(
                        QPointF(bx, by),
                        QPointF(bx + math.cos(a2) * twig, by + math.sin(a2) * twig),
                    )

    @staticmethod
    def _draw_gift_box(
        painter: QPainter,
        x: float,
        y: float,
        width: float,
        height: float,
        fill: QColor,
        stroke: QColor,
    ) -> None:
        """Draws a minimalist gift box with cross ribbon and small bow."""
        pen = QPen(stroke, 1.1, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(fill)

        # Box body
        body = QPainterPath()
        body.addRoundedRect(x, y, width, height, 2.5, 2.5)
        painter.drawPath(body)

        # Vertical & horizontal ribbons
        mid_x = x + width * 0.5
        mid_y = y + height * 0.45
        painter.drawLine(QPointF(mid_x, y), QPointF(mid_x, y + height))
        painter.drawLine(QPointF(x, mid_y), QPointF(x + width, mid_y))

        # Minimalist twin-loop bow on top
        bow_w = width * 0.28
        bow_h = max(3.5, height * 0.24)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        left_loop = QPainterPath()
        left_loop.moveTo(mid_x, y)
        left_loop.cubicTo(mid_x - bow_w, y - bow_h * 1.4, mid_x - bow_w * 1.3, y + 1.0, mid_x, y)
        painter.drawPath(left_loop)

        right_loop = QPainterPath()
        right_loop.moveTo(mid_x, y)
        right_loop.cubicTo(mid_x + bow_w, y - bow_h * 1.4, mid_x + bow_w * 1.3, y + 1.0, mid_x, y)
        painter.drawPath(right_loop)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        w = float(self.width())
        h = float(self.height())
        if w < 120 or h < 200:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # Minimalist 3-tier Christmas tree silhouette in the bottom-right backdrop
        tx = w - 58.0
        base_y = h - 18.0
        tree_fill = QColor(142, 142, 147, 26)
        tree_stroke = QColor(142, 142, 147, 44)

        tree_path = QPainterPath()
        # Top tier
        tree_path.moveTo(tx, base_y - 108.0)
        tree_path.lineTo(tx + 20.0, base_y - 76.0)
        tree_path.lineTo(tx + 10.0, base_y - 76.0)
        # Middle tier
        tree_path.lineTo(tx + 30.0, base_y - 44.0)
        tree_path.lineTo(tx + 17.0, base_y - 44.0)
        # Bottom tier
        tree_path.lineTo(tx + 40.0, base_y - 12.0)
        tree_path.lineTo(tx - 40.0, base_y - 12.0)
        tree_path.lineTo(tx - 17.0, base_y - 44.0)
        tree_path.lineTo(tx - 30.0, base_y - 44.0)
        tree_path.lineTo(tx - 10.0, base_y - 76.0)
        tree_path.lineTo(tx - 20.0, base_y - 76.0)
        tree_path.closeSubpath()

        painter.setPen(QPen(tree_stroke, 1.1, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.setBrush(tree_fill)
        painter.drawPath(tree_path)

        # Trunk
        trunk_path = QPainterPath()
        trunk_path.addRoundedRect(tx - 6.0, base_y - 12.0, 12.0, 12.0, 2.0, 2.0)
        painter.drawPath(trunk_path)

        # Small 4-point star above the treetop
        sx, sy = tx, base_y - 117.0
        star = QPainterPath()
        star.moveTo(sx, sy - 6.0)
        star.lineTo(sx + 2.0, sy - 2.0)
        star.lineTo(sx + 6.0, sy)
        star.lineTo(sx + 2.0, sy + 2.0)
        star.lineTo(sx, sy + 6.0)
        star.lineTo(sx - 2.0, sy + 2.0)
        star.lineTo(sx - 6.0, sy)
        star.lineTo(sx - 2.0, sy - 2.0)
        star.closeSubpath()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(142, 142, 147, 54))
        painter.drawPath(star)

        # Small gifts tucked on the left side of the tree base
        self._draw_gift_box(painter, tx - 64.0, base_y - 19.0, 20.0, 19.0, tree_fill, tree_stroke)
        self._draw_gift_box(painter, tx - 86.0, base_y - 13.0, 16.0, 13.0, tree_fill, tree_stroke)

        # Subtle geometric snowflakes: 2 near the brand title + cluster around the tree
        flakes = (
            (w - 22.0, 22.0, 8.0, 42),
            (w - 46.0, 48.0, 5.5, 36),
            (w - 116.0, h - 104.0, 10.0, 46),
            (w - 24.0, h - 134.0, 8.0, 42),
            (w - 142.0, h - 56.0, 7.5, 38),
            (w - 92.0, h - 140.0, 5.5, 36),
            (w - 18.0, h - 72.0, 5.5, 38),
        )
        for fx, fy, rad, alpha in flakes:
            self._draw_snowflake(painter, fx, fy, rad, QColor(142, 142, 147, alpha))

        painter.end()


class LegacySensorQtGUI(
    QMainWindow,
    UIPagesMixin,
    UIDeviceReadoutMixin,
    UICameraHandlersMixin,
    UIPhoneHandlersMixin,
    UIPhoneCtrlHandlersMixin,
    UIDS4HandlersMixin,
    UITrackingHandlersMixin,
):
    """Modern Crisp-White & PlayStation Blue primary window in Qt 6."""
    cameras_refreshed_signal = Signal(list)
    model_download_signal = Signal(str, int, str)
    phone_firewall_signal = Signal(bool, str)
    phone_server_ready_signal = Signal(bool)
    pre_tracking_validated_signal = Signal(bool, str, str, str)
    gpu_status_signal = Signal(str, str)
    ps4_driver_progress_signal = Signal(int, str)
    ps4_driver_info_signal = Signal(dict)
    ps4_driver_manage_done_signal = Signal(str, bool, str)
    ps4_driver_install_done_signal = Signal(object)
    manual_update_check_signal = Signal(object)
    weather_updated_signal = Signal(object)
    game_status_signal = Signal(bool, str, int)
    activate_instance_signal = Signal()

    def __init__(
        self,
        parent=None,
        *args,
        auto_discover: bool = True,
        controller: Optional[SensorAppController] = None,
        cli_overrides: Optional[dict] = None,
        early_tray: Any = None,
        **kwargs,
    ):
        if parent is not None and not isinstance(parent, QWidget):
            parent = None
        super().__init__(parent)
        self.setWindowTitle(WINDOW_TITLE)
        self.resize(960, 640)
        self.setMinimumSize(920, 540)
        win_icon = ICON_APP_ICO_PATH if (ICON_APP_ICO_PATH and ICON_APP_ICO_PATH.exists()) else ICON_PSCAMERA_PATH
        if win_icon and win_icon.exists():
            self.setWindowIcon(QIcon(str(win_icon)))

        # Register bundled custom fonts (Kanit, National Park, Inter Tight)
        loaded_fonts = load_custom_fonts_qt()
        self.font_title = loaded_fonts.get("title", FONT_TITLE)
        self.font_heading = loaded_fonts.get("heading", FONT_HEADING)
        self.font_body = loaded_fonts.get("body", FONT_BODY)

        # Configuration and decoupled application controller facade
        self.cfg_mgr = ConfigManager()
        self.cfg = self.cfg_mgr.config
        if cli_overrides:
            self.cfg_mgr.apply_cli_overrides(cli_overrides)
        # Stereo Vision is always enabled by default on PlayStation 4 Camera
        if str(self.cfg.get("stereo_mode", "")).strip().lower() in ("", "disabled", "false", "0"):
            self.cfg["stereo_mode"] = "sparse_metric"
        self.controller = controller or SensorAppController(self.cfg_mgr, parent=self)

        # Initialize shared memory bridges immediately on startup so Just Dance connects seamlessly
        self.bridge = get_kinect_bridge()
        self.controller.session.start_kinect_emulator()
        self.kinect_emulator = self.controller.session.kinect_emulator
        try:
            # Background Mode wakes on these: the emulator hooks Just Dance when it opens, releases it when it closes
            self.kinect_emulator.register_status_callback(self._emit_game_status)
        except Exception:
            pass

        self._current_pscam_state = "DISCONNECTED"
        self.active_tab = "video"
        raw_preset = str(self.cfg.get("tracking_preset", "balanced")).strip().lower()
        self.cfg["pose_model"] = "full"
        # Clean migration from legacy presets ('stable'/'competitive' -> 'balanced')
        if raw_preset in ("stable", "competitive"):
            raw_preset = "balanced"
            self.cfg["tracking_preset"] = "balanced"
        elif raw_preset not in CALIB_PRESETS:
            raw_preset = "balanced"
            self.cfg["tracking_preset"] = "balanced"
        self.current_calib_preset = raw_preset
        if self.current_calib_preset in ("performance", "balanced", "high"):
            p = CALIB_PRESETS[self.current_calib_preset]
            self.cfg["pose_model"] = "full"
            self.cfg["infer_quality_mode"] = p.get("infer_quality_mode", "auto")
            self.cfg["segmentation_mode"] = p.get("segmentation_mode", "accurate")
            self.cfg["infer_max_w"] = 320 if self.cfg["infer_quality_mode"] == "low" else 640
            if p.get("low_end_mode"):
                self.cfg["low_end_mode"] = True
        self.is_adv_calib_open = False
        self._is_closing = False
        self._is_preparing_tracking = False
        # Background Mode: live in the system tray, wake tracking (no preview window) when Just Dance opens
        self._background_mode = False
        self._tray = None
        self._early_tray = early_tray  # shown by launch_app while this window was being built
        self._tray_hint_shown = False
        self._quit_requested = False
        self._bg_session = False       # the running session was started by a wake (or the tray menu)
        self._bg_wake_pending = False
        self._bg_wake_deadline = 0.0
        self._bg_last_nudge = 0.0
        self._bg_poll_armed = False
        self._pending_headless = False
        self._is_festive_season = is_festive_holiday_season()
        self._is_fetching_weather = False
        self._last_weather_fetch_ts = 0.0
        self.calib_cards = {}
        self._reload_buttons = []

        # Apply persisted Light/Dark theme palette BEFORE loading icons or building widgets (prevents flash)
        apply_theme_palette(bool(self.cfg.get("dark_mode", False)))
        if bool(self.cfg.get("show_local_weather", False)):
            self.setMinimumSize(920, 610)

        self._load_pixmaps()
        self._setup_palette()
        self._setup_style()
        self._build_ui()
        try:
            apply_windows_titlebar_theme(int(self.winId()), is_dark_mode())
        except Exception:
            pass

        # Connect controller signals to UI presentation slots
        self.controller.cameras_refreshed.connect(self._on_cameras_refreshed)
        self.controller.pscam_state_changed.connect(self._apply_pscam_state)
        self.controller.tracking_finished.connect(self._on_tracking_finished)
        self.controller.update_available.connect(self._on_update_available)
        self.cameras_refreshed_signal.connect(self._on_cameras_refreshed)
        self.model_download_signal.connect(self._on_model_download_progress)
        self.phone_firewall_signal.connect(self._on_phone_firewall_finished)
        self.phone_server_ready_signal.connect(self._on_phone_server_ready)
        self.ps4_driver_progress_signal.connect(self._on_ps4_driver_progress)
        self.ps4_driver_info_signal.connect(self._on_ps4_driver_info_ready)
        self.ps4_driver_manage_done_signal.connect(self._on_ps4_driver_manage_done)
        self.ps4_driver_install_done_signal.connect(self._finish_install_ps4_driver)
        self.manual_update_check_signal.connect(self._on_manual_update_check_done)
        self.weather_updated_signal.connect(self._on_weather_updated)
        self.pre_tracking_validated_signal.connect(self._on_pre_tracking_validated)
        self.game_status_signal.connect(self._on_game_status)
        self.activate_instance_signal.connect(self._show_main_window)
        self.gpu_status_signal.connect(self._on_gpu_status_ready)

        # Initial mode setup (already calls _update_pscam_status for camera modes)
        initial_mode = self.cfg.get("camera_mode", "pscam")
        self._set_mode(initial_mode, animate=False, persist=False)
        if initial_mode in ("ds4", "phone_ctrl"):
            self._update_pscam_status()
        self._update_start_button_state()

        if auto_discover:
            # A second copy that was refused asks this one to come to the front (even from the tray)
            try:
                from sensor.single_instance import start_activation_listener
                start_activation_listener(self._emit_activate_instance)
            except Exception:
                pass
            self._refresh_cameras_async()

            if bool(self.cfg.get("background_mode_enabled", False)):
                self._enable_background_mode(announce=False)
            self._drop_early_tray()

            # Background MediaPipe pre-warming after the GUI window is already painted on screen
            # (a full warm-up run in Background Mode, so a wake costs nothing)
            QTimer.singleShot(350, self, self._prewarm_pose_engine_async)

            if not self._background_mode:
                # Fast background camera pre-warming (400ms after GUI is visible). Background Mode keeps
                # the camera closed (LED off) until Just Dance wakes tracking.
                self._schedule_camera_warmup(400)

            # Non-blocking GitHub stable release check after startup settles (opt-out via `auto_check_updates: false`)
            if bool(self.cfg.get("auto_check_updates", True)):
                QTimer.singleShot(1500, self, self.controller.check_for_updates_async)

            # Non-blocking local weather lookup ONLY when explicitly enabled in Settings -> Shenanigans
            if bool(self.cfg.get("show_local_weather", False)):
                QTimer.singleShot(1800, self, self._refresh_weather_async)

            # Periodic non-blocking check (1000ms)
            self.timer_periodic = QTimer(self)
            self.timer_periodic.timeout.connect(self._periodic_check)
            self.timer_periodic.start(1000)

            # Fast UI readout timer for DualShock 4, PlayStation Move Emulator & Phone Camera (150ms)
            self.timer_device_readout = QTimer(self)
            self.timer_device_readout.timeout.connect(self._update_device_readout)
            self.timer_device_readout.start(150)
            if self._background_mode:
                # Starts hidden in the tray: the menu readout waits until the window is opened, and a
                # DS4 link opened while the UI was being built is dropped once that settles
                self.timer_device_readout.stop()
                QTimer.singleShot(3000, self, self._idle_if_hidden)
        else:
            self.timer_periodic = None
            self.timer_device_readout = None

    # =========================================================================
    # CONTROLLER DELEGATES & COMPATIBILITY PROPERTIES
    # =========================================================================
    @property
    def starts_hidden(self) -> bool:
        """True when the app starts in the system tray (Background Mode) instead of showing the menu."""
        return bool(getattr(self, "_background_mode", False) and getattr(self, "_tray", None) is not None)

    @property
    def _is_refreshing_cams(self) -> bool:
        return bool(getattr(self.controller.camera, "_is_refreshing_cams", False))

    @property
    def _is_connecting_ds4(self) -> bool:
        return bool(getattr(self.controller.devices, "is_connecting_ds4", False))

    @property
    def camera_list(self):
        return self.controller.camera.camera_list

    @camera_list.setter
    def camera_list(self, val):
        self.controller.camera.camera_list = val

    @property
    def is_tracking_active(self):
        return self.controller.session.is_tracking_active

    @is_tracking_active.setter
    def is_tracking_active(self, val):
        self.controller.session.is_tracking_active = bool(val)

    @property
    def _tracking_stop_event(self):
        return self.controller.session._tracking_stop_event

    @property
    def _prewarmed_camera(self):
        return self.controller.camera._prewarmed_camera

    @_prewarmed_camera.setter
    def _prewarmed_camera(self, val):
        self.controller.camera._prewarmed_camera = val

    def _schedule_camera_warmup(self, delay_ms: int = 350):
        self.controller.camera.schedule_warmup(delay_ms)

    def _cancel_camera_warmup(self, sync: bool = False):
        self.controller.camera.cancel_warmup(sync=sync)

    def _start_camera_warmup_async(self):
        self.controller.camera.start_warmup_async()

    def _take_prewarmed_camera(self):
        return self.controller.camera.take_prewarmed_camera()

    def _init_ds4_config(self):
        self.controller.devices._init_ds4_config()

    # =========================================================================
    # PIXMAPS, PALETTE & STYLESHEET
    # =========================================================================
    def _load_pixmaps(self):
        """Loads pure PIL RGBA icons and converts them into antialiased QPixmaps with 4x supersampling."""
        dark = is_dark_mode()
        try:
            p_ps_act, p_ps_inact, p_web_act, p_web_inact = generate_icons_pil(target_box=(38, 26), scale=4, dark_mode=dark)
            self.pix_ps_act = pil_to_qpixmap(p_ps_act, dpr=4.0)
            self.pix_ps_inact = pil_to_qpixmap(p_ps_inact, dpr=4.0)
            self.pix_web_act = pil_to_qpixmap(p_web_act, dpr=4.0)
            self.pix_web_inact = pil_to_qpixmap(p_web_inact, dpr=4.0)
        except Exception as e:
            print(f"[WARN] Failed to load device icons: {e}")
            self.pix_ps_act = self.pix_ps_inact = self.pix_web_act = self.pix_web_inact = QPixmap()

        try:
            p_ds4_act, p_ds4_inact = generate_ds4_icons_pil(target_box=(38, 26), scale=4, dark_mode=dark)
            self.pix_ds4_act = pil_to_qpixmap(p_ds4_act, dpr=4.0)
            self.pix_ds4_inact = pil_to_qpixmap(p_ds4_inact, dpr=4.0)
        except Exception as e:
            print(f"[WARN] Failed to load DS4 icons: {e}")
            self.pix_ds4_act = self.pix_ds4_inact = QPixmap()

        try:
            p_ph_act, p_ph_inact = generate_phone_cam_icons_pil(target_box=(38, 26), scale=4, dark_mode=dark)
            self.pix_phone_act = pil_to_qpixmap(p_ph_act, dpr=4.0)
            self.pix_phone_inact = pil_to_qpixmap(p_ph_inact, dpr=4.0)
        except Exception as e:
            print(f"[WARN] Failed to load Phone Camera icons: {e}")
            self.pix_phone_act = self.pix_phone_inact = QPixmap()

        try:
            p_pc_act, p_pc_inact = generate_phone_ctrl_icons_pil(target_box=(38, 26), scale=4, dark_mode=dark)
            self.pix_phone_ctrl_act = pil_to_qpixmap(p_pc_act, dpr=4.0)
            self.pix_phone_ctrl_inact = pil_to_qpixmap(p_pc_inact, dpr=4.0)
        except Exception as e:
            print(f"[WARN] Failed to load Phone Controller icons: {e}")
            self.pix_phone_ctrl_act = self.pix_phone_act
            self.pix_phone_ctrl_inact = self.pix_phone_inact

        try:
            p_gear_act, p_gear_inact, p_slid_act, p_slid_inact, p_slid_dis, p_lab_act, p_lab_inact = generate_tab_icons_pil(size=(18, 18), scale=4, dark_mode=dark)
            self.pix_gear_act = pil_to_qpixmap(p_gear_act, dpr=4.0)
            self.pix_gear_inact = pil_to_qpixmap(p_gear_inact, dpr=4.0)
            self.pix_track_act = self.pix_slid_act = pil_to_qpixmap(p_slid_act, dpr=4.0)
            self.pix_track_inact = self.pix_slid_inact = pil_to_qpixmap(p_slid_inact, dpr=4.0)
            self.pix_track_disabled = self.pix_slid_disabled = pil_to_qpixmap(p_slid_dis, dpr=4.0)
            self.pix_lab_act = pil_to_qpixmap(p_lab_act, dpr=4.0)
            self.pix_lab_inact = pil_to_qpixmap(p_lab_inact, dpr=4.0)
        except Exception as e:
            print(f"[WARN] Failed to load tab icons: {e}")
            self.pix_gear_act = self.pix_gear_inact = self.pix_track_act = self.pix_track_inact = self.pix_track_disabled = self.pix_slid_act = self.pix_slid_inact = self.pix_slid_disabled = self.pix_lab_act = self.pix_lab_inact = QPixmap()

        try:
            p_ctrl_act, p_ctrl_inact = generate_controller_tab_icon_pil(size=(18, 18), scale=4, dark_mode=dark)
            self.pix_ctrl_act = pil_to_qpixmap(p_ctrl_act, dpr=4.0)
            self.pix_ctrl_inact = pil_to_qpixmap(p_ctrl_inact, dpr=4.0)
        except Exception as e:
            print(f"[WARN] Failed to load controller tab icons: {e}")
            self.pix_ctrl_act = self.pix_ctrl_inact = QPixmap()

        try:
            p_ph_tab_act, p_ph_tab_inact = generate_phone_tab_icon_pil(size=(18, 18), scale=4, dark_mode=dark)
            self.pix_phone_tab_act = pil_to_qpixmap(p_ph_tab_act, dpr=4.0)
            self.pix_phone_tab_inact = pil_to_qpixmap(p_ph_tab_inact, dpr=4.0)
        except Exception as e:
            print(f"[WARN] Failed to load phone tab icons: {e}")
            self.pix_phone_tab_act = self.pix_phone_tab_inact = QPixmap()

        try:
            p_rc_act, p_rc_inact = generate_calibration_tab_icon_pil(size=(18, 18), scale=4, dark_mode=dark)
            self.pix_room_calib_act = pil_to_qpixmap(p_rc_act, dpr=4.0)
            self.pix_room_calib_inact = pil_to_qpixmap(p_rc_inact, dpr=4.0)
        except Exception as e:
            print(f"[WARN] Failed to load calibration tab icons: {e}")
            self.pix_room_calib_act = self.pix_room_calib_inact = QPixmap()

        try:
            p_modes = generate_mode_icons_pil(size=(15, 15), scale=4, dark_mode=dark)
            self.mode_pixmaps = {
                pid: (
                    pil_to_qpixmap(act, dpr=4.0) if act is not None else QPixmap(),
                    pil_to_qpixmap(inact, dpr=4.0) if inact is not None else QPixmap(),
                )
                for pid, (act, inact) in p_modes.items()
            }
        except Exception as e:
            print(f"[WARN] Failed to load mode icons: {e}")
            self.mode_pixmaps = {}

        try:
            p_err, p_ok, p_warn = generate_status_icons_pil(size=(38, 38), scale=4, dark_mode=dark)
            self.pix_status_err = pil_to_qpixmap(p_err, dpr=4.0)
            self.pix_status_ok = pil_to_qpixmap(p_ok, dpr=4.0)
            self.pix_status_warn = pil_to_qpixmap(p_warn, dpr=4.0)
        except Exception as e:
            print(f"[WARN] Failed to load status icons: {e}")
            self.pix_status_err = self.pix_status_ok = self.pix_status_warn = QPixmap()

        try:
            p_rel_act, p_rel_dis = generate_reload_icon_pil(size=(15, 15), scale=4, dark_mode=dark)
            self.pix_reload_act = pil_to_qpixmap(p_rel_act, dpr=4.0)
            self.pix_reload_disabled = pil_to_qpixmap(p_rel_dis, dpr=4.0)
            self.icon_reload = QIcon()
            self.icon_reload.addPixmap(self.pix_reload_act, QIcon.Mode.Normal, QIcon.State.Off)
            self.icon_reload.addPixmap(self.pix_reload_disabled, QIcon.Mode.Disabled, QIcon.State.Off)
        except Exception as e:
            print(f"[WARN] Failed to load reload icon: {e}")
            self.pix_reload_act = self.pix_reload_disabled = QPixmap()
            self.icon_reload = QIcon()

        try:
            if ICON_INFO_PATH.is_file():
                info_act_rgb = (241, 245, 249) if dark else (29, 29, 31)
                info_inact_rgb = (148, 163, 184) if dark else (110, 110, 115)
                p_info_act = tint_rgba_image_pil(ICON_INFO_PATH, color_rgb=info_act_rgb)
                p_info_inact = tint_rgba_image_pil(ICON_INFO_PATH, color_rgb=info_inact_rgb)
                self.pix_info_act = pil_to_qpixmap(p_info_act, dpr=1.0) if p_info_act is not None else QPixmap(str(ICON_INFO_PATH))
                self.pix_info_inact = pil_to_qpixmap(p_info_inact, dpr=1.0) if p_info_inact is not None else self.pix_info_act
                self.pix_info = self.pix_info_act
            else:
                self.pix_info = self.pix_info_act = self.pix_info_inact = QPixmap()
        except Exception:
            self.pix_info = self.pix_info_act = self.pix_info_inact = QPixmap()

        try:
            if ICON_DOTS_PATH.is_file():
                dots_rgb = (226, 232, 240) if dark else (29, 29, 31)
                p_dots = tint_rgba_image_pil(ICON_DOTS_PATH, color_rgb=dots_rgb)
                self.pix_dots = pil_to_qpixmap(p_dots, dpr=1.0) if p_dots is not None else QPixmap(str(ICON_DOTS_PATH))
            else:
                self.pix_dots = QPixmap()
        except Exception:
            self.pix_dots = QPixmap()

        try:
            p_weather = generate_weather_icons_pil(size=(38, 28), scale=4, dark_mode=dark)
            self.weather_pixmaps = {
                k: pil_to_qpixmap(img, dpr=4.0) for k, img in p_weather.items()
            }
        except Exception as e:
            print(f"[WARN] Failed to load weather icons: {e}")
            self.weather_pixmaps = {}

        try:
            p_sh_act, p_sh_inact = generate_shenanigans_tab_icon_pil(size=(18, 18), scale=4, dark_mode=dark)
            self.pix_shenanigans_act = pil_to_qpixmap(p_sh_act, dpr=4.0)
            self.pix_shenanigans_inact = pil_to_qpixmap(p_sh_inact, dpr=4.0)
        except Exception as e:
            print(f"[WARN] Failed to load shenanigans tab icons: {e}")
            self.pix_shenanigans_act = self.pix_shenanigans_inact = QPixmap()

    def _setup_palette(self):
        """Applies the active Light or Dark QPalette so combo popups and native widgets match the theme."""
        pal = build_app_palette(dark_mode=is_dark_mode())
        self.setPalette(pal)
        app = QApplication.instance()
        if app is not None:
            app.setPalette(pal)

    def _setup_style(self):
        """Applies the unified Light or Dark QSS stylesheet."""
        dark = is_dark_mode()
        arrow_url = get_dropdown_arrow_url(ICON_ARROW_DOWN_PATH, dark_mode=dark)
        self.setStyleSheet(build_main_stylesheet(self.font_body, self.font_heading, arrow_url, dark_mode=dark))

    # =========================================================================
    # WINDOW SHELL BUILDERS
    # =========================================================================
    def _build_ui(self):
        """Builds the main horizontal split layout inside a root stack supporting full-window pages."""
        central_widget = QWidget(self)
        central_widget.setObjectName("centralWidget")
        self.setCentralWidget(central_widget)

        root_layout = QVBoxLayout(central_widget)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        self.root_stack = SlidingStackedWidget(central_widget)
        root_layout.addWidget(self.root_stack)

        # Root View 0: Main Application Shell (Sidebar + Tab Content)
        self.main_shell = QWidget(self.root_stack)
        master_layout = QHBoxLayout(self.main_shell)
        master_layout.setContentsMargins(0, 0, 0, 0)
        master_layout.setSpacing(0)

        master_layout.addWidget(self._build_sidebar(self.main_shell))

        self.content_widget = QWidget(self.main_shell)
        content_layout = QVBoxLayout(self.content_widget)
        content_layout.setContentsMargins(26, 20, 26, 20)
        content_layout.setSpacing(14)

        content_layout.addLayout(self._build_top_nav_bar(self.content_widget))
        self._apply_tab_styles("video")

        self.content_sep = QFrame(self.content_widget)
        self.content_sep.setFrameShape(QFrame.Shape.HLine)
        self.content_sep.setStyleSheet(f"background-color: {PALETTE['border_subtle']}; max-height: 1px; border: none;")
        content_layout.addWidget(self.content_sep)

        self.stacked_view = SlidingStackedWidget(self.content_widget)
        content_layout.addWidget(self.stacked_view, stretch=1)

        # Build Page 0 (Video), Page 1 (Tracking), Page 2 (DualShock 4), Page 3 (Phone Controller) & Page 4 (Calibration)
        self._build_video_view()
        self._build_calib_view()
        self._build_ds4_view()
        self._build_phone_ctrl_view()
        self._build_room_calib_view()

        action_layout, footer_layout = self._build_bottom_action_bar(self.content_widget)
        content_layout.addLayout(action_layout)
        content_layout.addLayout(footer_layout)

        master_layout.addWidget(self.content_widget, stretch=1)
        self.root_stack.addWidget(self.main_shell)

        # Root View 1: Full-Window Unified Settings Page (General, Experimental, About)
        self.settings_page = SettingsPage(
            self.root_stack,
            font_title=self.font_title,
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_hud_enabled=bool(self.cfg.get("show_hud", True)),
            background_mode_enabled=bool(self.cfg.get("background_mode_enabled", False)),
            dark_mode_enabled=bool(self.cfg.get("dark_mode", False)),
            gpu_accel_enabled=bool(self.cfg.get("gpu_acceleration_enabled", False)),
            webapp_controller_enabled=bool(self.cfg.get("webapp_controller_enabled", True)),
            show_local_weather_enabled=bool(self.cfg.get("show_local_weather", False)),
            on_show_hud_toggled=self._on_show_hud_toggled,
            on_background_mode_toggled=self._on_background_mode_toggled,
            on_open_logs=self._open_logs_folder,
            on_check_updates=self._on_manual_update_check,
            on_repair_ps4_driver=self._on_settings_repair_ps4_driver,
            on_uninstall_ps4_driver=self._on_settings_uninstall_ps4_driver,
            on_open_ps4_driver_folder=self._on_settings_open_ps4_driver_folder,
            on_dark_mode_toggled=self._on_dark_mode_toggled,
            on_gpu_accel_toggled=self._on_gpu_accel_toggled,
            on_webapp_controller_toggled=self._on_webapp_controller_toggled,
            on_show_local_weather_toggled=self._on_show_local_weather_toggled,
            on_connect_phone_telemetry=self._on_exp_connect_phone_telemetry,
            on_disconnect_phone_telemetry=self._on_exp_disconnect_phone_telemetry,
            on_experimental_opened=self._on_settings_experimental_opened,
            on_back=self._close_settings_page,
            pix_gear_act=self.pix_gear_act,
            pix_gear_inact=self.pix_gear_inact,
            pix_lab_act=self.pix_lab_act,
            pix_lab_inact=self.pix_lab_inact,
            pix_shenanigans_act=self.pix_shenanigans_act,
            pix_shenanigans_inact=self.pix_shenanigans_inact,
            pix_info_act=self.pix_info_act,
            pix_info_inact=self.pix_info_inact,
            energy_scale=float(self.cfg.get("energy_scale", 1.0) or 1.0),
            on_energy_scale_changed=self._on_energy_scale_changed,
        )
        self.root_stack.addWidget(self.settings_page)

        # Root View 2: Full-Window Play Space Calibration Wizard
        self.play_space_wizard = PlaySpaceWizardPage(
            self.root_stack,
            font_title=self.font_title,
            font_heading=self.font_heading,
            font_body=self.font_body,
            on_saved=self._on_play_space_saved,
            on_back=self._close_play_space_wizard,
        )
        self.root_stack.addWidget(self.play_space_wizard)

        # Clean references to embedded Settings tabs & controls
        self.experimental_page = self.settings_page.experimental_tab
        self.credits_page = self.settings_page.about_tab
        self.chk_hud = self.settings_page.chk_hud
        self.chk_background_mode = self.settings_page.chk_background_mode
        self.btn_logs_folder = self.settings_page.btn_logs_folder
        self.btn_check_updates = self.settings_page.btn_check_updates

        # Enforce themed palette on all combobox popup views preserving their native style
        self._refresh_combobox_views()
        self._apply_webapp_controller_sidebar_mode(bool(self.cfg.get("webapp_controller_enabled", True)))

    def _refresh_combobox_views(self) -> None:
        popup_css = (
            f"background-color: {PALETTE['bg_popup']}; color: {PALETTE['text_main']}; "
            f"selection-background-color: {PALETTE['ps_blue']}; selection-color: #FFFFFF;"
        )
        for cb in self.findChildren(QComboBox):
            cb.view().setStyleSheet(popup_css)

    def _build_sidebar(self, parent: QWidget) -> QFrame:
        """Builds the left capture-device navigation sidebar (holiday theme evaluated once at startup)."""
        self.sidebar_frame = FestiveSidebarFrame(parent) if self._is_festive_season else QFrame(parent)
        self.sidebar_frame.setObjectName("sidebar")
        self.sidebar_frame.setFixedWidth(270)
        sidebar_layout = QVBoxLayout(self.sidebar_frame)
        sidebar_layout.setContentsMargins(18, 20, 18, 20)
        sidebar_layout.setSpacing(0)

        self.lbl_brand = QLabel("Legacy PSCam Sensor", self.sidebar_frame)
        self.lbl_brand.setStyleSheet(
            f"font-family: '{self.font_title}'; font-size: 20px; font-weight: 600; color: {PALETTE['ps_blue']}; background: transparent;"
        )
        sidebar_layout.addWidget(self.lbl_brand)
        sidebar_layout.addSpacing(2)

        subtitle_text = "ITS TIMEEEEEEE" if self._is_festive_season else "Motion Sensor for Just Dance PC"
        self.lbl_brand_subtitle = QLabel(subtitle_text, self.sidebar_frame)
        self.lbl_brand_subtitle.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 10px; font-weight: 600; letter-spacing: 1.1px; color: {PALETTE['text_dim']}; background: transparent;"
        )
        sidebar_layout.addWidget(self.lbl_brand_subtitle)
        sidebar_layout.addSpacing(12)

        self.sidebar_div_line = QFrame(self.sidebar_frame)
        self.sidebar_div_line.setFrameShape(QFrame.Shape.HLine)
        self.sidebar_div_line.setStyleSheet(f"background-color: {PALETTE['border_subtle']}; max-height: 1px; border: none;")
        sidebar_layout.addWidget(self.sidebar_div_line)
        sidebar_layout.addSpacing(14)

        self.lbl_cameras_hdr = QLabel("CAMERA DEVICES", self.sidebar_frame)
        self.lbl_devices_hdr = self.lbl_cameras_hdr
        self.lbl_cameras_hdr.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 10px; font-weight: 600; letter-spacing: 0.8px; color: {PALETTE['text_dim']}; background: transparent; padding-left: 6px;"
        )
        sidebar_layout.addWidget(self.lbl_cameras_hdr)
        sidebar_layout.addSpacing(8)

        camera_nav_specs = [
            ("card_pscam", "PlayStation®Camera", "USB Adapter", self.pix_ps_act, self.pix_ps_inact, "pscam"),
            ("card_webcam", "Standard Webcam", "USB or Built-in", self.pix_web_act, self.pix_web_inact, "webcam"),
            ("card_phone_cam", "Phone Camera", "iPhone or Android Wi-Fi", self.pix_phone_act, self.pix_phone_inact, "phone_cam"),
        ]
        for attr, title, sub, pix_a, pix_i, mode_key in camera_nav_specs:
            card = DeviceNavCard(title, sub, self.font_heading, self.font_body, self.sidebar_frame)
            card.set_icons(pix_a, pix_i)
            card.clicked.connect(lambda m=mode_key: self._set_mode(m))
            setattr(self, attr, card)
            sidebar_layout.addWidget(card)
            sidebar_layout.addSpacing(7)

        sidebar_layout.addSpacing(6)
        self.sidebar_group_div = QFrame(self.sidebar_frame)
        self.sidebar_group_div.setFrameShape(QFrame.Shape.HLine)
        self.sidebar_group_div.setStyleSheet(f"background-color: {PALETTE['border_subtle']}; max-height: 1px; border: none;")
        sidebar_layout.addWidget(self.sidebar_group_div)
        sidebar_layout.addSpacing(12)

        self.lbl_controllers_hdr = QLabel("HAND CONTROLLERS", self.sidebar_frame)
        self.lbl_controllers_hdr.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 10px; font-weight: 600; letter-spacing: 0.8px; color: {PALETTE['text_dim']}; background: transparent; padding-left: 6px;"
        )
        sidebar_layout.addWidget(self.lbl_controllers_hdr)
        sidebar_layout.addSpacing(8)

        controller_nav_specs = [
            ("card_ds4", "DualShock 4", "Wireless or USB", self.pix_ds4_act, self.pix_ds4_inact, "ds4"),
            ("card_phone_ctrl", "Phone Controller", "iPhone or Android (1P–4P)", self.pix_phone_ctrl_act, self.pix_phone_ctrl_inact, "phone_ctrl"),
        ]
        for attr, title, sub, pix_a, pix_i, mode_key in controller_nav_specs:
            card = DeviceNavCard(title, sub, self.font_heading, self.font_body, self.sidebar_frame)
            card.set_icons(pix_a, pix_i)
            card.clicked.connect(lambda m=mode_key: self._set_mode(m))
            setattr(self, attr, card)
            sidebar_layout.addWidget(card)
            sidebar_layout.addSpacing(7)

        sidebar_layout.addStretch()

        # Compact local weather balloon right above Settings (OFF by default; Settings -> Shenanigans)
        self.weather_balloon = WeatherBalloonCard(self.font_heading, self.font_body, self.sidebar_frame)
        self.weather_balloon.set_icons(getattr(self, "weather_pixmaps", {}))
        self.weather_balloon.clicked.connect(lambda: self._refresh_weather_async(manual=True))
        self.weather_balloon.setVisible(bool(self.cfg.get("show_local_weather", False)))
        sidebar_layout.addWidget(self.weather_balloon)
        sidebar_layout.addSpacing(8)

        # Unified Full-Width Settings button (General, Experimental, About)
        self.btn_settings = QPushButton("  Settings", self.sidebar_frame)
        self.btn_settings.setProperty("class", "btn_secondary")
        self.btn_settings.setFixedHeight(38)
        self.btn_settings.setToolTip("Settings, Experimental & About")
        self.btn_settings.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_settings.clicked.connect(lambda: self._open_settings_page("general"))

        self._style_sidebar_footer_buttons()

        sidebar_layout.addWidget(self.btn_settings)
        sidebar_layout.addSpacing(4)
        return self.sidebar_frame

    def _style_sidebar_footer_buttons(self) -> None:
        """Applies active theme styling and icon to the sidebar Settings button."""
        btn_bg = PALETTE["bg_sidebar_btn"]
        btn_hover = PALETTE["bg_sidebar_btn_hover"]
        text_css = (
            f"QPushButton {{ background-color: {btn_bg}; padding: 0px 12px; }}"
            f"QPushButton:hover {{ background-color: {btn_hover}; }}"
        )
        if hasattr(self, "btn_settings"):
            self.btn_settings.setStyleSheet(text_css)
            if hasattr(self, "pix_dots") and not self.pix_dots.isNull():
                self.btn_settings.setIcon(QIcon(self.pix_dots))
                self.btn_settings.setIconSize(QSize(16, 16))

    def _open_settings_page(self, tab_id: str = "general") -> None:
        """Slides the full main window smoothly to the unified Settings page."""
        if hasattr(self, "settings_page"):
            self.settings_page.switch_tab(tab_id, animate=False)
        if hasattr(self, "root_stack"):
            self.root_stack.slide_to_index(1)
        self._refresh_ps4_driver_info_async()

    def _refresh_ps4_driver_info_async(self, use_cache: bool = False) -> None:
        """Queries PlayStation 4 Camera WinUSB driver & firmware paths off the UI thread."""
        import threading

        def _worker():
            try:
                from sensor.ps4_backend.driver_installer import PS4DriverInstaller
                info = PS4DriverInstaller.get_driver_install_info(use_cache=use_cache)
            except Exception as exc:
                info = {
                    "installed": False,
                    "is_own": False,
                    "winusb_active": False,
                    "driver_path": "",
                    "firmware_path": "",
                    "firmware_present": False,
                    "status_label": f"Check failed ({exc})",
                }
            if not getattr(self, "_is_closing", False):
                try:
                    self.ps4_driver_info_signal.emit(info)
                except RuntimeError:
                    pass

        threading.Thread(target=_worker, name="PS4DriverInfoProbe", daemon=True).start()

    def _on_ps4_driver_info_ready(self, info: dict) -> None:
        if getattr(self, "_is_closing", False):
            return
        if hasattr(self, "settings_page"):
            self.settings_page.set_ps4_driver_info(info)

    def _on_settings_open_ps4_driver_folder(self) -> None:
        info = getattr(getattr(self, "settings_page", None), "_ps4_driver_info", {}) or {}
        target = str(info.get("driver_path") or "").strip()
        if not target or not os.path.isdir(target):
            fw = str(info.get("firmware_path") or "").strip()
            if fw:
                target = str(Path(fw).parent)
        if not target or not os.path.isdir(target):
            QMessageBox.information(
                self,
                "Driver Folder Not Found",
                "No installed PlayStation 4 Camera driver folder was found on this PC.",
            )
            return
        from sensor.platform_support import open_in_shell

        if not open_in_shell(target):
            QMessageBox.warning(self, "Open Folder", f"Could not open folder:\n{target}")

    def _on_settings_repair_ps4_driver(self) -> None:
        import threading

        if hasattr(self, "settings_page"):
            self.settings_page.set_ps4_driver_info(busy_text="Repairing WinUSB driver (UAC prompt may appear)...")

        def _worker():
            try:
                from sensor.ps4_backend.driver_installer import PS4DriverInstaller
                res = PS4DriverInstaller.install_or_repair_driver_detailed(force_reinstall=True)
                ok = bool(res.get("ok", False))
                msg = str(res.get("message") or ("Driver repaired successfully." if ok else "Driver repair failed."))
            except Exception as exc:
                ok, msg = False, f"Repair error: {exc}"
            if not getattr(self, "_is_closing", False):
                try:
                    self.ps4_driver_manage_done_signal.emit("repair", ok, msg)
                except RuntimeError:
                    pass

        threading.Thread(target=_worker, name="PS4DriverRepair", daemon=True).start()

    def _on_settings_uninstall_ps4_driver(self) -> None:
        import threading

        reply = QMessageBox.question(
            self,
            "Uninstall PlayStation 4 Camera Driver",
            "Remove Legacy PSCam Sensor's WinUSB driver package (legacy_pscam_device.inf) and local signing certificate?\n\n"
            "Windows built-in WinUSB.sys and third-party drivers will not be affected.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        if hasattr(self, "settings_page"):
            self.settings_page.set_ps4_driver_info(busy_text="Uninstalling driver package (UAC prompt may appear)...")

        def _worker():
            try:
                from sensor.ps4_backend.driver_installer import PS4DriverInstaller
                ok, msg = PS4DriverInstaller.uninstall_own_driver()
            except Exception as exc:
                ok, msg = False, f"Uninstall error: {exc}"
            if not getattr(self, "_is_closing", False):
                try:
                    self.ps4_driver_manage_done_signal.emit("uninstall", ok, msg)
                except RuntimeError:
                    pass

        threading.Thread(target=_worker, name="PS4DriverUninstall", daemon=True).start()

    def _on_ps4_driver_manage_done(self, action: str, ok: bool, msg: str) -> None:
        if getattr(self, "_is_closing", False):
            return
        self._refresh_ps4_driver_info_async(use_cache=False)
        try:
            self._update_pscam_status()
        except Exception:
            pass
        title = "PS4 Camera Driver Repair" if action == "repair" else "PS4 Camera Driver Uninstall"
        if ok:
            QMessageBox.information(self, title, msg)
        else:
            QMessageBox.warning(self, title, msg)

    def _close_settings_page(self) -> None:
        """Slides back from Settings to the main application shell."""
        if hasattr(self, "root_stack"):
            self.root_stack.slide_to_index(0)

    def _on_settings_experimental_opened(self) -> None:
        """Refreshes GPU Assist hardware status off-thread when switching to Settings -> Experimental."""
        self._refresh_gpu_status_async(run_benchmark=bool(self.cfg.get("gpu_acceleration_enabled", False)))

    def _open_credits_dialog(self) -> None:
        """Slides the full main window smoothly to Settings -> About."""
        self._open_settings_page("about")

    def _close_credits_page(self) -> None:
        """Slides back from Settings -> About to the main application shell."""
        self._close_settings_page()

    def _open_experimental_page(self) -> None:
        """Slides the full main window smoothly to Settings -> Experimental."""
        self._open_settings_page("experimental")

    def _close_experimental_page(self) -> None:
        """Slides back from Settings -> Experimental to the main application shell."""
        self._close_settings_page()

    def _on_show_hud_toggled(self, enabled: bool) -> None:
        """Persists Display Stats Overlay (`show_hud`) preference from Settings -> General."""
        self.cfg["show_hud"] = bool(enabled)
        self._save_settings()

    def _emit_activate_instance(self) -> None:
        if not getattr(self, "_is_closing", False):
            try:
                self.activate_instance_signal.emit()
            except RuntimeError:
                pass

    def _on_background_mode_toggled(self, enabled: bool) -> None:
        """Persists Background Mode (`background_mode_enabled`) and turns the tray icon on or off live."""
        self.cfg["background_mode_enabled"] = bool(enabled)
        self._save_settings()
        if enabled:
            self._enable_background_mode(announce=True)
        else:
            self._disable_background_mode()

    def _drop_early_tray(self) -> None:
        """Removes the launch-time tray icon if Background Mode did not take it over."""
        tray = getattr(self, "_early_tray", None)
        self._early_tray = None
        if tray is not None:
            # Created by Python without a parent, so Python owns it: hide it and let the reference go.
            # deleteLater() here would make Qt free it too, and the later garbage collection of the
            # wrapper would free it a second time (a crash at a random point).
            try:
                tray.hide()
            except Exception:
                pass

    def _enable_background_mode(self, announce: bool = True) -> bool:
        """Shows the tray icon; closing the window then keeps the app running there."""
        if self._tray is None:
            try:
                from ui.tray import BackgroundTray
                tray = getattr(self, "_early_tray", None)
                if tray is not None:
                    # The icon already in the tray since launch: keep it (no flicker), now fully working
                    self._early_tray = None
                    tray.setParent(self)
                    tray.set_starting(False)
                else:
                    if not BackgroundTray.is_available():
                        return False
                    icon = self.windowIcon()
                    if icon.isNull():
                        from PySide6.QtWidgets import QApplication
                        icon = QApplication.windowIcon()
                    tray = BackgroundTray(icon, self)
                tray.open_requested.connect(self._show_main_window)
                tray.stop_requested.connect(self._on_tray_stop)
                tray.quit_requested.connect(self._on_tray_quit)
                self._tray = tray
            except Exception as exc:
                print(f"[WARN] System tray unavailable: {exc}")
                self._tray = None
                return False
        self._background_mode = True
        # Everything stays off until Just Dance opens: no pre-warmed camera, no DS4 link while hidden. A selected
        # webcam is the exception: it stays open in standby so the game cannot take it first
        hold = self._holds_webcam_in_background()
        self.controller.camera.set_warmup_enabled(hold)
        if hold:
            self._sync_background_webcam_hold()
        else:
            self.controller.release_staged_prewarmed_camera()
        if not self.isVisible():
            self._enter_background_idle()
        self._tray.set_status(
            f"Tracking ({self._device_label()})" if self.is_tracking_active else "Idle",
            tracking=bool(self.is_tracking_active),
        )
        self._tray.show()
        try:
            from PySide6.QtWidgets import QApplication
            QApplication.instance().setQuitOnLastWindowClosed(False)
        except Exception:
            pass
        # Just Dance may already be open (hooked before this window registered for the news)
        QTimer.singleShot(1500, self, self._wake_if_game_running)
        if announce:
            self._tray_notify(
                "Background Mode on",
                "Close this window and Legacy PSCam waits in the tray. Tracking starts by itself when Just Dance opens.",
            )
        return True

    def _idle_if_hidden(self) -> None:
        if not self.isVisible():
            self._enter_background_idle()

    def _disable_background_mode(self) -> None:
        self._background_mode = False
        self._bg_wake_pending = False
        self.controller.camera.set_warmup_enabled(True)
        if self.isVisible() and not self.is_tracking_active:
            self._schedule_camera_warmup(400)
        if self._tray is not None:
            self._tray.hide()
        try:
            from PySide6.QtWidgets import QApplication
            QApplication.instance().setQuitOnLastWindowClosed(True)
        except Exception:
            pass

    def _on_dark_mode_toggled(self, enabled: bool) -> None:
        """Persists and applies Dark Mode live across the entire Qt 6 interface."""
        dark = bool(enabled)
        self.cfg["dark_mode"] = dark
        self._apply_theme(dark)
        self.controller.devices.set_phone_ctrl_dark_mode(dark)
        self.controller.devices.set_phone_cam_dark_mode(dark)
        self._save_settings()

    def _on_gpu_accel_toggled(self, enabled: bool) -> None:
        """Persists Experimental GPU Acceleration toggle and benchmarks/configures OpenCL off the UI thread."""
        val = bool(enabled)
        self.cfg["gpu_acceleration_enabled"] = val
        self._save_settings()
        if hasattr(self, "experimental_page"):
            self.experimental_page.set_gpu_status(
                "neutral",
                "Benchmarking GPU vs CPU..." if val else "Disabling GPU Acceleration...",
            )
        self._refresh_gpu_status_async(run_benchmark=val, log_result=True)

    def _apply_webapp_controller_sidebar_mode(self, enabled: bool) -> None:
        """
        Toggles the sidebar between the classic separate Phone Camera + Phone Controller cards
        and the experimental unified `Phone WebApp` ("Camera or Hand Tracking") card.
        """
        val = bool(enabled)
        if hasattr(self, "card_phone_cam"):
            self.card_phone_cam.lbl_title.setText("WebApp" if val else "Phone Camera")
            self.card_phone_cam.lbl_sub.setText(
                "Camera or Hand Tracking" if val else "iPhone or Android Wi-Fi"
            )
            if hasattr(self.card_phone_cam, "set_badge"):
                self.card_phone_cam.set_badge("Experimental" if val else "")
        if hasattr(self, "lbl_phone_cam_conn_title"):
            self.lbl_phone_cam_conn_title.setText("WebApp" if val else "Phone Camera")
        if hasattr(self, "lbl_phone_cam_info"):
            self.lbl_phone_cam_info.setText(
                "Use your phone as a Hand Controller or Camera Sensor in Legacy Lab"
                if val
                else "Connect your iPhone or Android on the same Wi-Fi"
            )
        if hasattr(self, "webapp_legacy_notice_box"):
            self.webapp_legacy_notice_box.setVisible(val)
        if hasattr(self, "card_phone_ctrl"):
            self.card_phone_ctrl.setVisible(not val)
        if val and self.cfg.get("camera_mode") == "phone_ctrl":
            self._set_mode("phone_cam")
        elif self.cfg.get("camera_mode") == "phone_cam":
            if hasattr(self, "btn_tab_calib"):
                self.btn_tab_calib.setVisible(not val)
            if hasattr(self, "btn_tab_room_calib"):
                self.btn_tab_room_calib.setVisible(False)
            target_tab = "video" if (val and getattr(self, "active_tab", "video") in ("calib", "room_calib")) else getattr(self, "active_tab", "video")
            self._switch_tab(target_tab, animate=False)
            self._update_video_view_visibility()
            self._update_start_button_state()

    def _on_webapp_controller_toggled(self, enabled: bool) -> None:
        """Persists Experimental WebApp Controller toggle and updates the sidebar cards live."""
        val = bool(enabled)
        self.cfg["webapp_controller_enabled"] = val
        self._save_settings()
        self.controller.devices.stop_inactive_phone_server()
        self._apply_webapp_controller_sidebar_mode(val)
        if self.cfg.get("camera_mode") == "phone_cam":
            self._start_phone_cam_server_async()

    def _on_low_end_mode_toggled(self, enabled: bool) -> None:
        """Persists Low-End PC / Eco Mode (Lite AI 256p + 12 Hz BGRA IPC + 10 FPS preview)."""
        self.cfg["low_end_mode"] = bool(enabled)
        if not enabled and self.current_calib_preset == "performance":
            # Performance means Eco Mode on: without it the settings are no longer that preset
            self.current_calib_preset = "custom"
            self.cfg["tracking_preset"] = "custom"
            self._update_calib_cards_ui()
        self._save_settings()

    def _on_small_space_toggled(self, enabled: bool) -> None:
        """Persists Small Space Assist (dancing 1.1-1.6 m from the camera)."""
        self.cfg["small_space_assist_enabled"] = bool(enabled)
        self._save_settings()

    def _refresh_gpu_status_async(self, run_benchmark: bool = False, log_result: bool = False) -> None:
        """Probes/configures GPUAccelerator in a daemon thread so Qt 6 UI never blocks."""
        import threading
        enabled = bool(self.cfg.get("gpu_acceleration_enabled", False))

        def _worker():
            try:
                from skalitz.engine.gpu_accelerator import get_gpu_accelerator
                acc = get_gpu_accelerator()
                acc.configure(enabled, run_benchmark=run_benchmark)
                tone, text = acc.get_ui_status_summary()
                if log_result:
                    try:
                        from sensor.session_logger import get_session_logger
                        get_session_logger().log_gpu_diagnostics(
                            acc.get_telemetry_snapshot(),
                            event_label="Experimental UI GPU Toggle",
                        )
                    except Exception:
                        pass
            except Exception as exc:
                tone, text = "warn", f"GPU probe error: {exc}"
            if not getattr(self, "_is_closing", False):
                try:
                    self.gpu_status_signal.emit(tone, text)
                except RuntimeError:
                    pass

        threading.Thread(target=_worker, daemon=True, name="GPUAccelProbe").start()

    @Slot(str, str)
    def _on_gpu_status_ready(self, tone: str, text: str) -> None:
        if hasattr(self, "experimental_page"):
            self.experimental_page.set_gpu_status(tone, text)

    def _apply_theme(self, dark_mode: bool) -> None:
        """Refreshes palette, QSS, icons, title bar, and all child views for Light/Dark Mode."""
        apply_theme_palette(bool(dark_mode))
        self._load_pixmaps()
        self._setup_palette()
        self._setup_style()
        try:
            apply_windows_titlebar_theme(int(self.winId()), bool(dark_mode))
        except Exception:
            pass

        # Sidebar brand & dividers
        if hasattr(self, "lbl_brand"):
            self.lbl_brand.setStyleSheet(
                f"font-family: '{self.font_title}'; font-size: 20px; font-weight: 600; color: {PALETTE['ps_blue']}; background: transparent;"
            )
        if hasattr(self, "lbl_brand_subtitle"):
            self.lbl_brand_subtitle.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 10px; font-weight: 600; letter-spacing: 1.1px; color: {PALETTE['text_dim']}; background: transparent;"
            )
        if hasattr(self, "sidebar_div_line"):
            self.sidebar_div_line.setStyleSheet(f"background-color: {PALETTE['border_subtle']}; max-height: 1px; border: none;")
        if hasattr(self, "sidebar_group_div"):
            self.sidebar_group_div.setStyleSheet(f"background-color: {PALETTE['border_subtle']}; max-height: 1px; border: none;")
        for hdr_attr in ("lbl_cameras_hdr", "lbl_controllers_hdr"):
            hdr = getattr(self, hdr_attr, None)
            if hdr is not None:
                hdr.setStyleSheet(
                    f"font-family: '{self.font_heading}'; font-size: 10px; font-weight: 600; letter-spacing: 0.8px; color: {PALETTE['text_dim']}; background: transparent; padding-left: 6px;"
                )
        if hasattr(self, "content_sep"):
            self.content_sep.setStyleSheet(f"background-color: {PALETTE['border_subtle']}; max-height: 1px; border: none;")
        if hasattr(self, "lbl_version"):
            self.lbl_version.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 11px; color: {PALETTE['text_dim']}; background: transparent;"
            )
        if hasattr(self, "_style_kofi_button"):
            self._style_kofi_button()

        # Sidebar device navigation cards
        for card_attr, pix_a, pix_i in (
            ("card_pscam", self.pix_ps_act, self.pix_ps_inact),
            ("card_webcam", self.pix_web_act, self.pix_web_inact),
            ("card_ds4", self.pix_ds4_act, self.pix_ds4_inact),
            ("card_phone_cam", self.pix_phone_act, self.pix_phone_inact),
            (
                "card_phone_ctrl",
                getattr(self, "pix_phone_ctrl_act", self.pix_phone_act),
                getattr(self, "pix_phone_ctrl_inact", self.pix_phone_inact),
            ),
        ):
            card = getattr(self, card_attr, None)
            if card is not None:
                card.set_icons(pix_a, pix_i)
                card.refresh_theme()

        self._style_sidebar_footer_buttons()
        if hasattr(self, "weather_balloon") and self.weather_balloon is not None:
            self.weather_balloon.set_icons(getattr(self, "weather_pixmaps", {}))
            self.weather_balloon.refresh_theme()
        self._apply_tab_styles(self.active_tab)

        # Preset cards & SettingBlocks
        for pid, card in getattr(self, "calib_cards", {}).items():
            pix_a, pix_i = self.mode_pixmaps.get(pid, (QPixmap(), QPixmap()))
            card.set_icons(pix_a, pix_i)
        for blk in self.findChildren(SettingBlock):
            blk.refresh_theme()

        # Reload buttons & ComboBox popups
        reload_css = self._reload_button_stylesheet()
        for btn in getattr(self, "_reload_buttons", []):
            btn.setIcon(self.icon_reload)
            btn.setStyleSheet(reload_css)
        self._refresh_combobox_views()

        # Full-window pages & tab page inline styles
        if hasattr(self, "settings_page"):
            self.settings_page.set_tab_icons(
                self.pix_gear_act,
                self.pix_gear_inact,
                self.pix_lab_act,
                self.pix_lab_inact,
                self.pix_info_act,
                self.pix_info_inact,
                self.pix_shenanigans_act,
                self.pix_shenanigans_inact,
            )
            self.settings_page.set_dark_mode_checked(bool(dark_mode))
            self.settings_page.refresh_theme()
        if hasattr(self, "play_space_wizard"):
            self.play_space_wizard.refresh_theme()
        if hasattr(self, "_refresh_page_themes"):
            self._refresh_page_themes()

        # Re-render status banners & dynamic badges with the new theme icons/colors
        try:
            self._update_pscam_status()
        except Exception:
            pass
        try:
            self._refresh_phone_cam_firewall_button()
        except Exception:
            pass
        try:
            self._update_ds4_ui_readout()
        except Exception:
            pass
        try:
            self._update_phone_ctrl_status()
        except Exception:
            pass
        self.update()

    def _build_top_nav_bar(self, parent: QWidget) -> QHBoxLayout:
        """Builds the centered top tab navigation strip."""
        top_nav_layout = QHBoxLayout()
        top_nav_layout.setContentsMargins(0, 0, 0, 2)
        top_nav_layout.setSpacing(10)

        self.btn_tab_video = QPushButton("  Video Settings", parent)
        self.btn_tab_video.setFixedSize(148, 42)
        self.btn_tab_video.setIcon(QIcon(self.pix_gear_act))
        self.btn_tab_video.setIconSize(QSize(18, 18))
        self.btn_tab_video.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_tab_video.clicked.connect(lambda: self._switch_tab("video"))

        self.btn_tab_room_calib = QPushButton("  Calibration", parent)
        self.btn_tab_room_calib.setFixedSize(134, 42)
        self.btn_tab_room_calib.setIcon(QIcon(self.pix_room_calib_inact))
        self.btn_tab_room_calib.setIconSize(QSize(18, 18))
        self.btn_tab_room_calib.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_tab_room_calib.clicked.connect(lambda: self._switch_tab("room_calib"))

        self.btn_tab_calib = QPushButton("  Tracking", parent)
        self.btn_tab_calib.setFixedSize(130, 42)
        self.btn_tab_calib.setIcon(QIcon(self.pix_slid_inact))
        self.btn_tab_calib.setIconSize(QSize(18, 18))
        self.btn_tab_calib.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_tab_calib.clicked.connect(lambda: self._switch_tab("calib"))
        self.btn_tab_tracking = self.btn_tab_calib

        self.btn_tab_controller = QPushButton("  Controller Settings", parent)
        self.btn_tab_controller.setFixedSize(175, 42)
        self.btn_tab_controller.setIcon(QIcon(self.pix_ctrl_act))
        self.btn_tab_controller.setIconSize(QSize(18, 18))
        self.btn_tab_controller.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_tab_controller.clicked.connect(lambda: self._switch_tab("controller"))
        self.btn_tab_controller.setVisible(False)

        top_nav_layout.addStretch()
        top_nav_layout.addWidget(self.btn_tab_video)
        top_nav_layout.addWidget(self.btn_tab_room_calib)
        top_nav_layout.addWidget(self.btn_tab_calib)
        top_nav_layout.addWidget(self.btn_tab_controller)
        top_nav_layout.addStretch()
        return top_nav_layout

    def _build_bottom_action_bar(self, parent: QWidget):
        """Builds the bottom CTA bar (START TRACKING / DISCONNECT) and version footer."""
        self.bottom_action_layout = QHBoxLayout()
        self.bottom_action_layout.setContentsMargins(0, 0, 0, 0)
        self.bottom_action_layout.setSpacing(10)

        self.btn_start = QPushButton("START TRACKING", parent)
        self.btn_start.setProperty("class", "btn_cta")
        self.btn_start.setFixedHeight(48)
        self.btn_start.setEnabled(False)
        self.btn_start.setVisible(False)
        self.btn_start.setCursor(Qt.CursorShape.ForbiddenCursor)
        self.btn_start.clicked.connect(self._start_tracking)
        self.bottom_action_layout.addWidget(self.btn_start, stretch=1)

        self.btn_bottom_disconnect_phone = QPushButton("DISCONNECT", parent)
        self.btn_bottom_disconnect_phone.setFixedHeight(48)
        self.btn_bottom_disconnect_phone.setFixedWidth(140)
        self.btn_bottom_disconnect_phone.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_bottom_disconnect_phone.setToolTip("Disconnect connected smartphone and show QR Code again")
        self.btn_bottom_disconnect_phone.setStyleSheet(f"""
            QPushButton {{
                background-color: #DC2626;
                color: #FFFFFF;
                border: none;
                border-radius: 10px;
                font-family: '{self.font_heading}', sans-serif;
                font-size: 13px;
                font-weight: bold;
                padding: 0 16px;
            }}
            QPushButton:hover {{
                background-color: #B91C1C;
            }}
            QPushButton:pressed {{
                background-color: #991B1B;
            }}
        """)
        self.btn_bottom_disconnect_phone.clicked.connect(self._on_disconnect_active_phone)
        self.btn_bottom_disconnect_phone.setVisible(False)
        self.btn_disconnect_phone = self.btn_bottom_disconnect_phone
        self.bottom_action_layout.addWidget(self.btn_bottom_disconnect_phone)

        footer_layout = QHBoxLayout()
        footer_layout.setContentsMargins(0, 2, 0, 0)
        footer_layout.setSpacing(8)

        self.btn_kofi = QPushButton(" Buy me a coffee!", parent)
        self.btn_kofi.setObjectName("btnKofiFooter")
        self.btn_kofi.setFixedHeight(24)
        self.btn_kofi.setIconSize(QSize(18, 15))
        self.btn_kofi.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_kofi.setToolTip(f"Support Legacy PSCam Sensor on Ko-fi ({KOFI_URL})")
        self.btn_kofi.clicked.connect(self._on_open_kofi)
        if hasattr(self, "_style_kofi_button"):
            self._style_kofi_button()

        self._pending_update_url: str = ""
        self._pending_update_info = None
        self.btn_update_available = QPushButton("", parent)
        self.btn_update_available.setProperty("class", "btn_update_pill")
        self.btn_update_available.setFixedHeight(22)
        self.btn_update_available.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_update_available.clicked.connect(self._on_open_update_release)
        self.btn_update_available.setVisible(False)

        self.lbl_version = QLabel(VERSION_STRING, parent)
        self.lbl_version.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 11px; color: {PALETTE['text_dim']}; background: transparent;"
        )
        footer_layout.addWidget(self.btn_kofi)
        footer_layout.addStretch()
        footer_layout.addWidget(self.btn_update_available)
        footer_layout.addWidget(self.lbl_version)
        return self.bottom_action_layout, footer_layout

    def _style_kofi_button(self) -> None:
        """Applies crisp light/dark styling and Ko-fi cup icon to the footer support button."""
        if not hasattr(self, "btn_kofi"):
            return
        dark = is_dark_mode()
        kofi_pil = generate_kofi_icon_pil(size=(18, 15), scale=4, dark_mode=dark)
        self.btn_kofi.setIcon(QIcon(pil_to_qpixmap(kofi_pil, 4.0)))
        self.btn_kofi.setStyleSheet(f"""
            QPushButton#btnKofiFooter {{
                font-family: '{self.font_heading}', sans-serif;
                font-size: 11px;
                font-weight: 600;
                color: {PALETTE["text_muted"]};
                background-color: transparent;
                border: 1px solid transparent;
                border-radius: 11px;
                padding: 0px 9px 0px 7px;
            }}
            QPushButton#btnKofiFooter:hover {{
                color: {PALETTE["text_main"]};
                background-color: {PALETTE["tab_gray_hover"]};
                border-color: {PALETTE["border_subtle"]};
            }}
            QPushButton#btnKofiFooter:pressed {{
                background-color: {PALETTE["btn_sec_pressed"]};
            }}
        """)

    def _on_open_kofi(self) -> None:
        """Opens the developer's Ko-fi support page in the default web browser."""
        QDesktopServices.openUrl(QUrl(KOFI_URL))

    @Slot(object)
    def _on_update_available(self, info):
        """Reveals the compact GitHub update pill beside the version footer when a newer stable release exists."""
        if not info or not getattr(info, "available", False) or not getattr(info, "release_url", ""):
            return
        self._pending_update_info = info
        self._pending_update_url = str(info.release_url)
        tag = str(getattr(info, "tag_name", "") or f"v{getattr(info, 'latest_version', '')}")
        self.btn_update_available.setText(f"Update {tag}")
        self.btn_update_available.setToolTip(
            f"New stable version {tag} available — click to download and install"
        )
        self.btn_update_available.setVisible(True)

    def _on_open_update_release(self):
        """Opens the clean in-app UpdateDialog for the latest stable GitHub Release."""
        if self._pending_update_info is not None:
            from ui.update_dialog import UpdateDialog
            dlg = UpdateDialog(
                self._pending_update_info,
                parent=self,
                font_title=self.font_title,
                font_heading=self.font_heading,
                font_body=self.font_body,
                on_open_github=self.controller.open_release_url,
                on_ready_to_install=self._apply_staged_update_and_restart,
            )
            dlg.exec()
            return
        if self._pending_update_url:
            self.controller.open_release_url(self._pending_update_url)

    def _apply_staged_update_and_restart(self, staged_update) -> None:
        """Applies a verified staged update and closes the window so the helper swaps & relaunches."""
        ok = self.controller.apply_staged_update(staged_update)
        if ok:
            self._is_closing = True
            self.close()
            app = QApplication.instance()
            if app is not None:
                app.quit()
            return
        QMessageBox.warning(
            self,
            "Update Not Installed",
            "The update could not be started, so nothing was changed.\n\n"
            "If Windows asked for permission, choose Yes and try again.",
        )

    def _on_manual_update_check(self) -> None:
        """Triggered from Settings -> General -> Check for Updates."""
        if hasattr(self, "settings_page"):
            self.settings_page.set_update_check_status("Checking...", enabled=False)
        self.controller.check_for_updates_manual_async(
            callback=lambda info: self.manual_update_check_signal.emit(info)
        )

    @Slot(object)
    def _on_manual_update_check_done(self, info) -> None:
        if getattr(self, "_is_closing", False):
            return
        if info is not None and getattr(info, "available", False):
            if hasattr(self, "settings_page"):
                self.settings_page.set_update_check_status(f"Update {info.tag_name}", enabled=True)
            self._on_update_available(info)
            self._on_open_update_release()
        elif info is not None:
            if hasattr(self, "settings_page"):
                self.settings_page.set_update_check_status("Up to date", enabled=True)
        else:
            if hasattr(self, "settings_page"):
                self.settings_page.set_update_check_status("Check Failed - Retry", enabled=True)

    # =========================================================================
    # LOCAL WEATHER BALLOON (OPT-IN VIA SETTINGS -> SHENANIGANS)
    # =========================================================================
    def _on_show_local_weather_toggled(self, enabled: bool) -> None:
        """Persists Settings -> Shenanigans -> Local Weather Balloon; only queries location/weather when turned ON."""
        val = bool(enabled)
        self.cfg["show_local_weather"] = val
        self._save_settings()
        self.setMinimumSize(920, 610 if val else 540)
        if hasattr(self, "weather_balloon") and self.weather_balloon is not None:
            self.weather_balloon.setVisible(val)
        if val:
            self._refresh_weather_async(manual=True)
        else:
            self._last_weather_fetch_ts = 0.0

    def _refresh_weather_async(self, manual: bool = False) -> None:
        """Fetches local city and current weather on a daemon thread ONLY when show_local_weather is enabled."""
        if (
            not bool(self.cfg.get("show_local_weather", False))
            or getattr(self, "_is_closing", False)
            or getattr(self, "_is_fetching_weather", False)
        ):
            return
        self._is_fetching_weather = True
        self._last_weather_fetch_ts = time.monotonic()
        if manual and hasattr(self, "weather_balloon") and self.weather_balloon is not None:
            self.weather_balloon.set_loading()

        import threading

        def _worker():
            try:
                from sensor.weather_service import fetch_local_weather
                data = fetch_local_weather(timeout=5.0)
            except Exception:
                data = None
            if not getattr(self, "_is_closing", False):
                try:
                    self.weather_updated_signal.emit(data)
                except RuntimeError:
                    pass

        threading.Thread(target=_worker, name="LocalWeatherFetch", daemon=True).start()

    @Slot(object)
    def _on_weather_updated(self, weather) -> None:
        self._is_fetching_weather = False
        if getattr(self, "_is_closing", False) or not bool(self.cfg.get("show_local_weather", False)):
            return
        if hasattr(self, "weather_balloon") and self.weather_balloon is not None:
            self.weather_balloon.set_weather(weather)

    # =========================================================================
    # PERIODIC TICK, PERSISTENCE & WINDOW LIFECYCLE
    # =========================================================================
    def _periodic_check(self):
        self.controller.periodic_check()
        if (
            bool(self.cfg.get("show_local_weather", False))
            and self.isVisible()
            and not self._is_fetching_weather
            and self._last_weather_fetch_ts > 0.0
            and (time.monotonic() - self._last_weather_fetch_ts) >= 900.0
        ):
            self._refresh_weather_async(manual=False)

    def _save_settings(self):
        if self.controller.save_settings() is False and not getattr(self, "_save_error_shown", False):
            self._save_error_shown = True
            box = QMessageBox(
                QMessageBox.Icon.Warning,
                "Settings Not Saved",
                "Your settings could not be written to disk and will be lost when the app closes.\n\n"
                "Check that the disk is not full and that config.json is not read-only.",
                QMessageBox.StandardButton.Ok,
                self,
            )
            box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            box.open()

    def closeEvent(self, event):
        if getattr(self, "_background_mode", False) and self._tray is not None and not self._quit_requested:
            # Background Mode: the X sends the menu to the tray; Quit lives in the tray menu
            event.ignore()
            self.hide()
            self._enter_background_idle()
            if not self._tray_hint_shown:
                self._tray_hint_shown = True
                self._tray_notify(
                    "Legacy PSCam is still running",
                    "It waits in the tray and starts tracking when Just Dance opens. Right-click the icon to quit.",
                )
            return
        self._is_closing = True
        self._bg_wake_pending = False
        if self._tray is not None:
            self._tray.hide()
        if hasattr(self, "play_space_wizard") and self.play_space_wizard is not None:
            self.play_space_wizard.stop_wizard()
        if hasattr(self, "timer_periodic") and self.timer_periodic is not None:
            self.timer_periodic.stop()
        if hasattr(self, "timer_device_readout") and self.timer_device_readout is not None:
            self.timer_device_readout.stop()
        self.controller.cleanup()
        event.accept()


def main():
    from ui import launch_app
    sys.exit(launch_app())


if __name__ == "__main__":
    main()
