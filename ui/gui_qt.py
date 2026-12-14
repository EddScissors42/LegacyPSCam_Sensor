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
import sys
from pathlib import Path
from typing import Optional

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

from PySide6.QtCore import Qt, QTimer, QSize, QPointF, Signal, Slot
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QComboBox, QFrame
)
from PySide6.QtGui import QPixmap, QIcon, QPainter, QPainterPath, QPen, QColor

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
    SettingBlock,
)
from ui.pages import UIPagesMixin, ExperimentalPage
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
    generate_mode_icons_pil,
    generate_status_icons_pil,
    generate_reload_icon_pil,
    tint_rgba_image_pil,
    get_dropdown_arrow_url,
)
from assets import (
    ICON_APP_ICO_PATH,
    ICON_PSCAMERA_PATH,
    ICON_ARROW_DOWN_PATH,
    ICON_INFO_PATH,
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
    pscam_reworked_status_signal = Signal(str, str)
    pscam_reworked_model_signal = Signal(str, str, int, str)
    ps4_driver_progress_signal = Signal(int, str)
    manual_update_check_signal = Signal(object)

    def __init__(
        self,
        parent=None,
        *args,
        auto_discover: bool = True,
        controller: Optional[SensorAppController] = None,
        cli_overrides: Optional[dict] = None,
        **kwargs,
    ):
        if parent is not None and not isinstance(parent, QWidget):
            parent = None
        super().__init__(parent)
        self.setWindowTitle(WINDOW_TITLE)
        self.resize(960, 640)
        self.setMinimumSize(920, 500)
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
            self.cfg["adaptive_infer_scale"] = (self.cfg["infer_quality_mode"] == "auto")
            self.cfg["infer_max_w"] = 320 if self.cfg["infer_quality_mode"] == "low" else 640
        self.is_adv_calib_open = False
        self._is_closing = False
        self._is_preparing_tracking = False
        self._is_festive_season = is_festive_holiday_season()
        self.calib_cards = {}
        self._reload_buttons = []

        # Apply persisted Light/Dark theme palette BEFORE loading icons or building widgets (prevents flash)
        apply_theme_palette(bool(self.cfg.get("dark_mode", False)))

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
        self.manual_update_check_signal.connect(self._on_manual_update_check_done)
        self.pre_tracking_validated_signal.connect(self._on_pre_tracking_validated)
        self.gpu_status_signal.connect(self._on_gpu_status_ready)
        self.pscam_reworked_status_signal.connect(self._on_pscam_reworked_status_ready)
        self.pscam_reworked_model_signal.connect(self._on_pscam_reworked_model_state)

        # Initial mode setup (already calls _update_pscam_status for camera modes)
        initial_mode = self.cfg.get("camera_mode", "pscam")
        self._set_mode(initial_mode, animate=False, persist=False)
        if initial_mode in ("ds4", "phone_ctrl"):
            self._update_pscam_status()
        self._update_start_button_state()

        if auto_discover:
            self._refresh_cameras_async()

            # Background MediaPipe pre-warming after the GUI window is already painted on screen
            QTimer.singleShot(350, self, self._prewarm_pose_engine_async)

            # Fast background camera pre-warming (400ms after GUI is visible)
            self._schedule_camera_warmup(400)

            # Non-blocking GitHub stable release check after startup settles
            QTimer.singleShot(1500, self, self.controller.check_for_updates_async)

            # Periodic non-blocking check (1000ms)
            self.timer_periodic = QTimer(self)
            self.timer_periodic.timeout.connect(self._periodic_check)
            self.timer_periodic.start(1000)

            # Fast UI readout timer for DualShock 4, PlayStation Move Emulator & Phone Camera (150ms)
            self.timer_device_readout = QTimer(self)
            self.timer_device_readout.timeout.connect(self._update_device_readout)
            self.timer_device_readout.start(150)
        else:
            self.timer_periodic = None
            self.timer_device_readout = None

    # =========================================================================
    # CONTROLLER DELEGATES & COMPATIBILITY PROPERTIES
    # =========================================================================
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
                info_rgb = (226, 232, 240) if dark else (29, 29, 31)
                p_info = tint_rgba_image_pil(ICON_INFO_PATH, color_rgb=info_rgb)
                self.pix_info = pil_to_qpixmap(p_info, dpr=1.0) if p_info is not None else QPixmap(str(ICON_INFO_PATH))
            else:
                self.pix_info = QPixmap()
        except Exception:
            self.pix_info = QPixmap()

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

        # Build Page 0 (Video), Page 1 (Tracking), Page 2 (DualShock 4) & Page 3 (Phone Controller)
        self._build_video_view()
        self._build_calib_view()
        self._build_ds4_view()
        self._build_phone_ctrl_view()

        action_layout, footer_layout = self._build_bottom_action_bar(self.content_widget)
        content_layout.addLayout(action_layout)
        content_layout.addLayout(footer_layout)

        master_layout.addWidget(self.content_widget, stretch=1)
        self.root_stack.addWidget(self.main_shell)

        # Root View 1: Full-Window Credits & Information Page
        from ui.credits_dialog import CreditsInfoPage
        self.credits_page = CreditsInfoPage(
            self.root_stack,
            font_title=self.font_title,
            font_heading=self.font_heading,
            font_body=self.font_body,
            on_back=self._close_credits_page,
            on_check_updates=self._on_manual_update_check,
        )
        self.root_stack.addWidget(self.credits_page)

        # Root View 2: Full-Window Experimental Page
        self.experimental_page = ExperimentalPage(
            self.root_stack,
            font_title=self.font_title,
            font_heading=self.font_heading,
            font_body=self.font_body,
            dark_mode_enabled=bool(self.cfg.get("dark_mode", False)),
            gpu_accel_enabled=bool(self.cfg.get("gpu_acceleration_enabled", False)),
            pscam_reworked_enabled=bool(self.cfg.get("pscam_reworked_enabled", False)),
            on_dark_mode_toggled=self._on_dark_mode_toggled,
            on_gpu_accel_toggled=self._on_gpu_accel_toggled,
            on_pscam_reworked_toggled=self._on_pscam_reworked_toggled,
            on_remove_pscam_reworked_models=self._on_remove_pscam_reworked_models,
            on_back=self._close_experimental_page,
        )
        self.root_stack.addWidget(self.experimental_page)

        # Enforce themed palette on all combobox popup views preserving their native style
        self._refresh_combobox_views()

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

        # Full-width Experimental button directly above Open Logs Folder + Info row
        self.btn_experimental = QPushButton("  Experimental", self.sidebar_frame)
        self.btn_experimental.setProperty("class", "btn_secondary")
        self.btn_experimental.setFixedHeight(38)
        self.btn_experimental.setToolTip("Experimental features & appearance")
        self.btn_experimental.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_experimental.setIcon(QIcon(self.pix_lab_inact))
        self.btn_experimental.setIconSize(QSize(16, 16))
        self.btn_experimental.clicked.connect(self._open_experimental_page)
        sidebar_layout.addWidget(self.btn_experimental)
        sidebar_layout.addSpacing(8)

        footer_row = QHBoxLayout()
        footer_row.setContentsMargins(0, 0, 0, 0)
        footer_row.setSpacing(8)

        self.btn_logs_folder = QPushButton("Open Logs Folder", self.sidebar_frame)
        self.btn_logs_folder.setProperty("class", "btn_secondary")
        self.btn_logs_folder.setFixedHeight(38)
        self.btn_logs_folder.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_logs_folder.clicked.connect(self._open_logs_folder)
        footer_row.addWidget(self.btn_logs_folder, 1, Qt.AlignmentFlag.AlignVCenter)

        self.btn_credits_info = QPushButton("", self.sidebar_frame)
        self.btn_credits_info.setProperty("class", "btn_secondary")
        self.btn_credits_info.setFixedSize(38, 38)
        self.btn_credits_info.setToolTip("Credits & Information")
        self.btn_credits_info.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_credits_info.clicked.connect(self._open_credits_dialog)
        footer_row.addWidget(self.btn_credits_info, 0)

        self._style_sidebar_footer_buttons()

        sidebar_layout.addLayout(footer_row)
        sidebar_layout.addSpacing(4)
        return self.sidebar_frame

    def _style_sidebar_footer_buttons(self) -> None:
        """Applies active theme styling and icons to sidebar Experimental, Logs, and Info buttons."""
        btn_bg = PALETTE["bg_sidebar_btn"]
        btn_hover = PALETTE["bg_sidebar_btn_hover"]
        text_css = (
            f"QPushButton {{ background-color: {btn_bg}; padding: 0px 12px; }}"
            f"QPushButton:hover {{ background-color: {btn_hover}; }}"
        )
        icon_css = (
            f"QPushButton {{ background-color: {btn_bg}; padding: 0px; }}"
            f"QPushButton:hover {{ background-color: {btn_hover}; }}"
        )
        if hasattr(self, "btn_experimental"):
            self.btn_experimental.setStyleSheet(text_css)
            if not self.pix_lab_inact.isNull():
                self.btn_experimental.setIcon(QIcon(self.pix_lab_inact))
                self.btn_experimental.setIconSize(QSize(16, 16))
        if hasattr(self, "btn_logs_folder"):
            self.btn_logs_folder.setStyleSheet(text_css)
        if hasattr(self, "btn_credits_info"):
            self.btn_credits_info.setStyleSheet(icon_css)
            if hasattr(self, "pix_info") and not self.pix_info.isNull():
                self.btn_credits_info.setText("")
                self.btn_credits_info.setIcon(QIcon(self.pix_info))
                self.btn_credits_info.setIconSize(QSize(18, 18))
            else:
                self.btn_credits_info.setText("i")

    def _open_credits_dialog(self) -> None:
        """Slides the full main window smoothly to the Credits & Information view."""
        if hasattr(self, "root_stack"):
            self.root_stack.slide_to_index(1)

    def _close_credits_page(self) -> None:
        """Slides back from Credits & Information to the main application view."""
        if hasattr(self, "root_stack"):
            self.root_stack.slide_to_index(0)

    def _open_experimental_page(self) -> None:
        """Slides the full main window smoothly to the Experimental view and refreshes GPU status off-thread."""
        if hasattr(self, "root_stack"):
            self.root_stack.slide_to_index(2)
        self._refresh_gpu_status_async(run_benchmark=bool(self.cfg.get("gpu_acceleration_enabled", False)))
        self._refresh_pscam_reworked_status_async()

    def _close_experimental_page(self) -> None:
        """Slides back from Experimental to the main application view."""
        if hasattr(self, "root_stack"):
            self.root_stack.slide_to_index(0)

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

    def _on_pscam_reworked_toggled(self, enabled: bool) -> None:
        """Persists PlayStation Camera — Reworked toggle and starts ONNX model download immediately when enabled."""
        val = bool(enabled)
        self.cfg["pscam_reworked_enabled"] = val
        self._save_settings()
        self._refresh_pscam_reworked_status_async(start_download_if_missing=val)

    def _on_remove_pscam_reworked_models(self) -> None:
        """Removes downloaded PlayStation Camera — Reworked ONNX models from %APPDATA% off the UI thread."""
        import threading
        if getattr(self, "_is_downloading_reworked_models", False):
            return
        self.cfg["pscam_reworked_enabled"] = False
        self._save_settings()
        if hasattr(self, "experimental_page"):
            self.experimental_page.set_pscam_reworked_checked(False)

        def _worker():
            try:
                from pose_backends.onnx_dml.model_manager import PSCamReworkedModelManager
                PSCamReworkedModelManager.remove_cached_models()
            except Exception as exc:
                print(f"[PSCAM-REWORKED] Failed to remove models: {exc}")
            self._refresh_pscam_reworked_status_async(start_download_if_missing=False)

        threading.Thread(target=_worker, daemon=True, name="PSCamReworkedRemove").start()

    def _refresh_pscam_reworked_status_async(self, *, start_download_if_missing: bool = False) -> None:
        """Probes DirectML / OpenCL FP16 GPU backend and optionally downloads ONNX models with live progress."""
        import threading
        enabled = bool(self.cfg.get("pscam_reworked_enabled", False))

        def _emit_status(tone: str, text: str) -> None:
            if not getattr(self, "_is_closing", False):
                try:
                    self.pscam_reworked_status_signal.emit(tone, text)
                except RuntimeError:
                    pass

        def _emit_model(state: str, text: str, pct: int = 0, step: str = "") -> None:
            if not getattr(self, "_is_closing", False):
                try:
                    self.pscam_reworked_model_signal.emit(state, text, int(pct), str(step))
                except RuntimeError:
                    pass

        def _worker():
            try:
                from pose_backends.onnx_dml.runtime import probe_directml_environment
                from pose_backends.onnx_dml.model_manager import PSCamReworkedModelManager

                info = probe_directml_environment()
                if not enabled:
                    _emit_status("neutral", f"Disabled • Detected: {info.provider_label}")
                elif info.ready_for_gpu:
                    _emit_status("ok", f"Active for PS4 Camera • {info.provider_label}")
                else:
                    _emit_status("warn", "No DirectML/OpenCL GPU found • Falls back to MediaPipe")

                if info.models_cached:
                    mb = PSCamReworkedModelManager.get_cached_size_mb()
                    _emit_model(
                        "installed",
                        f"GPU pose models installed ({mb:.1f} MB) — ready for PlayStation 4 Camera.",
                    )
                    return

                if start_download_if_missing and enabled:
                    if getattr(self, "_is_downloading_reworked_models", False):
                        return
                    self._is_downloading_reworked_models = True
                    try:
                        _emit_model(
                            "downloading",
                            "Downloading PlayStation Camera — Reworked models (~47 MB)...",
                            2,
                            "Preparing download...",
                        )
                        model_weights = {"rtmpose_halpe26": (0, 60, "RTMPose-m Halpe-26"), "yolox_tiny": (60, 100, "YOLOX-tiny")}

                        def _on_prog(m_key: str, dl_bytes: int, total_bytes: int):
                            lo, hi, label = model_weights.get(m_key, (0, 100, m_key))
                            frac = (float(dl_bytes) / float(total_bytes)) if total_bytes > 0 else 0.5
                            pct = int(lo + max(0.0, min(1.0, frac)) * (hi - lo))
                            dl_mb = dl_bytes / (1024.0 * 1024.0)
                            tot_str = f" / {total_bytes / (1024.0 * 1024.0):.1f} MB" if total_bytes > 0 else ""
                            _emit_model(
                                "downloading",
                                "Downloading PlayStation Camera — Reworked models...",
                                pct,
                                f"{label} — {dl_mb:.1f} MB{tot_str}",
                            )

                        pose_p, det_p = PSCamReworkedModelManager.ensure_all_models(
                            allow_download=True,
                            progress_cb=_on_prog,
                        )
                        if pose_p is not None and det_p is not None:
                            mb = PSCamReworkedModelManager.get_cached_size_mb()
                            _emit_model(
                                "installed",
                                f"GPU pose models installed ({mb:.1f} MB) — ready for PlayStation 4 Camera.",
                                100,
                                "Done",
                            )
                        else:
                            _emit_model(
                                "error",
                                "Download failed — check your internet connection and toggle again to retry.",
                            )
                    finally:
                        self._is_downloading_reworked_models = False
                else:
                    _emit_model(
                        "not_downloaded",
                        "Enabling this option automatically downloads the GPU pose models (~47 MB).",
                    )
            except Exception as exc:
                _emit_status("warn", f"Probe error: {exc}")

        threading.Thread(target=_worker, daemon=True, name="PSCamReworkedProbe").start()

    @Slot(str, str)
    def _on_pscam_reworked_status_ready(self, tone: str, text: str) -> None:
        if hasattr(self, "experimental_page"):
            self.experimental_page.set_pscam_reworked_status(tone, text)

    @Slot(str, str, int, str)
    def _on_pscam_reworked_model_state(self, state: str, text: str, pct: int, step: str) -> None:
        if hasattr(self, "experimental_page"):
            self.experimental_page.set_pscam_reworked_model_state(state, text, pct, step)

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
        if hasattr(self, "credits_page"):
            self.credits_page.refresh_theme()
        if hasattr(self, "experimental_page"):
            self.experimental_page.set_dark_mode_checked(bool(dark_mode))
            self.experimental_page.refresh_theme()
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
        footer_layout.addStretch()
        footer_layout.addWidget(self.btn_update_available)
        footer_layout.addWidget(self.lbl_version)
        return self.bottom_action_layout, footer_layout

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

    def _on_manual_update_check(self) -> None:
        """Triggered from Credits -> Check for Updates."""
        if hasattr(self, "credits_page"):
            self.credits_page.set_update_check_status("Checking...", enabled=False)
        self.controller.check_for_updates_manual_async(
            callback=lambda info: self.manual_update_check_signal.emit(info)
        )

    @Slot(object)
    def _on_manual_update_check_done(self, info) -> None:
        if getattr(self, "_is_closing", False):
            return
        if info is not None and getattr(info, "available", False):
            if hasattr(self, "credits_page"):
                self.credits_page.set_update_check_status(f"Update {info.tag_name}", enabled=True)
            self._on_update_available(info)
            self._on_open_update_release()
        elif info is not None:
            if hasattr(self, "credits_page"):
                self.credits_page.set_update_check_status("Up to date", enabled=True)
        else:
            if hasattr(self, "credits_page"):
                self.credits_page.set_update_check_status("Check for Updates", enabled=True)

    # =========================================================================
    # PERIODIC TICK, PERSISTENCE & WINDOW LIFECYCLE
    # =========================================================================
    def _periodic_check(self):
        self.controller.periodic_check()

    def _save_settings(self):
        self.controller.save_settings()

    def closeEvent(self, event):
        self._is_closing = True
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
