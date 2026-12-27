"""
Camera, Mode & Tab Navigation Handlers Mixin for Legacy PSCam Sensor Qt 6 GUI.
Encapsulates device/tab availability, PlayStation 4 Camera state transitions,
Webcam discovery/presets, camera orientation, and display option events.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from PySide6 import QtCore
from PySide6.QtCore import Qt, Slot
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QMessageBox

from sensor.camera_manager import CameraManager
from sensor.config_manager import (
    parse_preset,
    PRESETS_PSCAM,
    PRESETS_WEBCAM,
    PRESETS_PHONE_CAM,
)
from sensor.platform_support import CAPABILITIES as _PLATFORM_CAPS
from skalitz.kinematics.play_space_calibrator import play_space_calibration_enabled as _play_space_enabled
from ui.controllers.app_controller import SensorAppController
from ui.theme import PALETTE

# Cursor keys returned by SensorAppController.start_button_state
_START_CURSORS = {
    "pointing": Qt.CursorShape.PointingHandCursor,
    "forbidden": Qt.CursorShape.ForbiddenCursor,
    "wait": Qt.CursorShape.WaitCursor,
}

if TYPE_CHECKING:
    from PySide6.QtCore import SignalInstance
    from PySide6.QtGui import QPixmap
    from PySide6.QtWidgets import QCheckBox, QComboBox, QFrame, QLabel, QProgressBar, QPushButton

    from ui.pages import SettingsPage
    from ui.widgets import DeviceNavCard, SlidingStackedWidget


def _is_dir(path: str) -> bool:
    """Like os.path.isdir: any OSError or ValueError means not a folder (Path.is_dir raises some of them)."""
    try:
        return Path(path).is_dir()
    except (OSError, ValueError):
        return False


class UICameraHandlersMixin:
    """Mixin handling mode switching, tab gating, PS4 Camera state and driver (install, and the
    Settings -> General info/folder/repair/uninstall actions), and Webcam controls.

    Host methods it calls: `_save_settings`, `_schedule_camera_warmup`, `_cancel_camera_warmup`
    (LegacySensorQtGUI); `_ensure_phone_cam_server_started`, `_start_phone_cam_server_async`,
    `_refresh_phone_cam_qr` (UIPhoneHandlersMixin); `_start_phone_ctrl_server_async`,
    `_update_phone_ctrl_status` (UIPhoneCtrlHandlersMixin); `_update_ds4_ui_readout`,
    `_update_phone_cam_status` (UIDeviceReadoutMixin); `_try_background_wake`, and behind hasattr
    guards `_update_2p_warning_ui`, `_refresh_play_space_calib_ui`, `_sync_background_webcam_hold`
    (UITrackingHandlersMixin).
    """

    # Host contract. Annotations only: no class attribute is created, so every hasattr() guard
    # below behaves the same on the full window and on the partial windows the tests build.
    # Always present after LegacySensorQtGUI.__init__ / _build_ui (read directly):
    cfg: dict
    controller: SensorAppController
    font_heading: str
    font_body: str
    camera_list: list
    _is_refreshing_cams: bool
    stacked_view: SlidingStackedWidget
    btn_tab_video: QPushButton
    btn_tab_calib: QPushButton
    card_pscam: DeviceNavCard
    card_webcam: DeviceNavCard
    cb_cameras: QComboBox
    display_card: QFrame
    pscam_card: QFrame
    pscam_disconnected_box: QFrame
    webcam_card: QFrame
    webcam_disconnected_box: QFrame
    lbl_pscam_icon: QLabel
    lbl_pscam_conn_title: QLabel
    lbl_pscam_info: QLabel
    lbl_pscam_ready_info: QLabel
    lbl_webcam_icon: QLabel
    lbl_webcam_conn_title: QLabel
    lbl_webcam_info: QLabel
    btn_refresh_webcam: QPushButton
    pix_gear_act: QPixmap
    pix_gear_inact: QPixmap
    pix_slid_act: QPixmap
    pix_slid_inact: QPixmap
    pix_slid_disabled: QPixmap
    pix_ctrl_act: QPixmap
    pix_ctrl_inact: QPixmap
    pix_status_ok: QPixmap
    pix_status_warn: QPixmap
    pix_status_err: QPixmap
    ps4_driver_install_done_signal: SignalInstance
    ps4_driver_info_signal: SignalInstance
    ps4_driver_manage_done_signal: SignalInstance
    # Optional (only read behind hasattr/getattr guards):
    is_tracking_active: bool
    _is_preparing_tracking: bool
    _is_closing: bool
    _background_mode: bool
    _bg_wake_pending: bool
    btn_start: QPushButton
    btn_bottom_disconnect_phone: QPushButton
    btn_install_ps4_driver: QPushButton
    btn_refresh: QPushButton
    btn_tab_room_calib: QPushButton
    btn_tab_controller: QPushButton
    card_phone_cam: DeviceNavCard
    card_phone_ctrl: DeviceNavCard
    card_ds4: DeviceNavCard
    cb_res: QComboBox
    cb_fps: QComboBox
    cb_preset: QComboBox
    cb_phone_res: QComboBox
    cb_phone_fps: QComboBox
    chk_hud: QCheckBox
    icon_reload: Any
    phone_cam_card: QFrame
    phone_cam_disconnected_box: QFrame
    pix_phone_tab_act: QPixmap
    pix_phone_tab_inact: QPixmap
    pix_room_calib_act: QPixmap
    pix_room_calib_inact: QPixmap
    ps4_driver_progress_box: QFrame
    ps4_driver_progress_bar: QProgressBar
    lbl_ps4_driver_step: QLabel
    lbl_ps4_driver_pct: QLabel
    ps4_driver_progress_signal: SignalInstance
    settings_page: SettingsPage
    # Owned state:
    active_tab: str
    _current_pscam_state: str
    _is_installing_ps4_driver: bool  # lazy: first set by _install_ps4_driver_async

    def is_camera_accessible(self) -> bool:
        """Returns True if the currently selected camera device is connected and accessible."""
        return self.controller.camera.is_camera_accessible(self.cfg.get("camera_mode", "pscam"))

    def is_device_ready_for_tracking(self, mode: Optional[str] = None) -> bool:
        """Returns True if the peripheral/camera corresponding to the active mode is connected and ready."""
        m = mode or self.cfg.get("camera_mode", "pscam")
        if m == "ds4":
            try:
                st = self.controller.devices.get_ds4_readout()
                return bool(st.get("is_connected", False))
            except Exception:
                return False
        elif m == "pscam":
            return (getattr(self, "_current_pscam_state", "DISCONNECTED") == "READY")
        elif m == "phone_ctrl":
            try:
                st = self.controller.devices.get_phone_ctrl_status()
                return bool(st.get("connected", False) and st.get("sensors_active", False))
            except Exception:
                return False
        elif m == "phone_cam":
            try:
                st = self.controller.devices.get_phone_cam_status()
                return bool(st.get("is_connected", False))
            except Exception:
                return False
        else:  # webcam
            cams = getattr(self, "camera_list", [])
            webcams = [c for c in cams if not c.is_pscam]
            if not webcams and not any(c.is_pscam for c in cams):
                webcams = cams
            return len(webcams) > 0

    def _update_start_button_state(self):
        """
        Dynamically updates the enabled state, text, cursor and tooltip of the primary CTA
        button (btn_start) based on whether tracking is currently active and whether the
        hardware/stream required for the active mode is fully connected and ready.
        The decision itself lives in SensorAppController.start_button_state.
        """
        if not hasattr(self, "btn_start"):
            return

        tracking = bool(getattr(self, "is_tracking_active", False))
        preparing = bool(getattr(self, "_is_preparing_tracking", False))
        idle = not (tracking or preparing)
        mode = self.cfg.get("camera_mode", "pscam") if idle else ""
        ready = False
        pctrl_connected = False
        if idle:
            ready = self.is_device_ready_for_tracking(mode)
            if mode == "phone_ctrl":
                try:
                    pctrl_connected = bool(self.controller.devices.get_phone_ctrl_status().get("connected", False))
                except Exception:
                    pctrl_connected = False

        state = SensorAppController.start_button_state(
            mode,
            ready=ready,
            tracking_active=tracking,
            preparing=preparing,
            has_preview_window=bool(_PLATFORM_CAPS.opencv_window_thread) if tracking else True,
            phone_ctrl_connected=pctrl_connected,
            unified_webapp=bool(self.cfg.get("webapp_controller_enabled", True)) if mode == "phone_cam" else False,
        )
        self._apply_start_button_state(state)

    def _apply_start_button_state(self, state: dict) -> None:
        """Applies a SensorAppController.start_button_state() dict, key by key, in its order."""
        btn = self.btn_start
        for key, value in state.items():
            if key == "text":
                btn.setText(value)
            elif key == "enabled":
                btn.setEnabled(value)
            elif key == "visible":
                btn.setVisible(value)
            elif key == "cursor":
                btn.setCursor(_START_CURSORS[value])
            elif key == "tooltip":
                btn.setToolTip(value)
            elif key == "show_disconnect" and hasattr(self, "btn_bottom_disconnect_phone"):
                self.btn_bottom_disconnect_phone.setVisible(value)

    def _disabled_tab_css(self) -> str:
        return f"""
            QPushButton {{
                background-color: transparent;
                color: {PALETTE["text_dim"]};
                font-family: '{self.font_heading}', sans-serif;
                font-size: 12px;
                font-weight: 600;
                border: 1px solid transparent;
                border-radius: 10px;
            }}
        """

    def _update_tab_availability(self):
        """Disables and grays out the Tracking tab when the camera is not connected/accessible."""
        is_unified_phone = (
            self.cfg.get("camera_mode") == "phone_cam"
            and bool(self.cfg.get("webapp_controller_enabled", True))
        )
        if is_unified_phone:
            if hasattr(self, "btn_tab_calib"):
                self.btn_tab_calib.setVisible(False)
            if self.active_tab == "calib":
                self._switch_tab("video")
            return
        accessible = self.is_camera_accessible()
        if not accessible:
            self.btn_tab_calib.setEnabled(False)
            self.btn_tab_calib.setCursor(Qt.CursorShape.ForbiddenCursor)
            if self.active_tab == "calib":
                fallback = "controller" if self.cfg.get("camera_mode") in ("ds4", "phone_ctrl") else "video"
                self._switch_tab(fallback)
            else:
                self.btn_tab_calib.setStyleSheet(self._disabled_tab_css())
                self.btn_tab_calib.setIcon(QIcon(self.pix_slid_disabled))
        else:
            self.btn_tab_calib.setEnabled(True)
            self.btn_tab_calib.setCursor(Qt.CursorShape.PointingHandCursor)
            self._apply_tab_styles(self.active_tab)

    def _apply_tab_styles(self, tab_id: str):
        act_css = f"""
            QPushButton {{
                background-color: {PALETTE["tab_gray_act"]};
                color: {PALETTE["text_main"]};
                font-family: '{self.font_heading}', sans-serif;
                font-size: 12px;
                font-weight: 600;
                border: 1px solid {PALETTE["tab_gray_border"]};
                border-radius: 10px;
            }}
        """
        inact_css = f"""
            QPushButton {{
                background-color: transparent;
                color: {PALETTE["text_muted"]};
                font-family: '{self.font_heading}', sans-serif;
                font-size: 12px;
                font-weight: 600;
                border: 1px solid transparent;
                border-radius: 10px;
            }}
            QPushButton:hover {{
                background-color: {PALETTE["tab_gray_hover"]};
                color: {PALETTE["text_main"]};
            }}
        """
        accessible = self.is_camera_accessible()

        # Video / Phone Tab
        is_unified_webapp = (
            self.cfg.get("camera_mode") == "phone_cam"
            and bool(self.cfg.get("webapp_controller_enabled", True))
        )
        if is_unified_webapp:
            self.btn_tab_video.setText("  Phone")
            self.btn_tab_video.setFixedSize(116, 42)
            tab_pix_act = getattr(self, "pix_phone_tab_act", self.pix_gear_act)
            tab_pix_inact = getattr(self, "pix_phone_tab_inact", self.pix_gear_inact)
        else:
            self.btn_tab_video.setText("  Video Settings")
            self.btn_tab_video.setFixedSize(148, 42)
            tab_pix_act = self.pix_gear_act
            tab_pix_inact = self.pix_gear_inact

        if tab_id == "video":
            self.btn_tab_video.setStyleSheet(act_css)
            self.btn_tab_video.setIcon(QIcon(tab_pix_act))
        else:
            self.btn_tab_video.setStyleSheet(inact_css)
            self.btn_tab_video.setIcon(QIcon(tab_pix_inact))

        # Calibration / Tracking Tab (Access-Gated)
        if not accessible:
            self.btn_tab_calib.setEnabled(False)
            self.btn_tab_calib.setCursor(Qt.CursorShape.ForbiddenCursor)
            self.btn_tab_calib.setStyleSheet(self._disabled_tab_css())
            self.btn_tab_calib.setIcon(QIcon(self.pix_slid_disabled))
        else:
            self.btn_tab_calib.setEnabled(True)
            self.btn_tab_calib.setCursor(Qt.CursorShape.PointingHandCursor)
            if tab_id == "calib":
                self.btn_tab_calib.setStyleSheet(act_css)
                self.btn_tab_calib.setIcon(QIcon(self.pix_slid_act))
            else:
                self.btn_tab_calib.setStyleSheet(inact_css)
                self.btn_tab_calib.setIcon(QIcon(self.pix_slid_inact))

        # Room Calibration Tab (PlayStation Camera & Webcam modes)
        if hasattr(self, "btn_tab_room_calib"):
            if tab_id == "room_calib":
                self.btn_tab_room_calib.setStyleSheet(act_css)
                self.btn_tab_room_calib.setIcon(QIcon(getattr(self, "pix_room_calib_act", self.pix_slid_act)))
            else:
                self.btn_tab_room_calib.setStyleSheet(inact_css)
                self.btn_tab_room_calib.setIcon(QIcon(getattr(self, "pix_room_calib_inact", self.pix_slid_inact)))

        # Controller Settings Tab (DualShock 4 Mode)
        if hasattr(self, "btn_tab_controller"):
            if tab_id == "controller":
                self.btn_tab_controller.setStyleSheet(act_css)
                self.btn_tab_controller.setIcon(QIcon(self.pix_ctrl_act))
            else:
                self.btn_tab_controller.setStyleSheet(inact_css)
                self.btn_tab_controller.setIcon(QIcon(self.pix_ctrl_inact))

    def _switch_tab(self, tab_id: str, animate: bool = True):
        if tab_id == "calib" and (
            not self.is_camera_accessible()
            or (
                self.cfg.get("camera_mode") == "phone_cam"
                and bool(self.cfg.get("webapp_controller_enabled", True))
            )
        ):
            return
        if tab_id == "room_calib" and (
            self.cfg.get("camera_mode") not in ("pscam", "webcam") or not _play_space_enabled()
        ):
            return
        target_idx = 0
        if tab_id == "calib":
            target_idx = 1
        elif tab_id == "controller":
            target_idx = 3 if self.cfg.get("camera_mode") == "phone_ctrl" else 2
        elif tab_id == "room_calib":
            target_idx = 4

        if self.active_tab == tab_id and self.stacked_view.currentIndex() == target_idx:
            return
        self.active_tab = tab_id
        self._apply_tab_styles(tab_id)

        if animate:
            self.stacked_view.slide_to_index(target_idx)
        else:
            self.stacked_view.setCurrentIndex(target_idx)
        if tab_id == "video":
            self._update_video_view_visibility()
        elif tab_id == "room_calib":
            self._refresh_play_space_calib_ui()

    def _set_mode(self, mode: str, animate: bool = True, persist: bool = True):
        self.cfg["camera_mode"] = mode
        self._update_sidebar_buttons()
        if hasattr(self, "_update_2p_warning_ui"):
            self._update_2p_warning_ui()
        if mode == "ds4":
            if hasattr(self, "btn_tab_video"):
                self.btn_tab_video.setVisible(False)
            if hasattr(self, "btn_tab_room_calib"):
                self.btn_tab_room_calib.setVisible(False)
            if hasattr(self, "btn_tab_calib"):
                self.btn_tab_calib.setVisible(False)
            if hasattr(self, "btn_tab_controller"):
                self.btn_tab_controller.setVisible(True)
            self._switch_tab("controller", animate=animate)
            if hasattr(self, "btn_start"):
                self.btn_start.setText("START CONTROLLER (DS4)")
            self._cancel_camera_warmup(sync=False)
            self._update_ds4_ui_readout()
            def _connect_done(_ok):
                try:
                    QtCore.QMetaObject.invokeMethod(self, "_finish_ds4_reconnect", Qt.ConnectionType.QueuedConnection)
                except (RuntimeError, Exception):
                    pass
            self.controller.devices.connect_ds4_async(callback=_connect_done)
        elif mode == "phone_ctrl":
            if hasattr(self, "btn_tab_video"):
                self.btn_tab_video.setVisible(False)
            if hasattr(self, "btn_tab_room_calib"):
                self.btn_tab_room_calib.setVisible(False)
            if hasattr(self, "btn_tab_calib"):
                self.btn_tab_calib.setVisible(False)
            if hasattr(self, "btn_tab_controller"):
                self.btn_tab_controller.setVisible(True)
            self._switch_tab("controller", animate=animate)
            if hasattr(self, "btn_start"):
                self.btn_start.setText("START PHONE CONTROLLER")
            self._cancel_camera_warmup(sync=False)
            self._start_phone_ctrl_server_async()
            self._update_phone_ctrl_status()
        else:
            if hasattr(self, "btn_tab_controller"):
                self.btn_tab_controller.setVisible(False)
            if hasattr(self, "btn_tab_video"):
                self.btn_tab_video.setVisible(True)
            if hasattr(self, "btn_tab_room_calib"):
                self.btn_tab_room_calib.setVisible(mode in ("pscam", "webcam") and _play_space_enabled())
            if hasattr(self, "btn_tab_calib"):
                is_unified_phone = (
                    mode == "phone_cam" and bool(self.cfg.get("webapp_controller_enabled", True))
                )
                self.btn_tab_calib.setVisible(not is_unified_phone)
            if mode == "phone_cam":
                self._cancel_camera_warmup(sync=False)
                if self.controller.devices.is_phone_cam_server_running():
                    self._ensure_phone_cam_server_started()
                    self._refresh_phone_cam_qr()
                    self._update_phone_cam_status()
                else:
                    self._start_phone_cam_server_async()
            else:
                # Background Mode keeps every camera closed (the controller refuses the warm-up)
                self._schedule_camera_warmup(300)
            self._refresh_presets()
            self._update_camera_dropdown_for_mode()
            self._update_pscam_status()
            self._update_video_view_visibility()
            self._switch_tab("video")
            if hasattr(self, "btn_start"):
                self.btn_start.setText("START TRACKING")
        # _switch_tab() returns early when the tab is unchanged, but its label depends on the mode
        self._apply_tab_styles(self.active_tab)
        self._update_start_button_state()
        if getattr(self, "_background_mode", False) and hasattr(self, "_sync_background_webcam_hold"):
            self._sync_background_webcam_hold()
        if persist:
            self._save_settings()

    def _update_sidebar_buttons(self):
        mode = self.cfg.get("camera_mode", "pscam")
        self.card_pscam.set_active(mode == "pscam")
        self.card_webcam.set_active(mode == "webcam")
        if hasattr(self, "card_phone_cam"):
            self.card_phone_cam.set_active(mode == "phone_cam")
        if hasattr(self, "card_phone_ctrl"):
            self.card_phone_ctrl.set_active(mode == "phone_ctrl")
        if hasattr(self, "card_ds4"):
            self.card_ds4.set_active(mode == "ds4")

    def _update_video_view_visibility(self):
        """
        State-aware visibility controller:
        - When DISCONNECTED: The balloon (and QR Code for Phone Camera) is the ONLY THING displayed.
        - When CONNECTED: The balloon/QR disappears; the options card and Additional Display Options are displayed.
        """
        mode = self.cfg.get("camera_mode", "pscam")
        cams = getattr(self, "camera_list", [])

        if hasattr(self, "phone_cam_disconnected_box"):
            self.phone_cam_disconnected_box.setVisible(False)
        if hasattr(self, "phone_cam_card"):
            self.phone_cam_card.setVisible(False)

        if mode == "pscam":
            self.webcam_disconnected_box.setVisible(False)
            self.webcam_card.setVisible(False)

            is_ready = (self._current_pscam_state == "READY")
            if not is_ready:
                self.pscam_card.setVisible(False)
                self.display_card.setVisible(False)
                self.pscam_disconnected_box.setVisible(True)
            else:
                self.pscam_disconnected_box.setVisible(False)
                self.pscam_card.setVisible(True)
                self.display_card.setVisible(True)
        elif mode == "phone_cam":
            self.pscam_disconnected_box.setVisible(False)
            self.pscam_card.setVisible(False)
            self.webcam_disconnected_box.setVisible(False)
            self.webcam_card.setVisible(False)

            is_unified = bool(self.cfg.get("webapp_controller_enabled", True))
            is_phone_conn = bool(self.controller.devices.get_phone_cam_status().get("is_connected", False))
            if is_unified:
                # Keep QR Code card always visible in Phone WebApp mode (6 slots appear beside it on connect)
                if hasattr(self, "phone_cam_card"):
                    self.phone_cam_card.setVisible(False)
                self.display_card.setVisible(False)
                if hasattr(self, "phone_cam_disconnected_box"):
                    self.phone_cam_disconnected_box.setVisible(True)
            elif not is_phone_conn:
                if hasattr(self, "phone_cam_card"):
                    self.phone_cam_card.setVisible(False)
                self.display_card.setVisible(False)
                if hasattr(self, "phone_cam_disconnected_box"):
                    self.phone_cam_disconnected_box.setVisible(True)
            else:
                if hasattr(self, "phone_cam_disconnected_box"):
                    self.phone_cam_disconnected_box.setVisible(False)
                if hasattr(self, "phone_cam_card"):
                    self.phone_cam_card.setVisible(True)
                self.display_card.setVisible(True)
        else:
            self.pscam_disconnected_box.setVisible(False)
            self.pscam_card.setVisible(False)

            webcams = [c for c in cams if not c.is_pscam]
            if not webcams and not any(c.is_pscam for c in cams):
                webcams = cams

            if not webcams and not self._is_refreshing_cams:
                self.webcam_card.setVisible(False)
                self.display_card.setVisible(False)
                self.webcam_disconnected_box.setVisible(True)
            elif webcams:
                self.webcam_disconnected_box.setVisible(False)
                self.webcam_card.setVisible(True)
                self.display_card.setVisible(True)

        self._update_tab_availability()
        self._update_start_button_state()
        if hasattr(self, "_refresh_play_space_calib_ui"):
            self._refresh_play_space_calib_ui()

    def _refresh_presets(self):
        mode = self.cfg.get("camera_mode", "pscam")
        if mode == "pscam":
            presets = PRESETS_PSCAM
            current = self.cfg.get("pscam_preset", presets[0])
        elif mode == "phone_cam":
            presets = PRESETS_PHONE_CAM
            current = self.cfg.get("phone_cam_preset", presets[0])
        else:
            presets = PRESETS_WEBCAM
            current = self.cfg.get("webcam_preset", presets[0])
        w, h, fps = parse_preset(current)
        res_str = f"{w}x{h}"
        fps_str = f"{fps} FPS"

        if hasattr(self, "cb_phone_res") and hasattr(self, "cb_phone_fps"):
            p_w, p_h, p_fps = parse_preset(self.cfg.get("phone_cam_preset", PRESETS_PHONE_CAM[0]))
            self.cb_phone_res.blockSignals(True)
            self.cb_phone_fps.blockSignals(True)
            idx_pr = self.cb_phone_res.findText(f"{p_w}x{p_h}", Qt.MatchFlag.MatchStartsWith)
            self.cb_phone_res.setCurrentIndex(max(0, idx_pr))
            idx_pf = self.cb_phone_fps.findText(f"{p_fps} FPS", Qt.MatchFlag.MatchStartsWith)
            self.cb_phone_fps.setCurrentIndex(max(0, idx_pf))
            self.cb_phone_res.blockSignals(False)
            self.cb_phone_fps.blockSignals(False)

        if hasattr(self, "cb_res") and hasattr(self, "cb_fps"):
            self.cb_res.blockSignals(True)
            self.cb_fps.blockSignals(True)
            idx_r = self.cb_res.findText(res_str, Qt.MatchFlag.MatchStartsWith)
            self.cb_res.setCurrentIndex(max(0, idx_r))
            idx_f = self.cb_fps.findText(fps_str, Qt.MatchFlag.MatchStartsWith)
            self.cb_fps.setCurrentIndex(max(0, idx_f))
            self.cb_res.blockSignals(False)
            self.cb_fps.blockSignals(False)

        if hasattr(self, "cb_preset"):
            self.cb_preset.blockSignals(True)
            self.cb_preset.clear()
            self.cb_preset.addItems(presets)
            idx = self.cb_preset.findText(current)
            self.cb_preset.setCurrentIndex(max(0, idx))
            self.cb_preset.blockSignals(False)

    def _update_camera_dropdown_for_mode(self):
        mode = self.cfg.get("camera_mode", "pscam")
        cams = getattr(self, "camera_list", [])

        if self._is_refreshing_cams and not cams:
            msg = "Searching for PlayStation®Camera..." if mode == "pscam" else "Searching for webcams..."
            self.cb_cameras.blockSignals(True)
            self.cb_cameras.clear()
            self.cb_cameras.addItem(msg)
            self.cb_cameras.blockSignals(False)
            if mode == "webcam":
                self.lbl_webcam_conn_title.setText("Searching for webcams...")
                self.lbl_webcam_info.setText("Scanning USB video capture devices...")
                if hasattr(self, "btn_refresh_webcam"):
                    self.btn_refresh_webcam.setEnabled(False)
                    self.btn_refresh_webcam.setText("Searching...")
            self._update_video_view_visibility()
            return

        if mode in ("phone_cam", "phone_ctrl", "ds4"):
            self._update_video_view_visibility()
            return

        if mode == "pscam":
            ps_cams = [c for c in cams if c.is_pscam]
            if ps_cams:
                self.cfg["camera_index"] = ps_cams[0].index
            elif not cams:
                pass
            else:
                self.cfg["camera_index"] = -1
        else:
            webcams = [c for c in cams if not c.is_pscam]
            if not webcams and not any(c.is_pscam for c in cams):
                webcams = cams

            self.cb_cameras.blockSignals(True)
            self.cb_cameras.clear()
            if webcams:
                for c in webcams:
                    self.cb_cameras.addItem(str(c))
                # `camera_index` is shared with PlayStation Camera mode, which overwrites it
                saved_idx = int(self.cfg.get("webcam_index", -1))
                current_idx = saved_idx if saved_idx >= 0 else self.cfg.get("camera_index", 0)
                selected_idx = 0
                for i, c in enumerate(webcams):
                    if c.index == current_idx:
                        selected_idx = i
                        self.cfg["webcam_index"] = c.index
                        break
                self.cb_cameras.setCurrentIndex(selected_idx)
                self.cfg["camera_index"] = webcams[selected_idx].index
            else:
                self.lbl_webcam_icon.setPixmap(self.pix_status_err)
                self.lbl_webcam_conn_title.setText("Webcam not connected")
                self.lbl_webcam_info.setText("Camera disconnected from USB Port")
                self.btn_refresh_webcam.setEnabled(True)
                self.btn_refresh_webcam.setText("Search for Webcams")
                self.cb_cameras.addItem("No webcam found")
                self.cfg["camera_index"] = -1
            self.cb_cameras.blockSignals(False)

        self._update_video_view_visibility()

    def _update_pscam_status(self):
        info = self.controller.camera.get_ps4_state()
        self._apply_pscam_state(info)

    def _apply_pscam_state(self, ps4_info: dict):
        state = ps4_info.get("state", "DISCONNECTED")
        self._current_pscam_state = state

        if state == "NOT_INSTALLED":
            self.lbl_pscam_icon.setPixmap(self.pix_status_warn)
            self.lbl_pscam_conn_title.setText("PlayStation Camera driver not installed")
            self.lbl_pscam_info.setText(
                "Install the native WinUSB driver to connect your PlayStation 4 Camera at 60 FPS."
            )
            self.lbl_pscam_info.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 11px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
            )
            if hasattr(self, "btn_install_ps4_driver"):
                self.btn_install_ps4_driver.setText("Install PlayStation Camera Driver")
                self.btn_install_ps4_driver.setEnabled(not getattr(self, "_is_installing_ps4_driver", False))
                self.btn_install_ps4_driver.setVisible(True)

        elif state == "DISCONNECTED":
            self.lbl_pscam_icon.setPixmap(self.pix_status_err)
            self.lbl_pscam_conn_title.setText("PlayStation Camera not connected")
            self.lbl_pscam_info.setText("Plug your camera into a USB 3.0 port using an AUX adapter.")
            self.lbl_pscam_info.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 11px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
            )
            if hasattr(self, "btn_install_ps4_driver"):
                self.btn_install_ps4_driver.setVisible(False)

        elif state == "DRIVER_STOPPED":
            self.lbl_pscam_icon.setPixmap(self.pix_status_warn)
            self.lbl_pscam_conn_title.setText("PlayStation Camera detected — Driver required")
            self.lbl_pscam_info.setText(
                "Camera found on USB, but the native WinUSB driver is not associated yet."
            )
            self.lbl_pscam_info.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 11px; color: {PALETTE['ps_blue']}; background: transparent; border: none;"
            )
            if hasattr(self, "btn_install_ps4_driver"):
                self.btn_install_ps4_driver.setText("Install / Repair WinUSB Driver")
                self.btn_install_ps4_driver.setEnabled(not getattr(self, "_is_installing_ps4_driver", False))
                self.btn_install_ps4_driver.setVisible(True)

        elif state in ("BOOTLOADER_UPLOADING", "WAITING_VCAM"):
            self.lbl_pscam_icon.setPixmap(self.pix_status_warn)
            self.lbl_pscam_conn_title.setText("Setting up PlayStation Camera")
            self.lbl_pscam_info.setText("Camera found — uploading firmware & getting your 60 FPS video stream ready...")
            self.lbl_pscam_info.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 11px; color: {PALETTE['ps_blue']}; background: transparent; border: none;"
            )
            if hasattr(self, "btn_install_ps4_driver"):
                self.btn_install_ps4_driver.setVisible(False)

        elif state == "READY":
            self.lbl_pscam_icon.setPixmap(self.pix_status_ok)
            self.lbl_pscam_conn_title.setText("PlayStation Camera connected")
            self.lbl_pscam_ready_info.setText("Connected")
            if hasattr(self, "btn_install_ps4_driver"):
                self.btn_install_ps4_driver.setVisible(False)

        self._update_video_view_visibility()
        if state == "READY" and getattr(self, "_bg_wake_pending", False) and self.cfg.get("camera_mode") == "pscam":
            self._try_background_wake()

    def _refresh_cameras(self):
        self._refresh_cameras_async()

    def _refresh_cameras_async(self, only_if_changed: bool = False):
        cam = self.controller.camera
        started = cam.refresh_cameras_if_changed() if only_if_changed else cam.refresh_cameras_async()
        if not started:
            return
        if hasattr(self, "btn_refresh"):
            self.btn_refresh.setEnabled(False)
            self.btn_refresh.setIcon(QIcon())
            self.btn_refresh.setText("…")
        if hasattr(self, "btn_refresh_webcam"):
            self.btn_refresh_webcam.setEnabled(False)
            self.btn_refresh_webcam.setText("Searching...")

    @Slot(list)
    def _on_cameras_refreshed(self, cams):
        if getattr(self, "_is_closing", False):
            return
        self.camera_list = cams
        if hasattr(self, "btn_refresh"):
            self.btn_refresh.setEnabled(True)
            self.btn_refresh.setText("")
            self.btn_refresh.setIcon(getattr(self, "icon_reload", QIcon()))
        if hasattr(self, "btn_refresh_webcam"):
            self.btn_refresh_webcam.setEnabled(True)
            self.btn_refresh_webcam.setText("Search for Webcams")
        self._update_pscam_status()
        self._update_camera_dropdown_for_mode()
        self._update_start_button_state()
        if getattr(self, "_bg_wake_pending", False) and self.cfg.get("camera_mode") == "webcam":
            self._try_background_wake()

    def _on_camera_selected(self, index: int):
        sel_text = self.cb_cameras.currentText()
        for c in self.camera_list:
            if str(c) == sel_text:
                self.cfg["camera_index"] = c.index
                if not c.is_pscam:
                    self.cfg["webcam_index"] = c.index
                self._save_settings()
                self._schedule_camera_warmup(300)
                break

    def _on_webcam_res_or_fps_changed(self):
        if not hasattr(self, "cb_res") or not hasattr(self, "cb_fps"):
            return
        res = self.cb_res.currentText().split()[0]
        fps_val = self.cb_fps.currentText().split()[0]
        preset = f"{res} @ {fps_val} FPS"
        self.cfg["webcam_preset"] = preset
        if hasattr(self, "cb_preset"):
            self.cb_preset.blockSignals(True)
            idx = self.cb_preset.findText(preset)
            if idx >= 0:
                self.cb_preset.setCurrentIndex(idx)
            self.cb_preset.blockSignals(False)
        self._save_settings()
        self._schedule_camera_warmup(300)

    def _on_preset_selected(self, index: int = 0):
        mode = self.cfg.get("camera_mode", "pscam")
        if hasattr(self, "cb_preset"):
            preset = self.cb_preset.currentText()
            if mode == "pscam":
                self.cfg["pscam_preset"] = preset
            else:
                self.cfg["webcam_preset"] = preset
                if hasattr(self, "cb_res") and hasattr(self, "cb_fps"):
                    w, h, fps = parse_preset(preset)
                    idx_r = self.cb_res.findText(f"{w}x{h}", Qt.MatchFlag.MatchStartsWith)
                    if idx_r >= 0:
                        self.cb_res.blockSignals(True)
                        self.cb_res.setCurrentIndex(idx_r)
                        self.cb_res.blockSignals(False)
                    idx_f = self.cb_fps.findText(f"{fps} FPS", Qt.MatchFlag.MatchStartsWith)
                    if idx_f >= 0:
                        self.cb_fps.blockSignals(True)
                        self.cb_fps.setCurrentIndex(idx_f)
                        self.cb_fps.blockSignals(False)
        self._save_settings()
        self._schedule_camera_warmup(300)

    def _on_display_options_changed(self):
        if hasattr(self, "chk_hud"):
            self.cfg["show_hud"] = self.chk_hud.isChecked()
        self._save_settings()

    def _on_orientation_changed(self, index: int):
        orientations = [0, 90, 180, 270]
        angle = orientations[index] if 0 <= index < len(orientations) else 0
        self.cfg["camera_orientation"] = angle
        self._save_settings()
        self._schedule_camera_warmup(300)

    @Slot(int, str)
    def _on_ps4_driver_progress(self, percent: int, step_text: str):
        """Updates the clean PS4 Camera WinUSB driver progress bar, last step text, and percentage."""
        if getattr(self, "_is_closing", False):
            return
        pct = max(0, min(100, int(percent)))
        if hasattr(self, "ps4_driver_progress_box"):
            self.ps4_driver_progress_box.setVisible(True)
        if hasattr(self, "ps4_driver_progress_bar"):
            self.ps4_driver_progress_bar.setValue(pct)
            bar_color = PALETTE["status_ok"] if pct >= 100 else PALETTE["ps_blue"]
            self.ps4_driver_progress_bar.setStyleSheet(f"""
                QProgressBar {{
                    background-color: {PALETTE["border_subtle"]};
                    border: none;
                    border-radius: 3px;
                }}
                QProgressBar::chunk {{
                    background-color: {bar_color};
                    border-radius: 3px;
                }}
            """)
        if hasattr(self, "lbl_ps4_driver_step") and step_text:
            self.lbl_ps4_driver_step.setText(str(step_text))
        if hasattr(self, "lbl_ps4_driver_pct"):
            pct_color = PALETTE["status_ok"] if pct >= 100 else PALETTE["ps_blue"]
            self.lbl_ps4_driver_pct.setText(f"{pct}%")
            self.lbl_ps4_driver_pct.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: bold; color: {pct_color}; background: transparent; border: none;"
            )

    def _hide_ps4_driver_progress(self):
        if hasattr(self, "ps4_driver_progress_box"):
            self.ps4_driver_progress_box.setVisible(False)

    def _install_ps4_driver_async(self):
        """Runs native PS4 Camera WinUSB driver installation in a daemon thread (never blocks Qt 6 UI)."""
        if getattr(self, "_is_installing_ps4_driver", False):
            return
        import threading
        self._is_installing_ps4_driver = True
        if hasattr(self, "btn_install_ps4_driver"):
            self.btn_install_ps4_driver.setEnabled(False)
            self.btn_install_ps4_driver.setText("Installing WinUSB Driver...")
        self._on_ps4_driver_progress(5, "Starting PlayStation Camera WinUSB setup...")

        def _report(pct: int, step: str) -> None:
            if getattr(self, "_is_closing", False):
                return
            try:
                if hasattr(self, "ps4_driver_progress_signal"):
                    self.ps4_driver_progress_signal.emit(int(pct), str(step))
            except Exception:
                pass

        def _worker():
            try:
                from sensor.ps4_backend.driver_installer import PS4DriverInstaller
                force = (getattr(self, "_current_pscam_state", "") == "DRIVER_STOPPED")
                res = PS4DriverInstaller.install_or_repair_driver_detailed(
                    force_reinstall=force,
                    progress_callback=_report,
                )
                if res.get("ok"):
                    _report(97, "Initializing PlayStation Camera firmware (OV580)...")
                    # Auto-upload OV580 firmware if camera is already plugged in bootloader mode
                    try:
                        CameraManager.initialize_ps4_camera()
                    except Exception:
                        pass
                    _report(100, "WinUSB driver installed and verified!")
            except Exception as exc:
                res = {"ok": False, "code": "error", "message": str(exc), "helper_path": ""}
                _report(0, f"Driver setup failed: {exc}")
            if getattr(self, "_is_closing", False):
                return
            try:
                # PySide6 has no QMetaType for `object`, so invokeMethod(Q_ARG(object, ...)) raises
                self.ps4_driver_install_done_signal.emit(res)
            except RuntimeError:
                pass  # Window already destroyed

        threading.Thread(target=_worker, daemon=True, name="PS4DriverInstallThread").start()

    # Settings -> General: PlayStation 4 Camera driver info, folder, repair and uninstall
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
        if not target or not _is_dir(target):
            fw = str(info.get("firmware_path") or "").strip()
            if fw:
                target = str(Path(fw).parent)
        if not target or not _is_dir(target):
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

    @Slot(object)
    def _finish_install_ps4_driver(self, res: dict):
        self._is_installing_ps4_driver = False
        if getattr(self, "_is_closing", False):
            return
        if hasattr(self, "btn_install_ps4_driver"):
            self.btn_install_ps4_driver.setEnabled(True)

        ok = bool(res.get("ok", False))
        code = str(res.get("code", "error"))
        msg = str(res.get("message", ""))

        if ok:
            self._on_ps4_driver_progress(100, "WinUSB driver ready!")
            QMessageBox.information(
                self,
                "PlayStation Camera Driver",
                "PlayStation 4 Camera WinUSB driver is ready!\n\n"
                "Plug your camera into a USB 3.0 port — firmware will load automatically.",
            )
            self._hide_ps4_driver_progress()
            self._update_pscam_status()
            self._refresh_cameras_async()
            return

        if code == "cancelled":
            self._hide_ps4_driver_progress()
            self._update_pscam_status()
            return

        if code == "dse_blocked":
            self._on_ps4_driver_progress(50, "Windows Driver Signature required — ready to launch Zadig.")
            answer = QMessageBox.question(
                self,
                "Windows Driver Signature Required",
                "Windows blocked the unsigned INF driver package (Driver Signature Enforcement).\n\n"
                "Would you like to automatically download and open Zadig (official open-source libwdi WinUSB helper)?\n\n"
                "Inside Zadig:\n"
                "  1. Enable Options → List All Devices\n"
                "  2. Select 'USB Boot' (05A9:0580) or 'PlayStation Camera' (05A9:058B)\n"
                "  3. Choose 'WinUSB' and click 'Install Driver'",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
            if answer == QMessageBox.StandardButton.Yes:
                self._download_and_launch_zadig_async()
            else:
                self._hide_ps4_driver_progress()
                self._update_pscam_status()
            return

        self._hide_ps4_driver_progress()
        QMessageBox.warning(self, "PlayStation Camera Driver", msg or "Could not install WinUSB driver.")
        self._update_pscam_status()

    def _download_and_launch_zadig_async(self):
        """Downloads verified Zadig (libwdi v1.5.1) into %APPDATA%\\tools and launches it off-thread."""
        import os as _os
        import threading
        if hasattr(self, "btn_install_ps4_driver"):
            self.btn_install_ps4_driver.setEnabled(False)
            self.btn_install_ps4_driver.setText("Downloading Zadig Helper...")
        self._on_ps4_driver_progress(5, "Preparing Zadig (libwdi) download...")

        def _report(pct: int, step: str) -> None:
            if getattr(self, "_is_closing", False):
                return
            try:
                if hasattr(self, "ps4_driver_progress_signal"):
                    self.ps4_driver_progress_signal.emit(int(pct), str(step))
            except Exception:
                pass

        def _worker():
            try:
                from sensor.ps4_backend.driver_installer import PS4DriverInstaller
                ok, z_path, msg = PS4DriverInstaller.download_zadig_helper(progress_callback=_report)
                if ok and z_path is not None and z_path.is_file():
                    _report(100, f"Launching {z_path.name}...")
                    _os.startfile(str(z_path))
                    res_ok, res_msg = True, f"Zadig opened ({z_path.name}). Install WinUSB for 'USB Boot (05A9:0580)' — Legacy PSCam will detect your camera automatically."
                else:
                    res_ok, res_msg = False, msg
            except Exception as exc:
                res_ok, res_msg = False, f"Failed to launch Zadig: {exc}"
            if getattr(self, "_is_closing", False):
                return
            try:
                QtCore.QMetaObject.invokeMethod(
                    self,
                    "_finish_launch_pscam_tray",
                    Qt.ConnectionType.QueuedConnection,
                    QtCore.Q_ARG(bool, bool(res_ok)),
                    QtCore.Q_ARG(str, str(res_msg)),
                )
            except (RuntimeError, Exception):
                pass

        threading.Thread(target=_worker, daemon=True, name="ZadigHelperThread").start()

    def _launch_pscam_tray(self):
        import threading
        from PySide6 import QtCore

        def _worker():
            try:
                ok, msg = CameraManager.launch_pscam_tray()
            except Exception as exc:
                ok, msg = False, str(exc)
            if getattr(self, "_is_closing", False):
                return
            try:
                QtCore.QMetaObject.invokeMethod(
                    self,
                    "_finish_launch_pscam_tray",
                    Qt.ConnectionType.QueuedConnection,
                    QtCore.Q_ARG(bool, bool(ok)),
                    QtCore.Q_ARG(str, str(msg)),
                )
            except (RuntimeError, Exception):
                pass

        threading.Thread(target=_worker, daemon=True, name="PSCamTrayLaunchThread").start()

    @Slot(bool, str)
    def _finish_launch_pscam_tray(self, ok: bool, msg: str):
        if getattr(self, "_is_closing", False):
            return
        if hasattr(self, "btn_install_ps4_driver"):
            self.btn_install_ps4_driver.setEnabled(True)
        self._hide_ps4_driver_progress()
        if ok:
            QMessageBox.information(self, "PlayStation Camera Driver", msg)
            self._update_pscam_status()
            self._refresh_cameras_async()
        else:
            QMessageBox.warning(self, "PlayStation Camera Driver", msg)
            self._update_pscam_status()


__all__ = ["UICameraHandlersMixin"]
