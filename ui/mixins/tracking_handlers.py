"""
Tracking, Calibration & AI Model Lifecycle Handlers Mixin for Legacy PSCam Sensor Qt 6 GUI.
Encapsulates MediaPipe background pre-warming, on-demand %APPDATA% model download UI,
calibration presets/sliders, 1P/2P mode selection, and Start/Stop Tracking lifecycle.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from typing import TYPE_CHECKING, Optional

from PySide6.QtCore import Qt, QTimer, Slot
from PySide6.QtWidgets import QMessageBox

from ui.theme import CALIB_PRESETS, PALETTE

if TYPE_CHECKING:
    from PySide6.QtCore import SignalInstance
    from PySide6.QtWidgets import QComboBox, QFrame, QLabel, QProgressBar, QPushButton, QSlider, QWidget

    from sensor.kinect_emulator import KinectEmulatorDaemon
    from ui.controllers import SensorAppController
    from ui.play_space_wizard import PlaySpaceWizardPage
    from ui.tray import BackgroundTray
    from ui.widgets import SettingRow, SlidingStackedWidget, ToggleSwitch


class UITrackingHandlersMixin:
    """Mixin handling calibration presets, AI model caching, and live tracking lifecycle.

    Host methods it calls: `_save_settings` (LegacySensorQtGUI); `is_device_ready_for_tracking`,
    `_update_start_button_state`, `_update_pscam_status`, `_refresh_cameras_async`
    (UICameraHandlersMixin); `_update_phone_cam_status` (UIDeviceReadoutMixin);
    `_refresh_phone_cam_qr` (UIPhoneHandlersMixin); `_reconnect_ds4` (UIDS4HandlersMixin);
    `_style_room_score_badge` (UICalibrationPageMixin); and the QWidget window methods `show`,
    `close`, `raise_`, `activateWindow`, `isVisible`, `isMinimized`, `showMinimized`,
    `windowState`, `setWindowState`.
    """

    # Host contract. Annotations only: no class attribute is created, so every hasattr() guard
    # below behaves the same on the full window and on the partial windows the tests build.
    # Always present after LegacySensorQtGUI.__init__ / _build_ui (read directly):
    cfg: dict
    controller: SensorAppController
    current_calib_preset: str
    is_adv_calib_open: bool
    calib_cards: dict
    adv_drawer: QFrame
    btn_toggle_adv: QPushButton
    lbl_conf: QLabel
    lbl_smooth: QLabel
    lbl_calib_cam_val: QLabel
    lbl_calib_dist_val: QLabel
    lbl_calib_light_val: QLabel
    lbl_calib_space_val: QLabel
    lbl_room_calib_tip: QLabel
    lbl_room_score_badge: QLabel
    lbl_room_score_headline: QLabel
    bar_room_score: QProgressBar
    room_metrics_host: QWidget
    game_status_signal: SignalInstance
    model_download_signal: SignalInstance
    pre_tracking_validated_signal: SignalInstance
    _quit_requested: bool  # written only
    # Read directly in some handlers, behind hasattr/getattr guards in others:
    is_tracking_active: bool
    btn_start: QPushButton
    btn_calibrate_room: QPushButton
    btn_reset_room_calib: QPushButton
    cb_infer_quality: QComboBox
    cb_player_lock: QComboBox
    cb_silhouette_mode: QComboBox
    slider_conf: QSlider
    slider_smooth: QSlider
    lbl_2p_model_warning: QLabel
    lbl_model_dl_status: QLabel
    lbl_play_space_sub: QLabel
    lbl_room_score_value: QLabel
    model_dl_box: QFrame
    two_player_warn_box: QFrame
    row_webcam_players: SettingRow
    root_stack: SlidingStackedWidget
    play_space_wizard: Optional[PlaySpaceWizardPage]
    # Optional (only read behind hasattr/getattr guards):
    _is_closing: bool
    _is_preparing_tracking: bool
    _background_mode: bool
    _bg_session: bool
    _bg_wake_pending: bool
    _bg_wake_deadline: float
    _bg_last_nudge: float
    _bg_poll_armed: bool
    _pending_headless: bool
    _energy_save_timer: Optional[QTimer]
    _current_pscam_state: str
    _tray: Optional[BackgroundTray]
    camera_list: list
    chk_low_end_mode: ToggleSwitch
    kinect_emulator: KinectEmulatorDaemon
    timer_device_readout: Optional[QTimer]
    # Owned state (lazy: absent until first set here):
    _downloading_model_variant: Optional[str]  # set by _ensure_pose_model_async
    _tracking_session_mode: Optional[str]  # set by _on_pre_tracking_validated

    # =========================================================================
    # AI MODEL PRE-WARMING & ON-DEMAND DOWNLOAD
    # =========================================================================
    def _prewarm_pose_engine_async(self):
        """Pre-loads MediaPipe / PoseTracker in a background thread after the window is visible."""
        if getattr(self, "_is_closing", False):
            return

        # Ensure Full AI model is ready in local / %APPDATA% cache
        self._ensure_pose_model_async("full")

        deep = bool(getattr(self, "_background_mode", False))
        if "mediapipe" in sys.modules and not deep:
            return
        warm_cfg = {"stereo_mode": "disabled", "pose_model": "full", "max_players": 1}

        def _warm_worker():
            try:
                import pose_backends.mediapipe.backend  # noqa: F401
                import skalitz.engine.tracker  # noqa: F401
                import sensor.tracking_session  # noqa: F401
            except Exception:
                return
            if not deep:
                return
            # Background Mode: one real warm-up inference so the model file, XNNPACK kernels and
            # every import are hot when Just Dance wakes tracking (the tracker is closed right after)
            try:
                import numpy as np
                from pose_backends import create_pose_backend
                from skalitz.engine.tracker import SkalitzTracker

                tracker = SkalitzTracker(cfg=dict(warm_cfg), max_players=1, backend_factory=create_pose_backend)
                try:
                    tracker.process_frame_multi(np.zeros((480, 640, 3), dtype=np.uint8))
                finally:
                    tracker.close()
            except Exception as exc:
                print(f"[WARN] MediaPipe warm-up skipped: {exc}")

        threading.Thread(target=_warm_worker, daemon=True, name="MediaPipePrewarmThread").start()

    def _ensure_pose_model_async(self, variant: str = "full"):
        """
        Ensures the Full AI model is available in the local or persistent
        `%APPDATA%\\LegacyPSCam_Sensor\\models` cache without blocking the Qt UI thread
        (including SHA-256 verification).
        """
        if getattr(self, "_is_closing", False):
            return
        try:
            from pose_backends.mediapipe.model_manager import ModelManager
            norm = ModelManager.normalize_variant(variant)
        except Exception:
            return

        if getattr(self, "_downloading_model_variant", None) == norm:
            return
        self._downloading_model_variant = norm

        def _safe_emit(v: str, pct: int, status: str):
            if getattr(self, "_is_closing", False):
                return
            try:
                self.model_download_signal.emit(v, pct, status)
            except RuntimeError:
                pass

        def _dl_worker():
            try:
                from pose_backends.mediapipe.model_manager import ModelManager
                if ModelManager.is_model_ready(norm):
                    return
                _safe_emit(norm, 0, "downloading")
                last_pct = [-1]

                def _cb(done: int, total: int):
                    pct = int(min(100, round((done * 100.0) / max(1, total))))
                    if pct != last_pct[0]:
                        last_pct[0] = pct
                        _safe_emit(norm, pct, "downloading")

                res = ModelManager.download_model(norm, progress_cb=_cb)
                if res is not None:
                    _safe_emit(norm, 100, "done")
                else:
                    _safe_emit(norm, -1, "offline")
            except Exception:
                _safe_emit(norm, -1, "offline")
            finally:
                if getattr(self, "_downloading_model_variant", None) == norm:
                    self._downloading_model_variant = None

        threading.Thread(target=_dl_worker, daemon=True, name=f"ModelDownload-{norm}").start()

    @Slot(str, int, str)
    def _on_model_download_progress(self, variant: str, pct: int, status: str):
        if getattr(self, "_is_closing", False):
            return
        if not hasattr(self, "model_dl_box") or not hasattr(self, "lbl_model_dl_status"):
            return
        label = "Full AI"
        if status == "downloading":
            self.model_dl_box.setStyleSheet(
                f"QFrame#modelDownloadBox {{ background-color: {PALETTE['ps_blue_tint']}; border: 1px solid {PALETTE['ps_blue_border']}; border-radius: 8px; }}"
            )
            self.lbl_model_dl_status.setText(
                f"Downloading {label} model to persistent cache (%APPDATA%)... {max(0, pct)}%"
            )
            self.model_dl_box.setVisible(True)
        elif status == "done":
            self.model_dl_box.setStyleSheet(
                f"QFrame#modelDownloadBox {{ background-color: {PALETTE['status_ok_bg']}; border: 1px solid {PALETTE['status_ok_border']}; border-radius: 8px; }}"
            )
            self.lbl_model_dl_status.setText(
                f"{label} model cached in %APPDATA% — Ready for instant launch!"
            )
            self.model_dl_box.setVisible(True)
            QTimer.singleShot(
                3000,
                self,
                lambda: self.model_dl_box.setVisible(False)
                if (not getattr(self, "_is_closing", False) and hasattr(self, "model_dl_box"))
                else None,
            )
        else:
            self.model_dl_box.setStyleSheet(
                f"QFrame#modelDownloadBox {{ background-color: {PALETTE['status_warn_bg']}; border: 1px solid {PALETTE['status_warn_border']}; border-radius: 8px; }}"
            )
            self.lbl_model_dl_status.setText(
                f"Could not download {label} model (offline). Please connect to the internet once to cache it."
            )
            self.model_dl_box.setVisible(True)

    # =========================================================================
    # QUALITY PRESETS, CUSTOM TRACKING OPTIONS & 1P/2P MODE
    # =========================================================================
    def _sync_tracking_option_combos(self):
        """Synchronizes the Fine-Tune Tracking comboboxes from `self.cfg` without triggering signals."""
        if hasattr(self, "cb_infer_quality"):
            q = str(self.cfg.get("infer_quality_mode", "auto")).strip().lower()
            q_idx = 0 if q == "low" else (2 if q == "high" else 1)
            self.cb_infer_quality.blockSignals(True)
            self.cb_infer_quality.setCurrentIndex(q_idx)
            self.cb_infer_quality.blockSignals(False)

        if hasattr(self, "cb_silhouette_mode"):
            seg = str(self.cfg.get("segmentation_mode", "accurate")).strip().lower()
            self.cb_silhouette_mode.blockSignals(True)
            self.cb_silhouette_mode.setCurrentIndex(0 if seg == "fast" else 1)
            self.cb_silhouette_mode.blockSignals(False)

        if hasattr(self, "cb_player_lock"):
            locked = bool(self.cfg.get("person_lock_enabled", True)) and bool(
                self.cfg.get("dancer_lock_enabled", True)
            )
            self.cb_player_lock.blockSignals(True)
            self.cb_player_lock.setCurrentIndex(0 if locked else 1)
            self.cb_player_lock.blockSignals(False)

    def _select_calib_preset(self, preset_id: str):
        # Backwards-compatible alias for legacy callers/tests
        if preset_id == "competitive":
            preset_id = "balanced"
        if preset_id not in CALIB_PRESETS:
            return

        self.current_calib_preset = preset_id
        self.cfg["tracking_preset"] = preset_id

        if preset_id != "custom":
            p = CALIB_PRESETS[preset_id]
            self.cfg["pose_model"] = "full"
            self.cfg["infer_quality_mode"] = p.get("infer_quality_mode", "auto")
            self.cfg["segmentation_mode"] = p.get("segmentation_mode", "accurate")
            lock_on = bool(p.get("person_lock_enabled", True))
            self.cfg["person_lock_enabled"] = lock_on
            self.cfg["dancer_lock_enabled"] = lock_on
            self.cfg["infer_max_w"] = 320 if self.cfg["infer_quality_mode"] == "low" else 640
            self.cfg["smoothing_alpha"] = p["smoothing_alpha"]
            self.cfg["detection_confidence"] = p["detection_confidence"]
            if p.get("low_end_mode"):
                # Performance turns Eco Mode on (Lite AI 256p); leaving it gives back what was there before
                if not self.cfg.get("low_end_mode"):
                    self.cfg["low_end_by_preset"] = True
                self.cfg["low_end_mode"] = True
                self._sync_low_end_toggle()
            elif self.cfg.pop("low_end_by_preset", False):
                self.cfg["low_end_mode"] = False
                self._sync_low_end_toggle()

            if hasattr(self, "slider_smooth"):
                self.slider_smooth.blockSignals(True)
                self.slider_smooth.setValue(int(p["smoothing_alpha"] * 100))
                self.slider_smooth.blockSignals(False)
                self._update_smooth_label(p["smoothing_alpha"])

            if hasattr(self, "slider_conf"):
                self.slider_conf.blockSignals(True)
                self.slider_conf.setValue(int(p["detection_confidence"] * 100))
                self.slider_conf.blockSignals(False)
                self._update_conf_label(p["detection_confidence"])

            self._sync_tracking_option_combos()

        self._update_calib_cards_ui()
        self._update_2p_warning_ui()
        self._save_settings()
        self._ensure_pose_model_async("full")

    def _sync_low_end_toggle(self) -> None:
        """Shows the stored Eco Mode state on the Tracking page switch without re-triggering it."""
        chk = getattr(self, "chk_low_end_mode", None)
        if chk is None:
            return
        chk.blockSignals(True)
        chk.setChecked(bool(self.cfg.get("low_end_mode", False)))
        chk.blockSignals(False)

    def _on_custom_tracking_option_changed(self, _idx: int = 0):
        """Applies any manual dropdown change and automatically switches the active preset to Custom."""
        self.cfg["pose_model"] = "full"

        if hasattr(self, "cb_infer_quality"):
            q_map = {0: "low", 1: "auto", 2: "high"}
            q_mode = q_map.get(self.cb_infer_quality.currentIndex(), "auto")
            self.cfg["infer_quality_mode"] = q_mode
            self.cfg["infer_max_w"] = 320 if q_mode == "low" else 640

        if hasattr(self, "cb_silhouette_mode"):
            self.cfg["segmentation_mode"] = "fast" if self.cb_silhouette_mode.currentIndex() == 0 else "accurate"

        if hasattr(self, "cb_player_lock"):
            lock_on = (self.cb_player_lock.currentIndex() == 0)
            self.cfg["person_lock_enabled"] = lock_on
            self.cfg["dancer_lock_enabled"] = lock_on

        self.current_calib_preset = "custom"
        self.cfg["tracking_preset"] = "custom"
        self._update_calib_cards_ui()
        self._update_2p_warning_ui()
        self._save_settings()
        self._ensure_pose_model_async("full")

    def _on_players_mode_changed(self, idx: int):
        """Webcam 1P / 2P selector (the PS4 Camera always tracks up to 4, the phone camera 1)."""
        self.cfg["webcam_players"] = max(1, min(2, int(idx) + 1))
        self._update_2p_warning_ui()
        self._save_settings()

    def _update_2p_warning_ui(self):
        from sensor.config_manager import players_for_camera_mode

        mode = str(self.cfg.get("camera_mode", "pscam"))
        n_players = players_for_camera_mode(mode, self.cfg)
        if hasattr(self, "row_webcam_players"):
            self.row_webcam_players.setVisible(mode == "webcam")
        if hasattr(self, "two_player_warn_box"):
            self.two_player_warn_box.setVisible(n_players >= 2)
        if hasattr(self, "lbl_2p_model_warning"):
            who = "PlayStation Camera tracks up to 4 dancers." if mode == "pscam" else "Webcam tracks 2 dancers."
            cur_preset = str(self.cfg.get("tracking_preset", "balanced")).strip().lower()
            if cur_preset == "performance":
                self.lbl_2p_model_warning.setText(f"{who} Performance preset is active to keep everyone smooth and responsive.")
            else:
                self.lbl_2p_model_warning.setText(
                    f"{who} More dancers increase CPU load: switch to 'Performance' above if your framerate drops."
                )

    def _update_calib_cards_ui(self):
        for pid, card in self.calib_cards.items():
            card.set_active(pid == self.current_calib_preset)
        self._update_2p_warning_ui()

    def _toggle_advanced_calib(self):
        self.is_adv_calib_open = not self.is_adv_calib_open
        self.adv_drawer.setVisible(self.is_adv_calib_open)
        self.btn_toggle_adv.setText(
            "Hide Advanced Filter Settings ▲" if self.is_adv_calib_open else "Show Advanced Filter Settings ▼"
        )

    def _update_smooth_label(self, val: float):
        v = float(val)
        desc = "Balanced"
        if v < 0.40:
            desc = "Very Smooth (Higher Latency)"
        elif v > 0.65:
            desc = "Ultra Fast (Lower Filtering)"
        self.lbl_smooth.setText(f"Movement Responsiveness (EMA): {v:.2f} — {desc}")

    def _update_conf_label(self, val: float):
        v = float(val)
        self.lbl_conf.setText(f"AI Detection Rigor (Confidence): {int(v * 100)}%")

    def _on_smooth_slider_changed(self, val: int):
        alpha = round(val / 100.0, 2)
        self._update_smooth_label(alpha)
        self.cfg["smoothing_alpha"] = alpha
        self.current_calib_preset = "custom"
        self.cfg["tracking_preset"] = "custom"
        self._update_calib_cards_ui()
        self._save_settings()

    def _on_energy_scale_changed(self, value: float):
        """Experimental -> Energy Scale slider: the running tracking session picks it up within a frame."""
        self.cfg["energy_scale"] = round(min(1.0, max(0.30, float(value))), 2)
        timer = self._energy_save_timer
        if timer is None:  # one write when the slider rests, not one per step
            timer = self._energy_save_timer = QTimer(self)
            timer.setSingleShot(True)
            timer.setInterval(300)
            timer.timeout.connect(self._save_settings)
        timer.start()

    def _on_conf_slider_changed(self, val: int):
        conf = round(val / 100.0, 2)
        self._update_conf_label(conf)
        self.cfg["detection_confidence"] = conf
        self.current_calib_preset = "custom"
        self.cfg["tracking_preset"] = "custom"
        self._update_calib_cards_ui()
        self._save_settings()

    # =========================================================================
    # BACKGROUND MODE (SYSTEM TRAY, WAKES WHEN JUST DANCE OPENS)
    # =========================================================================
    @staticmethod
    def _dismiss_pyi_splash() -> None:
        try:
            import os as _os

            if "_PYI_SPLASH_IPC" not in _os.environ:
                raise ImportError("no boot splash in this build")  # macOS builds have none
            import pyi_splash  # type: ignore[import-not-found]
            if pyi_splash.is_alive():
                pyi_splash.close()
        except Exception:
            pass

    # Devices Background Mode can start on its own (phones need the menu to pair)
    BACKGROUND_WAKE_MODES = ("pscam", "webcam", "ds4")
    # How long a wake keeps waiting for the device (PS4 Camera firmware upload + USB re-enumeration)
    BACKGROUND_WAKE_WAIT_S = 30.0
    BACKGROUND_WAKE_POLL_MS = 1000
    BACKGROUND_NUDGE_S = 3.0
    _DEVICE_LABELS = {
        "pscam": "PS4 Camera",
        "webcam": "Webcam",
        "ds4": "DualShock 4",
        "phone_cam": "Phone Camera",
        "phone_ctrl": "Phone Controller",
    }

    def _device_label(self, mode=None) -> str:
        m = str(mode or self.cfg.get("camera_mode", "pscam")).strip().lower()
        return self._DEVICE_LABELS.get(m, "Camera")

    def _set_tray_status(self, text: str, tracking: bool = False) -> None:
        tray = getattr(self, "_tray", None)
        if tray is not None:
            tray.set_status(text, tracking=tracking)

    def _tray_notify(self, title: str, message: str, warning: bool = False) -> None:
        tray = getattr(self, "_tray", None)
        if tray is not None:
            tray.notify(title, message, warning=warning)

    def _emit_game_status(self, connected: bool, game_name: str, pid: int) -> None:
        """Kinect emulator callback (its own thread): hands the game status to the Qt thread."""
        if getattr(self, "_is_closing", False):
            return
        try:
            self.game_status_signal.emit(bool(connected), str(game_name or ""), int(pid or 0))
        except RuntimeError:
            pass

    @Slot(bool, str, int)
    def _on_game_status(self, connected: bool, game_name: str, pid: int) -> None:
        """Just Dance opened (the emulator hooked it) or closed: wake tracking up or put it back to sleep."""
        if not getattr(self, "_background_mode", False) or getattr(self, "_is_closing", False):
            return
        if connected:
            if getattr(self, "is_tracking_active", False) or getattr(self, "_is_preparing_tracking", False):
                return  # already tracking (started from the menu or the tray)
            mode = str(self.cfg.get("camera_mode", "pscam")).strip().lower()
            if mode not in self.BACKGROUND_WAKE_MODES:
                self._tray_notify(
                    "Just Dance detected",
                    f"Open Legacy PSCam to connect your {self._device_label(mode)}.",
                )
                return
            if self.isVisible() and not self.isMinimized():
                # The menu is open: leave the start to the user
                self._tray_notify("Just Dance detected", "Press START TRACKING when you are ready.")
                return
            self._begin_background_wake()
        else:
            self._bg_wake_pending = False
            if getattr(self, "_bg_session", False) and getattr(self, "is_tracking_active", False):
                self._set_tray_status("Stopping tracking...", tracking=True)
                self.controller.stop_tracking()
            elif not getattr(self, "is_tracking_active", False):
                self._set_tray_status("Idle")

    def _wake_if_game_running(self) -> None:
        emu = getattr(self, "kinect_emulator", None)
        if emu is None or not getattr(self, "_background_mode", False):
            return
        try:
            st = emu.get_status()
        except Exception:
            return
        if st.get("connected"):
            self._on_game_status(True, str(st.get("game_name") or ""), int(st.get("pid") or 0))

    def _begin_background_wake(self) -> None:
        """Starts the saved device as soon as it is ready, without showing any window."""
        if getattr(self, "is_tracking_active", False) or getattr(self, "_is_preparing_tracking", False):
            return
        self._bg_wake_pending = True
        self._bg_wake_deadline = time.monotonic() + self.BACKGROUND_WAKE_WAIT_S
        self._bg_last_nudge = 0.0
        self._set_tray_status(f"Starting {self._device_label()}...", tracking=True)
        self._try_background_wake()

    def _try_background_wake(self) -> bool:
        """Starts the headless session once the device is ready; polls until BACKGROUND_WAKE_WAIT_S runs out."""
        if not getattr(self, "_bg_wake_pending", False) or getattr(self, "_is_closing", False):
            return False
        if getattr(self, "is_tracking_active", False) or getattr(self, "_is_preparing_tracking", False):
            self._bg_wake_pending = False
            return False
        mode = str(self.cfg.get("camera_mode", "pscam")).strip().lower()
        if self.is_device_ready_for_tracking(mode):
            self._bg_wake_pending = False
            self._bg_session = True
            self._update_start_button_state()
            self._start_tracking(headless=True)
            return True
        now = time.monotonic()
        if now >= getattr(self, "_bg_wake_deadline", 0.0):
            self._bg_wake_pending = False
            self._set_tray_status("Idle")
            self._tray_notify(
                f"{self._device_label(mode)} not found",
                f"Connect your {self._device_label(mode)}. Tracking starts the next time Just Dance opens, "
                "or open Legacy PSCam from the tray to start it.",
                warning=True,
            )
            return False
        if now - getattr(self, "_bg_last_nudge", 0.0) >= self.BACKGROUND_NUDGE_S:
            # The PS4 Camera state is polled every second already; webcams and the DS4 need a nudge
            self._bg_last_nudge = now
            if mode == "webcam":
                self._refresh_cameras_async()
            elif mode == "ds4":
                self._reconnect_ds4()
        if not getattr(self, "_bg_poll_armed", False):
            # One poll timer at a time (device-ready hooks also call in here)
            self._bg_poll_armed = True
            QTimer.singleShot(self.BACKGROUND_WAKE_POLL_MS, self, self._background_wake_poll)
        return False

    def _background_wake_poll(self) -> None:
        self._bg_poll_armed = False
        self._try_background_wake()

    def _on_tray_stop(self) -> None:
        self._bg_wake_pending = False
        if getattr(self, "is_tracking_active", False):
            self._set_tray_status("Stopping tracking...", tracking=True)
            self.controller.stop_tracking()

    def _on_tray_quit(self) -> None:
        self._quit_requested = True
        self.close()
        try:
            from PySide6.QtWidgets import QApplication
            QApplication.quit()
        except Exception:
            pass

    def _holds_webcam_in_background(self) -> bool:
        """
        Background Mode with the webcam selected keeps it open in low-CPU standby (`webcam_hold_in_background`).
        Legacy Lab opens a webcam by itself since its December 2026 update; a webcam it took first gave this app
        0-1 frames/s for the whole song. Held here, the session adopts the same open camera when the game starts.
        """
        return (
            bool(getattr(self, "_background_mode", False))
            and str(self.cfg.get("camera_mode", "pscam")).strip().lower() == "webcam"
            and bool(self.cfg.get("webcam_hold_in_background", True))
        )

    def _sync_background_webcam_hold(self) -> None:
        """Turns the Background Mode webcam hold on or off to match the selected device."""
        if not getattr(self, "_background_mode", False) or getattr(self, "_is_closing", False):
            return
        hold = self._holds_webcam_in_background()
        try:
            self.controller.camera.set_warmup_enabled(hold)
            if hold and not getattr(self, "is_tracking_active", False):
                self.controller.camera.schedule_warmup(300)
        except Exception:
            pass

    def _enter_background_idle(self) -> None:
        """
        Background Mode idle in the tray: everything off. Closes any pre-warmed or staged camera (PS4 Camera
        LED off), drops the DualShock 4 link and pauses the menu's 150 ms device readout. Only a wake
        (Just Dance opening) or a session started from the menu turns a device on again. The one exception is a
        selected webcam, kept open in standby so the game cannot take it (`_holds_webcam_in_background`).
        """
        if not getattr(self, "_background_mode", False) or getattr(self, "_is_closing", False):
            return
        if getattr(self, "is_tracking_active", False) or getattr(self, "_is_preparing_tracking", False):
            return
        try:
            if self._holds_webcam_in_background():
                self._sync_background_webcam_hold()
            else:
                self.controller.camera.cancel_warmup(sync=False)
                self.controller.release_staged_prewarmed_camera()
        except Exception:
            pass
        if not getattr(self, "_bg_wake_pending", False):
            try:
                self.controller.devices.disconnect_ds4()
            except Exception:
                pass
        timer = getattr(self, "timer_device_readout", None)
        if timer is not None:
            timer.stop()

    def _show_main_window(self) -> None:
        if getattr(self, "_is_closing", False):
            return
        timer = getattr(self, "timer_device_readout", None)
        if timer is not None and not timer.isActive():
            timer.start(150)
        self._dismiss_pyi_splash()
        self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMinimized)
        self.show()
        self.raise_()
        self.activateWindow()

    # =========================================================================
    # TRACKING SESSION LIFECYCLE
    # =========================================================================
    def _active_session_mode(self):
        """Device mode of the RUNNING session (the sidebar selection may differ), or None when idle."""
        if not getattr(self, "is_tracking_active", False):
            return None
        return getattr(self, "_tracking_session_mode", None) or self.cfg.get("camera_mode", "pscam")

    def _start_tracking(self, headless: bool = False):
        if self.is_tracking_active and not headless:
            from sensor.platform_support import CAPABILITIES

            if not CAPABILITIES.opencv_window_thread:
                # The button reads STOP TRACKING here (no preview window to close on macOS)
                self.controller.stop_tracking()
                return
        if self.is_tracking_active or getattr(self, "_is_preparing_tracking", False):
            return
        if hasattr(self, "btn_start") and not self.btn_start.isEnabled():
            if headless:
                self._bg_session = False
                self._set_tray_status("Idle")
            return

        mode = self.cfg.get("camera_mode", "pscam")
        self._pending_headless = bool(headless)
        self._is_preparing_tracking = True
        if hasattr(self, "btn_start"):
            self.btn_start.setText("PREPARING DEVICE...")
            self.btn_start.setEnabled(False)

        def _on_val_done(ok: bool, title: str, msg: str):
            if getattr(self, "_is_closing", False):
                return
            try:
                self.pre_tracking_validated_signal.emit(bool(ok), str(title), str(msg), str(mode))
            except RuntimeError:
                pass

        self.controller.validate_pre_tracking_async(mode, callback=_on_val_done)

    @Slot(bool, str, str, str)
    def _on_pre_tracking_validated(self, ok: bool, title: str, msg: str, mode: str):
        self._is_preparing_tracking = False
        if getattr(self, "_is_closing", False):
            return
        # Abort cleanly if the user switched input device mode while validation was in flight
        if str(self.cfg.get("camera_mode", "pscam")) != str(mode):
            self._pending_headless = False
            self._bg_session = False
            # The camera opened for the other device would stay busy; closing it can take a moment
            threading.Thread(target=self.controller.release_staged_prewarmed_camera, daemon=True).start()
            self._update_start_button_state()
            return
        headless = bool(getattr(self, "_pending_headless", False))
        self._pending_headless = False
        if not ok:
            self._update_start_button_state()
            if headless:
                # Background Mode never pops the menu: report in the tray instead
                self._bg_session = False
                self._set_tray_status("Idle")
                self._tray_notify(title, msg, warning=True)
                return
            if not self.isVisible():
                self._show_main_window()
            QMessageBox.warning(self, title, msg)
            return

        self._save_settings()

        self._tracking_session_mode = str(mode)
        started = self.controller.start_tracking(headless=headless)
        if not started:
            self._tracking_session_mode = None
            self._update_start_button_state()
            if headless:
                self._bg_session = False
                self._set_tray_status("Idle")
                self._tray_notify("Tracking did not start", f"Could not start the {self._device_label(mode)}.", warning=True)
            elif not self.isVisible():
                self._show_main_window()
            return

        self._update_start_button_state()
        self._set_tray_status(f"Tracking ({self._device_label(mode)})", tracking=True)
        from sensor.platform_support import CAPABILITIES

        # Minimize only where the OpenCV preview window takes over (on macOS the menu is the only window)
        if self.isVisible() and not headless and CAPABILITIES.opencv_window_thread:
            self.showMinimized()

    @Slot(bool, str)
    def _on_tracking_finished(self, success: bool, err_msg: str):
        if getattr(self, "_is_closing", False):
            return
        mode = getattr(self, "_tracking_session_mode", None) or self.cfg.get("camera_mode", "pscam")
        self._tracking_session_mode = None
        self.is_tracking_active = False
        was_background = bool(getattr(self, "_bg_session", False))
        self._bg_session = False
        self._update_start_button_state()
        self._refresh_play_space_calib_ui()
        self._set_tray_status("Idle")
        if was_background:
            # Background Mode goes back to sleep in the tray (game closed or Stop from the tray menu)
            self._refresh_cameras_async(only_if_changed=True)
            self._update_pscam_status()
            if not self.isVisible():
                self._enter_background_idle()
            if not success:
                detail = f" ({err_msg})" if err_msg else ""
                self._tray_notify(
                    "Tracking stopped",
                    f"The {self._device_label(mode)} session ended with an error{detail}. Tracking starts the next time "
                    "Just Dance opens, or open Legacy PSCam from the tray to start it.",
                    warning=True,
                )
            return
        # Clear only the minimized flag so a maximized window comes back maximized
        self._show_main_window()
        # The camera list is still valid unless a device was plugged or unplugged during the session
        self._refresh_cameras_async(only_if_changed=True)
        self._update_pscam_status()
        if mode == "phone_cam":
            self._update_phone_cam_status()
            if not bool(self.controller.devices.get_phone_cam_status().get("is_connected", False)):
                self._refresh_phone_cam_qr(rotate_token=False)

        if not success:
            detail = f"\n\nDetails: {err_msg}" if err_msg else ""
            if mode == "ds4":
                tips = (
                    "• Verify the DualShock 4 is connected via USB or paired via Windows Bluetooth.\n"
                    "• Make sure no other input remapper (e.g., DS4Windows) is holding exclusive HID access."
                )
            elif mode == "phone_cam":
                tips = (
                    "• Keep the Phone Camera WebApp open on your smartphone browser.\n"
                    "• Ensure PC and smartphone are on the same Wi-Fi network and Windows Firewall allows the port."
                )
            elif mode == "phone_ctrl":
                tips = (
                    "• Scan the QR Code on your iPhone (Safari) or Android (Chrome) browser.\n"
                    "• Tap 'Enable Motion Sensors' on the phone screen before starting.\n"
                    "• Ensure PC and phone are on the same Wi-Fi network and Windows Firewall allows the port."
                )
            elif mode == "webcam":
                tips = (
                    "• Check if the webcam is properly connected to USB.\n"
                    "• Make sure no other application (OBS, Zoom, Discord) is locking the webcam."
                )
                if os.name == "nt":
                    tips += (
                        "\n• In Windows Settings > Privacy & security > Camera, turn on "
                        "\"Let desktop apps access your camera\".\n"
                        "• Virtual camera (DroidCam, Iriun, OBS): start its PC app and connect the phone first. If it "
                        "still fails, install its latest version and restart Windows."
                    )
            else:
                tips = (
                    "• Check if the PlayStation 4 Camera is connected to a USB 3.0 port.\n"
                    "• Verify that the WinUSB driver association is active.\n"
                    "• Make sure no other application is locking the camera."
                )
            QMessageBox.critical(
                self,
                "Tracking Initialization Failed",
                f"Could not start tracking with the selected device.{detail}\n\n{tips}",
            )

    # =========================================================================
    # PLAY SPACE CALIBRATION WIZARD HANDLERS
    # =========================================================================
    def _active_play_space_room_info(self):
        mode = str(self.cfg.get("camera_mode", "pscam")).strip().lower()
        cams = getattr(self, "camera_list", [])
        if mode == "pscam":
            ps_cams = [c for c in cams if c.is_pscam]
            idx = ps_cams[0].index if ps_cams else int(self.cfg.get("camera_index", 0) or 0)
            preset = str(self.cfg.get("pscam_preset", "1280x800 @ 60 FPS"))
            label = "PlayStation 4 Camera"
            ready = getattr(self, "_current_pscam_state", "DISCONNECTED") == "READY"
            return "pscam", int(idx), f"pscam:{int(idx)}", preset, label, ready
        if mode == "webcam":
            idx = int(self.cfg.get("webcam_index", self.cfg.get("camera_index", 0)) or 0)
            preset = str(self.cfg.get("webcam_preset", "640x480 @ 30 FPS"))
            webcams = [c for c in cams if not c.is_pscam]
            match = next((c for c in webcams if c.index == idx), None)
            label = match.name if match is not None else f"Webcam {idx}"
            ready = bool(webcams)
            return "webcam", int(idx), f"webcam:{int(idx)}", preset, label, ready
        return mode, 0, "", "", "", False

    def _refresh_play_space_calib_ui(self) -> None:
        if not hasattr(self, "btn_calibrate_room"):
            return
        from skalitz.kinematics.play_space_calibrator import compute_play_space_score, is_room_calibration_usable

        mode, _idx, room_key, _preset, cam_label, ready = self._active_play_space_room_info()
        tracking_busy = bool(getattr(self, "is_tracking_active", False) or getattr(self, "_is_preparing_tracking", False))
        supported = mode in ("pscam", "webcam")
        can_open = supported and ready and not tracking_busy
        self.btn_calibrate_room.setEnabled(can_open)
        if not supported:
            self.btn_calibrate_room.setToolTip("Play Space Calibration is available for PlayStation Camera and Webcams")
        elif tracking_busy:
            self.btn_calibrate_room.setToolTip("Stop the active tracking session before calibrating")
        elif not ready:
            self.btn_calibrate_room.setToolTip("Connect the selected camera to run Play Space Calibration")
        else:
            self.btn_calibrate_room.setToolTip("Open the interactive 4-step Play Space Calibration guide")

        cache = self.cfg.get("room_calibration_cache")
        entry = cache.get(room_key) if (isinstance(cache, dict) and room_key) else None
        has_wizard = isinstance(entry, dict) and bool(entry.get("calibrated_via_wizard"))
        usable = is_room_calibration_usable(entry) if has_wizard else False
        if hasattr(self, "btn_reset_room_calib"):
            self.btn_reset_room_calib.setVisible(bool(entry) and supported and not tracking_busy)

        self.btn_calibrate_room.setText("RECALIBRATE PLAY SPACE" if has_wizard else "CALIBRATE PLAY SPACE")

        if hasattr(self, "lbl_play_space_sub") and self.lbl_play_space_sub is not None:
            if not supported:
                self.lbl_play_space_sub.setText("Available for PlayStation Camera and Standard Webcam modes")
            elif has_wizard and usable:
                self.lbl_play_space_sub.setText(f"Active in Skalitz Engine  •  {cam_label}")
            elif has_wizard and not usable:
                self.lbl_play_space_sub.setText(
                    f"Saved for {cam_label} (paused — step back & recalibrate to apply)"
                )
            elif not ready:
                self.lbl_play_space_sub.setText(f"Connect {cam_label or 'your camera'} to run a new room calibration")
            else:
                self.lbl_play_space_sub.setText(f"Quick 4-step room check for {cam_label}")

        # Populate Room Score (0-100) + friendly metric cards on the Calibration tab
        if not hasattr(self, "lbl_room_score_value"):
            return

        if has_wizard and isinstance(entry, dict):
            rep = compute_play_space_score(entry)
            self.lbl_room_score_value.setText(f"{rep.score} / 100")
            self.bar_room_score.setValue(rep.score)
            self.lbl_room_score_badge.setText(rep.rating)
            self._style_room_score_badge(rep.rating)
            self.lbl_room_score_headline.setText(rep.headline)
            self.lbl_calib_dist_val.setText(rep.distance_label)
            self.lbl_calib_space_val.setText(rep.space_label)
            self.lbl_calib_cam_val.setText(rep.camera_label)
            self.lbl_calib_light_val.setText(rep.lighting_label)
            self.room_metrics_host.setVisible(True)
            self.lbl_room_calib_tip.setText(f"Tip: {rep.tip}")
            self.lbl_room_calib_tip.setVisible(True)
        elif isinstance(entry, dict) and entry:
            self.lbl_room_score_value.setText("-- / 100")
            self.bar_room_score.setValue(0)
            self.lbl_room_score_badge.setText("Partial")
            self._style_room_score_badge("")
            self.lbl_room_score_headline.setText(
                "Basic camera tilt was learned automatically. Run the 4-step guide for your full Room Score."
            )
            self.room_metrics_host.setVisible(False)
            self.lbl_room_calib_tip.setVisible(False)
        else:
            self.lbl_room_score_value.setText("-- / 100")
            self.bar_room_score.setValue(0)
            self.lbl_room_score_badge.setText("Not calibrated")
            self._style_room_score_badge("")
            self.lbl_room_score_headline.setText(
                "Run the guided calibration to measure your room and get your Play Space Score."
            )
            self.room_metrics_host.setVisible(False)
            self.lbl_room_calib_tip.setVisible(False)

    def _open_play_space_wizard(self) -> None:
        if not hasattr(self, "root_stack"):
            return
        from skalitz.kinematics.play_space_calibrator import play_space_calibration_enabled
        if not play_space_calibration_enabled():
            return
        mode, idx, _rk, preset, label, ready = self._active_play_space_room_info()
        if mode not in ("pscam", "webcam") or not ready:
            return
        if getattr(self, "is_tracking_active", False) or getattr(self, "_is_preparing_tracking", False):
            return

        wizard = getattr(self, "play_space_wizard", None)
        if wizard is None:
            wizard = self._ensure_play_space_wizard()

        prewarmed = None
        try:
            prewarmed = self.controller.camera.take_prewarmed_camera(wait_s=0.25)
        except Exception:
            prewarmed = None

        wizard.start_wizard(
            cfg=self.cfg,
            camera_mode=mode,
            camera_index=idx,
            preset_str=preset,
            camera_label=label,
            prewarmed_camera=prewarmed,
        )
        self.root_stack.slide_to_index(self.root_stack.indexOf(wizard))

    def _close_play_space_wizard(self) -> None:
        wizard = getattr(self, "play_space_wizard", None)
        if wizard is not None:
            wizard.stop_wizard()
        if hasattr(self, "root_stack"):
            self.root_stack.slide_to_index(0)
        self._refresh_play_space_calib_ui()
        try:
            self.controller.camera.schedule_warmup()
        except Exception:
            pass

    def _on_play_space_saved(self, room_key: str, result) -> None:
        try:
            self.controller.cfg_mgr.update_room_calibration(room_key, **result.to_cache_kwargs())
        except Exception as exc:
            print(f"[WARN] Failed to save play space cache for {room_key}: {exc}")
        self._close_play_space_wizard()

    def _reset_play_space_calibration(self) -> None:
        _mode, _idx, room_key, _preset, _label, _ready = self._active_play_space_room_info()
        if not room_key:
            return
        try:
            self.controller.cfg_mgr.clear_room_calibration(room_key)
        except Exception as exc:
            print(f"[WARN] Failed to clear play space cache for {room_key}: {exc}")
        self._refresh_play_space_calib_ui()


__all__ = ["UITrackingHandlersMixin"]
