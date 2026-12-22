"""
Tracking, Calibration & AI Model Lifecycle Handlers Mixin for Legacy PSCam Sensor Qt 6 GUI.
Encapsulates MediaPipe background pre-warming, on-demand %APPDATA% model download UI,
calibration presets/sliders, 1P/2P mode selection, and Start/Stop Tracking lifecycle.
"""
from __future__ import annotations

import sys
import threading
import time

from PySide6.QtCore import Qt, QTimer, Slot
from PySide6.QtWidgets import QMessageBox

from ui.theme import CALIB_PRESETS, PALETTE


class UITrackingHandlersMixin:
    """Mixin handling calibration presets, AI model caching, and live tracking lifecycle."""

    # =========================================================================
    # AI MODEL PRE-WARMING & ON-DEMAND DOWNLOAD
    # =========================================================================
    def _prewarm_pose_engine_async(self):
        """Pre-loads MediaPipe / PoseTracker in a background thread after the window is visible."""
        if getattr(self, "_is_closing", False):
            return

        # Ensure Full AI model is ready in local / %APPDATA% cache
        self._ensure_pose_model_async("full")

        if "mediapipe" in sys.modules:
            return

        def _warm_worker():
            try:
                import pose_backends.mediapipe.backend  # noqa: F401
                import skalitz.engine.tracker  # noqa: F401
            except Exception:
                pass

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
            self.cfg["adaptive_infer_scale"] = (self.cfg["infer_quality_mode"] == "auto")
            self.cfg["infer_max_w"] = 320 if self.cfg["infer_quality_mode"] == "low" else 640
            self.cfg["smoothing_alpha"] = p["smoothing_alpha"]
            self.cfg["detection_confidence"] = p["detection_confidence"]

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

    def _on_custom_tracking_option_changed(self, _idx: int = 0):
        """Applies any manual dropdown change and automatically switches the active preset to Custom."""
        self.cfg["pose_model"] = "full"

        if hasattr(self, "cb_infer_quality"):
            q_map = {0: "low", 1: "auto", 2: "high"}
            q_mode = q_map.get(self.cb_infer_quality.currentIndex(), "auto")
            self.cfg["infer_quality_mode"] = q_mode
            self.cfg["adaptive_infer_scale"] = (q_mode == "auto")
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
        max_p = max(1, min(2, int(idx) + 1))
        self.cfg["max_players"] = max_p
        self._update_2p_warning_ui()
        self._save_settings()

    def _update_2p_warning_ui(self):
        max_p = max(1, min(2, int(self.cfg.get("max_players", 1))))
        is_multi = (max_p >= 2)
        if hasattr(self, "two_player_warn_box"):
            self.two_player_warn_box.setVisible(is_multi)
        if hasattr(self, "lbl_2p_model_warning"):
            cur_preset = str(self.cfg.get("tracking_preset", "balanced")).strip().lower()
            if cur_preset == "performance":
                self.lbl_2p_model_warning.setText(
                    "2-Player Mode Active: Performance preset is active to keep both dancers smooth and responsive."
                )
            else:
                self.lbl_2p_model_warning.setText(
                    "Tip for 2 Players: Tracking two dancers increases CPU load. Switch to 'Performance' above if your framerate drops."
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

    def _on_conf_slider_changed(self, val: int):
        conf = round(val / 100.0, 2)
        self._update_conf_label(conf)
        self.cfg["detection_confidence"] = conf
        self.current_calib_preset = "custom"
        self.cfg["tracking_preset"] = "custom"
        self._update_calib_cards_ui()
        self._save_settings()

    # =========================================================================
    # INSTA-OPEN (AUTO-START TRACKING ON LAUNCH)
    # =========================================================================
    @staticmethod
    def _dismiss_pyi_splash() -> None:
        try:
            import pyi_splash  # type: ignore[import-not-found]
            if pyi_splash.is_alive():
                pyi_splash.close()
        except Exception:
            pass

    # Longest wait for the saved device before showing the menu instead
    INSTA_OPEN_MAX_WAIT_MS = {"pscam": 20000, "webcam": 10000, "ds4": 10000}
    # A device never seen during this launch is taken as unplugged after this long
    INSTA_OPEN_ABSENT_GRACE_MS = 3000
    INSTA_OPEN_RETRY_MS = 1500

    def _insta_open_wait(self, device_seen: bool, retry=None) -> None:
        """
        Keeps Insta-Open armed (main window hidden) while the saved device is still coming up,
        instead of opening the menu. A device seen once during this launch is waited for up to
        INSTA_OPEN_MAX_WAIT_MS (the PS4 Camera drops off USB for a moment while it re-enumerates
        after its firmware upload); one never seen is taken as unplugged after the short grace.
        """
        if not getattr(self, "_insta_open_pending", False) or getattr(self, "_is_closing", False):
            return
        if device_seen:
            self._insta_open_seen_device = True
        if not getattr(self, "_insta_open_seen_device", False):
            started = getattr(self, "_insta_open_started_at", None) or time.monotonic()
            elapsed_ms = (time.monotonic() - started) * 1000.0
            if elapsed_ms >= self.INSTA_OPEN_ABSENT_GRACE_MS:
                self._cancel_insta_open_and_show_ui()
                return
            if not getattr(self, "_insta_open_absent_check_armed", False):
                self._insta_open_absent_check_armed = True
                QTimer.singleShot(
                    int(self.INSTA_OPEN_ABSENT_GRACE_MS - elapsed_ms) + 50, self, self._insta_open_absent_check
                )
        if retry is not None:
            QTimer.singleShot(self.INSTA_OPEN_RETRY_MS, self, lambda: self._insta_open_retry(retry))

    def _insta_open_absent_check(self) -> None:
        self._insta_open_absent_check_armed = False
        if getattr(self, "_insta_open_pending", False) and not getattr(self, "_insta_open_seen_device", False):
            self._cancel_insta_open_and_show_ui()

    def _insta_open_retry(self, retry) -> None:
        if getattr(self, "_insta_open_pending", False) and not getattr(self, "_is_closing", False):
            retry()

    def _try_trigger_insta_open(self) -> bool:
        """
        Attempts to launch tracking directly when Insta-Open is armed and the last
        selected hardware device (PS4 Camera, Webcam, or DualShock 4) is ready.
        """
        if (
            not getattr(self, "_insta_open_pending", False)
            or getattr(self, "_is_closing", False)
            or getattr(self, "is_tracking_active", False)
            or getattr(self, "_is_preparing_tracking", False)
        ):
            return False

        mode = str(self.cfg.get("camera_mode", "pscam")).strip().lower()
        if mode not in ("pscam", "webcam", "ds4"):
            self._cancel_insta_open_and_show_ui()
            return False

        if not self.is_device_ready_for_tracking(mode):
            return False

        self._insta_open_pending = False
        self._launched_via_insta_open = True
        fb_timer = getattr(self, "_insta_open_fallback_timer", None)
        if fb_timer is not None:
            fb_timer.stop()
        self._update_start_button_state()
        self._dismiss_pyi_splash()
        self._start_tracking()
        return True

    def _cancel_insta_open_and_show_ui(self) -> None:
        """Falls back gracefully to the normal main GUI window when Insta-Open cannot auto-start."""
        was_pending = bool(getattr(self, "_insta_open_pending", False))
        self._insta_open_pending = False
        fb_timer = getattr(self, "_insta_open_fallback_timer", None)
        if fb_timer is not None:
            fb_timer.stop()
        self._dismiss_pyi_splash()
        if getattr(self, "_is_closing", False):
            return
        if not self.isVisible():
            self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMinimized)
            self.show()
            self.raise_()
            self.activateWindow()
        if was_pending and str(self.cfg.get("camera_mode", "pscam")).strip().lower() in ("pscam", "webcam"):
            self._schedule_camera_warmup(400)

    # =========================================================================
    # TRACKING SESSION LIFECYCLE
    # =========================================================================
    def _active_session_mode(self):
        """Device mode of the RUNNING session (the sidebar selection may differ), or None when idle."""
        if not getattr(self, "is_tracking_active", False):
            return None
        return getattr(self, "_tracking_session_mode", None) or self.cfg.get("camera_mode", "pscam")

    def _start_tracking(self):
        if self.is_tracking_active or getattr(self, "_is_preparing_tracking", False):
            return
        if hasattr(self, "btn_start") and not self.btn_start.isEnabled():
            return

        mode = self.cfg.get("camera_mode", "pscam")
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
            self._update_start_button_state()
            return
        if not ok:
            self._launched_via_insta_open = False
            self._update_start_button_state()
            if not self.isVisible():
                self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMinimized)
                self.show()
                self.raise_()
                self.activateWindow()
            QMessageBox.warning(self, title, msg)
            return

        self._save_settings()

        self._tracking_session_mode = str(mode)
        started = self.controller.start_tracking()
        if not started:
            self._tracking_session_mode = None
            self._launched_via_insta_open = False
            self._update_start_button_state()
            if not self.isVisible():
                self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMinimized)
                self.show()
                self.raise_()
                self.activateWindow()
            return

        self.btn_start.setText("TRACKING IN PROGRESS...")
        self.btn_start.setEnabled(False)
        if self.isVisible():
            self.showMinimized()

    @Slot(bool, str)
    def _on_tracking_finished(self, success: bool, err_msg: str):
        if getattr(self, "_is_closing", False):
            return
        mode = getattr(self, "_tracking_session_mode", None) or self.cfg.get("camera_mode", "pscam")
        self._tracking_session_mode = None
        self._launched_via_insta_open = False
        self.is_tracking_active = False
        self._update_start_button_state()
        self._refresh_play_space_calib_ui()
        # Clear only the minimized flag so a maximized window comes back maximized
        self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMinimized)
        self.show()
        self.raise_()
        self.activateWindow()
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
        if not hasattr(self, "play_space_wizard") or not hasattr(self, "root_stack"):
            return
        mode, idx, _rk, preset, label, ready = self._active_play_space_room_info()
        if mode not in ("pscam", "webcam") or not ready:
            return
        if getattr(self, "is_tracking_active", False) or getattr(self, "_is_preparing_tracking", False):
            return

        prewarmed = None
        try:
            prewarmed = self.controller.camera.take_prewarmed_camera(wait_s=0.25)
        except Exception:
            prewarmed = None

        self.play_space_wizard.start_wizard(
            cfg=self.cfg,
            camera_mode=mode,
            camera_index=idx,
            preset_str=preset,
            camera_label=label,
            prewarmed_camera=prewarmed,
        )
        self.root_stack.slide_to_index(2)

    def _close_play_space_wizard(self) -> None:
        if hasattr(self, "play_space_wizard"):
            self.play_space_wizard.stop_wizard()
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
