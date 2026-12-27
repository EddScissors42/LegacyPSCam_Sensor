"""
Main Application Controller (Facade) for Legacy PSCam Sensor.
Unifies Camera, Device and Session controllers into a clean, single-point API
for the PySide6 / Qt 6 user interface.
"""
import threading
import time
import webbrowser
from typing import Optional, Callable
from PySide6.QtCore import QObject, Signal, Slot

from sensor.config_manager import ConfigManager
from sensor.update_checker import check_latest_release, is_allowed_release_url
from version import __version__
from .camera_controller import CameraController
from .device_controller import DeviceController
from .session_controller import SessionController


class SensorAppController(QObject):
    """
    Central Controller Facade decoupling UI presentation from domain operations.
    Aggregates Camera, Device, and Session subsystems.
    """
    cameras_refreshed = Signal(list)
    pscam_state_changed = Signal(dict)
    tracking_finished = Signal(bool, str)
    update_available = Signal(object)

    def __init__(self, config_manager: Optional[ConfigManager] = None, parent=None):
        super().__init__(parent)
        self.cfg_mgr = config_manager or ConfigManager()
        self.cfg = self.cfg_mgr.config

        # Subsystem controllers
        self.camera = CameraController(self.cfg_mgr, parent=self)
        self.devices = DeviceController(self.cfg_mgr)
        self.session = SessionController(self.cfg_mgr)

        # Connect sub-controller signals
        self.camera.cameras_refreshed.connect(self._on_sub_cameras_refreshed)
        self.camera.pscam_state_changed.connect(self._on_sub_pscam_state_changed)

        self._is_closing = False
        self._update_check_started = False
        self._staged_lock = threading.Lock()
        self._staged_prewarmed_cam = None

    CAMERA_HANDOFF_WAIT_S = 8.0

    @Slot(list)
    def _on_sub_cameras_refreshed(self, cams):
        self.cameras_refreshed.emit(cams)

    @Slot(dict)
    def _on_sub_pscam_state_changed(self, info):
        self.pscam_state_changed.emit(info)

    # =========================================================================
    # PRESENTER DECISIONS (pure, no Qt types)
    # =========================================================================
    _START_TOOLTIPS = {
        "ds4": (
            "Start motion tracking with DualShock 4 controller",
            "DualShock 4 not connected. Connect via USB cable or pair via Bluetooth.",
        ),
        "pscam": (
            "Start tracking with PlayStation Camera (60 FPS)",
            "PlayStation Camera not connected. Connect via USB 3.0 to start tracking.",
        ),
        "webcam": (
            "Start tracking with selected Webcam",
            "No webcam detected. Connect a camera to start tracking.",
        ),
        "phone_cam": (
            "Start tracking with connected Smartphone Camera",
            "Smartphone not connected. Scan the QR code to connect your phone.",
        ),
    }

    @staticmethod
    def start_button_state(
        mode: str,
        *,
        ready: bool,
        tracking_active: bool,
        preparing: bool,
        has_preview_window: bool,
        phone_ctrl_connected: bool,
        unified_webapp: bool,
    ) -> dict:
        """
        Decides what the primary START button (and the shared phone DISCONNECT button) shows.

        Keys: text, enabled, visible, cursor ('pointing' | 'forbidden' | 'wait'), tooltip, and
        show_disconnect (visibility of the DISCONNECT button). A missing key means "leave that
        property alone", and the keys are listed in the order the window applies them.
        """
        if tracking_active:
            if not has_preview_window:
                # No OpenCV preview window to press Q in (macOS): the menu button stops the session.
                return {
                    "text": "STOP TRACKING",
                    "enabled": True,
                    "cursor": "pointing",
                    "tooltip": "Stop the dance tracking session.",
                }
            return {
                "text": "TRACKING IN PROGRESS...",
                "enabled": False,
                "cursor": "forbidden",
                "tooltip": "Dance tracking is currently active.",
            }
        if preparing:
            return {
                "text": "PREPARING DEVICE...",
                "enabled": False,
                "cursor": "wait",
                "tooltip": "Preparing selected sensor before starting tracking...",
            }

        if mode == "phone_ctrl":
            if ready:
                cursor, tip = "pointing", "Start wireless motion play with connected Phone Controller"
            elif phone_ctrl_connected:
                cursor, tip = "forbidden", "Tap 'Enable Motion Sensors' on your phone to start."
            else:
                cursor, tip = "forbidden", "Scan the QR code with your phone to connect."
            return {
                "text": "START PHONE CONTROLLER",
                "enabled": ready,
                "visible": phone_ctrl_connected,
                "show_disconnect": phone_ctrl_connected,
                "cursor": cursor,
                "tooltip": tip,
            }
        if mode == "phone_cam" and unified_webapp:
            # Unified Phone WebApp connects directly to Legacy Lab; no desktop Start Tracking or Disconnect needed
            return {"visible": False, "enabled": False, "show_disconnect": False}

        key = mode if mode in ("ds4", "pscam", "phone_cam") else "webcam"
        tip_ready, tip_missing = SensorAppController._START_TOOLTIPS[key]
        state = {
            "text": "START CONTROLLER (DS4)" if key == "ds4" else "START TRACKING",
            "enabled": ready,
            "visible": ready,
            "cursor": "pointing" if ready else "forbidden",
            "tooltip": tip_ready if ready else tip_missing,
        }
        if key == "phone_cam":
            state["show_disconnect"] = ready
            return state
        return {"show_disconnect": False, **state}

    # =========================================================================
    # HIGH-LEVEL FACADE ACTIONS
    # =========================================================================
    def save_settings(self) -> bool:
        """Persists current configuration to JSON file. Returns False if it could not be written."""
        try:
            return self.cfg_mgr.save() is not False
        except Exception:
            return False

    def release_staged_prewarmed_camera(self) -> None:
        """Releases any staged pre-warmed camera handle not adopted by a tracking session."""
        with self._staged_lock:
            cam = self._staged_prewarmed_cam
            self._staged_prewarmed_cam = None
        if cam is not None:
            try:
                cam.release()
            except Exception:
                pass

    def set_camera_mode(self, mode: str):
        """Switches device input mode (pscam, webcam, phone_cam, ds4, phone_ctrl) with warm-up coordination."""
        self.cfg["camera_mode"] = mode
        self.release_staged_prewarmed_camera()
        if mode in ("pscam", "webcam"):
            self.camera.schedule_warmup(300)
        else:
            self.camera.cancel_warmup()
            if mode == "phone_cam":
                self.devices.ensure_phone_cam_server_started()
            elif mode == "ds4":
                self.devices.get_ds4()
        self.save_settings()

    def validate_pre_tracking(self, mode: Optional[str] = None) -> tuple[bool, str, str]:
        """
        Validates hardware availability before starting live tracking.
        Returns (is_valid, error_title, error_message).
        """
        m = mode or self.cfg.get("camera_mode", "pscam")

        if m == "ds4":
            ds4 = self.devices.get_ds4()
            if not ds4.is_connected:
                perm = bool(self.cfg.get("ds4_permissive_mode", True))
                if not ds4.connect(permissive=perm):
                    return (
                        False,
                        "DualShock 4 Not Detected",
                        "DualShock 4 controller was not detected on this computer!\n\n"
                        "• Connect the DualShock 4 via USB cable, or\n"
                        "• Ensure the DualShock 4 is paired wirelessly via Windows Bluetooth settings.",
                    )
            return True, "", ""

        if m == "pscam":
            ps4_st = self.camera.get_ps4_state()
            if ps4_st.get("bootloader") or ps4_st.get("state") in ("NOT_INSTALLED", "DRIVER_STOPPED"):
                ok, msg = self.camera.initialize_ps4_camera()
                if not ok:
                    return False, "PlayStation Camera Initialization Error", msg
                time.sleep(0.5)
                self.camera.refresh_cameras()

            ps_cams = [c for c in self.camera.camera_list if c.is_pscam]
            cam_idx = self.cfg.get("camera_index", -1)
            is_valid_pscam = any(c.index == cam_idx and c.is_pscam for c in self.camera.camera_list)
            hw_connected = self.camera.is_pscam_connected()

            if (not ps_cams or not is_valid_pscam or cam_idx < 0) and not hw_connected:
                return (
                    False,
                    "PlayStation®Camera Not Connected",
                    "PlayStation®Camera was not detected on this computer!\n\n"
                    "• Ensure the PS4 Camera USB 3.0 Adapter is connected to a USB 3.0 port.\n"
                    "• Verify that the WinUSB driver association is active.",
                )
            if cam_idx < 0 and ps_cams:
                self.cfg["camera_index"] = ps_cams[0].index
            elif cam_idx < 0 and hw_connected:
                self.cfg["camera_index"] = 0
            return True, "", ""

        if m == "phone_ctrl":
            from sensor.phone_controller import get_phone_controller_server
            port = int(self.cfg.get("phone_ctrl_port", 8444))
            srv = get_phone_controller_server(port=port)
            if not srv.running:
                srv.start()
            st = srv.get_status()
            if not st.get("connected", False):
                return (
                    False,
                    "Phone Controller Not Connected",
                    "No smartphone is currently connected to the Phone Controller WebApp!\n\n"
                    "• Scan the QR Code on screen with your iPhone (Safari) or Android (Chrome).\n"
                    "• Ensure your phone is on the same Wi-Fi network as this PC.",
                )
            if not st.get("sensors_active", False):
                return (
                    False,
                    "Motion Sensors Not Enabled",
                    "Your phone is paired, but motion sensors are not streaming yet!\n\n"
                    "• Tap 'Enable Motion Sensors' on your phone screen (required on iPhone Safari) and try again.",
                )
            return True, "", ""

        if m == "phone_cam":
            srv = self.devices.ensure_phone_cam_server_started()
            if not srv.is_client_connected:
                return (
                    False,
                    "Phone Camera Not Connected",
                    "No smartphone is currently connected to the Wi-Fi WebApp!\n\n"
                    "• Scan the QR Code on screen with your Android or iPhone camera.\n"
                    "• Ensure your phone is connected to the same Wi-Fi network as this PC.",
                )
            return True, "", ""

        # Webcam mode
        cam_idx = self.cfg.get("camera_index", -1)
        if cam_idx < 0 or not self.camera.camera_list:
            return (
                False,
                "No Camera Connected",
                "No webcam was detected on this computer.\n\n"
                "Please connect a camera before starting tracking.",
            )
        return True, "", ""

    def validate_pre_tracking_async(
        self,
        mode: Optional[str] = None,
        callback: Optional[Callable[[bool, str, str], None]] = None,
    ) -> None:
        """Runs hardware pre-tracking validation off the Qt main thread to keep UI non-blocking."""
        def _worker():
            try:
                ok, title, msg = self.validate_pre_tracking(mode)
                if ok:
                    # Extract pre-warmed camera off the Qt main thread (avoids blocking UI up to 3.5s)
                    cam = self.camera.take_prewarmed_camera()
                    with self._staged_lock:
                        prev = self._staged_prewarmed_cam
                        self._staged_prewarmed_cam = cam
                    if prev is not None and prev is not cam:
                        try:
                            prev.release()
                        except Exception:
                            pass
            except Exception as e:
                ok, title, msg = False, "Device Initialization Error", str(e)
            if callback:
                try:
                    callback(ok, title, msg)
                except Exception:
                    pass

        threading.Thread(target=_worker, daemon=True, name="PreTrackingValidateThread").start()

    def start_tracking(
        self, on_finished: Optional[Callable[[bool, str], None]] = None, headless: bool = False
    ) -> bool:
        """Adopts pre-warmed camera and launches tracking session asynchronously (headless: no preview window)."""
        if self.session.is_tracking_active:
            return False

        self.camera.set_tracking_active(True)
        self.save_settings()

        with self._staged_lock:
            prewarmed = self._staged_prewarmed_cam
            self._staged_prewarmed_cam = None

        def _handle_finished(success: bool, err_msg: str):
            self.camera.set_tracking_active(False)
            try:
                self.tracking_finished.emit(success, err_msg)
            except RuntimeError:
                pass
            if on_finished:
                try:
                    on_finished(success, err_msg)
                except Exception:
                    pass

        # A webcam opened twice stalls: if the warm-up is still opening the device (Media Foundation takes ~3 s),
        # the session thread waits for it and adopts that camera instead of opening a second one.
        started = self.session.start_tracking(
            prewarmed_camera=prewarmed,
            on_finished=_handle_finished,
            prewarmed_provider=None if prewarmed is not None else (
                lambda: self.camera.take_prewarmed_camera(wait_s=self.CAMERA_HANDOFF_WAIT_S)
            ),
            headless=headless,
        )
        if not started:
            self.camera.set_tracking_active(False)
            if prewarmed is not None:
                try:
                    prewarmed.release()
                except Exception:
                    pass
        return started

    def stop_tracking(self):
        """Terminates active tracking session."""
        self.session.stop_tracking()
        self.camera.set_tracking_active(False)

    def periodic_check(self) -> dict:
        """
        Executes non-blocking periodic diagnostics (PnP changes, PS4 state transitions).
        Called by UI timer (1000ms).
        """
        if self.session.is_tracking_active:
            return {}

        mode = self.cfg.get("camera_mode", "pscam")
        hw_changed = self.camera.check_hardware_changes()
        ps_changed, ps_info = self.camera.check_ps4_state_changed()

        if hw_changed:
            self.camera.refresh_cameras_async()

        res = {
            "hw_changed": hw_changed,
            "ps_changed": ps_changed,
            "ps_info": ps_info,
            "mode": mode,
        }
        return res

    def check_for_updates_async(self, current_version: Optional[str] = None) -> bool:
        """
        Checks GitHub stable Releases in a background daemon thread without blocking the Qt UI.
        Emits `update_available(UpdateInfo)` if a strictly newer stable release is found.
        """
        if self._is_closing or self._update_check_started:
            return False
        self._update_check_started = True
        cur_ver = str(current_version or __version__)

        def _worker():
            info = check_latest_release(cur_ver)
            if info is not None and info.available and not self._is_closing:
                try:
                    self.update_available.emit(info)
                except RuntimeError:
                    pass

        threading.Thread(
            target=_worker,
            daemon=True,
            name="GitHubUpdateCheckThread",
        ).start()
        return True

    def check_for_updates_manual_async(self, callback, current_version: Optional[str] = None) -> bool:
        """Manually queries GitHub Stable/Latest releases in a daemon thread and invokes `callback(info)`."""
        if self._is_closing:
            return False
        cur_ver = str(current_version or __version__)

        def _worker():
            info = check_latest_release(cur_ver, timeout_s=6.0)
            if not self._is_closing:
                if info is not None and info.available:
                    try:
                        self.update_available.emit(info)
                    except RuntimeError:
                        pass
                try:
                    callback(info)
                except Exception:
                    pass

        threading.Thread(
            target=_worker,
            daemon=True,
            name="GitHubManualUpdateCheckThread",
        ).start()
        return True

    def apply_staged_update(self, staged_update) -> bool:
        """
        Launches the atomic Windows update helper, then stops sensors/emulators cleanly.
        The helper waits for this process to exit, so cleanup only happens once it is running:
        if the launch fails (e.g. UAC declined) the app keeps working.
        """
        from sensor.auto_updater import launch_update_helper

        try:
            launched = bool(launch_update_helper(staged_update))
        except Exception as exc:
            print(f"[ERROR] Failed to launch update helper: {exc}")
            launched = False
        if launched:
            self.cleanup()
        return launched

    def open_release_url(self, url: str) -> bool:
        """Opens a validated official GitHub Release URL in the user's default browser."""
        if not is_allowed_release_url(url):
            return False
        try:
            return bool(webbrowser.open(url.strip()))
        except Exception:
            return False

    def cleanup(self):
        """Deterministic, graceful teardown of all application subsystems."""
        self._is_closing = True
        self.release_staged_prewarmed_camera()
        self.camera.set_closing(True)
        self.camera.cancel_warmup(sync=True)
        self.session.cleanup()
        self.devices.cleanup()
        try:
            from sensor.session_logger import get_session_logger
            get_session_logger().close()
        except Exception:
            pass
