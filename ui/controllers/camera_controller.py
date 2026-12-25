"""
Camera Controller for Legacy PSCam Sensor.
Handles PnP device discovery, PlayStation 4 Camera state machine,
DirectShow/WinUSB negotiation, and background warm-up lifecycle with standby throttling.
Decoupled from Qt UI presentation.
"""
import threading
from typing import Any, Dict, List, Optional, Tuple, Callable

from PySide6.QtCore import QObject, QTimer, Signal

from sensor.config_manager import ConfigManager, parse_preset, PRESETS_PSCAM, PRESETS_WEBCAM
from sensor.camera_manager import CameraManager, CameraInfo, LatestFrameCamera


_EARLY_HOLD_LOCK = threading.Lock()
_EARLY_HOLD: Dict[str, Any] = {"thread": None, "cam": None, "cancelled": False}


def early_webcam_hold_params(cfg: dict) -> Optional[dict]:
    """The webcam the Background Mode holds at launch (same settings as the warm-up), or None when it holds none."""
    if not (
        bool(cfg.get("background_mode_enabled", False))
        and str(cfg.get("camera_mode", "pscam")).strip().lower() == "webcam"
        and bool(cfg.get("webcam_hold_in_background", True))
    ):
        return None
    w, h, fps = parse_preset(cfg.get("webcam_preset", "640x480 @ 30 FPS"))
    return {
        "camera_index": cfg.get("camera_index", 0),
        "target_w": w,
        "target_h": h,
        "target_fps": fps,
        "is_pscam": False,
        "orientation": int(cfg.get("camera_orientation", 0)),
        "ps4_eye": "right",
        "ps4_backend_mode": str(cfg.get("ps4_camera_backend", "native")).strip().lower(),
        "is_phone_cam": False,
    }


def start_early_webcam_hold(cfg: dict) -> bool:
    """
    Opens the Background Mode webcam the moment the app starts, before the window and MediaPipe are built.
    Legacy Lab takes a webcam about 4-5 s after it opens, and the hold that waited for the hidden window
    arrived later (Media Foundation alone needs ~3 s to open it). The camera controller adopts this camera.
    """
    params = early_webcam_hold_params(cfg)
    if params is None:
        return False

    def _open() -> None:
        try:
            cam = LatestFrameCamera(**params, is_prewarming=True)
        except Exception:
            cam = None
        with _EARLY_HOLD_LOCK:
            if _EARLY_HOLD["cancelled"] and cam is not None:
                try:
                    cam.release()
                except Exception:
                    pass
                cam = None
            _EARLY_HOLD["cam"] = cam

    t = threading.Thread(target=_open, daemon=True, name="EarlyWebcamHold")
    with _EARLY_HOLD_LOCK:
        _EARLY_HOLD.update(thread=t, cam=None, cancelled=False)
    t.start()
    return True


def _take_early_webcam_hold(wait_s: float) -> Optional[LatestFrameCamera]:
    with _EARLY_HOLD_LOCK:
        t = _EARLY_HOLD["thread"]
    if t is None:
        return None
    t.join(timeout=max(0.0, float(wait_s)))
    if t.is_alive():
        return None
    with _EARLY_HOLD_LOCK:
        cam = _EARLY_HOLD["cam"]
        _EARLY_HOLD.update(thread=None, cam=None)
    return cam


def _cancel_early_webcam_hold() -> None:
    """Releases the launch hold now, or as soon as its camera finishes opening."""
    with _EARLY_HOLD_LOCK:
        _EARLY_HOLD["cancelled"] = True
        cam = _EARLY_HOLD["cam"]
        _EARLY_HOLD.update(thread=None, cam=None)
    if cam is not None:
        try:
            cam.release()
        except Exception:
            pass


class CameraController(QObject):
    """
    Coordinates camera hardware discovery, PS4 Camera state management,
    and instant-start background pre-warming.
    """
    cameras_refreshed = Signal(list)
    pscam_state_changed = Signal(dict)

    def __init__(self, config_manager: Optional[ConfigManager] = None, parent=None):
        super().__init__(parent)
        self.cfg_mgr = config_manager or ConfigManager()
        self.cfg = self.cfg_mgr.config

        self.camera_list: List[CameraInfo] = []
        self._is_refreshing_cams = False
        self._last_hw_snapshot = ()
        self._last_pscam_state = None

        # Camera pre-warming state (instant 0s startup for START TRACKING)
        self._prewarmed_camera: Optional[LatestFrameCamera] = None
        self._warmup_thread: Optional[threading.Thread] = None
        self._closer_thread: Optional[threading.Thread] = None
        self._warmup_gen: int = 0
        self._warmup_lock = threading.Lock()
        self._warmup_timer = QTimer(self)
        self._warmup_timer.setSingleShot(True)
        self._warmup_timer.timeout.connect(self._warmup_timer_fired)

        self._is_closing = False
        self._is_tracking_active = False
        # Background Mode turns camera pre-warming off: no camera is opened until Just Dance wakes tracking
        self._warmup_enabled = True

    def set_tracking_active(self, active: bool):
        self._is_tracking_active = bool(active)

    def set_warmup_enabled(self, enabled: bool) -> None:
        """Allows or forbids camera pre-warming; forbidding it also closes a pre-warmed camera (LED off)."""
        self._warmup_enabled = bool(enabled)
        if not self._warmup_enabled:
            self.cancel_warmup(sync=False)

    @property
    def warmup_enabled(self) -> bool:
        return bool(getattr(self, "_warmup_enabled", True))

    def set_closing(self, closing: bool):
        self._is_closing = bool(closing)
        if closing:
            self.cancel_warmup(sync=True)

    # =========================================================================
    # HARDWARE & PNP DISCOVERY
    # =========================================================================
    def get_hardware_snapshot(self) -> tuple:
        """Returns PnP hardware device instance tuple (<3ms via Win32 CfgMgr32)."""
        return CameraManager.get_hardware_snapshot()

    def _record_hw_baseline(self) -> None:
        """Remembers the PnP state a discovery saw, so the periodic check does not repeat that discovery."""
        try:
            self._last_hw_snapshot = self.get_hardware_snapshot()
        except Exception:
            pass

    def check_hardware_changes(self) -> bool:
        """Checks if USB camera hardware was plugged/unplugged since the last discovery."""
        current_snapshot = self.get_hardware_snapshot()
        if current_snapshot != self._last_hw_snapshot:
            self._last_hw_snapshot = current_snapshot
            try:
                from sensor.ps4_backend import PS4DriverInstaller
                PS4DriverInstaller.invalidate_cache()
            except Exception:
                pass
            return True
        return False

    def refresh_cameras(self, probe_hardware: bool = False) -> List[CameraInfo]:
        """Synchronously enumerates present cameras and updates internal cache."""
        self._record_hw_baseline()
        try:
            cams = CameraManager.enumerate_cameras(probe_hardware=probe_hardware)
        except Exception:
            cams = []
        self.camera_list = cams
        return cams

    def refresh_cameras_if_changed(self) -> bool:
        """Rediscovers cameras in the background only if a device was plugged or unplugged since the last discovery."""
        if not self.camera_list or self.check_hardware_changes():
            return self.refresh_cameras_async()
        return False

    def refresh_cameras_async(self, callback: Optional[Callable[[List[CameraInfo]], None]] = None) -> bool:
        """Asynchronously enumerates cameras on a background thread without blocking UI.
        Returns True if a background scan was launched, False if skipped."""
        if self._is_refreshing_cams or self._is_tracking_active or self._is_closing:
            return False
        self._is_refreshing_cams = True

        def worker():
            try:
                if self._is_tracking_active or self._is_closing:
                    return
                self._record_hw_baseline()
                try:
                    cams = CameraManager.enumerate_cameras()
                except Exception:
                    cams = []
                if not self._is_closing and not self._is_tracking_active:
                    self.camera_list = cams
                    try:
                        self.cameras_refreshed.emit(cams)
                    except RuntimeError:
                        pass
                    if callback:
                        callback(cams)
            finally:
                self._is_refreshing_cams = False

        threading.Thread(target=worker, daemon=True, name="CameraRefreshThread").start()
        return True

    # =========================================================================
    # PLAYSTATION 4 CAMERA STATE MACHINE
    # =========================================================================
    def get_ps4_state(self) -> dict:
        """Returns lifecycle dictionary for PlayStation 4 Camera."""
        return CameraManager.get_ps4_camera_state()

    def check_ps4_state_changed(self) -> Tuple[bool, dict]:
        """Checks if PS4 Camera state transitioned (e.g. from Bootloader to Ready)."""
        info = self.get_ps4_state()
        state_key = (info.get("state"), info.get("running"))
        if self._last_pscam_state != state_key:
            self._last_pscam_state = state_key
            self.pscam_state_changed.emit(info)
            return True, info
        return False, info

    def is_pscam_connected(self) -> bool:
        """Returns True if a PlayStation 4 Camera is ready or present on USB."""
        if CameraManager.is_ps4_hardware_connected():
            return True
        return any(c.is_pscam for c in self.camera_list)

    def initialize_ps4_camera(self) -> Tuple[bool, str]:
        """Ensures firmware upload and WinUSB association for PS4 Camera."""
        return CameraManager.initialize_ps4_camera()

    def launch_pscam_tray(self) -> Tuple[bool, str]:
        """Launches legacy PSCam4Win tray if installed."""
        return CameraManager.launch_pscam_tray()

    def is_camera_accessible(self, mode: Optional[str] = None) -> bool:
        """Returns True if the current mode has a valid, connected camera."""
        m = mode or self.cfg.get("camera_mode", "pscam")
        if m in ("ds4", "phone_ctrl"):
            return True
        elif m == "pscam":
            st = self.get_ps4_state().get("state", "DISCONNECTED")
            return st == "READY"
        elif m == "phone_cam":
            try:
                if bool(self.cfg.get("webapp_controller_enabled", True)):
                    from webapp.server import get_phone_webapp_server
                    return bool(get_phone_webapp_server().is_client_connected)
                import sensor
                return bool(sensor.get_phone_camera_server().is_client_connected)
            except Exception:
                return False
        else:
            webcams = [c for c in self.camera_list if not c.is_pscam]
            if not webcams and not any(c.is_pscam for c in self.camera_list):
                webcams = self.camera_list
            return len(webcams) > 0

    # =========================================================================
    # BACKGROUND CAMERA PRE-WARMING (INSTANT START)
    # =========================================================================
    def schedule_warmup(self, delay_ms: int = 350):
        """Schedules camera pre-warming with debounce so UI remains ultra-responsive."""
        if self._is_closing or self._is_tracking_active or not getattr(self, "_warmup_enabled", True):
            return
        self._warmup_timer.start(delay_ms)

    def _warmup_timer_fired(self):
        self.start_warmup_async()

    def cancel_warmup(self, sync: bool = False):
        """Cancels any pending warm-up (invalidating in-flight workers) and releases pre-warmed camera."""
        _cancel_early_webcam_hold()
        if self._warmup_timer.isActive():
            self._warmup_timer.stop()
        with self._warmup_lock:
            self._warmup_gen = getattr(self, "_warmup_gen", 0) + 1
            cam = self._prewarmed_camera
            self._prewarmed_camera = None
            th = self._warmup_thread
            self._warmup_thread = None
            prev_closer = self._closer_thread

        if sync:
            if prev_closer is not None and prev_closer.is_alive():
                try:
                    prev_closer.join(timeout=2.0)
                except Exception:
                    pass
            if th is not None and th.is_alive():
                try:
                    th.join(timeout=1.5)
                except Exception:
                    pass
            if cam is not None:
                try:
                    cam.release()
                except Exception:
                    pass
            return

        if cam is None and (th is None or not th.is_alive()):
            return

        def _close_cam():
            try:
                if prev_closer is not None and prev_closer.is_alive():
                    try:
                        prev_closer.join(timeout=2.0)
                    except Exception:
                        pass
                if th is not None and th.is_alive():
                    try:
                        th.join(timeout=1.5)
                    except Exception:
                        pass
                if cam is not None:
                    try:
                        cam.release()
                    except Exception:
                        pass
            finally:
                with self._warmup_lock:
                    if self._closer_thread is threading.current_thread():
                        self._closer_thread = None

        closer = threading.Thread(target=_close_cam, daemon=True, name="CameraPrewarmCloser")
        with self._warmup_lock:
            self._closer_thread = closer
        closer.start()

    def start_warmup_async(self):
        """Asynchronously pre-negotiates camera in low-CPU standby mode (<0.4% CPU)."""
        if self._is_closing or self._is_tracking_active or not getattr(self, "_warmup_enabled", True):
            return
        mode = self.cfg.get("camera_mode", "pscam")
        if mode not in ("pscam", "webcam"):
            return

        with self._warmup_lock:
            # If a warmup worker thread is already in flight, do not spawn duplicate threads
            if self._warmup_thread is not None and self._warmup_thread.is_alive():
                return
            my_gen = getattr(self, "_warmup_gen", 0)

        def _warmup_worker():
            try:
                self._claim_early_hold(5.0)   # the webcam opened at launch, if any, is the warm camera
                # Wait for any previous background closer to finish releasing DirectShow/WinUSB handles
                with self._warmup_lock:
                    closer = self._closer_thread
                if closer is not None and closer.is_alive():
                    try:
                        closer.join(timeout=2.0)
                    except Exception:
                        pass

                if self._is_closing or self._is_tracking_active or my_gen != getattr(self, "_warmup_gen", 0):
                    return

                cam_idx = self.cfg.get("camera_index", 0)
                if mode == "pscam":
                    ps_cams = [c for c in self.camera_list if c.is_pscam]
                    if ps_cams:
                        cam_idx = ps_cams[0].index
                    preset_str = self.cfg.get("pscam_preset", "1280x800 @ 60 FPS")
                else:
                    preset_str = self.cfg.get("webcam_preset", "640x480 @ 30 FPS")

                w, h, target_fps = parse_preset(preset_str)
                camera_orientation = int(self.cfg.get("camera_orientation", 0))
                ps4_eye = "right"
                ps4_backend_mode = str(self.cfg.get("ps4_camera_backend", "native")).strip().lower()

                with self._warmup_lock:
                    if self._is_closing or self._is_tracking_active or my_gen != getattr(self, "_warmup_gen", 0):
                        return

                    # If already running and compatible, preserve it
                    if (
                        self._prewarmed_camera is not None
                        and getattr(self._prewarmed_camera, "running", False)
                        and getattr(self._prewarmed_camera, "is_compatible", lambda **k: True)(
                            camera_index=cam_idx,
                            target_w=w,
                            target_h=h,
                            target_fps=target_fps,
                            is_pscam=(mode == "pscam"),
                            orientation=camera_orientation,
                            ps4_eye=ps4_eye,
                            ps4_backend_mode=ps4_backend_mode,
                            is_phone_cam=False,
                        )
                    ):
                        return

                    # Release stale instance if settings changed
                    old_cam = self._prewarmed_camera
                    self._prewarmed_camera = None

                if old_cam is not None:
                    try:
                        old_cam.release()
                    except Exception:
                        pass

                if self._is_closing or self._is_tracking_active or my_gen != getattr(self, "_warmup_gen", 0):
                    return

                # If PS4 Camera, ensure driver is ready before DirectShow/WinUSB connect
                if mode == "pscam" and ps4_backend_mode != "pscam4win":
                    CameraManager.initialize_ps4_camera()

                if self._is_closing or self._is_tracking_active or my_gen != getattr(self, "_warmup_gen", 0):
                    return

                try:
                    cam = LatestFrameCamera(
                        camera_index=cam_idx,
                        target_w=w,
                        target_h=h,
                        target_fps=target_fps,
                        is_pscam=(mode == "pscam"),
                        orientation=camera_orientation,
                        ps4_eye=ps4_eye,
                        ps4_backend_mode=ps4_backend_mode,
                        is_phone_cam=False,
                        is_prewarming=True,
                    )
                    with self._warmup_lock:
                        # A session that started meanwhile adopts this camera (take_prewarmed_camera waits for it):
                        # releasing it now would stop the stream the session is about to use.
                        if self._is_closing or my_gen != getattr(self, "_warmup_gen", 0) or not getattr(self, "_warmup_enabled", True):
                            cam.release()
                        else:
                            self._prewarmed_camera = cam
                            print(f"[WARMUP] Câmera pré-aquecida pronta em standby: {w}x{h}@{target_fps}fps")
                except Exception:
                    with self._warmup_lock:
                        self._prewarmed_camera = None
            finally:
                with self._warmup_lock:
                    if self._warmup_thread is threading.current_thread():
                        self._warmup_thread = None

        t = threading.Thread(target=_warmup_worker, daemon=True, name="CameraWarmupThread")
        with self._warmup_lock:
            self._warmup_thread = t
        t.start()

    def _claim_early_hold(self, wait_s: float) -> None:
        """Adopts the webcam opened at launch (`start_early_webcam_hold`) as the pre-warmed camera."""
        cam = _take_early_webcam_hold(wait_s)
        if cam is None:
            return
        with self._warmup_lock:
            if self._prewarmed_camera is None and not self._is_closing and getattr(self, "_warmup_enabled", True):
                self._prewarmed_camera = cam
                cam = None
        if cam is not None:
            try:
                cam.release()
            except Exception:
                pass

    def take_prewarmed_camera(self, wait_s: float = 1.5) -> Optional[LatestFrameCamera]:
        """
        Atomically extracts the pre-warmed camera instance for handoff to tracking session. `wait_s` bounds the wait
        for a warm-up still opening the device; never pass a long wait from the Qt main thread.
        """
        self._claim_early_hold(wait_s)
        with self._warmup_lock:
            closer = self._closer_thread
            th = self._warmup_thread
        if closer is not None and closer.is_alive():
            try:
                closer.join(timeout=2.0)
            except Exception:
                pass
        if th is not None and th.is_alive():
            try:
                th.join(timeout=max(0.0, float(wait_s)))
            except Exception:
                pass

        with self._warmup_lock:
            cam = self._prewarmed_camera
            self._prewarmed_camera = None
            # A warm-up still opening the device stays known, so a later call (the session thread) can wait for it
            if self._warmup_thread is not None and not self._warmup_thread.is_alive():
                self._warmup_thread = None
            return cam

    # =========================================================================
    # PRESETS & UTILITIES
    # =========================================================================
    @staticmethod
    def get_presets_for_mode(mode: str) -> List[str]:
        if mode == "pscam":
            return PRESETS_PSCAM
        elif mode == "webcam":
            return PRESETS_WEBCAM
        return PRESETS_WEBCAM

    @staticmethod
    def parse_preset(preset_str: str) -> Tuple[int, int, int]:
        return parse_preset(preset_str)
