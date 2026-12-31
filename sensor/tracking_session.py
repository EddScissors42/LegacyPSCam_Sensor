"""
Tracking Session Runner for Legacy PSCam Sensor.
Coordinates camera stream, MediaPipe pose processing (1P & 2P),
shared memory output, and OpenCV HUD preview window.
"""
import os
import threading
import time
import math
import cv2
import ctypes
from ctypes import wintypes
import numpy as np
from typing import Tuple
from sensor.camera_manager import LatestFrameCamera, CameraManager
from sensor.kinect_shared_memory import get_kinect_bridge
from sensor.config_manager import parse_preset
from skalitz.vision.gesture_detector import (
    ArmRaiseGestureDetector,
)
from skalitz.logging_bridge import set_logger_sink
from sensor.gesture_win32 import (
    dispatch_enter_keystroke,
    is_legacy_lab_running,
    is_legacy_2018_foreground,
)


def _extract_joint_xyz(j):
    """Module-level joint position extractor (avoids per-frame closure allocation in 60 FPS loop)."""
    if isinstance(j, (tuple, list)) and len(j) >= 3:
        return (float(j[0]), float(j[1]), float(j[2]))
    return (float(getattr(j, "x", 0.0)), float(getattr(j, "y", 0.0)), float(getattr(j, "z", 0.0)))


def _extract_joint_conf(j) -> float:
    """Module-level joint confidence extractor."""
    if isinstance(j, (tuple, list)) and len(j) >= 4:
        return float(j[3])
    return float(getattr(j, "confidence", 1.0))


def _safe_destroy_window(window_name: str) -> None:
    """Destroys only the specific OpenCV tracking window without disrupting unrelated windows."""
    try:
        cv2.destroyWindow(window_name)
    except Exception:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


def fit_window_size(frame_w: int, frame_h: int, max_w: int = 1280, max_h: int = 800) -> Tuple[int, int]:
    """Window size matching the camera image aspect ratio (no black borders), capped to max_w x max_h."""
    fw = max(1, int(frame_w))
    fh = max(1, int(frame_h))
    scale = min(1.0, max_w / float(fw), max_h / float(fh))
    return max(320, int(round(fw * scale))), max(240, int(round(fh * scale)))


def apply_pip_window_state(
    window_name: str,
    pip_active: bool,
    frame_w: int,
    frame_h: int,
    normal_size: Tuple[int, int],
) -> None:
    """
    Switches the OpenCV tracking window between compact Always-On-Top Picture-in-Picture (PiP)
    mode (320px wide, proportional height, HWND_TOPMOST) and standard window mode.
    """
    if pip_active:
        pip_w = 320
        pip_h = max(180, int(round(320 * (frame_h / float(max(1, frame_w))))))
        target_w, target_h = pip_w, pip_h
    else:
        target_w, target_h = normal_size

    try:
        cv2.resizeWindow(window_name, target_w, target_h)
    except Exception:
        pass

    try:
        if hasattr(cv2, "WND_PROP_TOPMOST"):
            cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1.0 if pip_active else 0.0)
    except Exception:
        pass

    if os.name == "nt":
        try:
            user32 = _get_user32()
            if user32 is not None:
                hwnd = user32.FindWindowW(None, window_name)
                if hwnd:
                    # HWND_TOPMOST = -1, HWND_NOTOPMOST = -2
                    z_order = wintypes.HWND(-1 if pip_active else -2)
                    SWP_NOMOVE = 0x0002
                    SWP_NOSIZE = 0x0001
                    SWP_SHOWWINDOW = 0x0040
                    user32.SetWindowPos(hwnd, z_order, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW)
        except Exception:
            pass


_USER32_CACHE = None
_APP_HICONS_CACHE = None


def _get_user32():
    """Returns a private WinDLL('user32') instance with one-time ctypes signatures."""
    global _USER32_CACHE
    if _USER32_CACHE is not None:
        return _USER32_CACHE
    if os.name != "nt":
        return None
    u32 = ctypes.WinDLL("user32")
    u32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
    u32.FindWindowW.restype = wintypes.HWND
    u32.LoadImageW.argtypes = [
        wintypes.HINSTANCE,
        wintypes.LPCWSTR,
        wintypes.UINT,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.UINT,
    ]
    u32.LoadImageW.restype = wintypes.HANDLE
    u32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    u32.SendMessageW.restype = ctypes.c_ssize_t
    u32.IsIconic.argtypes = [wintypes.HWND]
    u32.IsIconic.restype = wintypes.BOOL
    u32.GetForegroundWindow.argtypes = []
    u32.GetForegroundWindow.restype = wintypes.HWND
    u32.SetWindowPos.argtypes = [
        wintypes.HWND,
        wintypes.HWND,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.UINT,
    ]
    u32.SetWindowPos.restype = wintypes.BOOL
    _USER32_CACHE = u32
    return u32


def apply_window_icon(window_name: str) -> None:
    """
    Applies the bundled multi-resolution `app_icon.ico` directly to an OpenCV Win32 window
    (title bar, Alt+Tab, and Windows Taskbar) via LoadImageW + WM_SETICON.
    """
    if os.name != "nt":
        return
    try:
        from assets import ICON_APP_ICO_PATH
        if not ICON_APP_ICO_PATH or not ICON_APP_ICO_PATH.exists():
            return
        user32 = _get_user32()
        if user32 is None:
            return

        hwnd = user32.FindWindowW(None, window_name)
        if not hwnd:
            return
        IMAGE_ICON = 1
        LR_LOADFROMFILE = 0x0010
        WM_SETICON = 0x0080
        ICON_SMALL = 0
        ICON_BIG = 1
        global _APP_HICONS_CACHE
        if _APP_HICONS_CACHE is None:
            ico_str = str(ICON_APP_ICO_PATH)
            h_small = user32.LoadImageW(None, ico_str, IMAGE_ICON, 16, 16, LR_LOADFROMFILE)
            h_big = user32.LoadImageW(None, ico_str, IMAGE_ICON, 32, 32, LR_LOADFROMFILE)
            _APP_HICONS_CACHE = (h_small, h_big)
        h_small, h_big = _APP_HICONS_CACHE
        if h_small:
            user32.SendMessageW(hwnd, WM_SETICON, ICON_SMALL, h_small)
        if h_big:
            user32.SendMessageW(hwnd, WM_SETICON, ICON_BIG, h_big)
    except Exception:
        pass


_last_failure = ""


def _note_failure(tag: str, what: str, exc: BaseException) -> None:
    """Keeps and logs why a session failed: the packaged app has no console to print to."""
    global _last_failure
    _last_failure = str(exc) or type(exc).__name__
    print(f"[ERROR] {what}: {exc}")
    try:
        from sensor.session_logger import get_session_logger
        get_session_logger().log_event("ERROR", tag, f"{what}: {exc}")
    except Exception:
        pass


def take_last_failure() -> str:
    """Why the last session failed, once ("" when nothing was noted)."""
    global _last_failure
    text, _last_failure = _last_failure, ""
    return text


def hook_problem_text(code) -> str:
    from skalitz.overlay import hook_problem_text as text
    return text(code)


def is_window_minimized(hwnd) -> bool:
    """Fast Win32 IsIconic check (<0.005 ms) to skip OpenCV preview work while minimized."""
    if os.name != "nt" or not hwnd:
        return False
    try:
        user32 = _get_user32()
        return bool(user32 and user32.IsIconic(hwnd))
    except Exception:
        return False


def is_window_background(hwnd) -> bool:
    """
    Fast Win32 GetForegroundWindow check (<0.005 ms) to throttle invisible OpenCV preview
    rendering to 4 Hz when Just Dance runs fullscreen in front of the preview window.
    """
    if os.name != "nt" or not hwnd:
        return False
    try:
        user32 = _get_user32()
        if user32 is None:
            return False
        fg = user32.GetForegroundWindow()
        return bool(fg) and int(fg) != int(hwnd)
    except Exception:
        return False


def _find_window_hwnd(window_name: str):
    if os.name != "nt":
        return None
    try:
        user32 = _get_user32()
        return user32.FindWindowW(None, window_name) if user32 else None
    except Exception:
        return None


class _PROCESS_POWER_THROTTLING_STATE(ctypes.Structure):
    _fields_ = [
        ("Version", wintypes.DWORD),
        ("ControlMask", wintypes.DWORD),
        ("StateMask", wintypes.DWORD),
    ]


def set_realtime_process_qos(enable: bool = True, low_core_guard: bool = False) -> None:
    """
    Delegates process QoS to `sensor.cpu_scheduler.CpuScheduler.configure_process_qos`
    (ABOVE_NORMAL_PRIORITY_CLASS + Windows 11 EcoQoS opt-out during active tracking,
    or NORMAL_PRIORITY_CLASS when `low_core_guard=True` on <= 4-thread CPUs).
    """
    try:
        from sensor.cpu_scheduler import CpuScheduler
        CpuScheduler.configure_process_qos(enable=enable, low_core_guard=low_core_guard)
    except Exception:
        pass


def set_high_resolution_timer(enable=True):
    """
    Enables/disables Windows 1ms high-resolution timer via winmm and ntdll
    to guarantee smooth 60 FPS pacing for camera grab, MediaPipe, and IPC DLL.
    """
    try:
        cur = ctypes.c_ulong()
        if enable:
            ctypes.windll.winmm.timeBeginPeriod(1)
            ctypes.windll.ntdll.NtSetTimerResolution(ctypes.c_ulong(10000), 1, ctypes.byref(cur))
        else:
            ctypes.windll.ntdll.NtSetTimerResolution(ctypes.c_ulong(10000), 0, ctypes.byref(cur))
            ctypes.windll.winmm.timeEndPeriod(1)
    except Exception:
        pass


# Latest phone energy calibration result of the running session (read by the Experimental page)
_ENERGY_CALIBRATION_LOCK = threading.Lock()
_ENERGY_CALIBRATION_STATUS: dict = {}


def get_energy_calibration_status() -> dict:
    """Copy of the phone energy calibration status: empty when no phone is paired for it."""
    with _ENERGY_CALIBRATION_LOCK:
        return dict(_ENERGY_CALIBRATION_STATUS)


def _sync_energy_scale(config, tracker, applied):
    """Pushes a changed `energy_scale` (Experimental slider) into every player slot while tracking runs."""
    try:
        value = min(1.0, max(0.30, float(config.get("energy_scale", 1.0))))
    except (TypeError, ValueError):
        value = 1.0
    if value != applied:
        for slot in getattr(tracker, "slots", None) or []:
            slot_cfg = getattr(slot, "cfg", None)
            if isinstance(slot_cfg, dict):
                slot_cfg["energy_scale"] = value
    return value


def _publish_energy_calibration(calibrator, current_scale, session_logger) -> None:
    """Runs the phone energy comparison when due and publishes the result for the Experimental page and the log."""
    status = calibrator.update(time.perf_counter(), current_scale if current_scale is not None else 1.0)
    if status is None:
        return
    with _ENERGY_CALIBRATION_LOCK:
        _ENERGY_CALIBRATION_STATUS.update(status)
        _ENERGY_CALIBRATION_STATUS["active"] = True
        _ENERGY_CALIBRATION_STATUS["energy_scale"] = current_scale
    if status.get("ready"):
        try:
            session_logger.log_throttled(
                "phone_energy_calibration", "INFO", "ENERGY",
                f"Phone energy calibration: camera hand ({status.get('hand')}) moves "
                f"{1.0 / max(1e-6, status['ratio']):.2f}x the phone over {status['windows']} windows "
                f"(match {status.get('corr', 0.0):.2f}); suggested energy_scale {status['suggested']:.2f} "
                f"(now {current_scale:.2f}).",
                interval_s=20.0,
            )
        except Exception:
            pass


def relay_worker_count(logical_cores: int) -> int:
    """
    Relay workers for a 60 FPS session: 2. Speed now comes from giving each MediaPipe call 2 CPU threads
    (`default_pose_cpu_threads`): on an i5-1334U, 2 workers x 2 threads gave 72 poses/s, while a third
    single-thread worker gave no gain (43 against 46 poses/s).
    """
    return 2


def _resolve_camera_index(mode: str, cam_idx: int) -> int:
    """Camera index of the session: a negative index (auto) picks the first PS Camera (pscam) or the first camera."""
    if cam_idx < 0 and mode != "phone_cam":
        cams = CameraManager.enumerate_cameras()
        ps_cams = [c for c in cams if c.is_pscam]
        if mode == "pscam" and ps_cams:
            return ps_cams[0].index
        if cams:
            return cams[0].index
        return 0
    return cam_idx


def _preset_for_mode(config, mode: str) -> str:
    """Resolution/FPS preset string configured for the camera mode."""
    if mode == "pscam":
        return config.get("pscam_preset", "1280x800 @ 60 FPS")
    if mode == "phone_cam":
        return config.get("phone_cam_preset", "640x480 @ 30 FPS")
    return config.get("webcam_preset", "640x480 @ 30 FPS")


def _compute_ipc_caps(config, low_end_mode: bool) -> Tuple[float, float, float]:
    """(tracking_fps_cap, bgra_fps_cap, silhouette_hz) for the pose and image workers."""
    # Tracking runs at a steady 30 frames/s by default; the PS4 Camera still captures at 60 (stereo and
    # exposure unchanged) and every second frame is used. 0 = every camera frame.
    tracking_fps_cap = max(0.0, min(120.0, float(config.get("tracking_fps_cap", 30.0) or 0.0)))
    raw_bgra_cap = float(config.get("ipc_bgra_fps_cap", 30.0))
    bgra_fps_cap = 12.0 if low_end_mode else max(0.0, raw_bgra_cap)
    silhouette_hz = max(0.0, min(60.0, float(config.get("ipc_silhouette_hz", 30.0))))
    if silhouette_hz > 0.0 and bgra_fps_cap >= silhouette_hz:
        # The silhouette is already paced at or below the image cap: every paced frame carries the image
        # (the cap would otherwise drop the image from frames that arrive a few ms early on the grid).
        bgra_fps_cap = 0.0
    return tracking_fps_cap, bgra_fps_cap, silhouette_hz


def _should_enable_1p_relay(config, low_end_mode: bool, target_fps, logical_cores: int) -> bool:
    """
    The relay pipelines 1-pose MediaPipe calls on parallel workers: always for 1P, and for 2P-4P while
    only one dancer is in view (the tracker switches to the 2P and 3P/4P paths as dancers join).
    """
    return (
        (not low_end_mode)
        and bool(config.get("relay_1p_enabled", True))
        and float(target_fps) >= 50.0
        and logical_cores >= 6
    )


def _room_calibration_values(tracker):
    """(pitch_deg, floor_y_norm) of player 1 worth persisting (>= 20 samples each); None where not converged."""
    p0_slot = tracker.slots[0] if getattr(tracker, "slots", None) else None
    if p0_slot is None:
        return None, None
    p0_cal = getattr(p0_slot, "calibrator", None)
    p0_bc = getattr(p0_slot, "body_cache", None)
    save_pitch = (
        float(p0_cal.camera_pitch_deg)
        if (
            p0_cal is not None
            and len(getattr(p0_cal, "_pitch_samples", ())) >= 20
            and not getattr(p0_cal, "_pitch_from_torso", False)  # a posture, not proven to be the camera
        )
        else None
    )
    save_floor = (
        float(p0_bc.floor_y_norm)
        if (
            p0_bc is not None
            and getattr(p0_bc, "floor_y_norm", None) is not None
            and int(getattr(p0_bc, "_floor_samples", 0)) >= 20
        )
        else None
    )
    return save_pitch, save_floor


def _has_wizard_room_profile(config, room_key: str) -> bool:
    """True when the live config holds an explicit Skalitz Tuner calibration for this camera (never overwritten)."""
    _existing_rc = config.get("room_calibration_cache")
    _existing_re = _existing_rc.get(room_key) if isinstance(_existing_rc, dict) else None
    from skalitz.kinematics.play_space_calibrator import play_space_calibration_enabled
    return (
        play_space_calibration_enabled()
        and isinstance(_existing_re, dict)
        and bool(_existing_re.get("calibrated_via_wizard"))
    )


def _log_tuner_profile(session_logger, session_cfg, room_key: str) -> None:
    """Logs whether the Skalitz Tuner profile of this camera is applied or skipped by the safety gate."""
    try:
        from skalitz.kinematics.play_space_calibrator import (
            compute_play_space_score,
            is_room_calibration_usable,
            play_space_calibration_enabled,
        )
        _rc = session_cfg.get("room_calibration_cache")
        _re = _rc.get(room_key) if isinstance(_rc, dict) else None
        if play_space_calibration_enabled() and isinstance(_re, dict) and _re.get("calibrated_via_wizard"):
            if is_room_calibration_usable(_re):
                _rep = compute_play_space_score(_re)
                session_logger.log_event(
                    "INFO",
                    "TUNER",
                    f"Applied Skalitz Tuner profile '{room_key}': Z={_re.get('baseline_z_m')}m, "
                    f"span={_re.get('span_x_m')}m, center_x={_re.get('center_x_offset_norm')}, "
                    f"floor_y={_re.get('floor_y_norm')}, pitch={_re.get('pitch_deg')}deg, "
                    f"wall_z={_re.get('empty_room_z_m')}m (Score {_rep.score}/100 - {_rep.rating})",
                )
            else:
                session_logger.log_event(
                    "INFO",
                    "TUNER",
                    f"Skipped Skalitz Tuner profile '{room_key}' via safety gate "
                    f"(too close / bust framing: Z={_re.get('baseline_z_m')}m, framing={_re.get('body_framing')})",
                )
    except Exception:
        pass


def _build_telemetry_summary(
    dur, total_frames, preview_frames, cv2_threads, image_worker, camera, gpu_snap, gpu_aux_worker, turbo_stats,
    pool_stats,
) -> dict:
    """Session summary metrics handed to `stop_telemetry_tracking`."""
    pool_allocs, pool_reuses = pool_stats
    return {
        "duration_s": dur,
        "total_frames": total_frames,
        "preview_frames": preview_frames,
        "avg_fps": round(total_frames / max(1.0, dur), 1),
        "cv2_threads": cv2_threads,
        "ipc_img_writes": image_worker.writes_completed,
        "ipc_bgra_writes": int(getattr(image_worker, "bgra_writes", 0)),
        "ipc_mask_only_writes": int(getattr(image_worker, "mask_only_writes", 0)),
        "ipc_img_dropped": image_worker.dropped_stale,
        "ipc_img_ema_ms": round(image_worker.write_ms_ema, 2),
        "mask_offload_ema_ms": round(getattr(image_worker, "mask_build_ms_ema", 0.0), 2),
        "frame_pool_allocs": pool_allocs,
        "frame_pool_reuses": pool_reuses,
        "parallel_2p_pct": turbo_stats.get("parallel_2p_pct", 0.0),
        "relay_1p_pct": turbo_stats.get("relay_1p_pct", 0.0),
        "webcam_recoveries": int(getattr(camera, "_stall_recovery_count", 0)),
        "gpu_backend": gpu_snap.get("active_backend", "cpu_disabled"),
        "gpu_aux_jobs": gpu_aux_worker.jobs_completed if gpu_aux_worker else 0,
        "gpu_aux_hits": gpu_aux_worker.cache_hits if gpu_aux_worker else 0,
        "gpu_aux_ema_ms": round(gpu_aux_worker.gpu_ms_ema, 2) if gpu_aux_worker else 0.0,
        "gpu_preproc_ema_ms": gpu_snap.get("preproc_ms_ema", 0.0),
        "infer_ema_ms": gpu_snap.get("infer_ms_ema", 0.0),
    }


def run_tracking_session(config, on_close_callback=None, stop_event=None, prewarmed_camera=None, headless=False):
    """
    Starts the live tracking loop (supports 1 Player Solo and 2 Players Duo).
    config: dictionary with tracking parameters.
    on_close_callback: optional function called when tracking terminates.
    stop_event: optional threading.Event to signal loop termination.
    prewarmed_camera: optional running LatestFrameCamera instance to adopt with 0s latency.
    headless: run without the preview window (Background Mode): the game still gets the body and
        silhouette, and the session ends only through `stop_event`. Forced on platforms whose OpenCV
        windows cannot run on the tracking thread (macOS).
    """
    from sensor.platform_support import CAPABILITIES

    if not CAPABILITIES.opencv_window_thread:
        headless = True
    mode = config.get("camera_mode", "pscam")
    if mode == "ds4":
        return run_ds4_tracking_session(
            config, on_close_callback=on_close_callback, stop_event=stop_event, headless=headless
        )
    if mode == "phone_ctrl":
        return run_phone_controller_session(
            config, on_close_callback=on_close_callback, stop_event=stop_event, headless=headless
        )
    return _CameraTrackingSession(config, on_close_callback, stop_event, headless).run(prewarmed_camera)


class _CameraTrackingSession:
    """
    One camera tracking session (PS4 Camera, webcam or phone camera), run entirely on the calling thread:
    the preview window and `configure_current_thread("preview")` are bound to it.

    `run()` keeps the original order: setup phases, then `_loop()` inside try/except/finally with
    `_teardown()` in the finally. The former locals of `run_tracking_session` are attributes.

    Every resource taken during setup has an ownership flag. A release step clears its flag before it
    runs and never stops the steps after it, so a setup failure (`_abort_setup`) or a failing release
    still releases everything that was acquired, each exactly once.
    """

    PHONE_RECONNECT_GRACE_S = 6.0

    def __init__(self, config, on_close_callback, stop_event, headless) -> None:
        self.config = config
        self.on_close_callback = on_close_callback
        self.stop_event = stop_event
        self.headless = headless
        self.mode = config.get("camera_mode", "pscam")
        self.window_name = "Legacy PSCam Sensor"
        # Resources acquired by the setup phases (None / False until acquired)
        self.session_logger = None
        self.bridge = None
        self.local_kinect_emulator = None
        self.started_emulator_locally = False
        self.camera = None
        self.tracker = None
        self.cpu_scheduler = None
        self.phone_ref_srv = None
        self.energy_cal = None
        self.gpu_aux_worker = None
        self.image_worker = None
        self.pose_worker = None
        self.prev_cv2_threads = None
        self._timer_on = False
        self._qos_on = False
        self._bridge_owned = False
        self._camera_owned = False
        self._tracker_owned = False
        self._window_owned = False
        self._scheduler_owned = False
        self._telemetry_owned = False
        self._close_pending = bool(on_close_callback)

    # ------------------------------------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------------------------------------
    def run(self, prewarmed_camera=None) -> bool:
        self._resolve_settings()
        self._print_banner()
        try:
            if not self._setup(prewarmed_camera):
                return False
        except BaseException:
            self._abort_setup()
            raise
        try:
            self._loop()
        except Exception as e:
            import traceback
            tb_str = traceback.format_exc()
            print(f"[ERROR] Exception in tracking loop: {e}\n{tb_str}")
            try:
                self.session_logger.log_event("ERROR", "TRACKING", f"Exception in tracking loop: {e}\n{tb_str}")
            except Exception:
                pass
        finally:
            self._teardown()
        return True

    # ------------------------------------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------------------------------------
    def _setup(self, prewarmed_camera) -> bool:
        """Acquires everything the loop needs. False when the camera or the tracker cannot start (cleaned up)."""
        self._apply_process_tuning()
        self._prepare_ps4_camera()
        self._open_bridge_and_emulator()
        self._init_logger_and_gpu()
        if not self._open_camera(prewarmed_camera):
            return False
        if not self._create_tracker():
            return False
        self._init_overlay_and_gesture()
        self._create_preview_window()
        self._init_session_counters()
        self._log_session_start()
        self._attach_phone_reference()
        self._configure_scheduler_and_relay()
        self._start_workers()
        self._init_loop_state()
        return True

    def _resolve_settings(self) -> None:
        config = self.config
        mode = self.mode
        self.cam_idx = _resolve_camera_index(mode, config.get("camera_index", 0))
        self.w, self.h, self.target_fps = parse_preset(_preset_for_mode(config, mode))
        self.smoothing_alpha = config.get("smoothing_alpha", 0.75)
        self.det_conf = config.get("detection_confidence", 0.45)
        self.target_height = config.get("target_height_m", 1.75)
        self.show_hud = config.get("show_hud", True)
        self.camera_orientation = int(config.get("camera_orientation", 0))
        raw_ps4_eye = str(config.get("ps4_eye", "right")).strip().lower()
        self.ps4_eye = raw_ps4_eye if raw_ps4_eye in ("left", "right") else "right"
        self.ps4_backend_mode = str(config.get("ps4_camera_backend", "native")).strip().lower()
        from sensor.config_manager import players_for_camera_mode

        # PS4 Camera 4P, webcam 1P/2P (its setting), phone 1P
        self.max_players = players_for_camera_mode(mode, config)

    def _print_banner(self) -> None:
        mode = self.mode
        mode_title = "PlayStation Camera" if mode == "pscam" else ("Phone Camera (Wi-Fi)" if mode == "phone_cam" else "Standard Webcam")
        print("\n==========================================")
        print("  STARTING TRACKING SESSION")
        print(f"  Mode: {mode_title} | Players: {self.max_players}P")
        print(
            f"  Camera: {self.cam_idx if mode != 'phone_cam' else 'WebApp'} | "
            f"Resolution: {self.w}x{self.h} @ {self.target_fps} FPS"
        )
        if mode == "pscam":
            print(f"  PS4 Backend: {self.ps4_backend_mode} | Eye: {self.ps4_eye}")
        print(f"  Smoothing: {self.smoothing_alpha}")
        print("==========================================\n")

    def _apply_process_tuning(self) -> None:
        self.low_end_mode = bool(self.config.get("low_end_mode", False))
        logical_cores_init = os.cpu_count() or 4
        low_core_guard_active = self.low_end_mode or (logical_cores_init <= 4)

        # Enable Windows 1ms high-precision timer + Windows 11 EcoQoS opt-out (with Low-Core Guard on <= 4T)
        self._timer_on = True
        set_high_resolution_timer(True)
        self._qos_on = True
        set_realtime_process_qos(True, low_core_guard=low_core_guard_active)
        from skalitz.engine.async_pipeline import compute_optimal_opencv_threads
        self.prev_cv2_threads = None
        self.active_cv2_threads = compute_optimal_opencv_threads()
        try:
            self.prev_cv2_threads = int(cv2.getNumThreads())
            cv2.setNumThreads(self.active_cv2_threads)
        except Exception:
            self.prev_cv2_threads = None

    def _prepare_ps4_camera(self) -> None:
        # Ensure PS4 Camera is initialized (firmware uploaded if in bootloader state)
        if self.mode == "pscam":
            if self.ps4_backend_mode == "pscam4win":
                if CameraManager.is_legacy_pscam4win_installed() and not CameraManager.is_legacy_pscam4win_running():
                    CameraManager.launch_pscam_tray()
            else:
                CameraManager.initialize_ps4_camera()

    def _open_bridge_and_emulator(self) -> None:
        config = self.config
        # 1. Acquire process-wide singleton IPC Shared Memory Bridge (Pose V1/V2, Image V1/V2 & CoachX)
        bridge = self.bridge = get_kinect_bridge()
        self._bridge_owned = True
        bridge.set_pose_pacing(bool(config.get("body_output_pacing", True)))

        # 1.1 Always run KinectEmulatorDaemon (Zero-File-Replacement Mode, always active)
        self.local_kinect_emulator = None
        self.started_emulator_locally = False
        if bool(config.get("emulate_kinect_enabled", True)):
            from sensor.kinect_emulator import get_kinect_emulator
            emulator = self.local_kinect_emulator = get_kinect_emulator(config)
            self.started_emulator_locally = not bool(getattr(emulator, "_running", False))
            emulator.enabled = True
            emulator.start()

    def _init_logger_and_gpu(self) -> None:
        from sensor.session_logger import get_session_logger
        from skalitz.engine.gpu_accelerator import get_gpu_accelerator
        self.session_logger = get_session_logger()
        self.gpu_accel = get_gpu_accelerator()
        self.gpu_accel.configure(bool(self.config.get("gpu_acceleration_enabled", False)))
        self.gpu_accel.reset_session_stats()
        self.session_logger.log_gpu_diagnostics(
            self.gpu_accel.get_telemetry_snapshot(),
            event_label="Tracking Session GPU Init",
        )

    def _cleanup_early(self, cam_obj=None) -> None:
        """Undoes the setup done so far when the camera or the tracker cannot start."""
        self._restore_cv2_threads()
        self._release_once("_qos_on", "process QoS", lambda: set_realtime_process_qos(False))
        self._release_once("_timer_on", "high-resolution timer", lambda: set_high_resolution_timer(False))
        self._stop_local_emulator()
        if cam_obj is not None:
            self._release_once("_camera_owned", "camera", cam_obj.release)
        self._release_once("_tracker_owned", "tracker", lambda: self.tracker.close())
        self._release_once("_bridge_owned", "bridge", lambda: self.bridge.write_empty())
        self._notify_closed()

    def _camera_kwargs(self) -> dict:
        mode = self.mode
        return dict(
            camera_index=self.cam_idx,
            target_w=self.w,
            target_h=self.h,
            target_fps=self.target_fps,
            is_pscam=(mode == "pscam"),
            orientation=self.camera_orientation,
            ps4_eye=self.ps4_eye,
            ps4_backend_mode=self.ps4_backend_mode,
            is_phone_cam=(mode == "phone_cam"),
        )

    def _open_camera(self, prewarmed_camera) -> bool:
        # 2. Initialize Camera Grabber (pristine raw frames to tracker)
        self.camera = None
        if (
            prewarmed_camera is not None
            and getattr(prewarmed_camera, "running", False)
            and getattr(prewarmed_camera, "is_compatible", lambda **kw: True)(**self._camera_kwargs())
        ):
            self.camera = prewarmed_camera
            self._camera_owned = True
            self.camera.activate_live()
            print(f"[CAMERA] Instância pré-aquecida adotada instantaneamente: {self.w}x{self.h}@{self.target_fps}fps")
            return True
        if prewarmed_camera is not None:
            try:
                prewarmed_camera.release()
            except Exception:
                pass
        try:
            self.camera = LatestFrameCamera(**self._camera_kwargs())
            self._camera_owned = True
        except Exception as e:
            _note_failure("CAMERA", "Failed to start camera", e)
            self._cleanup_early()
            return False
        return True

    def _create_tracker(self) -> bool:
        # 3. Initialize Skalitz Pose Tracker (with injected logger sink & MediaPipe PoseBackend)
        set_logger_sink(self.session_logger)
        from pose_backends import create_pose_backend
        from skalitz.engine.tracker import PoseTracker
        from skalitz.overlay import TrackingOverlay

        self._overlay_factory = TrackingOverlay
        mode = self.mode
        pose_model = self.pose_model = "full"

        if self.target_fps >= 50 and self.max_players >= 2:
            print(
                f"[PERF] Rastreamento ({self.max_players}P @ {self.target_fps} FPS) com modelo '{pose_model}'. "
                f"Para maior estabilidade de FPS na CPU, recomenda-se o perfil 'Performance'."
            )

        room_key = self.room_key = f"{mode}:{self.cam_idx}"
        session_cfg = self.session_cfg = dict(self.config)
        session_cfg["_room_key"] = room_key
        session_cfg["_target_fps"] = self.target_fps
        session_cfg["_source_width"] = self.w

        try:
            tracker = self.tracker = PoseTracker(
                detection_confidence=self.det_conf,
                smoothing_alpha=self.smoothing_alpha,
                target_height_m=self.target_height,
                cfg=session_cfg,
                model_variant=pose_model,
                max_players=self.max_players,
                backend_factory=create_pose_backend,
            )
            self._tracker_owned = True
            # Stereo Vision is always active by default on PlayStation 4 Camera
            if mode == "pscam" and getattr(tracker, "stereo_mode", "disabled") == "disabled":
                tracker.stereo_mode = "sparse_metric"
        except Exception as e:
            _note_failure("TRACKING", "Failed to start the pose tracker", e)
            self._cleanup_early(self.camera)
            return False
        return True

    def _init_overlay_and_gesture(self) -> None:
        config = self.config
        # 4. Initialize Overlay
        self.overlay = self._overlay_factory(show_hud=self.show_hud)

        # 5. Ensure virtual PS Move channel is inactive during Camera modes (body tracking only)
        try:
            from sensor.psmove_shared_memory import get_psmove_bridge
            get_psmove_bridge().write_inactive()
        except Exception:
            pass

        self.gesture_detector = ArmRaiseGestureDetector(
            enabled=bool(config.get("arm_raise_gesture_enabled", True)),
            hold_seconds=float(config.get("arm_raise_hold_seconds", 2.0)),
            cooldown_seconds=2.5,
            auto_disable_on_legacy_lab=True,
            legacy_lab_checker=is_legacy_lab_running,
            require_legacy_2018_foreground=True,
            foreground_checker=is_legacy_2018_foreground,
            keystroke_dispatcher=dispatch_enter_keystroke,
        )

    def _create_preview_window(self) -> None:
        window_name = self.window_name
        # The *render* canvas is independent of the camera (crisp HUD/text, never stretched), but the
        # *window* itself follows the camera image aspect so there are no black borders by default.
        from skalitz.overlay import compute_ui_canvas_size
        self._compute_ui_canvas_size = compute_ui_canvas_size
        self.normal_win_size = fit_window_size(self.w, self.h)
        self.window_hwnd = None
        if not self.headless:
            self._window_owned = True
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_EXPANDED)
            cv2.resizeWindow(window_name, self.normal_win_size[0], self.normal_win_size[1])
            apply_window_icon(window_name)
            self.window_hwnd = _find_window_hwnd(window_name)
        self.ui_canvas_buf = None
        self.ui_canvas_size = compute_ui_canvas_size(self.normal_win_size[0], self.normal_win_size[1])
        self.last_canvas_probe_ts = 0.0
        self.last_frame_dims = None
        self.last_bg_preview_ts = 0.0
        self.hd_flip_buf = None

    def _init_session_counters(self) -> None:
        mode = self.mode
        dev_label = "PS Camera" if mode == "pscam" else ("Phone Camera" if mode == "phone_cam" else "Webcam")
        self.mode_label = f"{dev_label} ({self.camera.actual_w}x{self.camera.actual_h})"

        self.t_start_session = time.time()
        self.total_frames = 0
        self.preview_frames = 0
        self.phone_disconnect_since = None

        # Clear previous session's rotating body-cache disk snapshot (mirrors session_telemetry.csv lifecycle)
        try:
            from skalitz.kinematics.body_cache import SessionBodyCache
            SessionBodyCache.clear_session_snapshot()
        except Exception:
            pass

    def _log_session_start(self) -> None:
        config = self.config
        mode = self.mode
        camera = self.camera
        session_logger = self.session_logger
        try:
            preset_name = str(config.get("tracking_preset", "balanced"))
            infer_q = str(config.get("infer_quality_mode", "auto"))
            seg_m = str(config.get("segmentation_mode", "accurate"))
            p_lock = bool(config.get("person_lock_enabled", True))
            cfg_summary = (
                f"{self.w}x{self.h}@{self.target_fps}FPS, mode={mode}, players={self.max_players}P, "
                f"preset={preset_name}, model={self.pose_model}, infer={infer_q}, seg={seg_m}, lock={p_lock}, "
                f"cv2_threads={self.active_cv2_threads}/{os.cpu_count() or 4}c"
            )
            session_logger.log_event(
                "INFO",
                "PIPELINE",
                f"Multi-core async pipeline started: cpu_cores={os.cpu_count() or 4}, "
                f"cv2_threads={self.active_cv2_threads}, "
                f"webcam_backend={getattr(camera, '_webcam_backend_name', '') or mode}, "
                f"fourcc={getattr(camera, '_webcam_fourcc', '') or 'native'}",
            )
            # Log Skalitz Tuner profile integration state for this camera
            _log_tuner_profile(session_logger, self.session_cfg, self.room_key)
            session_logger.map_active_controller(
                controller_type="camera",
                name="PlayStation 4 Camera" if mode == "pscam" else ("Phone Camera (Wi-Fi)" if mode == "phone_cam" else "Standard Webcam"),
                details=cfg_summary,
            )
            self._telemetry_owned = True
            session_logger.start_telemetry_tracking(
                source="camera",
                song_name="DanceSession",
                coach_id=0,
                config_summary=cfg_summary,
            )
        except Exception:
            pass

    def _attach_phone_reference(self) -> None:
        # Optional temporary Experimental Phone IMU Reference Telemetry:
        # If a phone is already paired via PhoneControllerServer (passive, _psmove_streaming=False),
        # record synchronized IMU samples into `session_telemetry_phone.csv` sharing the exact same epoch.
        self.phone_ref_srv = None
        self.energy_cal = None
        with _ENERGY_CALIBRATION_LOCK:
            _ENERGY_CALIBRATION_STATUS.clear()
        session_logger = self.session_logger
        try:
            import sys as _sys
            _pc_mod = _sys.modules.get("sensor.phone_controller")
            _cand_srv = getattr(_pc_mod, "_GLOBAL_PHONE_CTRL_SERVER", None) if _pc_mod is not None else None
            if _cand_srv is not None and getattr(_cand_srv, "running", False):
                _st = _cand_srv.get_status()
                _slots = _st.get("slots") or []
                _active_slot = next(
                    (s for s in _slots if bool(s.get("connected", False)) or bool(s.get("reserved", False))),
                    None,
                )
                if _active_slot is not None:
                    _dev_name = str(_active_slot.get("device_name") or "Smartphone")
                    self._telemetry_owned = True
                    session_logger.start_phone_telemetry_tracking(device_name=_dev_name)
                    from skalitz.kinematics.energy_scale import PhoneEnergyCalibrator
                    _energy_cal = self.energy_cal = PhoneEnergyCalibrator()
                    with _ENERGY_CALIBRATION_LOCK:
                        _ENERGY_CALIBRATION_STATUS.update(active=True, device_name=_dev_name, windows=0, ready=False)

                    # Runs on the phone server thread: it closes over locals, never over the session object.
                    def _on_phone_ref_imu(slot_idx, dev_name, accel_g, gyro_rad_s, hz, btns):
                        _energy_cal.feed_phone(time.perf_counter(), accel_g)
                        ts_ms = int(time.time() * 1000)
                        btn_str = "+".join(sorted(k for k, v in (btns or {}).items() if v))
                        session_logger.record_phone_telemetry_sample(
                            ts_ms=ts_ms,
                            slot_idx=slot_idx,
                            device_name=dev_name,
                            ax=float(accel_g[0]),
                            ay=float(accel_g[1]),
                            az=float(accel_g[2]),
                            gx=float(gyro_rad_s[0]),
                            gy=float(gyro_rad_s[1]),
                            gz=float(gyro_rad_s[2]),
                            hz=float(hz),
                            buttons=btn_str,
                        )

                    _cand_srv.set_imu_observer(_on_phone_ref_imu)
                    self.phone_ref_srv = _cand_srv
        except Exception:
            self.phone_ref_srv = None

    def _configure_scheduler_and_relay(self) -> None:
        tracker = self.tracker
        # Configure hybrid-aware CPU anti-contention scheduler (keeps Core 0/1 free for Just Dance,
        # pins auxiliary IPC/GPU/preview threads to upper/E-cores, assigns distinct ideal cores to Relay A/B)
        from sensor.cpu_scheduler import CpuScheduler, ProcessResourceMonitor, build_cpu_partition_plan
        cpu_scheduler = self.cpu_scheduler = CpuScheduler(build_cpu_partition_plan(low_end_mode=self.low_end_mode))
        self._scheduler_owned = True
        cpu_scheduler.configure_current_thread("preview")
        self.res_monitor = ProcessResourceMonitor(sample_interval_s=0.5)

        logical_cores = os.cpu_count() or 4
        enable_1p_relay = self.enable_1p_relay = _should_enable_1p_relay(
            self.config, self.low_end_mode, self.target_fps, logical_cores
        )
        relay_workers = self.relay_workers = relay_worker_count(logical_cores)
        if enable_1p_relay and getattr(tracker, "backend", None) is not None:
            if hasattr(tracker.backend, "set_relay_worker_count"):
                tracker.backend.set_relay_worker_count(relay_workers)
            if hasattr(tracker.backend, "set_relay_thread_init"):
                tracker.backend.set_relay_thread_init(
                    lambda w_idx: cpu_scheduler.configure_current_thread("relay_a" if w_idx % 2 == 0 else "relay_b")
                )
        try:
            self.session_logger.log_event(
                "INFO",
                "SCHEDULER",
                f"CPU anti-contention scheduler active: {cpu_scheduler.get_topology_summary()} | "
                f"relay_1p={'ON x' + str(relay_workers) if enable_1p_relay else 'OFF'}",
            )
        except Exception:
            pass

    def _start_workers(self) -> None:
        config = self.config
        bridge = self.bridge
        session_logger = self.session_logger
        gpu_accel = self.gpu_accel
        cpu_scheduler = self.cpu_scheduler
        max_players = self.max_players
        from skalitz.engine.async_pipeline import (
            AsyncBridgeImageWorker,
            AsyncGPUCameraWorker,
            AsyncPoseWorker,
        )

        # Launch decoupled multi-core workers:
        # - Optional Thread 5 (AsyncGPUCameraWorker): lightweight parallel OpenCL BGRA prep (30Hz iGPU Eco Cap)
        # - Thread 3 (AsyncBridgeImageWorker): 640x480 BGRA + 320x240 Mask IPC writer (latest-only, zero pose stall)
        # - Thread 2 (AsyncPoseWorker): MediaPipe (+ optional 2-worker 1P relay) + Stereo + Filters + Gesture + <0.1ms write_pose_only()
        gpu_aux_worker = self.gpu_aux_worker = None
        if getattr(gpu_accel, "is_opencl_aux_active", False):
            gpu_aux_worker = self.gpu_aux_worker = AsyncGPUCameraWorker(
                gpu_accel,
                session_logger=session_logger,
                thread_init_cb=cpu_scheduler.configure_current_thread,
            )
            gpu_aux_worker.start()
            try:
                session_logger.log_event(
                    "INFO",
                    "GPU-AUX",
                    f"5th-thread GPU Camera Assist started: device={gpu_accel.caps.device_name}, "
                    f"type={gpu_accel.caps.device_type}, cap={gpu_aux_worker.base_cap_hz}Hz, "
                    f"slow_guard={gpu_aux_worker.slow_threshold_ms:.1f}ms",
                )
            except Exception:
                pass

        tracking_fps_cap, bgra_fps_cap, silhouette_hz = _compute_ipc_caps(config, self.low_end_mode)
        image_worker = self.image_worker = AsyncBridgeImageWorker(
            bridge,
            gpu_aux_worker=gpu_aux_worker,
            thread_init_cb=cpu_scheduler.configure_current_thread,
            bgra_fps_cap=bgra_fps_cap,
            silhouette_process=bool(config.get("silhouette_process_enabled", True)),
            max_players=max_players,
        )
        image_worker.start()
        pose_worker = self.pose_worker = AsyncPoseWorker(
            camera=self.camera,
            tracker=self.tracker,
            bridge=bridge,
            image_worker=image_worker,
            gesture_detector=self.gesture_detector,
            session_logger=session_logger,
            gpu_accel=gpu_accel,
            ps4_eye=self.ps4_eye,
            max_players=max_players,
            stop_event=self.stop_event,
            gpu_aux_worker=gpu_aux_worker,
            enable_1p_relay=self.enable_1p_relay,
            thread_init_cb=cpu_scheduler.configure_current_thread,
            relay_workers=self.relay_workers,
            silhouette_hz=silhouette_hz,
            fps_cap=tracking_fps_cap,
        )
        if self.energy_cal is not None:
            pose_worker.body_observer = self.energy_cal.feed_body
        pose_worker.start()
        try:
            session_logger.log_event(
                "INFO",
                "PIPELINE",
                (f"Tracking rate capped at {tracking_fps_cap:g} frames/s (camera captures at {self.target_fps} FPS)."
                 if tracking_fps_cap > 0.0 else "Tracking rate cap off: every camera frame is tracked."),
            )
        except Exception:
            pass

    def _init_loop_state(self) -> None:
        self.last_rendered_seq = -1
        self.last_pkt_w = int(self.camera.actual_w or self.w)
        self.last_pkt_h = int(self.camera.actual_h or self.h)
        self.eco_preview_interval_s = 0.10 if self.low_end_mode else 0.0
        self.last_eco_preview_ts = 0.0

    # ------------------------------------------------------------------------------------------------
    # Loop
    # ------------------------------------------------------------------------------------------------
    def _loop(self) -> None:
        self.applied_energy_scale = None
        while True:
            if self._pre_tick_should_stop():
                return
            if self.headless:
                self._idle_headless()
                continue
            if self._preview_tick():
                return

    def _pre_tick_should_stop(self) -> bool:
        """Stop request, pose worker failure (raised), energy scale sync and the phone link grace window."""
        if self.stop_event is not None and self.stop_event.is_set():
            return True
        if self.pose_worker.last_error is not None:
            raise self.pose_worker.last_error
        self.applied_energy_scale = _sync_energy_scale(self.config, self.tracker, self.applied_energy_scale)
        if self.energy_cal is not None:
            _publish_energy_calibration(self.energy_cal, self.applied_energy_scale, self.session_logger)
        return self._phone_link_expired()

    def _phone_link_expired(self) -> bool:
        camera = self.camera
        if self.mode == "phone_cam" and getattr(camera, "phone_cam_server", None) is not None:
            if camera.phone_cam_server.is_client_connected:
                if self.phone_disconnect_since is not None:
                    print("[PHONE-CAM] Smartphone reconnected seamlessly within grace window.")
                    self.phone_disconnect_since = None
            else:
                now_dc = time.monotonic()
                if self.phone_disconnect_since is None:
                    self.phone_disconnect_since = now_dc
                    print("[PHONE-CAM] Smartphone link interrupted; waiting up to 6s for auto-reconnect...")
                elif (now_dc - self.phone_disconnect_since) >= self.PHONE_RECONNECT_GRACE_S:
                    print("[PHONE-CAM] Smartphone disconnected (grace window expired). Ending tracking session...")
                    return True
        return False

    def _idle_headless(self) -> None:
        # No preview window: the pose worker keeps feeding the game; skip every preview job
        self.pose_worker.set_preview_visibility(False, False)
        if self.stop_event is not None:
            self.stop_event.wait(0.05)
        else:
            time.sleep(0.05)

    def _update_preview_visibility(self):
        """Publishes preview visibility so AsyncPoseWorker optimizes frame sizing behind the fullscreen game."""
        if not self.window_hwnd:
            self.window_hwnd = _find_window_hwnd(self.window_name)
        preview_minimized = is_window_minimized(self.window_hwnd)
        preview_fg = (not preview_minimized) and (self.overlay.pip_mode or not is_window_background(self.window_hwnd))
        need_bg_thumb = (
            (not preview_minimized)
            and (not preview_fg)
            and ((time.perf_counter() - self.last_bg_preview_ts) >= 1.50)
        )
        self.pose_worker.set_preview_visibility(preview_fg, need_bg_thumb)
        return preview_minimized, preview_fg, need_bg_thumb

    def _preview_tick(self) -> bool:
        """One preview iteration. Returns True to end the session."""
        preview_minimized, preview_fg, need_bg_thumb = self._update_preview_visibility()
        pkt = self.pose_worker.get_latest_packet(self.last_rendered_seq)
        if pkt is None:
            if self._pump_events(self.last_pkt_w, self.last_pkt_h):
                return True
            time.sleep(0.002)
            return False
        try:
            fw, fh = self._render_packet(pkt, preview_minimized, preview_fg, need_bg_thumb)
        finally:
            self.pose_worker.release_packet(pkt)
        return self._pump_events(fw, fh)

    def _pump_events(self, cur_fw: int, cur_fh: int) -> bool:
        """waitKey + hotkeys + window-closed check. Returns True to end the session."""
        key = cv2.waitKey(1) & 0xFF
        if self._handle_preview_hotkey(key, cur_fw, cur_fh):
            return True
        return cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1

    def _handle_preview_hotkey(self, key_code: int, cur_fw: int, cur_fh: int) -> bool:
        """Processes keyboard shortcuts on the OpenCV main thread. Returns True to exit session."""
        overlay = self.overlay
        if key_code in (27, ord('q'), ord('Q')):  # ESC or Q
            print("[INFO] Exit requested by user.")
            return True
        elif key_code in (ord('c'), ord('C')):
            self.pose_worker.request_recalibrate()
            print("[INFO] Height/skeleton & identity memory recalibration triggered!")
        elif key_code in (ord('h'), ord('H')):
            overlay.toggle_hud()
        elif key_code in (ord('d'), ord('D')):
            dbg_on = overlay.toggle_debug()
            print(f"[INFO] Spatial debug overlay toggled to: {dbg_on}")
        elif key_code in (ord('p'), ord('P')):
            pip_on = overlay.toggle_pip()
            apply_pip_window_state(self.window_name, pip_on, cur_fw, cur_fh, self.normal_win_size)
            if not pip_on:
                self.last_canvas_probe_ts = 0.0
            print(f"[INFO] Picture-in-Picture (PiP) mode toggled to: {pip_on}")
        elif key_code in (ord('o'), ord('O')):
            self.camera_orientation = (self.camera_orientation + 90) % 360
            self.camera.set_orientation(self.camera_orientation)
            # The tracker pairs the two PS4 lenses by this angle; height, floor and stereo learned before are void
            self.tracker.cfg["camera_orientation"] = self.camera_orientation
            self.pose_worker.request_recalibrate()
            print(f"[INFO] Camera orientation toggled to: {self.camera_orientation}°")
        return False

    def _choose_render_mode(self, preview_minimized, preview_fg, need_bg_thumb):
        """(should_render_preview, is_bg_preview): eco-mode pacing in the foreground, 1.5 s thumbnails behind."""
        should_render_preview = False
        is_bg_preview = False
        if not preview_minimized:
            if preview_fg:
                if self.eco_preview_interval_s > 0.0:
                    now_eco = time.perf_counter()
                    if (now_eco - self.last_eco_preview_ts) >= self.eco_preview_interval_s:
                        self.last_eco_preview_ts = now_eco
                        should_render_preview = True
                else:
                    should_render_preview = True
            elif need_bg_thumb:
                self.last_bg_preview_ts = time.perf_counter()
                should_render_preview = True
                is_bg_preview = True
        return should_render_preview, is_bg_preview

    def _render_packet(self, pkt, preview_minimized, preview_fg, need_bg_thumb):
        """Renders one RenderPacket (or skips it). Returns the packet frame size (fw, fh)."""
        self.last_rendered_seq = pkt.seq
        fw, fh = pkt.fw, pkt.fh
        self.last_pkt_w, self.last_pkt_h = fw, fh
        display_frame = pkt.display_frame

        should_render_preview, is_bg_preview = self._choose_render_mode(preview_minimized, preview_fg, need_bg_thumb)
        if should_render_preview and is_bg_preview and display_frame is not None:
            # Lightweight Alt-Tab thumbnail refresh only (never flip 1280x800 or compose HD canvas behind game)
            cv2.imshow(self.window_name, display_frame)
            self.preview_frames += 1
        elif should_render_preview and display_frame is not None:
            self._render_full_preview(pkt, fw, fh)
        return fw, fh

    def _render_full_preview(self, pkt, fw: int, fh: int) -> None:
        overlay = self.overlay
        prev_w, prev_h = pkt.prev_w, pkt.prev_h
        self._refresh_canvas_size(fw, fh)
        cw_ui, ch_ui = self.ui_canvas_size
        if self.ui_canvas_buf is None or self.ui_canvas_buf.shape[:2] != (ch_ui, cw_ui):
            self.ui_canvas_buf = np.empty((ch_ui, cw_ui, 3), dtype=np.uint8)
        preview_src_bgr = self._select_preview_source(pkt, fw, prev_w, cw_ui)

        ui_frame, video_rect, ui_players_px, ui_gesture_info = overlay.compose_video_on_canvas(
            preview_src_bgr,
            cw_ui,
            ch_ui,
            players_px=pkt.players_px,
            src_size=(prev_w, prev_h),
            gesture_info=pkt.gesture_info,
            gesture_src_size=(prev_w, prev_h),
            canvas_buf=self.ui_canvas_buf,
        )
        overlay.draw_depth_room(ui_frame, video_rect)
        self._draw_silhouettes(ui_frame, video_rect, pkt)
        rendered_frame = self._draw_skeletons(ui_frame, ui_players_px, pkt)

        if not overlay.pip_mode:
            rendered_frame = self._draw_hud_layers(rendered_frame, pkt, fw, fh, ui_gesture_info)

        # Optional preview-only spatial debug overlay ([D] key — also stays visible in PiP!)
        if overlay.debug_overlay:
            rendered_frame = self._draw_debug(rendered_frame, pkt, ui_players_px, video_rect)

        cv2.imshow(self.window_name, rendered_frame)
        self.preview_frames += 1

    def _refresh_canvas_size(self, fw: int, fh: int) -> None:
        """Refits the window on a frame-size change and probes the window client rect every 0.25 s."""
        compute_ui_canvas_size = self._compute_ui_canvas_size
        now_canvas = time.perf_counter()
        if (fw, fh) != self.last_frame_dims:
            self.last_frame_dims = (fw, fh)
            self.normal_win_size = fit_window_size(fw, fh)  # also in PiP: the shape to go back to
            if not self.overlay.pip_mode:
                try:
                    cv2.resizeWindow(self.window_name, self.normal_win_size[0], self.normal_win_size[1])
                except Exception:
                    pass
                self.ui_canvas_size = compute_ui_canvas_size(self.normal_win_size[0], self.normal_win_size[1])
                self.last_canvas_probe_ts = 0.0
        if (now_canvas - self.last_canvas_probe_ts) >= 0.25:
            self.last_canvas_probe_ts = now_canvas
            try:
                _, _, win_cw, win_ch = cv2.getWindowImageRect(self.window_name)
                if int(win_cw) > 64 and int(win_ch) > 64:
                    self.ui_canvas_size = compute_ui_canvas_size(int(win_cw), int(win_ch))
            except Exception:
                pass

    def _select_preview_source(self, pkt, fw: int, prev_w: int, cw_ui: int):
        # Use full native camera frame (e.g. 1280x800 PS4 Camera) when preview is larger than work_frame,
        # reusing a pre-allocated flip buffer to avoid 3 MB/frame GC pressure at 60 FPS
        if fw > prev_w and cw_ui > prev_w and pkt.raw_frame is not None:
            if self.hd_flip_buf is None or self.hd_flip_buf.shape != pkt.raw_frame.shape:
                self.hd_flip_buf = np.empty_like(pkt.raw_frame)
            cv2.flip(pkt.raw_frame, 1, dst=self.hd_flip_buf)
            return self.hd_flip_buf
        return pkt.display_frame

    def _draw_silhouettes(self, ui_frame, video_rect, pkt) -> None:
        vx, vy, vw, vh = video_rect
        display_mask = pkt.display_mask
        # Render Player Silhouette Shadow & Contour ("sombrinha") directly at HD canvas resolution
        if pkt.is_tracked and display_mask is not None and vw > 0 and vh > 0:
            # Fast silhouette keeps its square pixels on screen (mode can change mid-session)
            try:
                pixel_sil = self.tracker._effective_segmentation_mode() == "fast"
            except Exception:
                pixel_sil = False
            self.overlay.draw_multi_player_silhouettes(
                ui_frame[vy : vy + vh, vx : vx + vw], display_mask, pixelated=pixel_sil
            )

    def _draw_skeletons(self, rendered_frame, ui_players_px, pkt):
        overlay = self.overlay
        # Render Skeletons on top for each active player
        for s_idx, p_px in enumerate(ui_players_px):
            if p_px:
                rendered_frame = overlay.draw_skeleton(
                    rendered_frame,
                    p_px,
                    player_idx=s_idx,
                    show_badge=(self.max_players >= 2 and not overlay.pip_mode),
                    joint_conf=pkt.players_conf[s_idx] if s_idx < len(pkt.players_conf) else None,
                )
        return rendered_frame

    def _small_space_notice(self):
        max_players = self.max_players
        if self.session_cfg.get("small_space_assist_enabled", False):
            return next((s.small_space.notice for s in self.tracker.slots[:max_players] if s.small_space.notice), "")
        return None

    def _draw_hud_layers(self, rendered_frame, pkt, fw: int, fh: int, ui_gesture_info):
        overlay = self.overlay
        max_players = self.max_players
        local_kinect_emulator = self.local_kinect_emulator
        emu_st = local_kinect_emulator.get_status() if local_kinect_emulator is not None else None
        rendered_frame = overlay.draw_hud(
            rendered_frame,
            camera_info_str=self.mode_label,
            is_tracked=pkt.is_tracked,
            cam_fps=pkt.cam_fps,
            track_fps=pkt.track_fps,
            is_calibrated=pkt.primary_calibrated,
            calibration_tier=pkt.primary_tier,
            max_players=max_players,
            tracked_mask=pkt.tracked_mask,
            phone_portrait_warning=(self.mode == "phone_cam" and fh > fw),
            kinect_emu_status=emu_st,
            small_space_notice=self._small_space_notice(),
        )

        # Render modern gesture radial progress ring & success pulse
        return overlay.draw_gesture_feedback(
            rendered_frame,
            ui_gesture_info,
            max_players=max_players,
        )

    def _draw_debug(self, rendered_frame, pkt, ui_players_px, video_rect):
        overlay = self.overlay
        tracker = self.tracker
        cpu_pct, ram_mb = self.res_monitor.sample()
        p0_slot = tracker.slots[0]
        d_src = "STEREO" if (p0_slot.calibrator.stereo_baseline_z is not None) else "MONO-SCALE"
        p0_px = ui_players_px[0] if ui_players_px else None
        return overlay.draw_spatial_debug(
            rendered_frame,
            kinect_joints=pkt.kinect_joints,
            body_cache_summary=p0_slot.body_cache.get_summary(),
            depth_source=d_src,
            stereo_lean_m=float(getattr(p0_slot.calibrator, "_stereo_lean_z_ema", 0.0)),
            low_light_gamma=float(getattr(tracker, "_low_light_gamma", 1.0)),
            pixel_joints=p0_px,
            camera_pitch_deg=float(getattr(p0_slot.calibrator, "camera_pitch_deg", 0.0)),
            video_rect=video_rect,
            cpu_usage_pct=cpu_pct,
            ram_usage_mb=ram_mb,
            cam_fps=pkt.cam_fps,
            track_fps=pkt.track_fps,
            pip_mode=overlay.pip_mode,
        )

    # ------------------------------------------------------------------------------------------------
    # Teardown
    # ------------------------------------------------------------------------------------------------
    def _teardown(self) -> None:
        self._detach_phone_reference()
        self._stop_workers()
        self._restore_process_tuning()
        try:
            self._log_session_summary()
        except Exception:
            pass
        # A summary error before its telemetry stop must not leave the telemetry CSVs recording
        self._release_once("_telemetry_owned", "telemetry", lambda: self.session_logger.stop_telemetry_tracking())
        self._save_room_calibration()
        self._release_resources()

    def _abort_setup(self) -> None:
        """Releases what a failed setup acquired, in teardown order; the caller re-raises the setup error."""
        self._detach_phone_reference()
        self._stop_workers()
        self._restore_process_tuning()
        self._release_once("_telemetry_owned", "telemetry", lambda: self.session_logger.stop_telemetry_tracking())
        self._release_session_objects()
        self._release_once("_window_owned", "preview window", lambda: _safe_destroy_window(self.window_name))
        try:
            self._notify_closed()
        except Exception as e:
            print(f"[WARN] Tracking session cleanup (on_close_callback) failed: {e}")

    def _release_once(self, flag: str, label: str, action) -> None:
        """Runs one release step if its resource is still owned; a failure is reported and never skips the next step."""
        if not getattr(self, flag):
            return
        setattr(self, flag, False)
        try:
            action()
        except Exception as e:
            print(f"[WARN] Tracking session cleanup ({label}) failed: {e}")

    def _restore_cv2_threads(self) -> None:
        prev, self.prev_cv2_threads = self.prev_cv2_threads, None
        if prev is not None:
            try:
                cv2.setNumThreads(prev)
            except Exception:
                pass

    def _stop_local_emulator(self) -> None:
        if self.local_kinect_emulator is not None:
            self._release_once("started_emulator_locally", "kinect emulator", self.local_kinect_emulator.stop)

    def _notify_closed(self) -> None:
        if self._close_pending:
            self._close_pending = False
            self.on_close_callback()

    def _detach_phone_reference(self) -> None:
        # Detach passive Phone IMU telemetry observer before stopping & flushing CSVs
        if self.phone_ref_srv is not None:
            try:
                self.phone_ref_srv.set_imu_observer(None)
            except Exception:
                pass
            self.phone_ref_srv = None
        if self.pose_worker is not None:
            self.pose_worker.body_observer = None
        with _ENERGY_CALIBRATION_LOCK:
            _ENERGY_CALIBRATION_STATUS["active"] = False

    def _stop_workers(self) -> None:
        # Stop async workers in dependency order before closing bridge, camera, or tracker
        for worker, timeout in ((self.pose_worker, 2.0), (self.image_worker, 1.5), (self.gpu_aux_worker, 1.5)):
            if worker is not None:
                try:
                    worker.stop(timeout=timeout)
                except Exception:
                    pass
        self.total_frames = int(getattr(self.pose_worker, "total_frames", 0))

    def _restore_process_tuning(self) -> None:
        self._restore_cv2_threads()
        self._release_once("_scheduler_owned", "thread scheduler", lambda: self.cpu_scheduler.restore_current_thread())
        self._release_once("_qos_on", "process QoS", lambda: set_realtime_process_qos(False))
        self._release_once("_timer_on", "high-resolution timer", lambda: set_high_resolution_timer(False))

    def _log_session_summary(self) -> None:
        """Body-cache summaries, the pipeline summary and the telemetry stop: one unit (any error skips the rest;
        `_teardown` then stops the telemetry without a summary)."""
        session_logger = self.session_logger
        tracker = self.tracker
        image_worker = self.image_worker
        gpu_aux_worker = self.gpu_aux_worker
        pose_worker = self.pose_worker
        camera = self.camera
        total_frames = self.total_frames
        preview_frames = self.preview_frames

        dur = round(time.time() - self.t_start_session, 2)
        # Log & save rotating per-session body cache summary before discarding on session close
        for s_idx, slot in enumerate(tracker.slots[:self.max_players]):
            bc = getattr(slot, "body_cache", None)
            if bc is not None:
                summ = bc.get_summary()
                if summ.get("bones_cm"):
                    if s_idx == 0:
                        bc.save_session_snapshot(slot_index=s_idx)
                    session_logger.log_event(
                        "INFO",
                        "TRACKING",
                        f"SessionBodyCache P{s_idx + 1} (learned={summ.get('learning_pct', 0)}%): "
                        f"bones_cm={summ['bones_cm']}, comp_h={summ.get('composite_height_m')}m, "
                        f"room_z={summ['room_z_m']}m, floor_y={summ['floor_y_norm']}",
                    )
        session_logger.log_event(
            "INFO",
            "PIPELINE",
            f"Multi-core session summary: pose_frames={total_frames}, preview_frames={preview_frames}, "
            f"ipc_img_writes={image_worker.writes_completed}, ipc_img_dropped={image_worker.dropped_stale}, "
            f"ipc_img_ema={image_worker.write_ms_ema:.2f}ms, cv2_threads={self.active_cv2_threads}, "
            f"webcam_recoveries={getattr(camera, '_stall_recovery_count', 0)}, "
            f"gpu_aux_jobs={gpu_aux_worker.jobs_completed if gpu_aux_worker else 0}, "
            f"gpu_aux_hits={gpu_aux_worker.cache_hits if gpu_aux_worker else 0}, "
            f"gpu_aux_ema={gpu_aux_worker.gpu_ms_ema if gpu_aux_worker else 0.0:.2f}ms, "
            f"warm_reacquires={getattr(tracker, 'warm_reacquires', 0)}, "
            f"low_fps_tracking={bool(getattr(getattr(tracker, 'backend', None), 'low_fps_tracking', False))}",
        )
        gpu_snap = self.gpu_accel.get_telemetry_snapshot()
        turbo_stats = tracker.get_turbo_stats() if hasattr(tracker, "get_turbo_stats") else {}
        pool_stats = (
            pose_worker.get_frame_pool_stats() if hasattr(pose_worker, "get_frame_pool_stats") else (0, 0)
        )
        session_logger.log_gpu_diagnostics(gpu_snap, event_label="Tracking Session GPU Summary")
        summary = _build_telemetry_summary(
            dur, total_frames, preview_frames, self.active_cv2_threads, image_worker, camera, gpu_snap,
            gpu_aux_worker, turbo_stats, pool_stats,
        )
        self._telemetry_owned = False  # stopped once, here with the summary
        session_logger.stop_telemetry_tracking(summary)

    def _save_room_calibration(self) -> None:
        config = self.config
        room_key = self.room_key
        # Persist fixed-room camera geometry (pitch + floor_y) when converged during a valid session
        # (Never overwrite an explicit Skalitz Tuner calibration with passive session drift)
        try:
            _has_wizard_profile = _has_wizard_room_profile(config, room_key)
        except Exception:
            return  # unknown: never risk overwriting an explicit Tuner calibration
        if bool(config.get("room_memory_enabled", True)) and self.total_frames >= 60 and not _has_wizard_profile:
            try:
                save_pitch, save_floor = _room_calibration_values(self.tracker)
                if save_pitch is not None or save_floor is not None:
                    from sensor.config_manager import ConfigManager
                    cm = ConfigManager()
                    cm.update_room_calibration(
                        room_key,
                        pitch_deg=save_pitch,
                        floor_y_norm=save_floor,
                    )
                    # Sync back into caller's live config dict so GUI save() never erases it
                    if isinstance(config, dict):
                        config["room_calibration_cache"] = dict(cm.config.get("room_calibration_cache") or {})
            except Exception:
                pass

    def _release_session_objects(self) -> None:
        """Emulator (when started here), bridge, camera and tracker, in this order."""
        self._stop_local_emulator()
        self._release_once("_bridge_owned", "bridge", lambda: self.bridge.write_empty())
        self._release_once("_camera_owned", "camera", lambda: self.camera.release())
        self._release_once("_tracker_owned", "tracker", lambda: self.tracker.close())

    def _release_resources(self) -> None:
        self._release_session_objects()
        self._window_owned = False
        _safe_destroy_window(self.window_name)
        print("[INFO] Tracking session ended.")
        self._notify_closed()


class _DS4AutoReconnect:
    """Reconnects a dropped DualShock 4 during a session, off-thread, with 1-8 s backoff."""

    def __init__(self, ds4, clock=time.monotonic) -> None:
        self._ds4 = ds4
        self._clock = clock
        self._thread = None
        self._backoff_s = 1.0
        self._next_ts = 0.0
        self._closed = threading.Event()

    def poll(self) -> bool:
        """Call once per loop. Returns True when a reconnect attempt was started."""
        if self._ds4.is_connected:
            self._backoff_s = 1.0
            self._next_ts = 0.0
            return False
        now = self._clock()
        if self._closed.is_set() or now < self._next_ts or (self._thread is not None and self._thread.is_alive()):
            return False
        self._next_ts = now + self._backoff_s
        self._backoff_s = min(8.0, self._backoff_s * 2.0)
        self._thread = threading.Thread(target=self._attempt, daemon=True, name="DS4AutoReconnect")
        self._thread.start()
        return True

    def _attempt(self) -> None:
        try:
            if self._ds4.connect(permissive=self._ds4.permissive_mode) and not self._closed.is_set():
                self._ds4.set_psmove_streaming(True)
                print("[INFO] DualShock 4 reconnected automatically.")
        except Exception as exc:
            print(f"[WARN] DualShock 4 auto-reconnect failed: {exc}")

    def close(self) -> None:
        self._closed.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)


def run_ds4_tracking_session(config, on_close_callback=None, stop_event=None, headless=False):
    """
    Dedicated motion tracking loop for the Sony DualShock 4 controller over Bluetooth/USB.
    Streams 6-axis physical IMU (accelerometer + gyroscope) and button inputs directly into
    Just Dance PC via the in-memory PlayStation Move (ZCM2) HID emulator, syncs sphere RGB
    color & rumble back to the DualShock 4 Light Bar, and handles hotkeys ([Q] Quit, [R] Reconnect).
    """
    from sensor.ds4_controller import get_ds4_controller
    from sensor.kinect_emulator import get_kinect_emulator
    from sensor.psmove_shared_memory import get_psmove_bridge
    from skalitz.overlay import TrackingOverlay

    ds4 = get_ds4_controller()
    ds4.permissive_mode = bool(config.get("ds4_permissive_mode", True))
    ds4.sync_lightbar = bool(config.get("ds4_sync_lightbar", True))
    if not ds4.is_connected:
        ds4.connect(permissive=ds4.permissive_mode)

    hand = str(config.get("ds4_hand", "right")).lower()
    sens = float(config.get("ds4_sensitivity", 1.0))
    ds4.hand = hand
    ds4.sensitivity = sens

    # Ensure in-memory emulator daemon is running so LegacyMove.dll / LegacyMove_x64.dll attaches
    local_emulator = get_kinect_emulator(config)
    started_emulator_locally = not bool(getattr(local_emulator, "_running", False))
    local_emulator.enabled = True
    local_emulator.start()
    from sensor.session_logger import get_session_logger
    from skalitz.engine.gpu_accelerator import get_gpu_accelerator
    session_logger = get_session_logger()
    gpu_accel = get_gpu_accelerator()
    gpu_accel.configure(bool(config.get("gpu_acceleration_enabled", False)))
    gpu_accel.reset_session_stats()
    session_logger.log_gpu_diagnostics(
        gpu_accel.get_telemetry_snapshot(),
        event_label="Tracking Session GPU Init",
    )

    psmove_bridge = get_psmove_bridge()
    ds4.set_psmove_streaming(True)

    set_high_resolution_timer(True)
    set_realtime_process_qos(True)

    overlay = TrackingOverlay(show_hud=True)

    window_name = "Legacy PSCam Sensor — DualShock 4 (PS Move)"
    if not headless:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_EXPANDED)
        cv2.resizeWindow(window_name, 720, 480)
        apply_window_icon(window_name)

    print("\n==========================================")
    print("  STARTING DUALSHOCK 4 -> PS MOVE (ZCM2) SESSION")
    print(f"  Hand: {hand.upper()} | Sensitivity: {sens:.2f}x | LightBar Sync: {ds4.sync_lightbar}")
    print(f"  Connected: {ds4.is_connected} | Polling: {ds4.state.sample_rate_hz:.0f} Hz | Battery: {ds4.state.battery_pct}%")
    print("==========================================\n")

    canvas_w, canvas_h = 640, 480
    dark_bg = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    for y in range(canvas_h):
        r_val = int(14 + (y / canvas_h) * 8)
        g_val = int(18 + (y / canvas_h) * 10)
        b_val = int(26 + (y / canvas_h) * 14)
        dark_bg[y, :] = (b_val, g_val, r_val)

    action_toast = ""
    toast_until = 0.0

    t_start_ds4 = time.time()
    ds4_samples_count = 0
    ds4_rumble_samples = 0
    ds4_peak_rumble_game = 0
    ds4_peak_rumble_ctrl = 0
    auto_reconnect = _DS4AutoReconnect(ds4)

    try:
        from sensor.session_logger import get_session_logger
        conn_str = "USB" if ds4.is_usb else "Bluetooth"
        ds4_summary = f"{ds4.state.controller_name} ({conn_str}), PS Move ZCM2, Hand: {hand}, Sens: {sens}x"
        get_session_logger().map_active_controller(
            controller_type="ds4",
            name=ds4.state.controller_name,
            details=ds4_summary,
        )
        get_session_logger().start_telemetry_tracking(
            source="ds4",
            song_name="DanceSession",
            coach_id=0,
            config_summary=ds4_summary,
        )
    except Exception:
        pass

    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                break

            auto_reconnect.poll()
            st = ds4.state
            ax, ay, az = st.accel_g
            tot_g = math.sqrt(ax * ax + ay * ay + az * az)

            emu_st = local_emulator.get_status()
            attached_game_name = str(emu_st.get("game_name") or "").strip().lower()
            is_legacy_2018 = bool(attached_game_name) and ("lab" not in attached_game_name)
            ds4.set_psmove_legacy2018_buttons(is_legacy_2018)
            if st.psmove_game_connected:
                game_lbl = emu_st.get("game_name") or "Just Dance"
                psmove_status = f"Linked ({game_lbl})"
                psmove_connected = True
            elif emu_st.get("psmove_hooked"):
                psmove_status = "Ready (Waiting Slot)"
                psmove_connected = False
            elif emu_st.get("connected"):
                psmove_status = "Game Hooked"
                psmove_connected = False
            else:
                psmove_status = hook_problem_text(emu_st.get("last_error_code")) or "Waiting for Game..."
                psmove_connected = False

            ds4_samples_count += 1
            rumble_game = int(getattr(st, "psmove_rumble", 0))
            rumble_ctrl = int(getattr(st, "psmove_rumble_applied", 0))
            if rumble_game > 0 or rumble_ctrl > 0:
                ds4_rumble_samples += 1
                if rumble_game > ds4_peak_rumble_game:
                    ds4_peak_rumble_game = rumble_game
                if rumble_ctrl > ds4_peak_rumble_ctrl:
                    ds4_peak_rumble_ctrl = rumble_ctrl
            ds4_fb_str = (
                f"rumble={rumble_game}/{rumble_ctrl}"
                if (rumble_game > 0 or rumble_ctrl > 0)
                else ""
            )
            ds4_active_btns = [k for k, v in st.buttons.items() if v]
            ds4_btn_csv = "+".join(ds4_active_btns) if ds4_active_btns else ""
            try:
                session_logger.record_telemetry_sample(
                    ts_ms=int(time.time() * 1000),
                    source="ds4",
                    song_name=None,
                    coach_id=0,
                    is_tracked=ds4.is_connected,
                    ax=ax,
                    ay=ay,
                    az=az,
                    speed_mps=0.0,
                    cam_fps=st.sample_rate_hz,
                    game_feedback=ds4_fb_str,
                    btn_override=ds4_btn_csv,
                    rumble_game=rumble_game,
                    rumble_ctrl=rumble_ctrl,
                )
            except Exception as e:
                try:
                    session_logger.log_throttled(
                        "telemetry_ds4_err", "WARN", "TELEMETRY", f"DS4 telemetry sample error: {e}"
                    )
                except Exception:
                    pass

            if headless:
                # Background Mode: no status window; keep the 60 Hz pacing of the windowed loop
                if stop_event is not None:
                    stop_event.wait(0.016)
                else:
                    time.sleep(0.016)
                continue

            frame = dark_bg.copy()

            now_ts = time.time()
            current_toast = action_toast if now_ts < toast_until else None

            frame = overlay.draw_controller_hud(
                frame=frame,
                controller_name=st.controller_name,
                conn_type="USB" if ds4.is_usb else "Bluetooth",
                hand=hand,
                sens=sens,
                sample_rate_hz=st.sample_rate_hz,
                battery_pct=st.battery_pct,
                is_charging=st.is_charging,
                is_connected=ds4.is_connected,
                imu_frozen=st.imu_frozen,
                psmove_status=psmove_status,
                psmove_connected=psmove_connected,
                sphere_rgb=st.psmove_sphere_rgb,
                tot_g=tot_g,
                action_toast=current_toast,
                accel_axes=(ax, ay, az),
                gyro_axes=st.gyro,
            )

            cv2.imshow(window_name, frame)

            key = cv2.waitKey(16) & 0xFF
            if key in (27, ord('q'), ord('Q')):
                print("[INFO] DualShock 4 tracking session terminated by user ([Q] key).")
                break
            elif key in (ord('h'), ord('H')):
                overlay.toggle_hud()
            elif key in (ord('d'), ord('D')):
                dbg_on = overlay.toggle_debug()
                print(f"[INFO] Spatial debug overlay toggled to: {dbg_on}")
            elif key in (ord('r'), ord('R')):
                print("[INFO] Reconnecting DualShock 4 controller ([R] key)...")
                action_toast = "Reconnecting DualShock 4..."
                toast_until = time.time() + 2.0
                ds4.disconnect()
                time.sleep(0.15)
                success = ds4.connect(permissive=ds4.permissive_mode)
                if success:
                    ds4.set_psmove_streaming(True)
                    ds4.trigger_rumble(small=160, large=100, duration_sec=0.25)
                    action_toast = "DualShock 4 Reconnected"
                    toast_until = time.time() + 1.8
                    print("[INFO] DualShock 4 reconnected successfully!")
                else:
                    action_toast = "[!] Reconnect Failed — Check Bluetooth/USB"
                    toast_until = time.time() + 2.0
                    print("[WARN] Failed to reconnect DualShock 4.")

            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break

    except Exception as e:
        _note_failure("DS4", "Exception in DualShock 4 tracking loop", e)
    finally:
        auto_reconnect.close()
        ds4.set_psmove_legacy2018_buttons(False)
        ds4.set_psmove_streaming(False)
        psmove_bridge.write_inactive()
        set_realtime_process_qos(False)
        set_high_resolution_timer(False)
        try:
            from sensor.session_logger import get_session_logger
            dur = round(time.time() - t_start_ds4, 2)
            get_session_logger().stop_telemetry_tracking({
                "duration_s": dur,
                "samples_count": ds4_samples_count,
                "avg_hz": round(ds4_samples_count / max(1.0, dur), 1),
                "rumble_samples": ds4_rumble_samples,
                "rumble_peak_game": ds4_peak_rumble_game,
                "rumble_peak_ctrl": ds4_peak_rumble_ctrl,
            })
        except Exception:
            pass
        if local_emulator is not None and started_emulator_locally:
            local_emulator.stop()
        _safe_destroy_window(window_name)
        print("[INFO] DualShock 4 tracking session ended.")
        if on_close_callback:
            on_close_callback()

    return True


def run_phone_controller_session(config, on_close_callback=None, stop_event=None, headless=False):
    """
    Dedicated motion controller session for iPhone (Safari) / Android (Chrome) Phone Controller.
    Streams 6-axis smartphone IMU + virtual buttons over HTTPS/WSS directly into Just Dance PC
    via the native PlayStation Move (ZCM2) HID emulator (`LegacyMove.dll` / `LegacyMove_x64.dll`),
    syncing live Player Color RGB & vibration feedback back to the phone screen.
    """
    from sensor.kinect_emulator import get_kinect_emulator
    from sensor.phone_controller import get_phone_controller_server
    from sensor.session_logger import get_session_logger

    port = int(config.get("phone_ctrl_port", 8444))
    sens = float(config.get("phone_ctrl_sensitivity", 1.0))
    sync_fb = bool(config.get("phone_ctrl_sync_feedback", True))

    srv = get_phone_controller_server(port=port)
    srv.sensitivity = sens
    srv.sync_feedback = sync_fb
    if not srv.running:
        srv.start()

    local_emulator = get_kinect_emulator(config)
    started_emulator_locally = not bool(getattr(local_emulator, "_running", False))
    local_emulator.enabled = True
    local_emulator.start()

    srv.start_psmove_streaming()

    set_high_resolution_timer(True)
    set_realtime_process_qos(True)

    window_name = "Legacy PSCam Sensor — Phone Controller (PS Move)"
    if not headless:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_EXPANDED)
        cv2.resizeWindow(window_name, 720, 480)
        apply_window_icon(window_name)

    canvas_w, canvas_h = 640, 480
    dark_bg = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    for y in range(canvas_h):
        r_val = int(14 + (y / canvas_h) * 8)
        g_val = int(18 + (y / canvas_h) * 10)
        b_val = int(26 + (y / canvas_h) * 14)
        dark_bg[y, :] = (b_val, g_val, r_val)

    session_logger = get_session_logger()
    t_start = time.time()
    samples_count = 0
    phone_rumble_samples = 0
    phone_peak_rumble_game = 0
    phone_peak_rumble_ctrl = 0

    try:
        st0 = srv.get_status()
        summary = f"Phone Controller ({st0.get('device_name', 'Smartphone')}, {st0.get('platform', 'mobile')}), PS Move ZCM2, Sens: {sens}x"
        session_logger.map_active_controller(
            controller_type="phone_ctrl",
            name=f"Phone Controller ({st0.get('device_name', 'Smartphone')})",
            details=summary,
        )
        session_logger.start_telemetry_tracking(
            source="phone_ctrl",
            song_name="DanceSession",
            coach_id=0,
            config_summary=summary,
        )
    except Exception:
        pass

    print("\n==========================================")
    print("  STARTING PHONE CONTROLLER -> PS MOVE (ZCM2) SESSION")
    print(f"  Sensitivity: {sens:.2f}x | Color/Rumble Sync: {sync_fb}")
    print("==========================================\n")

    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                break

            st = srv.get_status()
            ax, ay, az = st.get("accel_g", (0.0, 1.0, 0.0))

            emu_st = local_emulator.get_status()
            if emu_st.get("psmove_hooked"):
                game_lbl = emu_st.get("game_name") or "Just Dance"
                psmove_status = f"Linked ({game_lbl})"
            elif emu_st.get("connected"):
                psmove_status = "Game Hooked"
            else:
                psmove_status = hook_problem_text(emu_st.get("last_error_code")) or "Waiting for Game..."

            samples_count += 1
            active_btns = st.get("buttons", [])
            btn_csv = "+".join(active_btns) if active_btns else ""
            is_active_trk = bool((st["connected"] and st["sensors_active"]) or st.get("recently_active", False))
            rumble_game = int(st.get("rumble_game", st.get("rumble", 0)))
            rumble_ctrl = int(st.get("rumble_ctrl", 0))
            if rumble_game > 0 or rumble_ctrl > 0:
                phone_rumble_samples += 1
                if rumble_game > phone_peak_rumble_game:
                    phone_peak_rumble_game = rumble_game
                if rumble_ctrl > phone_peak_rumble_ctrl:
                    phone_peak_rumble_ctrl = rumble_ctrl
            phone_fb_parts = []
            if st.get("in_song"):
                phone_fb_parts.append("in_song=1")
            if rumble_game > 0 or rumble_ctrl > 0:
                phone_fb_parts.append(f"rumble={rumble_game}/{rumble_ctrl}")
            phone_fb_str = ";".join(phone_fb_parts)
            try:
                session_logger.record_telemetry_sample(
                    ts_ms=int(time.time() * 1000),
                    source="phone_ctrl",
                    song_name=None,
                    coach_id=0,
                    is_tracked=is_active_trk,
                    ax=ax,
                    ay=ay,
                    az=az,
                    speed_mps=0.0,
                    cam_fps=float(st["hz"]),
                    game_feedback=phone_fb_str,
                    btn_override=btn_csv,
                    rumble_game=rumble_game,
                    rumble_ctrl=rumble_ctrl,
                )
            except Exception as e:
                try:
                    session_logger.log_throttled(
                        "telemetry_phone_ctrl_err", "WARN", "TELEMETRY", f"Phone Controller telemetry error: {e}"
                    )
                except Exception:
                    pass

            canvas = dark_bg.copy()
            slots_st = st.get("slots") or []
            conn_cnt = int(st.get("connected_count", 0))
            cv2.putText(
                canvas,
                f"PHONE CONTROLLER ({conn_cnt}/4 PLAYERS)",
                (125, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (240, 244, 250),
                2,
                cv2.LINE_AA,
            )

            # Render 4 player slot pills (P1..P4) cleanly across the canvas
            xs = (100, 246, 394, 540)
            for idx, cx in enumerate(xs):
                sst = slots_st[idx] if idx < len(slots_st) else {}
                is_c = bool(sst.get("connected"))
                is_r = bool(sst.get("reconnecting"))
                r_c, g_c, b_c = sst.get("rgb", (0, 112, 209)) if (is_c or is_r) else (52, 62, 82)
                cv2.circle(canvas, (cx, 175), 38, (b_c, g_c, r_c), -1 if is_c else 2, cv2.LINE_AA)
                cv2.circle(canvas, (cx, 175), 40, (235, 240, 248) if is_c else (90, 102, 124), 2, cv2.LINE_AA)
                lbl = f"P{idx + 1}"
                cv2.putText(canvas, lbl, (cx - 16, 183), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255) if is_c else (150, 162, 180), 2, cv2.LINE_AA)
                sub_lbl = (
                    f"{sst.get('hz', 0):.0f} Hz"
                    if is_c and sst.get("sensors_active")
                    else ("Reconn..." if is_r else ("Allow..." if is_c else "Empty"))
                )
                cv2.putText(canvas, sub_lbl, (cx - 28, 242), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (140, 225, 165) if is_c else (130, 144, 166), 1, cv2.LINE_AA)

            cv2.putText(canvas, f"Game Link: {psmove_status}", (175, 315), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (200, 212, 228), 1, cv2.LINE_AA)
            cv2.putText(canvas, "Press [Q] or [ESC] to stop controller session", (150, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (140, 154, 175), 1, cv2.LINE_AA)

            if headless:
                time.sleep(0.016)  # no window: the session ends through stop_event
                continue
            cv2.imshow(window_name, canvas)
            key = cv2.waitKey(16) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    except Exception as e:
        _note_failure("PHONE", "Exception in Phone Controller loop", e)
    finally:
        srv.stop_psmove_streaming()
        set_realtime_process_qos(False)
        set_high_resolution_timer(False)
        try:
            dur = round(time.time() - t_start, 2)
            session_logger.stop_telemetry_tracking({
                "duration_s": dur,
                "samples_count": samples_count,
                "avg_hz": round(samples_count / max(1.0, dur), 1),
                "rumble_samples": phone_rumble_samples,
                "rumble_peak_game": phone_peak_rumble_game,
                "rumble_peak_ctrl": phone_peak_rumble_ctrl,
            })
        except Exception:
            pass
        if local_emulator is not None and started_emulator_locally:
            local_emulator.stop()
        if not headless:
            _safe_destroy_window(window_name)
        print("[INFO] Phone Controller session ended.")
        if on_close_callback:
            on_close_callback()

    return True
