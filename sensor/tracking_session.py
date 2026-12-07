"""
Tracking Session Runner for Legacy PSCam Sensor.
Coordinates camera stream, MediaPipe pose processing (1P & 2P),
shared memory output, and OpenCV HUD preview window.
"""
import os
import time
import math
import cv2
import ctypes
from ctypes import wintypes
import threading
import numpy as np
from typing import Tuple
from sensor.camera_manager import LatestFrameCamera, CameraManager
from sensor.kinect_shared_memory import get_kinect_bridge
from sensor.config_manager import parse_preset
from sensor.gesture_detector import (
    ArmRaiseGestureDetector,
    check_arm_raised,
    dispatch_enter_keystroke,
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


def set_realtime_process_qos(enable: bool = True) -> None:
    """
    Prevents Windows 11 EcoQoS / Thread Director from demoting the sensor process to throttled
    E-cores (~13 FPS) when Just Dance Legacy runs fullscreen in the foreground.
    Raises priority to HIGH_PRIORITY_CLASS and disables ProcessPowerThrottling during active
    tracking, cleanly restoring NORMAL_PRIORITY_CLASS when the session ends.
    """
    if os.name != "nt":
        return
    try:
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        hproc = k32.GetCurrentProcess()

        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.SetPriorityClass.restype = wintypes.BOOL
        # HIGH_PRIORITY_CLASS = 0x80, NORMAL_PRIORITY_CLASS = 0x20
        k32.SetPriorityClass(hproc, 0x00000080 if enable else 0x00000020)

        # ProcessPowerThrottling = 4, PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 0x1
        # ControlMask=1, StateMask=0 explicitly opts out of Windows 11 Efficiency Mode throttling.
        if hasattr(k32, "SetProcessInformation"):
            k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
            k32.SetProcessInformation.restype = wintypes.BOOL
            state = _PROCESS_POWER_THROTTLING_STATE(
                Version=1,
                ControlMask=1 if enable else 0,
                StateMask=0,
            )
            k32.SetProcessInformation(hproc, 4, ctypes.byref(state), ctypes.sizeof(state))

        # Keep CPU awake during active dance session (ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        k32.SetThreadExecutionState.argtypes = [wintypes.DWORD]
        k32.SetThreadExecutionState.restype = wintypes.DWORD
        k32.SetThreadExecutionState(0x80000001 if enable else 0x80000000)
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


def run_tracking_session(config, on_close_callback=None, stop_event=None, prewarmed_camera=None):
    """
    Starts the live tracking loop (supports 1 Player Solo and 2 Players Duo).
    config: dictionary with tracking parameters.
    on_close_callback: optional function called when tracking terminates.
    stop_event: optional threading.Event to signal loop termination.
    prewarmed_camera: optional running LatestFrameCamera instance to adopt with 0s latency.
    """
    mode = config.get("camera_mode", "pscam")
    if mode == "ds4":
        return run_ds4_tracking_session(config, on_close_callback=on_close_callback, stop_event=stop_event)

    cam_idx = config.get("camera_index", 0)
    if cam_idx < 0 and mode != "phone_cam":
        cams = CameraManager.enumerate_cameras()
        ps_cams = [c for c in cams if c.is_pscam]
        if mode == "pscam" and ps_cams:
            cam_idx = ps_cams[0].index
        elif cams:
            cam_idx = cams[0].index
        else:
            cam_idx = 0
    if mode == "pscam":
        preset_str = config.get("pscam_preset", "1280x800 @ 60 FPS")
    elif mode == "phone_cam":
        preset_str = config.get("phone_cam_preset", "640x480 @ 30 FPS")
    else:
        preset_str = config.get("webcam_preset", "640x480 @ 30 FPS")
    w, h, target_fps = parse_preset(preset_str)
    smoothing_alpha = config.get("smoothing_alpha", 0.75)
    det_conf = config.get("detection_confidence", 0.45)
    target_height = config.get("target_height_m", 1.75)
    show_hud = config.get("show_hud", True)
    camera_orientation = int(config.get("camera_orientation", 0))
    ps4_eye = "right"
    ps4_backend_mode = str(config.get("ps4_camera_backend", "native")).strip().lower()
    max_players = max(1, min(2, int(config.get("max_players", 1))))

    mode_title = "PlayStation Camera" if mode == "pscam" else ("Phone Camera (Wi-Fi)" if mode == "phone_cam" else "Standard Webcam")
    print(f"\n==========================================")
    print(f"  STARTING TRACKING SESSION")
    print(f"  Mode: {mode_title} | Players: {max_players}P")
    print(f"  Camera: {cam_idx if mode != 'phone_cam' else 'WebApp'} | Resolution: {w}x{h} @ {target_fps} FPS")
    if mode == "pscam":
        print(f"  PS4 Backend: {ps4_backend_mode} | Eye: {ps4_eye}")
    print(f"  Smoothing: {smoothing_alpha}")
    print(f"==========================================\n")

    # Enable Windows 1ms high-precision timer + disable Windows 11 EcoQoS background throttling
    set_high_resolution_timer(True)
    set_realtime_process_qos(True)
    _prev_cv2_threads = None
    try:
        _prev_cv2_threads = int(cv2.getNumThreads())
        if _prev_cv2_threads > 2:
            cv2.setNumThreads(2)
    except Exception:
        _prev_cv2_threads = None

    # Ensure PS4 Camera is initialized (firmware uploaded if in bootloader state)
    if mode == "pscam":
        if ps4_backend_mode == "pscam4win":
            if CameraManager.is_legacy_pscam4win_installed() and not CameraManager.is_legacy_pscam4win_running():
                CameraManager.launch_pscam_tray()
        else:
            CameraManager.initialize_ps4_camera()

    # 1. Acquire process-wide singleton IPC Shared Memory Bridge (Pose V1/V2, Image V1/V2 & CoachX)
    bridge = get_kinect_bridge()

    # 1.1 Always run KinectEmulatorDaemon (Zero-File-Replacement Mode, always active)
    local_kinect_emulator = None
    started_emulator_locally = False
    if bool(config.get("emulate_kinect_enabled", True)):
        from sensor.kinect_emulator import get_kinect_emulator
        local_kinect_emulator = get_kinect_emulator(config)
        started_emulator_locally = not bool(getattr(local_kinect_emulator, "_running", False))
        local_kinect_emulator.enabled = True
        local_kinect_emulator.start()

    from sensor.session_logger import get_session_logger
    from sensor.gpu_accelerator import get_gpu_accelerator
    session_logger = get_session_logger()
    gpu_accel = get_gpu_accelerator()
    gpu_accel.configure(bool(config.get("gpu_acceleration_enabled", False)))
    gpu_accel.reset_session_stats()
    session_logger.log_gpu_diagnostics(
        gpu_accel.get_telemetry_snapshot(),
        event_label="Tracking Session GPU Init",
    )

    def _cleanup_early(cam_obj=None):
        if _prev_cv2_threads is not None:
            try:
                cv2.setNumThreads(_prev_cv2_threads)
            except Exception:
                pass
        set_realtime_process_qos(False)
        set_high_resolution_timer(False)
        if local_kinect_emulator is not None and started_emulator_locally:
            local_kinect_emulator.stop()
        if cam_obj is not None:
            try:
                cam_obj.release()
            except Exception:
                pass
        bridge.write_empty()
        if on_close_callback:
            on_close_callback()

    # 2. Initialize Camera Grabber (pristine raw frames to tracker)
    camera = None
    if (
        prewarmed_camera is not None
        and getattr(prewarmed_camera, "running", False)
        and getattr(prewarmed_camera, "is_compatible", lambda **kw: True)(
            camera_index=cam_idx,
            target_w=w,
            target_h=h,
            target_fps=target_fps,
            is_pscam=(mode == "pscam"),
            orientation=camera_orientation,
            ps4_eye=ps4_eye,
            ps4_backend_mode=ps4_backend_mode,
            is_phone_cam=(mode == "phone_cam"),
        )
    ):
        camera = prewarmed_camera
        camera.activate_live()
        print(f"[CAMERA] Instância pré-aquecida adotada instantaneamente: {w}x{h}@{target_fps}fps")
    else:
        if prewarmed_camera is not None:
            try:
                prewarmed_camera.release()
            except Exception:
                pass
        try:
            camera = LatestFrameCamera(
                camera_index=cam_idx,
                target_w=w,
                target_h=h,
                target_fps=target_fps,
                is_pscam=(mode == "pscam"),
                orientation=camera_orientation,
                ps4_eye=ps4_eye,
                ps4_backend_mode=ps4_backend_mode,
                is_phone_cam=(mode == "phone_cam"),
            )
        except Exception as e:
            print(f"[ERROR] Failed to start camera: {e}")
            _cleanup_early()
            return False

    # 3. Initialize Pose Tracker (lazy-imported so GUI startup & DS4 mode never wait on MediaPipe)
    from sensor.pose_tracker import PoseTracker
    from sensor.tracking_overlay import TrackingOverlay

    preset_model_map = {"performance": "lite", "balanced": "lite", "high": "full", "competitive": "lite"}
    pose_model = str(config.get("pose_model", "")).strip().lower()
    if pose_model == "heavy":
        pose_model = "full"
    if pose_model not in ("lite", "full"):
        pose_model = preset_model_map.get(config.get("tracking_preset", "balanced"), "lite")

    if (target_fps >= 50 or max_players >= 2) and pose_model == "full":
        print(
            f"[PERF] Rastreamento ({max_players}P @ {target_fps} FPS) com modelo '{pose_model}'. "
            f"Para maior estabilidade de FPS na CPU, recomenda-se o perfil 'Balanced' ou 'Performance' (Lite AI)."
        )

    room_key = f"{mode}:{cam_idx}"
    session_cfg = dict(config)
    session_cfg["_room_key"] = room_key

    try:
        tracker = PoseTracker(
            detection_confidence=det_conf,
            smoothing_alpha=smoothing_alpha,
            target_height_m=target_height,
            cfg=session_cfg,
            model_variant=pose_model,
            max_players=max_players,
        )
        # Stereo Vision is always active by default on PlayStation 4 Camera
        if mode == "pscam" and getattr(tracker, "stereo_mode", "disabled") == "disabled":
            tracker.stereo_mode = "sparse_metric"
    except Exception as e:
        print(f"[ERROR] Failed to start MediaPipe Pose Tracker: {e}")
        _cleanup_early(camera)
        return False

    # 4. Initialize Overlay
    overlay = TrackingOverlay(show_hud=show_hud)

    # 5. Ensure virtual PS Move channel is inactive during Camera modes (Kinect v1 only)
    try:
        from sensor.psmove_shared_memory import get_psmove_bridge
        get_psmove_bridge().write_inactive()
    except Exception:
        pass

    gesture_detector = ArmRaiseGestureDetector(
        enabled=bool(config.get("arm_raise_gesture_enabled", True)),
        hold_seconds=float(config.get("arm_raise_hold_seconds", 2.0)),
        cooldown_seconds=2.5,
        auto_disable_on_legacy_lab=True,
        require_legacy_2018_foreground=True,
    )

    window_name = "Legacy PSCam Sensor"
    # The *render* canvas is independent of the camera (crisp HUD/text, never stretched), but the
    # *window* itself follows the camera image aspect so there are no black borders by default.
    from sensor.tracking_overlay import compute_ui_canvas_size
    normal_win_size = fit_window_size(w, h)
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_EXPANDED)
    cv2.resizeWindow(window_name, normal_win_size[0], normal_win_size[1])
    apply_window_icon(window_name)
    window_hwnd = _find_window_hwnd(window_name)
    _preview_resize_buf = None
    _ui_canvas_buf = None
    _ui_canvas_size = compute_ui_canvas_size(normal_win_size[0], normal_win_size[1])
    _last_canvas_probe_ts = 0.0
    _last_frame_dims = None
    _last_bg_preview_ts = 0.0
    _hd_flip_buf = None

    track_fps_counter = 0
    track_fps_last_time = time.time()
    measured_track_fps = float(target_fps)
    telemetry_prev_hand = None

    dev_label = "PS Camera" if mode == "pscam" else ("Phone Camera" if mode == "phone_cam" else "Webcam")
    mode_label = f"{dev_label} ({camera.actual_w}x{camera.actual_h})"

    t_start_session = time.time()
    total_frames = 0
    phone_disconnect_since = None
    PHONE_RECONNECT_GRACE_S = 6.0

    # Clear previous session's rotating body-cache disk snapshot (mirrors session_telemetry.csv lifecycle)
    try:
        from sensor.body_cache import SessionBodyCache
        SessionBodyCache.clear_session_snapshot()
    except Exception:
        pass

    try:
        from sensor.session_logger import get_session_logger
        preset_name = str(config.get("tracking_preset", "balanced"))
        infer_q = str(config.get("infer_quality_mode", "auto"))
        seg_m = str(config.get("segmentation_mode", "accurate"))
        p_lock = bool(config.get("person_lock_enabled", True))
        cfg_summary = (
            f"{w}x{h}@{target_fps}FPS, mode={mode}, players={max_players}P, "
            f"preset={preset_name}, model={pose_model}, infer={infer_q}, seg={seg_m}, lock={p_lock}"
        )
        get_session_logger().map_active_controller(
            controller_type="camera",
            name="PlayStation 4 Camera" if mode == "pscam" else ("Phone Camera (Wi-Fi)" if mode == "phone_cam" else "Standard Webcam"),
            details=cfg_summary,
        )
        get_session_logger().start_telemetry_tracking(
            source="camera",
            song_name="DanceSession",
            coach_id=0,
            config_summary=cfg_summary,
        )
    except Exception:
        pass

    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                break

            if mode == "phone_cam" and getattr(camera, "phone_cam_server", None) is not None:
                if camera.phone_cam_server.is_client_connected:
                    if phone_disconnect_since is not None:
                        print("[PHONE-CAM] Smartphone reconnected seamlessly within grace window.")
                        phone_disconnect_since = None
                else:
                    now_dc = time.monotonic()
                    if phone_disconnect_since is None:
                        phone_disconnect_since = now_dc
                        print("[PHONE-CAM] Smartphone link interrupted; waiting up to 6s for auto-reconnect...")
                    elif (now_dc - phone_disconnect_since) >= PHONE_RECONNECT_GRACE_S:
                        print("[PHONE-CAM] Smartphone disconnected (grace window expired). Ending tracking session...")
                        break

            ret, frame, cam_fps = camera.read(only_new=True)
            if not ret or frame is None:
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q'), ord('Q')):
                    break
                elif key in (ord('c'), ord('C')):
                    tracker.recalibrate()
                    print("[INFO] Height/skeleton & identity memory recalibration triggered!")
                elif key in (ord('h'), ord('H')):
                    overlay.toggle_hud()
                elif key in (ord('d'), ord('D')):
                    overlay.toggle_debug()
                elif key in (ord('p'), ord('P')):
                    pip_on = overlay.toggle_pip()
                    apply_pip_window_state(window_name, pip_on, camera.actual_w or w, camera.actual_h or h, normal_win_size)
                    print(f"[INFO] Picture-in-Picture (PiP) mode toggled to: {pip_on}")
                elif key in (ord('o'), ord('O')):
                    camera_orientation = (camera_orientation + 90) % 360
                    camera.set_orientation(camera_orientation)
                    print(f"[INFO] Camera orientation toggled to: {camera_orientation}°")
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
                time.sleep(0.0015)
                continue

            t_loop_cpu_start = time.perf_counter()
            frame_secondary = None
            if getattr(tracker, "stereo_mode", "disabled") != "disabled":
                if ps4_eye == "left":
                    if hasattr(camera, "read_right_mono"):
                        frame_secondary = camera.read_right_mono()
                    if frame_secondary is None:
                        st_data = camera.read_stereo(only_new=False)
                        if st_data:
                            frame_secondary = st_data.get("right_bgr")
                else:
                    if hasattr(camera, "read_left_mono"):
                        frame_secondary = camera.read_left_mono()
                    if frame_secondary is None and hasattr(camera, "read_left_eye"):
                        frame_secondary = camera.read_left_eye(mono=True)
                    if frame_secondary is None:
                        st_data = camera.read_stereo(only_new=False)
                        if st_data:
                            frame_secondary = st_data.get("left_bgr")

            # Process 1 or 2 poses on pristine RAW frame with MediaPipe (guarantees correct anatomical limbs)
            capture_ts = getattr(camera, "last_read_capture_ts", None)
            multi_res = tracker.process_frame_multi(
                frame, frame_left=frame_secondary, primary_eye=ps4_eye, capture_ts=capture_ts
            )
            is_tracked = multi_res.any_tracked
            primary_p = multi_res.primary_player
            kinect_joints = primary_p.kinect_joints if primary_p else None
            body_mask = multi_res.player_index_mask

            # Measure tracking FPS
            track_fps_counter += 1
            now = time.time()
            dt = now - track_fps_last_time
            if dt >= 1.0:
                measured_track_fps = track_fps_counter / dt
                track_fps_counter = 0
                track_fps_last_time = now

            # Determine preview visibility BEFORE scaling so when Just Dance runs fullscreen
            # in the foreground (or tracking window is minimized), we skip the intermediate 800x500
            # preview buffer and resize/flip directly into exact 640x480 Kinect IPC dimensions (~4x faster).
            if not window_hwnd:
                window_hwnd = _find_window_hwnd(window_name)
            preview_minimized = is_window_minimized(window_hwnd)
            preview_fg = (not preview_minimized) and (overlay.pip_mode or not is_window_background(window_hwnd))
            need_bg_thumb = (
                (not preview_minimized)
                and (not preview_fg)
                and ((time.perf_counter() - _last_bg_preview_ts) >= 1.50)
            )

            # In fullscreen gameplay (tracking window behind the game, tracked),
            # write the 2.46 MB 640x480 BGRA color payload on every 2nd tick (~15 Hz) while keeping
            # the 344B/664B skeleton and 76 KB 320x240 HUD silhouette mask at full native FPS (~30-60 Hz).
            skip_bgra_tick = (
                (not preview_fg)
                and (not need_bg_thumb)
                and (_preview_resize_buf is not None)
                and is_tracked
                and (multi_res.tracked_mask > 0)
                and (total_frames % 2 == 1)
            )

            fh, fw = frame.shape[:2]
            if not preview_fg:
                prev_w, prev_h = 640, 480
                if not skip_bgra_tick:
                    if _preview_resize_buf is None or _preview_resize_buf.shape[:2] != (prev_h, prev_w):
                        _preview_resize_buf = np.empty((prev_h, prev_w, 3), dtype=np.uint8)
                    if fw != prev_w or fh != prev_h:
                        cv2.resize(frame, (prev_w, prev_h), dst=_preview_resize_buf, interpolation=cv2.INTER_LINEAR)
                        cv2.flip(_preview_resize_buf, 1, dst=_preview_resize_buf)
                    else:
                        cv2.flip(frame, 1, dst=_preview_resize_buf)
                display_frame = _preview_resize_buf
            else:
                # Capping the working preview buffer to <= 800px wide (e.g. 800x500 for 1280x800 PS4 Camera)
                # preserves >100% of Kinect's 640x400 detail while keeping foreground overlay fast.
                if fw > 800:
                    prev_w = 800
                    prev_h = max(200, (int(round(fh * (800.0 / float(fw)))) // 2) * 2)
                    if _preview_resize_buf is None or _preview_resize_buf.shape[:2] != (prev_h, prev_w):
                        _preview_resize_buf = np.empty((prev_h, prev_w, 3), dtype=np.uint8)
                    cv2.resize(frame, (prev_w, prev_h), dst=_preview_resize_buf, interpolation=cv2.INTER_LINEAR)
                    work_frame = _preview_resize_buf
                else:
                    prev_w, prev_h = fw, fh
                    work_frame = frame
                display_frame = cv2.flip(work_frame, 1)

            sx_prev = prev_w / float(max(1, fw))
            sy_prev = prev_h / float(max(1, fh))

            # Always mirror mask & preview coordinates AFTER un-mirrored MediaPipe inference
            display_mask = cv2.flip(body_mask, 1) if body_mask is not None else None
            display_players_px = [
                [
                    (int(round((fw - 1 - p[0]) * sx_prev)), int(round(p[1] * sy_prev)), p[2])
                    for p in pf.pixel_joints
                ]
                if (pf is not None and pf.tracked and pf.pixel_joints)
                else None
                for pf in multi_res.players
            ]
            display_players_hand_details = []
            for pf in multi_res.players:
                raw_hd = getattr(pf, "pixel_hand_details", None) if (pf is not None and pf.tracked) else None
                if isinstance(raw_hd, dict):
                    mir_hd = {}
                    for side in ("left", "right"):
                        sd = raw_hd.get(side)
                        if isinstance(sd, dict):
                            msd = {"state": int(sd.get("state", 2)), "conf": int(sd.get("conf", 0))}
                            for k in ("index", "pinky", "thumb"):
                                pt = sd.get(k)
                                if pt is not None and len(pt) >= 3:
                                    msd[k] = (
                                        int(round((fw - 1 - pt[0]) * sx_prev)),
                                        int(round(pt[1] * sy_prev)),
                                        float(pt[2]),
                                    )
                            mir_hd[side] = msd
                    display_players_hand_details.append(mir_hd)
                else:
                    display_players_hand_details.append(None)

            # Detect arm raised gesture using mirrored/scaled preview coordinates so the radial ring aligns 1:1
            gesture_info = gesture_detector.update_multi(display_players_px, is_tracked=is_tracked)

            kinect_frame, kinect_mask = display_frame, display_mask

            # Update Shared Memory for Just Dance PC (JDB2 25-joint Durango + JDP1/JDP2 + JMI1/JMI2)
            players_3d = [
                pf.kinect_joints if (pf is not None and pf.tracked) else None
                for pf in multi_res.players
            ]
            players_body25 = [
                pf.body25 if (pf is not None and pf.tracked) else None
                for pf in multi_res.players
            ]
            # Exact normalized 2D head/face point in the mirrored frame sent to Legacy20 / Legacy20_x64
            head_uv = None
            if (
                display_players_px
                and display_players_px[0] is not None
                and len(display_players_px[0]) > 3
                and prev_w > 0
                and prev_h > 0
            ):
                hx_px, hy_px, h_conf = display_players_px[0][3]
                if h_conf > 0.05:
                    head_uv = (
                        max(0.0, min(1.0, float(hx_px) / float(prev_w))),
                        max(0.0, min(1.0, float(hy_px) / float(prev_h))),
                    )

            if is_tracked and multi_res.tracked_mask > 0:
                bridge.write_multi(
                    players_3d,
                    kinect_frame,
                    kinect_mask,
                    tracked_mask=multi_res.tracked_mask,
                    skip_bgra=skip_bgra_tick,
                    players_body25=players_body25,
                    head_uv=head_uv,
                )
            else:
                # Keep live camera image flowing to Just Dance even when untracked (zero skeleton/mask)
                bridge.pose.write_empty()
                bridge.pose_v2.write_empty()
                bridge.body25.write_empty()
                bridge.image.write_image_and_mask(kinect_frame, None, tracked=False)
                bridge.coach_x.write_coach_x(coach_x=0.0, enabled=False)

            total_frames += 1
            hand_speed = 0.0
            try:
                idx_sh, idx_el, idx_wr, idx_hd = (8, 9, 10, 11)
                h_pos = _extract_joint_xyz(kinect_joints[idx_hd]) if (kinect_joints and len(kinect_joints) > idx_hd) else (0.0, 0.0, 0.0)
                s_r = _extract_joint_xyz(kinect_joints[idx_sh]) if (kinect_joints and len(kinect_joints) > idx_sh) else (0.0, 0.0, 0.0)
                e_r = _extract_joint_xyz(kinect_joints[idx_el]) if (kinect_joints and len(kinect_joints) > idx_el) else (0.0, 0.0, 0.0)
                w_r = _extract_joint_xyz(kinect_joints[idx_wr]) if (kinect_joints and len(kinect_joints) > idx_wr) else (0.0, 0.0, 0.0)
                j_count = sum(1 for j in kinect_joints if _extract_joint_conf(j) > 0.3) if kinect_joints else 0
                # Camera tracking has no IMU: use scoring-hand velocity relative to
                # the shoulder so telemetry can reveal landmark/energy spikes.
                now_telemetry = time.perf_counter()
                rel_hand = (h_pos[0] - s_r[0], h_pos[1] - s_r[1], h_pos[2] - s_r[2])
                if is_tracked and telemetry_prev_hand is not None:
                    prev_rel, prev_t = telemetry_prev_hand
                    sample_dt = now_telemetry - prev_t
                    if 0.012 <= sample_dt <= 0.15:
                        hand_speed = math.sqrt(sum((a - b) ** 2 for a, b in zip(rel_hand, prev_rel))) / sample_dt
                telemetry_prev_hand = (rel_hand, now_telemetry) if is_tracked else None
                session_logger.record_telemetry_sample(
                    ts_ms=int(time.time() * 1000),
                    source="camera",
                    song_name=None,
                    coach_id=0,
                    is_tracked=is_tracked,
                    ax=0.0,
                    ay=0.0,
                    az=0.0,
                    speed_mps=hand_speed,
                    hand_pos=h_pos,
                    shoulder_r=s_r,
                    elbow_r=e_r,
                    wrist_r=w_r,
                    joints_tracked_count=j_count,
                    cam_fps=cam_fps,
                    infer_fps=measured_track_fps,
                    game_feedback="",
                    gpu_backend=gpu_accel.active_backend,
                    gpu_preproc_ms=gpu_accel.last_preproc_ms,
                    infer_ms=gpu_accel.last_infer_ms,
                )
                session_logger.log_throttled(
                    "gpu_telem_periodic",
                    "INFO",
                    "GPU-TELEM",
                    f"backend={gpu_accel.active_backend}, neural={gpu_accel.caps.neural_backend}, "
                    f"preproc_ema={gpu_accel.preproc_ms_ema:.2f}ms, infer_ema={gpu_accel.infer_ms_ema:.2f}ms, "
                    f"frames_gpu={gpu_accel.frames_gpu}, frames_cpu={gpu_accel.frames_cpu}, "
                    f"fallbacks={gpu_accel.fallback_count}",
                    interval_s=15.0,
                )
            except Exception as e:
                try:
                    session_logger.log_throttled(
                        "telemetry_cam_err", "WARN", "TELEMETRY", f"Camera telemetry sample error: {e}"
                    )
                except Exception:
                    pass

            # Report pure tracking + IPC CPU latency (MediaPipe + stereo + Arm Surgery + filters + bridge IPC,
            # strictly excluding camera arrival wait and optional HD preview rendering) so foreground preview
            # overhead never starves 1P MediaPipe down to 320x200 px before switching to fullscreen Just Dance.
            tracking_cpu_ms = (time.perf_counter() - t_loop_cpu_start) * 1000.0
            tracker.report_loop_cpu_ms(tracking_cpu_ms)

            # Skip OpenCV overlay & imshow when tracking window is minimized, and throttle heavily (~0.67 Hz
            # lightweight refresh using already-scaled 640x480 display_frame) when hidden behind fullscreen Just Dance
            # (not foreground and not PiP always-on-top) to eliminate 4 Hz (+20 ms) frame-pacer stutters.
            should_render_preview = False
            is_bg_preview = False
            if not preview_minimized:
                if preview_fg:
                    should_render_preview = True
                elif need_bg_thumb:
                    _last_bg_preview_ts = time.perf_counter()
                    should_render_preview = True
                    is_bg_preview = True
            if should_render_preview and is_bg_preview:
                # Lightweight Alt-Tab thumbnail refresh only (never flip 1280x800 or compose HD canvas behind game)
                cv2.imshow(window_name, display_frame)
            elif should_render_preview:
                # Independent HD UI canvas that follows the *window* aspect (never stretching text/HUD).
                # When the camera image aspect changes (e.g. phone rotated), resize the window to match
                # the image aspect so the video fills the window cleanly without black borders.
                now_canvas = time.perf_counter()
                if (fw, fh) != _last_frame_dims:
                    _last_frame_dims = (fw, fh)
                    if not overlay.pip_mode:
                        normal_win_size = fit_window_size(fw, fh)
                        try:
                            cv2.resizeWindow(window_name, normal_win_size[0], normal_win_size[1])
                        except Exception:
                            pass
                        _ui_canvas_size = compute_ui_canvas_size(normal_win_size[0], normal_win_size[1])
                        _last_canvas_probe_ts = 0.0
                if (now_canvas - _last_canvas_probe_ts) >= 0.25:
                    _last_canvas_probe_ts = now_canvas
                    try:
                        _, _, win_cw, win_ch = cv2.getWindowImageRect(window_name)
                        if int(win_cw) > 64 and int(win_ch) > 64:
                            _ui_canvas_size = compute_ui_canvas_size(int(win_cw), int(win_ch))
                    except Exception:
                        pass
                cw_ui, ch_ui = _ui_canvas_size
                if _ui_canvas_buf is None or _ui_canvas_buf.shape[:2] != (ch_ui, cw_ui):
                    _ui_canvas_buf = np.empty((ch_ui, cw_ui, 3), dtype=np.uint8)
                # Use full native camera frame (e.g. 1280x800 PS4 Camera) when preview is larger than work_frame,
                # reusing a pre-allocated flip buffer to avoid 3 MB/frame GC pressure at 60 FPS
                if fw > prev_w and cw_ui > prev_w:
                    if _hd_flip_buf is None or _hd_flip_buf.shape != frame.shape:
                        _hd_flip_buf = np.empty_like(frame)
                    cv2.flip(frame, 1, dst=_hd_flip_buf)
                    preview_src_bgr = _hd_flip_buf
                else:
                    preview_src_bgr = display_frame
                ui_frame, video_rect, ui_players_px, ui_gesture_info = overlay.compose_video_on_canvas(
                    preview_src_bgr,
                    cw_ui,
                    ch_ui,
                    players_px=display_players_px,
                    src_size=(prev_w, prev_h),
                    gesture_info=gesture_info,
                    gesture_src_size=(prev_w, prev_h),
                    canvas_buf=_ui_canvas_buf,
                )
                vx, vy, vw, vh = video_rect

                # Render Player Silhouette Shadow & Contour ("sombrinha") directly at HD canvas resolution
                if is_tracked and display_mask is not None and vw > 0 and vh > 0:
                    overlay.draw_multi_player_silhouettes(ui_frame[vy : vy + vh, vx : vx + vw], display_mask)
                display_frame = ui_frame

                # Render Skeletons on top for each active player
                for s_idx, p_px in enumerate(ui_players_px):
                    if p_px:
                        raw_p_hd = (
                            display_players_hand_details[s_idx]
                            if s_idx < len(display_players_hand_details)
                            else None
                        )
                        ui_p_hd = overlay.project_hand_details_to_canvas(raw_p_hd, video_rect, (prev_w, prev_h))
                        display_frame = overlay.draw_skeleton(
                            display_frame,
                            p_px,
                            player_idx=s_idx,
                            show_badge=(max_players >= 2 and not overlay.pip_mode),
                            scoring_hand="right",
                            hand_speed=hand_speed if s_idx == 0 else 0.0,
                            hand_details=ui_p_hd,
                        )

                if not overlay.pip_mode:
                    primary_calib = primary_p.is_calibrated if primary_p else tracker.calibrator.is_calibrated
                    primary_tier = primary_p.calibration_tier if primary_p else tracker.calibrator.calibration_tier
                    emu_st = local_kinect_emulator.get_status() if local_kinect_emulator is not None else None
                    display_frame = overlay.draw_hud(
                        display_frame,
                        camera_info_str=mode_label,
                        is_tracked=is_tracked,
                        cam_fps=cam_fps,
                        track_fps=measured_track_fps,
                        is_calibrated=primary_calib,
                        calibration_tier=primary_tier,
                        max_players=max_players,
                        tracked_mask=multi_res.tracked_mask,
                        phone_portrait_warning=(mode == "phone_cam" and fh > fw),
                        kinect_emu_status=emu_st,
                    )

                    # Render modern gesture radial progress ring & success pulse
                    display_frame = overlay.draw_gesture_feedback(
                        display_frame,
                        ui_gesture_info,
                        max_players=max_players,
                    )

                    # Optional preview-only spatial debug overlay ([D] key)
                    if overlay.debug_overlay:
                        p0_slot = tracker.slots[0]
                        d_src = "STEREO" if (p0_slot.calibrator.stereo_baseline_z is not None) else "MONO-SCALE"
                        p0_px = ui_players_px[0] if ui_players_px else None
                        display_frame = overlay.draw_spatial_debug(
                            display_frame,
                            kinect_joints=kinect_joints,
                            body_cache_summary=p0_slot.body_cache.get_summary(),
                            depth_source=d_src,
                            stereo_lean_m=float(getattr(p0_slot.calibrator, "_stereo_lean_z_ema", 0.0)),
                            low_light_gamma=float(getattr(tracker, "_low_light_gamma", 1.0)),
                            pixel_joints=p0_px,
                            camera_pitch_deg=float(getattr(p0_slot.calibrator, "camera_pitch_deg", 0.0)),
                            video_rect=video_rect,
                        )

                cv2.imshow(window_name, display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q'), ord('Q')):  # ESC or Q
                print("[INFO] Exit requested by user.")
                break
            elif key in (ord('c'), ord('C')):
                tracker.recalibrate()
                print("[INFO] Height/skeleton & identity memory recalibration triggered!")
            elif key in (ord('h'), ord('H')):
                overlay.toggle_hud()
            elif key in (ord('d'), ord('D')):
                dbg_on = overlay.toggle_debug()
                print(f"[INFO] Spatial debug overlay toggled to: {dbg_on}")
            elif key in (ord('p'), ord('P')):
                pip_on = overlay.toggle_pip()
                apply_pip_window_state(window_name, pip_on, fw, fh, normal_win_size)
                if not pip_on:
                    _last_canvas_probe_ts = 0.0
                print(f"[INFO] Picture-in-Picture (PiP) mode toggled to: {pip_on}")
            elif key in (ord('o'), ord('O')):
                camera_orientation = (camera_orientation + 90) % 360
                camera.set_orientation(camera_orientation)
                print(f"[INFO] Camera orientation toggled to: {camera_orientation}°")

            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break

    except Exception as e:
        import traceback
        tb_str = traceback.format_exc()
        print(f"[ERROR] Exception in tracking loop: {e}\n{tb_str}")
        try:
            from sensor.session_logger import get_session_logger
            get_session_logger().log_event("ERROR", "TRACKING", f"Exception in tracking loop: {e}\n{tb_str}")
        except Exception:
            pass
    finally:
        if _prev_cv2_threads is not None:
            try:
                cv2.setNumThreads(_prev_cv2_threads)
            except Exception:
                pass
        set_realtime_process_qos(False)
        set_high_resolution_timer(False)
        try:
            from sensor.session_logger import get_session_logger
            dur = round(time.time() - t_start_session, 2)
            # Log & save rotating per-session body cache summary before discarding on session close
            for s_idx, slot in enumerate(tracker.slots[:max_players]):
                bc = getattr(slot, "body_cache", None)
                if bc is not None:
                    summ = bc.get_summary()
                    if summ.get("bones_cm"):
                        if s_idx == 0:
                            bc.save_session_snapshot(slot_index=s_idx)
                        get_session_logger().log_event(
                            "INFO",
                            "TRACKING",
                            f"SessionBodyCache P{s_idx + 1} (learned={summ.get('learning_pct', 0)}%): "
                            f"bones_cm={summ['bones_cm']}, comp_h={summ.get('composite_height_m')}m, "
                            f"room_z={summ['room_z_m']}m, floor_y={summ['floor_y_norm']}",
                        )
            gpu_snap = gpu_accel.get_telemetry_snapshot()
            get_session_logger().log_gpu_diagnostics(gpu_snap, event_label="Tracking Session GPU Summary")
            get_session_logger().stop_telemetry_tracking({
                "duration_s": dur,
                "total_frames": total_frames,
                "avg_fps": round(total_frames / max(1.0, dur), 1),
                "gpu_backend": gpu_snap.get("active_backend", "cpu_disabled"),
                "gpu_preproc_ema_ms": gpu_snap.get("preproc_ms_ema", 0.0),
                "infer_ema_ms": gpu_snap.get("infer_ms_ema", 0.0),
            })
        except Exception:
            pass
        # Persist fixed-room camera geometry (pitch + floor_y) when converged during a valid session
        if bool(config.get("room_memory_enabled", True)) and total_frames >= 60:
            try:
                p0_slot = tracker.slots[0] if getattr(tracker, "slots", None) else None
                if p0_slot is not None:
                    p0_cal = getattr(p0_slot, "calibrator", None)
                    p0_bc = getattr(p0_slot, "body_cache", None)
                    save_pitch = (
                        float(p0_cal.camera_pitch_deg)
                        if (p0_cal is not None and len(getattr(p0_cal, "_pitch_samples", ())) >= 20)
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
                    if save_pitch is not None or save_floor is not None:
                        from sensor.config_manager import ConfigManager
                        ConfigManager().update_room_calibration(
                            room_key,
                            pitch_deg=save_pitch,
                            floor_y_norm=save_floor,
                        )
            except Exception:
                pass
        if local_kinect_emulator is not None and started_emulator_locally:
            local_kinect_emulator.stop()
        bridge.write_empty()
        camera.release()
        tracker.close()
        _safe_destroy_window(window_name)
        print("[INFO] Tracking session ended.")
        if on_close_callback:
            on_close_callback()

    return True


def run_ds4_tracking_session(config, on_close_callback=None, stop_event=None):
    """
    Dedicated motion tracking loop for the Sony DualShock 4 controller over Bluetooth/USB.
    Streams 6-axis physical IMU (accelerometer + gyroscope) and button inputs directly into
    Just Dance PC via the in-memory PlayStation Move (ZCM2) HID emulator, syncs sphere RGB
    color & rumble back to the DualShock 4 Light Bar, and handles hotkeys ([Q] Quit, [R] Reconnect).
    """
    from sensor.ds4_controller import get_ds4_controller
    from sensor.kinect_emulator import get_kinect_emulator
    from sensor.psmove_shared_memory import get_psmove_bridge
    from sensor.tracking_overlay import TrackingOverlay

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
    from sensor.gpu_accelerator import get_gpu_accelerator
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
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_EXPANDED)
    cv2.resizeWindow(window_name, 720, 480)
    apply_window_icon(window_name)

    print(f"\n==========================================")
    print(f"  STARTING DUALSHOCK 4 -> PS MOVE (ZCM2) SESSION")
    print(f"  Hand: {hand.upper()} | Sensitivity: {sens:.2f}x | LightBar Sync: {ds4.sync_lightbar}")
    print(f"  Connected: {ds4.is_connected} | Polling: {ds4.state.sample_rate_hz:.0f} Hz | Battery: {ds4.state.battery_pct}%")
    print(f"==========================================\n")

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

            st = ds4.state
            ax, ay, az = st.accel_g
            tot_g = math.sqrt(ax * ax + ay * ay + az * az)

            emu_st = local_emulator.get_status()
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
                psmove_status = "Waiting for Game..."
                psmove_connected = False

            ds4_samples_count += 1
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
                    game_feedback="",
                )
            except Exception as e:
                try:
                    session_logger.log_throttled(
                        "telemetry_ds4_err", "WARN", "TELEMETRY", f"DS4 telemetry sample error: {e}"
                    )
                except Exception:
                    pass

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
        print(f"[ERROR] Exception in DualShock 4 tracking loop: {e}")
    finally:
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
