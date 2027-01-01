"""
Tracking Session Orchestrator for Legacy PSCam Sensor.

Coordinates camera stream lifecycle, Skalitz multi-core pose processing (1P-4P),
shared-memory IPC workers, and OpenCV preview loop. Dedicated subsystems live in:
  - `sensor.preview_window`: OpenCV/Win32 windowing, PiP topmost, icons, timer & QoS
  - `sensor.session_telemetry`: session diagnostics, phone IMU energy reference & room calibration
  - `sensor.controller_sessions`: DualShock 4 HID and Phone Controller PS Move ZCM2 loops
"""
from __future__ import annotations

import os
import time
from typing import Tuple

import cv2

from sensor.camera_manager import CameraManager, LatestFrameCamera
from sensor.config_manager import parse_preset
from sensor.controller_sessions import (
    _DS4AutoReconnect,
    run_ds4_tracking_session,
    run_phone_controller_session,
)
from sensor.gesture_win32 import (
    dispatch_enter_keystroke,
    is_legacy_2018_foreground,
    is_legacy_lab_running,
)
from sensor.kinect_shared_memory import get_kinect_bridge
from sensor.preview_window import (
    PreviewCanvasRendererMixin,
    _PROCESS_POWER_THROTTLING_STATE,
    _find_window_hwnd,
    _get_user32,
    _safe_destroy_window,
    apply_pip_window_state,
    apply_window_icon,
    fit_window_size,
    hook_problem_text,
    is_window_background,
    is_window_minimized,
    set_high_resolution_timer,
    set_realtime_process_qos,
)
from sensor.session_telemetry import (
    _ENERGY_CALIBRATION_LOCK,
    _ENERGY_CALIBRATION_STATUS,
    _build_telemetry_summary,
    _has_wizard_room_profile,
    _log_tuner_profile,
    _note_failure,
    _publish_energy_calibration,
    _room_calibration_values,
    _safe_log_throttled,
    _sync_energy_scale,
    attach_phone_reference,
    detach_phone_reference,
    get_energy_calibration_status,
    log_camera_session_start,
    log_camera_session_summary,
    save_room_calibration,
    take_last_failure,
)
from skalitz.logging_bridge import set_logger_sink
from skalitz.vision.gesture_detector import ArmRaiseGestureDetector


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


def relay_worker_count(logical_cores: int) -> int:
    """
    Relay workers for a 60 FPS session: 2. Speed comes from giving each MediaPipe call 2 CPU threads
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
    tracking_fps_cap = max(0.0, min(120.0, float(config.get("tracking_fps_cap", 30.0) or 0.0)))
    raw_bgra_cap = float(config.get("ipc_bgra_fps_cap", 30.0))
    bgra_fps_cap = 12.0 if low_end_mode else max(0.0, raw_bgra_cap)
    silhouette_hz = max(0.0, min(60.0, float(config.get("ipc_silhouette_hz", 30.0))))
    if silhouette_hz > 0.0 and bgra_fps_cap >= silhouette_hz:
        # The silhouette is already paced at or below the image cap: every paced frame carries the image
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


def run_tracking_session(config, on_close_callback=None, stop_event=None, prewarmed_camera=None, headless=False):
    """
    Starts the live tracking loop (supports 1P-4P camera tracking, DualShock 4, and Phone Controller).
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


class _CameraTrackingSession(PreviewCanvasRendererMixin):
    """
    One camera tracking session (PS4 Camera, webcam or phone camera), run entirely on the calling thread:
    the preview window and `configure_current_thread("preview")` are bound to it.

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

    def _warn(self, key: str, category: str, message: str, interval_s: float = 15.0) -> None:
        _safe_log_throttled(self.session_logger, key, "WARN", category, message, interval_s=interval_s)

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
        self.ended_without_image = False
        try:
            self._loop()
        except Exception as e:
            import traceback
            tb_str = traceback.format_exc()
            print(f"[ERROR] Exception in tracking loop: {e}\n{tb_str}")
            try:
                self.session_logger.log_event("ERROR", "TRACKING", f"Exception in tracking loop: {e}\n{tb_str}")
            except (OSError, RuntimeError, AttributeError):
                return True
        finally:
            self._teardown()
        return not self.ended_without_image

    # ------------------------------------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------------------------------------
    def _setup(self, prewarmed_camera) -> bool:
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

        self.max_players = players_for_camera_mode(mode, config)

    def _print_banner(self) -> None:
        mode = self.mode
        mode_title = (
            "PlayStation Camera"
            if mode == "pscam"
            else ("Phone Camera (Wi-Fi)" if mode == "phone_cam" else "Standard Webcam")
        )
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
        except Exception as exc:
            self.prev_cv2_threads = None
            self._warn("cv2_set_threads_err", "PIPELINE", f"OpenCV setNumThreads failed: {exc}")

    def _prepare_ps4_camera(self) -> None:
        if self.mode == "pscam":
            if self.ps4_backend_mode == "pscam4win":
                if CameraManager.is_legacy_pscam4win_installed() and not CameraManager.is_legacy_pscam4win_running():
                    CameraManager.launch_pscam_tray()
            else:
                CameraManager.initialize_ps4_camera()

    def _open_bridge_and_emulator(self) -> None:
        config = self.config
        bridge = self.bridge = get_kinect_bridge()
        self._bridge_owned = True
        bridge.set_pose_pacing(bool(config.get("body_output_pacing", True)))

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
            except Exception as exc:
                self._warn("prewarm_release_err", "CAMERA", f"Failed to release incompatible prewarmed camera: {exc}")
        try:
            self.camera = LatestFrameCamera(**self._camera_kwargs())
            self._camera_owned = True
        except Exception as e:
            _note_failure("CAMERA", "Failed to start camera", e)
            self._cleanup_early()
            return False
        return True

    def _create_tracker(self) -> bool:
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
            if mode == "pscam" and getattr(tracker, "stereo_mode", "disabled") == "disabled":
                tracker.stereo_mode = "sparse_metric"
        except Exception as e:
            _note_failure("TRACKING", "Failed to start the pose tracker", e)
            self._cleanup_early(self.camera)
            return False
        return True

    def _init_overlay_and_gesture(self) -> None:
        config = self.config
        self.overlay = self._overlay_factory(show_hud=self.show_hud)

        try:
            from sensor.psmove_shared_memory import get_psmove_bridge
            get_psmove_bridge().write_inactive()
        except Exception as exc:
            self._warn("psmove_inactive_err", "IPC", f"Failed to mark PS Move channel inactive: {exc}")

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

        try:
            from skalitz.kinematics.body_cache import SessionBodyCache
            SessionBodyCache.clear_session_snapshot()
        except Exception as exc:
            self._warn("body_cache_clear_err", "TRACKING", f"Failed to clear previous SessionBodyCache snapshot: {exc}")

    def _log_session_start(self) -> None:
        if log_camera_session_start(
            session_logger=self.session_logger,
            config=self.config,
            session_cfg=self.session_cfg,
            room_key=self.room_key,
            mode=self.mode,
            w=self.w,
            h=self.h,
            target_fps=self.target_fps,
            max_players=self.max_players,
            pose_model=self.pose_model,
            active_cv2_threads=self.active_cv2_threads,
            camera=self.camera,
        ):
            self._telemetry_owned = True

    def _attach_phone_reference(self) -> None:
        srv, cal, started = attach_phone_reference(self.session_logger)
        self.phone_ref_srv = srv
        self.energy_cal = cal
        if started:
            self._telemetry_owned = True

    def _configure_scheduler_and_relay(self) -> None:
        tracker = self.tracker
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
        except Exception as exc:
            self._warn("scheduler_log_err", "SCHEDULER", f"Failed to log CPU scheduler topology: {exc}")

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
            except Exception as exc:
                self._warn("gpu_aux_log_err", "GPU-AUX", f"Failed to log GPU assist startup: {exc}")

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
        except Exception as exc:
            self._warn("fps_cap_log_err", "PIPELINE", f"Failed to log tracking FPS cap: {exc}")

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
        if self.stop_event is not None and self.stop_event.is_set():
            return True
        if self.pose_worker.last_error is not None:
            raise self.pose_worker.last_error
        self.applied_energy_scale = _sync_energy_scale(self.config, self.tracker, self.applied_energy_scale)
        if self.energy_cal is not None:
            _publish_energy_calibration(self.energy_cal, self.applied_energy_scale, self.session_logger)
        return self._phone_link_expired() or self._camera_sent_no_image()

    def _camera_sent_no_image(self) -> bool:
        """Ends the session, with the reason in the error window, when the webcam opened but never sent an image."""
        overdue = getattr(self.camera, "first_frame_overdue", None)
        if overdue is None or overdue() is not True:
            return False
        self.ended_without_image = True
        _note_failure("CAMERA", "Tracking stopped", RuntimeError(self.camera.no_image_message()))
        return True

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
        self.pose_worker.set_preview_visibility(False, False)
        if self.stop_event is not None:
            self.stop_event.wait(0.05)
        else:
            time.sleep(0.05)

    def _update_preview_visibility(self):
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
        key = cv2.waitKey(1) & 0xFF
        if self._handle_preview_hotkey(key, cur_fw, cur_fh):
            return True
        return cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1

    def _handle_preview_hotkey(self, key_code: int, cur_fw: int, cur_fh: int) -> bool:
        overlay = self.overlay
        if key_code in (27, ord("q"), ord("Q")):
            print("[INFO] Exit requested by user.")
            return True
        elif key_code in (ord("c"), ord("C")):
            self.pose_worker.request_recalibrate()
            print("[INFO] Height/skeleton & identity memory recalibration triggered!")
        elif key_code in (ord("h"), ord("H")):
            overlay.toggle_hud()
        elif key_code in (ord("d"), ord("D")):
            dbg_on = overlay.toggle_debug()
            print(f"[INFO] Spatial debug overlay toggled to: {dbg_on}")
        elif key_code in (ord("p"), ord("P")):
            pip_on = overlay.toggle_pip()
            apply_pip_window_state(self.window_name, pip_on, cur_fw, cur_fh, self.normal_win_size)
            if not pip_on:
                self.last_canvas_probe_ts = 0.0
            print(f"[INFO] Picture-in-Picture (PiP) mode toggled to: {pip_on}")
        elif key_code in (ord("o"), ord("O")):
            self.camera_orientation = (self.camera_orientation + 90) % 360
            self.camera.set_orientation(self.camera_orientation)
            self.tracker.cfg["camera_orientation"] = self.camera_orientation
            self.pose_worker.request_recalibrate()
            print(f"[INFO] Camera orientation toggled to: {self.camera_orientation}°")
        return False

    # ------------------------------------------------------------------------------------------------
    # Teardown
    # ------------------------------------------------------------------------------------------------
    def _teardown(self) -> None:
        self._detach_phone_reference()
        self._stop_workers()
        self._restore_process_tuning()
        try:
            self._log_session_summary()
        except Exception as exc:
            self._warn("session_summary_err", "TELEMETRY", f"Session summary logging failed: {exc}")
        self._release_once("_telemetry_owned", "telemetry", lambda: self.session_logger.stop_telemetry_tracking())
        self._save_room_calibration()
        self._release_resources()

    def _abort_setup(self) -> None:
        self._detach_phone_reference()
        self._stop_workers()
        self._restore_process_tuning()
        self._release_once("_telemetry_owned", "telemetry", lambda: self.session_logger.stop_telemetry_tracking())
        self._release_session_objects()
        self._release_once("_window_owned", "preview window", lambda: _safe_destroy_window(self.window_name, cv2_mod=cv2))
        try:
            self._notify_closed()
        except Exception as e:
            print(f"[WARN] Tracking session cleanup (on_close_callback) failed: {e}")

    def _release_once(self, flag: str, label: str, action) -> None:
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
            except Exception as exc:
                self._warn("cv2_restore_threads_err", "PIPELINE", f"Failed to restore OpenCV thread count: {exc}")

    def _stop_local_emulator(self) -> None:
        if self.local_kinect_emulator is not None:
            self._release_once("started_emulator_locally", "kinect emulator", self.local_kinect_emulator.stop)

    def _notify_closed(self) -> None:
        if self._close_pending:
            self._close_pending = False
            self.on_close_callback()

    def _detach_phone_reference(self) -> None:
        detach_phone_reference(self.phone_ref_srv, self.pose_worker, self.session_logger)
        self.phone_ref_srv = None

    def _stop_workers(self) -> None:
        for name, worker, timeout in (
            ("pose_worker", self.pose_worker, 2.0),
            ("image_worker", self.image_worker, 1.5),
            ("gpu_aux_worker", self.gpu_aux_worker, 1.5),
        ):
            if worker is not None:
                try:
                    worker.stop(timeout=timeout)
                except Exception as exc:
                    self._warn(f"{name}_stop_err", "PIPELINE", f"Worker '{name}' raised during stop(): {exc}")
        self.total_frames = int(getattr(self.pose_worker, "total_frames", 0))

    def _restore_process_tuning(self) -> None:
        self._restore_cv2_threads()
        self._release_once("_scheduler_owned", "thread scheduler", lambda: self.cpu_scheduler.restore_current_thread())
        self._release_once("_qos_on", "process QoS", lambda: set_realtime_process_qos(False))
        self._release_once("_timer_on", "high-resolution timer", lambda: set_high_resolution_timer(False))

    def _mark_telemetry_stopped(self) -> None:
        self._telemetry_owned = False

    def _log_session_summary(self) -> None:
        log_camera_session_summary(
            session_logger=self.session_logger,
            tracker=self.tracker,
            max_players=self.max_players,
            t_start_session=self.t_start_session,
            total_frames=self.total_frames,
            preview_frames=self.preview_frames,
            active_cv2_threads=self.active_cv2_threads,
            image_worker=self.image_worker,
            gpu_aux_worker=self.gpu_aux_worker,
            pose_worker=self.pose_worker,
            camera=self.camera,
            gpu_accel=self.gpu_accel,
            on_before_telemetry_stop=self._mark_telemetry_stopped,
        )

    def _save_room_calibration(self) -> None:
        save_room_calibration(
            self.config,
            self.room_key,
            self.total_frames,
            self.tracker,
            session_logger=self.session_logger,
        )

    def _release_session_objects(self) -> None:
        self._stop_local_emulator()
        self._release_once("_bridge_owned", "bridge", lambda: self.bridge.write_empty())
        self._release_once("_camera_owned", "camera", lambda: self.camera.release())
        self._release_once("_tracker_owned", "tracker", lambda: self.tracker.close())

    def _release_resources(self) -> None:
        self._release_session_objects()
        self._window_owned = False
        _safe_destroy_window(self.window_name, cv2_mod=cv2)
        print("[INFO] Tracking session ended.")
        self._notify_closed()


__all__ = [
    "_DS4AutoReconnect",
    "_ENERGY_CALIBRATION_LOCK",
    "_ENERGY_CALIBRATION_STATUS",
    "_PROCESS_POWER_THROTTLING_STATE",
    "_build_telemetry_summary",
    "_compute_ipc_caps",
    "_extract_joint_conf",
    "_extract_joint_xyz",
    "_find_window_hwnd",
    "_get_user32",
    "_has_wizard_room_profile",
    "_log_tuner_profile",
    "_note_failure",
    "_preset_for_mode",
    "_publish_energy_calibration",
    "_resolve_camera_index",
    "_room_calibration_values",
    "_safe_destroy_window",
    "_should_enable_1p_relay",
    "_sync_energy_scale",
    "apply_pip_window_state",
    "apply_window_icon",
    "fit_window_size",
    "get_energy_calibration_status",
    "hook_problem_text",
    "is_window_background",
    "is_window_minimized",
    "relay_worker_count",
    "run_ds4_tracking_session",
    "run_phone_controller_session",
    "run_tracking_session",
    "set_high_resolution_timer",
    "set_realtime_process_qos",
    "take_last_failure",
]
