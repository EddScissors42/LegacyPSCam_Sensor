"""
Zero-Latency Threaded Camera Capture for Legacy PSCam Sensor.
Supports Phone Camera (Wi-Fi WebApp), PlayStation 4 Camera (Native WinUSB Backend),
legacy FrameBus IPC fallback, and standard DirectShow UVC webcams.
Always delivers pristine, un-mirrored frames to the pose tracker.
"""
from __future__ import annotations

from collections import deque
import os
import sys
import threading
import time
from typing import Optional
import cv2

from .camera_devices_win32 import (
    CameraDevice,
    camera_privacy_block,
    device_key,
    find_camera_index,
    list_backend_cameras,
)
from .camera_win32 import get_windows_camera_devices_win32, get_windows_camera_names_win32
from .framebus_reader import FrameBusReader
from .ps4_backend import (
    PS4CameraBackend,
    DEFAULT_EYE,
    EYE_LEFT,
    EYE_RIGHT,
)

# Global lock to serialize DirectShow / Camera hardware access across warmup and tracking threads
_CAMERA_HW_LOCK = threading.RLock()


def open_non_windows_capture(index: int):
    """
    Opens camera `index` outside Windows. Returns (cv2.VideoCapture, backend name).

    macOS uses AVFoundation only. OpenCV's fallback (no backend given) picks FFmpeg there, and FFmpeg's
    camera open crashes the whole process when AVFoundation was refused (no camera permission).
    A refused camera simply comes back closed.
    """
    if sys.platform == "darwin":
        if hasattr(cv2, "CAP_AVFOUNDATION"):
            return cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION), "AVFOUNDATION"
        return cv2.VideoCapture(), "AVFOUNDATION"
    return cv2.VideoCapture(index), "AUTO"


class TimestampPLL:
    """
    2nd-order Phase-Locked Loop (Extra #1 — Zero-Jitter Velocity) that filters
    Windows USB/scheduler arrival jitter (~4 ms -> < 0.3 ms) while preserving
    exact integer frame drops (`k * T_period`) and strict monotonicity.
    """

    def __init__(
        self,
        nominal_fps: float = 60.0,
        alpha_phase: float = 0.08,
        beta_freq: float = 0.002,
    ) -> None:
        self.t_nom = 1.0 / max(10.0, min(240.0, float(nominal_fps)))
        self.t_period = self.t_nom
        self.alpha_phase = float(alpha_phase)
        self.beta_freq = float(beta_freq)
        self._t_est: Optional[float] = None
        self._raw_last: Optional[float] = None
        self._steps: deque = deque(maxlen=15)

    def reset(self, nominal_fps: Optional[float] = None) -> None:
        if nominal_fps is not None and float(nominal_fps) > 5.0:
            self.t_nom = 1.0 / max(10.0, min(240.0, float(nominal_fps)))
        self.t_period = self.t_nom
        self._t_est = None
        self._raw_last = None
        self._steps.clear()

    def _follow_real_rate(self, raw_t: float) -> None:
        """
        A webcam that promises 30 FPS and delivers 20 to 25 in low light: the usual step is then no multiple of the
        nominal one, and forcing it onto that grid gave steps of 33 and 67 ms. The usual step becomes the nominal one.
        """
        if self._raw_last is not None and 0.0 < raw_t - self._raw_last < 0.25:
            self._steps.append(raw_t - self._raw_last)
        self._raw_last = raw_t
        if len(self._steps) < self._steps.maxlen:
            return
        # Total time over whole steps: the jitter of each arrival cancels out, and a dropped frame counts as two steps
        usual = sorted(self._steps)[len(self._steps) // 2]
        step = sum(self._steps) / sum(max(1, round(s / usual)) for s in self._steps)
        k = max(1, round(step / self.t_nom))
        if abs(step / (k * self.t_nom) - 1.0) > 0.045:
            self.t_nom = self.t_period = max(1.0 / 240.0, min(0.1, step))
            self._steps.clear()

    def update(self, raw_ts: float) -> float:
        raw_t = float(raw_ts)
        self._follow_real_rate(raw_t)
        if self._t_est is None:
            self._t_est = raw_t
            return raw_t
        dt_raw = raw_t - self._t_est
        if dt_raw <= 0.0 or dt_raw > 4.0 * self.t_nom:
            self._t_est = max(raw_t, self._t_est + 1e-4)
            self.t_period = self.t_nom
            return self._t_est
        k = max(1, int(round(dt_raw / self.t_period)))
        t_pred = self._t_est + k * self.t_period
        err = raw_t - t_pred
        if abs(err) > 2.5 * self.t_nom:
            self._t_est = max(raw_t, self._t_est + 1e-4)
            return self._t_est
        t_new = max(self._t_est + 1e-4, t_pred + self.alpha_phase * err)
        self.t_period = max(
            self.t_nom * 0.95,
            min(self.t_nom * 1.05, self.t_period + self.beta_freq * (err / float(k))),
        )
        self._t_est = t_new
        return t_new


class LatestFrameCamera:
    """
    Zero-latency threaded camera grabber.
    Continually reads from Native PS4CameraBackend (for PlayStation 4 Camera) or OpenCV VideoCapture
    on a background thread so the internal frame queue never buffers stale frames.
    Handles black-frame recovery, eye selection (Right Eye default), and orientation rotation.
    Always delivers pristine, un-mirrored frames to the pose tracker.
    """

    def __init__(
        self,
        camera_index,
        target_w=640,
        target_h=480,
        target_fps=30,
        mirror=True,
        is_pscam=False,
        orientation=0,
        ps4_eye=DEFAULT_EYE,
        ps4_backend_mode="native",
        is_phone_cam=False,
        phone_cam_server=None,
        is_prewarming: bool = False,
        anti_motion_blur: bool = False,
        shutter_exposure_ev: int = -7,
    ):
        self.camera_index = camera_index
        self.target_w = target_w
        self.target_h = target_h
        self.target_fps = target_fps
        self.mirror = mirror
        self.is_pscam = is_pscam
        self.is_phone_cam = bool(is_phone_cam)
        self.phone_cam_server = phone_cam_server
        self.orientation = int(orientation)
        self.ps4_eye = str(ps4_eye or DEFAULT_EYE).strip().lower()
        self.ps4_backend_mode = str(ps4_backend_mode or "native").strip().lower()
        self.is_prewarming = bool(is_prewarming)
        self.anti_motion_blur = bool(anti_motion_blur)
        self.shutter_exposure_ev = max(-11, min(-2, int(shutter_exposure_ev)))
        self._exposure_locked = False      # True while this instance holds the webcam in manual exposure
        self._exp_ev = self.shutter_exposure_ev
        self._exp_tuning = False
        self._exp_samples: list[tuple[float, float]] = []
        self._exp_skip = 0
        self._exp_first_ev = self._exp_ev
        self._exp_first_luma: Optional[float] = None
        self._exp_mon_samples: list[float] = []
        self._exp_mon_last_sample_ts: float = 0.0
        self._exp_mon_cooldown_until: float = 0.0
        self._ts_pll = TimestampPLL(nominal_fps=float(target_fps or 30))

        self.cap = None
        self.ps4_backend = None
        self.fb_reader = None
        self.running = False
        self.thread = None
        self.lock = threading.Lock()
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._new_frame_event = threading.Event()

        self.latest_frame = None
        self.latest_secondary_mono = None
        self.last_read_secondary_mono = None
        self.latest_ret = False
        self.latest_capture_ts = None
        self.last_read_capture_ts = None
        self.latest_hardware_pts = 0
        # OV580 Hardware PTS Cadence Lock (auto-calibrated 32-bit UVC clock -> jitter-free capture_ts)
        self._pts_prev_raw: Optional[int] = None
        self._pts_ticks_per_sec: Optional[float] = None
        self._pts_locked_ts: Optional[float] = None
        self._pts_cal_samples: list[tuple[int, float]] = []
        self._pts_anchor_host: Optional[float] = None
        self._pts_ticks_since_anchor = 0
        self._external_wake = False
        self.frame_seq = 0
        self.last_consumed_seq = 0
        self.actual_w = target_w
        self.actual_h = target_h
        self.actual_fps = target_fps
        self._webcam_backend_name = ""
        self._webcam_fourcc = ""
        self._open_ts = time.perf_counter()
        self._last_good_frame_ts = self._open_ts
        self._consecutive_read_failures = 0
        self._slow_dshow_streak = 0
        self._last_slow_ae_kick_ts = 0.0
        self._slow_ae_kicks = 0
        self._stall_recovery_count = 0
        self._last_recovery_ts = 0.0
        self._tried_dshow_fallback = False
        self._device: Optional[CameraDevice] = None  # the webcam `camera_index` meant when it was first opened
        self._device_known = False
        self._other_device_keys: frozenset[str] = frozenset()
        self._open_report = ""                       # what each video backend answered in the last open
        self._live_since = self._open_ts
        self._first_frame_wait_from = self._open_ts
        self._first_fallback_running = False

        self.fps_counter = 0
        self.fps_last_time = time.time()
        self.measured_fps = float(target_fps)

        self._open_and_negotiate()
        self._live_since = time.perf_counter()  # a slow driver can take many seconds just to open

    def _start_capture_thread(self):
        self.running = True
        self.thread = threading.Thread(
            target=self._capture_loop, daemon=True, name="CameraCaptureThread"
        )
        self.thread.start()

    def _open_phone_camera(self) -> bool:
        """Opens the Wi-Fi Smartphone WebApp camera backend."""
        from sensor.phone_camera import get_phone_camera_server

        srv = self.phone_cam_server or get_phone_camera_server()
        if not srv.running:
            srv.start()
        srv.configure_stream(
            width=self.target_w,
            height=self.target_h,
            fps=self.target_fps,
            streaming_active=True,
        )
        self.phone_cam_server = srv
        self.actual_w = srv.actual_w or self.target_w
        self.actual_h = srv.actual_h or self.target_h
        self.actual_fps = float(self.target_fps)
        print(
            f"[CAMERA] Phone Camera [Wi-Fi WebApp] inicializada: "
            f"{self.actual_w}x{self.actual_h}@{self.actual_fps:.0f}fps"
        )
        self._start_capture_thread()
        return True

    def _open_ps4_native(self) -> bool:
        """Opens the Native WinUSB user-space backend for PlayStation 4 Camera."""
        backend = PS4CameraBackend(
            target_w=self.target_w,
            target_h=self.target_h,
            target_fps=self.target_fps,
            eye=self.ps4_eye,
            auto_reconnect=True,
            anti_motion_blur=True,
        )
        if backend.start():
            self.ps4_backend = backend
            self.actual_w = backend.actual_width
            self.actual_h = backend.actual_height
            self.actual_fps = float(backend.actual_fps)
            print(
                f"[CAMERA] PlayStation 4 Camera [Native WinUSB] inicializada: "
                f"{self.actual_w}x{self.actual_h}@{self.actual_fps:.0f}fps (Olho: {self.ps4_eye})"
            )
            self._start_capture_thread()
            return True
        print("[CAMERA] Native WinUSB PS4 backend unavailable; attempting fallback...")
        return False

    @staticmethod
    def _decode_fourcc(fourcc_val) -> str:
        """Decodes OpenCV CAP_PROP_FOURCC numeric code into a readable 4-char string (e.g. 'MJPG')."""
        try:
            code = int(fourcc_val)
            if code <= 0:
                return "UNKNOWN"
            chars = "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4))
            if all(32 <= ord(ch) <= 126 for ch in chars):
                return chars.strip() or "UNKNOWN"
        except Exception:
            pass
        return "UNKNOWN"

    @staticmethod
    def _log_camera_event(level: str, message: str) -> None:
        try:
            from .session_logger import get_session_logger
            get_session_logger().log_event(level, "CAMERA", message)
        except Exception:
            pass

    def _identify_device(self) -> None:
        """
        Remembers which webcam `camera_index` (a position in the app's own list) means. Done once: after a webcam
        is unplugged the same position is another camera.
        """
        if self._device_known:
            return
        self._device_known = True
        devices = get_windows_camera_devices_win32() or []
        if 0 <= int(self.camera_index) < len(devices):
            name, instance_id = devices[int(self.camera_index)]
            self._device = CameraDevice(name, device_key(instance_id))
            self._other_device_keys = frozenset(
                device_key(other_id) for i, (_n, other_id) in enumerate(devices) if other_id and i != int(self.camera_index)
            )

    def _camera_label(self) -> str:
        return f'"{self._device.name}"' if self._device is not None else f"camera {self.camera_index}"

    def _backend_index(self, backend: str) -> Optional[int]:
        """Position of this webcam in the backend's own list; None when the backend does not have it."""
        listed = list_backend_cameras(backend) if self._device is not None else None
        if self._device is None or listed is None:
            return int(self.camera_index)
        return find_camera_index(self._device, listed, self._other_device_keys)

    def _try_webcam_backends(self, prefer_dshow: bool):
        """Opens the webcam with the first backend that accepts it. Returns (capture or None, backend name, index)."""
        self._identify_device()
        os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
        backends = [("MSMF", cv2.CAP_MSMF), ("DSHOW", cv2.CAP_DSHOW)]
        if prefer_dshow:
            backends.reverse()  # Media Foundation stays as the last resort for a camera DirectShow does not have
        if self._device is None:
            # Only for a camera we cannot name: this tries the same number again in every backend's own list
            backends.append(("AUTO", cv2.CAP_ANY))
        report = []
        for backend, api in backends:
            index = self._backend_index(backend) if backend != "AUTO" else int(self.camera_index)
            if index is None:
                report.append(f"{backend}: not listed")
                continue
            started = time.perf_counter()
            cap = cv2.VideoCapture(index, api)
            took_ms = 1000.0 * (time.perf_counter() - started)
            if cap.isOpened():
                report.append(f"{backend} #{index}: opened in {took_ms:.0f} ms")
                self._open_report = "; ".join(report)
                return cap, backend, index
            try:
                cap.release()
            except Exception:
                pass
            report.append(f"{backend} #{index}: refused after {took_ms:.0f} ms")
        self._open_report = "; ".join(report)
        return None, "", None

    @staticmethod
    def _privacy_hint() -> str:
        switch = camera_privacy_block()
        if not switch:
            return ""
        return f' Windows is blocking it: turn on "{switch}" in Settings > Privacy & security > Camera.'

    def _open_failure_message(self) -> str:
        """Why the webcam did not open, for the error window; the log also gets each backend's answer."""
        hint = self._privacy_hint()
        phase = " during warm-up" if self.is_prewarming else ""
        self._log_camera_event(
            "ERROR",
            f"Camera {self.camera_index} ({self._camera_label()}) did not open{phase}: "
            f"{self._open_report or 'no answer'}.{hint or ' No Windows camera privacy switch is off.'}",
        )
        return f"Could not open {self._camera_label()}.{hint}"

    def first_frame_overdue(self) -> bool:
        """
        True when a live webcam opened but has not sent a single image. Media Foundation gets the whole
        FIRST_FRAME_MAX_S: it alone can hold the first read for 10 s, and DirectShow has to be tried after it.
        """
        if self.frame_seq > 0 or self.is_pscam or self.is_phone_cam or self.is_prewarming:
            return False
        now = time.perf_counter()
        if now - self._live_since >= self.FIRST_FRAME_MAX_S:
            return True
        if self._first_fallback_running or self._webcam_backend_name == "MSMF":
            return False
        return now - self._first_frame_wait_from >= self.FIRST_FRAME_TIMEOUT_S

    def no_image_message(self) -> str:
        return f"{self._camera_label()} opened but sent no image.{self._privacy_hint()}"

    def _open_webcam_capture(self, prefer_dshow: bool = False) -> bool:
        """
        Opens and negotiates OpenCV VideoCapture for standard USB webcams or legacy DirectShow PS4 Camera.
        Returns True if VideoCapture opened successfully.
        """
        backend_name = "AUTO"
        cap = None
        opened_index: Optional[int] = self.camera_index
        with _CAMERA_HW_LOCK:
            if not self.is_pscam and os.name == "nt":
                cap, backend_name, opened_index = self._try_webcam_backends(prefer_dshow)
            elif os.name == "nt":
                cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
                backend_name = "DSHOW"
                if not cap.isOpened():
                    try:
                        cap.release()
                    except Exception:
                        pass
                    cap = cv2.VideoCapture(self.camera_index)
                    backend_name = "AUTO"
            else:
                # macOS: AVFoundation only (asks for camera permission on first use); others: OpenCV default
                cap, backend_name = open_non_windows_capture(self.camera_index)

            if cap is None or not cap.isOpened():
                self.cap = cap
                return False

            # Set backend name BEFORE exposure negotiation so _auto_exposure_value()
            # selects the right backend convention (MSMF = 1.0, DSHOW = 0.75) even on MSMF->DSHOW fallback.
            self._webcam_backend_name = backend_name

            # For standard USB webcams, request MJPG BEFORE resolution/FPS at >= 30 FPS
            # so MSMF/DirectShow unlocks real 30/60 FPS instead of falling back to 15 FPS YUY2.
            # PlayStation 4 Camera (is_pscam=True) MUST ALWAYS preserve native YUY2/NV12.
            if not self.is_pscam and self.target_fps >= 30:
                try:
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                except Exception:
                    pass

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_h)
            cap.set(cv2.CAP_PROP_FPS, self.target_fps)

            # Some DirectShow UVC drivers ignore FOURCC before WIDTH/HEIGHT and drop to YUY2;
            # retry MJPG once after resolution negotiation if DSHOW fell back to uncompressed video.
            if (
                not self.is_pscam
                and backend_name == "DSHOW"
                and self.target_fps >= 30
                and self._decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC)) != "MJPG"
            ):
                try:
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    cap.set(cv2.CAP_PROP_FPS, self.target_fps)
                except Exception:
                    pass

            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass

            # Exposure of standard UVC webcams is always set explicitly. Left alone, many drivers keep an
            # auto mode that lengthens exposure and drops to 1-6 FPS. Anti-Motion-Blur locks a fast shutter
            # (sharp hand swings) and then opens it step by step if the image is too dark (see _tune_exposure).
            if not self.is_pscam:
                try:
                    if self.anti_motion_blur:
                        self._set_manual_exposure(cap, self._exp_ev)
                        self._exp_tuning = True
                        self._exp_samples.clear()
                        self._exp_skip = self.EXPOSURE_SETTLE_FRAMES
                    else:
                        self._set_auto_exposure(cap, backend_name=backend_name)
                except Exception:
                    pass

            self.cap = cap
            self.actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or self.target_w
            self.actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or self.target_h
            prop_fps = cap.get(cv2.CAP_PROP_FPS)
            self.actual_fps = prop_fps if prop_fps and prop_fps > 0 else self.target_fps
            self._ts_pll.reset(nominal_fps=float(self.actual_fps))
            self._webcam_fourcc = self._decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC))
            now_mono = time.perf_counter()
            self._open_ts = now_mono
            self._first_frame_wait_from = now_mono
            self._last_good_frame_ts = now_mono
            self._consecutive_read_failures = 0
            self._slow_dshow_streak = 0

        msg = (
            f"Aberta câmera {self.camera_index} ({self._camera_label()}) "
            f"[{self._webcam_backend_name} #{opened_index}/{self._webcam_fourcc}]: "
            f"Solicitado {self.target_w}x{self.target_h}@{self.target_fps}fps | "
            f"Obtido: {self.actual_w}x{self.actual_h}@{self.actual_fps:.1f}fps"
        )
        print(f"[CAMERA] {msg}")
        self._log_camera_event("INFO", msg)
        return True

    FIRST_FRAME_TIMEOUT_S = 8.0    # a webcam with no image this long after DirectShow opened it has failed
    FIRST_FRAME_MAX_S = 30.0       # the same, counting every backend and retry

    # Anti-Motion-Blur exposure tuning
    EXPOSURE_SETTLE_FRAMES = 6     # frames ignored after each change, while the sensor settles
    EXPOSURE_WINDOW_FRAMES = 12    # frames averaged per decision
    EXPOSURE_MIN_LUMA = 55.0       # mean brightness (0-255) a usable image needs
    EXPOSURE_MAX_EV = -2
    EXPOSURE_MIN_FPS_RATIO = 0.85  # a longer shutter may not cost more than this share of the frame rate
    EXPOSURE_MONITOR_INTERVAL_S = 0.5
    EXPOSURE_MONITOR_WINDOW = 6    # ~3s sustained lighting change before mid-session re-adjustment
    EXPOSURE_REOPEN_LUMA = 44.0    # below this for ~3s -> re-open shutter 1 step / auto fallback
    EXPOSURE_TIGHTEN_LUMA = 148.0  # above this for ~3s -> tighten shutter 1 step closer to fast target
    EXPOSURE_COOLDOWN_S = 10.0     # minimum quiet window between mid-session exposure changes

    def _auto_exposure_value(self, backend_name: Optional[str] = None) -> float:
        # Media Foundation treats any non-zero value as "auto" (1.0); DirectShow expects 0.75
        effective_backend = backend_name if backend_name is not None else self._webcam_backend_name
        return 1.0 if effective_backend == "MSMF" else 0.75

    def _set_auto_exposure(self, cap, backend_name: Optional[str] = None) -> None:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, self._auto_exposure_value(backend_name))
        self._exposure_locked = False

    def _set_manual_exposure(self, cap, ev: int) -> None:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        cap.set(cv2.CAP_PROP_EXPOSURE, float(ev))
        self._exposure_locked = True

    def _tune_exposure(self, frame, cap_ts: float) -> None:
        """
        Opens the Anti-Motion-Blur shutter one step at a time while the image is too dark for tracking, as
        long as the frame rate holds; falls back to auto exposure if even the longest allowed shutter is dark.
        The exposure scale differs between webcam drivers, so the image itself is the measurement.
        """
        if self._exp_skip > 0:
            self._exp_skip -= 1
            return
        self._exp_samples.append((cap_ts, float(frame[::16, ::16].mean())))
        if len(self._exp_samples) < self.EXPOSURE_WINDOW_FRAMES:
            return
        span = self._exp_samples[-1][0] - self._exp_samples[0][0]
        fps = (len(self._exp_samples) - 1) / span if span > 1e-6 else float(self.target_fps)
        luma = sum(s[1] for s in self._exp_samples) / len(self._exp_samples)
        self._exp_samples.clear()
        if self._exp_first_luma is None:
            self._exp_first_luma = luma
        slow = fps < self.EXPOSURE_MIN_FPS_RATIO * float(self.target_fps or 30)
        result = None
        with _CAMERA_HW_LOCK:
            if self.cap is None:
                return
            if slow and self._exp_ev > self._exp_first_ev:
                self._exp_ev -= 1
                self._set_manual_exposure(self.cap, self._exp_ev)
                result = f"using {self._exp_ev}: a longer shutter lowered the frame rate to {fps:.0f} FPS"
            elif luma >= self.EXPOSURE_MIN_LUMA:
                if self._exp_ev != self._exp_first_ev:
                    result = f"using {self._exp_ev} (brightness {luma:.0f})"
                else:
                    self._exp_tuning = False
                    return
            elif self._exp_ev < self.EXPOSURE_MAX_EV and not slow:
                self._exp_ev += 1
                self._set_manual_exposure(self.cap, self._exp_ev)
                self._exp_skip = self.EXPOSURE_SETTLE_FRAMES
                return
            else:
                self._set_auto_exposure(self.cap)
                result = "too dark for a fast shutter in this light, using auto exposure"
        self._exp_tuning = False
        self._exp_mon_samples.clear()
        self._exp_mon_cooldown_until = cap_ts + self.EXPOSURE_COOLDOWN_S
        self._log_camera_event(
            "INFO",
            f"Anti-Motion-Blur: shutter {self._exp_first_ev} too dark (brightness {self._exp_first_luma:.0f}); {result}.",
        )

    def _monitor_exposure(self, frame, cap_ts: float) -> None:
        """
        Lightweight continuous brightness monitor active after initial shutter tuning converges.
        Reacts only to sustained (~3 s) room lighting changes (e.g. room lights turned on/off)
        with strong hysteresis and a 10 s cooldown so brief TV flashes never cause shutter hunting.
        """
        if cap_ts < self._exp_mon_cooldown_until:
            return
        if self._exp_mon_last_sample_ts > 0.0 and (cap_ts - self._exp_mon_last_sample_ts) < self.EXPOSURE_MONITOR_INTERVAL_S:
            return
        self._exp_mon_last_sample_ts = cap_ts
        self._exp_mon_samples.append(float(frame[::32, ::32].mean()))
        if len(self._exp_mon_samples) < self.EXPOSURE_MONITOR_WINDOW:
            return

        mean_luma = sum(self._exp_mon_samples) / len(self._exp_mon_samples)
        self._exp_mon_samples.clear()

        if mean_luma < self.EXPOSURE_REOPEN_LUMA:
            if self._exposure_locked and self._exp_ev < self.EXPOSURE_MAX_EV:
                self._exp_first_ev = self._exp_ev
                self._exp_first_luma = mean_luma
                self._exp_samples.clear()
                self._exp_skip = 0
                self._exp_tuning = True
                self._log_camera_event(
                    "INFO",
                    f"Anti-Motion-Blur: room darkened (brightness {mean_luma:.0f}); re-tuning shutter from EV {self._exp_ev}.",
                )
        elif mean_luma > self.EXPOSURE_TIGHTEN_LUMA:
            target_ev = None
            if not self._exposure_locked:
                # Room brightened after earlier auto-exposure fallback: re-lock a moderately fast shutter
                target_ev = min(self.EXPOSURE_MAX_EV, max(self.shutter_exposure_ev, self.shutter_exposure_ev + 2))
            elif self._exp_ev > self.shutter_exposure_ev:
                target_ev = max(self.shutter_exposure_ev, self._exp_ev - 1)
            if target_ev is not None:
                with _CAMERA_HW_LOCK:
                    if self.cap is None:
                        return
                    self._exp_ev = int(target_ev)
                    self._set_manual_exposure(self.cap, self._exp_ev)
                self._exp_mon_cooldown_until = cap_ts + self.EXPOSURE_COOLDOWN_S
                self._log_camera_event(
                    "INFO",
                    f"Anti-Motion-Blur: room brightened (brightness {mean_luma:.0f}); tightened shutter to EV {self._exp_ev}.",
                )

    def _restore_exposure(self) -> None:
        """
        Hands the webcam back in auto exposure, the driver default. Reading the previous mode is not reliable:
        Media Foundation reports the same values whatever the real state is, so writing them back could leave
        the webcam in a dark or slow manual exposure for every other app.
        """
        if not self._exposure_locked or self.cap is None:
            return
        try:
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, self._auto_exposure_value())
        except Exception:
            pass
        self._exposure_locked = False

    def _recover_webcam_stream(self, *, prefer_dshow: bool = False, reason: str = "stall") -> bool:
        """
        Safely reopens a stalled USB webcam stream without terminating the tracking session.
        """
        self._last_recovery_ts = time.perf_counter()
        old_backend = self._webcam_backend_name or "AUTO"
        had_cap = False
        with _CAMERA_HW_LOCK:
            if self.cap is not None:
                had_cap = True
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None

        if self._stop_event.is_set():
            return False   # release() started meanwhile: never reopen a camera that is being closed
        # Give Windows UVC drivers a brief moment to release the exclusive device handle when switching backends
        if had_cap and self._stop_event.wait(0.12):
            return False
        ok = self._open_webcam_capture(prefer_dshow=prefer_dshow)
        if self._stop_event.is_set():
            self._release_webcam_cap()
            return False
        if ok:
            self._stall_recovery_count += 1
            msg = (
                f"Webcam stream recovered ({reason}): {old_backend} -> "
                f"{self._webcam_backend_name}/{self._webcam_fourcc} "
                f"(recoveries={self._stall_recovery_count})"
            )
            print(f"[CAMERA] {msg}")
            self._log_camera_event("WARN", msg)
            return True

        err_msg = f"Webcam stream recovery attempt failed ({reason}): {self._open_report or 'no answer'}."
        print(f"[CAMERA] {err_msg}")
        self._log_camera_event("WARN", err_msg)
        return False

    def _pscam4win_present(self) -> bool:
        """True when the legacy PSCam4Win driver serves the camera (its FrameBus, or a DirectShow camera of that name)."""
        reader = FrameBusReader()
        try:
            if reader.is_connected:
                return True
        finally:
            reader.close()
        names = get_windows_camera_names_win32() or []
        if not 0 <= int(self.camera_index) < len(names):
            return False
        return any(k in names[int(self.camera_index)].lower() for k in ("ps4", "playstation", "ov580", "pscam"))

    def _open_directshow_or_framebus(self):
        """Opens DirectShow / Media Foundation OpenCV VideoCapture (and FrameBus fallback for legacy PS4 driver)."""
        if self.is_pscam and os.name == "nt":
            self.fb_reader = FrameBusReader()

        opened = self._open_webcam_capture(prefer_dshow=False)
        if not opened:
            if self.fb_reader and self.fb_reader.is_connected:
                self.actual_w = self.target_w
                self.actual_h = self.target_h
                self.actual_fps = float(self.target_fps)
                print(
                    f"[CAMERA] FrameBus IPC conectado para câmera {self.camera_index}: "
                    f"{self.actual_w}x{self.actual_h}@{self.actual_fps:.1f}fps"
                )
            else:
                if self.fb_reader is not None:
                    try:
                        self.fb_reader.close()
                    except Exception:
                        pass
                    self.fb_reader = None
                raise RuntimeError(self._open_failure_message())

        self._start_capture_thread()

    def _open_and_negotiate(self):
        # 0. Smartphone WebApp Camera Backend (Wi-Fi HTTPS/WSS)
        if self.is_phone_cam:
            self._open_phone_camera()
            return

        # 1. Native WinUSB Backend for PlayStation 4 Camera (Primary Path)
        if self.is_pscam and os.name == "nt" and self.ps4_backend_mode != "pscam4win":
            if self._open_ps4_native():
                return
            # Camera 0 may be a webcam: only a real PSCam4Win camera may stand in for the PlayStation one
            if not self._pscam4win_present():
                raise RuntimeError(
                    "The PlayStation 4 Camera could not be opened. Close other programs that use it, or unplug it and "
                    "plug it in again."
                )

        # 2. Legacy FrameBus / DirectShow Path
        self._open_directshow_or_framebus()

    @staticmethod
    def _is_black_frame(frame) -> bool:
        """Fast strided luminance check (~250x faster than full-frame mean)."""
        if frame is None or frame.size == 0:
            return True
        return float(frame[::16, ::16].mean()) < 1.0

    def _capture_loop(self):
        try:
            self._capture_loop_body()
        finally:
            # release() waits only 1.5 s for this thread and then leaves the capture object to it (a stuck
            # read() or a stall recovery inside VideoCapture() can take longer). Free it here, or the webcam
            # stays busy and the next session cannot open it until the app restarts.
            if self._stop_event.is_set():
                self._release_webcam_cap()

    def _release_webcam_cap(self) -> None:
        with _CAMERA_HW_LOCK:
            if self.cap is not None:
                self._restore_exposure()
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None

    def _capture_loop_body(self):
        try:
            from sensor.cpu_scheduler import CpuScheduler
            CpuScheduler().configure_current_thread("capture")
        except Exception:
            pass
        while self.running:
            ret = False
            frame = None
            secondary_mono = None
            hw_cap_perf = None
            hw_pts = 0

            # 0. Smartphone WebApp Camera Backend
            if self.is_phone_cam and self.phone_cam_server is not None:
                ph_frame = self.phone_cam_server.read_frame(only_new=True)
                if ph_frame is not None and not self._is_black_frame(ph_frame):
                    frame = ph_frame
                    ret = True
                else:
                    time.sleep(0.002)
                    continue

            # 1. Native WinUSB PS4 Camera Backend (Primary Path — Atomic Stereo Pair + Event Wakeup)
            elif self.ps4_backend is not None:
                if hasattr(self.ps4_backend, "read_synced_pair"):
                    pair = self.ps4_backend.read_synced_pair(only_new=True)
                    if pair is not None and not self._is_black_frame(pair[0]):
                        frame, secondary_mono, hw_pts, _, hw_cap_perf = pair
                        ret = True
                    else:
                        if hasattr(self.ps4_backend, "wait_for_new_frame"):
                            self.ps4_backend.wait_for_new_frame(timeout=0.015)
                        else:
                            time.sleep(0.0015)
                        continue
                else:
                    ps_frame = self.ps4_backend.read_frame(only_new=True)
                    if ps_frame is not None and not self._is_black_frame(ps_frame):
                        frame = ps_frame
                        ret = True
                    else:
                        time.sleep(0.0015)
                        continue

            # 2. Legacy FrameBus IPC reader fallback
            elif self.is_pscam and self.fb_reader is not None:
                fb_frame = self.fb_reader.read_frame(only_new=True)
                if fb_frame is not None and not self._is_black_frame(fb_frame):
                    frame = fb_frame
                    ret = True
                elif self.fb_reader.is_connected and (time.perf_counter() - self.fb_reader.last_frame_time) < 0.15:
                    time.sleep(0.0015)
                    continue

            # 3. Standard DirectShow / Media Foundation Path
            if not ret or frame is None:
                if self.cap and self.cap.isOpened():
                    ret, frame = self.cap.read()
                    if self.is_pscam and (not ret or self._is_black_frame(frame)) and self.fb_reader is not None:
                        fb_frame = self.fb_reader.read_frame(only_new=False)
                        if fb_frame is not None and not self._is_black_frame(fb_frame):
                            frame = fb_frame
                            ret = True
                else:
                    if not self.is_pscam and not self.is_phone_cam and not self.is_prewarming:
                        self._consecutive_read_failures += 1
                        now_mono = time.perf_counter()
                        if (now_mono - self._last_recovery_ts) >= 3.0 and (
                            self._consecutive_read_failures >= 20 or (now_mono - self._last_good_frame_ts) >= 2.5
                        ):
                            self._recover_webcam_stream(
                                prefer_dshow=(self._webcam_backend_name == "DSHOW" or self._tried_dshow_fallback),
                                reason="closed_cap_recovery",
                            )
                            continue
                    time.sleep(0.003)
                    continue

            if not ret or frame is None:
                if not self.is_pscam and not self.is_phone_cam and not self.is_prewarming:
                    self._consecutive_read_failures += 1
                    now_mono = time.perf_counter()
                    # Automatic MSMF -> DirectShow fallback if MSMF delivers zero frames in 2.0s
                    if (
                        self.frame_seq == 0
                        and self._webcam_backend_name == "MSMF"
                        and not self._tried_dshow_fallback
                        and (now_mono - self._open_ts) >= 2.0
                    ):
                        self._first_fallback_running = True
                        self._tried_dshow_fallback = True
                        try:
                            self._recover_webcam_stream(prefer_dshow=True, reason="msmf_no_first_frame")
                        finally:
                            self._first_frame_wait_from = time.perf_counter()
                            self._first_fallback_running = False
                        continue
                    # Mid-session USB webcam stall auto-recovery (>= 20 failed reads or > 2.5s stall)
                    if (
                        self.frame_seq > 0
                        and (now_mono - self._last_recovery_ts) >= 3.0
                        and (self._consecutive_read_failures >= 20 or (now_mono - self._last_good_frame_ts) >= 2.5)
                    ):
                        self._recover_webcam_stream(
                            prefer_dshow=(self._webcam_backend_name == "DSHOW" or self._tried_dshow_fallback),
                            reason=f"usb_stall_failures={self._consecutive_read_failures}",
                        )
                        continue
                time.sleep(0.003)
                continue

            # Auto-crop Side-by-Side stereo mode ONLY for PS4 Camera legacy SBS sources
            # (never crop ultrawide webcams or 19.5:9 / 20:9 landscape smartphones)
            with self.lock:
                cur_eye = self.ps4_eye
            h, w = frame.shape[:2]
            if self.is_pscam and w >= int(1.8 * h):
                if cur_eye == EYE_LEFT:
                    frame = frame[:, : w // 2]
                else:
                    frame = frame[:, w // 2 :]

            # Apply camera orientation rotation if configured (synchronized across both stereo eyes)
            frame = self._apply_orientation(frame)
            if secondary_mono is not None:
                secondary_mono = self._apply_orientation(secondary_mono)
            cap_ts = float(hw_cap_perf) if (hw_cap_perf is not None and hw_cap_perf > 0.0) else time.perf_counter()
            if self.is_pscam and int(hw_pts) > 0:
                cap_ts = self._apply_hw_pts_cadence_lock(int(hw_pts), cap_ts)
            else:
                cap_ts = self._ts_pll.update(cap_ts)
            prev_good_ts = self._last_good_frame_ts
            self._consecutive_read_failures = 0
            self._last_good_frame_ts = cap_ts
            # Guard against DirectShow UVC drivers stuck in ~1 FPS long-exposure mode when auto-exposure is active
            if (
                not self.is_pscam
                and not self.is_phone_cam
                and not self.is_prewarming
                and not self.anti_motion_blur
                and self._webcam_backend_name == "DSHOW"
                and self.cap is not None
                and self.frame_seq >= 1
            ):
                frame_gap_s = cap_ts - prev_good_ts
                if frame_gap_s >= 0.70:
                    self._slow_dshow_streak += 1
                    if (
                        self._slow_dshow_streak >= 4
                        and self._slow_ae_kicks >= 1
                        and (cap_ts - self._last_slow_ae_kick_ts) >= 8.0
                    ):
                        # Re-applying auto exposure did not help: the driver is stuck (seen after Media
                        # Foundation gave no first frame and DirectShow then ran at 1 FPS for a whole song).
                        # Reopen the camera from scratch, through Media Foundation first.
                        self._slow_dshow_streak = 0
                        self._slow_ae_kicks = 0
                        self._last_slow_ae_kick_ts = cap_ts
                        self._log_camera_event(
                            "WARN",
                            f"DirectShow webcam still at ~{1.0 / max(frame_gap_s, 1e-3):.1f} FPS after an exposure reset; reopening the camera.",
                        )
                        self._recover_webcam_stream(prefer_dshow=False, reason="dshow_stuck_slow")
                        continue
                    if self._slow_dshow_streak >= 4 and (cap_ts - self._last_slow_ae_kick_ts) >= 8.0:
                        self._slow_dshow_streak = 0
                        self._slow_ae_kicks += 1
                        self._last_slow_ae_kick_ts = cap_ts
                        with _CAMERA_HW_LOCK:
                            if self.cap is not None:
                                try:
                                    self._set_auto_exposure(self.cap, backend_name="DSHOW")
                                except Exception:
                                    pass
                        self._log_camera_event(
                            "WARN",
                            f"DirectShow webcam delivering ~{1.0 / max(frame_gap_s, 1e-3):.1f} FPS; re-applied DSHOW auto-exposure (0.75).",
                        )
                else:
                    self._slow_dshow_streak = 0
                    self._slow_ae_kicks = 0
            if self._exp_tuning and not self.is_prewarming and self.cap is not None:
                self._tune_exposure(frame, cap_ts)
            elif (
                self.anti_motion_blur
                and not self.is_prewarming
                and not self.is_pscam
                and self.cap is not None
            ):
                self._monitor_exposure(frame, cap_ts)

            with self.lock:
                self.latest_frame = frame
                self.latest_secondary_mono = secondary_mono
                self.latest_ret = True
                self.latest_capture_ts = cap_ts
                self.latest_hardware_pts = int(hw_pts)
                self.frame_seq += 1
                self.actual_w = frame.shape[1]
                self.actual_h = frame.shape[0]
                self.fps_counter += 1
                now = time.time()
                elapsed = now - self.fps_last_time
                if elapsed >= 1.0:
                    self.measured_fps = self.fps_counter / elapsed
                    self.fps_counter = 0
                    self.fps_last_time = now
                prewarming = self.is_prewarming
                self._new_frame_event.set()

            # Low-CPU standby throttling while pre-warming in menu (< 0.4% CPU)
            if prewarming:
                self._wake_event.wait(0.08)

    def _apply_hw_pts_cadence_lock(self, hw_pts: int, host_perf: float) -> float:
        """
        Stabilizes PS4 Camera capture timestamps using the OV580 32-bit hardware PTS clock.
        The UVC clock rate gets a first estimate over 8 frames and is then refined on every frame
        over the whole baseline since the anchor: a single 8-frame fit under 4 ms of USB jitter is
        up to 10% off, which makes the phase lock drift and re-lock repeatedly. Until the baseline
        reaches 1 s the host-side `TimestampPLL` provides the timestamps. Strictly monotonic.
        """
        prev_ts = self._pts_locked_ts
        ts = self._pts_cadence_step(hw_pts, host_perf)
        if prev_ts is not None:
            ts = max(ts, prev_ts + 1e-4)
        self._pts_locked_ts = ts
        return ts

    def _pts_restart_anchor(self, host_perf: float) -> None:
        self._pts_anchor_host = host_perf
        self._pts_ticks_since_anchor = 0

    def _pts_cadence_step(self, hw_pts: int, host_perf: float) -> float:
        pll = getattr(self, "_ts_pll", None)
        if pll is None:
            pll = self._ts_pll = TimestampPLL(nominal_fps=float(getattr(self, "target_fps", 60) or 60))
        pll_ts = pll.update(host_perf)
        pts32 = int(hw_pts) & 0xFFFFFFFF
        prev = self._pts_prev_raw
        self._pts_prev_raw = pts32

        if prev is None or self._pts_locked_ts is None:
            self._pts_cal_samples = [(pts32, host_perf)]
            self._pts_restart_anchor(host_perf)
            return pll_ts

        delta_ticks = (pts32 - prev) & 0xFFFFFFFF
        # Reject wrap-around / discontinuity (> ~1.0s jump or duplicate PTS)
        if delta_ticks == 0 or delta_ticks > 0x7FFFFFFF:
            self._pts_restart_anchor(host_perf)
            return pll_ts

        if getattr(self, "_pts_anchor_host", None) is None:
            self._pts_restart_anchor(self._pts_cal_samples[0][1] if self._pts_cal_samples else host_perf)
        self._pts_ticks_since_anchor += delta_ticks
        baseline_s = host_perf - self._pts_anchor_host

        if self._pts_ticks_per_sec is None:
            self._pts_cal_samples.append((pts32, host_perf))
            if len(self._pts_cal_samples) >= 8:
                p0, t0 = self._pts_cal_samples[0]
                dt_cal = host_perf - t0
                dp_cal = (pts32 - p0) & 0xFFFFFFFF
                if dt_cal >= 0.08 and 0 < dp_cal < 0x7FFFFFFF:
                    rate = float(dp_cal) / dt_cal
                    if 1_000.0 <= rate <= 120_000_000.0:
                        self._pts_ticks_per_sec = rate
            return pll_ts

        hw_dt = float(delta_ticks) / self._pts_ticks_per_sec
        if not (0.002 <= hw_dt <= 0.25):
            # Pause, or the device clock restarted after a USB reconnect: the old baseline is void
            self._pts_restart_anchor(host_perf)
            return pll_ts

        if baseline_s < 1.0:
            return pll_ts
        rate = float(self._pts_ticks_since_anchor) / baseline_s
        if 1_000.0 <= rate <= 120_000_000.0:
            self._pts_ticks_per_sec = rate
            hw_dt = float(delta_ticks) / rate

        predicted = self._pts_locked_ts + hw_dt
        err = host_perf - predicted
        if abs(err) > 0.025:
            # Hard re-lock after pause/stall
            return pll_ts
        # Gentle 5% PLL drift correction
        return predicted + 0.05 * err

    def wait_for_new_frame(self, timeout: float = 0.015) -> bool:
        """
        Event-driven wakeup for AsyncPoseWorker: returns immediately if an unconsumed frame is
        already buffered, otherwise waits on `_new_frame_event` without polling sleep jitter.
        """
        with self.lock:
            if not self.running or self._stop_event.is_set():
                return False
            if self.latest_frame is not None and self.frame_seq != self.last_consumed_seq:
                return True
            if self._external_wake:
                self._external_wake = False
                return False
            self._new_frame_event.clear()
        self._new_frame_event.wait(timeout=max(0.001, float(timeout)))
        with self.lock:
            self._external_wake = False
            return self.latest_frame is not None and self.frame_seq != self.last_consumed_seq

    def wake_waiters(self) -> None:
        """
        Ends the current (or next) `wait_for_new_frame` early. Used when an in-flight relay
        inference finishes, so its pose is published now instead of at the next poll.
        """
        with self.lock:
            self._external_wake = True
            self._new_frame_event.set()

    def read(self, only_new=False):
        """
        Returns (ret, frame, measured_fps).
        When only_new=True, returns (False, None, measured_fps) if no new hardware frame
        has arrived since the previous consumed read, preventing duplicate inference.
        """
        with self.lock:
            if self.latest_frame is not None:
                if only_new and self.frame_seq == self.last_consumed_seq:
                    return False, None, self.measured_fps
                self.last_consumed_seq = self.frame_seq
                self.last_read_capture_ts = self.latest_capture_ts
                self.last_read_secondary_mono = self.latest_secondary_mono
                return self.latest_ret, self.latest_frame, self.measured_fps
            return False, None, 0.0

    def read_synced(self, only_new=False):
        """
        Atomically returns (ret, primary_frame, secondary_mono, measured_fps) from the
        exact same hardware capture sequence, eliminating stereo eye temporal skew.
        """
        with self.lock:
            if self.latest_frame is not None:
                if only_new and self.frame_seq == self.last_consumed_seq:
                    return False, None, None, self.measured_fps
                self.last_consumed_seq = self.frame_seq
                self.last_read_capture_ts = self.latest_capture_ts
                self.last_read_secondary_mono = self.latest_secondary_mono
                return (
                    self.latest_ret,
                    self.latest_frame,
                    self.latest_secondary_mono,
                    self.measured_fps,
                )
            return False, None, None, 0.0

    def _apply_orientation(self, frame):
        lock = getattr(self, "lock", None)
        if lock is not None:
            with lock:
                orient = self.orientation
        else:
            orient = self.orientation
        if frame is None or orient == 0:
            return frame
        if orient == 90:
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        if orient == 180:
            return cv2.rotate(frame, cv2.ROTATE_180)
        if orient == 270:
            return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return frame

    def read_left_mono(self):
        """
        Returns the synchronized Left Eye 8-bit single-channel luminance frame (H, W)
        when running on Native PS4CameraBackend without redundant YUY2->BGR conversion (<0.08 ms).
        """
        with self.lock:
            if self.ps4_eye == EYE_RIGHT and self.last_read_secondary_mono is not None:
                return self.last_read_secondary_mono
        if self.ps4_backend is not None:
            left_mono = self.ps4_backend.read_left_mono()
            return self._apply_orientation(left_mono)
        return None

    def read_right_mono(self):
        """
        Returns the synchronized Right Eye 8-bit single-channel luminance frame (H, W)
        when running on Native PS4CameraBackend without redundant YUY2->BGR conversion (<0.08 ms).
        """
        with self.lock:
            if self.ps4_eye == EYE_LEFT and self.last_read_secondary_mono is not None:
                return self.last_read_secondary_mono
        if self.ps4_backend is not None and hasattr(self.ps4_backend, "read_right_mono"):
            right_mono = self.ps4_backend.read_right_mono()
            return self._apply_orientation(right_mono)
        return None

    def read_left_eye(self, mono: bool = False):
        """
        Returns the synchronized Left Eye frame when running on Native PS4CameraBackend,
        avoiding redundant conversion of the Right Eye in Stereo Vision mode.
        If mono=True, returns 8-bit luminance plane directly without BGR conversion.
        """
        if self.ps4_backend is not None:
            if mono:
                return self.read_left_mono()
            left_bgr = self.ps4_backend.read_left_frame()
            return self._apply_orientation(left_bgr)
        return None

    def read_stereo(self, only_new=False):
        """
        Returns dual-sensor (Left + Right eye) frame dictionary when running on Native PS4CameraBackend.
        """
        if self.ps4_backend is not None:
            st = self.ps4_backend.read_stereo_frames(only_new=only_new)
            if st is not None and self.orientation != 0:
                st["left_bgr"] = self._apply_orientation(st.get("left_bgr"))
                st["right_bgr"] = self._apply_orientation(st.get("right_bgr"))
            return st
        return None

    def read_edge_metrics(self, only_new: bool = True):
        """Returns pre-computed edge metrics from the smartphone when running in phone_edge mode."""
        if self.is_phone_cam and self.phone_cam_server is not None:
            return self.phone_cam_server.read_edge_metrics(only_new=only_new)
        return None

    def set_eye(self, eye: str):
        """Switches the active PS4 Camera eye ('right' or 'left') live."""
        norm_eye = str(eye or DEFAULT_EYE).strip().lower()
        with self.lock:
            self.ps4_eye = norm_eye
        if self.ps4_backend is not None:
            self.ps4_backend.set_eye(norm_eye)

    def set_mirror(self, mirror):
        self.mirror = mirror

    def set_orientation(self, orientation: int):
        with self.lock:
            self.orientation = int(orientation)

    def activate_live(self):
        """
        Transitions camera from low-CPU standby pre-warming (<0.4% CPU) to full-speed live tracking.
        Resets startup/stall timers so a camera that spent seconds pre-warming does not immediately
        trigger an MSMF first-frame timeout upon adoption.
        """
        now_mono = time.perf_counter()
        with self.lock:
            self.is_prewarming = False
            self.fps_counter = 0
            self.fps_last_time = time.time()
            self._last_good_frame_ts = now_mono
            self._live_since = self._first_frame_wait_from = now_mono
            if self.frame_seq == 0:
                self._open_ts = now_mono
                self._consecutive_read_failures = 0
        self._wake_event.set()

    def is_compatible(
        self,
        camera_index: int,
        target_w: int,
        target_h: int,
        target_fps: int,
        mirror: bool = True,
        is_pscam: bool = False,
        orientation: int = 0,
        ps4_eye: str = DEFAULT_EYE,
        ps4_backend_mode: str = "native",
        is_phone_cam: bool = False,
        anti_motion_blur: Optional[bool] = None,
        shutter_exposure_ev: Optional[int] = None,
    ) -> bool:
        """
        Checks whether this running camera instance matches target requirements and can be adopted immediately.
        """
        if not self.running:
            return False
        if bool(self.is_phone_cam) != bool(is_phone_cam):
            return False
        if bool(self.is_pscam) != bool(is_pscam):
            return False
        if not self.is_phone_cam and int(self.camera_index) != int(camera_index):
            return False
        if self.target_w != target_w or self.target_h != target_h or self.target_fps != target_fps:
            return False
        if int(self.orientation) != int(orientation):
            return False
        if not self.is_phone_cam and not self.is_pscam:
            if anti_motion_blur is not None and self.anti_motion_blur != bool(anti_motion_blur):
                return False
            if (
                shutter_exposure_ev is not None
                and self.anti_motion_blur
                and self.shutter_exposure_ev != max(-11, min(-2, int(shutter_exposure_ev)))
            ):
                return False
        if self.is_pscam:
            if str(self.ps4_eye).lower() != str(ps4_eye or DEFAULT_EYE).lower():
                return False
            if str(self.ps4_backend_mode).lower() != str(ps4_backend_mode or "native").lower():
                return False
        return True

    def release(self):
        self.running = False
        self._stop_event.set()
        self._wake_event.set()
        self._new_frame_event.set()
        thread_still_alive = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.5)
            thread_still_alive = self.thread.is_alive()
        if self.is_phone_cam and self.phone_cam_server is not None:
            try:
                self.phone_cam_server.set_streaming_active(False)
            except Exception:
                pass
        if self.ps4_backend:
            try:
                self.ps4_backend.stop()
            except Exception:
                pass
            self.ps4_backend = None
        if self.fb_reader:
            try:
                self.fb_reader.close()
            except Exception:
                pass
            self.fb_reader = None
        if not thread_still_alive:
            self._release_webcam_cap()
        else:
            self._log_camera_event("WARN", "Capture thread still busy after 1.5 s; it frees the camera when it exits.")
        print("[CAMERA] Câmera liberada com sucesso.")
