"""
Multi-Core Asynchronous Tracking Pipeline Workers for Legacy PSCam Sensor.

Decouples the real-time tracking loop into concurrent CPU stages so MediaPipe C++
inference, 1.23 MB BGRA shared-memory IPC writes, and OpenCV HUD/preview rendering
execute in parallel on separate CPU cores (OpenCV, NumPy, and MediaPipe release the GIL):

  Thread 1: LatestFrameCamera       -> Hardware capture + Event wakeup
  Thread 2: AsyncPoseWorker         -> MediaPipe + Stereo + Filters + Gesture + write_pose_only (<0.1ms)
  Thread 3: AsyncBridgeImageWorker  -> Latest-only 640x480 BGRA + 320x240 Mask IPC writer
  Main Thr: OpenCV Preview & Input  -> TrackingOverlay + cv2.imshow + cv2.waitKey
"""
from __future__ import annotations

from dataclasses import dataclass, field
from collections import deque
import math
import os
import threading
import time
from typing import Any, Callable, List, NamedTuple, Optional, Tuple

import cv2
import numpy as np

from skalitz.logging_bridge import log_throttled


def _log_worker_throttled(
    logger_obj: Any,
    key: str,
    level: str,
    category: str,
    message: str,
    interval_s: Optional[float] = None,
) -> None:
    """Emits a rate-limited log entry through the injected worker logger or `skalitz.logging_bridge`."""
    if logger_obj is not None:
        try:
            fn = getattr(logger_obj, "log_throttled", None)
            if fn is not None:
                if interval_s is None:
                    fn(key, level, category, message)
                else:
                    fn(key, level, category, message, interval_s=interval_s)
                return
        except (OSError, RuntimeError, AttributeError, TypeError):
            return
    log_throttled(key, level, category, message, interval_s=10.0 if interval_s is None else interval_s)


def compute_optimal_opencv_threads(cpu_cores: Optional[int] = None) -> int:
    """
    Computes an optimal OpenCV worker thread count based on logical CPU cores.
    Avoids artificially capping 8-16 core CPUs to 2 threads while keeping headroom
    for MediaPipe XNNPACK and Just Dance PC.
    """
    cores = int(cpu_cores if cpu_cores is not None else (os.cpu_count() or 4))
    if cores <= 4:
        return 2
    if cores <= 7:
        return 3
    return 4


class ManagedFrameBuffer:
    """Reference-counted pre-allocated NumPy frame buffer owned by a `FrameBufferPool`."""

    __slots__ = ("array", "_pool", "_refcount")

    def __init__(self, array: np.ndarray, pool: Optional["FrameBufferPool"] = None) -> None:
        self.array: np.ndarray = array
        self._pool: Optional[FrameBufferPool] = pool
        self._refcount: int = 1

    @property
    def refcount(self) -> int:
        if self._pool is None:
            return self._refcount
        with self._pool._lock:
            return self._refcount

    def retain(self) -> "ManagedFrameBuffer":
        if self._pool is None:
            self._refcount += 1
        else:
            with self._pool._lock:
                self._refcount += 1
        return self

    def release(self) -> None:
        if self._pool is None:
            if self._refcount > 0:
                self._refcount -= 1
        else:
            with self._pool._lock:
                if self._refcount > 0:
                    self._refcount -= 1


class FrameBufferPool:
    """
    Thread-safe zero-copy double/triple-buffer pool (`max_slots` pre-allocated arrays per shape).
    Eliminates per-frame 1.5–3.0 MB heap allocations and GC pressure between `AsyncPoseWorker`,
    `AsyncBridgeImageWorker`, and the main OpenCV preview thread.
    """

    def __init__(self, max_slots: int = 4) -> None:
        self._max_slots = max(2, int(max_slots))
        self._lock = threading.Lock()
        self._slots: List[ManagedFrameBuffer] = []
        self.allocations: int = 0
        self.reuses: int = 0

    def acquire(self, shape: Tuple[int, ...], dtype: Any = np.uint8) -> ManagedFrameBuffer:
        """Returns a free pre-allocated buffer (refcount=1), allocating only during warmup/burst."""
        dt = np.dtype(dtype)
        with self._lock:
            # Prune idle buffers from obsolete dimensions (e.g. minimized 640x480 <-> fg 800x500)
            self._slots = [
                s for s in self._slots
                if s._refcount > 0 or (s.array.shape == shape and s.array.dtype == dt)
            ]
            matching = 0
            for slot in self._slots:
                if slot.array.shape == shape and slot.array.dtype == dt:
                    matching += 1
                    if slot._refcount == 0:
                        slot._refcount = 1
                        self.reuses += 1
                        return slot
            buf = ManagedFrameBuffer(np.empty(shape, dtype=dt), pool=self)
            self.allocations += 1
            if matching < self._max_slots:
                self._slots.append(buf)
            return buf

    def get_stats(self) -> Tuple[int, int]:
        """Returns `(allocations, reuses)` snapshot for session diagnostics."""
        with self._lock:
            return (int(self.allocations), int(self.reuses))


@dataclass
class RenderPacket:
    """Immutable snapshot published from AsyncPoseWorker to the OpenCV preview thread."""

    seq: int
    raw_frame: np.ndarray
    display_frame: Optional[np.ndarray]
    display_mask: Optional[np.ndarray]
    fw: int
    fh: int
    prev_w: int
    prev_h: int
    players_px: List[Any]
    players_conf: List[Any]   # per slot: the 25 joint confidences published to the game
    gesture_info: Any
    is_tracked: bool
    tracked_mask: int
    kinect_joints: Any
    cam_fps: float
    track_fps: float
    hand_speed: float = 0.0
    primary_calibrated: bool = False
    primary_tier: Any = "none"
    _managed_display: Optional[ManagedFrameBuffer] = None
    _managed_mask: Optional[ManagedFrameBuffer] = None


@dataclass
class GPUCameraPacket:
    """Latest GPU-prepared camera payload produced asynchronously by the 5th thread."""

    frame_seq: int
    bgra_640x480: np.ndarray
    mean_luma: float
    gpu_ms: float
    timestamp: float


class AsyncGPUCameraWorker:
    """
    5th-Thread Lightweight GPU Camera Assist Worker (OpenCL).

    Runs strictly in parallel with CPU MediaPipe pose inference — NEVER blocks the pose
    thread — and prepares 640x480 mirrored BGRA frames for the Kinect IPC bridge while
    enforcing strict iGPU-friendly resource limits:
      - Eco Cap: 30 Hz on integrated GPUs (matches Just Dance 30.000 Hz QPC), 60 Hz on dGPUs.
      - Contention Guard: drops to 15 Hz for 10s if GPU latency > 8 ms for 5 consecutive jobs
        (e.g. when Just Dance saturates the iGPU), guaranteeing zero game FPS impact.
      - Depth-1 latest-only queue: zero frame buffering, zero latency buildup.
    """

    def __init__(
        self,
        gpu_accel: Any,
        session_logger: Any = None,
        *,
        base_cap_hz: Optional[int] = None,
        slow_threshold_ms: Optional[float] = None,
        thread_init_cb: Optional[Any] = None,
    ) -> None:
        self._gpu_accel = gpu_accel
        self._logger = session_logger
        self._thread_init_cb = thread_init_cb
        is_igpu = (getattr(getattr(gpu_accel, "caps", None), "device_type", "iGPU") == "iGPU")
        default_hz = int(getattr(getattr(gpu_accel, "caps", None), "aux_cap_hz", 30 if is_igpu else 60))
        self.base_cap_hz: int = max(10, int(base_cap_hz if base_cap_hz is not None else default_hz))
        self.active_cap_hz: int = self.base_cap_hz
        self.slow_threshold_ms: float = float(
            slow_threshold_ms if slow_threshold_ms is not None else (8.0 if is_igpu else 10.0)
        )

        self._cond = threading.Condition()
        self._pending: Optional[Tuple[int, np.ndarray]] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None

        self._out_lock = threading.Lock()
        self._latest_pkt: Optional[GPUCameraPacket] = None

        self._next_due: float = 0.0
        self._slow_streak: int = 0
        self._throttle_until: float = 0.0
        self._error_streak: int = 0

        # Local mirror of telemetry stats
        self.jobs_completed: int = 0
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.throttled_events: int = 0
        self.last_luma: float = 0.0
        self.gpu_ms_ema: float = 0.0

    def start(self) -> None:
        with self._cond:
            if self._running:
                return
            self._running = True
            self._thread = threading.Thread(
                target=self._loop,
                daemon=True,
                name="AsyncGPUCameraWorker",
            )
            self._thread.start()

    def submit(self, frame_seq: int, frame_bgr: Optional[np.ndarray]) -> bool:
        """
        Non-blocking depth-1 submission respecting the active Eco Cap Hz rate limit.
        Returns True if accepted for GPU processing, False if rate-limited or stopped.
        """
        if frame_bgr is None:
            return False
        now = time.perf_counter()
        with self._cond:
            if not self._running:
                return False
            min_interval = 1.0 / float(max(1, self.active_cap_hz))
            # An even grid with some slack: counted from the last accepted frame, a 30 Hz limit let through 19 of 30
            if now < self._next_due - 0.25 * min_interval:
                return False
            self._next_due = max(self._next_due + min_interval, now + 0.5 * min_interval)
            self._pending = (int(frame_seq), frame_bgr)
            self._cond.notify()
            return True

    def consume_ready_bgra(self, max_age_s: float = 0.085) -> Optional[np.ndarray]:
        """
        Non-blocking lookup called by AsyncBridgeImageWorker.
        Returns a fresh 640x480 mirrored BGRA buffer prepared on GPU if available, else None.
        """
        now = time.perf_counter()
        with self._out_lock:
            pkt = self._latest_pkt
            if pkt is not None and (now - pkt.timestamp) <= max_age_s:
                self.cache_hits += 1
                if hasattr(self._gpu_accel, "record_aux_cache_hit"):
                    self._gpu_accel.record_aux_cache_hit()
                elif hasattr(self._gpu_accel, "aux_cache_hits"):
                    self._gpu_accel.aux_cache_hits += 1
                return pkt.bgra_640x480
        self.cache_misses += 1
        if hasattr(self._gpu_accel, "record_aux_cache_miss"):
            self._gpu_accel.record_aux_cache_miss()
        elif hasattr(self._gpu_accel, "aux_cache_misses"):
            self._gpu_accel.aux_cache_misses += 1
        return None

    def has_ready_bgra(self, max_age_s: float = 0.085) -> bool:
        """Fast non-consuming check whether a fresh GPU-prepared BGRA packet is ready."""
        with self._out_lock:
            pkt = self._latest_pkt
        return pkt is not None and (time.perf_counter() - pkt.timestamp) <= max_age_s

    def _loop(self) -> None:
        if self._thread_init_cb is not None:
            try:
                self._thread_init_cb("gpu_aux")
            except Exception as exc:
                _log_worker_throttled(
                    self._logger, "gpu_aux_thread_init_err", "WARN", "GPU-AUX", f"GPU aux thread init failed: {exc}"
                )
        while True:
            with self._cond:
                while self._running and self._pending is None:
                    self._cond.wait(timeout=0.1)
                if not self._running and self._pending is None:
                    break
                job = self._pending
                self._pending = None

            if job is None:
                continue

            frame_seq, frame_bgr = job
            try:
                bgra, mean_luma, elapsed_ms = self._gpu_accel.prepare_ipc_bgra_opencl(
                    frame_bgr, target_w=640, target_h=480, mirror=True
                )
                now = time.perf_counter()
                self._error_streak = 0
                self.jobs_completed += 1
                self.last_luma = mean_luma
                self.gpu_ms_ema = elapsed_ms if self.gpu_ms_ema <= 0.0 else (0.90 * self.gpu_ms_ema + 0.10 * elapsed_ms)

                with self._out_lock:
                    self._latest_pkt = GPUCameraPacket(
                        frame_seq=frame_seq,
                        bgra_640x480=bgra,
                        mean_luma=mean_luma,
                        gpu_ms=elapsed_ms,
                        timestamp=now,
                    )

                # Contention Guard: back off to 15 Hz if GPU is busy (e.g. fullscreen Just Dance on iGPU)
                if elapsed_ms > self.slow_threshold_ms:
                    self._slow_streak += 1
                    throttled_now = False
                    with self._cond:
                        if self._slow_streak >= 5 and self.active_cap_hz > 15:
                            self.active_cap_hz = 15
                            self._throttle_until = now + 10.0
                            self._slow_streak = 0
                            self.throttled_events += 1
                            throttled_now = True
                    if throttled_now:
                        if hasattr(self._gpu_accel, "record_aux_throttled"):
                            self._gpu_accel.record_aux_throttled()
                        elif hasattr(self._gpu_accel, "aux_throttled_events"):
                            self._gpu_accel.aux_throttled_events += 1
                        if self._logger is not None:
                            _log_worker_throttled(
                                self._logger,
                                "gpu_aux_throttle",
                                "INFO",
                                "GPU-AUX",
                                f"GPU contention detected ({elapsed_ms:.1f}ms > {self.slow_threshold_ms:.1f}ms); "
                                f"throttling 5th thread to 15 Hz for 10s to protect game FPS.",
                                interval_s=10.0,
                            )
                else:
                    self._slow_streak = 0
                    with self._cond:
                        if self.active_cap_hz < self.base_cap_hz and now >= self._throttle_until:
                            self.active_cap_hz = self.base_cap_hz
            except Exception as exc:
                self._error_streak += 1
                if self._logger is not None:
                    _log_worker_throttled(
                        self._logger,
                        "gpu_aux_err",
                        "WARN",
                        "GPU-AUX",
                        f"5th-thread OpenCL job error: {exc}",
                        interval_s=10.0,
                    )
                if self._error_streak >= 3:
                    with self._cond:
                        self._running = False
                    break

    def stop(self, timeout: float = 1.5) -> None:
        with self._cond:
            self._running = False
            self._pending = None
            self._cond.notify_all()
            thr = self._thread
        if thr is not None and thr.is_alive():
            thr.join(timeout=timeout)
        self._thread = None


class AsyncBridgeImageWorker:
    """
    Dedicated latest-only daemon thread offloading `KinectBridge.write_image_only()`
    (640x480 BGRA color conversion + 1.3 MB mmap seqlock copy) off the pose thread.
    Depth-1 overwrite semantics guarantee zero frame queueing latency.
    Optionally consumes GPU-prepared 640x480 BGRA frames from `AsyncGPUCameraWorker`.
    """

    def __init__(
        self,
        bridge: Any,
        gpu_aux_worker: Optional[AsyncGPUCameraWorker] = None,
        *,
        thread_init_cb: Optional[Any] = None,
        bgra_fps_cap: float = 0.0,
        silhouette_process: bool = False,
        max_players: int = 2,
    ) -> None:
        self._bridge = bridge
        self._gpu_aux_worker = gpu_aux_worker
        # "accurate" silhouettes built in a child process (skalitz/engine/silhouette_process.py)
        self._sil_proc: Any = None
        if silhouette_process:
            from skalitz.engine.silhouette_process import SilhouetteProcess
            self._sil_proc = SilhouetteProcess(max_slots=max_players)
        self._sil_revivals_left = 3
        self._sil_failed_ts: Optional[float] = None
        self._thread_init_cb = thread_init_cb
        self._bgra_fps_cap: float = max(0.0, float(bgra_fps_cap))
        self._last_bgra_write_ts: float = 0.0
        self._cond = threading.Condition()
        self._pending: Optional[tuple] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None

        # Pre-allocated fallback frame pool (for callers without ManagedFrameBuffer)
        # and ref-counted pool for mirrored 320x240 masks (zero per-frame allocs & race-free preview)
        self._ext_frame_pool = FrameBufferPool(max_slots=3)
        self._mask_pool = FrameBufferPool(max_slots=4)
        self._raw_idx_mask_buf: Optional[np.ndarray] = None
        self._ipc_mask_aspect_buf: Optional[np.ndarray] = None

        # Telemetry metrics
        self.writes_completed: int = 0
        self.bgra_writes: int = 0
        self.mask_only_writes: int = 0
        self.dropped_stale: int = 0
        # Window counters for diagnostics(): how long a frame waits before this thread picks it up.
        self._win_writes = 0
        self._win_dropped = 0
        self._win_lag_ms = 0.0
        self._win_job_ms = 0.0
        self.last_write_ms: float = 0.0
        self.write_ms_ema: float = 0.0
        self.mask_build_ms_ema: float = 0.0
        self._mask_out_lock = threading.Lock()
        self._latest_display_mask_buf: Optional[ManagedFrameBuffer] = None

    def diagnostics(self) -> str:
        """Silhouette writes and drops since the last call, the wait before pickup and the job time."""
        n = max(1, self._win_writes)
        text = (
            f"img_writes={self._win_writes} img_dropped={self._win_dropped} "
            f"img_lag={self._win_lag_ms / n:.1f}ms img_job={self._win_job_ms / n:.1f}ms"
        )
        sp = self._sil_proc
        if sp is not None:
            state = "ready" if sp.ready else ("failed" if sp._failed else "starting")
            text += f" sil_proc={state} jobs={sp.jobs_done}"
        self._win_writes = self._win_dropped = 0
        self._win_lag_ms = self._win_job_ms = 0.0
        return text

    def get_latest_display_mask(self) -> Optional[np.ndarray]:
        """Returns a safe copy of the most recent mirrored 320x240 player index mask built off-thread."""
        with self._mask_out_lock:
            buf = self._latest_display_mask_buf
            return buf.array.copy() if buf is not None else None

    def retain_latest_display_mask(self) -> Optional[ManagedFrameBuffer]:
        """Atomically retains a zero-copy ref-counted handle to the latest mirrored 320x240 mask."""
        with self._mask_out_lock:
            buf = self._latest_display_mask_buf
            return buf.retain() if buf is not None else None

    def start(self) -> None:
        with self._cond:
            if self._running:
                return
            self._running = True
            self._thread = threading.Thread(
                target=self._loop,
                daemon=True,
                name="AsyncBridgeImageWorker",
            )
            self._thread.start()
        if self._sil_proc is not None:
            self._sil_proc.start_async()

    def submit(
        self,
        frame_bgr: Optional[np.ndarray],
        player_index_mask: Optional[np.ndarray],
        *,
        tracked: bool,
        tracked_mask: int,
        skip_bgra: bool = False,
        mask_jobs: Optional[List[Any]] = None,
        managed_frame: Optional[ManagedFrameBuffer] = None,
        src_aspect: float = 0.0,
        precomp_bgra: Optional[np.ndarray] = None,
    ) -> None:
        """Publishes the latest frame/mask pair (or deferred mask_jobs) for async IPC writing."""
        if not skip_bgra and self._bgra_fps_cap > 0.0:
            now_bgra = time.perf_counter()
            if self._last_bgra_write_ts > 0.0 and (now_bgra - self._last_bgra_write_ts) < (1.0 / self._bgra_fps_cap):
                skip_bgra = True
            else:
                self._last_bgra_write_ts = now_bgra

        # Atomically claim GPU-precomputed BGRA at submit time (unless caller already claimed it);
        # otherwise use zero-copy managed_frame or pre-allocated fallback pool (zero heap churn).
        if precomp_bgra is None and not skip_bgra and self._gpu_aux_worker is not None:
            precomp_bgra = self._gpu_aux_worker.consume_ready_bgra()

        frame_payload = None
        held_managed: Optional[ManagedFrameBuffer] = None
        if not skip_bgra and precomp_bgra is None:
            if managed_frame is not None:
                held_managed = managed_frame.retain()
                frame_payload = held_managed.array
            elif frame_bgr is not None:
                held_managed = self._ext_frame_pool.acquire(frame_bgr.shape, frame_bgr.dtype)
                np.copyto(held_managed.array, frame_bgr)
                frame_payload = held_managed.array
        # Skip redundant mask copy when deferred `mask_jobs` will build a fresh mask off-thread
        mask_payload = (
            player_index_mask.copy()
            if (player_index_mask is not None and not mask_jobs)
            else None
        )

        stale_managed: Optional[ManagedFrameBuffer] = None
        with self._cond:
            if not self._running:
                if held_managed is not None:
                    held_managed.release()
                return
            if self._pending is not None:
                self.dropped_stale += 1
                self._win_dropped += 1
                prev = self._pending
                if skip_bgra and not prev[5]:
                    # The frame being replaced carried the camera image and this one only a mask:
                    # keep that image (the BGRA cap already counted it as sent) instead of losing it.
                    frame_payload, precomp_bgra, held_managed, skip_bgra = prev[0], prev[1], prev[7], False
                else:
                    stale_managed = prev[7]
            self._pending = (
                frame_payload,
                precomp_bgra,
                mask_payload,
                bool(tracked),
                int(tracked_mask),
                bool(skip_bgra),
                mask_jobs,
                held_managed,
                float(src_aspect),
                time.perf_counter(),
            )
            self._cond.notify()
        if stale_managed is not None:
            stale_managed.release()

    def _revive_silhouette(self) -> None:
        """One late answer (a busy PC) closes the silhouette process for good: start another one 30 s later."""
        sp = self._sil_proc
        if sp is None or not sp._failed or self._sil_revivals_left <= 0:
            return
        now = time.perf_counter()
        if self._sil_failed_ts is None:
            self._sil_failed_ts = now
        elif now - self._sil_failed_ts >= 30.0:
            self._sil_revivals_left -= 1
            self._sil_failed_ts = None
            fresh = type(sp)(max_slots=sp.max_slots)
            with self._cond:
                if not self._running:
                    return
                self._sil_proc = fresh
            fresh.start_async()

    def _loop(self) -> None:
        from skalitz.engine.player_slot import compose_mask_jobs

        if self._thread_init_cb is not None:
            try:
                self._thread_init_cb("ipc_image")
            except Exception as exc:
                log_throttled(
                    "ipc_image_thread_init_err", "WARN", "IPC_IMAGE", f"IPC image thread init failed: {exc}", interval_s=10.0
                )
        while True:
            with self._cond:
                while self._running and self._pending is None:
                    self._cond.wait(timeout=0.1)
                if not self._running and self._pending is None:
                    break
                job = self._pending
                self._pending = None

            if job is None:
                continue
            self._revive_silhouette()

            (frame_bgr, precomp_bgra, mask, tracked, tracked_mask, skip_bgra, mask_jobs, held_managed,
             src_aspect, t_submit) = job
            t0 = time.perf_counter()
            self._win_lag_ms += (t0 - t_submit) * 1000.0
            local_mask_buf: Optional[ManagedFrameBuffer] = None
            try:
                if mask is None and mask_jobs is not None:
                    t_m0 = time.perf_counter()
                    if self._raw_idx_mask_buf is None or self._raw_idx_mask_buf.shape != (240, 320):
                        self._raw_idx_mask_buf = np.empty((240, 320), dtype=np.uint8)
                    raw_idx_mask = compose_mask_jobs(
                        mask_jobs, out_buf=self._raw_idx_mask_buf, silhouette_process=self._sil_proc
                    )
                    if raw_idx_mask is not None:
                        local_mask_buf = self._mask_pool.acquire(raw_idx_mask.shape, raw_idx_mask.dtype)
                        cv2.flip(raw_idx_mask, 1, dst=local_mask_buf.array)
                        mask = local_mask_buf.array
                    else:
                        mask = None
                    m_ms = (time.perf_counter() - t_m0) * 1000.0
                    self.mask_build_ms_ema = m_ms if self.mask_build_ms_ema <= 0.0 else (0.9 * self.mask_build_ms_ema + 0.1 * m_ms)
                    old_mask_buf: Optional[ManagedFrameBuffer] = None
                    with self._mask_out_lock:
                        old_mask_buf = self._latest_display_mask_buf
                        self._latest_display_mask_buf = (
                            local_mask_buf.retain() if local_mask_buf is not None else None
                        )
                    if old_mask_buf is not None:
                        old_mask_buf.release()
                elif not tracked:
                    old_mask_buf = None
                    with self._mask_out_lock:
                        old_mask_buf = self._latest_display_mask_buf
                        self._latest_display_mask_buf = None
                    if old_mask_buf is not None:
                        old_mask_buf.release()

                # Project IPC mask to native Kinect v2 512:424 aspect ratio so wide cameras
                # (16:10 PS4 Camera, 16:9 webcams) never squeeze the dancer's silhouette in-game,
                # while keeping `_latest_display_mask` full-width for the desktop preview window.
                ipc_mask = mask
                if ipc_mask is not None and src_aspect > 0.0:
                    from skalitz.vision.body_mask import project_mask_to_kinect_v2_aspect
                    if (
                        self._ipc_mask_aspect_buf is None
                        or self._ipc_mask_aspect_buf.shape != ipc_mask.shape
                        or self._ipc_mask_aspect_buf.dtype != ipc_mask.dtype
                    ):
                        self._ipc_mask_aspect_buf = np.empty_like(ipc_mask)
                    ipc_mask = project_mask_to_kinect_v2_aspect(
                        ipc_mask, src_aspect, dst_buf=self._ipc_mask_aspect_buf
                    )

                if precomp_bgra is None and not skip_bgra and self._gpu_aux_worker is not None:
                    precomp_bgra = self._gpu_aux_worker.consume_ready_bgra()

                if hasattr(self._bridge, "write_image_only"):
                    if precomp_bgra is not None:
                        self._bridge.write_image_only(
                            frame_bgr,
                            ipc_mask,
                            tracked=tracked,
                            tracked_mask=tracked_mask,
                            is_player_index_mask=True,
                            skip_bgra=skip_bgra,
                            precomputed_bgra=precomp_bgra,
                        )
                    else:
                        self._bridge.write_image_only(
                            frame_bgr,
                            ipc_mask,
                            tracked=tracked,
                            tracked_mask=tracked_mask,
                            is_player_index_mask=True,
                            skip_bgra=skip_bgra,
                        )
                elif hasattr(self._bridge, "image"):
                    self._bridge.image.write_image_and_mask(
                        frame_bgr,
                        ipc_mask,
                        tracked=tracked,
                        tracked_mask=tracked_mask,
                        is_player_index_mask=True,
                        skip_bgra=skip_bgra,
                    )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.last_write_ms = elapsed_ms
                self.write_ms_ema = elapsed_ms if self.write_ms_ema <= 0.0 else (0.9 * self.write_ms_ema + 0.1 * elapsed_ms)
                self.writes_completed += 1
                self._win_writes += 1
                self._win_job_ms += elapsed_ms
                if skip_bgra:
                    self.mask_only_writes += 1
                else:
                    self.bgra_writes += 1
            except Exception as exc:
                log_throttled(
                    "ipc_image_worker_err", "WARN", "IPC_IMAGE", f"AsyncBridgeImageWorker error: {exc}", interval_s=5.0
                )
            finally:
                if local_mask_buf is not None:
                    local_mask_buf.release()
                if held_managed is not None:
                    held_managed.release()

    def stop(self, timeout: float = 1.5) -> None:
        stale_managed: Optional[ManagedFrameBuffer] = None
        with self._cond:
            self._running = False
            if self._pending is not None:
                stale_managed = self._pending[7]
            self._pending = None
            self._cond.notify_all()
            thr = self._thread
        if stale_managed is not None:
            stale_managed.release()
        if thr is not None and thr.is_alive():
            thr.join(timeout=timeout)
        self._thread = None
        if self._sil_proc is not None:
            self._sil_proc.close()
        old_mask_buf: Optional[ManagedFrameBuffer] = None
        with self._mask_out_lock:
            old_mask_buf = self._latest_display_mask_buf
            self._latest_display_mask_buf = None
        if old_mask_buf is not None:
            old_mask_buf.release()


def _extract_joint_xyz(joint) -> Tuple[float, float, float]:
    if joint is None:
        return (0.0, 0.0, 0.0)
    if isinstance(joint, dict):
        return (float(joint.get("x", 0.0)), float(joint.get("y", 0.0)), float(joint.get("z", 0.0)))
    if isinstance(joint, (tuple, list)) and len(joint) >= 3:
        return (float(joint[0]), float(joint[1]), float(joint[2]))
    return (float(getattr(joint, "x", 0.0)), float(getattr(joint, "y", 0.0)), float(getattr(joint, "z", 0.0)))


def _missing_joint_names(joints, min_conf: float = 0.3) -> str:
    """'|'-joined names of the joints at or below `min_conf` (same threshold as joints_tracked_count)."""
    from skalitz.kinematics.landmarks import KINECT25_JOINT_NAMES

    if not joints:
        return ""
    return "|".join(
        KINECT25_JOINT_NAMES[i] if i < len(KINECT25_JOINT_NAMES) else f"J{i}"
        for i, j in enumerate(joints)
        if _extract_joint_conf(j) <= min_conf
    )


def _extract_joint_conf(joint) -> float:
    if joint is None:
        return 0.0
    if isinstance(joint, dict):
        return float(joint.get("conf", 0.0))
    if isinstance(joint, (tuple, list)) and len(joint) >= 4:
        return float(joint[3])
    return float(getattr(joint, "confidence", 1.0))


def _tracked_slot_payloads(players) -> Tuple[List[Any], List[Any]]:
    """`(kinect_joints, body25)` per game slot, None for an empty or untracked slot."""
    players_3d = [pf.kinect_joints if (pf is not None and pf.tracked) else None for pf in players]
    players_body25 = [pf.body25 if (pf is not None and pf.tracked) else None for pf in players]
    return players_3d, players_body25


def _first_tracked_slot(n: int, tracked_mask: int) -> int:
    """First of `n` game slots whose bit is set in `tracked_mask` (the slot the DLL anchors the face on), else -1."""
    return next((i for i in range(n) if tracked_mask & (1 << i)), -1)


def _head_uv_from_raw(player, fw: int, fh: int) -> Optional[Tuple[float, float]]:
    """Mirrored head UV from the RAW (un-mirrored) pixel head joint; None below 0.05 confidence."""
    if (
        player is not None
        and player.tracked
        and player.pixel_joints
        and len(player.pixel_joints) > 3
        and fw > 0
        and fh > 0
    ):
        hx_raw, hy_raw, h_conf = player.pixel_joints[3]
        if h_conf > 0.05:
            return (
                max(0.0, min(1.0, float(fw - 1 - hx_raw) / float(fw))),
                max(0.0, min(1.0, float(hy_raw) / float(fh))),
            )
    return None


def _head_uv_from_display(players_px, first_i: int, prev_w: int, prev_h: int) -> Optional[Tuple[float, float]]:
    """Head UV from the rounded, already mirrored preview pixels (differs slightly from `_head_uv_from_raw`)."""
    if (
        first_i >= 0
        and players_px[first_i] is not None
        and len(players_px[first_i]) > 3
        and prev_w > 0
        and prev_h > 0
    ):
        hx_px, hy_px, h_conf = players_px[first_i][3]
        if h_conf > 0.05:
            return (
                max(0.0, min(1.0, float(hx_px) / float(prev_w))),
                max(0.0, min(1.0, float(hy_px) / float(prev_h))),
            )
    return None


def _mirror_pixel_joints(pixel_joints, fw: int, sx: float, sy: float) -> List[Tuple[int, int, Any]]:
    """Raw pixel joints -> mirrored, preview-scaled integer pixels (confidence passed through)."""
    return [(int(round((fw - 1 - p[0]) * sx)), int(round(p[1] * sy)), p[2]) for p in pixel_joints]


def _mirror_players(players, fw: int, sx: float, sy: float) -> Tuple[List[Any], List[Any]]:
    """`(players_px, players_conf)` for the preview, the pixels mirrored; None for empty or untracked slots."""
    players_px = [
        _mirror_pixel_joints(pf.pixel_joints, fw, sx, sy)
        if (pf is not None and pf.tracked and pf.pixel_joints)
        else None
        for pf in players
    ]
    players_conf = [
        [float(j[3]) for j in pf.body25["joints"]]
        if (pf is not None and pf.tracked and isinstance(pf.body25, dict))
        else None
        for pf in players
    ]
    return players_px, players_conf


def _arm_telemetry_sample(kinect_joints):
    """`(hand, shoulder, elbow, wrist, joints_tracked_count)` of the right arm (joints 11/8/9/10)."""
    idx_sh, idx_el, idx_wr, idx_hd = (8, 9, 10, 11)
    h_pos = _extract_joint_xyz(kinect_joints[idx_hd]) if (kinect_joints and len(kinect_joints) > idx_hd) else (0.0, 0.0, 0.0)
    s_r = _extract_joint_xyz(kinect_joints[idx_sh]) if (kinect_joints and len(kinect_joints) > idx_sh) else (0.0, 0.0, 0.0)
    e_r = _extract_joint_xyz(kinect_joints[idx_el]) if (kinect_joints and len(kinect_joints) > idx_el) else (0.0, 0.0, 0.0)
    w_r = _extract_joint_xyz(kinect_joints[idx_wr]) if (kinect_joints and len(kinect_joints) > idx_wr) else (0.0, 0.0, 0.0)
    j_count = sum(1 for j in kinect_joints if _extract_joint_conf(j) > 0.3) if kinect_joints else 0
    return h_pos, s_r, e_r, w_r, j_count


def _rejects_keyword(exc: TypeError, names: Tuple[str, ...]) -> bool:
    """True when `exc` is a call rejecting one of the keyword arguments `names` (an older signature)."""
    msg = str(exc)
    return "keyword argument" in msg and any(f"'{name}'" in msg for name in names)


@dataclass
class _PoseLoopState:
    """Per-run state of `AsyncPoseWorker._loop`, owned by the pose thread only (reset on every start())."""

    use_split_ipc: bool
    use_mask_offload: bool
    relay_active: bool
    wake_camera: Optional[Callable[[], Any]]
    last_frame_perf: float
    track_fps_last_time: float
    # Relay jobs submitted but not yet published, oldest first (finalized in strict FIFO order)
    in_flight: "deque[Tuple[Any, np.ndarray, float]]" = field(default_factory=deque)
    stall_published: bool = True  # Nothing has been published yet
    track_fps_counter: int = 0
    telemetry_prev_hand: Optional[Tuple[Tuple[float, float, float], float]] = None
    preview_resize_buf: Optional[np.ndarray] = None


class _IpcTick(NamedTuple):
    """What this frame sends to the game image channel."""

    sil_due: bool
    skip_bgra_tick: bool
    claimed_gpu_bgra: Optional[np.ndarray]


class _DisplayOutputs(NamedTuple):
    """Mirrored preview frame and mask built for one published frame (slots are pool references to release)."""

    display_slot: Optional[ManagedFrameBuffer]
    display_frame: Optional[np.ndarray]
    prev_w: int
    prev_h: int
    display_mask: Optional[np.ndarray]
    display_mask_slot: Optional[ManagedFrameBuffer]


class AsyncPoseWorker:
    """
    Dedicated pose-inference + kinematics + immediate skeleton IPC thread.
    Runs completely decoupled from OpenCV HUD rendering (`cv2.imshow`) and from
    the 1.23 MB BGRA image shared-memory writer (`AsyncBridgeImageWorker`).
    """

    # The game-side DLL keeps serving the last body for as long as `tracked_mask` stays set, so a
    # dead camera must be reported explicitly. Above any normal low-light/Wi-Fi frame gap.
    CAMERA_STALL_S = 0.75

    def __init__(
        self,
        *,
        camera: Any,
        tracker: Any,
        bridge: Any,
        image_worker: AsyncBridgeImageWorker,
        gesture_detector: Any,
        session_logger: Any,
        gpu_accel: Any,
        ps4_eye: str = "right",
        max_players: int = 1,
        stop_event: Optional[threading.Event] = None,
        gpu_aux_worker: Optional[AsyncGPUCameraWorker] = None,
        enable_1p_relay: bool = False,
        thread_init_cb: Optional[Any] = None,
        relay_workers: int = 2,
        silhouette_hz: float = 30.0,
        fps_cap: float = 0.0,
    ) -> None:
        self._camera = camera
        self._tracker = tracker
        self._bridge = bridge
        self._image_worker = image_worker
        self._gesture = gesture_detector
        self._logger = session_logger
        self._gpu_accel = gpu_accel
        self._ps4_eye = ps4_eye
        # Optional callable(perf_counter_s, P1 kinect_joints, tracked) for each frame (phone energy calibration)
        self.body_observer = None
        self._max_players = max_players
        self._external_stop = stop_event
        self._gpu_aux_worker = gpu_aux_worker
        self._enable_1p_relay = bool(enable_1p_relay)
        self._thread_init_cb = thread_init_cb
        # Relay jobs kept in flight at once (one per relay worker)
        self._relay_workers = max(2, min(4, int(relay_workers)))
        self._last_path_log = time.perf_counter()
        # Silhouette + camera image for the game on an even grid at the game's own 30 Hz (Kinect v2
        # body index rate) instead of after every pose: frees the GIL for the pose thread when poses run
        # faster than 30/s and gives each game tick a fresh silhouette. 0 = after every pose.
        hz = float(silhouette_hz or 0.0)
        self._sil_period = (1.0 / hz) if hz > 0.0 else 0.0
        self._next_sil_due = 0.0
        self.silhouette_paced_skips = 0
        # Tracking rate cap: the camera keeps its own rate (60 Hz PS4 Camera) and the pose loop takes one
        # frame per slot of an even grid (every second frame at 30 Hz), so the rate holds steady instead of
        # swinging between 30 and 60 with the number of dancers. 0 = every frame.
        cap = float(fps_cap or 0.0)
        self._cap_period = (1.0 / cap) if cap > 0.0 else 0.0
        self._next_cap_due = 0.0
        self.fps_cap_skips = 0

        self._stop_local = threading.Event()
        self._recalibrate_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # Preview visibility hints updated atomically by the main OpenCV thread
        self._vis_lock = threading.Lock()
        self._preview_fg: bool = True
        self._need_bg_thumb: bool = False

        # Latest render snapshot consumed by the main OpenCV thread + Zero-Copy Frame Pool
        self._packet_lock = threading.Lock()
        self._latest_packet: Optional[RenderPacket] = None
        self._packet_seq: int = 0
        self._frame_pool = FrameBufferPool(max_slots=4)

        # Live session metrics
        self.total_frames: int = 0
        self.measured_track_fps: float = 0.0
        self.last_error: Optional[Exception] = None

    def _take_silhouette_slot(self, now: float) -> bool:
        """True when this frame takes the next slot on the silhouette grid (then advances the grid).

        The grid keeps a steady rate: a slot taken a few ms late does not push the next one, and after
        a stall the grid re-anchors to now instead of bursting to catch up.
        """
        # A pose a few ms early still takes the slot: otherwise it waits for the next pose and leaves a gap
        if now < self._next_sil_due - 0.25 * self._sil_period:
            return False
        self._next_sil_due += self._sil_period
        if self._next_sil_due <= now:
            self._next_sil_due = now + self._sil_period
        return True

    def _take_capped_frame(self, ts: float) -> bool:
        """True when a camera frame captured at `ts` takes the next slot of the tracking rate cap."""
        if self._cap_period <= 0.0:
            return True
        if ts < self._next_cap_due - 0.25 * self._cap_period:
            self.fps_cap_skips += 1
            return False
        self._next_cap_due += self._cap_period
        if self._next_cap_due <= ts:
            self._next_cap_due = ts + self._cap_period
        return True

    def get_frame_pool_stats(self) -> Tuple[int, int]:
        """Returns `(allocations, reuses)` of the zero-copy display frame pool."""
        return self._frame_pool.get_stats()

    def set_preview_visibility(self, preview_fg: bool, need_bg_thumb: bool) -> None:
        with self._vis_lock:
            self._preview_fg = bool(preview_fg)
            self._need_bg_thumb = bool(need_bg_thumb)

    def request_recalibrate(self) -> None:
        self._recalibrate_event.set()

    def get_latest_packet(self, last_seen_seq: int = -1) -> Optional[RenderPacket]:
        """Returns the newest RenderPacket (retaining its zero-copy frame/mask buffers) if seq > last_seen_seq."""
        with self._packet_lock:
            pkt = self._latest_packet
            if pkt is not None and pkt.seq > last_seen_seq:
                if pkt._managed_display is not None:
                    pkt._managed_display.retain()
                if pkt._managed_mask is not None:
                    pkt._managed_mask.retain()
                return pkt
            return None

    @staticmethod
    def release_packet(pkt: Optional[RenderPacket]) -> None:
        """Releases the zero-copy display/mask buffers retained by `get_latest_packet` after preview rendering."""
        if pkt is None:
            return
        if pkt._managed_display is not None:
            pkt._managed_display.release()
        if pkt._managed_mask is not None:
            pkt._managed_mask.release()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_local.clear()
        self._thread = threading.Thread(
            target=self._loop,
            daemon=True,
            name="AsyncPoseWorker",
        )
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_local.set()
        thr = self._thread
        if thr is not None and thr.is_alive():
            thr.join(timeout=timeout)
        self._thread = None
        with self._packet_lock:
            old_pkt = self._latest_packet
            self._latest_packet = None
        self.release_packet(old_pkt)

    def _is_stopping(self) -> bool:
        return self._stop_local.is_set() or (self._external_stop is not None and self._external_stop.is_set())

    # ------------------------------------------------------------------ pose thread main loop

    def _loop(self) -> None:
        if self._thread_init_cb is not None:
            try:
                self._thread_init_cb("pose")
            except Exception as exc:
                _log_worker_throttled(
                    self._logger, "pose_thread_init_err", "WARN", "PIPELINE", f"Pose thread init failed: {exc}"
                )
        st = self._new_loop_state()
        try:
            while not self._is_stopping():
                if self._recalibrate_event.is_set():
                    self._handle_recalibrate(st)
                ret, frame, frame_secondary, cam_fps = self._read_next_frame(st)
                if not ret or frame is None:
                    self._on_no_frame(st)
                    continue
                self._on_new_frame(st, frame, frame_secondary, cam_fps)
        except Exception as exc:
            self.last_error = exc
        finally:
            self._await_in_flight(st)

    def _new_loop_state(self) -> _PoseLoopState:
        track_fps_last_time = time.time()
        use_split_ipc = hasattr(self._bridge, "write_pose_only")
        use_mask_offload = bool(use_split_ipc and self._image_worker is not None)
        relay_active = bool(
            self._enable_1p_relay
            and hasattr(self._tracker, "prepare_relay_job")
            and hasattr(self._tracker, "finalize_relay_job")
        )
        last_frame_perf = time.perf_counter()
        wake_camera = getattr(self._camera, "wake_waiters", None)
        return _PoseLoopState(
            use_split_ipc=use_split_ipc,
            use_mask_offload=use_mask_offload,
            relay_active=relay_active,
            wake_camera=wake_camera,
            last_frame_perf=last_frame_perf,
            track_fps_last_time=track_fps_last_time,
        )

    def _await_in_flight(self, st: _PoseLoopState) -> None:
        """Waits for the in-flight relay jobs and drops them WITHOUT finalizing or publishing."""
        for job_entry in st.in_flight:
            try:
                job_entry[0].future.result(timeout=0.5)
            except Exception as exc:
                _log_worker_throttled(
                    self._logger,
                    "relay_drain_err",
                    "WARN",
                    "PIPELINE",
                    f"Discarded in-flight relay job failed during drain: {exc}",
                    interval_s=10.0,
                )
        st.in_flight.clear()

    def _handle_recalibrate(self, st: _PoseLoopState) -> None:
        self._recalibrate_event.clear()
        self._await_in_flight(st)
        try:
            self._tracker.recalibrate()
        except Exception as exc:
            _log_worker_throttled(
                self._logger, "recalibrate_err", "WARN", "TRACKING", f"Tracker recalibrate() failed: {exc}"
            )

    def _read_next_frame(self, st: _PoseLoopState) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray], float]:
        frame_secondary = None
        if hasattr(self._camera, "read_synced"):
            ret, frame, frame_secondary, cam_fps = self._camera.read_synced(only_new=True)
        else:
            ret, frame, cam_fps = self._camera.read(only_new=True)
        if ret and frame is not None and self._cap_period > 0.0:
            cap_ts = getattr(self._camera, "last_read_capture_ts", None)
            if not self._take_capped_frame(float(cap_ts) if cap_ts else time.perf_counter()):
                # Skipped by the rate cap: finish any pose already done meanwhile, as with no frame
                ret, frame = False, None
                st.last_frame_perf = time.perf_counter()
        return ret, frame, frame_secondary, cam_fps

    def _on_no_frame(self, st: _PoseLoopState) -> None:
        in_flight = st.in_flight
        if in_flight and getattr(in_flight[0][0].future, "done", lambda: False)():
            # Only the head of the FIFO is ever published, never a later job that finished first
            entry = in_flight.popleft()
            self._finalize_relay_entry(st, entry, time.perf_counter())
            return
        if (
            not st.stall_published
            and not in_flight
            and (time.perf_counter() - st.last_frame_perf) >= self.CAMERA_STALL_S
        ):
            st.stall_published = True
            self._publish_camera_stall(st)
        if hasattr(self._camera, "wait_for_new_frame"):
            self._camera.wait_for_new_frame(timeout=0.010)
        else:
            time.sleep(0.0015)

    def _publish_camera_stall(self, st: _PoseLoopState) -> None:
        empty_slots = [None] * self._max_players
        if st.use_split_ipc:
            self._bridge.write_pose_only(empty_slots, tracked_mask=0, players_body25=empty_slots)
            if self._image_worker is not None:
                self._image_worker.submit(None, None, tracked=False, tracked_mask=0, skip_bgra=True)
        else:
            self._bridge.write_multi(
                empty_slots, None, None, tracked_mask=0, skip_bgra=True, players_body25=empty_slots
            )
        _log_worker_throttled(
            self._logger,
            "camera_stall",
            "WARN",
            "PIPELINE",
            f"No camera frame for {self.CAMERA_STALL_S:.2f}s; player reported as not tracked.",
            interval_s=5.0,
        )

    def _on_new_frame(
        self, st: _PoseLoopState, frame: np.ndarray, frame_secondary: Optional[np.ndarray], cam_fps: float
    ) -> None:
        t_loop_cpu_start = time.perf_counter()
        st.last_frame_perf = t_loop_cpu_start
        st.stall_published = False
        # Dispatch raw frame to 5th-thread GPU Camera Assist BEFORE CPU MediaPipe inference
        # so the GPU prepares 640x480 BGRA in parallel while the CPU runs neural inference!
        if self._gpu_aux_worker is not None:
            self._gpu_aux_worker.submit(self.total_frames + 1, frame)

        if frame_secondary is None and getattr(self._tracker, "stereo_mode", "disabled") != "disabled":
            frame_secondary = self._read_secondary_eye()

        capture_ts = getattr(self._camera, "last_read_capture_ts", None)

        if st.relay_active and self._step_relay(st, frame, frame_secondary, cam_fps, capture_ts, t_loop_cpu_start):
            return
        self._step_sync(st, frame, frame_secondary, cam_fps, capture_ts, t_loop_cpu_start)

    def _read_secondary_eye(self) -> Optional[np.ndarray]:
        """The other stereo eye (fallback chain by camera capability), or None."""
        frame_secondary = None
        if self._ps4_eye == "left":
            if hasattr(self._camera, "read_right_mono"):
                frame_secondary = self._camera.read_right_mono()
            if frame_secondary is None and hasattr(self._camera, "read_stereo"):
                st_data = self._camera.read_stereo(only_new=False)
                if st_data:
                    frame_secondary = st_data.get("right_bgr")
        else:
            if hasattr(self._camera, "read_left_mono"):
                frame_secondary = self._camera.read_left_mono()
            if frame_secondary is None and hasattr(self._camera, "read_left_eye"):
                frame_secondary = self._camera.read_left_eye(mono=True)
            if frame_secondary is None and hasattr(self._camera, "read_stereo"):
                st_data = self._camera.read_stereo(only_new=False)
                if st_data:
                    frame_secondary = st_data.get("left_bgr")
        return frame_secondary

    def _step_relay(
        self,
        st: _PoseLoopState,
        frame: np.ndarray,
        frame_secondary: Optional[np.ndarray],
        cam_fps: float,
        capture_ts: Any,
        t_start: float,
    ) -> bool:
        """1A. Pipelined relay (1P @ 60 FPS): submit frame N, then finalize & publish the oldest job in strict
        FIFO order while N infers in parallel. True when the frame was taken by the relay."""
        new_job = self._tracker.prepare_relay_job(
            frame,
            frame_left=frame_secondary,
            primary_eye=self._ps4_eye,
            capture_ts=capture_ts,
        )
        if new_job is not None:
            wake = st.wake_camera
            if wake is not None and hasattr(new_job.future, "add_done_callback"):
                # Runs on a relay worker thread: touches only the camera, never the loop state
                new_job.future.add_done_callback(lambda _fut: wake())
            st.in_flight.append((new_job, frame, cam_fps))
            if len(st.in_flight) >= self._relay_workers:
                self._finalize_relay_entry(st, st.in_flight.popleft(), t_start)
            return True
        while st.in_flight:
            # Drain the relay jobs in order before falling back to the sync path
            self._finalize_relay_entry(st, st.in_flight.popleft(), t_start)
        return False

    def _finalize_relay_entry(
        self, st: _PoseLoopState, entry: Tuple[Any, np.ndarray, float], t_cpu_start: float
    ) -> None:
        """Finalizes one relay job already popped from the head of the FIFO and publishes it."""
        prev_job, prev_frame, prev_cam_fps = entry
        pub_flag = [False]
        pfh, pfw = prev_frame.shape[:2]
        multi_res = self._tracker.finalize_relay_job(
            prev_job,
            on_pose_ready=self._make_pose_ready_cb(st, pfw, pfh, pub_flag) if st.use_mask_offload else None,
            offload_mask=st.use_mask_offload,
        )
        self._publish_result(st, prev_frame, prev_cam_fps, multi_res, pub_flag[0], t_cpu_start)

    def _step_sync(
        self,
        st: _PoseLoopState,
        frame: np.ndarray,
        frame_secondary: Optional[np.ndarray],
        cam_fps: float,
        capture_ts: Any,
        t_start: float,
    ) -> None:
        """1B. Standard synchronous path (30 FPS, <=4 cores, or 2P Duo)."""
        fh, fw = frame.shape[:2]
        pub_flag = [False]
        on_pose_ready = self._make_pose_ready_cb(st, fw, fh, pub_flag)
        multi_res = self._process_frame_multi_compat(
            frame,
            frame_secondary,
            capture_ts,
            on_pose_ready if st.use_mask_offload else None,
            st.use_mask_offload,
        )
        self._publish_result(st, frame, cam_fps, multi_res, pub_flag[0], t_start)

    def _process_frame_multi_compat(
        self,
        frame: np.ndarray,
        frame_secondary: Optional[np.ndarray],
        capture_ts: Any,
        on_pose_ready: Optional[Callable[[Any, int], None]],
        offload: bool,
    ) -> Any:
        """process_frame_multi with fallbacks for trackers without `offload_mask` / `on_pose_ready`.

        Falls back only when the call itself rejects one of those keywords: a TypeError raised while the
        tracker runs propagates, so the frame is never processed twice.
        """
        try:
            return self._tracker.process_frame_multi(
                frame,
                frame_left=frame_secondary,
                primary_eye=self._ps4_eye,
                capture_ts=capture_ts,
                on_pose_ready=on_pose_ready,
                offload_mask=offload,
            )
        except TypeError as exc:
            if not _rejects_keyword(exc, ("offload_mask", "on_pose_ready")):
                raise
        try:
            return self._tracker.process_frame_multi(
                frame,
                frame_left=frame_secondary,
                primary_eye=self._ps4_eye,
                capture_ts=capture_ts,
                on_pose_ready=on_pose_ready,
            )
        except TypeError as exc:
            if not _rejects_keyword(exc, ("on_pose_ready",)):
                raise
        return self._tracker.process_frame_multi(
            frame, frame_left=frame_secondary, primary_eye=self._ps4_eye, capture_ts=capture_ts
        )

    def _make_pose_ready_cb(
        self, st: _PoseLoopState, fw: int, fh: int, published_flag: List[bool]
    ) -> Callable[[Any, int], None]:
        """Fresh per-frame `on_pose_ready`, called synchronously by the tracker on this pose thread."""

        def _on_pose_ready(players_out, t_mask: int) -> None:
            self._publish_pose_early(st, players_out, t_mask, fw, fh, published_flag)

        return _on_pose_ready

    def _publish_pose_early(
        self, st: _PoseLoopState, players_out, t_mask: int, fw: int, fh: int, published_flag: List[bool]
    ) -> None:
        """Pose-first IPC: skeleton to the game before the masks are built. Sets the flag only on success."""
        if not st.use_mask_offload:
            return
        if t_mask > 0:
            p3d, pb25 = _tracked_slot_payloads(players_out)
            # Face anchor from the first slot in the game, the slot the DLL anchors on (not always P1)
            first_i = _first_tracked_slot(len(players_out), t_mask)
            p0 = players_out[first_i] if first_i >= 0 else None
            h_uv = _head_uv_from_raw(p0, fw, fh)
            self._bridge.write_pose_only(
                p3d,
                tracked_mask=t_mask,
                players_body25=pb25,
                head_uv=h_uv,
            )
        else:
            empty_slots = [None] * self._max_players
            self._bridge.write_pose_only(empty_slots, tracked_mask=0, players_body25=empty_slots)
        published_flag[0] = True

    # ------------------------------------------------------------------ per-frame publish pipeline

    def _publish_result(
        self,
        st: _PoseLoopState,
        frame: np.ndarray,
        cam_fps: float,
        multi_res: Any,
        pose_published_early: bool,
        t_cpu_start: float,
    ) -> None:
        is_tracked = bool(multi_res.any_tracked)
        primary_p = multi_res.primary_player
        kinect_joints = primary_p.kinect_joints if primary_p else None
        body_mask = multi_res.player_index_mask
        pending_mask_jobs = getattr(multi_res, "pending_mask_jobs", None)

        # 2. Track FPS measurement (first: the BGRA skip below reads total_frames)
        self._tick_track_fps(st)
        preview_fg, need_bg_thumb = self._read_visibility()
        sil_due, skip_bgra_tick = self._plan_ipc_tick(st, multi_res, is_tracked, preview_fg, need_bg_thumb)

        fh, fw = frame.shape[:2]
        tick = _IpcTick(sil_due, skip_bgra_tick, self._claim_gpu_bgra(st, skip_bgra_tick, preview_fg))
        display_slot, display_frame, prev_w, prev_h = self._build_display_frame(
            st, frame, preview_fg, need_bg_thumb, skip_bgra_tick, tick.claimed_gpu_bgra
        )
        sx_prev = prev_w / float(max(1, fw))
        sy_prev = prev_h / float(max(1, fh))

        # Mirror mask & 2D preview coordinates AFTER un-mirrored MediaPipe inference
        display_mask, display_mask_slot = self._build_display_mask(body_mask, pending_mask_jobs, is_tracked)
        out = _DisplayOutputs(display_slot, display_frame, prev_w, prev_h, display_mask, display_mask_slot)
        players_px, players_conf = _mirror_players(multi_res.players, fw, sx_prev, sy_prev)

        gesture_info = self._gesture.update_multi(players_px, is_tracked=is_tracked)

        # 3. Publish Skeleton IMMEDIATELY (<0.1ms) and offload 1.23MB BGRA image to AsyncBridgeImageWorker!
        players_3d, players_body25 = _tracked_slot_payloads(multi_res.players)
        # Face anchor from the first slot in the game, the slot the DLL anchors on (not always P1)
        first_i = _first_tracked_slot(len(players_px or []), multi_res.tracked_mask)
        head_uv = _head_uv_from_display(players_px, first_i, prev_w, prev_h)
        if is_tracked and multi_res.tracked_mask > 0:
            self._write_ipc_tracked(
                st, multi_res, out, tick, players_3d, players_body25, head_uv, pending_mask_jobs,
                pose_published_early, float(fw) / float(max(1, fh)),
            )
        else:
            self._write_ipc_untracked(st, out, tick, pose_published_early)

        # 4. Non-blocking dance & GPU telemetry recording
        hand_speed = self._record_camera_telemetry(st, kinect_joints, primary_p, is_tracked, cam_fps)

        # 5. Report pure pose+IPC CPU latency (strictly decoupled from preview rendering!)
        tracking_cpu_ms = (time.perf_counter() - t_cpu_start) * 1000.0
        if hasattr(self._tracker, "report_loop_cpu_ms"):
            self._tracker.report_loop_cpu_ms(tracking_cpu_ms)

        # 6. Publish latest snapshot for the OpenCV preview thread (ZERO-COPY via FrameBufferPool!)
        self._publish_render_packet(
            frame, cam_fps, multi_res, is_tracked, kinect_joints, primary_p, hand_speed,
            out, players_px, players_conf, gesture_info, preview_fg,
        )

    def _tick_track_fps(self, st: _PoseLoopState) -> None:
        st.track_fps_counter += 1
        self.total_frames += 1
        now = time.time()
        dt = now - st.track_fps_last_time
        if dt >= 1.0:
            self.measured_track_fps = st.track_fps_counter / dt
            st.track_fps_counter = 0
            st.track_fps_last_time = now

    def _read_visibility(self) -> Tuple[bool, bool]:
        with self._vis_lock:
            return self._preview_fg, self._need_bg_thumb

    def _plan_ipc_tick(
        self, st: _PoseLoopState, multi_res: Any, is_tracked: bool, preview_fg: bool, need_bg_thumb: bool
    ) -> Tuple[bool, bool]:
        """`(sil_due, skip_bgra_tick)`: whether this frame takes a silhouette slot and whether it skips the BGRA."""
        paced = self._sil_period > 0.0 and is_tracked and multi_res.tracked_mask > 0
        sil_due = (not paced) or self._take_silhouette_slot(time.perf_counter())
        if paced:
            # Every paced frame carries the camera image; frames between slots build nothing
            return sil_due, not sil_due
        skip_bgra_tick = (
            (not preview_fg)
            and (not need_bg_thumb)
            and (st.preview_resize_buf is not None)
            and is_tracked
            and (multi_res.tracked_mask > 0)
            and (self.total_frames % 2 == 1)
        )
        return sil_due, skip_bgra_tick

    def _claim_gpu_bgra(self, st: _PoseLoopState, skip_bgra_tick: bool, preview_fg: bool) -> Optional[np.ndarray]:
        # Claim GPU-precomputed BGRA ONCE up front (only when split-IPC image worker is active)
        # so there is zero TOCTOU between checking readiness here and submitting to AsyncBridgeImageWorker.
        if (
            st.use_mask_offload
            and not skip_bgra_tick
            and not preview_fg
            and self._gpu_aux_worker is not None
        ):
            return self._gpu_aux_worker.consume_ready_bgra()
        return None

    def _build_display_frame(
        self,
        st: _PoseLoopState,
        frame: np.ndarray,
        preview_fg: bool,
        need_bg_thumb: bool,
        skip_bgra_tick: bool,
        claimed_gpu_bgra: Optional[np.ndarray],
    ) -> Tuple[Optional[ManagedFrameBuffer], Optional[np.ndarray], int, int]:
        """`(display_slot, display_frame, prev_w, prev_h)`: the mirrored preview frame in a pool slot."""
        if not preview_fg:
            return self._build_background_display(st, frame, need_bg_thumb, skip_bgra_tick, claimed_gpu_bgra)
        return self._build_foreground_display(st, frame)

    def _resize_into_preview_buf(self, st: _PoseLoopState, frame: np.ndarray, prev_w: int, prev_h: int) -> np.ndarray:
        if st.preview_resize_buf is None or st.preview_resize_buf.shape[:2] != (prev_h, prev_w):
            st.preview_resize_buf = np.empty((prev_h, prev_w, 3), dtype=np.uint8)
        cv2.resize(frame, (prev_w, prev_h), dst=st.preview_resize_buf, interpolation=cv2.INTER_LINEAR)
        return st.preview_resize_buf

    def _build_background_display(
        self,
        st: _PoseLoopState,
        frame: np.ndarray,
        need_bg_thumb: bool,
        skip_bgra_tick: bool,
        claimed_gpu_bgra: Optional[np.ndarray],
    ) -> Tuple[Optional[ManagedFrameBuffer], Optional[np.ndarray], int, int]:
        fh, fw = frame.shape[:2]
        prev_w, prev_h = 640, 480
        if skip_bgra_tick or (not need_bg_thumb and claimed_gpu_bgra is not None):
            # Never expose raw un-mirrored scratch buffer into RenderPacket or IPC
            return None, None, prev_w, prev_h
        display_slot = self._frame_pool.acquire((prev_h, prev_w, 3), np.uint8)
        if fw != prev_w or fh != prev_h:
            resized = self._resize_into_preview_buf(st, frame, prev_w, prev_h)
            cv2.flip(resized, 1, dst=display_slot.array)
        else:
            cv2.flip(frame, 1, dst=display_slot.array)
        return display_slot, display_slot.array, prev_w, prev_h

    def _build_foreground_display(
        self, st: _PoseLoopState, frame: np.ndarray
    ) -> Tuple[Optional[ManagedFrameBuffer], Optional[np.ndarray], int, int]:
        fh, fw = frame.shape[:2]
        if fw > 800:
            prev_w = 800
            prev_h = max(200, (int(round(fh * (800.0 / float(fw)))) // 2) * 2)
            work_frame = self._resize_into_preview_buf(st, frame, prev_w, prev_h)
        else:
            prev_w, prev_h = fw, fh
            work_frame = frame
        display_slot = self._frame_pool.acquire(work_frame.shape, work_frame.dtype)
        cv2.flip(work_frame, 1, dst=display_slot.array)
        return display_slot, display_slot.array, prev_w, prev_h

    def _build_display_mask(
        self, body_mask: Optional[np.ndarray], pending_mask_jobs: Any, is_tracked: bool
    ) -> Tuple[Optional[np.ndarray], Optional[ManagedFrameBuffer]]:
        """`(display_mask, display_mask_slot)`: mirrored body mask, or the image worker's latest one (retained)."""
        if body_mask is not None:
            return cv2.flip(body_mask, 1), None
        if pending_mask_jobs is not None and self._image_worker is not None and is_tracked:
            display_mask_slot = self._image_worker.retain_latest_display_mask()
            return (display_mask_slot.array if display_mask_slot is not None else None), display_mask_slot
        return None, None

    def _write_ipc_tracked(
        self,
        st: _PoseLoopState,
        multi_res: Any,
        out: _DisplayOutputs,
        tick: _IpcTick,
        players_3d: List[Any],
        players_body25: List[Any],
        head_uv: Optional[Tuple[float, float]],
        pending_mask_jobs: Any,
        pose_published_early: bool,
        src_aspect: float,
    ) -> None:
        if st.use_mask_offload:
            if not pose_published_early:
                self._bridge.write_pose_only(
                    players_3d,
                    tracked_mask=multi_res.tracked_mask,
                    players_body25=players_body25,
                    head_uv=head_uv,
                )
            if tick.sil_due:
                self._image_worker.submit(
                    out.display_frame,
                    out.display_mask if pending_mask_jobs is None else None,
                    tracked=True,
                    tracked_mask=multi_res.tracked_mask,
                    skip_bgra=tick.skip_bgra_tick,
                    mask_jobs=pending_mask_jobs,
                    managed_frame=out.display_slot,
                    src_aspect=src_aspect,
                    precomp_bgra=tick.claimed_gpu_bgra,
                )
            else:
                self.silhouette_paced_skips += 1
        else:
            self._bridge.write_multi(
                players_3d,
                out.display_frame,
                out.display_mask,
                tracked_mask=multi_res.tracked_mask,
                skip_bgra=tick.skip_bgra_tick,
                players_body25=players_body25,
                head_uv=head_uv,
            )

    def _write_ipc_untracked(
        self, st: _PoseLoopState, out: _DisplayOutputs, tick: _IpcTick, pose_published_early: bool
    ) -> None:
        empty_slots = [None] * self._max_players
        if st.use_mask_offload:
            if not pose_published_early:
                self._bridge.write_pose_only(empty_slots, tracked_mask=0, players_body25=empty_slots)
            # Submitted on every untracked frame, whatever sil_due says
            self._image_worker.submit(
                out.display_frame,
                None,
                tracked=False,
                tracked_mask=0,
                skip_bgra=tick.skip_bgra_tick,
                managed_frame=out.display_slot,
                precomp_bgra=tick.claimed_gpu_bgra,
            )
        else:
            self._bridge.write_multi(
                empty_slots,
                out.display_frame,
                None,
                tracked_mask=0,
                skip_bgra=tick.skip_bgra_tick,
                players_body25=empty_slots,
            )

    def _record_camera_telemetry(
        self, st: _PoseLoopState, kinect_joints: Any, primary_p: Any, is_tracked: bool, cam_fps: float
    ) -> float:
        """Telemetry sample + periodic diagnostics; returns the hand speed. Any error skips the rest."""
        hand_speed = 0.0
        try:
            h_pos, s_r, e_r, w_r, j_count = _arm_telemetry_sample(kinect_joints)
            missing_names = _missing_joint_names(kinect_joints) if (is_tracked and kinect_joints) else ""
            is_coasting = bool(is_tracked and primary_p is not None and getattr(primary_p, "coasting", False))
            now_telemetry = time.perf_counter()
            rel_hand = (h_pos[0] - s_r[0], h_pos[1] - s_r[1], h_pos[2] - s_r[2])
            if is_tracked and st.telemetry_prev_hand is not None:
                prev_rel, prev_t = st.telemetry_prev_hand
                sample_dt = now_telemetry - prev_t
                if 0.012 <= sample_dt <= 0.15:
                    hand_speed = math.sqrt(sum((a - b) ** 2 for a, b in zip(rel_hand, prev_rel, strict=False))) / sample_dt
            st.telemetry_prev_hand = (rel_hand, now_telemetry) if is_tracked else None
            body_obs = self.body_observer
            if body_obs is not None:
                body_obs(now_telemetry, kinect_joints, is_tracked)
            self._logger.record_telemetry_sample(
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
                infer_fps=self.measured_track_fps,
                game_feedback="",
                gpu_backend=self._gpu_accel.active_backend,
                gpu_preproc_ms=self._gpu_accel.last_preproc_ms,
                infer_ms=self._gpu_accel.last_infer_ms,
                coasting=is_coasting,
                missing_joints=missing_names,
            )
            self._log_gpu_and_path_diagnostics()
        except Exception as e:
            _log_worker_throttled(
                self._logger, "telemetry_cam_err", "WARN", "TELEMETRY", f"Camera telemetry sample error: {e}"
            )
        return hand_speed

    def _log_gpu_and_path_diagnostics(self) -> None:
        self._logger.log_throttled(
            "gpu_telem_periodic",
            "INFO",
            "GPU-TELEM",
            f"backend={self._gpu_accel.active_backend}, neural={self._gpu_accel.caps.neural_backend}, "
            f"preproc_ema={self._gpu_accel.preproc_ms_ema:.2f}ms, infer_ema={self._gpu_accel.infer_ms_ema:.2f}ms, "
            f"frames_gpu={self._gpu_accel.frames_gpu}, frames_cpu={self._gpu_accel.frames_cpu}, "
            f"fallbacks={self._gpu_accel.fallback_count}",
            interval_s=15.0,
        )
        now_diag = time.perf_counter()
        if (
            self._max_players >= 2
            and hasattr(self._tracker, "path_diagnostics")
            and now_diag - self._last_path_log >= 15.0
        ):
            self._last_path_log = now_diag
            diag = self._tracker.path_diagnostics()
            if self._image_worker is not None and hasattr(self._image_worker, "diagnostics"):
                diag += ", " + self._image_worker.diagnostics()
            self._logger.log_event("INFO", "TRACK-PATH", diag)

    def _primary_calibration(self, primary_p: Any) -> Tuple[bool, Any]:
        # The calibrator getattr is the (eagerly evaluated) default: a tracker without `calibrator` raises here
        primary_calib = bool(
            getattr(primary_p, "is_calibrated", getattr(self._tracker.calibrator, "is_calibrated", False))
            if primary_p is not None
            else getattr(self._tracker.calibrator, "is_calibrated", False)
        )
        primary_tier = (
            getattr(primary_p, "calibration_tier", getattr(self._tracker.calibrator, "calibration_tier", "none"))
            if primary_p is not None
            else getattr(self._tracker.calibrator, "calibration_tier", "none")
        )
        return primary_calib, primary_tier

    def _publish_render_packet(
        self,
        frame: np.ndarray,
        cam_fps: float,
        multi_res: Any,
        is_tracked: bool,
        kinect_joints: Any,
        primary_p: Any,
        hand_speed: float,
        out: _DisplayOutputs,
        players_px: List[Any],
        players_conf: List[Any],
        gesture_info: Any,
        preview_fg: bool,
    ) -> None:
        """Swaps in the new RenderPacket, then drops the old packet's and this frame's own buffer references."""
        display_slot = out.display_slot
        display_mask_slot = out.display_mask_slot
        display_mask = out.display_mask
        pkt_managed = display_slot.retain() if display_slot is not None else None
        pkt_display = pkt_managed.array if pkt_managed is not None else out.display_frame
        pkt_managed_mask = display_mask_slot.retain() if display_mask_slot is not None else None
        if pkt_managed_mask is not None:
            pkt_mask = pkt_managed_mask.array
        elif display_mask is not None and preview_fg:
            pkt_mask = display_mask.copy()
        else:
            pkt_mask = display_mask
        primary_calib, primary_tier = self._primary_calibration(primary_p)
        fh, fw = frame.shape[:2]
        old_pkt: Optional[RenderPacket] = None
        with self._packet_lock:
            old_pkt = self._latest_packet
            self._packet_seq += 1
            self._latest_packet = RenderPacket(
                seq=self._packet_seq,
                raw_frame=frame,
                display_frame=pkt_display,
                display_mask=pkt_mask,
                fw=fw,
                fh=fh,
                prev_w=out.prev_w,
                prev_h=out.prev_h,
                players_px=players_px,
                players_conf=players_conf,
                gesture_info=gesture_info,
                is_tracked=is_tracked,
                tracked_mask=int(multi_res.tracked_mask),
                kinect_joints=kinect_joints,
                cam_fps=float(cam_fps),
                track_fps=float(self.measured_track_fps),
                hand_speed=float(hand_speed),
                primary_calibrated=primary_calib,
                primary_tier=primary_tier,
                _managed_display=pkt_managed,
                _managed_mask=pkt_managed_mask,
            )
        self.release_packet(old_pkt)
        if display_slot is not None:
            display_slot.release()
        if display_mask_slot is not None:
            display_mask_slot.release()


__all__ = [
    "compute_optimal_opencv_threads",
    "ManagedFrameBuffer",
    "FrameBufferPool",
    "RenderPacket",
    "GPUCameraPacket",
    "AsyncGPUCameraWorker",
    "AsyncBridgeImageWorker",
    "AsyncPoseWorker",
]
